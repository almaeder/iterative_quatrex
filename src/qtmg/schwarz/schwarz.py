# Copyright (c) 2024-2026 ETH Zurich and the authors of the qtmg package.

"""Single-level overlapping Schwarz preconditioner with quadratic CAP."""

import warnings
from collections.abc import Callable
from typing import Any, Self

from qtmg.partitioning.overlap_addition import OverlappingPartition
from qtmg.redistribution.redistribution import DomainRedistributor, _to_local_csr
from qtmg.woodbury.low_rank import LowRankOperator, LowRankUpdate
from qtmg.woodbury.solver import WoodburySolver
from qttools import NDArray, sparse, xp
from qttools.comm.comm import _SubCommunicator
from qttools.datastructures.dcsx import DCSX
from qttools.profiling import Profiler
from qttools.wave_function_solver.solver import WFSolver

profiler = Profiler()


def _same_sparsity_pattern(a: sparse.spmatrix, b: sparse.spmatrix) -> bool:
    """Checks whether two sorted CSR/CSC matrices share the same sparsity pattern."""
    return (
        a.shape == b.shape
        and a.nnz == b.nnz
        and bool(xp.array_equal(a.indptr, b.indptr))
        and bool(xp.array_equal(a.indices, b.indices))
    )


class SchwarzPreconditioner(sparse.linalg.LinearOperator):
    """Single-level overlapping Schwarz preconditioner.

    Applies local subdomain solves on an ``OverlappingPartition`` with an
    optional quadratic Complex Absorbing Potential (CAP) in the overlap
    region:

    .. math::

        V_{\\text{CAP}, k} = i \\, s \\,
        \\operatorname{diag}\\!\\left(\\left(\\frac{d_k}{\\text{reach}}\\right)^2\\right)

    where :math:`s` is ``cap_strength`` and :math:`\\text{reach}` is the
    maximum overlap distance across all domains.

    Parameters
    ----------
    overlapping : OverlappingPartition
        The overlapping orbital partition.
    solver_factory : Callable[[], WFSolver]
        Callable (class or zero-argument factory) that creates an
        independent ``WFSolver`` instance for each domain.
    cap_strength : float, optional
        Strength :math:`s` of the quadratic CAP potential in the overlap
        region (0 in the core, :math:`i \\, s` at the outermost overlap).
    mode : str, optional
        How local corrections are combined: ``"ras"`` (Restricted
        Additive Schwarz, keeping only core rows) or ``"weighted"``
        (partition-of-unity weighted sum). Default is ``"ras"``.
    dtype : data-type, optional
        Matrix and operator data type. Default is ``xp.complex128``.
    comm : _SubCommunicator, optional
        Subcommunicator for distributed execution. When provided (with
        ``comm.size > 1``), an internal :class:`DomainRedistributor` is
        created with default balanced row and domain splits. Mutually
        exclusive with ``redistributor``.
    redistributor : DomainRedistributor, optional
        Pre-built redistributor defining the row-block split and domain
        ownership across ranks. Preferred when sharing a redistributor
        with other distributed components or using custom
        ``row_offsets`` / ``domain_owner``. Mutually exclusive with
        ``comm``.
    woodbury_cap : bool, optional
        If ``True``, treats the overlap CAP potential as a low-rank
        diagonal update via :class:`~qtmg.woodbury.solver.WoodburySolver`
        instead of adding it directly to the subdomain sparse matrices.
        This allows the subdomain direct solver to factorize a real
        symmetric or Hermitian bare matrix. Default is ``False``.
    woodbury_rhs_chunk_size : int, optional
        Optional column chunk size when computing :math:`W = A_0^{-1} U`
        inside :class:`~qtmg.woodbury.solver.WoodburySolver`. Default is
        ``None`` (solve all columns at once).

    """

    def __init__(
        self,
        overlapping: OverlappingPartition,
        solver_factory: Callable[[], WFSolver],
        cap_strength: float = 0.0,
        mode: str = "ras",
        dtype=xp.complex128,
        comm: _SubCommunicator | None = None,
        redistributor: DomainRedistributor | None = None,
        woodbury_cap: bool = False,
        woodbury_rhs_chunk_size: int | None = None,
    ) -> None:
        if not callable(solver_factory):
            raise TypeError(
                "solver_factory must be a callable returning a WFSolver instance."
            )
        if mode not in ("ras", "weighted"):
            raise ValueError("mode must be 'ras' or 'weighted'.")
        if comm is not None and redistributor is not None:
            raise ValueError("Pass either 'comm' or 'redistributor', not both.")

        if redistributor is not None:
            if redistributor.overlapping is not overlapping:
                raise ValueError(
                    "redistributor.overlapping must match the provided overlapping "
                    "partition."
                )
            self.redistributor: DomainRedistributor | None = redistributor
            self.comm: _SubCommunicator | None = redistributor.comm
        elif comm is not None and comm.size > 1:
            self.redistributor = DomainRedistributor(overlapping, comm=comm)
            self.comm = comm
        else:
            self.redistributor = None
            self.comm = comm

        if self.redistributor is not None:
            n_local_rows = self.redistributor.n_local_rows
            self.local_overlapping = self.redistributor.local_overlapping
            reach = self.redistributor.global_reach
        else:
            n_local_rows = int(overlapping.core.owner.size)
            self.local_overlapping = overlapping
            reach = max(
                (float(d.max()) for d in overlapping.distances if d.size),
                default=0.0,
            )

        super().__init__(dtype=xp.dtype(dtype), shape=(n_local_rows, n_local_rows))

        self.overlapping = overlapping
        self.cap_strength = float(cap_strength)
        self.mode = mode
        self.woodbury_cap = bool(woodbury_cap)

        self._cap_ramps = [
            (d / reach) ** 2 if reach > 0 else xp.zeros_like(d)
            for d in self.local_overlapping.distances
        ]

        self._cap_updates: list[LowRankUpdate | None] = []
        max_cap_rank = 0
        max_cap_ratio = 0.0
        for k, ramp in enumerate(self._cap_ramps):
            n_k = int(self.local_overlapping.indices[k].size)
            if self.woodbury_cap and self.cap_strength != 0.0 and n_k > 0:
                ov_idx = xp.flatnonzero(ramp > 0)
                if ov_idx.size > 0:
                    cap_vals = (1j * self.cap_strength * ramp[ov_idx]).astype(
                        self.dtype, copy=False
                    )
                    upd = LowRankUpdate.from_diagonal(ov_idx, cap_vals, n_k)
                    self._cap_updates.append(upd)
                    n_core = max(1, int(self.local_overlapping.n_core(k)))
                    if upd.rank > max_cap_rank:
                        max_cap_rank = upd.rank
                    ratio = upd.rank / n_core
                    if ratio > max_cap_ratio:
                        max_cap_ratio = ratio
                else:
                    self._cap_updates.append(None)
            else:
                self._cap_updates.append(None)

        if max_cap_rank > 500 and max_cap_ratio > 0.05:
            warnings.warn(
                f"woodbury_cap=True created a high-rank CAP update "
                f"(max subdomain rank {max_cap_rank}, {100.0 * max_cap_ratio:.1f}% "
                "of interior core DOFs). Dense Woodbury factorization and solves "
                "scale as O(r^3 + n*r) and may be slower and use significantly more "
                "memory than absorbing CAP directly into the subdomain matrix "
                "(e.g. using complex symmetric_indefinite/upper when the bare matrix "
                "is real symmetric).",
                UserWarning,
                stacklevel=2,
            )

        self._solvers = [
            WoodburySolver(solver_factory(), rhs_chunk_size=woodbury_rhs_chunk_size)
            for _ in range(self.local_overlapping.n_domains)
        ]
        self._submatrices: list | None = None
        self._is_analyzed: bool = False
        self._is_factorized: bool = False

    @property
    def is_analyzed(self) -> bool:
        """Whether symbolic analysis has been completed for all subdomains."""
        return self._is_analyzed

    @property
    def is_factorized(self) -> bool:
        """Whether numerical factorization has been completed for all subdomains."""
        return self._is_factorized

    @staticmethod
    def _unwrap_matrix(
        a: sparse.spmatrix | DCSX | LowRankOperator,
    ) -> tuple[sparse.spmatrix | DCSX, LowRankUpdate | None]:
        """Unwraps a ``LowRankOperator`` into its base matrix and global update."""
        if isinstance(a, LowRankOperator):
            return a.base, a.update
        return a, None

    def _subdomain_update(
        self,
        k: int,
        global_update: LowRankUpdate | None,
    ) -> LowRankUpdate | None:
        """Builds the combined low-rank update (OBC + CAP) for local subdomain ``k``."""
        parts: list[LowRankUpdate] = []
        if global_update is not None and global_update.rank > 0:
            global_dom_id = (
                self.redistributor.local_domain_ids[k]
                if self.redistributor is not None
                else k
            )
            global_idx = self.overlapping.indices[global_dom_id]
            obc_k = global_update.restrict(global_idx)
            if obc_k.rank > 0:
                parts.append(obc_k)

        cap_k = self._cap_updates[k]
        if cap_k is not None and cap_k.rank > 0:
            parts.append(cap_k)

        if not parts:
            return None
        if len(parts) == 1:
            return parts[0]
        return LowRankUpdate.combine(*parts)

    def _redistribute_base(self, a: sparse.spmatrix | DCSX) -> sparse.csr_matrix:
        """Redistributes ``a`` to the rank-local union CSR matrix."""
        if self.redistributor is not None:
            return self.redistributor.redistribute_matrix(
                a, filter_cols=True, dtype=None
            )
        return _to_local_csr(a, self.shape, dtype=None)

    def _extract_single_submatrix(
        self, a_csr: sparse.csr_matrix, k: int
    ) -> sparse.spmatrix | None:
        """Extracts subdomain ``k`` from ``a_csr``, applying view and direct CAP."""
        idx = self.local_overlapping.indices[k]
        if idx.size == 0:
            return None

        solver = self._solvers[k]
        fmt = solver.preferred_format
        solver_dtype = solver.matrix_dtype
        a_rows = a_csr[idx, :]
        a_k = a_rows[:, idx]
        del a_rows

        # Filter triangle before casting to complex and adding diagonal CAP
        # (since triu(A + D) == triu(A) + D for diagonal D), halving peak memory.
        view = solver.matrix_view
        if view == "upper":
            a_k = sparse.triu(a_k, format=fmt)
        elif view == "lower":
            a_k = sparse.tril(a_k, format=fmt)
        else:
            a_k = a_k.asformat(fmt)

        a_k = a_k.astype(solver_dtype, copy=False)

        if self.cap_strength != 0.0 and not self.woodbury_cap:
            if not xp.issubdtype(solver_dtype, xp.complexfloating):
                raise ValueError(
                    "Direct (non-Woodbury) CAP requires a complex solver "
                    f"matrix_dtype, got {solver_dtype}. Pass woodbury_cap=True "
                    "or use a complex solver."
                )
            cap = sparse.diags(
                1j * self.cap_strength * self._cap_ramps[k],
                format=fmt,
                dtype=solver_dtype,
            )
            a_k = (a_k + cap).asformat(fmt)
            del cap

        a_k.sort_indices()
        if fmt == "csr":
            a_k.indptr = a_k.indptr.astype(xp.int32, copy=False)
            a_k.indices = a_k.indices.astype(xp.int32, copy=False)

        return a_k

    def _extract_submatrices(
        self, a: sparse.spmatrix | DCSX
    ) -> list[sparse.spmatrix | None]:
        """Redistributes ``a``, extracts subdomain matrices, and optionally adds CAP."""
        a_csr = self._redistribute_base(a)
        submatrices: list[sparse.spmatrix | None] = [
            self._extract_single_submatrix(a_csr, k)
            for k in range(len(self.local_overlapping.indices))
        ]
        del a_csr
        return submatrices

    @profiler.profile(label="SchwarzPreconditioner: analyze", level="default")
    def analyze(self, a: sparse.spmatrix | DCSX | LowRankOperator) -> None:
        """Extracts subdomain sparsity patterns and runs symbolic analysis.

        Calling ``analyze`` caches the subdomain sparsity templates (keeping
        ``indptr`` and ``indices`` buffers pinned for solvers such as cuDSS),
        invalidates any previous numerical factorization, and sets
        :attr:`is_analyzed` to ``True``.

        Parameters
        ----------
        a : sparse.spmatrix, DCSX, or LowRankOperator
            System matrix. In serial mode, the full matrix of shape
            ``(n_orbitals, n_orbitals)``. In distributed mode, the local
            row-block slice of shape ``(n_local_rows, n_orbitals)``. If
            ``DCSX``, it must be full (``symmetry=None``) and allocated.
            If ``LowRankOperator``, symbolic analysis is performed on
            ``a.base``.

        """
        a_base, _ = self._unwrap_matrix(a)
        submatrices = self._extract_submatrices(a_base)
        for k, a_k in enumerate(submatrices):
            if a_k is None:
                continue
            self._solvers[k].analyze(a_k)

        self._submatrices = submatrices
        self._is_analyzed = True
        self._is_factorized = False

    @profiler.profile(label="SchwarzPreconditioner: factorize", level="default")
    def factorize(self, a: sparse.spmatrix | DCSX | LowRankOperator) -> None:
        """Updates subdomain numerical values and runs numerical factorization.

        Requires :meth:`analyze` to have been called first on a matrix with
        the same subdomain sparsity patterns. Updates ``data`` on the cached
        subdomain templates in place so ``indptr`` and ``indices`` device
        buffer addresses remain unchanged for symbolic analysis reuse.

        Parameters
        ----------
        a : sparse.spmatrix, DCSX, or LowRankOperator
            System matrix with the same sparsity pattern as in
            :meth:`analyze`.

        """
        if not self._is_analyzed or self._submatrices is None:
            raise RuntimeError(
                "SchwarzPreconditioner must be analyzed before factorizing. "
                "Call analyze(a) first."
            )

        # Release stale Woodbury buffers from any previous factorization before
        # extracting new submatrices to reduce peak GPU memory.
        self.clear_woodbury_state()

        a_base, global_update = self._unwrap_matrix(a)
        a_csr = self._redistribute_base(a_base)

        # Stream one subdomain at a time so we never hold all new submatrices
        # simultaneously alongside self._submatrices and a_csr.
        with profiler.profile_range(
            label="SchwarzPreconditioner: extract_submatrices", level="debug"
        ):
            for k in range(len(self.local_overlapping.indices)):
                a_k = self._extract_single_submatrix(a_csr, k)
                if a_k is None:
                    continue
                cached = self._submatrices[k]
                if cached is None or not _same_sparsity_pattern(cached, a_k):
                    del a_k, a_csr
                    raise ValueError(
                        f"Subdomain {k} sparsity pattern changed since analyze(). "
                        "Call analyze(a) again before factorizing."
                    )
                cached.data = a_k.data
                del a_k

        del a_csr

        for k, cached in enumerate(self._submatrices):
            if cached is None:
                continue
            update_k = self._subdomain_update(k, global_update)
            output_rows = (
                slice(0, self.local_overlapping.n_core(k))
                if self.mode == "ras"
                else None
            )
            self._solvers[k].factorize(cached, update=update_k, output_rows=output_rows)

        self._is_factorized = True

    @profiler.profile(label="SchwarzPreconditioner: preprocess", level="default")
    def preprocess(self, a: sparse.spmatrix | DCSX | LowRankOperator) -> None:
        """Extracts subdomain matrices, analyzes if needed, and factorizes.

        Convenience method combining :meth:`analyze` and :meth:`factorize`
        in a single matrix redistribution/extraction pass. If the
        preconditioner has already been analyzed and a subdomain's sparsity
        pattern is unchanged, symbolic analysis is reused automatically.

        Parameters
        ----------
        a : sparse.spmatrix, DCSX, or LowRankOperator
            System matrix. In serial mode, the full matrix of shape
            ``(n_orbitals, n_orbitals)``. In distributed mode, the local
            row-block slice of shape ``(n_local_rows, n_orbitals)``. If
            ``DCSX``, it must be full (``symmetry=None``) and allocated.

        """
        # Release stale Woodbury buffers from any previous factorization before
        # extracting new submatrices to reduce peak GPU memory.
        self.clear_woodbury_state()

        a_base, global_update = self._unwrap_matrix(a)
        n_local = len(self.local_overlapping.indices)
        if self._submatrices is None:
            self._submatrices = [None] * n_local

        a_csr = self._redistribute_base(a_base)
        needs_analyze: list[bool] = [False] * n_local
        for k in range(n_local):
            a_k = self._extract_single_submatrix(a_csr, k)
            if a_k is None:
                self._submatrices[k] = None
                continue

            cached = self._submatrices[k]
            if (
                self._is_analyzed
                and cached is not None
                and _same_sparsity_pattern(cached, a_k)
            ):
                cached.data = a_k.data
                del a_k
            else:
                self._submatrices[k] = a_k
                needs_analyze[k] = True

        del a_csr

        for k, cached in enumerate(self._submatrices):
            if cached is None:
                continue

            update_k = self._subdomain_update(k, global_update)
            output_rows = (
                slice(0, self.local_overlapping.n_core(k))
                if self.mode == "ras"
                else None
            )
            if needs_analyze[k]:
                self._solvers[k].analyze(cached)
            self._solvers[k].factorize(cached, update=update_k, output_rows=output_rows)

        self._is_analyzed = True
        self._is_factorized = True

    @profiler.profile(label="SchwarzPreconditioner: apply", level="debug")
    def _apply(self, x: NDArray) -> NDArray:
        if not self._is_factorized or self._submatrices is None:
            raise RuntimeError(
                "SchwarzPreconditioner must be factorized (or preprocessed) "
                "before applying."
            )

        x = xp.asarray(x, dtype=self.dtype)
        is_1d = x.ndim == 1
        x_2d = x[:, None] if is_1d else x
        if x_2d.shape[1] == 0:
            return xp.empty((self.shape[0], 0), dtype=self.dtype)

        if self.redistributor is not None:
            x_work = self.redistributor.gather_to_local(x_2d)
        else:
            x_work = x_2d

        y_work = xp.zeros(x_work.shape, dtype=self.dtype)

        for k, idx in enumerate(self.local_overlapping.indices):
            if self._submatrices[k] is None:
                continue

            z_k = self._solvers[k].solve(x_work[idx])
            if z_k.ndim == 1:
                z_k = z_k[:, None]

            if self.mode == "ras":
                n_core = self.local_overlapping.n_core(k)
                if n_core > 0:
                    y_work[idx[:n_core]] = z_k
            else:
                y_work[idx] += self.local_overlapping.weights[k][:, None] * z_k

        if self.redistributor is not None:
            scatter_mode = "core" if self.mode == "ras" else "sum"
            y = self.redistributor.scatter_from_local(y_work, mode=scatter_mode)
        else:
            y = y_work

        return y[:, 0] if is_1d else y

    def clear_woodbury_state(self) -> None:
        """Releases Woodbury ``W`` and capacitance buffers while preserving analysis."""
        for solver in self._solvers:
            solver.clear_woodbury_state()
        self._is_factorized = False

    def reset(self) -> None:
        """Resets symbolic analysis and factorization state without closing solvers."""
        for solver in self._solvers:
            solver.reset()
        self._submatrices = None
        self._is_analyzed = False
        self._is_factorized = False

    def get_memory_info(self) -> dict[str, Any]:
        """Returns memory and factorization statistics across local subdomains."""
        n_local_domains = 0
        sub_n_sum = 0
        sub_n_max = 0
        sub_nnz_sum = 0
        submatrix_bytes = 0

        lu_nnz_sum = 0
        has_lu_nnz = False
        factor_flops_sum = 0
        has_factor_flops = False
        woodbury_factor_flops_sum = 0.0
        trsv_flops_per_col = 0.0
        woodbury_solve_flops_per_col = 0.0
        cudss_perm_sum = 0
        cudss_peak_est = 0
        has_cudss_est = False

        woodbury_rank_sum = 0
        woodbury_rank_max = 0
        woodbury_w_bytes = 0
        woodbury_k_lu_bytes = 0
        woodbury_update_bytes = 0
        woodbury_total_bytes = 0

        solver_dtype = (
            str(self._solvers[0].matrix_dtype) if self._solvers else str(self.dtype)
        )
        solver_is_complex = (
            bool(xp.issubdtype(self._solvers[0].matrix_dtype, xp.complexfloating))
            if self._solvers
            else bool(xp.issubdtype(self.dtype, xp.complexfloating))
        )
        solver_property = (
            self._solvers[0].matrix_property if self._solvers else "general"
        )
        solver_view = self._solvers[0].matrix_view if self._solvers else "full"

        running_perm = 0
        for k, solver in enumerate(self._solvers):
            a_k = self._submatrices[k] if self._submatrices is not None else None
            if a_k is not None:
                n_local_domains += 1
                n_k = int(a_k.shape[0])
                sub_n_sum += n_k
                if n_k > sub_n_max:
                    sub_n_max = n_k
                sub_nnz_sum += int(a_k.nnz)
                submatrix_bytes += int(a_k.data.nbytes)
                if hasattr(a_k, "indices"):
                    submatrix_bytes += int(a_k.indices.nbytes)
                if hasattr(a_k, "indptr"):
                    submatrix_bytes += int(a_k.indptr.nbytes)
                if hasattr(a_k, "row"):
                    submatrix_bytes += int(a_k.row.nbytes + a_k.col.nbytes)

            wb_info = solver.get_memory_info()
            rank_k = int(wb_info["rank"])
            woodbury_rank_sum += rank_k
            if rank_k > woodbury_rank_max:
                woodbury_rank_max = rank_k
            woodbury_w_bytes += int(wb_info["w_bytes"])
            woodbury_k_lu_bytes += int(wb_info["k_lu_bytes"])
            woodbury_update_bytes += int(wb_info["update_bytes"])
            woodbury_total_bytes += int(wb_info["total_woodbury_bytes"])

            base_info = wb_info["base_solver_info"]
            is_sym_prop = solver.matrix_property in (
                "symmetric_indefinite",
                "symmetric_positive_definite",
                "hermitian_indefinite",
                "hermitian_positive_definite",
            )
            view_mult = (
                2 if (solver.matrix_view in ("upper", "lower") or is_sym_prop) else 1
            )
            solver_is_cplx = bool(
                xp.issubdtype(solver.matrix_dtype, xp.complexfloating)
            )
            precond_is_cplx = bool(xp.issubdtype(self.dtype, xp.complexfloating))
            # FLOPs per FMA: real*real=2, real*complex(real-aware)=4, complex*complex=8.
            trsv_fma = 8 if solver_is_cplx else (4 if precond_is_cplx else 2)
            wb_fma = 8 if precond_is_cplx else 2

            lu_nnz_k = 0
            if "lu_nnz" in base_info:
                has_lu_nnz = True
                lu_nnz_k = int(base_info["lu_nnz"])
                lu_nnz_sum += lu_nnz_k
                trsv_flops_per_col += float(view_mult * trsv_fma * lu_nnz_k)
            if "factor_flops" in base_info:
                has_factor_flops = True
                factor_flops_sum += int(base_info["factor_flops"])

            if rank_k > 0:
                v_nnz_k = int(wb_info.get("v_nnz", 0))
                w_nrows_k = int(wb_info.get("w_nrows", 0))
                # Woodbury factorize: W = A0^-1 U (trsv for rank_k cols) + V@W + lu_factor(K).
                woodbury_factor_flops_sum += (
                    float(view_mult * trsv_fma * lu_nnz_k * rank_k)
                    + float(wb_fma * v_nnz_k * rank_k)
                    + float((wb_fma / 3.0) * (rank_k**3))
                )
                # Woodbury solve per col: V@y + lu_solve(K, Vy) + W@t.
                woodbury_solve_flops_per_col += float(
                    wb_fma * (v_nnz_k + rank_k * rank_k + w_nrows_k * rank_k)
                )
            if "cudss_perm_dev_bytes" in base_info:
                has_cudss_est = True
                perm_k = int(base_info["cudss_perm_dev_bytes"])
                peak_k = int(base_info.get("cudss_peak_dev_bytes", perm_k))
                cudss_peak_est = max(cudss_peak_est, running_perm + peak_k)
                running_perm += perm_k
                cudss_perm_sum += perm_k

        cap_ramps_bytes = sum(int(r.nbytes) for r in self._cap_ramps)

        return {
            "n_local_domains": n_local_domains,
            "n_total_domains": int(self.overlapping.n_domains),
            "solver_dtype": solver_dtype,
            "solver_is_complex": solver_is_complex,
            "solver_property": solver_property,
            "solver_view": solver_view,
            "submatrix_n_sum": sub_n_sum,
            "submatrix_n_max": sub_n_max,
            "submatrix_nnz_sum": sub_nnz_sum,
            "submatrix_bytes": submatrix_bytes,
            "lu_nnz_sum": lu_nnz_sum if has_lu_nnz else None,
            "factor_flops_sum": factor_flops_sum if has_factor_flops else None,
            "woodbury_factor_flops_sum": woodbury_factor_flops_sum,
            "trsv_flops_per_col": trsv_flops_per_col,
            "woodbury_solve_flops_per_col": woodbury_solve_flops_per_col,
            "fill_in_ratio": (
                (lu_nnz_sum / sub_nnz_sum)
                if (has_lu_nnz and sub_nnz_sum > 0)
                else float("nan")
            ),
            "cudss_perm_dev_bytes_sum": cudss_perm_sum if has_cudss_est else None,
            "cudss_peak_dev_bytes_est": cudss_peak_est if has_cudss_est else None,
            "woodbury_rank_sum": woodbury_rank_sum,
            "woodbury_rank_max": woodbury_rank_max,
            "woodbury_w_bytes": woodbury_w_bytes,
            "woodbury_k_lu_bytes": woodbury_k_lu_bytes,
            "woodbury_update_bytes": woodbury_update_bytes,
            "woodbury_total_bytes": woodbury_total_bytes,
            "cap_ramps_bytes": cap_ramps_bytes,
        }

    def close(self) -> None:
        """Releases all subdomain solver resources and cached submatrices."""
        for solver in self._solvers:
            solver.close()
        self._submatrices = None
        self._is_analyzed = False
        self._is_factorized = False

    def __enter__(self) -> Self:
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()

    def _matvec(self, x: NDArray) -> NDArray:
        return self._apply(x)

    def _matmat(self, x: NDArray) -> NDArray:
        return self._apply(x)
