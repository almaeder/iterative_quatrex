# Copyright (c) 2024-2026 ETH Zurich and the authors of the qtmg package.

"""Coarse-space Galerkin / Petrov-Galerkin preconditioner."""

from collections.abc import Callable
from typing import Self

from qtmg.basis.basis import CoarseBasis
from qtmg.redistribution.redistribution import (
    _all_gather_rows,
    _all_reduce_sum,
    _build_row_gather_info,
    _to_local_csr,
)
from qttools import NDArray, sparse, xp
from qttools.comm.comm import _SubCommunicator
from qttools.datastructures.dcsx import DCSX
from qttools.profiling import Profiler
from qttools.wave_function_solver.solver import WFSolver

if sparse.__name__ == "cupyx.scipy.sparse":
    from cupyx.scipy.sparse.linalg import LinearOperator
else:
    from scipy.sparse.linalg import LinearOperator

_RESTRICTION_MODES = ("galerkin", "transpose", "least_squares")
# Bound dense buffer size during SpMM projection and avoid cupyx SpGEMM silent failures on large nnz.
_PROJECTION_CHUNK_SIZE = 64

profiler = Profiler()


def _same_sparsity_pattern(a: sparse.spmatrix, b: sparse.spmatrix) -> bool:
    """Checks whether two sorted CSR/CSC matrices share the same sparsity pattern."""
    return (
        a.shape == b.shape
        and a.nnz == b.nnz
        and bool(xp.array_equal(a.indptr, b.indptr))
        and bool(xp.array_equal(a.indices, b.indices))
    )


class CoarsePreconditioner(LinearOperator):
    """Coarse-space correction operator :math:`M_c^{-1} = P A_c^{-1} R`.

    Projects the fine system matrix :math:`A` onto a coarse subspace
    spanned by the columns of :math:`P \\in \\mathbb{C}^{N \\times N_c}`
    as :math:`A_c = R A P`, factorizes :math:`A_c` via a
    :class:`~qttools.wave_function_solver.solver.WFSolver`, and exposes
    :math:`M_c^{-1} = P A_c^{-1} R` as a ``LinearOperator`` compatible
    with :class:`~qtmg.gmres.gmres.BlockGMRES` and two-level
    preconditioner pipelines (e.g., combined with
    :class:`~qtmg.schwarz.schwarz.SchwarzPreconditioner`).

    Parameters
    ----------
    basis : CoarseBasis or sparse.spmatrix
        Coarse basis (or raw sparse prolongation matrix :math:`P` of
        shape ``(n_orbitals, n_coarse)``).
    solver : WFSolver or Callable[[], WFSolver]
        A ``WFSolver`` instance or zero-argument factory (such as
        ``SuperLU``) used to factorize and solve the coarse system
        :math:`A_c y_c = r_c`.
    restriction : sparse.spmatrix or str, optional
        How the restriction operator :math:`R` of shape
        ``(n_coarse, n_orbitals)`` is defined:

        - ``"galerkin"`` (default): Hermitian adjoint :math:`R = P^H`.
        - ``"transpose"``: Unconjugated transpose :math:`R = P^T`
          (preserves complex symmetry when :math:`A = A^T`).
        - ``"least_squares"``: Least-squares Petrov-Galerkin (LSPG) with
          :math:`R = (A P)^H`, forming the normal equations
          :math:`A_c = (A P)^H (A P)` during :meth:`preprocess`.
        - A custom sparse matrix :math:`R = W^H` of shape
          ``(n_coarse, n_orbitals)`` for general Petrov-Galerkin
          projection.
    dtype : data-type, optional
        Operator and coarse-matrix data type. Default is
        ``xp.complex128``.
    comm : _SubCommunicator, optional
        Subcommunicator for row-distributed execution. If ``None`` and
        ``basis`` is a distributed :class:`CoarseBasis`, inherits
        ``basis.comm``.

    """

    def __init__(
        self,
        basis: CoarseBasis | sparse.spmatrix,
        solver: WFSolver | Callable[[], WFSolver],
        *,
        restriction: sparse.spmatrix | str = "galerkin",
        dtype=xp.complex128,
        comm: _SubCommunicator | None = None,
    ) -> None:
        if isinstance(basis, CoarseBasis):
            prolongation = basis.prolongation
            if comm is not None and basis.comm is not None and comm is not basis.comm:
                raise ValueError("Provided 'comm' does not match basis.comm.")
            resolved_comm = comm if comm is not None else basis.comm
        elif sparse.issparse(basis):
            prolongation = basis
            resolved_comm = comm
        else:
            raise TypeError("basis must be a CoarseBasis instance or a sparse matrix.")

        if prolongation.ndim != 2:
            raise ValueError(
                f"Prolongation matrix must be 2D, got shape {prolongation.shape}."
            )

        if isinstance(solver, WFSolver):
            wf_solver = solver
        elif callable(solver):
            wf_solver = solver()
            if not isinstance(wf_solver, WFSolver):
                raise TypeError("solver factory must return a WFSolver instance.")
        else:
            raise TypeError(
                "solver must be a WFSolver instance or a callable returning one."
            )

        self._dtype = xp.dtype(dtype)
        n_local_rows, n_coarse = prolongation.shape
        super().__init__(dtype=self._dtype, shape=(n_local_rows, n_local_rows))

        self.comm: _SubCommunicator | None = resolved_comm
        self._is_distributed = resolved_comm is not None and resolved_comm.size > 1
        if self._is_distributed:
            assert resolved_comm is not None
            (
                self._row_counts,
                self._n_global,
                self._uniform_rows,
                self._gather_mask,
            ) = _build_row_gather_info(n_local_rows, resolved_comm)
        else:
            self._row_counts = None
            self._n_global = int(n_local_rows)
            self._uniform_rows = True
            self._gather_mask = None

        self._n_coarse = int(n_coarse)
        self._prolongation = prolongation.astype(self._dtype).tocsc()
        self._solver = wf_solver

        if isinstance(restriction, str):
            if restriction not in _RESTRICTION_MODES:
                raise ValueError(
                    f"restriction must be one of {_RESTRICTION_MODES} or a "
                    f"sparse matrix, got '{restriction}'."
                )
            self._restriction_mode: str = restriction
            if restriction == "galerkin":
                self._restriction: sparse.csr_matrix | None = (
                    self._prolongation.conj().T.tocsr()
                )
            elif restriction == "transpose":
                self._restriction = self._prolongation.T.tocsr()
            else:  # "least_squares": built in preprocess(a)
                self._restriction = None
        elif sparse.issparse(restriction):
            if restriction.shape != (n_coarse, n_local_rows):
                raise ValueError(
                    f"Expected restriction of shape {(n_coarse, n_local_rows)}, "
                    f"got {restriction.shape}."
                )
            self._restriction_mode = "custom"
            self._restriction = restriction.astype(self._dtype).tocsr()
        else:
            raise TypeError("restriction must be a mode string or a sparse matrix.")

        self._coarse_matrix: sparse.csc_matrix | None = None
        self._coarse_solver_matrix: sparse.spmatrix | None = None
        self._is_analyzed: bool = False
        self._is_factorized: bool = False

    @property
    def is_analyzed(self) -> bool:
        """Whether symbolic analysis has been completed for the coarse solver."""
        return self._is_analyzed

    @property
    def is_factorized(self) -> bool:
        """Whether numerical factorization has been completed for the coarse solver."""
        return self._is_factorized

    @property
    def n_coarse(self) -> int:
        """Dimension of the coarse space."""
        return self._n_coarse

    @property
    def prolongation(self) -> sparse.csc_matrix:
        """Global sparse prolongation matrix :math:`P`."""
        return self._prolongation

    @property
    def restriction(self) -> sparse.csr_matrix | None:
        """Global sparse restriction matrix :math:`R` (available after analyze/preprocess for LSPG)."""
        return self._restriction

    @property
    def coarse_matrix(self) -> sparse.csc_matrix | None:
        """Projected coarse operator :math:`A_c = R A P`, or ``None`` before analyze/preprocess."""
        return self._coarse_matrix

    def _project_coarse_matrix(
        self, a: sparse.spmatrix | DCSX | LinearOperator
    ) -> tuple[sparse.csc_matrix, sparse.spmatrix | None]:
        """Projects ``A_c = R A P`` and formats it for the coarse direct solver."""
        expected_shape = (self.shape[0], self._n_global)
        if isinstance(a, LinearOperator):
            if a.shape != expected_shape:
                raise ValueError(
                    f"Expected local operator of shape {expected_shape}, got {a.shape}."
                )
            a_op: sparse.spmatrix | LinearOperator = a
        else:
            a_op = _to_local_csr(a, expected_shape, dtype=self._dtype)

        if self._n_coarse == 0:
            return sparse.csc_matrix((0, 0), dtype=self._dtype), None

        a_takes_local = isinstance(a_op, DCSX) or bool(
            getattr(a_op, "is_distributed_input", False)
        )

        with profiler.profile_range(
            label="CoarsePreconditioner: project", level="default"
        ):
            if self._restriction_mode == "least_squares":
                ap_local = xp.empty((self.shape[0], self._n_coarse), dtype=self._dtype)
                for j0 in range(0, self._n_coarse, _PROJECTION_CHUNK_SIZE):
                    j1 = min(j0 + _PROJECTION_CHUNK_SIZE, self._n_coarse)
                    p_chunk = self._prolongation[:, j0:j1].toarray()
                    if self._is_distributed and not a_takes_local:
                        assert self.comm is not None
                        p_chunk = _all_gather_rows(
                            p_chunk, self.comm, self._uniform_rows, self._gather_mask
                        )
                    ap_local[:, j0:j1] = (a_op @ p_chunk).astype(
                        self._dtype, copy=False
                    )
                self._restriction = sparse.csr_matrix(ap_local.conj().T)
                a_c_dense = ap_local.conj().T @ ap_local
                if self._is_distributed:
                    a_c_dense = _all_reduce_sum(a_c_dense, self.comm)
                a_c = sparse.csc_matrix(a_c_dense)
            else:
                assert self._restriction is not None
                a_c_dense = xp.empty(
                    (self._n_coarse, self._n_coarse), dtype=self._dtype
                )
                for j0 in range(0, self._n_coarse, _PROJECTION_CHUNK_SIZE):
                    j1 = min(j0 + _PROJECTION_CHUNK_SIZE, self._n_coarse)
                    p_chunk = self._prolongation[:, j0:j1].toarray()
                    if self._is_distributed and not a_takes_local:
                        assert self.comm is not None
                        p_chunk = _all_gather_rows(
                            p_chunk, self.comm, self._uniform_rows, self._gather_mask
                        )
                    ap_chunk = (a_op @ p_chunk).astype(self._dtype, copy=False)
                    a_c_dense[:, j0:j1] = self._restriction @ ap_chunk
                if self._is_distributed:
                    a_c_dense = _all_reduce_sum(a_c_dense, self.comm)
                a_c = sparse.csc_matrix(a_c_dense)

        fmt = self._solver.preferred_format
        a_c_solver = a_c.asformat(fmt)
        a_c_solver.sort_indices()
        if fmt == "csr":
            a_c_solver.indptr = a_c_solver.indptr.astype(xp.int32, copy=False)
            a_c_solver.indices = a_c_solver.indices.astype(xp.int32, copy=False)

        return a_c, a_c_solver

    @profiler.profile(label="CoarsePreconditioner: analyze", level="default")
    def analyze(self, a: sparse.spmatrix | DCSX | LinearOperator) -> None:
        """Projects :math:`A_c = R A P` and runs symbolic analysis on the coarse solver.

        Caches the coarse sparsity template (keeping ``indptr`` and
        ``indices`` buffers pinned for solvers such as cuDSS),
        invalidates any previous numerical factorization, and sets
        :attr:`is_analyzed` to ``True``.

        Parameters
        ----------
        a : sparse.spmatrix or DCSX
            Fine-grid system matrix of shape ``(n_orbitals, n_orbitals)``
            in serial mode, or local row-block slice of shape
            ``(n_local_rows, n_orbitals)`` in distributed mode.

        """
        a_c, a_c_solver = self._project_coarse_matrix(a)
        if a_c_solver is not None:
            self._solver.analyze(a_c_solver)

        self._coarse_matrix = a_c
        self._coarse_solver_matrix = a_c_solver
        self._is_analyzed = True
        self._is_factorized = False

    @profiler.profile(label="CoarsePreconditioner: factorize", level="default")
    def factorize(self, a: sparse.spmatrix | DCSX | LinearOperator) -> None:
        """Projects :math:`A_c = R A P`, updates values, and runs numerical factorization.

        Requires :meth:`analyze` to have been called first on a fine
        matrix producing the same coarse sparsity pattern. Updates
        ``data`` on the cached coarse matrix template in place so
        ``indptr`` and ``indices`` buffer addresses remain unchanged for
        symbolic analysis reuse.

        Parameters
        ----------
        a : sparse.spmatrix or DCSX
            Fine-grid system matrix of shape ``(n_orbitals, n_orbitals)``
            in serial mode, or local row-block slice of shape
            ``(n_local_rows, n_orbitals)`` in distributed mode.

        """
        if not self._is_analyzed:
            raise RuntimeError(
                "CoarsePreconditioner must be analyzed before factorizing. "
                "Call analyze(a) first."
            )

        a_c, a_c_solver = self._project_coarse_matrix(a)
        if a_c_solver is not None:
            cached = self._coarse_solver_matrix
            if cached is None or not _same_sparsity_pattern(cached, a_c_solver):
                raise ValueError(
                    "Coarse matrix sparsity pattern changed since analyze(). "
                    "Call analyze(a) again before factorizing."
                )
            cached.data = a_c_solver.data
            self._solver.factorize(cached)

        self._coarse_matrix = a_c
        self._is_factorized = True

    @profiler.profile(label="CoarsePreconditioner: preprocess", level="default")
    def preprocess(self, a: sparse.spmatrix | DCSX | LinearOperator) -> None:
        """Projects :math:`A_c = R A P`, analyzes if needed, and factorizes.

        Convenience method combining :meth:`analyze` and :meth:`factorize`
        in a single projection pass. If the preconditioner has already been
        analyzed and the coarse sparsity pattern is unchanged, symbolic
        analysis is reused automatically.

        Parameters
        ----------
        a : sparse.spmatrix or DCSX
            Fine-grid system matrix of shape ``(n_orbitals, n_orbitals)``
            in serial mode, or local row-block slice of shape
            ``(n_local_rows, n_orbitals)`` in distributed mode.

        """
        a_c, a_c_solver = self._project_coarse_matrix(a)
        if a_c_solver is not None:
            cached = self._coarse_solver_matrix
            with profiler.profile_range(
                label="CoarsePreconditioner: factorize", level="default"
            ):
                if (
                    self._is_analyzed
                    and cached is not None
                    and _same_sparsity_pattern(cached, a_c_solver)
                ):
                    cached.data = a_c_solver.data
                    self._solver.factorize(cached)
                else:
                    self._solver.analyze(a_c_solver)
                    self._solver.factorize(a_c_solver)
                    self._coarse_solver_matrix = a_c_solver

        self._coarse_matrix = a_c
        self._is_analyzed = True
        self._is_factorized = True

    @profiler.profile(label="CoarsePreconditioner: apply", level="debug")
    def _apply(self, x: NDArray) -> NDArray:
        if not self._is_factorized or self._coarse_matrix is None:
            raise RuntimeError(
                "CoarsePreconditioner must be factorized (or preprocessed) "
                "before applying."
            )

        x = xp.asarray(x, dtype=self._dtype)
        is_1d = x.ndim == 1
        x_2d = x[:, None] if is_1d else x
        if x_2d.shape[1] == 0:
            return xp.empty((self.shape[0], 0), dtype=self._dtype)
        if self._n_coarse == 0:
            return xp.zeros_like(x)

        assert self._restriction is not None
        r_c = self._restriction @ x_2d
        if self._is_distributed:
            r_c = _all_reduce_sum(r_c, self.comm)
        y_c = self._solver.solve(r_c)
        if y_c.ndim == 1:
            y_c = y_c[:, None]
        y = self._prolongation @ y_c
        return y[:, 0] if is_1d else y

    def reset(self) -> None:
        """Resets symbolic analysis and factorization state without closing solver."""
        self._solver.reset()
        self._coarse_matrix = None
        self._coarse_solver_matrix = None
        if self._restriction_mode == "least_squares":
            self._restriction = None
        self._is_analyzed = False
        self._is_factorized = False

    def close(self) -> None:
        """Releases coarse solver resources and cached coarse matrix."""
        self._solver.close()
        self._coarse_matrix = None
        self._coarse_solver_matrix = None
        if self._restriction_mode == "least_squares":
            self._restriction = None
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
