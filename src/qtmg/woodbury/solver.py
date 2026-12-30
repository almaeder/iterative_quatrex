# Copyright (c) 2024-2026 ETH Zurich and the authors of the qtmg package.

"""Sherman-Morrison-Woodbury solver wrapping a base ``WFSolver``."""

from typing import Any, Self

from qtmg.woodbury.low_rank import LowRankUpdate, _complex_dtype_for_real
from qttools import NDArray, sparse, xp
from qttools.profiling import Profiler
from qttools.wave_function_solver.solver import WFSolver

if xp.__name__ == "cupy":
    from cupyx.scipy import linalg as dense_linalg
else:
    from scipy import linalg as dense_linalg

profiler = Profiler()


def _safe_matmul(v: sparse.spmatrix | NDArray, x: NDArray) -> NDArray:
    """Computes ``v @ x`` with matched dtypes for sparse/dense CuPy/SciPy compatibility."""
    common_dtype = xp.result_type(v.dtype, x.dtype)
    v_use = v if v.dtype == common_dtype else v.astype(common_dtype)
    x_use = x if x.dtype == common_dtype else x.astype(common_dtype)
    return v_use @ x_use


def _real_aware_dense_matmul(w: NDArray, t: NDArray) -> NDArray:
    """Computes ``w @ t`` using real arithmetic when ``w`` is real and ``t`` is complex.

    Preserves ``w``'s floating precision (casting the smaller ``t`` operand to
    match ``w`` when ``w`` is lower precision, e.g. ``float32`` / ``complex64``)
    to avoid upcasting a large ``W`` buffer during mixed-precision solves.
    """
    if xp.issubdtype(w.dtype, xp.floating) and xp.iscomplexobj(t):
        is_1d = t.ndim == 1
        t_2d = t[:, None] if is_1d else t
        real_dtype = xp.dtype(w.dtype)
        cplx_dtype = _complex_dtype_for_real(real_dtype)
        t_real = xp.ascontiguousarray(t_2d.astype(cplx_dtype, copy=False)).view(
            real_dtype
        )
        y_real = w @ t_real
        y = xp.ascontiguousarray(y_real, dtype=real_dtype).view(cplx_dtype)
        return y[:, 0] if is_1d else y
    if xp.iscomplexobj(w) or not xp.iscomplexobj(t):
        t_cast = t.astype(w.dtype, copy=False)
        return w @ t_cast
    return w @ t


def real_aware_solve(solver: WFSolver, b: NDArray) -> NDArray:
    """Solves :math:`A_0 x = b` using real arithmetic when ``solver`` is real.

    When ``solver.matrix_dtype`` is real floating and ``b`` is complex,
    views ``b`` of shape ``(n, p)`` as a real array of shape ``(n, 2 * p)``
    in ``solver.matrix_dtype``, calls ``solver.solve``, and views the result
    back as the matching complex dtype (``complex64`` for ``float32``,
    ``complex128`` for ``float64``).

    Parameters
    ----------
    solver : WFSolver
        Factorized base wave-function solver.
    b : NDArray
        Right-hand side vector of shape ``(n,)`` or matrix of shape
        ``(n, p)``.

    Returns
    -------
    NDArray
        Solution array with the same shape as ``b`` in ``solver``'s
        precision.

    """
    b_arr = xp.asarray(b)
    solver_dtype = xp.dtype(solver.matrix_dtype)
    if xp.issubdtype(solver_dtype, xp.floating) and xp.iscomplexobj(b_arr):
        is_1d = b_arr.ndim == 1
        b_2d = b_arr[:, None] if is_1d else b_arr
        target_cplx = _complex_dtype_for_real(solver_dtype)
        if b_2d.shape[1] == 0:
            return xp.empty((b_2d.shape[0], 0), dtype=target_cplx)
        b_real = xp.ascontiguousarray(b_2d.astype(target_cplx, copy=False)).view(
            solver_dtype
        )
        x_real = solver.solve(b_real)
        if x_real.ndim == 1:
            x_real = x_real[:, None]
        x_real = xp.ascontiguousarray(x_real, dtype=solver_dtype)
        x = x_real.view(target_cplx)
        return x[:, 0] if is_1d else x

    b_cast = b_arr.astype(solver_dtype, copy=False)
    return solver.solve(b_cast)


class WoodburySolver:
    """Solves :math:`(A_0 + U C V) x = b` via the Woodbury matrix identity.

    Wraps an underlying :class:`~qttools.wave_function_solver.solver.WFSolver`
    for the bare matrix :math:`A_0` and applies a rank-:math:`r`
    :class:`LowRankUpdate` :math:`\\Delta A = U C V`:

    .. math::

        (A_0 + U C V)^{-1} b = A_0^{-1} b - W K^{-1} (V A_0^{-1} b),
        \\quad W = A_0^{-1} U,
        \\quad K = C^{-1} + V W.

    Symbolic analysis (:meth:`analyze`) depends only on :math:`A_0` and is
    reused across factorizations even when the rank or sparsity of the
    low-rank update changes.

    Parameters
    ----------
    base_solver : WFSolver
        Direct solver instance for the unperturbed matrix :math:`A_0`.
    rhs_chunk_size : int, optional
        Maximum number of columns of ``U`` solved simultaneously when
        forming :math:`W = A_0^{-1} U`. Useful to bound temporary solver
        workspace when the update rank is large. ``None`` solves all
        columns in one call.

    """

    def __init__(
        self,
        base_solver: WFSolver,
        *,
        rhs_chunk_size: int | None = None,
    ) -> None:
        if not isinstance(base_solver, WFSolver):
            raise TypeError(
                f"base_solver must be a WFSolver instance, got {type(base_solver).__name__}."
            )
        if rhs_chunk_size is not None and rhs_chunk_size < 1:
            raise ValueError("rhs_chunk_size must be at least 1 or None.")

        self.base_solver: WFSolver = base_solver
        self.rhs_chunk_size: int | None = rhs_chunk_size

        self._update: LowRankUpdate | None = None
        self._w: NDArray | None = None
        self._k_lu: tuple[NDArray, NDArray] | None = None
        self._k_dtype: xp.dtype | None = None
        self._output_rows: slice | NDArray | None = None

    @property
    def preferred_format(self) -> str:
        """Preferred sparse format of the wrapped base solver."""
        return self.base_solver.preferred_format

    @property
    def matrix_dtype(self) -> xp.dtype:
        """Matrix data type of the wrapped base solver."""
        return self.base_solver.matrix_dtype

    @property
    def matrix_property(self) -> str:
        """Matrix symmetry/definiteness property of the wrapped base solver."""
        return self.base_solver.matrix_property

    @property
    def matrix_view(self) -> str:
        """Sparsity view (``'full'``, ``'upper'``, ``'lower'``) of the base solver."""
        return self.base_solver.matrix_view

    @property
    def is_analyzed(self) -> bool:
        """Whether symbolic analysis has been completed on ``base_solver``."""
        return self.base_solver.is_analyzed

    @property
    def is_factorized(self) -> bool:
        """Whether numerical factorization has been completed."""
        return self.base_solver.is_factorized

    @property
    def rank(self) -> int:
        """Rank of the currently active low-rank update (0 if none)."""
        return 0 if self._update is None else self._update.rank

    def clear_woodbury_state(self) -> None:
        """Releases Woodbury capacitance and ``W`` buffers without resetting analysis."""
        self._update = None
        self._w = None
        self._k_lu = None
        self._k_dtype = None
        self._output_rows = None

    @profiler.profile(label="WoodburySolver: analyze", level="debug")
    def analyze(self, a0: sparse.spmatrix) -> None:
        """Runs symbolic analysis on the bare matrix ``a0``."""
        self.clear_woodbury_state()
        self.base_solver.analyze(a0)

    def _compute_w_and_vw(
        self,
        update: LowRankUpdate,
        output_rows: slice | NDArray | None,
    ) -> tuple[NDArray, NDArray]:
        """Computes sliced ``W = (A_0^{-1} U)[output_rows, :]`` and ``V @ W``.

        When ``rhs_chunk_size`` is smaller than ``update.rank``, densifies ``U``
        and solves ``A_0^{-1} U`` in column chunks so neither the full dense
        ``U`` nor the full un-sliced ``W`` is materialized at once.
        """
        n, r = update.u.shape
        if self.rhs_chunk_size is None or r <= self.rhs_chunk_size:
            u_dense = update.u_as_dense()
            w = real_aware_solve(self.base_solver, u_dense)
            del u_dense
            if w.ndim == 1:
                w = w[:, None]
            vw = _safe_matmul(update.v, w)
            if output_rows is not None:
                # Explicitly copy so the full (n, r) buffer is freed when
                # output_rows is a slice view.
                w_out = xp.array(w[output_rows, :], copy=True, order="C")
                del w
            else:
                w_out = w
            return w_out, vw

        if output_rows is None:
            n_out = n
        elif isinstance(output_rows, slice):
            n_out = len(range(*output_rows.indices(n)))
        else:
            n_out = int(xp.asarray(output_rows).size)

        u_is_sparse = sparse.issparse(update.u)
        u_src = update.u.tocsc() if u_is_sparse else xp.asarray(update.u)
        solver_dtype = xp.dtype(self.base_solver.matrix_dtype)
        if xp.issubdtype(solver_dtype, xp.floating) and xp.issubdtype(
            update.u.dtype, xp.complexfloating
        ):
            w_dtype = _complex_dtype_for_real(solver_dtype)
        else:
            w_dtype = solver_dtype
        vw_dtype = xp.result_type(update.v.dtype, w_dtype)
        w_out = xp.empty((n_out, r), dtype=w_dtype)
        vw = xp.empty((r, r), dtype=vw_dtype)

        step = self.rhs_chunk_size
        for j0 in range(0, r, step):
            j1 = min(j0 + step, r)
            u_chunk = u_src[:, j0:j1].toarray() if u_is_sparse else u_src[:, j0:j1]
            w_chunk = real_aware_solve(self.base_solver, u_chunk)
            del u_chunk
            if w_chunk.ndim == 1:
                w_chunk = w_chunk[:, None]
            vw[:, j0:j1] = _safe_matmul(update.v, w_chunk)
            w_out[:, j0:j1] = (
                w_chunk[output_rows, :] if output_rows is not None else w_chunk
            )
            del w_chunk

        del u_src
        return w_out, vw

    @profiler.profile(label="WoodburySolver: factorize", level="debug")
    def factorize(
        self,
        a0: sparse.spmatrix,
        update: LowRankUpdate | None = None,
        *,
        output_rows: slice | NDArray | None = None,
    ) -> None:
        """Factorizes ``a0`` and precomputes the Woodbury capacitance factors.

        Parameters
        ----------
        a0 : sparse.spmatrix
            Bare system matrix of shape ``(n, n)`` matching
            ``base_solver.matrix_dtype``.
        update : LowRankUpdate, optional
            Square low-rank perturbation of shape ``(n, n)``. If ``None``
            or rank 0, no Woodbury correction is stored.
        output_rows : slice or NDArray, optional
            Optional subset of rows to return from :meth:`solve` (for
            example ``slice(0, n_core)`` in Restricted Additive Schwarz).
            When provided, ``W`` is sliced to ``W[output_rows, :]``
            immediately after forming :math:`K = C^{-1} + V W`, reducing
            memory and solve FLOPs.

        """
        self.clear_woodbury_state()
        self.base_solver.factorize(a0)
        self._output_rows = output_rows

        if update is None or update.rank == 0:
            return

        if update.shape != a0.shape:
            raise ValueError(
                f"update shape {update.shape} does not match a0 shape {a0.shape}."
            )

        with profiler.profile_range(
            label="WoodburySolver: compute_w_vw", level="debug"
        ):
            w_out, vw = self._compute_w_and_vw(update, output_rows)

        with profiler.profile_range(
            label="WoodburySolver: capacitance_lu", level="debug"
        ):
            # Form capacitance matrix K = C^{-1} + V @ W in place when dtype matches.
            c_inv = update.get_c_inv()
            k_dtype = xp.result_type(
                vw.dtype,
                c_inv.dtype if c_inv is not None else xp.float64,
            )
            k_mat = vw if vw.dtype == k_dtype else vw.astype(k_dtype)
            del vw
            r = update.rank
            if c_inv is None:
                diag_idx = xp.arange(r)
                k_mat[diag_idx, diag_idx] += 1.0
            elif c_inv.ndim == 1:
                diag_idx = xp.arange(r)
                k_mat[diag_idx, diag_idx] += c_inv.astype(k_dtype, copy=False)
            else:
                k_mat += c_inv.astype(k_dtype, copy=False)

            self._k_lu = dense_linalg.lu_factor(k_mat)
            self._k_dtype = k_dtype
            self._w = w_out
            self._update = update

    @profiler.profile(label="WoodburySolver: solve", level="debug")
    def solve(self, b: NDArray) -> NDArray:
        """Solves :math:`(A_0 + U C V) x = b` (optionally sliced to ``output_rows``)."""
        if not self.is_factorized:
            raise RuntimeError(
                "WoodburySolver must be factorized before solving. "
                "Call analyze(a0) and factorize(a0, update) first."
            )

        y = real_aware_solve(self.base_solver, b)
        if self._update is None:
            return y[self._output_rows] if self._output_rows is not None else y

        assert self._w is not None
        assert self._k_lu is not None
        assert self._k_dtype is not None

        is_1d = y.ndim == 1
        y_2d = y[:, None] if is_1d else y
        vy = _safe_matmul(self._update.v, y_2d)
        solve_dtype = xp.result_type(self._k_dtype, vy.dtype)
        # lu_solve requires matching dtype with the LU factors on CuPy.
        if solve_dtype == self._k_dtype:
            t = dense_linalg.lu_solve(self._k_lu, vy.astype(self._k_dtype, copy=False))
        else:
            # Base LU is real and vy is complex: solve real and imag parts separately.
            vy_c = vy.astype(solve_dtype, copy=False)
            t_r = dense_linalg.lu_solve(
                self._k_lu, vy_c.real.astype(self._k_dtype, copy=False)
            )
            t_i = dense_linalg.lu_solve(
                self._k_lu, vy_c.imag.astype(self._k_dtype, copy=False)
            )
            t = (t_r + 1j * t_i).astype(solve_dtype, copy=False)

        y_out = y_2d[self._output_rows, :] if self._output_rows is not None else y_2d
        wt = _real_aware_dense_matmul(self._w, t)
        out = y_out - wt
        return out[:, 0] if is_1d else out

    def reset(self) -> None:
        """Resets Woodbury state and the wrapped base solver."""
        self.clear_woodbury_state()
        self.base_solver.reset()

    def get_memory_info(self) -> dict[str, Any]:
        """Returns memory breakdown of the Woodbury state and wrapped base solver."""
        w_bytes = int(self._w.nbytes) if self._w is not None else 0
        k_lu_bytes = (
            int(self._k_lu[0].nbytes + self._k_lu[1].nbytes)
            if self._k_lu is not None
            else 0
        )
        update_bytes = 0
        if self._update is not None:
            for buf in (
                self._update.u,
                self._update.v,
                self._update._c,
                self._update._c_inv,
            ):
                if buf is None:
                    continue
                if sparse.issparse(buf):
                    update_bytes += int(buf.data.nbytes)
                    if hasattr(buf, "indices"):
                        update_bytes += int(buf.indices.nbytes)
                    if hasattr(buf, "indptr"):
                        update_bytes += int(buf.indptr.nbytes)
                    if hasattr(buf, "row"):
                        update_bytes += int(buf.row.nbytes + buf.col.nbytes)
                elif hasattr(buf, "nbytes"):
                    update_bytes += int(buf.nbytes)

        w_nrows = int(self._w.shape[0]) if self._w is not None else 0
        v_nnz = 0
        if self._update is not None:
            v_buf = self._update.v
            v_nnz = int(v_buf.nnz) if sparse.issparse(v_buf) else int(v_buf.size)

        return {
            "rank": self.rank,
            "w_nrows": w_nrows,
            "v_nnz": v_nnz,
            "w_bytes": w_bytes,
            "k_lu_bytes": k_lu_bytes,
            "update_bytes": update_bytes,
            "total_woodbury_bytes": w_bytes + k_lu_bytes + update_bytes,
            "base_solver_info": self.base_solver.get_factorization_info(),
        }

    def close(self) -> None:
        """Releases Woodbury state and closes the wrapped base solver."""
        self.clear_woodbury_state()
        self.base_solver.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()
