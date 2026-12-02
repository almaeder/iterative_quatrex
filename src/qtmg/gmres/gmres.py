# Copyright (c) 2024-2026 ETH Zurich and the authors of the qtmg package.

"""Restarted Block GMRES solver with left and right preconditioning."""

from collections.abc import Callable
from typing import Any

from qttools import NDArray, sparse, xp
from qttools.profiling import Profiler

if sparse.__name__ == "cupyx.scipy.sparse":
    from cupyx.scipy.sparse.linalg import LinearOperator
else:
    from scipy.sparse.linalg import LinearOperator

profiler = Profiler()


def _balanced_chunk_bounds(m: int, max_chunk_size: int) -> list[tuple[int, int]]:
    """Splits ``m`` columns into balanced contiguous ``(start, end)`` slices.

    Each chunk has size at most ``max_chunk_size``, differing by at most 1
    between chunks.
    """
    n_chunks = (m + max_chunk_size - 1) // max_chunk_size
    base, rem = divmod(m, n_chunks)
    bounds: list[tuple[int, int]] = []
    start = 0
    for chunk_idx in range(n_chunks):
        end = start + base + (1 if chunk_idx < rem else 0)
        bounds.append((start, end))
        start = end
    return bounds


def _apply_op(
    op: sparse.spmatrix | LinearOperator | NDArray | Callable | None,
    x: NDArray,
) -> NDArray:
    """Applies a linear operator, matrix, or callable to an array.

    Parameters
    ----------
    op : sparse.spmatrix, LinearOperator, NDArray, Callable, or None
        The operator to apply. If ``None``, returns ``x`` unchanged.
    x : NDArray
        Input vector or block of column vectors.

    Returns
    -------
    NDArray
        Result of applying ``op`` to ``x``.

    """
    if op is None:
        return x
    if callable(op) and not hasattr(op, "matvec") and not hasattr(op, "__matmul__"):
        return op(x)
    return op @ x


@profiler.profile(label="BlockGMRES: reconstruct", level="debug")
def _reconstruct_solution(
    x0: NDArray,
    v_basis: NDArray,
    y: NDArray,
    preconditioner: Any,
    precond_side: str,
) -> NDArray:
    """Reconstructs the approximate solution from the Krylov basis.

    Parameters
    ----------
    x0 : NDArray
        Current outer-cycle iterate of shape ``(n, p)``.
    v_basis : NDArray
        Orthonormal Krylov basis blocks of shape ``(k, n, p)``.
    y : NDArray
        Least-squares coefficients of shape ``(k * p, p)``.
    preconditioner : Any
        Preconditioner operator or ``None``.
    precond_side : str
        Either ``"right"`` or ``"left"``.

    Returns
    -------
    NDArray
        Updated solution block of shape ``(n, p)``.

    """
    k, n, p = v_basis.shape
    v_flat = v_basis.transpose(1, 0, 2).reshape(n, k * p)
    update = v_flat @ y
    if precond_side == "right" and preconditioner is not None:
        update = _apply_op(preconditioner, update)
    return x0 + update


class BlockGMRES:
    """Restarted Block GMRES solver for single or multiple right-hand sides.

    Solves :math:`A X = B` for a square linear operator :math:`A` and one
    or more right-hand side vectors :math:`B` using restarted Block
    GMRES with double Modified Gram-Schmidt orthogonalization and
    least-squares projection.

    Parameters
    ----------
    rtol : float, optional
        Relative convergence tolerance. Each column :math:`i` converges
        when :math:`\\|r_i\\|_2 \\le \\max(\\text{rtol} \\cdot \\|b_i\\|_2,
        \\text{atol})`. Default is ``1e-5``.
    atol : float, optional
        Absolute convergence tolerance. Default is ``0.0``.
    restart : int, optional
        Number of inner Block Arnoldi steps between restarts. Note that
        the Krylov basis stores ``(restart + 1) * chunk_size`` vectors of
        length ``n``. Default is ``20``.
    maxiter : int, optional
        Maximum number of outer restart cycles. If ``None``, defaults to
        ``min(10000, n)``.
    precond_side : str, optional
        Whether to apply the preconditioner on the ``"right"``
        (:math:`A M^{-1} y = B`, minimizing the true residual) or
        ``"left"`` (:math:`M^{-1} A X = M^{-1} B`, minimizing the
        preconditioned residual). Default is ``"right"``.
    chunk_size : int, optional
        Maximum number of right-hand side columns to solve
        simultaneously in a single Krylov block. Columns are split into
        balanced contiguous chunks of size at most ``chunk_size``. If
        ``None``, all columns are solved together (capped at ``n``).
        Default is ``None``.
    debug : bool, optional
        If ``True``, :meth:`solve` also returns per-column residual
        histories and final per-column residual norms. Default is
        ``False``.

    """

    def __init__(
        self,
        rtol: float = 1e-5,
        atol: float = 0.0,
        restart: int = 20,
        maxiter: int | None = None,
        precond_side: str = "right",
        chunk_size: int | None = None,
        debug: bool = False,
    ) -> None:
        if rtol < 0.0:
            raise ValueError("rtol must be non-negative.")
        if atol < 0.0:
            raise ValueError("atol must be non-negative.")
        if restart < 1:
            raise ValueError("restart must be at least 1.")
        if maxiter is not None and maxiter < 1:
            raise ValueError("maxiter must be at least 1.")
        if precond_side not in ("right", "left"):
            raise ValueError("precond_side must be 'right' or 'left'.")
        if chunk_size is not None and chunk_size < 1:
            raise ValueError("chunk_size must be at least 1.")

        self.rtol = float(rtol)
        self.atol = float(atol)
        self.restart = int(restart)
        self.maxiter = maxiter
        self.precond_side = precond_side
        self.chunk_size = chunk_size
        self.debug = bool(debug)

    def _solve_chunk(
        self,
        a: sparse.spmatrix | LinearOperator | NDArray,
        b_chunk: NDArray,
        x_chunk: NDArray,
        m_op: Any,
        max_cycles: int,
        callback: Callable[[Any], None] | None,
        callback_type: str,
    ) -> tuple[NDArray, int, list[list[float]]]:
        """Solves a single block of right-hand side columns."""
        n, p = b_chunk.shape
        dtype = x_chunk.dtype
        m_restart = self.restart

        if self.precond_side == "left" and m_op is not None:
            ref_rhs = _apply_op(m_op, b_chunk)
        else:
            ref_rhs = b_chunk
        ref_norms = xp.linalg.norm(ref_rhs, axis=0)
        tol = xp.maximum(self.rtol * ref_norms, self.atol)

        col_histories: list[list[float]] = [[] for _ in range(p)]

        info = max_cycles
        for cycle in range(max_cycles):
            with profiler.profile_range(label="BlockGMRES: cycle", level="debug"):
                r = b_chunk - _apply_op(a, x_chunk)
                if self.precond_side == "left" and m_op is not None:
                    r = _apply_op(m_op, r)

                r_norms = xp.linalg.norm(r, axis=0)
                if cycle == 0 and self.debug:
                    for col in range(p):
                        col_histories[col].append(float(r_norms[col]))

                if bool(xp.all(r_norms <= tol)):
                    info = 0
                    break

                q0, r_qr = xp.linalg.qr(r, mode="reduced")

                v_basis = xp.zeros((m_restart + 1, n, p), dtype=dtype)
                v_basis[0] = q0

                h_mat = xp.zeros(((m_restart + 1) * p, m_restart * p), dtype=dtype)
                rhs_h = xp.zeros(((m_restart + 1) * p, p), dtype=dtype)
                rhs_h[:p, :] = r_qr

                y = xp.zeros((p, p), dtype=dtype)
                steps_done = 0
                converged_inner = False

                for j in range(m_restart):
                    with profiler.profile_range(
                        label=f"BlockGMRES: Iteration {j}", level="debug"
                    ):
                        steps_done = j + 1
                        v_j = v_basis[j]

                        with profiler.profile_range(
                            label="BlockGMRES: apply_op", level="debug"
                        ):
                            if self.precond_side == "right" and m_op is not None:
                                w = _apply_op(a, _apply_op(m_op, v_j))
                            elif self.precond_side == "left" and m_op is not None:
                                w = _apply_op(m_op, _apply_op(a, v_j))
                            else:
                                w = _apply_op(a, v_j)

                        # Double Modified Gram-Schmidt for orthogonality stability.
                        with profiler.profile_range(
                            label="BlockGMRES: orthogonalize", level="debug"
                        ):
                            for _ in range(2):
                                for i in range(j + 1):
                                    h_ij = v_basis[i].conj().T @ w
                                    h_mat[
                                        i * p : (i + 1) * p, j * p : (j + 1) * p
                                    ] += h_ij
                                    w = w - v_basis[i] @ h_ij

                            q_next, h_next = xp.linalg.qr(w, mode="reduced")
                            h_mat[(j + 1) * p : (j + 2) * p, j * p : (j + 1) * p] = (
                                h_next
                            )
                            v_basis[j + 1] = q_next

                        with profiler.profile_range(
                            label="BlockGMRES: lstsq", level="debug"
                        ):
                            h_sub = h_mat[: (j + 2) * p, : (j + 1) * p]
                            rhs_sub = rhs_h[: (j + 2) * p, :]
                            y, *_ = xp.linalg.lstsq(h_sub, rhs_sub, rcond=None)

                        est_r_norms = xp.linalg.norm(rhs_sub - h_sub @ y, axis=0)

                        if self.debug:
                            for col in range(p):
                                col_histories[col].append(float(est_r_norms[col]))

                        max_est_r_norm = float(xp.max(est_r_norms))
                        print(
                            f"Cycle {cycle}, Iteration {j}: Maximum estimated residual norm: {max_est_r_norm:.3e}",
                            flush=True,
                        )

                        if callback is not None:
                            if callback_type == "pr_norm":
                                callback(float(xp.linalg.norm(est_r_norms)))
                            else:
                                x_tmp = _reconstruct_solution(
                                    x_chunk,
                                    v_basis[:steps_done],
                                    y,
                                    m_op,
                                    self.precond_side,
                                )
                                callback(x_tmp[:, 0] if p == 1 else x_tmp)

                        if bool(xp.all(est_r_norms <= tol)):
                            converged_inner = True
                            break

                x_chunk = _reconstruct_solution(
                    x_chunk, v_basis[:steps_done], y, m_op, self.precond_side
                )

                if converged_inner:
                    r_check = b_chunk - _apply_op(a, x_chunk)
                    if self.precond_side == "left" and m_op is not None:
                        r_check = _apply_op(m_op, r_check)
                    if bool(xp.all(xp.linalg.norm(r_check, axis=0) <= tol)):
                        info = 0
                        break

        return x_chunk, info, col_histories

    @profiler.profile(label="BlockGMRES: solve", level="default")
    def solve(
        self,
        A: sparse.spmatrix | LinearOperator | NDArray,
        b: NDArray,
        x0: NDArray | None = None,
        *,
        M: sparse.spmatrix | LinearOperator | Callable | None = None,
        callback: Callable[[Any], None] | None = None,
        callback_type: str | None = None,
    ) -> tuple[NDArray, int] | tuple[NDArray, int, list[NDArray], NDArray]:
        """Solves the linear system :math:`A X = B`.

        Parameters
        ----------
        A : sparse.spmatrix, LinearOperator, or NDArray
            Square linear system operator of shape ``(n, n)``.
        b : NDArray
            Right-hand side vector of shape ``(n,)`` or matrix of shape
            ``(n, m)``.
        x0 : NDArray, optional
            Initial guess with the same shape as ``b``. Defaults to
            zeros.
        M : sparse.spmatrix, LinearOperator, Callable, or None, optional
            Preconditioner approximating :math:`A^{-1}` (for example,
            :class:`~qtmg.schwarz.schwarz.SchwarzPreconditioner`).
        callback : Callable, optional
            User-supplied function called after each inner iteration.
        callback_type : str, optional
            What to pass to ``callback``: ``"pr_norm"`` (default) passes
            the scalar Frobenius norm of the residual block; ``"x"``
            passes the current solution iterate.

        Returns
        -------
        X : NDArray
            Approximate solution with the same shape as ``b``.
        info : int
            Convergence status: ``0`` if all right-hand sides
            converged, otherwise a positive integer indicating the
            maximum cycle count reached without convergence.
        residual_history : list[NDArray], optional
            Returned only when ``debug=True``. List of length ``m``
            containing the 1D residual norm history for each column.
        col_residuals : NDArray, optional
            Returned only when ``debug=True``. 1D array of shape
            ``(m,)`` containing the final true residual norm
            :math:`\\|b_i - A x_i\\|_2` for each column.

        """
        if callback_type is None:
            callback_type = "pr_norm"
        elif callback_type not in ("pr_norm", "x"):
            raise ValueError("callback_type must be 'pr_norm' or 'x'.")

        b_arr = xp.asarray(b)
        is_1d = b_arr.ndim == 1
        if b_arr.ndim not in (1, 2):
            raise ValueError(f"b must be 1D or 2D, got shape {b_arr.shape}.")

        b_2d = b_arr[:, None] if is_1d else b_arr
        n, m = b_2d.shape

        if A.shape != (n, n):
            raise ValueError(
                f"Incompatible shapes: A has shape {A.shape}, b has {n} rows."
            )
        if M is not None and hasattr(M, "shape") and M.shape != (n, n):
            raise ValueError(
                f"Incompatible shapes: M has shape {M.shape}, expected {(n, n)}."
            )

        if x0 is None:
            dtype = (
                xp.result_type(A.dtype, b_2d.dtype)
                if hasattr(A, "dtype")
                else b_2d.dtype
            )
            x_2d = xp.zeros((n, m), dtype=dtype)
        else:
            x0_arr = xp.asarray(x0)
            if x0_arr.shape != b_arr.shape:
                raise ValueError(
                    f"x0 shape {x0_arr.shape} does not match b shape {b_arr.shape}."
                )
            dtype = xp.result_type(
                A.dtype if hasattr(A, "dtype") else b_2d.dtype,
                b_2d.dtype,
                x0_arr.dtype,
            )
            x_2d = (x0_arr[:, None] if is_1d else x0_arr).astype(dtype, copy=True)

        b_2d = b_2d.astype(dtype, copy=False)

        if m == 0:
            x_out = x_2d[:, 0] if is_1d else x_2d
            if self.debug:
                return x_out, 0, [], xp.zeros(0, dtype=xp.float64)
            return x_out, 0

        max_cycles = self.maxiter if self.maxiter is not None else min(10000, n)
        step = min(self.chunk_size, n) if self.chunk_size is not None else min(m, n)

        overall_info = 0
        residual_history: list[NDArray] = []

        for start, end in _balanced_chunk_bounds(m, step):
            x_sol, chunk_info, chunk_hist = self._solve_chunk(
                a=A,
                b_chunk=b_2d[:, start:end],
                x_chunk=x_2d[:, start:end],
                m_op=M,
                max_cycles=max_cycles,
                callback=callback,
                callback_type=callback_type,
            )
            x_2d[:, start:end] = x_sol
            overall_info = max(overall_info, chunk_info)
            if self.debug:
                for hist in chunk_hist:
                    residual_history.append(xp.asarray(hist, dtype=xp.float64))

        x_out = x_2d[:, 0] if is_1d else x_2d

        if self.debug:
            true_res = b_2d - _apply_op(A, x_2d)
            col_residuals = xp.linalg.norm(true_res, axis=0)
            return x_out, overall_info, residual_history, col_residuals

        return x_out, overall_info


def gmres(
    A: sparse.spmatrix | LinearOperator | NDArray,
    b: NDArray,
    x0: NDArray | None = None,
    *,
    rtol: float = 1e-5,
    atol: float = 0.0,
    restart: int | None = None,
    maxiter: int | None = None,
    M: sparse.spmatrix | LinearOperator | Callable | None = None,
    precond_side: str = "right",
    chunk_size: int | None = None,
    callback: Callable[[Any], None] | None = None,
    callback_type: str | None = None,
    debug: bool = False,
) -> tuple[NDArray, int] | tuple[NDArray, int, list[NDArray], NDArray]:
    """Solves :math:`A X = B` using restarted Block GMRES.

    Functional wrapper around :class:`BlockGMRES` with a signature
    compatible with :func:`scipy.sparse.linalg.gmres`.

    Parameters
    ----------
    A : sparse.spmatrix, LinearOperator, or NDArray
        Square linear system operator of shape ``(n, n)``.
    b : NDArray
        Right-hand side vector of shape ``(n,)`` or matrix of shape
        ``(n, m)``.
    x0 : NDArray, optional
        Initial guess with the same shape as ``b``.
    rtol : float, optional
        Relative convergence tolerance. Default is ``1e-5``.
    atol : float, optional
        Absolute convergence tolerance. Default is ``0.0``.
    restart : int, optional
        Number of inner Block Arnoldi steps between restarts. Defaults
        to ``20`` if ``None``.
    maxiter : int, optional
        Maximum number of outer restart cycles. Defaults to
        ``min(10000, n)`` if ``None``.
    M : sparse.spmatrix, LinearOperator, Callable, or None, optional
        Preconditioner approximating :math:`A^{-1}`.
    precond_side : str, optional
        ``"right"`` (default) or ``"left"``.
    chunk_size : int, optional
        Number of right-hand side columns to solve per block. Defaults
        to all columns at once.
    callback : Callable, optional
        User-supplied function called after each inner iteration.
    callback_type : str, optional
        ``"pr_norm"`` (default) or ``"x"``.
    debug : bool, optional
        If ``True``, also return per-column residual histories and final
        per-column residual norms. Default is ``False``.

    Returns
    -------
    X : NDArray
        Approximate solution with the same shape as ``b``.
    info : int
        Convergence status (``0`` on convergence, positive integer
        otherwise).
    residual_history : list[NDArray], optional
        Returned only when ``debug=True``.
    col_residuals : NDArray, optional
        Returned only when ``debug=True``.

    """
    solver = BlockGMRES(
        rtol=rtol,
        atol=atol,
        restart=20 if restart is None else restart,
        maxiter=maxiter,
        precond_side=precond_side,
        chunk_size=chunk_size,
        debug=debug,
    )
    return solver.solve(
        A,
        b,
        x0=x0,
        M=M,
        callback=callback,
        callback_type=callback_type,
    )
