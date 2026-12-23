# Copyright (c) 2024-2026 ETH Zurich and the authors of the qtmg package.

"""Restarted Block GMRES solver with left and right preconditioning."""

from collections.abc import Callable
from typing import Any

import numpy as np

from qttools import NDArray, sparse, xp
from qttools.comm.comm import _SubCommunicator
from qttools.datastructures.dcsx import DCSX
from qttools.profiling import Profiler

if sparse.__name__ == "cupyx.scipy.sparse":
    from cupyx.scipy.linalg import solve_triangular
    from cupyx.scipy.sparse.linalg import LinearOperator
else:
    from scipy.linalg import solve_triangular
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


def _accepts_distributed_input(op: Any) -> bool:
    """Returns whether `op` handles row-distributed input vectors directly."""
    return isinstance(op, DCSX) or bool(getattr(op, "is_distributed_input", False))


def _apply_op(
    op: sparse.spmatrix | LinearOperator | DCSX | NDArray | Callable | None,
    x: NDArray,
) -> NDArray:
    """Applies a linear operator, matrix, or callable to an array.

    Parameters
    ----------
    op : sparse.spmatrix, LinearOperator, DCSX, NDArray, Callable, or None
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
    if (
        sparse.issparse(op)
        and xp.issubdtype(xp.dtype(op.dtype), xp.floating)
        and xp.iscomplexobj(x)
    ):
        is_1d = x.ndim == 1
        x_2d = x[:, None] if is_1d else x
        out_dtype = xp.result_type(op.dtype, x_2d.dtype)
        real_dtype = xp.real(xp.empty(0, dtype=out_dtype)).dtype
        x_real = xp.ascontiguousarray(x_2d.astype(out_dtype, copy=False)).view(
            real_dtype
        )
        y_real = op @ x_real
        y = xp.ascontiguousarray(y_real, dtype=real_dtype).view(out_dtype)
        return y[:, 0] if is_1d else y
    return op @ x


def _gather_row_counts(n_local: int, comm: _SubCommunicator) -> np.ndarray:
    """Gathers local row counts from all ranks in ``comm`` as a host int64 array."""
    local_count = np.array([n_local], dtype=np.int64)
    counts = np.empty(comm.size, dtype=np.int64)
    comm.all_gather(local_count, counts, backend="device_mpi")
    return counts


def _all_reduce_sum(arr: NDArray, comm: _SubCommunicator | None) -> NDArray:
    """Sums an array across all ranks in ``comm`` (NCCL-safe for complex)."""
    if comm is None or comm.size == 1:
        return arr
    send = xp.ascontiguousarray(arr)
    if xp.iscomplexobj(send):
        real_dtype = xp.real(xp.empty(0, dtype=send.dtype)).dtype
        send_real = send.view(real_dtype)
        recv_real = xp.empty_like(send_real)
        comm.all_reduce(send_real, recv_real, op="sum")
        return recv_real.view(send.dtype)
    recv = xp.empty_like(send)
    comm.all_reduce(send, recv, op="sum")
    return recv


def _bcast_array(arr: NDArray, comm: _SubCommunicator, root: int = 0) -> NDArray:
    """Broadcasts an array from ``root`` across ``comm`` (NCCL-safe for complex)."""
    buf = xp.ascontiguousarray(arr)
    if xp.iscomplexobj(buf):
        real_dtype = xp.real(xp.empty(0, dtype=buf.dtype)).dtype
        comm.bcast(buf.view(real_dtype), root=root)
        return buf
    comm.bcast(buf, root=root)
    return buf


def _sync_bool(flag: bool, comm: _SubCommunicator | None) -> bool:
    """Broadcasts rank 0's boolean decision so all ranks branch identically."""
    if comm is None or comm.size == 1:
        return flag
    buf = xp.array([1 if flag else 0], dtype=xp.int32)
    comm.bcast(buf, root=0)
    return bool(int(buf[0]))


def _all_gather_rows(
    x: NDArray,
    comm: _SubCommunicator,
    uniform_rows: bool,
    gather_mask: NDArray | None,
) -> NDArray:
    """All-gathers a row-distributed 2D array along axis 0."""
    if uniform_rows:
        send = xp.ascontiguousarray(x)
        n_local, p = send.shape
        recv = xp.empty((comm.size * n_local, p), dtype=send.dtype)
        if xp.iscomplexobj(send):
            real_dtype = xp.real(xp.empty(0, dtype=send.dtype)).dtype
            comm.all_gather(send.view(real_dtype), recv.view(real_dtype))
        else:
            comm.all_gather(send, recv)
        return recv
    return comm.all_gather_v(x, axis=0, mask=gather_mask)


def _distributed_norm(x: NDArray, comm: _SubCommunicator | None) -> NDArray:
    """Computes column-wise Euclidean norms of a (possibly row-distributed) 2D block."""
    if comm is None or comm.size == 1:
        return xp.linalg.norm(x, axis=0)
    local_sq = xp.sum(xp.abs(x) ** 2, axis=0)
    global_sq = _all_reduce_sum(local_sq, comm)
    return xp.sqrt(global_sq)


def _distributed_inner(
    a: NDArray, b: NDArray, comm: _SubCommunicator | None
) -> NDArray:
    """Computes ``a.conj().T @ b`` for (possibly row-distributed) 2D blocks."""
    # Conjugate the smaller operand to avoid allocating a full copy of the
    # Krylov basis `v_prev` (which can exceed 10+ GiB on large RHS blocks).
    if xp.iscomplexobj(a) and a.shape[1] > b.shape[1]:
        local = (b.conj().T @ a).conj().T
    else:
        local = a.conj().T @ b
    return _all_reduce_sum(local, comm)


def _distributed_tsqr(
    w: NDArray,
    comm: _SubCommunicator | None,
    row_counts: np.ndarray | None,
) -> tuple[NDArray, NDArray]:
    """Computes a reduced QR factorization of a row-distributed tall-skinny block."""
    if comm is None or comm.size == 1:
        return xp.linalg.qr(w, mode="reduced")

    q_loc, r_loc = xp.linalg.qr(w, mode="reduced")
    p = w.shape[1]

    assert row_counts is not None
    k_counts = np.minimum(row_counts, p)
    k_offsets = np.cumsum(np.concatenate(([0], k_counts)))
    k_total = int(k_offsets[-1])

    if np.all(k_counts == p):
        send = xp.ascontiguousarray(r_loc)
        r_stacked = xp.empty((comm.size * p, p), dtype=send.dtype)
        if xp.iscomplexobj(send):
            real_dtype = xp.real(xp.empty(0, dtype=send.dtype)).dtype
            comm.all_gather(send.view(real_dtype), r_stacked.view(real_dtype))
        else:
            comm.all_gather(send, r_stacked)
    else:
        r_stacked = comm.all_gather_v(r_loc, axis=0)

    qr_buf = xp.empty((k_total + p, p), dtype=r_stacked.dtype)
    if comm.rank == 0:
        q_global, r_global = xp.linalg.qr(r_stacked, mode="reduced")
        qr_buf[:k_total, :] = q_global
        qr_buf[k_total:, :] = r_global

    qr_buf = _bcast_array(qr_buf, comm, root=0)
    q_global = qr_buf[:k_total, :]
    r_global = qr_buf[k_total:, :]

    start = int(k_offsets[comm.rank])
    end = int(k_offsets[comm.rank + 1])
    q = q_loc @ q_global[start:end, :]
    return q, r_global


@profiler.profile(label="BlockGMRES: reconstruct", level="debug")
def _reconstruct_solution(
    x0: NDArray,
    v_flat: NDArray,
    y: NDArray,
    preconditioner: Any,
    precond_side: str,
) -> NDArray:
    """Reconstructs the approximate solution from the Krylov basis.

    Parameters
    ----------
    x0 : NDArray
        Current outer-cycle iterate of shape ``(n, p)``.
    v_flat : NDArray
        Orthonormal Krylov basis columns of shape ``(n, k * p)``.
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
    update = v_flat @ y
    if precond_side == "right" and preconditioner is not None:
        update = _apply_op(preconditioner, update)
    return x0 + update


class BlockGMRES:
    """Restarted Block GMRES solver for single or multiple right-hand sides.

    Solves :math:`A X = B` for a square linear operator :math:`A` and one
    or more right-hand side vectors :math:`B` using restarted Block
    GMRES with Block Classical Gram-Schmidt with reorthogonalization
    (CGS2) and least-squares projection.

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
    comm : _SubCommunicator, optional
        Subcommunicator for row-distributed solves. When provided with
        ``comm.size > 1``, ``A`` is expected to have local shape
        ``(n_local, n_global)`` (full matrix, row-split across ranks)
        and ``b`` / ``x0`` / ``X`` have local shape ``(n_local,)`` or
        ``(n_local, m)``. Default is ``None`` (serial solve).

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
        comm: _SubCommunicator | None = None,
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
        self.comm = comm

    def _solve_chunk(
        self,
        apply_a: Callable[[NDArray], NDArray],
        b_chunk: NDArray,
        x_chunk: NDArray,
        m_op: Any,
        max_cycles: int,
        callback: Callable[[Any], None] | None,
        callback_type: str,
        row_counts: np.ndarray | None,
    ) -> tuple[NDArray, int, list[list[float]]]:
        """Solves a single block of right-hand side columns."""
        n_local, p = b_chunk.shape
        dtype = x_chunk.dtype
        m_restart = self.restart
        active_comm = (
            self.comm if self.comm is not None and self.comm.size > 1 else None
        )
        is_root = active_comm is None or active_comm.rank == 0

        if self.precond_side == "left" and m_op is not None:
            ref_rhs = _apply_op(m_op, b_chunk)
        else:
            ref_rhs = b_chunk
        ref_norms = _distributed_norm(ref_rhs, active_comm)
        tol = xp.maximum(self.rtol * ref_norms, self.atol)

        col_histories: list[list[float]] = [[] for _ in range(p)]

        info = max_cycles
        for cycle in range(max_cycles):
            with profiler.profile_range(label="BlockGMRES: cycle", level="debug"):
                r = b_chunk - apply_a(x_chunk)
                if self.precond_side == "left" and m_op is not None:
                    r = _apply_op(m_op, r)

                r_norms = _distributed_norm(r, active_comm)
                if cycle == 0 and self.debug:
                    for col in range(p):
                        col_histories[col].append(float(r_norms[col]))

                if _sync_bool(bool(xp.all(r_norms <= tol)), active_comm):
                    info = 0
                    break

                q0, r_qr = _distributed_tsqr(r, active_comm, row_counts)

                v_cap = min(m_restart + 1, 16)
                v_basis = xp.empty((n_local, v_cap * p), dtype=dtype, order="F")
                v_basis[:, :p] = q0

                h_mat = xp.zeros((v_cap * p, (v_cap - 1) * p), dtype=dtype)
                rhs_h = xp.zeros((v_cap * p, p), dtype=dtype)
                rhs_h[:p, :] = r_qr

                # Incremental block-QR factors of the block-Hessenberg matrix:
                # Q^H H = [R; 0], g_rhs = Q^H rhs_h.
                r_mat = xp.zeros(((v_cap - 1) * p, (v_cap - 1) * p), dtype=dtype)
                g_rhs = xp.zeros((v_cap * p, p), dtype=dtype)
                g_rhs[:p, :] = r_qr
                q_factors: list[NDArray] = []
                r_max_diag = 0.0
                r_rank_deficient = False

                y: NDArray | None = None
                steps_done = 0
                converged_inner = False

                for j in range(m_restart):
                    with profiler.profile_range(
                        label=f"BlockGMRES: Iteration {j}", level="debug"
                    ):
                        if j + 1 >= v_cap:
                            new_cap = min(m_restart + 1, v_cap + 16)
                            new_v = xp.empty(
                                (n_local, new_cap * p), dtype=dtype, order="F"
                            )
                            new_v[:, : (j + 1) * p] = v_basis[:, : (j + 1) * p]
                            v_basis = new_v

                            new_h = xp.zeros(
                                (new_cap * p, (new_cap - 1) * p), dtype=dtype
                            )
                            new_h[: (j + 1) * p, : j * p] = h_mat[
                                : (j + 1) * p, : j * p
                            ]
                            h_mat = new_h

                            new_rhs_h = xp.zeros((new_cap * p, p), dtype=dtype)
                            new_rhs_h[:p, :] = rhs_h[:p, :]
                            rhs_h = new_rhs_h

                            new_r = xp.zeros(
                                ((new_cap - 1) * p, (new_cap - 1) * p), dtype=dtype
                            )
                            new_r[: j * p, : j * p] = r_mat[: j * p, : j * p]
                            r_mat = new_r

                            new_g = xp.zeros((new_cap * p, p), dtype=dtype)
                            new_g[: (j + 1) * p, :] = g_rhs[: (j + 1) * p, :]
                            g_rhs = new_g

                            v_cap = new_cap

                        steps_done = j + 1
                        v_j = v_basis[:, j * p : (j + 1) * p]

                        with profiler.profile_range(
                            label="BlockGMRES: apply_op", level="debug"
                        ):
                            if self.precond_side == "right" and m_op is not None:
                                w = apply_a(_apply_op(m_op, v_j))
                            elif self.precond_side == "left" and m_op is not None:
                                w = _apply_op(m_op, apply_a(v_j))
                            else:
                                w = apply_a(v_j)

                        # Block Classical Gram-Schmidt with reorthogonalization (CGS2):
                        # batches all projections per pass into a single all-reduce.
                        with profiler.profile_range(
                            label="BlockGMRES: orthogonalize", level="debug"
                        ):
                            v_prev = v_basis[:, : (j + 1) * p]
                            for _ in range(2):
                                h_col = _distributed_inner(v_prev, w, active_comm)
                                h_mat[: (j + 1) * p, j * p : (j + 1) * p] += h_col
                                w = w - v_prev @ h_col

                            q_next, h_next = _distributed_tsqr(
                                w, active_comm, row_counts
                            )
                            h_mat[(j + 1) * p : (j + 2) * p, j * p : (j + 1) * p] = (
                                h_next
                            )
                            v_basis[:, (j + 1) * p : (j + 2) * p] = q_next

                        with profiler.profile_range(
                            label="BlockGMRES: lstsq", level="debug"
                        ):
                            if not r_rank_deficient:
                                h_col_qr = h_mat[
                                    : (j + 2) * p, j * p : (j + 1) * p
                                ].copy()
                                for i in range(j):
                                    sl = slice(i * p, (i + 2) * p)
                                    h_col_qr[sl, :] = q_factors[i] @ h_col_qr[sl, :]

                                q_j, r_j = xp.linalg.qr(
                                    h_col_qr[j * p : (j + 2) * p, :], mode="complete"
                                )
                                q_j_h = q_j.conj().T
                                q_factors.append(q_j_h)

                                r_mat[: j * p, j * p : (j + 1) * p] = h_col_qr[
                                    : j * p, :
                                ]
                                r_diag_blk = r_j[:p, :]
                                r_mat[j * p : (j + 1) * p, j * p : (j + 1) * p] = (
                                    r_diag_blk
                                )
                                g_rhs[j * p : (j + 2) * p, :] = (
                                    q_j_h @ g_rhs[j * p : (j + 2) * p, :]
                                )

                                diag_abs = xp.abs(xp.diag(r_diag_blk))
                                step_max = float(xp.max(diag_abs))
                                if step_max > r_max_diag:
                                    r_max_diag = step_max
                                step_min = float(xp.min(diag_abs))
                                if r_max_diag == 0.0 or step_min <= 1e-14 * r_max_diag:
                                    r_rank_deficient = True

                            if not r_rank_deficient:
                                est_r_norms = xp.linalg.norm(
                                    g_rhs[(j + 1) * p : (j + 2) * p, :], axis=0
                                )
                                y = None
                            else:
                                h_sub = h_mat[: (j + 2) * p, : (j + 1) * p]
                                rhs_sub = rhs_h[: (j + 2) * p, :]
                                y, *_ = xp.linalg.lstsq(h_sub, rhs_sub, rcond=None)
                                est_r_norms = xp.linalg.norm(
                                    rhs_sub - h_sub @ y, axis=0
                                )

                        if self.debug:
                            for col in range(p):
                                col_histories[col].append(float(est_r_norms[col]))

                        if is_root:
                            max_est_r_norm = float(xp.max(est_r_norms))
                            print(
                                f"Cycle {cycle}, Iteration {j}: Maximum estimated residual norm: {max_est_r_norm:.3e}",
                                flush=True,
                            )

                        if callback is not None:
                            if callback_type == "pr_norm":
                                callback(float(xp.linalg.norm(est_r_norms)))
                            else:
                                if y is None:
                                    y_cb = solve_triangular(
                                        r_mat[: steps_done * p, : steps_done * p],
                                        g_rhs[: steps_done * p, :],
                                        lower=False,
                                    )
                                else:
                                    y_cb = y
                                x_tmp = _reconstruct_solution(
                                    x_chunk,
                                    v_basis[:, : steps_done * p],
                                    y_cb,
                                    m_op,
                                    self.precond_side,
                                )
                                callback(x_tmp[:, 0] if p == 1 else x_tmp)

                        if _sync_bool(bool(xp.all(est_r_norms <= tol)), active_comm):
                            converged_inner = True
                            break

                used_triangular = y is None
                if used_triangular:
                    with profiler.profile_range(
                        label="BlockGMRES: lstsq", level="debug"
                    ):
                        y = solve_triangular(
                            r_mat[: steps_done * p, : steps_done * p],
                            g_rhs[: steps_done * p, :],
                            lower=False,
                        )
                        if not _sync_bool(bool(xp.all(xp.isfinite(y))), active_comm):
                            h_sub = h_mat[: (steps_done + 1) * p, : steps_done * p]
                            rhs_sub = rhs_h[: (steps_done + 1) * p, :]
                            y, *_ = xp.linalg.lstsq(h_sub, rhs_sub, rcond=None)
                            used_triangular = False

                x_prev = x_chunk
                x_chunk = _reconstruct_solution(
                    x_prev,
                    v_basis[:, : steps_done * p],
                    y,
                    m_op,
                    self.precond_side,
                )

                if converged_inner:
                    r_check = b_chunk - apply_a(x_chunk)
                    if self.precond_side == "left" and m_op is not None:
                        r_check = _apply_op(m_op, r_check)
                    r_check_norms = _distributed_norm(r_check, active_comm)
                    if _sync_bool(bool(xp.all(r_check_norms <= tol)), active_comm):
                        info = 0
                        break
                    if used_triangular:
                        # An ill-conditioned R can amplify roundoff in solve_triangular
                        # without truncating tiny singular values. Fall back once to
                        # SVD-based lstsq on the same Krylov basis before restarting.
                        with profiler.profile_range(
                            label="BlockGMRES: lstsq", level="debug"
                        ):
                            h_sub = h_mat[: (steps_done + 1) * p, : steps_done * p]
                            rhs_sub = rhs_h[: (steps_done + 1) * p, :]
                            y_svd, *_ = xp.linalg.lstsq(h_sub, rhs_sub, rcond=None)
                        x_svd = _reconstruct_solution(
                            x_prev,
                            v_basis[:, : steps_done * p],
                            y_svd,
                            m_op,
                            self.precond_side,
                        )
                        r_svd = b_chunk - apply_a(x_svd)
                        if self.precond_side == "left" and m_op is not None:
                            r_svd = _apply_op(m_op, r_svd)
                        r_svd_norms = _distributed_norm(r_svd, active_comm)
                        if _sync_bool(bool(xp.all(r_svd_norms <= tol)), active_comm):
                            x_chunk = x_svd
                            info = 0
                            break
                        if _sync_bool(
                            bool(xp.max(r_svd_norms) < xp.max(r_check_norms)),
                            active_comm,
                        ):
                            x_chunk = x_svd

        return x_chunk, info, col_histories

    @profiler.profile(label="BlockGMRES: solve", level="default")
    def solve(
        self,
        A: sparse.spmatrix | LinearOperator | DCSX | NDArray,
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
        A : sparse.spmatrix, LinearOperator, DCSX, or NDArray
            Linear system operator of shape ``(n, n)`` in serial mode,
            or ``(n_local, n_global)`` in distributed mode (full matrix,
            row-split across ranks).
        b : NDArray
            Right-hand side vector of shape ``(n,)`` or matrix of shape
            ``(n, m)`` (local rows ``n_local`` in distributed mode).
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
        n_local, m = b_2d.shape

        is_distributed = self.comm is not None and self.comm.size > 1
        if is_distributed:
            assert self.comm is not None
            row_counts = _gather_row_counts(n_local, self.comm)
            n_global = int(np.sum(row_counts))

            if isinstance(A, DCSX) and A.symmetry is not None:
                raise ValueError(
                    "Distributed BlockGMRES requires a full matrix (symmetry=None)."
                )
            if A.shape != (n_local, n_global):
                raise ValueError(
                    f"Incompatible shapes: A has shape {A.shape}, expected {(n_local, n_global)}."
                )
            if (
                M is not None
                and hasattr(M, "shape")
                and M.shape not in ((n_local, n_local), (n_local, n_global))
            ):
                raise ValueError(
                    f"Incompatible shapes: M has shape {M.shape}, expected "
                    f"{(n_local, n_local)} or {(n_local, n_global)}."
                )

            if _accepts_distributed_input(A):

                def apply_a(x: NDArray) -> NDArray:
                    return _apply_op(A, x)

            else:
                uniform_rows = bool(np.all(row_counts == row_counts[0]))
                if uniform_rows:
                    gather_mask = None
                else:
                    max_count = int(np.max(row_counts))
                    gather_mask = xp.zeros(max_count * self.comm.size, dtype=bool)
                    for r in range(self.comm.size):
                        gather_mask[
                            max_count * r : max_count * r + int(row_counts[r])
                        ] = True

                def apply_a(x: NDArray) -> NDArray:
                    assert self.comm is not None
                    x_global = _all_gather_rows(x, self.comm, uniform_rows, gather_mask)
                    return _apply_op(A, x_global)

        else:
            row_counts = None
            n_global = n_local
            if isinstance(A, DCSX) and A.symmetry is not None:
                raise ValueError("BlockGMRES requires a full matrix (symmetry=None).")
            if A.shape != (n_local, n_local):
                raise ValueError(
                    f"Incompatible shapes: A has shape {A.shape}, b has {n_local} rows."
                )
            if M is not None and hasattr(M, "shape") and M.shape != (n_local, n_local):
                raise ValueError(
                    f"Incompatible shapes: M has shape {M.shape}, expected {(n_local, n_local)}."
                )

            def apply_a(x: NDArray) -> NDArray:
                return _apply_op(A, x)

        dtypes = [b_2d.dtype]
        if hasattr(A, "dtype"):
            dtypes.append(A.dtype)
        if M is not None and hasattr(M, "dtype"):
            dtypes.append(M.dtype)

        if x0 is None:
            dtype = xp.result_type(*dtypes)
            x_2d = xp.zeros((n_local, m), dtype=dtype)
        else:
            x0_arr = xp.asarray(x0)
            if x0_arr.shape != b_arr.shape:
                raise ValueError(
                    f"x0 shape {x0_arr.shape} does not match b shape {b_arr.shape}."
                )
            dtypes.append(x0_arr.dtype)
            dtype = xp.result_type(*dtypes)
            x_2d = (x0_arr[:, None] if is_1d else x0_arr).astype(dtype, copy=True)

        b_2d = b_2d.astype(dtype, copy=False)

        if m == 0:
            x_out = x_2d[:, 0] if is_1d else x_2d
            if self.debug:
                return x_out, 0, [], xp.zeros(0, dtype=xp.float64)
            return x_out, 0

        max_cycles = self.maxiter if self.maxiter is not None else min(10000, n_global)
        step = (
            min(self.chunk_size, n_global)
            if self.chunk_size is not None
            else min(m, n_global)
        )

        overall_info = 0
        residual_history: list[NDArray] = []

        for start, end in _balanced_chunk_bounds(m, step):
            x_sol, chunk_info, chunk_hist = self._solve_chunk(
                apply_a=apply_a,
                b_chunk=b_2d[:, start:end],
                x_chunk=x_2d[:, start:end],
                m_op=M,
                max_cycles=max_cycles,
                callback=callback,
                callback_type=callback_type,
                row_counts=row_counts,
            )
            x_2d[:, start:end] = x_sol
            overall_info = max(overall_info, chunk_info)
            if self.debug:
                for hist in chunk_hist:
                    residual_history.append(xp.asarray(hist, dtype=xp.float64))

        x_out = x_2d[:, 0] if is_1d else x_2d

        if self.debug:
            active_comm = self.comm if is_distributed else None
            true_res = b_2d - apply_a(x_2d)
            col_residuals = _distributed_norm(true_res, active_comm)
            return x_out, overall_info, residual_history, col_residuals

        return x_out, overall_info


def gmres(
    A: sparse.spmatrix | LinearOperator | DCSX | NDArray,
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
    comm: _SubCommunicator | None = None,
) -> tuple[NDArray, int] | tuple[NDArray, int, list[NDArray], NDArray]:
    """Solves :math:`A X = B` using restarted Block GMRES.

    Functional wrapper around :class:`BlockGMRES` with a signature
    compatible with :func:`scipy.sparse.linalg.gmres`.

    Parameters
    ----------
    A : sparse.spmatrix, LinearOperator, DCSX, or NDArray
        Linear system operator of shape ``(n, n)`` in serial mode, or
        ``(n_local, n_global)`` in distributed mode (full matrix,
        row-split across ranks).
    b : NDArray
        Right-hand side vector of shape ``(n,)`` or matrix of shape
        ``(n, m)`` (local rows ``n_local`` in distributed mode).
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
    comm : _SubCommunicator, optional
        Subcommunicator for row-distributed solves. Default is ``None``.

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
        comm=comm,
    )
    return solver.solve(
        A,
        b,
        x0=x0,
        M=M,
        callback=callback,
        callback_type=callback_type,
    )
