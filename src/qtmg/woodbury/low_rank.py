# Copyright (c) 2024-2026 ETH Zurich and the authors of the qtmg package.

"""Low-rank perturbation and operator abstractions for Woodbury updates."""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from qttools import NDArray, sparse, xp
from qttools.comm import comm as qttools_comm
from qttools.comm.comm import _SubCommunicator
from qttools.datastructures.dcsx import DCSX
from qttools.profiling import Profiler

if sparse.__name__ == "cupyx.scipy.sparse":
    from cupyx.scipy.sparse.linalg import LinearOperator
else:
    from scipy.sparse.linalg import LinearOperator

profiler = Profiler()


def _complex_dtype_for_real(real_dtype: xp.dtype) -> xp.dtype:
    """Returns the complex dtype matching a real floating dtype."""
    return xp.result_type(real_dtype, xp.complex64)


def real_aware_spmm(
    matrix: sparse.spmatrix | DCSX | LinearOperator | NDArray,
    x: NDArray,
) -> NDArray:
    """Computes ``matrix @ x`` using real arithmetic when ``matrix`` is real.

    When ``matrix`` has a real floating dtype and ``x`` is complex, views
    ``x`` of shape ``(n, p)`` as a real array of shape ``(n, 2 * p)``,
    performs the real matrix-matrix product, and views the result back as
    complex. This avoids promoting ``matrix`` to complex and halves memory
    bandwidth for sparse matrix-vector products.

    Parameters
    ----------
    matrix : sparse.spmatrix, DCSX, LinearOperator, or NDArray
        Linear operator or matrix of shape ``(m, n)``.
    x : NDArray
        Input vector of shape ``(n,)`` or block of shape ``(n, p)``.

    Returns
    -------
    NDArray
        Product ``matrix @ x`` of shape ``(m,)`` or ``(m, p)``.

    """
    x_arr = xp.asarray(x)
    mat_dtype = xp.dtype(matrix.dtype)
    if xp.issubdtype(mat_dtype, xp.floating) and xp.iscomplexobj(x_arr):
        is_1d = x_arr.ndim == 1
        x_2d = x_arr[:, None] if is_1d else x_arr
        out_dtype = xp.result_type(mat_dtype, x_2d.dtype)
        real_dtype = xp.real(xp.empty(0, dtype=out_dtype)).dtype
        x_cast = x_2d.astype(out_dtype, copy=False)
        x_real = xp.ascontiguousarray(x_cast).view(real_dtype)
        if x_real.dtype != mat_dtype:
            x_real = x_real.astype(mat_dtype, copy=False)
        y_real = matrix @ x_real
        y_real = xp.ascontiguousarray(y_real, dtype=real_dtype)
        y = y_real.view(_complex_dtype_for_real(real_dtype))
        return y[:, 0] if is_1d else y
    return matrix @ x_arr


@dataclass(frozen=True)
class LowRankBlock:
    """Compact block-supported low-rank contribution :math:`E_r U C V E_c^T`.

    Parameters
    ----------
    row_indices : NDArray
        1D integer global row indices of length ``m_b`` where ``u`` is
        supported.
    col_indices : NDArray
        1D integer global column indices of length ``n_b`` where ``v`` is
        supported.
    u : NDArray
        Dense left factor of shape ``(m_b, r_b)``.
    v : NDArray
        Dense right factor of shape ``(r_b, n_b)``.
    c : NDArray, optional
        Core coupling of shape ``(r_b,)`` (diagonal) or ``(r_b, r_b)``
        (dense). If both ``c`` and ``c_inv`` are ``None``, identity is
        assumed.
    c_inv : NDArray, optional
        Inverse of ``c`` with the same shape convention. Useful when the
        inverse is known directly (e.g., ``-eig_reflected`` for QTBM OBC).

    """

    row_indices: NDArray
    col_indices: NDArray
    u: NDArray
    v: NDArray
    c: NDArray | None = None
    c_inv: NDArray | None = None


def _validate_core(
    arr: NDArray | None,
    rank: int,
    name: str,
) -> NDArray | None:
    """Validates a 1D diagonal or 2D dense core coupling matrix."""
    if arr is None:
        return None
    out = xp.asarray(arr)
    if out.ndim == 1:
        if out.shape != (rank,):
            raise ValueError(f"{name} 1D shape {out.shape} does not match rank {rank}.")
    elif out.ndim == 2:
        if out.shape != (rank, rank):
            raise ValueError(
                f"{name} 2D shape {out.shape} does not match ({rank}, {rank})."
            )
    else:
        raise ValueError(f"{name} must be 1D or 2D, got ndim={out.ndim}.")
    return out


def _invert_core(arr: NDArray) -> NDArray:
    """Inverts a 1D diagonal or 2D dense core matrix."""
    if arr.size == 0:
        return arr.copy()
    if arr.ndim == 1:
        return 1.0 / arr
    return xp.linalg.inv(arr)


def _core_as_2d(arr: NDArray | None, rank: int, dtype: xp.dtype) -> NDArray:
    """Converts a None / 1D / 2D core matrix to a dense 2D array."""
    if arr is None:
        return xp.eye(rank, dtype=dtype)
    if arr.ndim == 1:
        return xp.diag(arr.astype(dtype, copy=False))
    return arr.astype(dtype, copy=False)


class LowRankUpdate:
    """Low-rank matrix perturbation :math:`\\Delta A = U C V`.

    Represents an ``(m, n)`` rank-``r`` update with left factor ``u`` of
    shape ``(m, r)``, right factor ``v`` of shape ``(r, n)``, and optional
    core coupling ``c`` (identity if ``None``, diagonal if 1D ``(r,)``, or
    dense if 2D ``(r, r)``). Either ``c``, ``c_inv``, or both may be
    provided; the other is computed lazily when needed.

    Parameters
    ----------
    u : sparse.spmatrix or NDArray
        Left factor of shape ``(m, r)``.
    v : sparse.spmatrix or NDArray
        Right factor of shape ``(r, n)``.
    c : NDArray, optional
        Core matrix of shape ``(r,)`` or ``(r, r)``.
    c_inv : NDArray, optional
        Inverse core matrix of shape ``(r,)`` or ``(r, r)``.

    """

    def __init__(
        self,
        u: sparse.spmatrix | NDArray,
        v: sparse.spmatrix | NDArray,
        c: NDArray | None = None,
        *,
        c_inv: NDArray | None = None,
    ) -> None:
        if u.ndim != 2 or v.ndim != 2:
            raise ValueError(f"u and v must be 2D, got shapes {u.shape} and {v.shape}.")
        if u.shape[1] != v.shape[0]:
            raise ValueError(
                f"Inner dimensions of u {u.shape} and v {v.shape} do not match."
            )

        rank = int(u.shape[1])
        self.u: sparse.spmatrix | NDArray = u
        self.v: sparse.spmatrix | NDArray = v
        self._c: NDArray | None = _validate_core(c, rank, "c")
        self._c_inv: NDArray | None = _validate_core(c_inv, rank, "c_inv")
        self.shape: tuple[int, int] = (int(u.shape[0]), int(v.shape[1]))
        self.rank: int = rank

        dtypes = [xp.dtype(u.dtype), xp.dtype(v.dtype)]
        if self._c is not None:
            dtypes.append(self._c.dtype)
        if self._c_inv is not None:
            dtypes.append(self._c_inv.dtype)
        self.dtype: xp.dtype = xp.result_type(*dtypes)

    @property
    def is_diagonal_core(self) -> bool:
        """Whether the core matrix ``C`` is identity or 1D diagonal."""
        if self._c is not None:
            return self._c.ndim == 1
        if self._c_inv is not None:
            return self._c_inv.ndim == 1
        return True

    def get_c(self) -> NDArray | None:
        """Returns ``C`` (``None`` for identity), computing from ``C^{-1}`` if needed."""
        if self._c is None and self._c_inv is not None:
            self._c = _invert_core(self._c_inv)
        return self._c

    def get_c_inv(self) -> NDArray | None:
        """Returns ``C^{-1}`` (``None`` for identity), computing from ``C`` if needed."""
        if self._c_inv is None and self._c is not None:
            self._c_inv = _invert_core(self._c)
        return self._c_inv

    def u_as_dense(self) -> NDArray:
        """Returns ``U`` as a dense array of shape ``(m, r)`` preserving ``u.dtype``."""
        if sparse.issparse(self.u):
            return self.u.toarray()
        return xp.asarray(self.u)

    def apply(self, x: NDArray) -> NDArray:
        """Applies :math:`(U C V) x` to a 1D vector or 2D block ``x``."""
        x_arr = xp.asarray(x)
        is_1d = x_arr.ndim == 1
        out_dtype = xp.result_type(self.dtype, x_arr.dtype)
        out_shape = (self.shape[0],) if is_1d else (self.shape[0], x_arr.shape[1])

        if self.rank == 0:
            return xp.zeros(out_shape, dtype=out_dtype)
        if sparse.issparse(self.u) and self.u.nnz == 0:
            return xp.zeros(out_shape, dtype=out_dtype)
        if sparse.issparse(self.v) and self.v.nnz == 0:
            return xp.zeros(out_shape, dtype=out_dtype)

        x_2d = x_arr[:, None] if is_1d else x_arr
        if x_2d.shape[1] == 0:
            return xp.empty((self.shape[0], 0), dtype=out_dtype)

        vx = real_aware_spmm(self.v, x_2d)
        c = self.get_c()
        if c is None:
            cvx = vx
        elif c.ndim == 1:
            cvx = c[:, None] * vx
        else:
            cvx = c @ vx

        y = real_aware_spmm(self.u, cvx).astype(out_dtype, copy=False)
        return y[:, 0] if is_1d else y

    def __matmul__(self, x: NDArray) -> NDArray:
        return self.apply(x)

    def slice_rows(self, start: int, end: int) -> "LowRankUpdate":
        """Slices rows ``[start, end)`` of ``U`` for distributed row-block operators."""
        if sparse.issparse(self.u):
            u_slice = self.u.tocsr()[start:end, :]
        else:
            u_slice = self.u[start:end, :]
        return LowRankUpdate(u_slice, self.v, self._c, c_inv=self._c_inv)

    def restrict(self, indices: NDArray) -> "LowRankUpdate":
        """Restricts a square update to principal submatrix ``indices``.

        Computes :math:`(R U) C (V R^T)` where :math:`R` selects rows and
        columns in ``indices``. When ``C`` is diagonal or identity, modes
        whose restricted column in ``U`` or row in ``V`` is identically
        zero are pruned automatically.

        Parameters
        ----------
        indices : NDArray
            1D integer array of global indices defining the subdomain.

        Returns
        -------
        LowRankUpdate
            Restricted update of shape ``(len(indices), len(indices))``.

        """
        if self.shape[0] != self.shape[1]:
            raise ValueError(
                f"restrict() requires a square update, got shape {self.shape}."
            )
        idx = xp.asarray(indices, dtype=xp.int64)
        k = int(idx.size)
        if self.rank == 0 or k == 0:
            return LowRankUpdate.empty((k, k), dtype=self.dtype)

        u_sub = self.u.tocsr()[idx, :] if sparse.issparse(self.u) else self.u[idx, :]
        v_sub = self.v.tocsc()[:, idx] if sparse.issparse(self.v) else self.v[:, idx]

        if sparse.issparse(u_sub) and u_sub.nnz == 0:
            return LowRankUpdate.empty((k, k), dtype=self.dtype)
        if sparse.issparse(v_sub) and v_sub.nnz == 0:
            return LowRankUpdate.empty((k, k), dtype=self.dtype)

        if not self.is_diagonal_core:
            return LowRankUpdate(u_sub, v_sub, self._c, c_inv=self._c_inv)

        if sparse.issparse(u_sub):
            u_csc = u_sub.tocsc()
            u_active = xp.diff(u_csc.indptr) > 0
        else:
            u_csc = None
            u_active = xp.any(u_sub != 0, axis=0)

        if sparse.issparse(v_sub):
            v_csr = v_sub.tocsr()
            v_active = xp.diff(v_csr.indptr) > 0
        else:
            v_csr = None
            v_active = xp.any(v_sub != 0, axis=1)

        active = u_active & v_active
        if not bool(xp.any(active)):
            return LowRankUpdate.empty((k, k), dtype=self.dtype)

        if bool(xp.all(active)):
            return LowRankUpdate(u_sub, v_sub, self._c, c_inv=self._c_inv)

        active_idx = xp.flatnonzero(active)
        u_pruned = (
            u_csc[:, active_idx].tocsr() if u_csc is not None else u_sub[:, active_idx]
        )
        v_pruned = (
            v_csr[active_idx, :].tocsr() if v_csr is not None else v_sub[active_idx, :]
        )
        c_pruned = None if self._c is None else self._c[active_idx]
        c_inv_pruned = None if self._c_inv is None else self._c_inv[active_idx]
        return LowRankUpdate(u_pruned, v_pruned, c_pruned, c_inv=c_inv_pruned)

    def to_dense(self) -> NDArray:
        """Materializes :math:`U C V` as a dense ``(m, n)`` array."""
        if self.rank == 0:
            return xp.zeros(self.shape, dtype=self.dtype)
        u_dense = self.u_as_dense().astype(self.dtype, copy=False)
        v_dense = (
            self.v.toarray().astype(self.dtype, copy=False)
            if sparse.issparse(self.v)
            else xp.asarray(self.v, dtype=self.dtype)
        )
        c = self.get_c()
        if c is None:
            return u_dense @ v_dense
        if c.ndim == 1:
            return (u_dense * c[None, :]) @ v_dense
        return (u_dense @ c) @ v_dense

    @classmethod
    def empty(
        cls, shape: tuple[int, int], dtype: Any = xp.complex128
    ) -> "LowRankUpdate":
        """Creates an empty (rank-0) update of the given shape."""
        dt = xp.dtype(dtype)
        u = sparse.csr_matrix((shape[0], 0), dtype=dt)
        v = sparse.csr_matrix((0, shape[1]), dtype=dt)
        return cls(u, v)

    @classmethod
    def from_diagonal(
        cls,
        indices: NDArray,
        values: NDArray,
        n: int,
    ) -> "LowRankUpdate":
        """Creates a diagonal-on-subset update :math:`E_I \\operatorname{diag}(d) E_I^T`.

        Zero entries in ``values`` are filtered out so that ``C^{-1}`` is
        always finite and well-defined. The selector matrices ``U = E_I``
        and ``V = E_I^T`` are stored as real sparse matrices, keeping
        :math:`A_0^{-1} U` real when :math:`A_0` is real.

        Parameters
        ----------
        indices : NDArray
            1D integer indices of the perturbed diagonal entries.
        values : NDArray
            1D diagonal perturbation values at ``indices``.
        n : int
            Matrix dimension (produces an ``(n, n)`` update).

        Returns
        -------
        LowRankUpdate
            Diagonal-on-subset low-rank update.

        """
        idx = xp.asarray(indices, dtype=xp.int64)
        vals = xp.asarray(values)
        if idx.ndim != 1 or vals.ndim != 1 or idx.size != vals.size:
            raise ValueError(
                f"indices {idx.shape} and values {vals.shape} must be 1D of equal length."
            )
        nz = vals != 0
        if not bool(xp.any(nz)):
            return cls.empty((n, n), dtype=vals.dtype)

        idx_nz = idx[nz]
        vals_nz = vals[nz]
        r = int(idx_nz.size)
        real_dtype = xp.real(xp.empty(0, dtype=vals_nz.dtype)).dtype
        ones = xp.ones(r, dtype=real_dtype)
        cols = xp.arange(r, dtype=xp.int64)
        u = sparse.csr_matrix((ones, (idx_nz, cols)), shape=(n, r), dtype=real_dtype)
        v = sparse.csr_matrix((ones, (cols, idx_nz)), shape=(r, n), dtype=real_dtype)
        return cls(u, v, c=vals_nz, c_inv=1.0 / vals_nz)

    @classmethod
    def from_blocks(
        cls,
        blocks: Sequence[LowRankBlock],
        shape: tuple[int, int],
        *,
        dtype: Any = None,
    ) -> "LowRankUpdate":
        """Assembles a single ``LowRankUpdate`` from block-supported terms.

        Ideal for contact OBC perturbations where each contact ``c``
        contributes a dense ``(m_c, r_c)`` left factor ``U_c`` and
        ``(r_c, m_c)`` right factor ``V_c`` supported on
        ``contact.orbital_indices``.

        Parameters
        ----------
        blocks : Sequence[LowRankBlock]
            Sequence of block-supported low-rank contributions.
        shape : tuple[int, int]
            Global operator shape ``(m, n)``.
        dtype : data-type, optional
            Optional dtype override for the assembled sparse factors.

        Returns
        -------
        LowRankUpdate
            Combined sparse-factor ``LowRankUpdate``.

        """
        non_empty = [
            b
            for b in blocks
            if b.u.shape[1] > 0 and b.row_indices.size > 0 and b.col_indices.size > 0
        ]
        if not non_empty:
            return cls.empty(shape, dtype=xp.complex128 if dtype is None else dtype)

        u_rows_list = []
        u_cols_list = []
        u_data_list = []
        v_rows_list = []
        v_cols_list = []
        v_data_list = []

        c_list: list[NDArray | None] = []
        c_inv_list: list[NDArray | None] = []
        ranks: list[int] = []

        col_offset = 0
        for blk in non_empty:
            row_idx = xp.asarray(blk.row_indices, dtype=xp.int64)
            col_idx = xp.asarray(blk.col_indices, dtype=xp.int64)
            u_b = xp.asarray(blk.u)
            v_b = xp.asarray(blk.v)
            if u_b.ndim != 2 or v_b.ndim != 2:
                raise ValueError("Block u and v must be 2D arrays.")
            if u_b.shape[0] != row_idx.size:
                raise ValueError(
                    f"Block u rows ({u_b.shape[0]}) != len(row_indices) ({row_idx.size})."
                )
            if v_b.shape[1] != col_idx.size:
                raise ValueError(
                    f"Block v cols ({v_b.shape[1]}) != len(col_indices) ({col_idx.size})."
                )
            if u_b.shape[1] != v_b.shape[0]:
                raise ValueError(
                    f"Block inner dimensions mismatch: u {u_b.shape}, v {v_b.shape}."
                )

            r_b = int(u_b.shape[1])
            ranks.append(r_b)
            c_b = _validate_core(blk.c, r_b, "c")
            c_inv_b = _validate_core(blk.c_inv, r_b, "c_inv")
            c_list.append(c_b)
            c_inv_list.append(c_inv_b)

            mode_idx = xp.arange(col_offset, col_offset + r_b, dtype=xp.int64)
            u_rows_list.append(xp.repeat(row_idx, r_b))
            u_cols_list.append(xp.tile(mode_idx, row_idx.size))
            u_data_list.append(xp.ascontiguousarray(u_b).ravel())

            v_rows_list.append(xp.repeat(mode_idx, col_idx.size))
            v_cols_list.append(xp.tile(col_idx, r_b))
            v_data_list.append(xp.ascontiguousarray(v_b).ravel())

            col_offset += r_b

        total_rank = col_offset
        u_dtype = (
            xp.dtype(dtype)
            if dtype is not None
            else xp.result_type(*(d.dtype for d in u_data_list))
        )
        v_dtype = (
            xp.dtype(dtype)
            if dtype is not None
            else xp.result_type(*(d.dtype for d in v_data_list))
        )

        u_csr = sparse.coo_matrix(
            (
                xp.concatenate([d.astype(u_dtype, copy=False) for d in u_data_list]),
                (xp.concatenate(u_rows_list), xp.concatenate(u_cols_list)),
            ),
            shape=(shape[0], total_rank),
            dtype=u_dtype,
        ).tocsr()
        v_csr = sparse.coo_matrix(
            (
                xp.concatenate([d.astype(v_dtype, copy=False) for d in v_data_list]),
                (xp.concatenate(v_rows_list), xp.concatenate(v_cols_list)),
            ),
            shape=(total_rank, shape[1]),
            dtype=v_dtype,
        ).tocsr()

        c_combined, c_inv_combined = _combine_cores(c_list, c_inv_list, ranks)
        return cls(u_csr, v_csr, c_combined, c_inv=c_inv_combined)

    @classmethod
    def combine(cls, *updates: "LowRankUpdate | None") -> "LowRankUpdate":
        """Stacks multiple ``LowRankUpdate``s of identical shape into one."""
        valid = [u for u in updates if u is not None]
        if not valid:
            raise ValueError("combine() requires at least one LowRankUpdate.")

        shape = valid[0].shape
        for upd in valid[1:]:
            if upd.shape != shape:
                raise ValueError(
                    f"Cannot combine updates of shapes {shape} and {upd.shape}."
                )

        non_empty = [u for u in valid if u.rank > 0]
        if not non_empty:
            dtype = xp.result_type(*(u.dtype for u in valid))
            return cls.empty(shape, dtype=dtype)
        if len(non_empty) == 1:
            return non_empty[0]

        u_dtype = xp.result_type(*(xp.dtype(u.u.dtype) for u in non_empty))
        v_dtype = xp.result_type(*(xp.dtype(u.v.dtype) for u in non_empty))

        any_u_sparse = any(sparse.issparse(u.u) for u in non_empty)
        if any_u_sparse:
            u_parts = [
                (
                    u.u.astype(u_dtype, copy=False)
                    if sparse.issparse(u.u)
                    else sparse.csr_matrix(xp.asarray(u.u, dtype=u_dtype))
                )
                for u in non_empty
            ]
            u_cat: sparse.spmatrix | NDArray = sparse.hstack(u_parts, format="csr")
        else:
            u_cat = xp.hstack([xp.asarray(u.u, dtype=u_dtype) for u in non_empty])

        any_v_sparse = any(sparse.issparse(u.v) for u in non_empty)
        if any_v_sparse:
            v_parts = [
                (
                    u.v.astype(v_dtype, copy=False)
                    if sparse.issparse(u.v)
                    else sparse.csr_matrix(xp.asarray(u.v, dtype=v_dtype))
                )
                for u in non_empty
            ]
            v_cat: sparse.spmatrix | NDArray = sparse.vstack(v_parts, format="csr")
        else:
            v_cat = xp.vstack([xp.asarray(u.v, dtype=v_dtype) for u in non_empty])

        c_combined, c_inv_combined = _combine_cores(
            [u._c for u in non_empty],
            [u._c_inv for u in non_empty],
            [u.rank for u in non_empty],
        )
        return cls(u_cat, v_cat, c_combined, c_inv=c_inv_combined)

    def __add__(self, other: "LowRankUpdate") -> "LowRankUpdate":
        if not isinstance(other, LowRankUpdate):
            return NotImplemented
        return LowRankUpdate.combine(self, other)


def _combine_cores(
    c_list: list[NDArray | None],
    c_inv_list: list[NDArray | None],
    ranks: list[int],
) -> tuple[NDArray | None, NDArray | None]:
    """Combines per-block/per-update core matrices into a single core."""
    if all(c is None for c in c_list) and all(ci is None for ci in c_inv_list):
        return None, None

    all_diag = all(
        (c is None or c.ndim == 1) and (ci is None or ci.ndim == 1)
        for c, ci in zip(c_list, c_inv_list)
    )

    if all_diag:
        has_c = any(c is not None for c in c_list)
        has_c_inv = any(ci is not None for ci in c_inv_list)
        c_out = None
        c_inv_out = None
        if has_c:
            parts = []
            for c, ci, r in zip(c_list, c_inv_list, ranks):
                if c is not None:
                    parts.append(c)
                elif ci is not None:
                    parts.append(1.0 / ci)
                else:
                    parts.append(xp.ones(r, dtype=xp.float64))
            c_dtype = xp.result_type(*(p.dtype for p in parts))
            c_out = xp.concatenate([p.astype(c_dtype, copy=False) for p in parts])
        if has_c_inv:
            parts = []
            for c, ci, r in zip(c_list, c_inv_list, ranks):
                if ci is not None:
                    parts.append(ci)
                elif c is not None:
                    parts.append(1.0 / c)
                else:
                    parts.append(xp.ones(r, dtype=xp.float64))
            ci_dtype = xp.result_type(*(p.dtype for p in parts))
            c_inv_out = xp.concatenate([p.astype(ci_dtype, copy=False) for p in parts])
        return c_out, c_inv_out

    # At least one block has a dense 2D core: build block-diagonal 2D core.
    total_rank = sum(ranks)
    resolved_c = []
    for c, ci, r in zip(c_list, c_inv_list, ranks):
        if c is not None:
            resolved_c.append(c)
        elif ci is not None:
            resolved_c.append(_invert_core(ci))
        else:
            resolved_c.append(None)
    core_dtypes = [x.dtype for x in resolved_c if x is not None]
    core_dtype = xp.result_type(*core_dtypes) if core_dtypes else xp.float64
    c_2d = xp.zeros((total_rank, total_rank), dtype=core_dtype)
    offset = 0
    for c_part, r in zip(resolved_c, ranks):
        c_2d[offset : offset + r, offset : offset + r] = _core_as_2d(
            c_part, r, core_dtype
        )
        offset += r
    return c_2d, None


def _all_reduce_sum(arr: NDArray, subcomm: _SubCommunicator | None) -> NDArray:
    """Sums an array across all ranks in `subcomm` (NCCL-safe for complex)."""
    if subcomm is None or subcomm.size == 1:
        return arr
    send = xp.ascontiguousarray(arr)
    if xp.iscomplexobj(send):
        real_dtype = xp.real(xp.empty(0, dtype=send.dtype)).dtype
        send_real = send.view(real_dtype)
        recv_real = xp.empty_like(send_real)
        subcomm.all_reduce(send_real, recv_real, op="sum")
        return recv_real.view(send.dtype)
    recv = xp.empty_like(send)
    subcomm.all_reduce(send, recv, op="sum")
    return recv


class LowRankOperator(LinearOperator):
    """Linear operator :math:`A = A_0 + U C V` with two-step application.

    Evaluates :math:`A x = A_0 x + U (C (V x))` without forming the dense
    sum :math:`A_0 + U C V`. When ``base`` (:math:`A_0`) is real and ``x``
    is complex, :math:`A_0 x` is computed in real arithmetic via
    :func:`real_aware_spmm`.

    Supports both serial ``(n, n)`` and row-distributed ``(n_local, n_global)``
    operators (compatible with :class:`~qtmg.gmres.gmres.BlockGMRES`,
    :class:`~qtmg.schwarz.schwarz.SchwarzPreconditioner`,
    :class:`~qtmg.basis.coarse_solve.CoarsePreconditioner`, and
    :mod:`qtmg.pipelines`).

    When `base` is a row-distributed `DCSX` (`comm.block.size > 1`) and
    `local_rows` is provided, applying this operator accepts row-distributed
    `x` of shape `(n_local,)` or `(n_local, p)` directly (using `DCSX`'s
    halo-exchange SpMM, which requires a structurally symmetric sparsity
    graph on `base`, and a small `(rank, p)` all-reduce for `V x`).

    Parameters
    ----------
    base : sparse.spmatrix, DCSX, LinearOperator, or NDArray
        Base linear operator :math:`A_0` of shape ``(m, n)``.
    update : LowRankUpdate, optional
        Low-rank perturbation :math:`U C V`. May have global shape
        ``(n, n)`` (when ``local_rows`` is given for a row-distributed
        operator) or local shape ``(m, n)``.
    local_rows : tuple[int, int], optional
        Exclusive ``(start_row, end_row)`` row range owned by this rank
        when ``update`` is provided in global shape ``(n, n)``.
    dtype : data-type, optional
        Operator data type. Defaults to promoting ``base.dtype`` and
        ``update.dtype``.
    comm : _SubCommunicator, optional
        Subcommunicator used for the distributed low-rank reduction when
        `base` is a distributed `DCSX`. Defaults to `qttools.comm.comm.block`.

    """

    def __init__(
        self,
        base: sparse.spmatrix | DCSX | LinearOperator | NDArray,
        update: LowRankUpdate | None = None,
        *,
        local_rows: tuple[int, int] | None = None,
        dtype: Any = None,
        comm: _SubCommunicator | None = None,
    ) -> None:
        shape = tuple(int(s) for s in base.shape)
        if len(shape) != 2:
            raise ValueError(f"base must be 2D, got shape {shape}.")

        local_update: LowRankUpdate | None
        if update is None:
            local_update = None
        elif local_rows is not None:
            start, end = int(local_rows[0]), int(local_rows[1])
            if end - start != shape[0]:
                raise ValueError(
                    f"local_rows {(start, end)} length ({end - start}) does not "
                    f"match base.shape[0] ({shape[0]})."
                )
            if update.shape != (shape[1], shape[1]):
                raise ValueError(
                    f"Global update shape {update.shape} does not match "
                    f"{(shape[1], shape[1])}."
                )
            local_update = update.slice_rows(start, end)
        else:
            if update.shape != shape:
                raise ValueError(
                    f"update shape {update.shape} does not match base shape {shape}."
                )
            local_update = update

        if dtype is None:
            resolved_dtype = (
                xp.result_type(base.dtype, update.dtype)
                if update is not None
                else xp.dtype(base.dtype)
            )
        else:
            resolved_dtype = xp.dtype(dtype)

        super().__init__(dtype=resolved_dtype, shape=shape)
        self.base = base
        self.update: LowRankUpdate | None = update
        self.local_rows: tuple[int, int] | None = (
            (int(local_rows[0]), int(local_rows[1])) if local_rows is not None else None
        )
        self._local_update: LowRankUpdate | None = local_update

        subcomm = comm if comm is not None else getattr(qttools_comm, "block", None)
        self._comm: _SubCommunicator | None = subcomm
        self._is_distributed_input: bool = (
            isinstance(base, DCSX)
            and self.local_rows is not None
            and subcomm is not None
            and subcomm.size > 1
        )
        self._local_v: sparse.spmatrix | NDArray | None = None
        if (
            self._is_distributed_input
            and self._local_update is not None
            and self._local_update.rank > 0
        ):
            assert self.local_rows is not None
            start, end = self.local_rows
            v = self._local_update.v
            if sparse.issparse(v):
                self._local_v = v.tocsc()[:, start:end].tocsr()
            else:
                self._local_v = v[:, start:end]

    @property
    def is_distributed_input(self) -> bool:
        """Whether applying this operator expects row-distributed local `x`."""
        return self._is_distributed_input

    def _apply_distributed_update(self, x: NDArray) -> NDArray:
        """Applies distributed `(U_local C V) x` to row-distributed `x`."""
        assert self._local_update is not None
        assert self._local_v is not None
        x_arr = xp.asarray(x)
        is_1d = x_arr.ndim == 1
        out_dtype = xp.result_type(self._local_update.dtype, x_arr.dtype)
        x_2d = x_arr[:, None] if is_1d else x_arr
        if x_2d.shape[1] == 0:
            return xp.empty((self.shape[0], 0), dtype=out_dtype)

        vx_local = real_aware_spmm(self._local_v, x_2d)
        vx = _all_reduce_sum(vx_local, self._comm)

        if sparse.issparse(self._local_update.u) and self._local_update.u.nnz == 0:
            out_shape = (self.shape[0],) if is_1d else (self.shape[0], x_2d.shape[1])
            return xp.zeros(out_shape, dtype=out_dtype)

        c = self._local_update.get_c()
        if c is None:
            cvx = vx
        elif c.ndim == 1:
            cvx = c[:, None] * vx
        else:
            cvx = c @ vx

        y = real_aware_spmm(self._local_update.u, cvx).astype(out_dtype, copy=False)
        return y[:, 0] if is_1d else y

    @profiler.profile(label="LowRankOperator: apply", level="debug")
    def _apply(self, x: NDArray) -> NDArray:
        if self._is_distributed_input:
            x_arr = xp.asarray(x)
            if x_arr.shape[0] != self.shape[0]:
                raise ValueError(
                    f"Expected local input with {self.shape[0]} rows, got {x_arr.shape[0]}."
                )
            y = real_aware_spmm(self.base, x_arr)
            if self._local_update is not None and self._local_update.rank > 0:
                y = y + self._apply_distributed_update(x_arr)
            return y.astype(xp.result_type(self.dtype, x_arr.dtype), copy=False)

        y = real_aware_spmm(self.base, x)
        if self._local_update is not None and self._local_update.rank > 0:
            y = y + self._local_update.apply(x)
        return y.astype(xp.result_type(self.dtype, xp.asarray(x).dtype), copy=False)

    def __matmul__(self, x: NDArray) -> NDArray:
        if self._is_distributed_input:
            return self._apply(x)
        return super().__matmul__(x)

    def matvec(self, x: NDArray) -> NDArray:
        if self._is_distributed_input:
            return self._apply(x)
        return super().matvec(x)

    def matmat(self, X: NDArray) -> NDArray:
        if self._is_distributed_input:
            return self._apply(X)
        return super().matmat(X)

    def _matvec(self, x: NDArray) -> NDArray:
        return self._apply(x)

    def _matmat(self, x: NDArray) -> NDArray:
        return self._apply(x)
