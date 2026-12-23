# Copyright (c) 2024-2026 ETH Zurich and the authors of the qttools package.

"""Distributed Extended Compressed Sparse Row (CSX) format with stack support."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.sparse import get_index_dtype

from qttools import NDArray, sparse, xp
from qttools.comm import comm
from qttools.comm.comm import _SubCommunicator
from qttools.datastructures.csx import CSX, symmetry_ops
from qttools.datastructures.csx_routines import make_canonical_coo
from qttools.utils.gpu_utils import free_mempool, get_host

if xp.__name__ == "cupy":
    from cupy.cuda import device as _cupy_device
    from cupy_backends.cuda.libs import cusparse as _cusparse
    from cupyx import cusparse as _cupyx_cusparse
    from cupyx.cusparse import _dtype_to_IndexType


def _csr_spmm_row_major_cupy(
    row_ptr: NDArray,
    col_ind: NDArray,
    data: NDArray,
    shape: tuple[int, int],
    x_2d: NDArray,
    out_2d: NDArray,
) -> None:
    """Computes `out_2d = A @ x_2d` directly on C-contiguous arrays via cuSPARSE.

    Uses `CUSPARSE_ORDER_ROW` descriptors and `CUSPARSE_MM_ALG_DEFAULT`
    (which dispatches to the coalesced row-major CSR SpMM kernel), avoiding
    both `sum_duplicates()` and F-order copies/transposes.
    """
    m, k = shape
    n = int(x_2d.shape[1])
    if data.size == 0 or m == 0 or n == 0:
        out_2d.fill(0)
        return

    out_dtype = out_2d.dtype
    data_c = (
        data
        if (data.dtype == out_dtype and data.flags.c_contiguous)
        else xp.ascontiguousarray(data, dtype=out_dtype)
    )
    x_c = (
        x_2d
        if (x_2d.dtype == out_dtype and x_2d.flags.c_contiguous)
        else xp.ascontiguousarray(x_2d, dtype=out_dtype)
    )
    cuda_dtype = _cupyx_cusparse._dtype.to_cuda_dtype(out_dtype)
    idx_base = _cusparse.CUSPARSE_INDEX_BASE_ZERO
    op_n = _cusparse.CUSPARSE_OPERATION_NON_TRANSPOSE
    alg = _cusparse.CUSPARSE_MM_ALG_DEFAULT

    alpha = np.array(1, dtype=out_dtype)
    beta = np.array(0, dtype=out_dtype)
    handle = _cupy_device.get_cusparse_handle()

    desc_a = _cusparse.createCsr(
        m,
        k,
        int(data_c.size),
        row_ptr.data.ptr,
        col_ind.data.ptr,
        data_c.data.ptr,
        _dtype_to_IndexType(row_ptr.dtype),
        _dtype_to_IndexType(col_ind.dtype),
        idx_base,
        cuda_dtype,
    )
    desc_b = _cusparse.createDnMat(
        k, n, n, x_c.data.ptr, cuda_dtype, _cusparse.CUSPARSE_ORDER_ROW
    )
    desc_c = _cusparse.createDnMat(
        m, n, n, out_2d.data.ptr, cuda_dtype, _cusparse.CUSPARSE_ORDER_ROW
    )
    try:
        buff_size = _cusparse.spMM_bufferSize(
            handle,
            op_n,
            op_n,
            alpha.ctypes.data,
            desc_a,
            desc_b,
            beta.ctypes.data,
            desc_c,
            cuda_dtype,
            alg,
        )
        buff = xp.empty(buff_size, dtype=xp.int8)
        _cusparse.spMM(
            handle,
            op_n,
            op_n,
            alpha.ctypes.data,
            desc_a,
            desc_b,
            beta.ctypes.data,
            desc_c,
            cuda_dtype,
            alg,
            buff.data.ptr,
        )
    finally:
        _cusparse.destroySpMat(desc_a)
        _cusparse.destroyDnMat(desc_b)
        _cusparse.destroyDnMat(desc_c)


@dataclass(frozen=True)
class _SymmetryExpandPlan:
    """Host-resident `int32` scatter plan for zero-sort symmetry expansion."""

    nnz_expanded: int
    dst_self: np.ndarray
    dst_local: np.ndarray
    local_indices: np.ndarray
    dst_recv: dict[int, np.ndarray]


@dataclass(frozen=True)
class _SpmmPlan:
    """Cached halo-exchange and compact-column SpMM plan for a structurally
    symmetric, unsymmetrized `DCSX` matrix.
    """

    n_compact: int
    local_slice: slice
    recv_slices: dict[int, slice]
    send_indices: dict[int, NDArray]
    compact_col_ind: NDArray


def _as_nccl_view(arr: NDArray, *, allow_copy: bool = True) -> NDArray:
    """Returns a C-contiguous NCCL-compatible real view of `arr`."""
    if not arr.flags.c_contiguous:
        if not allow_copy:
            raise ValueError(
                "Receive buffer must be C-contiguous for NCCL communication."
            )
        arr = xp.ascontiguousarray(arr)
    if xp.iscomplexobj(arr):
        real_dtype = xp.real(xp.empty(0, dtype=arr.dtype)).dtype
        return arr.view(real_dtype)
    return arr


def _exchange_symmetric_buffers(
    subcomm: _SubCommunicator,
    send_bufs: dict[int, NDArray],
    recv_bufs: dict[int, NDArray],
) -> None:
    """Exchanges matched point-to-point buffers for a symmetric peer graph.

    Supports all `qttools.comm` backends (`nccl`, `device_mpi`, and
    `host_mpi`). Both `send_bufs` and `recv_bufs` must contain the same
    set of peer ranks.

    Parameters
    ----------
    subcomm : _SubCommunicator
        Communicator across which buffers are exchanged.
    send_bufs : dict[int, NDArray]
        Mapping `peer_rank -> contiguous send buffer`.
    recv_bufs : dict[int, NDArray]
        Mapping `peer_rank -> preallocated contiguous receive buffer`.

    """
    active_peers = sorted(
        p for p in send_bufs if send_bufs[p].size > 0 or recv_bufs[p].size > 0
    )
    if not active_peers:
        return

    backend = subcomm._backend
    if backend == "host_mpi":
        for p in active_peers:
            subcomm.send_recv(
                xp.ascontiguousarray(send_bufs[p]),
                dest=p,
                recvbuf=recv_bufs[p],
                source=p,
                backend="host_mpi",
            )
        return

    use_nccl_view = backend == "nccl"
    prepared_recvs = {
        p: (
            _as_nccl_view(recv_bufs[p], allow_copy=False)
            if use_nccl_view
            else recv_bufs[p]
        )
        for p in active_peers
    }
    prepared_sends = {
        p: (
            _as_nccl_view(send_bufs[p], allow_copy=True)
            if use_nccl_view
            else xp.ascontiguousarray(send_bufs[p])
        )
        for p in active_peers
    }
    requests = []
    subcomm.group_start(backend)
    for p in active_peers:
        requests.append(subcomm.irecv(prepared_recvs[p], source=p, backend=backend))
        requests.append(subcomm.isend(prepared_sends[p], dest=p, backend=backend))
    subcomm.group_end(backend, requests)


class DCSX:
    """Distributed Extended Compressed Sparse Row (CSX) format with
    stack support.

    Parameters
    ----------
    dtype : xp.dtype[xp.generic]
        Data type of the matrix elements.
    num_rows : int
        Number of rows in the local matrix.
    num_cols : int
        Number of columns in the local matrix.
    row_offsets : NDArray
        Array of cumulative row counts across all ranks in the block
        communicator.
    local_stack_shape : tuple[int, ...]
        Shape of the local stack for this rank.
    row_ptr : NDArray
        Row pointer array for the local matrix in CSR format.
    row_ind : NDArray
        Row indices for the local matrix in COO format. Added for the
        extended CSX format.
    col_ind : NDArray
        Column indices for the local matrix in CSR format.
    symmetry : str | None, optional
        The symmetry of the matrix. This can be "symmetric",
        "hermitian", "skew-symmetric", "skew-hermitian", or None.
        Default is None.

    """

    _DELEGATED = [
        "dtype",
        "num_rows",
        "num_cols",
        "index_type",
        "local_stack_shape",
        "shape",
        "row_ptr",
        "row_ind",
        "col_ind",
        "nnz",
        "symmetry",
        "allocate_data",
        "free_data",
        "toarray",
        "_get_update_indices",
        "multiply_",
        "tocoo",
        "tocsr",
        "add_",
        "_data",
        "get_tile",
    ]

    def __init__(
        self,
        _csx: CSX,
        row_offsets: NDArray,
    ):

        self._csx = _csx

        # Distribution of rows
        self.row_offsets = row_offsets

        # Graph analysis attributes. They are populated by the
        # `_graph_analysis` method and used in the `expand_symmetry`
        # method.
        self.is_neighbour: NDArray | None = None
        self.num_neighbour_indices: NDArray | None = None
        self.neighbour_indices: dict[int, NDArray] | None = None
        self._expand_plan: _SymmetryExpandPlan | None = None
        self._spmm_plan: _SpmmPlan | None = None

    def __getattr__(self, name: str):
        if name in self._DELEGATED:
            return getattr(self._csx, name)
        raise AttributeError(
            f"{type(self).__name__!r} object has no attribute {name!r}"
        )

    def __setattr__(self, name: str, value) -> None:
        if name in self._DELEGATED:
            raise AttributeError(
                f"{type(self).__name__!r} object attribute {name!r} is read-only "
                f"(it is delegated to the underlying CSX object)"
            )
        super().__setattr__(name, value)

    @property
    def data(self) -> NDArray:
        """Returns the local data."""
        if self._csx._data is None:
            raise ValueError("Data has not been allocated yet.")
        return self._csx._data

    @data.setter
    def data(self, value: NDArray) -> None:
        """Sets the local data."""
        if self._csx._data is None:
            raise ValueError("Data has not been allocated yet.")
        self._csx._data[...] = value

    def _to_dense(self) -> NDArray:
        """Returns the unsymmetrized dense array.

        Warning
        -------
        This is purely for testing purposes and should not be used in
        production code.

        Note
        ----
        This also unsymmetrizes the matrix if it is symmetric.

        Note
        ----
        This returns the global dense array, not just the local part.

        """
        global_rows = np.zeros((1,), dtype=self.index_type)
        comm.block.all_reduce(
            np.array([self.num_rows], dtype=self.index_type),
            global_rows,
            backend="device_mpi",
        )

        dense = xp.zeros(
            self.local_stack_shape + (global_rows[0], self.num_cols), dtype=self.dtype
        )
        for idx in np.ndindex(self.local_stack_shape):
            data = self.data[idx]
            tmp = sparse.coo_matrix(
                (data, (self.row_ind, self.col_ind)),
                shape=(self.num_rows, self.num_cols),
            ).toarray()

            tmp = comm.block.all_gather_v(tmp, axis=0)

            if self.symmetry is not None:
                tmp += xp.triu(symmetry_ops[self.symmetry](tmp), k=1).transpose()

            dense[idx] = tmp

        return dense

    def _communicate_quantity_blocking(self, quantity: NDArray) -> dict[int, NDArray]:
        """
        Communicates a quantity to the neighbours.

        The quantity can either be the row indices, column indices, or
        the data. The quantity is communicated to the neighbours based
        on the graph analysis performed in `_graph_analysis`.

        Parameters
        ----------
        quantity : NDArray
            The quantity to communicate.

        Returns
        -------
        dict[int, NDArray]
            A dictionary mapping the rank of each neighbour to the
            received quantity.

        """
        if (
            self.is_neighbour is None
            or self.num_neighbour_indices is None
            or self.neighbour_indices is None
        ):
            raise ValueError("Graph analysis has not been performed yet.")

        my_rank = comm.block.rank
        recv_buffer = {}

        # NOTE: We do not deadlock here since we send in ascending
        # order.
        # Blocking receives from lower-ranked neighbours
        for rank in range(my_rank):
            if self.is_neighbour[my_rank, rank]:
                recv_buffer[rank] = xp.empty(
                    quantity.shape[:-1] + (self.num_neighbour_indices[my_rank, rank],),
                    dtype=quantity.dtype,
                )
                comm.block.recv(buf=recv_buffer[rank], source=rank)

        # Blocking sends to higher-ranked neighbours
        for rank in range(my_rank + 1, comm.block.size):
            if self.is_neighbour[my_rank, rank]:
                send_buffer = xp.ascontiguousarray(
                    quantity[..., self.neighbour_indices[rank]]
                )
                comm.block.send(buf=send_buffer, dest=rank)

        return recv_buffer

    def _communicate_quantity_nonblocking(
        self, quantity: NDArray
    ) -> dict[int, NDArray]:
        """
        Communicates a quantity to the neighbours.

        The quantity can either be the row indices, column indices, or
        the data. The quantity is communicated to the neighbours based
        on the graph analysis performed in `_graph_analysis`.

        Parameters
        ----------
        quantity : NDArray
            The quantity to communicate.

        Returns
        -------
        dict[int, NDArray]
            A dictionary mapping the rank of each neighbour to the
            received quantity.

        """
        if (
            self.is_neighbour is None
            or self.num_neighbour_indices is None
            or self.neighbour_indices is None
        ):
            raise ValueError("Graph analysis has not been performed yet.")

        my_rank = comm.block.rank
        recv_buffer = {}

        for rank in range(comm.block.size):
            if rank < my_rank and self.is_neighbour[my_rank, rank]:
                recv_buffer[rank] = xp.empty(
                    quantity.shape[:-1] + (self.num_neighbour_indices[my_rank, rank],),
                    dtype=quantity.dtype,
                )

        # Prepare contiguous send buffers before group_start so device
        # synchronization covers the GPU gather before communication starts.
        send_buffers = {
            rank: xp.ascontiguousarray(quantity[..., self.neighbour_indices[rank]])
            for rank in range(comm.block.size)
            if rank > my_rank and self.is_neighbour[my_rank, rank]
        }

        # First communicate the col indices
        requests = []
        comm.block.group_start(comm.block._backend)
        for rank in range(comm.block.size):
            if rank == my_rank:
                continue

            # Post a send
            if rank in send_buffers:
                requests.append(comm.block.isend(buf=send_buffers[rank], dest=rank))

            # Post a receive
            if rank < my_rank and self.is_neighbour[my_rank, rank]:
                requests.append(comm.block.irecv(buf=recv_buffer[rank], source=rank))

        comm.block.group_end(comm.block._backend, requests)

        return recv_buffer

    def _communicate_quantity(self, quantity: NDArray) -> dict[int, NDArray]:
        """
        Communicates a quantity to the neighbours.

        The quantity can either be the row indices, column indices, or
        the data. The quantity is communicated to the neighbours based
        on the graph analysis performed in `_graph_analysis`.

        Parameters
        ----------
        quantity : NDArray
            The quantity to communicate.

        Returns
        -------
        dict[int, NDArray]
            A dictionary mapping the rank of each neighbour to the
            received quantity.

        """

        # When using host mpi, we need to do the communication with
        # blocking sends and receives.
        if comm.block._backend == "host_mpi":
            return self._communicate_quantity_blocking(quantity)

        else:
            return self._communicate_quantity_nonblocking(quantity)

    def _graph_analysis(self):
        """Performs a graph analysis to determine the neighbours of this rank.

        This populates the following attributes:
        - `is_neighbour`: A boolean array indicating whether each rank is a neighbour.
        - `num_neighbour_indices`: An array indicating the number of indices to send to each neighbour.
        - `neighbour_indices`: A dictionary mapping each neighbour rank to the indices to send to that neighbour.

        Note
        ----
        This method should only be called for symmetric matrices. For
        non-symmetric matrices, the graph analysis is not yet relevant.

        """

        if (
            self.is_neighbour is not None
            or self.num_neighbour_indices is not None
            or self.neighbour_indices is not None
        ):
            raise ValueError("Graph analysis has already been performed.")

        if self.symmetry is None:
            raise ValueError("Graph analysis is only relevant for symmetric matrices.")

        is_neighbour = np.zeros((1, comm.block.size), dtype=bool)
        num_neighbour_indices = np.zeros((1, comm.block.size), dtype=self.index_type)
        neighbour_indices = {}

        for rank in range(comm.block.size):
            indices = xp.argwhere(
                (self.col_ind < self.row_offsets[rank + 1])
                & (self.col_ind >= self.row_offsets[rank])
            ).ravel()

            # Do not include self connections in the neighbour list.
            if len(indices) > 0 and not (rank == comm.block.rank):
                is_neighbour[0, rank] = True
                num_neighbour_indices[0, rank] = len(indices)
                neighbour_indices[rank] = indices

        self.is_neighbour = np.empty(
            (comm.block.size, comm.block.size), dtype=is_neighbour.dtype
        )
        self.num_neighbour_indices = np.empty(
            (comm.block.size, comm.block.size), dtype=num_neighbour_indices.dtype
        )
        comm.block.all_gather(is_neighbour, self.is_neighbour, backend="device_mpi")
        comm.block.all_gather(
            num_neighbour_indices, self.num_neighbour_indices, backend="device_mpi"
        )
        # symmetrize the graph
        self.is_neighbour |= self.is_neighbour.T
        self.num_neighbour_indices += self.num_neighbour_indices.T

        self.neighbour_indices = neighbour_indices

    def _expand_sparsity(
        self,
    ) -> tuple[NDArray, NDArray, NDArray, NDArray]:
        """Expands the sparsity pattern of the DCSX matrix to include
        the symmetric entries.

        Returns
        -------
        tuple[NDArray, NDArray, NDArray, NDArray]
            The expanded row indices, column indices, the sorting
            indices, and the local indices. Last two outputs are for
            reuse in the `expand_symmetry` method.

        """
        if self.symmetry is None:
            raise ValueError("Symmetrization is only relevant for symmetric matrices.")
        if (
            self.is_neighbour is None
            or self.num_neighbour_indices is None
            or self.neighbour_indices is None
        ):
            self._graph_analysis()

        if self.neighbour_indices is None:
            raise ValueError("Graph analysis has not been performed yet.")

        recv_row_indices = self._communicate_quantity(self.row_ind)
        recv_col_indices = self._communicate_quantity(self.col_ind)

        # TODO: This could be optimized to avoid the concatenation and
        # sorting, but for now we will keep it simple.

        # Convert received global entries into their transposed local coordinates.
        new_row_ind = [self.row_ind] + [
            recv_col_indices[rank] - self.row_offsets[comm.block.rank]
            for rank in recv_col_indices.keys()
        ]
        new_col_ind = [self.col_ind] + [
            recv_row_indices[rank] + self.row_offsets[rank]
            for rank in recv_row_indices.keys()
        ]

        # NOTE: Need to account for the local symmetric entries.
        local_indices = xp.argwhere(
            (self.col_ind < self.row_offsets[comm.block.rank + 1])
            & (self.col_ind >= self.row_offsets[comm.block.rank])
        ).ravel()

        # Filter out the diagonal.
        local_indices = local_indices[
            self.col_ind[local_indices]
            != self.row_ind[local_indices] + self.row_offsets[comm.block.rank]
        ]
        new_row_ind.append(
            self.col_ind[local_indices] - self.row_offsets[comm.block.rank]
        )
        new_col_ind.append(
            self.row_ind[local_indices] + self.row_offsets[comm.block.rank]
        )

        nnz = np.sum([len(ind) for ind in new_row_ind])
        index_type = get_index_dtype(maxval=nnz)
        new_row_ind = [ind.astype(index_type) for ind in new_row_ind]
        new_col_ind = [ind.astype(index_type) for ind in new_col_ind]

        new_row_ind = xp.concatenate(new_row_ind, axis=-1, dtype=index_type)
        new_col_ind = xp.concatenate(new_col_ind, axis=-1, dtype=index_type)

        # Sort the indices and data to get the canonical format
        new_row_ind, new_col_ind, sort_idx = make_canonical_coo(
            row_ind=new_row_ind,
            col_ind=new_col_ind,
        )

        return new_row_ind, new_col_ind, sort_idx, local_indices

    def expand_sparsity(
        self,
    ) -> tuple[NDArray, NDArray]:
        """Expands the sparsity pattern of the DCSX matrix to include
        the symmetric entries.

        Returns
        -------
        tuple[NDArray, NDArray]
            The expanded row indices and column indices. The sorting
            indices can be used to sort the data array accordingly.

        """
        new_row_ind, new_col_ind, __, __ = self._expand_sparsity()
        return new_row_ind, new_col_ind

    def create_expanded_template(self) -> DCSX:
        """Creates a deallocated full (``symmetry=None``) ``DCSX`` template and
        caches a host-resident scatter plan for zero-sort symmetry expansion.

        Calling this once during initialization allows subsequent calls to
        :meth:`expand_symmetry` with ``out=template`` to scatter data directly
        into ``template.data`` in fixed-size chunks without running
        ``lexsort`` or concatenating full arrays on every energy point.

        Returns
        -------
        DCSX
            A deallocated (``_data is None``) full ``DCSX`` matrix with
            canonical sorted sparsity.

        """
        if self.symmetry == "upper-triangular":
            raise ValueError(
                "Symmetrization is not supported for upper-triangular matrices."
            )

        new_row_ind, new_col_ind, sort_idx, local_indices = self._expand_sparsity()
        nnz_expanded = int(new_row_ind.size)
        index_type = get_index_dtype(maxval=nnz_expanded)

        # Invert gather permutation `sort_idx` into scatter destinations:
        # unsorted[i] -> sorted[inv_perm[i]].
        inv_perm = xp.empty(nnz_expanded, dtype=index_type)
        inv_perm[sort_idx] = xp.arange(nnz_expanded, dtype=index_type)
        del sort_idx

        offset = int(self.nnz)
        dst_self = np.array(get_host(inv_perm[:offset]), copy=True)

        dst_recv: dict[int, np.ndarray] = {}
        my_rank = comm.block.rank
        for rank in range(comm.block.size):
            if rank < my_rank and self.is_neighbour[my_rank, rank]:
                n_r = int(self.num_neighbour_indices[my_rank, rank])
                dst_recv[rank] = np.array(
                    get_host(inv_perm[offset : offset + n_r]), copy=True
                )
                offset += n_r

        dst_local = np.array(get_host(inv_perm[offset:]), copy=True)
        local_indices_host = np.array(
            get_host(local_indices.astype(index_type, copy=False)), copy=True
        )
        del inv_perm, local_indices
        free_mempool()

        self._expand_plan = _SymmetryExpandPlan(
            nnz_expanded=nnz_expanded,
            dst_self=dst_self,
            dst_local=dst_local,
            local_indices=local_indices_host,
            dst_recv=dst_recv,
        )

        _csx = CSX(
            dtype=self.dtype,
            num_rows=self.num_rows,
            num_cols=self.num_cols,
            local_stack_shape=self.local_stack_shape,
            row_ind=new_row_ind,
            col_ind=new_col_ind,
        )
        return DCSX(_csx=_csx, row_offsets=self.row_offsets)

    def expand_symmetry(
        self,
        out: DCSX | None = None,
        *,
        chunk_size: int = 16_000_000,
    ) -> DCSX:
        """Symmetrizes the DCSX matrix.

        When ``out`` (created by :meth:`create_expanded_template`) is provided,
        allocates ``out.data`` if needed and scatters entries directly into
        ``out.data`` in chunks using the cached host-resident plan, avoiding
        repeated sorting and full-array concatenation.

        Parameters
        ----------
        out : DCSX, optional
            Pre-allocated or deallocated full ``DCSX`` template returned by
            :meth:`create_expanded_template`. If ``None`` (default), a new
            ``DCSX`` matrix is constructed.
        chunk_size : int, optional
            Number of elements scattered per GPU chunk when ``out`` is
            provided. Default is ``16_000_000``.

        Returns
        -------
        DCSX
            The symmetrized DCSX matrix.

        """
        if self.symmetry == "upper-triangular":
            raise ValueError(
                "Symmetrization is not supported for upper-triangular matrices."
            )

        if out is not None:
            if self.symmetry is None:
                raise ValueError(
                    "Symmetrization is only relevant for symmetric matrices."
                )
            if self._expand_plan is None:
                raise ValueError(
                    "No cached expansion plan on this DCSX. Call "
                    "create_expanded_template() first."
                )
            if chunk_size < 1:
                raise ValueError(f"chunk_size must be >= 1, got {chunk_size}.")

            plan = self._expand_plan
            if out.symmetry is not None:
                raise ValueError("Target 'out' DCSX must have symmetry=None.")
            if out.shape != self.shape:
                raise ValueError(
                    f"Target 'out' shape {out.shape} does not match {self.shape}."
                )
            if out.local_stack_shape != self.local_stack_shape:
                raise ValueError(
                    f"Target 'out' local_stack_shape {out.local_stack_shape} "
                    f"does not match {self.local_stack_shape}."
                )
            if out.nnz != plan.nnz_expanded:
                raise ValueError(
                    f"Target 'out' nnz ({out.nnz}) does not match expanded nnz "
                    f"({plan.nnz_expanded})."
                )
            if out.dtype != self.dtype:
                raise ValueError(
                    f"Target 'out' dtype {out.dtype} does not match {self.dtype}."
                )

            if out._csx._data is None:
                out.allocate_data()

            out_data = out._csx._data
            src_data = self.data
            sym_op = symmetry_ops[self.symmetry]

            recv_data = self._communicate_quantity(src_data)

            nnz_self = int(plan.dst_self.size)
            for i0 in range(0, nnz_self, chunk_size):
                i1 = min(i0 + chunk_size, nnz_self)
                dst = xp.asarray(plan.dst_self[i0:i1])
                out_data[..., dst] = src_data[..., i0:i1]
                del dst

            n_local = int(plan.local_indices.size)
            for i0 in range(0, n_local, chunk_size):
                i1 = min(i0 + chunk_size, n_local)
                src_idx = xp.asarray(plan.local_indices[i0:i1])
                dst = xp.asarray(plan.dst_local[i0:i1])
                out_data[..., dst] = sym_op(src_data[..., src_idx])
                del src_idx, dst

            for rank, dst_host in plan.dst_recv.items():
                n_r = int(dst_host.size)
                r_data = recv_data[rank]
                for i0 in range(0, n_r, chunk_size):
                    i1 = min(i0 + chunk_size, n_r)
                    dst = xp.asarray(dst_host[i0:i1])
                    out_data[..., dst] = sym_op(r_data[..., i0:i1])
                    del dst

            del recv_data
            return out

        (new_row_ind, new_col_ind, sort_idx, local_indices) = self._expand_sparsity()

        # NOTE: All of the below could be cached, but then we start to
        # lose the memory advantage and we could just save the full
        # row_ind/col_ind/data arrays. So we will not do that for now.
        recv_data = self._communicate_quantity(self.data)

        # TODO: This could be optimized to avoid the concatenation and
        # sorting, but for now we will keep it simple.
        new_data = [self.data] + [
            symmetry_ops[self.symmetry](recv_data[rank]) for rank in recv_data.keys()
        ]

        # NOTE: Need to account for the local symmetric entries.
        new_data.append(symmetry_ops[self.symmetry](self.data[..., local_indices]))

        new_data = xp.concatenate(new_data, axis=-1)
        new_data = new_data[..., sort_idx]

        _csx = CSX(
            dtype=self.dtype,
            num_rows=self.num_rows,
            num_cols=self.num_cols,
            local_stack_shape=self.local_stack_shape,
            row_ind=new_row_ind,
            col_ind=new_col_ind,
        )

        dcsx = DCSX(
            _csx=_csx,
            row_offsets=self.row_offsets,
        )
        dcsx._csx._data = new_data

        return dcsx

    def _build_spmm_plan(self) -> _SpmmPlan:
        """Builds and validates the cached halo-exchange plan for distributed SpMM.

        This method assumes a **structurally symmetric sparsity graph**
        (i.e. `A_ij != 0` if and only if `A_ji != 0`), even when the
        numerical matrix entries are non-symmetric. Because of structural
        symmetry, each rank determines both the unique halo columns it
        needs from each peer and the exact local rows each peer needs from
        it purely locally, with no index communication. A lightweight
        collective peer-count check validates symmetry across `comm.block`.

        Returns
        -------
        _SpmmPlan
            Cached halo-exchange and compact-column SpMM plan.

        Raises
        ------
        ValueError
            If `self.symmetry is not None` or if the peer halo counts are
            not structurally symmetric across `comm.block`.

        """
        if self.symmetry is not None:
            raise ValueError(
                "Distributed SpMM requires an unsymmetrized matrix (symmetry=None). "
                "Call expand_symmetry() first."
            )

        my_rank = comm.block.rank
        comm_size = comm.block.size
        row_offsets = self.row_offsets
        local_lo = int(row_offsets[my_rank])
        local_hi = int(row_offsets[my_rank + 1])

        if self.nnz > 0:
            unique_cols = xp.unique(self.col_ind)
            bounds = get_host(
                xp.searchsorted(
                    unique_cols,
                    xp.asarray(row_offsets, dtype=unique_cols.dtype),
                )
            )
        else:
            unique_cols = xp.empty(0, dtype=self.index_type)
            bounds = np.zeros(comm_size + 1, dtype=np.int64)

        recv_slices: dict[int, slice] = {}
        send_indices: dict[int, NDArray] = {}
        halo_global_parts: list[NDArray] = []
        recv_counts_local = np.zeros((1, comm_size), dtype=np.int64)
        send_counts_local = np.zeros((1, comm_size), dtype=np.int64)

        cursor = 0
        local_slice = slice(0, 0)
        for p in range(comm_size):
            if p == my_rank:
                local_slice = slice(cursor, cursor + self.num_rows)
                cursor += self.num_rows
                continue

            b0, b1 = int(bounds[p]), int(bounds[p + 1])
            n_recv = b1 - b0
            if n_recv > 0:
                recv_slices[p] = slice(cursor, cursor + n_recv)
                cursor += n_recv
                halo_global_parts.append(unique_cols[b0:b1])
                recv_counts_local[0, p] = n_recv

                p_lo = int(row_offsets[p])
                p_hi = int(row_offsets[p + 1])
                mask_p = (self.col_ind >= p_lo) & (self.col_ind < p_hi)
                send_idx = xp.unique(self.row_ind[mask_p])
                send_indices[p] = send_idx
                send_counts_local[0, p] = int(send_idx.size)

        n_compact = cursor

        # Validate structural symmetry of the peer communication graph.
        all_recv_counts = np.empty((comm_size, comm_size), dtype=np.int64)
        all_send_counts = np.empty((comm_size, comm_size), dtype=np.int64)
        comm.block.all_gather(recv_counts_local, all_recv_counts, backend="device_mpi")
        comm.block.all_gather(send_counts_local, all_send_counts, backend="device_mpi")
        if not np.array_equal(all_send_counts, all_recv_counts.T):
            raise ValueError(
                "Distributed DCSX SpMM requires a structurally symmetric sparsity "
                "graph (A_ij != 0 iff A_ji != 0), but peer halo counts are "
                "asymmetric across comm.block."
            )

        # Remap global column indices into rank-ordered compact indices
        # [halo < my_rank, local my_rank, halo > my_rank], preserving
        # canonical sorted CSR column order and allowing zero-copy reuse
        # of `self.data` and `self._csx._row_ptr`.
        if self.nnz == 0:
            compact_col_ind = xp.empty(0, dtype=self.index_type)
        elif not halo_global_parts:
            compact_col_ind = (self.col_ind - local_lo).astype(
                self.index_type, copy=False
            )
        else:
            halo_global_cols = xp.concatenate(halo_global_parts)
            compact_col_ind = xp.empty(self.nnz, dtype=self.index_type)
            is_local = (self.col_ind >= local_lo) & (self.col_ind < local_hi)
            compact_col_ind[is_local] = (
                self.col_ind[is_local] - local_lo + local_slice.start
            ).astype(self.index_type, copy=False)
            is_remote = ~is_local
            pos = xp.searchsorted(halo_global_cols, self.col_ind[is_remote])
            compact_col_ind[is_remote] = xp.where(
                pos < local_slice.start,
                pos,
                pos + self.num_rows,
            ).astype(self.index_type, copy=False)

        return _SpmmPlan(
            n_compact=n_compact,
            local_slice=local_slice,
            recv_slices=recv_slices,
            send_indices=send_indices,
            compact_col_ind=compact_col_ind,
        )

    def prepare_spmm(self) -> None:
        """Precomputes and caches the distributed SpMM halo-exchange plan.

        Must be called collectively across `comm.block`. Only applicable to
        unsymmetrized (`symmetry=None`) matrices with a **structurally
        symmetric sparsity graph** (`A_ij != 0` iff `A_ji != 0`). When
        `comm.block.size == 1`, this is a no-op (after validating
        `symmetry is None`).

        """
        if self.symmetry is not None:
            raise ValueError(
                "Distributed SpMM requires an unsymmetrized matrix (symmetry=None). "
                "Call expand_symmetry() first."
            )
        if comm.block.size > 1 and self._spmm_plan is None:
            self._spmm_plan = self._build_spmm_plan()

    def __matmul__(self, other: NDArray) -> NDArray:
        """Distributed matrix multiplication with a row-distributed 1D or 2D array.

        Exchanges only the unique halo rows of `other` needed by each
        rank's off-rank columns via point-to-point communication over
        `comm.block`, then evaluates the local CSR SpMM using a cached
        rank-ordered compact-column mapping (zero-copy on `self.data`).

        Note
        ----
        This method only supports unsymmetrized (`symmetry=None`) matrices
        whose sparsity pattern is **structurally symmetric** (`A_ij != 0`
        if and only if `A_ji != 0`), although numerical values may be
        non-symmetric. Structural symmetry allows both send and receive
        halo indices to be derived locally without exchanging index arrays.

        Note
        ----
        `other` must be row-distributed across `comm.block` with the same
        row partitioning (`self.row_offsets`) as this matrix, i.e.,
        `other.shape[0] == self.num_rows`. When `comm.block.size == 1`,
        no communication is performed.

        Parameters
        ----------
        other : NDArray
            Row-distributed array of shape `(self.num_rows,)` or
            `(self.num_rows, N)`.

        Returns
        -------
        NDArray
            Local rows of the matrix product, with shape
            `self.local_stack_shape + (self.num_rows,) + other.shape[1:]`.

        """
        if self.symmetry is not None:
            raise ValueError("Cannot multiply a symmetric matrix. Unsymmetrize first.")

        if other.ndim not in (1, 2):
            raise ValueError("Other must be a 1D or 2D array.")

        if other.shape[0] != self.num_rows:
            raise ValueError(
                f"Other must have {self.num_rows} local rows to match DCSX "
                f"distribution, got {other.shape[0]}."
            )

        if comm.block.size == 1:
            return self._csx @ other

        if other.ndim == 2 and other.shape[1] == 0:
            return xp.empty(
                self.local_stack_shape + (self.num_rows, 0),
                dtype=xp.result_type(self.dtype, other.dtype),
            )

        if xp.issubdtype(self.dtype, xp.floating) and xp.iscomplexobj(other):
            is_1d = other.ndim == 1
            other_2d = other[:, None] if is_1d else other
            out_dtype = xp.result_type(self.dtype, other_2d.dtype)
            real_dtype = xp.real(xp.empty(0, dtype=out_dtype)).dtype
            other_real = xp.ascontiguousarray(
                other_2d.astype(out_dtype, copy=False)
            ).view(real_dtype)
            out_real = self @ other_real
            out = xp.ascontiguousarray(out_real, dtype=real_dtype).view(out_dtype)
            return out[..., 0] if is_1d else out

        plan = self._spmm_plan
        if plan is None:
            plan = self._build_spmm_plan()
            self._spmm_plan = plan

        if self._csx._row_ptr is None:
            self._csx._row_ptr = xp.searchsorted(
                self.row_ind, xp.arange(self.num_rows + 1)
            ).astype(self.index_type)

        x_compact = xp.empty((plan.n_compact,) + other.shape[1:], dtype=other.dtype)
        if self.num_rows > 0:
            x_compact[plan.local_slice] = other

        if plan.send_indices:
            send_bufs = {
                p: xp.ascontiguousarray(other[idx])
                for p, idx in plan.send_indices.items()
            }
            recv_bufs = {p: x_compact[slc] for p, slc in plan.recv_slices.items()}
            _exchange_symmetric_buffers(comm.block, send_bufs, recv_bufs)

        out = xp.empty(
            self.local_stack_shape + (self.num_rows,) + other.shape[1:],
            dtype=xp.result_type(self.dtype, other.dtype),
        )
        if self.num_rows == 0:
            return out

        use_cupy_row_major = xp.__name__ == "cupy" and other.ndim == 2
        for idx in np.ndindex(self.local_stack_shape):
            if use_cupy_row_major:
                _csr_spmm_row_major_cupy(
                    self._csx._row_ptr,
                    plan.compact_col_ind,
                    self.data[idx],
                    (self.num_rows, plan.n_compact),
                    x_compact,
                    out[idx],
                )
            else:
                _mat = sparse.csr_matrix(
                    (self.data[idx], plan.compact_col_ind, self._csx._row_ptr),
                    shape=(self.num_rows, plan.n_compact),
                    copy=False,
                )
                _mat._has_canonical_format = True
                out[idx] = _mat.dot(x_compact)

        return out

    @classmethod
    def from_sparray(
        cls,
        sparray: sparse.spmatrix,
        local_stack_shape: tuple = tuple(),
        symmetry: str | None = None,
        allocate: bool = True,
    ) -> DCSX:
        """Allocates a DCSX matrix from a sparse array.

        Note
        ----
        This assumes that the input sparse array is already distributed
        correctly.

        Note
        ----
        For the QTBM datastructure, distribution of the stack is handled
        outside since the datastructure does not need to operator
        through the stack.

        Parameters
        ----------
        sparray : sparse.spmatrix
            The sparse array to convert to DCSX format.
        local_stack_shape : tuple, optional
            The shape of the local stack for this rank. Default is an
            empty tuple, which means no stack.
        symmetry : str | None, optional
            The symmetry of the matrix. This can be "symmetric",
            "hermitian", "skew-symmetric", "skew-hermitian",
            "upper-triangular", or None. Default is None.
        allocate : bool, optional
            Whether to allocate the data array. Default is True.

        Returns
        -------
        DCSX
            The DCSX matrix.

        """
        if comm.stack is None or comm.block is None:
            raise ValueError("Communicators must be initialized.")

        sparray = sparray.tocoo()
        shape = sparray.shape
        index_dtype = sparray.col.dtype

        # Canonicalizes the COO format.
        if not sparray.has_canonical_format:
            sparray.sum_duplicates()
        if not sparray.has_canonical_format:
            raise ValueError("COO format is not canonical.")

        row_ind = sparray.row
        col_ind = sparray.col

        dtype = sparray.data.dtype

        num_rows = xp.array([shape[0]], dtype=index_dtype)
        num_cols = xp.array([shape[1]], dtype=index_dtype)

        all_rows = xp.zeros((comm.block.size), dtype=index_dtype)
        all_cols = xp.zeros((comm.block.size), dtype=index_dtype)
        comm.block.all_gather(num_rows, all_rows)
        comm.block.all_gather(num_cols, all_cols)

        # Check that the number of columns are the same across all block comm ranks.
        if not xp.all(all_cols == all_cols[0]):
            raise ValueError("The number of columns must be the same across all ranks.")

        # Check that the sum of all rows are the same as the number of columns.
        # This means the matrix is split across the rows.
        if not xp.sum(all_rows) == all_cols[0]:
            raise ValueError(
                "The sum of all rows must be the same as the number of columns."
            )

        row_offsets = xp.zeros((comm.block.size + 1), dtype=index_dtype)
        comm.block.all_gather(num_rows, row_offsets[1:])
        row_offsets = get_host(xp.cumsum(row_offsets))

        _csx = CSX.from_indices(
            row_ind=row_ind,
            col_ind=col_ind,
            dtype=dtype,
            shape=shape,
            local_stack_shape=local_stack_shape,
            symmetry=symmetry,
            allocate=allocate,
        )
        if allocate:
            _csx.data = sparray.data

        dcsx = cls(
            _csx=_csx,
            row_offsets=row_offsets,
        )

        return dcsx

    @classmethod
    def from_indices(
        cls,
        row_ind: NDArray,
        col_ind: NDArray,
        dtype: xp.dtype[xp.generic],
        shape: tuple[int, int],
        local_stack_shape: tuple = tuple(),
        symmetry: str | None = None,
        allocate: bool = True,
    ) -> DCSX:
        """Allocates a DCSX matrix from a sparse array.

        Note
        ----
        This assumes that the input sparse array is already distributed
        correctly.

        Parameters
        ----------
        row_ind : NDArray
            The row indices of the non-zero entries.
        col_ind : NDArray
            The column indices of the non-zero entries.
        dtype : xp.dtype[xp.generic]
            The data type of the matrix elements.
        shape : tuple[int, int]
            The shape of the matrix.
        local_stack_shape : tuple, optional
            The shape of the local stack for this rank. Default is an
            empty tuple, which means no stack.
        symmetry : str | None, optional
            The symmetry of the matrix. This can be "symmetric",
            "hermitian", "skew-symmetric", "skew-hermitian", "upper-triangular", or None. Default is None.
        allocate : bool, optional
            Whether to allocate the data array. Default is True.

        Returns
        -------
        DCSX
            The DCSX matrix.

        """

        if comm.stack is None or comm.block is None:
            raise ValueError("Communicators must be initialized.")

        index_dtype = row_ind.dtype

        num_rows = xp.array([shape[0]], dtype=index_dtype)
        num_cols = xp.array([shape[1]], dtype=index_dtype)

        all_rows = xp.zeros((comm.block.size), dtype=index_dtype)
        all_cols = xp.zeros((comm.block.size), dtype=index_dtype)
        comm.block.all_gather(num_rows, all_rows)
        comm.block.all_gather(num_cols, all_cols)

        # Check that the number of columns are the same across all block comm ranks.
        if not xp.all(all_cols == all_cols[0]):
            raise ValueError("The number of columns must be the same across all ranks.")

        # Check that the sum of all rows are the same as the number of columns.
        # This means the matrix is split across the rows.
        if not xp.sum(all_rows) == all_cols[0]:
            raise ValueError(
                "The sum of all rows must be the same as the number of columns."
            )

        row_offsets = xp.zeros((comm.block.size + 1), dtype=index_dtype)
        comm.block.all_gather(num_rows, row_offsets[1:])
        row_offsets = get_host(xp.cumsum(row_offsets))

        _csx = CSX.from_indices(
            row_ind=row_ind,
            col_ind=col_ind,
            dtype=dtype,
            shape=shape,
            local_stack_shape=local_stack_shape,
            symmetry=symmetry,
            allocate=allocate,
        )

        dcsx = cls(
            _csx=_csx,
            row_offsets=row_offsets,
        )

        return dcsx
