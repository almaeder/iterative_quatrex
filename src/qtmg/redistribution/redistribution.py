# Copyright (c) 2024-2026 ETH Zurich and the authors of the qtmg package.

"""Redistribution between row-block and overlapping-domain layouts.

Bridges the two data distributions used across distributed ``qtmg``:

1. **Row-block layout** (used by :class:`~qttools.datastructures.dcsx.DCSX`,
   :class:`~qtmg.gmres.gmres.BlockGMRES`, and ``quatrex``): rank ``r`` owns
   contiguous global rows ``[row_offsets[r], row_offsets[r + 1])``.
2. **Domain-owned overlapping layout** (used by local subdomain operations
   such as :class:`~qtmg.schwarz.schwarz.SchwarzPreconditioner` and local
   basis construction): each domain ``k`` of a replicated
   :class:`~qtmg.partitioning.overlap_addition.OverlappingPartition` is
   assigned to an owning rank, and rank ``r`` operates on the sorted union
   :math:`U_r` of global orbitals belonging to its owned domains.

"""

import numpy as np

from qtmg.partitioning.core_partitioner import Partition
from qtmg.partitioning.overlap_addition import OverlappingPartition
from qttools import NDArray, sparse, xp
from qttools.comm.comm import _SubCommunicator
from qttools.datastructures.dcsx import DCSX
from qttools.profiling import Profiler
from qttools.utils.gpu_utils import get_host
from qttools.utils.mpi_utils import get_section_sizes

profiler = Profiler()


def _as_nccl_view(arr: NDArray) -> NDArray:
    """Returns a contiguous NCCL-safe view (real view for complex arrays)."""
    arr = xp.ascontiguousarray(arr)
    if arr.dtype == xp.complex128:
        return arr.view(xp.float64)
    if arr.dtype == xp.complex64:
        return arr.view(xp.float32)
    return arr


def _exchange_buffers(
    comm: _SubCommunicator,
    send_bufs: dict[int, NDArray],
    recv_bufs: dict[int, NDArray],
) -> None:
    """Exchanges point-to-point buffers across all ``qttools.comm`` backends.

    Parameters
    ----------
    comm : _SubCommunicator
        Communicator across which buffers are exchanged.
    send_bufs : dict[int, NDArray]
        Mapping ``dest_rank -> contiguous send buffer``. Empty buffers
        (``size == 0``) are skipped.
    recv_bufs : dict[int, NDArray]
        Mapping ``source_rank -> preallocated contiguous receive buffer``.
        Empty buffers (``size == 0``) are skipped.

    """
    active_sends = {p: buf for p, buf in send_bufs.items() if buf.size > 0}
    active_recvs = {p: buf for p, buf in recv_bufs.items() if buf.size > 0}
    if not active_sends and not active_recvs:
        return

    backend = comm._backend
    if backend == "host_mpi":
        # Two-phase DAG ordering (lower -> higher, then higher -> lower)
        # is deadlock-free for arbitrary (including asymmetric) peer graphs.
        my_rank = comm.rank
        for p in sorted(p for p in active_recvs if p < my_rank):
            comm.recv(active_recvs[p], source=p)
        for p in sorted(p for p in active_sends if p > my_rank):
            comm.send(xp.ascontiguousarray(active_sends[p]), dest=p)

        for p in sorted((p for p in active_recvs if p > my_rank), reverse=True):
            comm.recv(active_recvs[p], source=p)
        for p in sorted((p for p in active_sends if p < my_rank), reverse=True):
            comm.send(xp.ascontiguousarray(active_sends[p]), dest=p)
        return

    # device_mpi / nccl: non-blocking grouped isend / irecv.
    use_nccl_view = backend == "nccl"
    requests = []
    # Keep send buffers alive until group_end completes.
    kept_sends: list[NDArray] = []
    comm.group_start(backend)
    for p in sorted(active_recvs):
        rbuf = _as_nccl_view(active_recvs[p]) if use_nccl_view else active_recvs[p]
        requests.append(comm.irecv(rbuf, source=p))
    for p in sorted(active_sends):
        sbuf = (
            _as_nccl_view(active_sends[p])
            if use_nccl_view
            else xp.ascontiguousarray(active_sends[p])
        )
        kept_sends.append(sbuf)
        requests.append(comm.isend(sbuf, dest=p))
    comm.group_end(backend, requests)


def _to_local_csr(
    a: sparse.spmatrix | DCSX,
    expected_shape: tuple[int, int],
    dtype=None,
) -> sparse.csr_matrix:
    """Validates and converts a local row-block sparse matrix or DCSX to CSR."""
    if isinstance(a, DCSX):
        if a.symmetry is not None:
            raise ValueError(
                "Only full (non-symmetric) DCSX matrices are supported "
                f"(got symmetry={a.symmetry!r})."
            )
        if a.local_stack_shape != ():
            raise ValueError(
                "Stacked DCSX matrices are not supported "
                f"(got local_stack_shape={a.local_stack_shape})."
            )
        if a.shape != expected_shape:
            raise ValueError(
                f"Expected local matrix of shape {expected_shape}, got {a.shape}."
            )
        data = a.data  # Raises ValueError if unallocated.
        out_dtype = data.dtype if dtype is None else xp.dtype(dtype)
        return sparse.coo_matrix(
            (data.astype(out_dtype, copy=False), (a.row_ind, a.col_ind)),
            shape=a.shape,
        ).tocsr()

    if not sparse.issparse(a):
        raise TypeError("a must be a sparse matrix or DCSX instance.")
    if a.shape != expected_shape:
        raise ValueError(
            f"Expected local matrix of shape {expected_shape}, got {a.shape}."
        )
    a_csr = a.tocsr()
    if dtype is not None:
        a_csr = a_csr.astype(xp.dtype(dtype), copy=False)
    return a_csr


def _slice_csr_rows_cols(
    a_csr: sparse.csr_matrix,
    row_idx: NDArray,
    col_idx: NDArray | None,
) -> sparse.csr_matrix:
    """Extracts ``a_csr[row_idx, :]`` and optionally filters/remaps columns."""
    n_rows = int(row_idx.size)
    n_cols = int(a_csr.shape[1]) if col_idx is None else int(col_idx.size)
    if n_rows == 0 or n_cols == 0 or a_csr.nnz == 0:
        return sparse.csr_matrix((n_rows, n_cols), dtype=a_csr.dtype)

    sub = a_csr[row_idx, :]
    if col_idx is not None:
        if sub.nnz == 0:
            return sparse.csr_matrix((n_rows, n_cols), dtype=a_csr.dtype)
        sub = sub[:, col_idx]
    return sub.tocsr()


class DomainRedistributor:
    """Manages redistribution between row-block and overlapping-domain layouts.

    Given a replicated :class:`OverlappingPartition` and a row-block split
    across ``comm``, assigns each domain to an owning rank, constructs a
    reindexed rank-local :class:`OverlappingPartition` on the sorted union
    :math:`U_r` of global orbitals needed by rank ``r``'s owned domains,
    and precomputes the sparse point-to-point communication schedules for:

    - :meth:`redistribute_matrix`: row-block ``DCSX``/CSR to rank-local
      union CSR ``A[U_r, U_r]`` (or ``A[U_r, :]``).
    - :meth:`gather_to_local`: row-block vector to rank-local union vector.
    - :meth:`scatter_from_local`: rank-local union vector back to row-block
      vector (``mode="sum"`` for weighted Schwarz / prolongation, or
      ``mode="core"`` for Restricted Additive Schwarz).

    Parameters
    ----------
    overlapping : OverlappingPartition
        The replicated global overlapping orbital partition.
    comm : _SubCommunicator, optional
        Subcommunicator across which rows and domains are distributed. If
        ``None`` (or ``comm.size == 1``), operates in serial mode with no
        communication.
    row_offsets : array-like of int, optional
        Cumulative row offsets of length ``comm.size + 1`` defining the
        row-block layout (e.g., ``dcsx.row_offsets``). If omitted, built
        from ``n_local_rows`` or from :func:`get_section_sizes`.
    n_local_rows : int, optional
        Number of rows owned by the calling rank in the row-block layout.
        Used when ``row_offsets`` is ``None``.
    domain_owner : array-like of int, optional
        1D integer array of length ``overlapping.n_domains`` mapping each
        domain to its owning rank in ``[0, comm.size)``. If ``None``,
        defaults to a contiguous balanced split via
        :func:`get_section_sizes`.

    """

    def __init__(
        self,
        overlapping: OverlappingPartition,
        comm: _SubCommunicator | None = None,
        *,
        row_offsets: np.ndarray | NDArray | None = None,
        n_local_rows: int | None = None,
        domain_owner: np.ndarray | NDArray | None = None,
    ) -> None:
        self.overlapping = overlapping
        self.comm = comm
        self.n_orbitals = int(overlapping.core.owner.size)
        self.n_domains = int(overlapping.n_domains)
        self.global_reach = max(
            (float(d.max()) for d in overlapping.distances if d.size),
            default=0.0,
        )

        comm_size = 1 if comm is None else comm.size
        my_rank = 0 if comm is None else comm.rank

        # Resolve and validate row_offsets (host int64 of length comm_size + 1).
        self.row_offsets = self._resolve_row_offsets(
            comm, comm_size, my_rank, row_offsets, n_local_rows
        )
        self.n_local_rows = int(
            self.row_offsets[my_rank + 1] - self.row_offsets[my_rank]
        )

        # Resolve and validate domain_owner (host int64 of length n_domains).
        self.domain_owner = self._resolve_domain_owner(comm_size, domain_owner)
        self.local_domain_ids = tuple(
            int(k) for k in range(self.n_domains) if self.domain_owner[k] == my_rank
        )

        # Compute sorted unique union U_p of global orbital indices for each rank p.
        indices_host = [
            np.asarray(get_host(idx), dtype=np.int64) for idx in overlapping.indices
        ]
        unions_host: list[np.ndarray] = []
        for p in range(comm_size):
            parts = [
                indices_host[k]
                for k in range(self.n_domains)
                if self.domain_owner[k] == p and indices_host[k].size > 0
            ]
            if parts:
                unions_host.append(np.unique(np.concatenate(parts)))
            else:
                unions_host.append(np.empty(0, dtype=np.int64))

        my_union_host = unions_host[my_rank]
        self.local_global_indices: NDArray = xp.asarray(my_union_host, dtype=xp.int64)

        # Build reindexed rank-local OverlappingPartition on [0, |U_r|).
        self.local_overlapping, local_owner_host = self._build_local_overlapping(
            overlapping, indices_host, my_union_host
        )

        # Precompute halo (row-block <-> U_r) and core-only scatter schedules.
        self._halo_send_rows: dict[int, NDArray] = {}
        self._halo_recv_slices: dict[int, slice] = {}
        self._halo_self_src: NDArray = xp.empty(0, dtype=xp.int64)
        self._halo_self_slice: slice = slice(0, 0)
        self._peer_unions: dict[int, NDArray] = {}

        my_row_start = int(self.row_offsets[my_rank])
        my_row_end = int(self.row_offsets[my_rank + 1])

        for p in range(comm_size):
            u_p = unions_host[p]
            lo = int(np.searchsorted(u_p, my_row_start, side="left"))
            hi = int(np.searchsorted(u_p, my_row_end, side="left"))
            if hi > lo:
                local_rows = u_p[lo:hi] - my_row_start
                if p == my_rank:
                    self._halo_self_src = xp.asarray(local_rows, dtype=xp.int64)
                else:
                    self._halo_send_rows[p] = xp.asarray(local_rows, dtype=xp.int64)
                    self._peer_unions[p] = xp.asarray(u_p, dtype=xp.int64)

        for p in range(comm_size):
            r_start = int(self.row_offsets[p])
            r_end = int(self.row_offsets[p + 1])
            lo = int(np.searchsorted(my_union_host, r_start, side="left"))
            hi = int(np.searchsorted(my_union_host, r_end, side="left"))
            if p == my_rank:
                self._halo_self_slice = slice(lo, hi)
            elif hi > lo:
                self._halo_recv_slices[p] = slice(lo, hi)

        # Core-only scatter schedule (for RAS Schwarz).
        self._core_send_pos: dict[int, NDArray] = {}
        self._core_recv_rows: dict[int, NDArray] = {}
        self._core_self_src: NDArray = xp.empty(0, dtype=xp.int64)
        self._core_self_dst: NDArray = xp.empty(0, dtype=xp.int64)

        my_core_local_pos = np.flatnonzero(local_owner_host >= 0)
        my_core_global = my_union_host[my_core_local_pos]
        for p in range(comm_size):
            r_start = int(self.row_offsets[p])
            r_end = int(self.row_offsets[p + 1])
            lo = int(np.searchsorted(my_core_global, r_start, side="left"))
            hi = int(np.searchsorted(my_core_global, r_end, side="left"))
            if hi > lo:
                if p == my_rank:
                    self._core_self_src = xp.asarray(
                        my_core_local_pos[lo:hi], dtype=xp.int64
                    )
                    self._core_self_dst = xp.asarray(
                        my_core_global[lo:hi] - my_row_start, dtype=xp.int64
                    )
                else:
                    self._core_send_pos[p] = xp.asarray(
                        my_core_local_pos[lo:hi], dtype=xp.int64
                    )

        if self.n_local_rows > 0:
            global_core_owner = np.asarray(
                get_host(overlapping.core.owner[my_row_start:my_row_end]),
                dtype=np.int64,
            )
            my_rows_rank_owner = self.domain_owner[global_core_owner]
            for p in range(comm_size):
                if p == my_rank:
                    continue
                recv_rows = np.flatnonzero(my_rows_rank_owner == p)
                if recv_rows.size > 0:
                    self._core_recv_rows[p] = xp.asarray(recv_rows, dtype=xp.int64)

    def _resolve_row_offsets(
        self,
        comm: _SubCommunicator | None,
        comm_size: int,
        my_rank: int,
        row_offsets: np.ndarray | NDArray | None,
        n_local_rows: int | None,
    ) -> np.ndarray:
        if row_offsets is not None:
            offsets = np.asarray(get_host(row_offsets), dtype=np.int64)
            if offsets.ndim != 1 or offsets.size != comm_size + 1:
                raise ValueError(
                    f"row_offsets must be 1D of length {comm_size + 1}, "
                    f"got shape {offsets.shape}."
                )
            if (
                int(offsets[0]) != 0
                or int(offsets[-1]) != self.n_orbitals
                or not np.all(np.diff(offsets) >= 0)
            ):
                raise ValueError(
                    f"row_offsets must be non-decreasing from 0 to {self.n_orbitals}."
                )
            if n_local_rows is not None and int(
                offsets[my_rank + 1] - offsets[my_rank]
            ) != int(n_local_rows):
                raise ValueError(
                    f"n_local_rows={n_local_rows} does not match row_offsets "
                    f"slice size {int(offsets[my_rank + 1] - offsets[my_rank])}."
                )
            return offsets

        if n_local_rows is not None:
            n_loc = int(n_local_rows)
            if n_loc < 0:
                raise ValueError(f"n_local_rows must be non-negative, got {n_loc}.")
            if comm is None or comm_size == 1:
                if n_loc != self.n_orbitals:
                    raise ValueError(
                        f"Expected n_local_rows={self.n_orbitals} in serial mode, "
                        f"got {n_loc}."
                    )
                return np.array([0, self.n_orbitals], dtype=np.int64)
            counts = np.empty(comm_size, dtype=np.int64)
            comm.all_gather(
                np.array([n_loc], dtype=np.int64),
                counts,
                backend="device_mpi",
            )
            offsets = np.concatenate(
                [np.array([0], dtype=np.int64), np.cumsum(counts, dtype=np.int64)]
            )
            if int(offsets[-1]) != self.n_orbitals:
                raise ValueError(
                    f"Sum of n_local_rows across ranks ({int(offsets[-1])}) does not "
                    f"match n_orbitals ({self.n_orbitals})."
                )
            return offsets

        counts, _ = get_section_sizes(self.n_orbitals, comm_size)
        return np.concatenate(
            [np.array([0], dtype=np.int64), np.cumsum(counts, dtype=np.int64)]
        )

    def _resolve_domain_owner(
        self,
        comm_size: int,
        domain_owner: np.ndarray | NDArray | None,
    ) -> np.ndarray:
        if domain_owner is None:
            dom_counts, _ = get_section_sizes(self.n_domains, comm_size)
            return np.repeat(np.arange(comm_size, dtype=np.int64), dom_counts)

        owner = np.asarray(get_host(domain_owner), dtype=np.int64)
        if owner.ndim != 1 or owner.size != self.n_domains:
            raise ValueError(
                f"domain_owner must be 1D of length {self.n_domains}, "
                f"got shape {owner.shape}."
            )
        if owner.size > 0 and (int(owner.min()) < 0 or int(owner.max()) >= comm_size):
            raise ValueError(
                f"domain_owner entries must lie in [0, {comm_size}), "
                f"got range [{int(owner.min())}, {int(owner.max())}]."
            )
        return owner

    def _build_local_overlapping(
        self,
        overlapping: OverlappingPartition,
        indices_host: list[np.ndarray],
        my_union_host: np.ndarray,
    ) -> tuple[OverlappingPartition, np.ndarray]:
        local_n = int(my_union_host.size)
        local_owner_host = np.full(local_n, -1, dtype=np.int64)
        local_core_indices: list[NDArray] = []
        local_indices: list[NDArray] = []
        local_distances: list[NDArray] = []
        local_weights: list[NDArray] = []

        for k_local, k_global in enumerate(self.local_domain_ids):
            idx_g = indices_host[k_global]
            idx_l = np.searchsorted(my_union_host, idx_g)
            n_core_k = overlapping.n_core(k_global)
            core_l = idx_l[:n_core_k]
            local_owner_host[core_l] = k_local

            local_core_indices.append(xp.asarray(core_l, dtype=xp.int64))
            local_indices.append(xp.asarray(idx_l, dtype=xp.int64))
            local_distances.append(overlapping.distances[k_global])
            local_weights.append(overlapping.weights[k_global])

        local_core = Partition(
            partitions=overlapping.core.partitions,
            periodic=overlapping.core.periodic,
            origin=overlapping.core.origin,
            owner=xp.asarray(local_owner_host, dtype=xp.int64),
            core_indices=local_core_indices,
        )
        local_ov = OverlappingPartition(
            core=local_core,
            indices=local_indices,
            distances=local_distances,
            weights=local_weights,
            overlap_distance=overlapping.overlap_distance,
            overlap_hops=overlapping.overlap_hops,
        )
        return local_ov, local_owner_host

    @property
    def n_local_union(self) -> int:
        """Number of unique global orbitals in this rank's owned domains."""
        return int(self.local_global_indices.size)

    @profiler.profile(label="DomainRedistributor: redistribute_matrix", level="default")
    def redistribute_matrix(
        self,
        a: sparse.spmatrix | DCSX,
        *,
        filter_cols: bool = True,
        dtype=None,
    ) -> sparse.csr_matrix:
        """Redistributes a row-block sparse matrix to the rank-local union.

        Parameters
        ----------
        a : sparse.spmatrix or DCSX
            Local row-block slice of shape ``(n_local_rows, n_orbitals)``.
            If ``DCSX``, it must be full (``symmetry=None``) and allocated.
        filter_cols : bool, optional
            If ``True`` (default), filters and remaps columns to the
            receiving rank's union :math:`U_r`, returning a square CSR
            matrix ``A[U_r, U_r]`` of shape ``(|U_r|, |U_r|)``. If
            ``False``, keeps all global columns and returns ``A[U_r, :]``
            of shape ``(|U_r|, n_orbitals)``.
        dtype : data-type, optional
            Optional target data type for the returned matrix. If
            ``None``, preserves the input matrix dtype.

        Returns
        -------
        sparse.csr_matrix
            Rank-local CSR matrix of shape ``(|U_r|, |U_r|)`` (when
            ``filter_cols=True``) or ``(|U_r|, n_orbitals)`` (when
            ``filter_cols=False``).

        """
        a_csr = _to_local_csr(a, (self.n_local_rows, self.n_orbitals), dtype=dtype)
        out_dtype = a_csr.dtype
        local_n = self.n_local_union
        out_cols = local_n if filter_cols else self.n_orbitals

        if self.comm is None or self.comm.size == 1:
            col_idx = self.local_global_indices if filter_cols else None
            return _slice_csr_rows_cols(a_csr, self.local_global_indices, col_idx)

        comm = self.comm
        comm_size = comm.size
        my_rank = comm.rank

        # Extract self block and outgoing peer blocks.
        self_col_idx = self.local_global_indices if filter_cols else None
        self_block = _slice_csr_rows_cols(a_csr, self._halo_self_src, self_col_idx)

        send_blocks: dict[int, sparse.csr_matrix] = {}
        send_nnz = np.zeros(comm_size, dtype=np.int64)
        for p, send_rows in self._halo_send_rows.items():
            col_idx = self._peer_unions[p] if filter_cols else None
            sub = _slice_csr_rows_cols(a_csr, send_rows, col_idx)
            send_blocks[p] = sub
            send_nnz[p] = int(sub.nnz)

        # Exchange per-peer nnz counts.
        recv_nnz = np.zeros(comm_size, dtype=np.int64)
        comm.all_to_all(send_nnz, recv_nnz, backend="device_mpi")

        # 1. Exchange per-row nnz lengths.
        send_row_lens: dict[int, NDArray] = {
            p: xp.diff(sub.indptr).astype(xp.int64, copy=False)
            for p, sub in send_blocks.items()
        }
        recv_row_lens: dict[int, NDArray] = {
            p: xp.empty(sl.stop - sl.start, dtype=xp.int64)
            for p, sl in self._halo_recv_slices.items()
        }
        _exchange_buffers(comm, send_row_lens, recv_row_lens)

        # 2. Exchange column indices.
        send_indices: dict[int, NDArray] = {
            p: sub.indices.astype(xp.int64, copy=False)
            for p, sub in send_blocks.items()
            if sub.nnz > 0
        }
        recv_indices: dict[int, NDArray] = {
            p: xp.empty(int(recv_nnz[p]), dtype=xp.int64)
            for p in self._halo_recv_slices
            if recv_nnz[p] > 0
        }
        _exchange_buffers(comm, send_indices, recv_indices)

        # 3. Exchange matrix values.
        send_data: dict[int, NDArray] = {
            p: sub.data.astype(out_dtype, copy=False)
            for p, sub in send_blocks.items()
            if sub.nnz > 0
        }
        recv_data: dict[int, NDArray] = {
            p: xp.empty(int(recv_nnz[p]), dtype=out_dtype)
            for p in self._halo_recv_slices
            if recv_nnz[p] > 0
        }
        _exchange_buffers(comm, send_data, recv_data)

        if local_n == 0:
            return sparse.csr_matrix((0, out_cols), dtype=out_dtype)

        # Concatenate blocks in rank order 0..P-1 (matches sorted U_r directly).
        row_len_parts: list[NDArray] = []
        index_parts: list[NDArray] = []
        data_parts: list[NDArray] = []

        for p in range(comm_size):
            if p == my_rank:
                if self._halo_self_src.size > 0:
                    row_len_parts.append(
                        xp.diff(self_block.indptr).astype(xp.int64, copy=False)
                    )
                    if self_block.nnz > 0:
                        index_parts.append(
                            self_block.indices.astype(xp.int64, copy=False)
                        )
                        data_parts.append(self_block.data.astype(out_dtype, copy=False))
            elif p in self._halo_recv_slices:
                row_len_parts.append(recv_row_lens[p])
                if p in recv_indices:
                    index_parts.append(recv_indices[p])
                    data_parts.append(recv_data[p])

        all_row_lens = (
            xp.concatenate(row_len_parts)
            if row_len_parts
            else xp.empty(0, dtype=xp.int64)
        )
        indptr = xp.empty(local_n + 1, dtype=xp.int64)
        indptr[0] = 0
        if local_n > 0:
            indptr[1:] = xp.cumsum(all_row_lens)

        if index_parts:
            all_indices = xp.concatenate(index_parts)
            all_data = xp.concatenate(data_parts)
        else:
            all_indices = xp.empty(0, dtype=xp.int64)
            all_data = xp.empty(0, dtype=out_dtype)

        return sparse.csr_matrix(
            (all_data, all_indices, indptr),
            shape=(local_n, out_cols),
        )

    @profiler.profile(label="DomainRedistributor: gather_to_local", level="debug")
    def gather_to_local(self, x: NDArray) -> NDArray:
        """Gathers a row-block distributed vector onto the rank-local union.

        Parameters
        ----------
        x : NDArray
            Local row-block vector of shape ``(n_local_rows,)`` or
            ``(n_local_rows, p)``.

        Returns
        -------
        NDArray
            Rank-local union vector of shape ``(|U_r|,)`` or
            ``(|U_r|, p)`` containing ``x_global[U_r]``.

        """
        x = xp.asarray(x)
        if x.ndim not in (1, 2) or x.shape[0] != self.n_local_rows:
            raise ValueError(
                f"Expected vector of shape ({self.n_local_rows},) or "
                f"({self.n_local_rows}, p), got {x.shape}."
            )

        out_shape = (self.n_local_union,) + x.shape[1:]
        if self.comm is None or self.comm.size == 1:
            return x[self.local_global_indices].copy()

        x_local = xp.empty(out_shape, dtype=x.dtype)
        if self._halo_self_src.size > 0:
            x_local[self._halo_self_slice] = x[self._halo_self_src]

        send_bufs = {
            p: xp.ascontiguousarray(x[send_rows])
            for p, send_rows in self._halo_send_rows.items()
        }
        # Receive directly into contiguous slices of x_local.
        recv_bufs = {p: x_local[sl] for p, sl in self._halo_recv_slices.items()}
        _exchange_buffers(self.comm, send_bufs, recv_bufs)
        return x_local

    @profiler.profile(label="DomainRedistributor: scatter_from_local", level="debug")
    def scatter_from_local(
        self,
        y_local: NDArray,
        *,
        mode: str = "sum",
    ) -> NDArray:
        """Scatters a rank-local union vector back to the row-block layout.

        Parameters
        ----------
        y_local : NDArray
            Rank-local union vector of shape ``(|U_r|,)`` or
            ``(|U_r|, p)``.
        mode : str, optional
            How overlapping contributions across ranks are combined:

            - ``"sum"`` (default): sums contributions from all ranks whose
              union contains a given orbital (exact adjoint of
              :meth:`gather_to_local`; used for weighted Schwarz and
              coarse prolongation).
            - ``"core"``: communicates only core orbitals of each rank's
              owned domains and assigns them directly (used for
              Restricted Additive Schwarz).

        Returns
        -------
        NDArray
            Row-block vector of shape ``(n_local_rows,)`` or
            ``(n_local_rows, p)``.

        """
        if mode not in ("sum", "core"):
            raise ValueError(f"mode must be 'sum' or 'core', got {mode!r}.")

        y_local = xp.asarray(y_local)
        if y_local.ndim not in (1, 2) or y_local.shape[0] != self.n_local_union:
            raise ValueError(
                f"Expected vector of shape ({self.n_local_union},) or "
                f"({self.n_local_union}, p), got {y_local.shape}."
            )

        out_shape = (self.n_local_rows,) + y_local.shape[1:]
        y = xp.zeros(out_shape, dtype=y_local.dtype)

        if self.comm is None or self.comm.size == 1:
            if mode == "sum":
                if self.n_local_union > 0:
                    y[self.local_global_indices] = y_local
            else:
                if self._core_self_src.size > 0:
                    y[self._core_self_dst] = y_local[self._core_self_src]
            return y

        if mode == "sum":
            if self._halo_self_src.size > 0:
                y[self._halo_self_src] += y_local[self._halo_self_slice]

            send_bufs = {
                p: xp.ascontiguousarray(y_local[sl])
                for p, sl in self._halo_recv_slices.items()
            }
            recv_bufs = {
                p: xp.empty((int(rows.size),) + y_local.shape[1:], dtype=y_local.dtype)
                for p, rows in self._halo_send_rows.items()
            }
            _exchange_buffers(self.comm, send_bufs, recv_bufs)
            for p, rows in self._halo_send_rows.items():
                y[rows] += recv_bufs[p]
            return y

        # mode == "core"
        if self._core_self_src.size > 0:
            y[self._core_self_dst] = y_local[self._core_self_src]

        send_bufs = {
            p: xp.ascontiguousarray(y_local[pos])
            for p, pos in self._core_send_pos.items()
        }
        recv_bufs = {
            p: xp.empty((int(rows.size),) + y_local.shape[1:], dtype=y_local.dtype)
            for p, rows in self._core_recv_rows.items()
        }
        _exchange_buffers(self.comm, send_bufs, recv_bufs)
        for p, rows in self._core_recv_rows.items():
            y[rows] = recv_bufs[p]
        return y
