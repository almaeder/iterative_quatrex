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


def _as_nccl_view(arr: NDArray, *, allow_copy: bool = True) -> NDArray:
    """Returns a contiguous NCCL-safe view (real view for complex arrays).

    Parameters
    ----------
    arr : NDArray
        Input array.
    allow_copy : bool, optional
        If ``True`` (default), converts non-C-contiguous arrays via
        ``xp.ascontiguousarray``. If ``False`` (for receive buffers that
        must be written in place), raises ``ValueError`` when ``arr`` is
        not C-contiguous.

    Returns
    -------
    NDArray
        C-contiguous view suitable for NCCL communication.

    """
    if not arr.flags.c_contiguous:
        if not allow_copy:
            raise ValueError(
                "NCCL receive buffer must be C-contiguous for in-place receive."
            )
        arr = xp.ascontiguousarray(arr)
    if arr.dtype == xp.complex128:
        return arr.view(xp.float64)
    if arr.dtype == xp.complex64:
        return arr.view(xp.float32)
    return arr


def _gather_row_counts(n_local: int, comm: _SubCommunicator) -> np.ndarray:
    """Gathers local row counts from all ranks in ``comm`` as a host int64 array."""
    local_count = np.array([n_local], dtype=np.int64)
    counts = np.empty(comm.size, dtype=np.int64)
    comm.all_gather(local_count, counts, backend="device_mpi")
    return counts


def _build_row_gather_info(
    n_local: int, comm: _SubCommunicator
) -> tuple[np.ndarray, int, bool, NDArray | None]:
    """Precomputes row-block gather metadata across ``comm``."""
    row_counts = _gather_row_counts(n_local, comm)
    n_global = int(np.sum(row_counts))
    uniform_rows = bool(np.all(row_counts == row_counts[0]))
    if uniform_rows:
        gather_mask = None
    else:
        max_count = int(np.max(row_counts))
        gather_mask = xp.zeros(max_count * comm.size, dtype=bool)
        for r in range(comm.size):
            gather_mask[max_count * r : max_count * r + int(row_counts[r])] = True
    return row_counts, n_global, uniform_rows, gather_mask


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


def _all_gather_rows(
    x: NDArray,
    comm: _SubCommunicator,
    uniform_rows: bool,
    gather_mask: NDArray | None,
) -> NDArray:
    """All-gathers a row-distributed 1D or 2D array along axis 0."""
    is_1d = x.ndim == 1
    x_2d = x[:, None] if is_1d else x
    if uniform_rows:
        send = xp.ascontiguousarray(x_2d)
        n_local, p = send.shape
        recv = xp.empty((comm.size * n_local, p), dtype=send.dtype)
        if xp.iscomplexobj(send):
            real_dtype = xp.real(xp.empty(0, dtype=send.dtype)).dtype
            comm.all_gather(send.view(real_dtype), recv.view(real_dtype))
        else:
            comm.all_gather(send, recv)
        out = recv
    else:
        out = comm.all_gather_v(x_2d, axis=0, mask=gather_mask)
    return out[:, 0] if is_1d else out


def _sync_dtype(
    dtype: xp.dtype | None,
    comm: _SubCommunicator | None,
) -> xp.dtype:
    """Resolves a common promoted floating/complex dtype across ranks."""
    if dtype is None:
        local = np.array([0, 0], dtype=np.int64)
    else:
        dt = xp.dtype(dtype)
        is_complex = 1 if xp.issubdtype(dt, xp.complexfloating) else 0
        if dt in (xp.float32, xp.complex64):
            prec = 1
        else:
            prec = 2
        local = np.array([is_complex, prec], dtype=np.int64)

    if comm is not None and comm.size > 1:
        global_code = np.empty_like(local)
        comm.all_reduce(local, global_code, op="max", backend="device_mpi")
    else:
        global_code = local

    is_c, prec = int(global_code[0]), int(global_code[1])
    if prec == 0:
        return xp.dtype(xp.float64)
    if is_c == 0:
        return xp.dtype(xp.float32 if prec == 1 else xp.float64)
    return xp.dtype(xp.complex64 if prec == 1 else xp.complex128)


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
    # Prepare contiguous send/recv views before group_start so device
    # synchronization covers any send-buffer copies before communication starts.
    use_nccl_view = backend == "nccl"
    prepared_recvs = {
        p: (
            _as_nccl_view(active_recvs[p], allow_copy=False)
            if use_nccl_view
            else active_recvs[p]
        )
        for p in sorted(active_recvs)
    }
    prepared_sends = {
        p: (
            _as_nccl_view(active_sends[p], allow_copy=True)
            if use_nccl_view
            else xp.ascontiguousarray(active_sends[p])
        )
        for p in sorted(active_sends)
    }
    requests = []
    comm.group_start(backend)
    for p, rbuf in prepared_recvs.items():
        requests.append(comm.irecv(rbuf, source=p))
    for p, sbuf in prepared_sends.items():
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
        _ = a.data  # Raises ValueError if unallocated.
        a_csr = a.tocsr()
        if dtype is not None:
            a_csr = a_csr.astype(xp.dtype(dtype), copy=False)
        return a_csr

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
    *,
    skip_row_slice: bool = False,
) -> sparse.csr_matrix:
    """Extracts ``a_csr[row_idx, :]`` and optionally filters/remaps columns."""
    n_rows = int(row_idx.size)
    n_cols = int(a_csr.shape[1]) if col_idx is None else int(col_idx.size)
    if n_rows == 0 or n_cols == 0 or a_csr.nnz == 0:
        return sparse.csr_matrix((n_rows, n_cols), dtype=a_csr.dtype)

    sub = a_csr if skip_row_slice else a_csr[row_idx, :]
    if col_idx is not None:
        if sub.nnz == 0:
            return sparse.csr_matrix((n_rows, n_cols), dtype=a_csr.dtype)
        sub = sub[:, col_idx]
        return sub.tocsr()
    if skip_row_slice:
        return sub.copy()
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
        self._halo_self_is_all_rows: bool = False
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
                    self._halo_self_is_all_rows = bool(
                        local_rows.size == self.n_local_rows
                        and np.array_equal(
                            local_rows, np.arange(self.n_local_rows, dtype=np.int64)
                        )
                    )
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
        self_block = _slice_csr_rows_cols(
            a_csr,
            self._halo_self_src,
            self_col_idx,
            skip_row_slice=self._halo_self_is_all_rows,
        )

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

        idx_dtype = xp.int32 if out_cols < 2**31 else xp.int64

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
        del send_row_lens

        # 2. Exchange column indices.
        send_indices: dict[int, NDArray] = {
            p: sub.indices.astype(idx_dtype, copy=False)
            for p, sub in send_blocks.items()
            if sub.nnz > 0
        }
        recv_indices: dict[int, NDArray] = {
            p: xp.empty(int(recv_nnz[p]), dtype=idx_dtype)
            for p in self._halo_recv_slices
            if recv_nnz[p] > 0
        }
        _exchange_buffers(comm, send_indices, recv_indices)
        del send_indices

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
        del send_data, send_blocks

        if local_n == 0:
            return sparse.csr_matrix((0, out_cols), dtype=out_dtype)

        # Assemble indptr in rank order 0..P-1 (matches sorted U_r directly).
        row_len_parts: list[NDArray] = []
        for p in range(comm_size):
            if p == my_rank:
                if self._halo_self_src.size > 0:
                    row_len_parts.append(
                        xp.diff(self_block.indptr).astype(xp.int64, copy=False)
                    )
            elif p in self._halo_recv_slices:
                row_len_parts.append(recv_row_lens.pop(p))
        del recv_row_lens

        all_row_lens = (
            xp.concatenate(row_len_parts)
            if row_len_parts
            else xp.empty(0, dtype=xp.int64)
        )
        del row_len_parts

        indptr_i64 = xp.empty(local_n + 1, dtype=xp.int64)
        indptr_i64[0] = 0
        if local_n > 0:
            indptr_i64[1:] = xp.cumsum(all_row_lens)
        del all_row_lens

        total_nnz = int(indptr_i64[-1])
        indptr = indptr_i64.astype(xp.int32) if total_nnz < 2**31 else indptr_i64
        del indptr_i64

        # Pre-allocate indices and copy each rank's slice in place, freeing
        # source index buffers before allocating all_data.
        all_indices = xp.empty(total_nnz, dtype=idx_dtype)
        offset = 0
        for p in range(comm_size):
            if p == my_rank:
                n = int(self_block.nnz) if self._halo_self_src.size > 0 else 0
                if n > 0:
                    all_indices[offset : offset + n] = self_block.indices.astype(
                        idx_dtype, copy=False
                    )
                    offset += n
            elif p in recv_indices:
                part = recv_indices.pop(p)
                n = int(part.size)
                all_indices[offset : offset + n] = part
                del part
                offset += n
        del recv_indices

        # Pre-allocate data and copy each rank's slice in place, freeing
        # self_block and recv_data immediately.
        all_data = xp.empty(total_nnz, dtype=out_dtype)
        offset = 0
        for p in range(comm_size):
            if p == my_rank:
                n = int(self_block.nnz) if self._halo_self_src.size > 0 else 0
                if n > 0:
                    all_data[offset : offset + n] = self_block.data.astype(
                        out_dtype, copy=False
                    )
                    offset += n
                self_block = None
            elif p in recv_data:
                part = recv_data.pop(p)
                n = int(part.size)
                all_data[offset : offset + n] = part
                del part
                offset += n
        del recv_data, self_block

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

    @profiler.profile(
        label="DomainRedistributor: scatter_sparse_to_row_block", level="default"
    )
    def scatter_sparse_to_row_block(
        self,
        local_mat: sparse.spmatrix,
        col_global_indices: NDArray,
        n_global_cols: int,
        *,
        dtype=None,
    ) -> sparse.csc_matrix:
        """Scatters a union-local sparse matrix with disjoint columns to row-block CSC.

        Parameters
        ----------
        local_mat : sparse.spmatrix
            Rank-local sparse matrix of shape ``(|U_r|, m_local)`` whose rows
            are indexed in this rank's sorted union :math:`U_r` and whose
            columns are owned exclusively by this rank.
        col_global_indices : NDArray
            1D integer array of length ``m_local`` mapping each local column
            to its global column index in ``[0, n_global_cols)``.
        n_global_cols : int
            Total number of columns in the global matrix.
        dtype : data-type, optional
            Optional target dtype. If ``None``, inferred and promoted across
            ranks from non-empty local matrices.

        Returns
        -------
        sparse.csc_matrix
            Row-block sparse CSC matrix of shape
            ``(n_local_rows, n_global_cols)``.

        """
        if not sparse.issparse(local_mat):
            raise TypeError("local_mat must be a sparse matrix.")
        if local_mat.ndim != 2 or local_mat.shape[0] != self.n_local_union:
            raise ValueError(
                f"Expected local_mat of shape ({self.n_local_union}, m_local), "
                f"got {local_mat.shape}."
            )
        m_local = int(local_mat.shape[1])
        col_global = xp.asarray(col_global_indices, dtype=xp.int64)
        if col_global.ndim != 1 or col_global.size != m_local:
            raise ValueError(
                f"col_global_indices must be 1D of length {m_local}, "
                f"got shape {col_global.shape}."
            )
        n_global_cols = int(n_global_cols)
        if n_global_cols < 0:
            raise ValueError(
                f"n_global_cols must be non-negative, got {n_global_cols}."
            )

        if dtype is not None:
            out_dtype = xp.dtype(dtype)
        else:
            local_dt = local_mat.dtype if m_local > 0 else None
            out_dtype = _sync_dtype(local_dt, self.comm)

        if n_global_cols == 0:
            return sparse.csc_matrix((self.n_local_rows, 0), dtype=out_dtype)

        local_csr = local_mat.tocsr().astype(out_dtype, copy=False)

        if self.comm is None or self.comm.size == 1:
            if local_csr.nnz == 0:
                return sparse.csc_matrix(
                    (self.n_local_rows, n_global_cols), dtype=out_dtype
                )
            coo = local_csr.tocoo()
            rows = self.local_global_indices[coo.row.astype(xp.int64, copy=False)]
            cols = col_global[coo.col.astype(xp.int64, copy=False)]
            data = coo.data.astype(out_dtype, copy=False)
            return sparse.csc_matrix(
                (data, (rows, cols)),
                shape=(self.n_local_rows, n_global_cols),
                dtype=out_dtype,
            )

        comm = self.comm
        comm_size = comm.size

        # Extract outgoing blocks for peers whose row-blocks intersect U_r.
        send_rows: dict[int, NDArray] = {}
        send_cols: dict[int, NDArray] = {}
        send_data: dict[int, NDArray] = {}
        send_nnz = np.zeros(comm_size, dtype=np.int64)

        if m_local > 0 and local_csr.nnz > 0:
            for p, sl in self._halo_recv_slices.items():
                if sl.stop <= sl.start:
                    continue
                sub = local_csr[sl, :]
                nnz = int(sub.nnz)
                if nnz > 0:
                    coo = sub.tocoo()
                    send_rows[p] = coo.row.astype(xp.int64, copy=False)
                    send_cols[p] = col_global[coo.col.astype(xp.int64, copy=False)]
                    send_data[p] = coo.data.astype(out_dtype, copy=False)
                    send_nnz[p] = nnz

        recv_nnz = np.zeros(comm_size, dtype=np.int64)
        comm.all_to_all(send_nnz, recv_nnz, backend="device_mpi")

        recv_rows: dict[int, NDArray] = {}
        recv_cols: dict[int, NDArray] = {}
        recv_data: dict[int, NDArray] = {}
        for p in self._halo_send_rows:
            nnz = int(recv_nnz[p])
            if nnz > 0:
                recv_rows[p] = xp.empty(nnz, dtype=xp.int64)
                recv_cols[p] = xp.empty(nnz, dtype=xp.int64)
                recv_data[p] = xp.empty(nnz, dtype=out_dtype)

        _exchange_buffers(comm, send_rows, recv_rows)
        _exchange_buffers(comm, send_cols, recv_cols)
        _exchange_buffers(comm, send_data, recv_data)

        if self.n_local_rows == 0:
            return sparse.csc_matrix((0, n_global_cols), dtype=out_dtype)

        row_parts: list[NDArray] = []
        col_parts: list[NDArray] = []
        data_parts: list[NDArray] = []

        # Self contribution (rows of U_r already owned by this rank).
        if (
            m_local > 0
            and local_csr.nnz > 0
            and self._halo_self_src.size > 0
            and self._halo_self_slice.stop > self._halo_self_slice.start
        ):
            self_sub = local_csr[self._halo_self_slice, :]
            if self_sub.nnz > 0:
                coo = self_sub.tocoo()
                row_parts.append(
                    self._halo_self_src[coo.row.astype(xp.int64, copy=False)]
                )
                col_parts.append(col_global[coo.col.astype(xp.int64, copy=False)])
                data_parts.append(coo.data.astype(out_dtype, copy=False))

        for p in sorted(recv_rows):
            row_parts.append(self._halo_send_rows[p][recv_rows[p]])
            col_parts.append(recv_cols[p])
            data_parts.append(recv_data[p])

        if not row_parts:
            return sparse.csc_matrix(
                (self.n_local_rows, n_global_cols), dtype=out_dtype
            )

        all_rows = xp.concatenate(row_parts)
        all_cols = xp.concatenate(col_parts)
        all_data = xp.concatenate(data_parts)
        return sparse.csc_matrix(
            (all_data, (all_rows, all_cols)),
            shape=(self.n_local_rows, n_global_cols),
            dtype=out_dtype,
        )


def balanced_domain_owner(
    overlapping: OverlappingPartition,
    n_ranks: int,
    *,
    exponent: float = 1.5,
) -> np.ndarray:
    """Computes a load-balanced domain-to-rank assignment via LPT bin packing.

    Estimates each domain's sparse-direct work weight as
    ``len(overlapping.indices[k]) ** exponent`` (where ``exponent=1.5``
    approximates 3D nested-dissection factor nonzero and solve scaling) and
    greedily assigns domains in descending weight order to the currently
    least-loaded rank.

    Parameters
    ----------
    overlapping : OverlappingPartition
        Global overlapping orbital partition.
    n_ranks : int
        Number of MPI ranks to distribute domains across (must be >= 1).
    exponent : float, optional
        Power-law weight exponent applied to extended domain size.
        Default is ``1.5``.

    Returns
    -------
    np.ndarray
        1D ``int64`` array of length ``overlapping.n_domains`` mapping each
        domain to its assigned rank in ``[0, n_ranks)``.

    """
    n_ranks = int(n_ranks)
    if n_ranks < 1:
        raise ValueError(f"n_ranks must be >= 1, got {n_ranks}.")
    if exponent < 0.0:
        raise ValueError(f"exponent must be non-negative, got {exponent}.")

    n_domains = int(overlapping.n_domains)
    if n_domains == 0:
        return np.empty(0, dtype=np.int64)
    if n_ranks == 1:
        return np.zeros(n_domains, dtype=np.int64)

    sizes = np.array([int(idx.size) for idx in overlapping.indices], dtype=np.float64)
    weights = np.power(sizes, float(exponent))

    # Deterministic Longest Processing Time (LPT) greedy assignment.
    order = np.argsort(-weights, kind="stable")
    rank_loads = np.zeros(n_ranks, dtype=np.float64)
    owner = np.empty(n_domains, dtype=np.int64)
    for dom_id in order:
        target_rank = int(np.argmin(rank_loads))
        owner[dom_id] = target_rank
        rank_loads[target_rank] += weights[dom_id]
    return owner
