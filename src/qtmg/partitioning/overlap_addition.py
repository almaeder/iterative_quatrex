# Copyright (c) 2024-2026 ETH Zurich and the authors of the qtmg package.

"""Extend the core partitions by an overlap region.

The overlap of a domain is either defined by

- a geometric distance (in Å) from the core of the domain, or
- a number of hops on the graph (sparsity pattern) of a matrix.

Independent of how the overlap is defined, every orbital of an extended
domain gets its geometric distance to the core (0 inside the core) and a
weight of a partition of unity. Along periodic axes of the partition,
distances are measured with the minimum-image convention.

"""

from dataclasses import dataclass

import numpy as np

from qtmg.partitioning.core_partitioner import Partition, fractional_coordinates
from qttools import NDArray, sparse, xp
from qttools.comm.comm import _SubCommunicator
from qttools.datastructures.dcsx import DCSX
from qttools.profiling import Profiler

profiler = Profiler()


@dataclass(frozen=True)
class OverlappingPartition:
    """Core partitioning extended by an overlap.

    Attributes
    ----------
    core : Partition
        The underlying core partitioning.
    indices : list[NDArray]
        ``indices[k]`` holds the global orbital indices of the extended
        domain k: the core orbitals first (as in ``core.core_indices[k]``),
        followed by the overlap orbitals.
    distances : list[NDArray]
        ``distances[k][i]`` is the geometric distance (in Å) of the
        orbital ``indices[k][i]`` to the core of domain k. It is 0 for
        core orbitals.
    weights : list[NDArray]
        Partition of unity. ``weights[k][i]`` is the weight of the
        orbital ``indices[k][i]`` in domain k. For every orbital, the
        weights of all domains containing it sum to 1.
    overlap_distance : float | None
        The requested overlap distance (in Å), if the overlap was defined
        geometrically.
    overlap_hops : int | None
        The requested number of hops, if the overlap was defined by the
        graph.

    """

    core: Partition
    indices: list
    distances: list
    weights: list
    overlap_distance: float | None = None
    overlap_hops: int | None = None

    @property
    def n_domains(self) -> int:
        return len(self.indices)

    def n_core(self, domain_id: int) -> int:
        """Number of core orbitals (they come first in ``indices``)."""
        return int(self.core.core_indices[domain_id].size)


def _distance_to_core(
    fractional: NDArray,
    grid_index: tuple[int, int, int],
    partitions: tuple[int, int, int],
    periodic: tuple[bool, bool, bool],
    heights: np.ndarray,
    cuts: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None,
) -> NDArray:
    """Computes the geometric distance of every orbital to a core cell.

    The distance is measured perpendicular to the faces of the core cell
    and combined as ``sqrt(dx**2 + dy**2 + dz**2)``. This is exact for
    orthogonal lattice vectors and an approximation for skewed cells.
    Along periodic axes, the closest periodic image is used.

    Parameters
    ----------
    fractional : NDArray
        Fractional orbital coordinates (wrapped along periodic axes)
        with shape: (n_orbitals, 3)
    grid_index : tuple[int, int, int]
        The (ix, iy, iz) position of the domain in the grid.
    partitions : tuple[int, int, int]
        Number of domains along each lattice vector.
    periodic : tuple[bool, bool, bool]
        Whether the device is periodic along each lattice vector.
    heights : np.ndarray
        Distance between opposite faces of the device cell along each
        lattice vector, shape: (3,)
    cuts : tuple[np.ndarray, np.ndarray, np.ndarray], optional
        Optional per-axis fractional cell boundaries from ``Partition.cuts``.
        Defaults to ``None`` (uniform ``[i / p, (i + 1) / p]`` bounds).

    Returns
    -------
    NDArray
        Distance of every orbital to the core cell, shape: (n_orbitals,)

    """
    squared = xp.zeros(fractional.shape[0])
    for axis in range(3):
        if cuts is not None:
            lower = float(cuts[axis][grid_index[axis]])
            upper = float(cuts[axis][grid_index[axis] + 1])
        else:
            lower = grid_index[axis] / partitions[axis]
            upper = (grid_index[axis] + 1) / partitions[axis]
        coordinate = fractional[:, axis]

        if periodic[axis]:
            # Closest of the cell and its two periodic images.
            outside = None
            for shift in (-1.0, 0.0, 1.0):
                shifted = coordinate + shift
                candidate = xp.maximum(
                    xp.maximum(lower - shifted, shifted - upper), 0.0
                )
                outside = (
                    candidate if outside is None else xp.minimum(outside, candidate)
                )
        else:
            # The outermost domains reach to infinity, like in the core partition.
            if grid_index[axis] == 0:
                lower = -np.inf
            if grid_index[axis] == partitions[axis] - 1:
                upper = np.inf
            outside = xp.maximum(
                xp.maximum(lower - coordinate, coordinate - upper), 0.0
            )

        squared += (outside * heights[axis]) ** 2
    return xp.sqrt(squared)


def _gather_row_counts(n_local: int, comm: _SubCommunicator) -> np.ndarray:
    """Gathers local row counts from all ranks in ``comm`` as a host int64 array."""
    local_count = np.array([n_local], dtype=np.int64)
    counts = np.empty(comm.size, dtype=np.int64)
    comm.all_gather(local_count, counts, backend="device_mpi")
    return counts


def _all_gather_mask(
    local_mask: NDArray,
    comm: _SubCommunicator,
    uniform_rows: bool,
    gather_mask: NDArray | None,
) -> NDArray:
    """All-gathers a 1D row-distributed boolean mask across ``comm``."""
    send = local_mask.astype(xp.int32)
    if uniform_rows:
        recv = xp.empty(comm.size * send.size, dtype=xp.int32)
        comm.all_gather(xp.ascontiguousarray(send), recv)
        return recv.astype(bool)
    return comm.all_gather_v(send, axis=0, mask=gather_mask).astype(bool)


def _to_pattern_csr(graph) -> sparse.csr_matrix:
    """Converts a sparse matrix or full DCSX into a positive float32 CSR pattern."""
    if isinstance(graph, DCSX):
        if graph.symmetry is not None:
            raise ValueError(
                "Graph must be a full matrix (symmetry=None) for hop-based overlap."
            )
        if graph._csx._data is not None:
            return abs(graph.tocsr()).astype(xp.float32)
        row_ptr = xp.searchsorted(graph.row_ind, xp.arange(graph.num_rows + 1)).astype(
            graph.index_type
        )
        return sparse.csr_matrix(
            (xp.ones(graph.nnz, dtype=xp.float32), graph.col_ind, row_ptr),
            shape=(graph.num_rows, graph.num_cols),
        )
    return abs(graph).astype(xp.float32)


def _grow_by_hops(
    pattern,
    core_mask: NDArray,
    hops: int,
    comm: _SubCommunicator | None = None,
    uniform_rows: bool = True,
    gather_mask: NDArray | None = None,
) -> NDArray:
    """Finds the orbitals within a number of hops of the core.

    Parameters
    ----------
    pattern : sparse matrix
        Matrix of shape ``(n_orbitals, n_orbitals)`` in serial mode, or
        ``(n_local, n_orbitals)`` in distributed mode, whose nonzero
        entries are the edges of the graph.
    core_mask : NDArray
        Boolean mask of the core orbitals, shape: (n_orbitals,)
    hops : int
        Maximum number of hops away from the core.
    comm : _SubCommunicator, optional
        Subcommunicator when ``pattern`` is row-distributed.
    uniform_rows : bool, optional
        Whether all ranks own the same number of rows.
    gather_mask : NDArray, optional
        Precomputed boolean mask for ``comm.all_gather_v`` when
        ``uniform_rows`` is ``False``.

    Returns
    -------
    NDArray
        Boolean mask of the orbitals that can be reached within `hops`
        hops, excluding the core orbitals, shape: (n_orbitals,)

    """
    is_distributed = comm is not None and comm.size > 1
    visited = core_mask.copy()
    frontier = core_mask
    for _ in range(hops):
        if pattern.shape[0] > 0:
            local_reached = (pattern @ frontier.astype(pattern.dtype)) > 0
        else:
            local_reached = xp.zeros(0, dtype=bool)
        if is_distributed:
            assert comm is not None
            reached = _all_gather_mask(local_reached, comm, uniform_rows, gather_mask)
        else:
            reached = local_reached
        new = reached & ~visited
        if not bool(new.any()):
            break
        visited |= new
        frontier = new
    return visited & ~core_mask


def _partition_of_unity(
    indices: list[NDArray], distances: list[NDArray], n_orbitals: int
) -> list[NDArray]:
    """Builds a partition of unity from normalized linear ramps.

    The ramp of a domain is 1 in the core and decreases linearly to 0 at
    the largest distance reached by any domain. The ramps of all domains
    are then normalized orbital by orbital so that they sum to 1.

    Parameters
    ----------
    indices : list[NDArray]
        Global orbital indices of every extended domain.
    distances : list[NDArray]
        Distance to the core of every orbital in the extended domains.
    n_orbitals : int
        Total number of orbitals.

    Returns
    -------
    list[NDArray]
        The weights of every orbital in the extended domains.

    """
    reach = max((float(d.max()) for d in distances if d.size), default=0.0)
    ramps = [
        1 - distance / reach if reach > 0 else xp.ones_like(distance)
        for distance in distances
    ]

    # Every orbital is in its own core, where the ramp is 1: total >= 1.
    total = xp.zeros(n_orbitals)
    for extended, ramp in zip(indices, ramps):
        total[extended] += ramp

    return [ramp / total[extended] for extended, ramp in zip(indices, ramps)]


@profiler.profile(label="Partitioning: add_overlap", level="default")
def add_overlap(
    partition: Partition,
    orbital_coordinates: NDArray,
    lattice_vectors: NDArray,
    *,
    overlap_distance: float | None = None,
    overlap_hops: int | None = None,
    graph=None,
    comm: _SubCommunicator | None = None,
) -> OverlappingPartition:
    """Extend every core domain by an overlap.

    Exactly one of `overlap_distance` and `overlap_hops` must be given.
    The distance to the core is measured perpendicular to the faces of
    the core cell, which is exact for orthogonal lattice vectors and an
    approximation for skewed cells. Along the periodic axes of the
    partition, the closest periodic image is used.

    Parameters
    ----------
    partition : Partition
        The core partitioning.
    orbital_coordinates : NDArray
        Cartesian orbital positions with shape: (n_orbitals, 3)
    lattice_vectors : NDArray
        Lattice vectors (shape: (3, 3)) of the device cell, one per row.
    overlap_distance : float, optional
        Orbitals closer than this distance (in Å) to the core of a domain
        are added to its overlap.
    overlap_hops : int, optional
        Orbitals that can be reached from the core of a domain within
        this number of hops on `graph` are added to its overlap.
    graph : sparse matrix or DCSX, optional
        Matrix of shape ``(n_orbitals, n_orbitals)`` in serial mode, or
        row-distributed ``(n_local, n_orbitals)`` when ``comm`` is
        provided with ``comm.size > 1``. Must be a full matrix
        (``symmetry=None`` for ``DCSX``) and is assumed to be
        structurally symmetric. Only needed (and used) for
        `overlap_hops`.
    comm : _SubCommunicator, optional
        Subcommunicator for row-distributed ``graph``. Ignored when
        using ``overlap_distance``. Default is ``None`` (serial).

    Returns
    -------
    OverlappingPartition

    """
    if (overlap_distance is None) == (overlap_hops is None):
        raise ValueError("Specify exactly one of overlap_distance and overlap_hops.")

    coords = xp.asarray(orbital_coordinates)
    n_orbitals = coords.shape[0]
    is_distributed = comm is not None and comm.size > 1

    pattern = None
    uniform_rows = True
    gather_mask = None
    if overlap_hops is not None:
        overlap_hops = int(overlap_hops)
        if overlap_hops < 0:
            raise ValueError("overlap_hops must be non-negative.")
        if graph is None:
            raise ValueError("overlap_hops needs the graph.")
        if is_distributed:
            assert comm is not None
            row_counts = _gather_row_counts(graph.shape[0], comm)
            n_global = int(np.sum(row_counts))
            if n_global != n_orbitals or graph.shape[1] != n_orbitals:
                raise ValueError(
                    f"Distributed graph must have global shape {(n_orbitals, n_orbitals)}, "
                    f"got local shape {graph.shape} with total rows {n_global}."
                )
            uniform_rows = bool(np.all(row_counts == row_counts[0]))
            if not uniform_rows:
                max_count = int(np.max(row_counts))
                gather_mask = xp.zeros(max_count * comm.size, dtype=bool)
                for r in range(comm.size):
                    gather_mask[max_count * r : max_count * r + int(row_counts[r])] = (
                        True
                    )
        else:
            if graph.shape != (n_orbitals, n_orbitals):
                raise ValueError("graph must have shape (n_orbitals, n_orbitals).")
        # Only the pattern matters: abs() avoids cancellations in sums.
        pattern = _to_pattern_csr(graph)
    else:
        overlap_distance = float(overlap_distance)
        if overlap_distance < 0:
            raise ValueError("overlap_distance must be non-negative.")

    # Fractional coordinates and the distance between opposite cell faces.
    fractional = fractional_coordinates(
        coords, lattice_vectors, partition.origin, partition.periodic
    )
    inverse = np.linalg.inv(np.asarray(lattice_vectors))
    heights = 1 / np.linalg.norm(inverse, axis=0)

    indices, distances = [], []
    for domain_id, core_indices in enumerate(partition.core_indices):
        distance = _distance_to_core(
            fractional,
            partition.grid_index(domain_id),
            partition.partitions,
            partition.periodic,
            heights,
            cuts=partition.cuts,
        )

        core_mask = partition.owner == domain_id
        distance[core_mask] = 0.0  # Remove round-off at the core faces.

        if pattern is None:
            overlap_mask = (distance <= overlap_distance) & ~core_mask
        else:
            overlap_mask = _grow_by_hops(
                pattern,
                core_mask,
                overlap_hops,
                comm=comm if is_distributed else None,
                uniform_rows=uniform_rows,
                gather_mask=gather_mask,
            )

        extended = xp.concatenate([core_indices, xp.flatnonzero(overlap_mask)])
        indices.append(extended)
        distances.append(distance[extended])

    weights = _partition_of_unity(indices, distances, n_orbitals)
    return OverlappingPartition(
        partition, indices, distances, weights, overlap_distance, overlap_hops
    )
