# Copyright (c) 2024-2026 ETH Zurich and the authors of the quatrex package.

"""Extend the core partitions by an overlap region.

The overlap of a domain is either defined by

- a geometric distance (in Å) from the core of the domain, or
- a number of hops on the graph (sparsity pattern) of a matrix.

Independent of how the overlap is defined, every orbital of an extended
domain gets its geometric distance to the core (0 inside the core) and a
weight of a partition of unity. Along periodic axes of the partition,
distances are measured with the minimum-image convention.

"""

import warnings
from dataclasses import dataclass

import numpy as np

from qtmg2.partitioning.core_partitioner import Partition, fractional_coordinates
from qttools import NDArray, xp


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

    """

    core: Partition
    indices: list
    distances: list
    weights: list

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

    Returns
    -------
    NDArray
        Distance of every orbital to the core cell, shape: (n_orbitals,)

    """
    squared = xp.zeros(fractional.shape[0])
    for axis in range(3):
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


def _grow_by_hops(pattern, core_mask: NDArray, hops: int) -> NDArray:
    """Finds the orbitals within a number of hops of the core.

    Parameters
    ----------
    pattern : sparse matrix
        Matrix of shape (n_orbitals, n_orbitals) whose nonzero entries
        are the edges of the graph.
    core_mask : NDArray
        Boolean mask of the core orbitals, shape: (n_orbitals,)
    hops : int
        Maximum number of hops away from the core.

    Returns
    -------
    NDArray
        Boolean mask of the orbitals that can be reached within `hops`
        hops, excluding the core orbitals, shape: (n_orbitals,)

    """
    visited = core_mask.copy()
    frontier = core_mask
    for _ in range(hops):
        new = (pattern @ frontier.astype(pattern.dtype) > 0) & ~visited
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


def _check_periodic_couplings(
    graph,
    fractional: NDArray,
    periodic: tuple[bool, bool, bool],
    max_nnz: int = 1 << 24,
) -> None:
    """Warns about periodic axes without couplings across the boundary.

    An edge connecting orbitals that are more than half a cell apart
    along an axis can only be a coupling across the periodic boundary.

    Parameters
    ----------
    graph : sparse matrix
        Matrix of shape (n_orbitals, n_orbitals) whose sparsity pattern
        is the graph.
    fractional : NDArray
        Fractional orbital coordinates (wrapped along periodic axes)
        with shape: (n_orbitals, 3)
    periodic : tuple[bool, bool, bool]
        Whether the device is periodic along each lattice vector.
    max_nnz : int, optional
        Approximate number of matrix entries handled at once, to bound
        the memory use.

    """
    axes = [axis for axis in range(3) if periodic[axis]]
    if not axes:
        return

    graph = graph.tocsr()
    n_orbitals = graph.shape[0]
    step = max(1, max_nnz * n_orbitals // max(graph.nnz, 1))

    crossing = dict.fromkeys(axes, False)
    for start in range(0, n_orbitals, step):
        stop = min(start + step, n_orbitals)
        pointer = graph.indptr[start : stop + 1]
        columns = graph.indices[int(pointer[0]) : int(pointer[-1])]
        rows = xp.repeat(xp.arange(start, stop), xp.diff(pointer))
        for axis in axes:
            if not crossing[axis]:
                jump = abs(fractional[rows, axis] - fractional[columns, axis])
                crossing[axis] = bool((jump > 0.5).any())

    for axis in axes:
        if not crossing[axis]:
            warnings.warn(
                f"Axis {axis} is periodic, but the graph has no coupling across "
                "the periodic boundary.",
                stacklevel=3,
            )


def add_overlap(
    partition: Partition,
    orbital_coordinates: NDArray,
    lattice_vectors: NDArray,
    *,
    overlap_distance: float | None = None,
    overlap_hops: int | None = None,
    graph=None,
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
    graph : sparse matrix, optional
        Matrix of shape (n_orbitals, n_orbitals) whose sparsity pattern
        is the graph. It is assumed to be structurally symmetric. Needed
        for `overlap_hops`, and, if given, used to warn about periodic
        axes without couplings across the periodic boundary.

    Returns
    -------
    OverlappingPartition

    """
    if (overlap_distance is None) == (overlap_hops is None):
        raise ValueError("Specify exactly one of overlap_distance and overlap_hops.")

    coords = xp.asarray(orbital_coordinates)
    n_orbitals = coords.shape[0]

    if overlap_hops is not None:
        overlap_hops = int(overlap_hops)
        if overlap_hops < 0:
            raise ValueError("overlap_hops must be non-negative.")
        if graph is None:
            raise ValueError("overlap_hops needs the graph.")
    elif overlap_distance < 0:
        raise ValueError("overlap_distance must be non-negative.")

    if graph is not None and graph.shape != (n_orbitals, n_orbitals):
        raise ValueError("graph must have shape (n_orbitals, n_orbitals).")

    # Only the pattern matters: abs() avoids cancellations in sums.
    pattern = None
    if overlap_hops is not None:
        pattern = abs(graph).astype(xp.float32)

    # Fractional coordinates and the distance between opposite cell faces.
    fractional = fractional_coordinates(
        coords, lattice_vectors, partition.origin, partition.periodic
    )
    inverse = np.linalg.inv(np.asarray(lattice_vectors))
    heights = 1 / np.linalg.norm(inverse, axis=0)

    if graph is not None:
        _check_periodic_couplings(graph, fractional, partition.periodic)

    indices, distances = [], []
    for domain_id, core_indices in enumerate(partition.core_indices):
        distance = _distance_to_core(
            fractional,
            partition.grid_index(domain_id),
            partition.partitions,
            partition.periodic,
            heights,
        )

        core_mask = partition.owner == domain_id
        distance[core_mask] = 0.0  # Remove round-off at the core faces.

        if pattern is None:
            overlap_mask = (distance <= overlap_distance) & ~core_mask
        else:
            overlap_mask = _grow_by_hops(pattern, core_mask, overlap_hops)

        extended = xp.concatenate([core_indices, xp.flatnonzero(overlap_mask)])
        indices.append(extended)
        distances.append(distance[extended])

    weights = _partition_of_unity(indices, distances, n_orbitals)
    return OverlappingPartition(partition, indices, distances, weights)
