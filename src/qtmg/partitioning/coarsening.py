# Copyright (c) 2024-2026 ETH Zurich and the authors of the qtmg package.

"""Coarsen an orbital partitioning by fusing adjacent domains.

Given a fine 3D grid partitioning ``(px, py, pz)`` and a coarsening
tuple ``(cx, cy, cz)`` that divides it, adjacent fine domains are fused
into coarse domains on a ``(px // cx, py // cy, pz // cz)`` grid.

For an :class:`~qtmg.partitioning.overlap_addition.OverlappingPartition`,
the extended orbital set of each coarse domain is the union of the
extended sets of its constituent fine domains.

"""

import numpy as np

from qtmg.partitioning.core_partitioner import Partition, fractional_coordinates
from qtmg.partitioning.overlap_addition import (
    OverlappingPartition,
    _distance_to_core,
    _partition_of_unity,
)
from qttools import NDArray, xp
from qttools.profiling import Profiler

profiler = Profiler()


def _validate_coarsening(
    partitions: tuple[int, int, int], coarsening: tuple[int, int, int]
) -> tuple[int, int, int]:
    """Validates that `coarsening` is 3 positive ints dividing `partitions`."""
    coarsening = tuple(int(c) for c in coarsening)
    if len(coarsening) != 3 or min(coarsening) < 1:
        raise ValueError("coarsening must be 3 positive integers.")
    for axis, (p, c) in enumerate(zip(partitions, coarsening)):
        if p % c != 0:
            raise ValueError(
                f"partitions[{axis}]={p} is not divisible by coarsening[{axis}]={c}."
            )
    return coarsening


def fine_to_coarse_map(
    partitions: tuple[int, int, int], coarsening: tuple[int, int, int]
) -> NDArray:
    """Builds the C-order mapping from fine domain IDs to coarse domain IDs.

    Parameters
    ----------
    partitions : tuple[int, int, int]
        Number of fine domains along each lattice vector.
    coarsening : tuple[int, int, int]
        Number of fine domains to fuse along each lattice vector.

    Returns
    -------
    NDArray
        1D integer array of length ``prod(partitions)`` where entry ``k``
        is the coarse domain ID containing fine domain ``k``.

    """
    coarsening = _validate_coarsening(partitions, coarsening)
    coarse_partitions = tuple(p // c for p, c in zip(partitions, coarsening))

    n_fine = int(np.prod(partitions))
    fine_ids = np.arange(n_fine, dtype=np.int64)
    ix, iy, iz = np.unravel_index(fine_ids, partitions)
    cx, cy, cz = coarsening
    _, py_c, pz_c = coarse_partitions
    coarse_ids = ((ix // cx) * py_c + (iy // cy)) * pz_c + (iz // cz)
    return xp.asarray(coarse_ids, dtype=xp.int64)


@profiler.profile(label="Partitioning: coarsen_partition", level="default")
def coarsen_partition(
    partition: Partition, coarsening: tuple[int, int, int]
) -> Partition:
    """Fuses adjacent core domains of a `Partition`.

    Parameters
    ----------
    partition : Partition
        The fine core partitioning.
    coarsening : tuple[int, int, int]
        Number of fine domains to fuse along each lattice vector. Must
        divide ``partition.partitions`` elementwise.

    Returns
    -------
    Partition
        Coarsened core partitioning with sorted ``core_indices``.

    """
    coarsening = _validate_coarsening(partition.partitions, coarsening)
    coarse_partitions = tuple(p // c for p, c in zip(partition.partitions, coarsening))

    fine_to_coarse = fine_to_coarse_map(partition.partitions, coarsening)
    coarse_owner = fine_to_coarse[partition.owner]

    # Rebuild sorted core_indices per coarse domain, matching core_partitioner.py.
    n_coarse = int(np.prod(coarse_partitions))
    order = xp.argsort(coarse_owner, kind="stable")
    counts = xp.bincount(coarse_owner, minlength=n_coarse)
    boundaries = xp.cumsum(counts)[:-1]
    core_indices = xp.split(order, [int(b) for b in boundaries])

    coarse_cuts = (
        tuple(c[::step].copy() for c, step in zip(partition.cuts, coarsening))
        if partition.cuts is not None
        else None
    )

    return Partition(
        partitions=coarse_partitions,
        periodic=partition.periodic,
        origin=partition.origin,
        owner=coarse_owner,
        core_indices=core_indices,
        cuts=coarse_cuts,
    )


def _coarsen_weights(
    indices: list[NDArray], distances: list[NDArray], n_orbitals: int
) -> list[NDArray]:
    """Computes the partition of unity for the coarsened domains."""
    # Isolated from coarsen_overlap so alternative weighting schemes (e.g.
    # summing fine weights) can be swapped in without changing the caller.
    return _partition_of_unity(indices, distances, n_orbitals)


def _merge_fine_overlap(
    fine_ids: list[int],
    overlapping: OverlappingPartition,
    coarse_owner: NDArray,
    coarse_id: int,
) -> tuple[NDArray, NDArray]:
    """Collects unique non-core orbitals and their minimum fine distances."""
    ext_parts, dist_parts = [], []
    for k in fine_ids:
        idx_k = overlapping.indices[k]
        if idx_k.size == 0:
            continue
        mask = coarse_owner[idx_k] != coarse_id
        if bool(mask.any()):
            ext_parts.append(idx_k[mask])
            dist_parts.append(overlapping.distances[k][mask])

    if not ext_parts:
        return xp.empty(0, dtype=coarse_owner.dtype), xp.empty(0, dtype=xp.float64)

    all_idx = xp.concatenate(ext_parts)
    all_dist = xp.concatenate(dist_parts)

    overlap_indices, inverse = xp.unique(all_idx, return_inverse=True)
    overlap_distances = xp.full(overlap_indices.size, xp.inf, dtype=all_dist.dtype)
    xp.minimum.at(overlap_distances, inverse, all_dist)
    return overlap_indices, overlap_distances


@profiler.profile(label="Partitioning: coarsen_overlap", level="default")
def coarsen_overlap(
    overlapping: OverlappingPartition,
    coarsening: tuple[int, int, int],
    orbital_coordinates: NDArray | None = None,
    lattice_vectors: NDArray | None = None,
) -> OverlappingPartition:
    """Fuses adjacent domains of an `OverlappingPartition`.

    Each coarse domain's core is the union of its constituent fine cores,
    and its extended orbital set is the union of their extended sets.
    Distances to the coarse core are taken as the minimum distance across
    constituent fine domains, or recomputed exactly via
    ``_distance_to_core`` when both `orbital_coordinates` and
    `lattice_vectors` are provided.

    Parameters
    ----------
    overlapping : OverlappingPartition
        The fine overlapping partitioning.
    coarsening : tuple[int, int, int]
        Number of fine domains to fuse along each lattice vector. Must
        divide ``overlapping.core.partitions`` elementwise.
    orbital_coordinates : NDArray, optional
        Cartesian orbital positions with shape: (n_orbitals, 3). When
        provided together with `lattice_vectors`, exact distances to the
        coarse core cell are computed (useful for hop-based overlaps).
    lattice_vectors : NDArray, optional
        Lattice vectors (shape: (3, 3)) of the device cell, one per row.

    Returns
    -------
    OverlappingPartition
        The coarsened overlapping partitioning.

    """
    if (orbital_coordinates is None) != (lattice_vectors is None):
        raise ValueError(
            "Specify either both orbital_coordinates and lattice_vectors, or neither."
        )

    fine_core = overlapping.core
    coarse_core = coarsen_partition(fine_core, coarsening)
    fine_to_coarse = fine_to_coarse_map(fine_core.partitions, coarsening)

    n_coarse = coarse_core.n_domains
    n_orbitals = int(coarse_core.owner.size)

    # Group fine domain IDs by coarse domain ID.
    grouped_fine: list[list[int]] = [[] for _ in range(n_coarse)]
    for fine_id in range(fine_core.n_domains):
        grouped_fine[int(fine_to_coarse[fine_id])].append(fine_id)

    fractional = None
    heights = None
    if orbital_coordinates is not None and lattice_vectors is not None:
        coords = xp.asarray(orbital_coordinates)
        fractional = fractional_coordinates(
            coords, lattice_vectors, coarse_core.origin, coarse_core.periodic
        )
        inverse = np.linalg.inv(np.asarray(lattice_vectors))
        heights = 1.0 / np.linalg.norm(inverse, axis=0)

    indices, distances = [], []
    for coarse_id in range(n_coarse):
        core_k = coarse_core.core_indices[coarse_id]
        overlap_k, overlap_dist_k = _merge_fine_overlap(
            grouped_fine[coarse_id], overlapping, coarse_core.owner, coarse_id
        )

        extended = xp.concatenate([core_k, overlap_k])
        if fractional is not None and heights is not None:
            full_dist = _distance_to_core(
                fractional,
                coarse_core.grid_index(coarse_id),
                coarse_core.partitions,
                coarse_core.periodic,
                heights,
                cuts=coarse_core.cuts,
            )
            full_dist[core_k] = 0.0
            dist = full_dist[extended]
        else:
            core_dist = xp.zeros(core_k.size, dtype=overlap_dist_k.dtype)
            dist = xp.concatenate([core_dist, overlap_dist_k])

        indices.append(extended)
        distances.append(dist)

    weights = _coarsen_weights(indices, distances, n_orbitals)
    return OverlappingPartition(
        core=coarse_core,
        indices=indices,
        distances=distances,
        weights=weights,
        overlap_distance=overlapping.overlap_distance,
        overlap_hops=overlapping.overlap_hops,
    )
