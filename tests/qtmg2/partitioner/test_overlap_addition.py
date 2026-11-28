# Copyright (c) 2024-2026 ETH Zurich and the authors of the qtmg package.

"""Real-device sanity tests for the overlap addition step."""

import numpy as np
import pytest

from qtmg2.partitioning.overlap_addition import OverlappingPartition, add_overlap
from qttools import NDArray, sparse, xp
from tests.qtmg2.conftest import DeviceSetup

_ATOL = 1e-12
_ATOL_DIST = 1e-8


def _reference_distances(s: DeviceSetup, domain_id: int) -> NDArray:
    """Perpendicular distance of every orbital to the core cell of `domain_id`."""
    inv_lattice = np.linalg.inv(s.lattice)
    plane_spacing = xp.asarray(1.0 / np.linalg.norm(inv_lattice, axis=0))
    frac = (s.coords - s.partition.origin) @ xp.asarray(inv_lattice)
    for axis, is_periodic in enumerate(s.periodic):
        if is_periodic:
            wrapped = frac[:, axis] % 1.0
            frac[:, axis] = xp.where(wrapped >= 1.0, 0.0, wrapped)

    grid = s.partitions
    cell = s.partition.grid_index(domain_id)

    delta = xp.zeros_like(frac)
    for axis, is_periodic in enumerate(s.periodic):
        lo = cell[axis] / grid[axis]
        hi = (cell[axis] + 1) / grid[axis]
        coord = frac[:, axis]
        if is_periodic:
            d = xp.full(frac.shape[0], xp.inf)
            for shift in (-1.0, 0.0, 1.0):
                shifted = coord + shift
                d = xp.minimum(
                    d, xp.maximum(xp.maximum(lo - shifted, shifted - hi), 0.0)
                )
            delta[:, axis] = d
        else:
            if cell[axis] == 0:
                lo = -xp.inf
            if cell[axis] == grid[axis] - 1:
                hi = xp.inf
            delta[:, axis] = xp.maximum(xp.maximum(lo - coord, coord - hi), 0.0)

    distances = xp.linalg.norm(delta * plane_spacing, axis=1)
    distances[s.partition.core_indices[domain_id]] = 0.0
    return distances


def _to_pattern(graph) -> sparse.csr_matrix:
    """Return the binary sparsity pattern of `graph` as CSR."""
    pattern = sparse.csr_matrix(graph, copy=True)
    pattern.sum_duplicates()
    pattern.eliminate_zeros()
    pattern.data = xp.ones_like(pattern.data, dtype=float)
    return pattern


def _reference_hop_mask(pattern, core: NDArray, hops: int) -> NDArray:
    """Boolean mask of orbitals reachable within `hops` hops, excluding `core`."""
    reached = xp.zeros(pattern.shape[0], dtype=bool)
    reached[core] = True
    for _ in range(hops):
        reached |= (pattern @ reached.astype(float)) > 0
    reached[core] = False
    return reached


def _check_common(s: DeviceSetup, op: OverlappingPartition) -> list[NDArray]:
    """Verify structural invariants, distances, and partition-of-unity weights."""
    n_domains = s.partition.n_domains
    assert op.core is s.partition
    assert op.n_domains == n_domains
    assert len(op.indices) == len(op.distances) == len(op.weights) == n_domains

    ref_distances = []
    for k in range(n_domains):
        indices, distances, weights = op.indices[k], op.distances[k], op.weights[k]
        n_core = op.n_core(k)

        assert indices.ndim == distances.ndim == weights.ndim == 1
        assert indices.shape == distances.shape == weights.shape
        assert xp.issubdtype(indices.dtype, xp.integer)
        assert xp.all((indices >= 0) & (indices < s.n_orbitals))
        assert xp.unique(indices).size == indices.size
        assert n_core == len(s.partition.core_indices[k])

        xp.testing.assert_array_equal(indices[:n_core], s.partition.core_indices[k])
        assert xp.all(s.partition.owner[indices[n_core:]] != k)

        assert xp.all(xp.isfinite(distances))
        assert xp.all(distances >= -_ATOL)
        xp.testing.assert_array_equal(distances[:n_core], 0.0)

        ref = _reference_distances(s, k)
        ref_distances.append(ref)
        xp.testing.assert_allclose(distances, ref[indices], atol=_ATOL_DIST)

    all_indices = xp.concatenate(op.indices)
    all_weights = xp.concatenate(op.weights)
    assert xp.all(xp.isfinite(all_weights))
    assert xp.all(all_weights >= -_ATOL)
    assert xp.all(all_weights <= 1 + _ATOL)

    counts = xp.bincount(all_indices, minlength=s.n_orbitals)
    assert xp.all(counts >= 1)

    totals = xp.bincount(all_indices, weights=all_weights, minlength=s.n_orbitals)
    xp.testing.assert_allclose(totals, 1.0, atol=1e-10)
    xp.testing.assert_allclose(all_weights[counts[all_indices] == 1], 1.0, atol=1e-10)

    return ref_distances


def _check_superset(small: OverlappingPartition, large: OverlappingPartition) -> None:
    """Verify every domain's indices in `small` are contained in `large`."""
    for k in range(small.n_domains):
        assert xp.all(xp.isin(small.indices[k], large.indices[k]))


@pytest.mark.mpi_skip()
def test_overlap_addition_hops(
    device_setup: DeviceSetup, hops_graph, overlap_hops: int
):
    """Hop-based overlap matches an independent BFS reference."""
    s = device_setup
    op = add_overlap(
        s.partition, s.coords, s.lattice, overlap_hops=overlap_hops, graph=hops_graph
    )
    _check_common(s, op)

    pattern = _to_pattern(hops_graph)
    diff = pattern - pattern.T
    diff.eliminate_zeros()
    assert diff.nnz == 0, "graph is not structurally symmetric"

    for k in range(op.n_domains):
        got_mask = xp.zeros(s.n_orbitals, dtype=bool)
        got_mask[op.indices[k][op.n_core(k) :]] = True
        expected_mask = _reference_hop_mask(
            pattern, s.partition.core_indices[k], overlap_hops
        )
        xp.testing.assert_array_equal(got_mask, expected_mask)


@pytest.mark.mpi_skip()
def test_overlap_addition_hops_monotonic(
    device_setup: DeviceSetup, hops_graph, overlap_hops: int
):
    """More hops never remove orbitals from an overlap."""
    s = device_setup
    smaller = add_overlap(
        s.partition, s.coords, s.lattice, overlap_hops=overlap_hops, graph=hops_graph
    )
    larger = add_overlap(
        s.partition,
        s.coords,
        s.lattice,
        overlap_hops=overlap_hops + 1,
        graph=hops_graph,
    )
    _check_superset(smaller, larger)


@pytest.mark.mpi_skip()
def test_overlap_addition_distance(device_setup: DeviceSetup, overlap_distance: float):
    """Distance-based overlap matches geometric cutoff and global linear ramp."""
    s = device_setup
    op = add_overlap(
        s.partition, s.coords, s.lattice, overlap_distance=overlap_distance
    )
    ref_distances = _check_common(s, op)

    # Verify normalized linear ramp using the global max distance across domains.
    reach = max((float(d.max()) for d in op.distances if d.size), default=0.0)
    raw = [1.0 - d / reach if reach > 0 else xp.ones_like(d) for d in op.distances]
    totals = xp.bincount(
        xp.concatenate(op.indices),
        weights=xp.concatenate(raw),
        minlength=s.n_orbitals,
    )
    for k in range(op.n_domains):
        xp.testing.assert_allclose(
            op.weights[k], raw[k] / totals[op.indices[k]], atol=1e-10
        )

    for k in range(op.n_domains):
        n_core = op.n_core(k)
        assert xp.all(op.distances[k][n_core:] <= overlap_distance + _ATOL_DIST)

        is_core = s.partition.owner == k
        selected = xp.zeros(s.n_orbitals, dtype=bool)
        selected[op.indices[k][n_core:]] = True

        assert xp.all(
            selected[~is_core & (ref_distances[k] < overlap_distance - _ATOL_DIST)]
        )
        assert not xp.any(
            selected[~is_core & (ref_distances[k] > overlap_distance + _ATOL_DIST)]
        )


@pytest.mark.mpi_skip()
def test_overlap_addition_distance_monotonic(
    device_setup: DeviceSetup, overlap_distance: float
):
    """A larger cutoff never removes orbitals from an overlap."""
    s = device_setup
    small = add_overlap(
        s.partition, s.coords, s.lattice, overlap_distance=0.5 * overlap_distance
    )
    large = add_overlap(
        s.partition, s.coords, s.lattice, overlap_distance=2.0 * overlap_distance
    )
    _check_superset(small, large)
