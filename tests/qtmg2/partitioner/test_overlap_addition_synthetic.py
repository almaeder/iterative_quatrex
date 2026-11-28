# Copyright (c) 2024-2026 ETH Zurich and the authors of the qtmg package.

"""Synthetic unit tests for the overlap addition step."""

import numpy as np
import pytest

from qtmg2.partitioning.core_partitioner import partition_orbitals
from qtmg2.partitioning.overlap_addition import add_overlap
from qttools import sparse, xp


def _chain_setup(
    n: int = 6, partitions: tuple[int, int, int] = (2, 1, 1), periodic: bool = False
):
    """1D chain of `n` orbitals at x = 0, 1, ..., n-1 with nearest-neighbor graph."""
    coords = xp.zeros((n, 3), dtype=float)
    coords[:, 0] = xp.arange(n, dtype=float)
    lattice = np.diag([float(n), 1.0, 1.0])
    partition = partition_orbitals(
        coords, lattice, partitions, periodic=(periodic, False, False)
    )

    rows = xp.arange(n - 1)
    cols = rows + 1
    if periodic:
        rows = xp.concatenate([rows, xp.asarray([n - 1])])
        cols = xp.concatenate([cols, xp.asarray([0])])
    data = xp.ones(2 * rows.size, dtype=float)
    graph = sparse.csr_matrix(
        (data, (xp.concatenate([rows, cols]), xp.concatenate([cols, rows]))),
        shape=(n, n),
    )
    return coords, lattice, partition, graph


def test_zero_hops_returns_core():
    """Zero hops give back the bare core partition with zero distances and unit weights."""
    coords, lattice, partition, graph = _chain_setup()
    op = add_overlap(partition, coords, lattice, overlap_hops=0, graph=graph)

    for k in range(op.n_domains):
        xp.testing.assert_array_equal(op.indices[k], partition.core_indices[k])
        xp.testing.assert_array_equal(op.distances[k], 0.0)
        xp.testing.assert_allclose(op.weights[k], 1.0)


@pytest.mark.parametrize("periodic", [False, True])
def test_hop_overlap_chain(periodic: bool):
    """1-hop overlap on a 6-site chain matches hand-computed neighbors."""
    coords, lattice, partition, graph = _chain_setup(n=6, periodic=periodic)
    op = add_overlap(partition, coords, lattice, overlap_hops=1, graph=graph)

    # Core 0 = [0, 1, 2], Core 1 = [3, 4, 5].
    expected_0 = [0, 1, 2, 3, 5] if periodic else [0, 1, 2, 3]
    expected_1 = [3, 4, 5, 0, 2] if periodic else [3, 4, 5, 2]
    xp.testing.assert_array_equal(op.indices[0], xp.asarray(expected_0))
    xp.testing.assert_array_equal(op.indices[1], xp.asarray(expected_1))


def test_distance_overlap_and_periodic_minimum_image():
    """Distance overlap respects cutoff and periodic minimum-image wrapping."""
    coords, lattice, partition, _ = _chain_setup(n=8, periodic=True)
    # Cell 0 spans [0, 4], Cell 1 spans [4, 8].
    # Orbital 4 (dist 0.0), orbital 5 (dist 1.0), and orbital 7 (dist 1.0 across
    # periodic boundary) are included; orbital 6 (dist 2.0) is excluded.
    op = add_overlap(partition, coords, lattice, overlap_distance=1.1)

    xp.testing.assert_array_equal(op.indices[0], xp.asarray([0, 1, 2, 3, 4, 5, 7]))
    xp.testing.assert_allclose(
        op.distances[0],
        xp.asarray([0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0]),
        atol=1e-12,
    )


def test_linear_ramp_uses_global_max_reach():
    """All domains share the global max distance for ramp normalization."""
    # Domain 0: x in [0, 2) -> {0.0, 1.0}; Domain 1: x in [2, 4] -> {2.5, 3.8}
    # Asymmetric overlap: orbital 2 (x=2.5) is at dist 0.5 from domain 0,
    # orbital 1 (x=1.0) is at dist 1.0 from domain 1. Global reach = 1.0.
    coords = xp.asarray(
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.5, 0.0, 0.0], [3.8, 0.0, 0.0]]
    )
    lattice = np.diag([4.0, 1.0, 1.0])
    partition = partition_orbitals(coords, lattice, (2, 1, 1))
    op = add_overlap(partition, coords, lattice, overlap_distance=1.1)

    # Domain 0 has orbital 2 at dist 0.5: ramp_0(2) = 1 - 0.5/1.0 = 0.5; ramp_1(2) = 1.0 -> w_0(2) = 0.5/1.5 = 1/3
    # Domain 1 has orbital 1 at dist 1.0: ramp_1(1) = 1 - 1.0/1.0 = 0.0; ramp_0(1) = 1.0 -> w_1(1) = 0.0
    xp.testing.assert_allclose(op.weights[0], xp.asarray([1.0, 1.0, 1.0 / 3.0]))
    xp.testing.assert_allclose(op.weights[1], xp.asarray([2.0 / 3.0, 1.0, 0.0]))


def test_monotonicity_hops_and_distance():
    """Larger hops or distance never shrink any domain's orbital set."""
    coords, lattice, partition, graph = _chain_setup(n=8, periodic=False)
    h1 = add_overlap(partition, coords, lattice, overlap_hops=1, graph=graph)
    h2 = add_overlap(partition, coords, lattice, overlap_hops=2, graph=graph)
    d1 = add_overlap(partition, coords, lattice, overlap_distance=1.0)
    d2 = add_overlap(partition, coords, lattice, overlap_distance=2.0)

    for k in range(partition.n_domains):
        assert xp.all(xp.isin(h1.indices[k], h2.indices[k]))
        assert xp.all(xp.isin(d1.indices[k], d2.indices[k]))


def test_does_not_mutate_inputs():
    """add_overlap leaves partition, coordinates, and lattice untouched."""
    coords, lattice, partition, graph = _chain_setup()
    owner_before = partition.owner.copy()
    cores_before = [c.copy() for c in partition.core_indices]
    coords_before = coords.copy()
    lattice_before = lattice.copy()

    add_overlap(partition, coords, lattice, overlap_hops=1, graph=graph)

    xp.testing.assert_array_equal(partition.owner, owner_before)
    for k, c in enumerate(cores_before):
        xp.testing.assert_array_equal(partition.core_indices[k], c)
    xp.testing.assert_array_equal(coords, coords_before)
    np.testing.assert_array_equal(lattice, lattice_before)


@pytest.mark.parametrize(
    "kwargs",
    [
        pytest.param({}, id="neither"),
        pytest.param({"overlap_distance": 1.0, "overlap_hops": 1}, id="both"),
        pytest.param({"overlap_hops": 1}, id="hops-without-graph"),
        pytest.param({"overlap_distance": -1.0}, id="negative-distance"),
        pytest.param({"overlap_hops": -1}, id="negative-hops"),
    ],
)
def test_invalid_arguments(kwargs: dict):
    """Invalid argument combinations raise a ValueError."""
    coords, lattice, partition, graph = _chain_setup(n=4)
    if "overlap_hops" in kwargs and kwargs["overlap_hops"] < 0:
        kwargs = {**kwargs, "graph": graph}
    with pytest.raises(ValueError):
        add_overlap(partition, coords, lattice, **kwargs)
