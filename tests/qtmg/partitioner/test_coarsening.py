# Copyright (c) 2024-2026 ETH Zurich and the authors of the qtmg package.

"""Synthetic and real-device tests for domain coarsening."""

import numpy as np
import pytest

from qtmg.partitioning.coarsening import (
    coarsen_overlap,
    coarsen_partition,
    fine_to_coarse_map,
)
from qtmg.partitioning.core_partitioner import partition_orbitals
from qtmg.partitioning.overlap_addition import add_overlap
from qtmg.partitioning.verification import verify_partition
from qttools import sparse, xp
from tests.qtmg.conftest import DeviceSetup


def _grid_setup(
    shape: tuple[int, int, int],
    partitions: tuple[int, int, int],
    periodic: tuple[bool, bool, bool] = (False, False, False),
):
    """Regular 3D grid of orbitals at integer coordinates with 6-neighbor graph."""
    nx, ny, nz = shape
    gx, gy, gz = np.meshgrid(
        np.arange(nx, dtype=float),
        np.arange(ny, dtype=float),
        np.arange(nz, dtype=float),
        indexing="ij",
    )
    coords = xp.asarray(np.column_stack([gx.ravel(), gy.ravel(), gz.ravel()]))
    lattice = np.diag([float(nx), float(ny), float(nz)])
    partition = partition_orbitals(coords, lattice, partitions, periodic=periodic)

    n = nx * ny * nz
    rows, cols = [], []
    for axis, (size, is_periodic) in enumerate(zip(shape, periodic)):
        idx = np.arange(n).reshape(shape)
        if size > 1:
            sl_a = [slice(None)] * 3
            sl_b = [slice(None)] * 3
            sl_a[axis] = slice(0, size - 1)
            sl_b[axis] = slice(1, size)
            a = idx[tuple(sl_a)].ravel()
            b = idx[tuple(sl_b)].ravel()
            rows.extend([a, b])
            cols.extend([b, a])
        if is_periodic and size > 1:
            sl_0 = [slice(None)] * 3
            sl_end = [slice(None)] * 3
            sl_0[axis] = 0
            sl_end[axis] = size - 1
            a = idx[tuple(sl_0)].ravel()
            b = idx[tuple(sl_end)].ravel()
            rows.extend([a, b])
            cols.extend([b, a])

    if rows:
        r = xp.asarray(np.concatenate(rows))
        c = xp.asarray(np.concatenate(cols))
        data = xp.ones(r.size, dtype=float)
        graph = sparse.csr_matrix((data, (r, c)), shape=(n, n))
    else:
        graph = sparse.csr_matrix((n, n), dtype=float)

    return coords, lattice, partition, graph


def test_coarsen_partition_8_8_8_to_4_4_8():
    """Coarsening an (8, 8, 8) partition by (2, 2, 1) yields (4, 4, 8)."""
    coords, lattice, partition, _ = _grid_setup((8, 8, 8), (8, 8, 8))
    coarse = coarsen_partition(partition, (2, 2, 1))

    assert coarse.partitions == (4, 4, 8)
    assert coarse.n_domains == 4 * 4 * 8
    assert coarse.periodic == partition.periodic
    xp.testing.assert_array_equal(coarse.origin, partition.origin)

    direct = partition_orbitals(coords, lattice, (4, 4, 8))
    xp.testing.assert_array_equal(coarse.owner, direct.owner)
    for k in range(coarse.n_domains):
        xp.testing.assert_array_equal(coarse.core_indices[k], direct.core_indices[k])

    mapping = fine_to_coarse_map((8, 8, 8), (2, 2, 1))
    assert mapping.shape == (8 * 8 * 8,)
    assert int(mapping.min()) == 0
    assert int(mapping.max()) == coarse.n_domains - 1


@pytest.mark.parametrize(
    "periodic",
    [(False, False, False), (True, False, True)],
)
def test_coarsen_overlap_matches_add_overlap_distance(
    periodic: tuple[bool, bool, bool]
):
    """Distance-based coarsening matches add_overlap on the coarse partition."""
    coords, lattice, fine, _ = _grid_setup((4, 4, 2), (4, 4, 2), periodic=periodic)
    coarsening = (2, 2, 1)

    fine_op = add_overlap(fine, coords, lattice, overlap_distance=1.5)
    coarsened_op = coarsen_overlap(fine_op, coarsening)

    coarse_core = coarsen_partition(fine, coarsening)
    direct_op = add_overlap(coarse_core, coords, lattice, overlap_distance=1.5)

    assert coarsened_op.core.partitions == (2, 2, 2)
    assert coarsened_op.overlap_distance == 1.5
    assert coarsened_op.overlap_hops is None
    for k in range(coarsened_op.n_domains):
        xp.testing.assert_array_equal(
            coarsened_op.core.core_indices[k], direct_op.core.core_indices[k]
        )
        xp.testing.assert_array_equal(coarsened_op.indices[k], direct_op.indices[k])
        xp.testing.assert_allclose(
            coarsened_op.distances[k], direct_op.distances[k], atol=1e-12
        )
        xp.testing.assert_allclose(
            coarsened_op.weights[k], direct_op.weights[k], atol=1e-12
        )


@pytest.mark.parametrize(
    "periodic",
    [(False, False, False), (True, True, False)],
)
def test_coarsen_overlap_matches_add_overlap_hops(periodic: tuple[bool, bool, bool]):
    """Hop-based coarsening matches add_overlap on the coarse partition."""
    coords, lattice, fine, graph = _grid_setup((4, 4, 2), (4, 4, 2), periodic=periodic)
    coarsening = (2, 2, 1)

    fine_op = add_overlap(fine, coords, lattice, overlap_hops=1, graph=graph)
    coarsened_no_geom = coarsen_overlap(fine_op, coarsening)
    coarsened_with_geom = coarsen_overlap(
        fine_op, coarsening, orbital_coordinates=coords, lattice_vectors=lattice
    )

    coarse_core = coarsen_partition(fine, coarsening)
    direct_op = add_overlap(coarse_core, coords, lattice, overlap_hops=1, graph=graph)

    assert coarsened_no_geom.overlap_hops == 1
    assert coarsened_no_geom.overlap_distance is None
    for k in range(direct_op.n_domains):
        xp.testing.assert_array_equal(
            coarsened_no_geom.indices[k], direct_op.indices[k]
        )
        xp.testing.assert_array_equal(
            coarsened_with_geom.indices[k], direct_op.indices[k]
        )
        xp.testing.assert_allclose(
            coarsened_with_geom.distances[k], direct_op.distances[k], atol=1e-12
        )
        xp.testing.assert_allclose(
            coarsened_with_geom.weights[k], direct_op.weights[k], atol=1e-12
        )


def test_coarsen_overlap_identity():
    """Coarsening by (1, 1, 1) leaves the overlapping partition unchanged."""
    coords, lattice, fine, _ = _grid_setup((4, 2, 2), (2, 2, 2))
    fine_op = add_overlap(fine, coords, lattice, overlap_distance=1.1)
    coarsened = coarsen_overlap(fine_op, (1, 1, 1))

    assert coarsened.core.partitions == fine_op.core.partitions
    xp.testing.assert_array_equal(coarsened.core.owner, fine_op.core.owner)
    for k in range(fine_op.n_domains):
        xp.testing.assert_array_equal(coarsened.indices[k], fine_op.indices[k])
        xp.testing.assert_allclose(coarsened.distances[k], fine_op.distances[k])
        xp.testing.assert_allclose(coarsened.weights[k], fine_op.weights[k])


def test_coarsen_overlap_full_collapse():
    """Coarsening to (1, 1, 1) puts all orbitals in a single core domain."""
    coords, lattice, fine, _ = _grid_setup((4, 2, 2), (2, 2, 2))
    fine_op = add_overlap(fine, coords, lattice, overlap_distance=1.1)
    coarsened = coarsen_overlap(fine_op, (2, 2, 2))

    assert coarsened.core.partitions == (1, 1, 1)
    assert coarsened.n_domains == 1
    xp.testing.assert_array_equal(coarsened.indices[0], xp.arange(coords.shape[0]))
    xp.testing.assert_array_equal(coarsened.distances[0], 0.0)
    xp.testing.assert_allclose(coarsened.weights[0], 1.0)


def test_coarsen_empty_fine_domain():
    """Coarsening handles fine domains that contain zero core orbitals."""
    # Gap in x leaves cell 1 ([1, 2)) empty.
    coords = xp.asarray(
        [[0.2, 0.0, 0.0], [0.8, 0.0, 0.0], [2.2, 0.0, 0.0], [3.5, 0.0, 0.0]]
    )
    lattice = np.diag([4.0, 1.0, 1.0])
    fine = partition_orbitals(coords, lattice, (4, 1, 1))
    assert fine.core_indices[1].size == 0

    fine_op = add_overlap(fine, coords, lattice, overlap_distance=1.5)
    coarsened = coarsen_overlap(fine_op, (2, 1, 1))

    assert coarsened.core.partitions == (2, 1, 1)
    xp.testing.assert_array_equal(coarsened.core.core_indices[0], xp.asarray([0, 1]))
    xp.testing.assert_array_equal(coarsened.core.core_indices[1], xp.asarray([2, 3]))
    report = verify_partition(coarsened, coords, lattice, emit_warnings=False)
    assert report.ok


def test_coarsen_does_not_mutate_inputs():
    """coarsen_overlap leaves the input OverlappingPartition untouched."""
    coords, lattice, fine, _ = _grid_setup((4, 2, 1), (4, 2, 1))
    fine_op = add_overlap(fine, coords, lattice, overlap_distance=1.2)

    owner_before = fine_op.core.owner.copy()
    indices_before = [idx.copy() for idx in fine_op.indices]
    distances_before = [d.copy() for d in fine_op.distances]
    weights_before = [w.copy() for w in fine_op.weights]

    coarsen_overlap(fine_op, (2, 2, 1))

    xp.testing.assert_array_equal(fine_op.core.owner, owner_before)
    for k in range(fine_op.n_domains):
        xp.testing.assert_array_equal(fine_op.indices[k], indices_before[k])
        xp.testing.assert_array_equal(fine_op.distances[k], distances_before[k])
        xp.testing.assert_array_equal(fine_op.weights[k], weights_before[k])


@pytest.mark.parametrize(
    "coarsening",
    [
        pytest.param((3, 1, 1), id="not-divisible"),
        pytest.param((0, 1, 1), id="zero"),
        pytest.param((-1, 1, 1), id="negative"),
        pytest.param((2, 1), id="wrong-length"),
    ],
)
def test_invalid_coarsening_raises(coarsening: tuple[int, ...]):
    """Invalid coarsening tuples raise ValueError."""
    coords, lattice, fine, _ = _grid_setup((4, 2, 2), (4, 2, 2))
    fine_op = add_overlap(fine, coords, lattice, overlap_distance=1.0)
    with pytest.raises(ValueError):
        coarsen_partition(fine, coarsening)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        coarsen_overlap(fine_op, coarsening)  # type: ignore[arg-type]


def test_partial_geometry_raises():
    """Providing only one of orbital_coordinates and lattice_vectors raises."""
    coords, lattice, fine, _ = _grid_setup((4, 2, 2), (2, 2, 2))
    fine_op = add_overlap(fine, coords, lattice, overlap_distance=1.0)
    with pytest.raises(ValueError):
        coarsen_overlap(fine_op, (2, 1, 1), orbital_coordinates=coords)
    with pytest.raises(ValueError):
        coarsen_overlap(fine_op, (2, 1, 1), lattice_vectors=lattice)


@pytest.mark.mpi_skip()
def test_coarsen_real_distance(device_setup: DeviceSetup, overlap_distance: float):
    """Coarsening a distance-based real device passes verification and matches direct."""
    s = device_setup
    coarsening = (2, 1, 1)

    fine_op = add_overlap(
        s.partition, s.coords, s.lattice, overlap_distance=overlap_distance
    )
    coarsened = coarsen_overlap(fine_op, coarsening)

    report = verify_partition(coarsened, s.coords, s.lattice, emit_warnings=False)
    assert report.ok, f"Verification errors: {report.errors}"

    direct = add_overlap(
        coarsen_partition(s.partition, coarsening),
        s.coords,
        s.lattice,
        overlap_distance=overlap_distance,
    )
    for k in range(coarsened.n_domains):
        xp.testing.assert_array_equal(coarsened.indices[k], direct.indices[k])
        xp.testing.assert_allclose(
            coarsened.distances[k], direct.distances[k], rtol=1e-5, atol=1e-6
        )
        xp.testing.assert_allclose(
            coarsened.weights[k], direct.weights[k], rtol=1e-5, atol=1e-6
        )


@pytest.mark.mpi_skip()
def test_coarsen_real_hops(device_setup: DeviceSetup, hops_graph, overlap_hops: int):
    """Coarsening a hop-based real device passes verification and matches direct."""
    s = device_setup
    coarsening = (2, 1, 1)

    fine_op = add_overlap(
        s.partition,
        s.coords,
        s.lattice,
        overlap_hops=overlap_hops,
        graph=hops_graph,
    )
    coarsened = coarsen_overlap(
        fine_op,
        coarsening,
        orbital_coordinates=s.coords,
        lattice_vectors=s.lattice,
    )

    report = verify_partition(
        coarsened,
        s.coords,
        s.lattice,
        graph=hops_graph,
        emit_warnings=False,
    )
    assert report.ok, f"Verification errors: {report.errors}"

    direct = add_overlap(
        coarsen_partition(s.partition, coarsening),
        s.coords,
        s.lattice,
        overlap_hops=overlap_hops,
        graph=hops_graph,
    )
    for k in range(coarsened.n_domains):
        xp.testing.assert_array_equal(coarsened.indices[k], direct.indices[k])
        xp.testing.assert_allclose(
            coarsened.distances[k], direct.distances[k], rtol=1e-5, atol=1e-6
        )
        xp.testing.assert_allclose(
            coarsened.weights[k], direct.weights[k], rtol=1e-5, atol=1e-6
        )
