# Copyright (c) 2024-2026 ETH Zurich and the authors of the qtmg package.

"""Synthetic tests for the core partitioning step of the qtmg package.

All expected values are computed by hand, independently of the formula
used in the implementation.
"""

import itertools

import numpy as np
import pytest

from qtmg.partitioning.core_partitioner import partition_orbitals
from qttools import xp


def _arr(values, dtype=None):
    return xp.asarray(np.array(values, dtype=dtype))


def _assert_owner(partition, expected):
    xp.testing.assert_array_equal(partition.owner, xp.asarray(np.array(expected)))


def test_single_domain():
    """With a 1x1x1 grid every orbital belongs to domain 0."""
    coords = _arr([[0, 0, 0], [1, 2, 3], [2, 4, 6], [4, 4, 4]], float)
    partition = partition_orbitals(coords, np.diag([4.0, 4.0, 6.0]), (1, 1, 1))

    assert partition.n_domains == 1
    _assert_owner(partition, [0, 0, 0, 0])
    xp.testing.assert_array_equal(partition.core_indices[0], xp.arange(4))


def test_1d_grid_and_upper_face():
    """Orbitals on the closed upper face are clipped into the last cell."""
    coords = _arr([[x, 0, 0] for x in (0, 1, 2, 3, 4)], float)
    partition = partition_orbitals(coords, np.diag([4.0, 1.0, 1.0]), (2, 1, 1))

    # Fractional x = 0, .25, .5, .75, 1.0 -> cells 0, 0, 1, 1, (2 -> 1).
    _assert_owner(partition, [0, 0, 1, 1, 1])
    xp.testing.assert_array_equal(partition.core_indices[0], _arr([0, 1]))
    xp.testing.assert_array_equal(partition.core_indices[1], _arr([2, 3, 4]))


def test_upper_face_tolerance():
    """Orbitals slightly beyond the upper face are accepted within tol."""
    coords = _arr([[0, 0, 0], [4.0 + 1e-10, 0, 0]], float)
    partition = partition_orbitals(coords, np.diag([4.0, 1.0, 1.0]), (2, 1, 1))
    _assert_owner(partition, [0, 1])


def test_c_order_domain_ids_cube():
    """Points at {0.25, 1.25}^3 land in domains 0..7 in C order."""
    coords = _arr(list(itertools.product((0.25, 1.25), repeat=3)), float)
    partition = partition_orbitals(coords, 2.0 * np.eye(3), (2, 2, 2))

    _assert_owner(partition, np.arange(8))
    for domain_id in range(8):
        xp.testing.assert_array_equal(
            partition.core_indices[domain_id], _arr([domain_id])
        )


def test_uneven_grid_domain_ids_and_grid_index():
    """Cell centers on a (2, 3, 4) grid map to their own C-order domain."""
    partitions = (2, 3, 4)
    centers = [
        (i + 0.5, j + 0.5, k + 0.5)
        for i, j, k in itertools.product(*(range(p) for p in partitions))
    ]
    # Anchor at the origin so that the origin shift is zero. It falls
    # into domain 0 together with the first cell center.
    coords = _arr(centers + [(0.0, 0.0, 0.0)], float)
    partition = partition_orbitals(
        coords, np.diag(np.array(partitions, float)), partitions
    )

    n_domains = int(np.prod(partitions))
    _assert_owner(partition, list(range(n_domains)) + [0])

    xp.testing.assert_array_equal(partition.core_indices[0], _arr([0, n_domains]))
    for domain_id in range(1, n_domains):
        xp.testing.assert_array_equal(
            partition.core_indices[domain_id], _arr([domain_id])
        )

    for domain_id in range(n_domains):
        assert partition.grid_index(domain_id) == tuple(
            int(i) for i in np.unravel_index(domain_id, partitions)
        )
    assert partition.grid_index(0) == (0, 0, 0)
    assert partition.grid_index(n_domains - 1) == (1, 2, 3)
    assert partition.grid_index(1) == (0, 0, 1)  # z runs fastest


def test_empty_domains():
    """Domains without orbitals are empty integer arrays."""
    coords = _arr([[0, 0, 0], [4, 0, 0]], float)
    partition = partition_orbitals(coords, np.diag([4.0, 1.0, 1.0]), (4, 1, 1))

    _assert_owner(partition, [0, 3])
    assert [len(c) for c in partition.core_indices] == [1, 0, 0, 1]
    assert np.issubdtype(partition.core_indices[1].dtype, np.integer)


def test_skewed_lattice_uses_fractional_coordinates():
    """Binning follows the lattice vectors, not the Cartesian axes."""
    lattice = np.array([[1.0, 0.0, 0.0], [1.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
    fractional = np.array(
        [
            [0.0, 0.0, 0.0],  # anchors the origin at (0, 0, 0)
            [0.9, 0.1, 0.2],
            [0.1, 0.9, 0.6],
            [0.6, 0.6, 0.9],
            [1.0, 1.0, 1.0],  # upper corner, clipped
        ]
    )
    coords = _arr(fractional @ lattice, float)
    partition = partition_orbitals(coords, lattice, (2, 2, 2))

    # Cells: (0,0,0)=0, (1,0,0)=4, (0,1,1)=3, (1,1,1)=7, (1,1,1)=7.
    _assert_owner(partition, [0, 4, 3, 7, 7])


def test_periodic_wrapping():
    """Orbitals beyond the cell are wrapped back along periodic axes."""
    coords = _arr([[x, 0, 0] for x in (0, 1, 2, 3, 4, 5, 6.5)], float)
    lattice = np.diag([4.0, 1.0, 1.0])

    partition = partition_orbitals(
        coords, lattice, (4, 1, 1), periodic=(True, False, False)
    )

    # Fractional x mod 1 = 0, .25, .5, .75, 0, .25, .625 (4 wraps to 0).
    _assert_owner(partition, [0, 1, 2, 3, 0, 1, 2])
    xp.testing.assert_array_equal(partition.core_indices[0], _arr([0, 4]))
    assert partition.periodic == (True, False, False)

    # The same input is invalid if the axis is not periodic.
    with pytest.raises(ValueError, match="outside the cell"):
        partition_orbitals(coords, lattice, (4, 1, 1))


def test_periodic_wrapping_negative_fractional_skewed():
    """On a skewed cell the Cartesian minimum can give negative
    fractional coordinates; these must wrap into [0, 1) if periodic."""
    lattice = np.array([[1.0, 0.0, 0.0], [-1.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
    # Fractional (0, 1, 0) -> Cartesian (-1, 1, 0): sets the x minimum.
    fractional = np.array([[0.5, 1.0, 0.0], [0.5, 0.25, 0.0], [0.0, 0.0, 0.0]])
    coords = _arr(fractional @ lattice, float)

    partition = partition_orbitals(
        coords, lattice, (1, 2, 1), periodic=(True, True, True)
    )
    assert partition.owner.min() >= 0
    assert partition.owner.max() < 2


@pytest.mark.parametrize(
    "partitions",
    [(0, 1, 1), (1, -1, 1), (1, 1), (1, 1, 1, 1)],
)
def test_invalid_partitions(partitions):
    coords = _arr([[0, 0, 0], [1, 1, 1]], float)
    with pytest.raises(ValueError):
        partition_orbitals(coords, np.eye(3), partitions)


def test_invalid_periodic_length():
    coords = _arr([[0, 0, 0], [1, 1, 1]], float)
    with pytest.raises(ValueError, match="periodic"):
        partition_orbitals(coords, np.eye(3), (1, 1, 1), periodic=(True, False))


def test_invalid_coordinate_shape():
    with pytest.raises(ValueError, match="orbital_coordinates"):
        partition_orbitals(_arr([[0, 0], [1, 1]], float), np.eye(3), (1, 1, 1))
    with pytest.raises(ValueError, match="orbital_coordinates"):
        partition_orbitals(_arr([0, 1, 2], float), np.eye(3), (1, 1, 1))


def test_invalid_lattice():
    coords = _arr([[0, 0, 0], [1, 1, 1]], float)
    with pytest.raises(ValueError, match="lattice_vectors"):
        partition_orbitals(coords, np.eye(2), (1, 1, 1))

    singular = np.array([[1.0, 0.0, 0.0], [2.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    with pytest.raises(ValueError, match="linearly dependent"):
        partition_orbitals(coords, singular, (1, 1, 1))


def test_orbitals_outside_cell_non_periodic():
    coords = _arr([[0, 0, 0], [5, 0, 0]], float)
    with pytest.raises(ValueError, match="outside the cell along non-periodic axis 0"):
        partition_orbitals(coords, np.diag([4.0, 1.0, 1.0]), (2, 1, 1))


def test_origin_is_minimal_coordinate():
    """The cell is anchored at the minimal orbital coordinates."""
    coords = _arr([[10, -3, 7], [11, -2, 8], [12, -1, 9]], float)
    partition = partition_orbitals(coords, 2.0 * np.eye(3), (2, 2, 2))

    xp.testing.assert_array_equal(partition.origin, _arr([10, -3, 7], float))
    # Offsets from the origin are 0, 1, 2 -> fractional 0, .5, 1 -> cells 0, 1, 1.
    _assert_owner(partition, [0, 7, 7])


def test_partition_balance_core_and_extended():
    """Balanced core and extended cuts equalize counts and pass verification & coarsening."""
    from qtmg.partitioning.coarsening import coarsen_overlap
    from qtmg.partitioning.overlap_addition import add_overlap
    from qtmg.partitioning.verification import verify_partition
    from qtmg.redistribution import balanced_domain_owner

    # Non-uniform orbital positions along x (denser in the middle, sparser at ends).
    t = np.linspace(0.0, 1.0, 400)
    x = 40.0 * (0.5 + 0.5 * np.sign(t - 0.5) * np.abs(2 * t - 1) ** 1.5)
    coords = _arr(np.column_stack([x, np.zeros_like(x), np.zeros_like(x)]), float)
    lattice = np.diag([40.0, 1.0, 1.0])

    p_unif = partition_orbitals(coords, lattice, (4, 1, 1), balance="uniform")
    p_core = partition_orbitals(coords, lattice, (4, 1, 1), balance="core")
    p_ext = partition_orbitals(
        coords, lattice, (4, 1, 1), balance="extended", overlap_distance=4.0
    )

    assert p_core.cuts is not None
    assert p_ext.cuts is not None

    # Core-balanced counts should be nearly equal (100 per domain).
    core_counts = [int(c.size) for c in p_core.core_indices]
    assert max(core_counts) - min(core_counts) <= 2

    # Extended-balanced counts should be much more balanced than uniform.
    ov_unif = add_overlap(p_unif, coords, lattice, overlap_distance=4.0)
    ov_ext = add_overlap(p_ext, coords, lattice, overlap_distance=4.0)
    unif_ext_sizes = [int(idx.size) for idx in ov_unif.indices]
    bal_ext_sizes = [int(idx.size) for idx in ov_ext.indices]
    assert (max(bal_ext_sizes) / min(bal_ext_sizes)) < (
        max(unif_ext_sizes) / min(unif_ext_sizes)
    )
    assert max(bal_ext_sizes) - min(bal_ext_sizes) <= 4

    # Verification and coarsening must succeed cleanly on balanced cuts.
    report = verify_partition(ov_ext, coords, lattice, emit_warnings=False)
    assert report.ok
    coarse = coarsen_overlap(ov_ext, (2, 1, 1), coords, lattice)
    assert coarse.core.cuts is not None
    assert coarse.n_domains == 2

    # Weighted domain_owner reduces max rank load on imbalanced uniform partition.
    owners_w = balanced_domain_owner(ov_unif, n_ranks=2, exponent=1.5)
    assert owners_w.shape == (4,)
    w_dom = np.array(unif_ext_sizes, dtype=float) ** 1.5
    max_w = max(w_dom[owners_w == r].sum() for r in range(2))
    max_c = max(w_dom[:2].sum(), w_dom[2:].sum())
    assert max_w <= max_c + 1e-12
