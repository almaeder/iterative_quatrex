# Copyright (c) 2024-2026 ETH Zurich and the authors of the qtmg package.

"""Synthetic unit tests for the partition visualization step."""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pytest
from matplotlib.collections import LineCollection, PathCollection, PolyCollection

from qtmg2.partitioning.core_partitioner import partition_orbitals
from qtmg2.partitioning.overlap_addition import add_overlap
from qtmg2.partitioning.visualization import (
    _convex_hull,
    _domain_corners,
    _domain_edges,
    plot_overlapping_partition,
    plot_partition,
)
from qttools import sparse, xp


@pytest.fixture(autouse=True)
def _close_figures():
    """Close all matplotlib figures after each test."""
    yield
    plt.close("all")


def _chain_setup(
    n: int = 8,
    partitions: tuple[int, int, int] = (2, 1, 1),
    periodic: bool = False,
    overlap_hops: int = 1,
):
    """1D chain of `n` orbitals at x = 0..n-1 with nearest-neighbor graph."""
    coords = xp.zeros((n, 3), dtype=float)
    coords[:, 0] = xp.arange(n, dtype=float)
    lattice = np.diag([float(n), 2.0, 3.0])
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
    op = add_overlap(partition, coords, lattice, overlap_hops=overlap_hops, graph=graph)
    return coords, lattice, partition, op


def _collections(ax, cls):
    return [c for c in ax.collections if isinstance(c, cls)]


def test_domain_corners_and_edges():
    """Domain corners and edges match the parallelepiped geometry."""
    # Skewed lattice with non-zero origin.
    lattice = np.array([[2.0, 0.0, 0.0], [1.0, 2.0, 0.0], [0.0, 0.0, 4.0]])
    coords = xp.asarray([[1.0, 2.0, 3.0], [3.0, 4.0, 7.0]])
    partition = partition_orbitals(coords, lattice, (2, 1, 1))

    # Domain 1 spans fractional [0.5, 1.0] x [0, 1] x [0, 1] from origin (1, 2, 3).
    corners = _domain_corners(partition, lattice, 1)
    assert corners.shape == (8, 3)

    expected_min = np.array([1.0, 2.0, 3.0]) + 0.5 * lattice[0]
    expected_max = np.array([1.0, 2.0, 3.0]) + lattice[0] + lattice[1] + lattice[2]
    np.testing.assert_allclose(corners[0], expected_min)
    np.testing.assert_allclose(corners[-1], expected_max)

    edges = _domain_edges(partition, lattice, 1)
    assert edges.shape == (12, 2, 3)
    lengths = np.linalg.norm(edges[:, 1] - edges[:, 0], axis=1)
    # 4 edges of length 1.0 (half of v0), 4 of sqrt(5) (v1), 4 of 4.0 (v2).
    assert sorted(np.round(lengths, 6)) == pytest.approx(
        [1.0] * 4 + [np.sqrt(5.0)] * 4 + [4.0] * 4
    )


def test_convex_hull():
    """2D convex hull returns counter-clockwise outer vertices and handles <= 2 points."""
    pts = np.array(
        [[0.0, 0.0], [2.0, 0.0], [2.0, 1.0], [0.0, 1.0], [1.0, 0.5], [1.0, 0.0]]
    )
    hull = _convex_hull(pts)
    np.testing.assert_allclose(
        hull, np.array([[0.0, 0.0], [2.0, 0.0], [2.0, 1.0], [0.0, 1.0]])
    )

    # Degenerate inputs (1 or 2 unique points).
    assert _convex_hull(np.array([[1.0, 2.0], [1.0, 2.0]])).shape == (1, 2)
    assert _convex_hull(np.array([[0.0, 0.0], [1.0, 1.0]])).shape == (2, 2)


def test_plot_partition_basic_and_save(tmp_path):
    """plot_partition draws 3 projections, domain edges, legend, and saves to file."""
    coords, lattice, partition, _ = _chain_setup(n=8, partitions=(2, 1, 1))
    out = tmp_path / "partition.png"

    fig = plot_partition(coords, lattice, partition, path=str(out))

    assert len(fig.axes) == 3
    for ax, (xlabel, ylabel) in zip(
        fig.axes, [("x (Å)", "y (Å)"), ("x (Å)", "z (Å)"), ("y (Å)", "z (Å)")]
    ):
        assert ax.get_xlabel() == xlabel
        assert ax.get_ylabel() == ylabel
        scatters = _collections(ax, PathCollection)
        lines = _collections(ax, LineCollection)
        assert len(scatters) == 1
        assert len(lines) == 1
        assert len(scatters[0].get_offsets()) == 8
        assert len(lines[0].get_segments()) == 12 * partition.n_domains

    assert len(fig.legends) == 1
    assert len(fig.legends[0].get_texts()) == partition.n_domains
    assert out.exists() and out.stat().st_size > 0


def test_plot_partition_many_domains_omits_legend():
    """When n_domains > 20, the legend is omitted and tab20 is used."""
    coords = xp.asarray([[0.0, 0.0, 0.0], [3.0, 3.0, 3.0]])
    lattice = np.diag([3.0, 3.0, 3.0])
    partition = partition_orbitals(coords, lattice, (3, 3, 3))

    fig = plot_partition(coords, lattice, partition)

    assert len(fig.axes) == 3
    assert fig.legends == []


def test_plot_partition_subsampling():
    """Orbitals are subsampled when exceeding max_points."""
    coords, lattice, partition, _ = _chain_setup(n=20, partitions=(2, 1, 1))
    fig = plot_partition(coords, lattice, partition, max_points=5)

    for ax in fig.axes:
        scatters = _collections(ax, PathCollection)
        assert len(scatters[0].get_offsets()) == 5


@pytest.mark.parametrize(
    ("quantity", "expected_label"),
    [
        ("distance", "distance to core (Å)"),
        ("weight", "weight (partition of unity)"),
    ],
)
def test_plot_overlapping_partition_distance_and_weight(
    tmp_path, quantity: str, expected_label: str
):
    """plot_overlapping_partition supports distance/weight coloring and saving."""
    coords, lattice, _, op = _chain_setup(n=8, partitions=(2, 1, 1), overlap_hops=1)
    out = tmp_path / f"overlap_{quantity}.png"

    fig = plot_overlapping_partition(
        coords, lattice, op, quantity=quantity, path=str(out)
    )

    # 2 domains * 3 projections + 1 colorbar axis.
    assert len(fig.axes) == 2 * 3 + 1
    assert fig.axes[-1].get_ylabel() == expected_label
    assert "Domain 0 (0, 0, 0): 4 core + 1 overlap orbitals" == fig.axes[1].get_title()
    assert "Domain 1 (1, 0, 0): 4 core + 1 overlap orbitals" == fig.axes[4].get_title()
    assert out.exists() and out.stat().st_size > 0


def test_plot_overlapping_partition_zero_distance():
    """Zero overlap distances fall back to vmax=1.0 cleanly."""
    coords, lattice, _, op = _chain_setup(n=6, partitions=(2, 1, 1), overlap_hops=0)
    fig = plot_overlapping_partition(coords, lattice, op, quantity="distance")

    assert len(fig.axes) == 2 * 3 + 1


def test_plot_overlapping_partition_domains_subset_and_subsampling():
    """`domains` filters plotted rows and `max_points` subsamples orbitals."""
    coords, lattice, _, op = _chain_setup(n=8, partitions=(2, 1, 1), overlap_hops=1)
    fig = plot_overlapping_partition(coords, lattice, op, domains=[1], max_points=4)

    # 1 domain * 3 projections + 1 colorbar axis.
    assert len(fig.axes) == 4
    assert "Domain 1 (1, 0, 0)" in fig.axes[1].get_title()

    # Step = ceil(8 / 4) = 2: 3 'other' -> 2 points, 5 'extended' -> 3 points.
    scatters = _collections(fig.axes[0], PathCollection)
    assert len(scatters) == 2
    assert len(scatters[0].get_offsets()) == 2
    assert len(scatters[1].get_offsets()) == 3


def test_plot_overlapping_partition_periodic_images():
    """Periodic axes draw 3 periodic box images and edges per periodic axis."""
    coords, lattice, _, op = _chain_setup(
        n=8, partitions=(2, 1, 1), periodic=True, overlap_hops=1
    )
    fig = plot_overlapping_partition(coords, lattice, op, domains=[0])

    for ax in fig.axes[:3]:
        polys = _collections(ax, PolyCollection)
        lines = _collections(ax, LineCollection)
        assert len(polys) == 1
        assert len(lines) == 1
        assert len(polys[0].get_paths()) == 3
        assert len(lines[0].get_segments()) == 3 * 12


def test_plot_overlapping_partition_invalid_quantity():
    """Unknown quantity raises ValueError."""
    coords, lattice, _, op = _chain_setup(n=4, partitions=(2, 1, 1))
    with pytest.raises(ValueError, match="quantity"):
        plot_overlapping_partition(coords, lattice, op, quantity="invalid")
