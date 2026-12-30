# Copyright (c) 2024-2026 ETH Zurich and the authors of the qtmg package.

"""Visualization of the orbital partitioning."""

import itertools

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import LineCollection, PolyCollection
from matplotlib.lines import Line2D

from qtmg.partitioning.core_partitioner import Partition
from qtmg.partitioning.overlap_addition import OverlappingPartition
from qttools import NDArray
from qttools.utils.gpu_utils import get_host

# Corners of the unit cube and the 12 edges connecting them.
_CORNERS = np.array(list(itertools.product((0, 1), repeat=3)))
_EDGES = [
    (i, j)
    for i in range(8)
    for j in range(i + 1, 8)
    if np.sum(_CORNERS[i] != _CORNERS[j]) == 1
]


def _domain_corners(
    partition: Partition,
    lattice_vectors: np.ndarray,
    domain_id: int,
) -> np.ndarray:
    """Corners of one domain's parallelepiped, shape: (8, 3).

    Parameters
    ----------
    partition : Partition
        The partition to plot.
    lattice_vectors : np.ndarray
        Lattice vectors (shape: (3, 3)) of the device cell, one per row.
    domain_id : int
        The domain to plot.

    Returns
    -------
    np.ndarray
        The 8 corners of the domain.

    """
    grid_index = partition.grid_index(domain_id)
    if partition.cuts is not None:
        fractional = np.column_stack(
            [
                partition.cuts[axis][grid_index[axis] + _CORNERS[:, axis]]
                for axis in range(3)
            ]
        )
    else:
        grid = np.array(partition.partitions)
        fractional = (np.array(grid_index) + _CORNERS) / grid
    return get_host(partition.origin) + fractional @ lattice_vectors


def _domain_edges(
    partition: Partition,
    lattice_vectors: np.ndarray,
    domain_id: int,
) -> np.ndarray:
    """Edges of one domain's parallelepiped, shape: (12, 2, 3).

    Parameters
    ----------
    partition : Partition
        The partition to plot.
    lattice_vectors : np.ndarray
        Lattice vectors (shape: (3, 3)) of the device cell, one per row.
    domain_id : int
        The domain to plot.

    Returns
    -------
    np.ndarray
        The 12 edges of the domain, given by their start and end point.

    """
    corners = _domain_corners(partition, lattice_vectors, domain_id)
    return np.array([[corners[i], corners[j]] for i, j in _EDGES])


def _convex_hull(points: np.ndarray) -> np.ndarray:
    """Convex hull of 2D points (monotone chain), counter-clockwise.

    The projection of a parallelepiped onto a plane is the convex hull
    of the projected corners.

    Parameters
    ----------
    points : np.ndarray
        The points, shape: (n_points, 2)

    Returns
    -------
    np.ndarray
        The hull vertices, shape: (n_vertices, 2)

    """
    pts = sorted(set(map(tuple, np.round(points, 12))))
    if len(pts) <= 2:
        return np.array(pts)

    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    lower, upper = [], []
    for p in pts:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], p) <= 0:
            lower.pop()
        lower.append(p)
    for p in reversed(pts):
        while len(upper) >= 2 and cross(upper[-2], upper[-1], p) <= 0:
            upper.pop()
        upper.append(p)
    return np.array(lower[:-1] + upper[:-1])


def plot_partition(
    orbital_coordinates: NDArray,
    lattice_vectors: NDArray,
    partition: Partition,
    path: str | None = None,
    max_points: int = 100_000,
) -> plt.Figure:
    """Plot the core partitioning in the xy, xz and yz projections.

    Orbitals are colored by the domain that owns them and the boundaries
    of every domain are drawn as thin black lines.

    Parameters
    ----------
    orbital_coordinates : NDArray
        Cartesian orbital positions with shape: (n_orbitals, 3)
    lattice_vectors : NDArray
        Lattice vectors (shape: (3, 3)) of the device cell, one per row.
    partition : Partition
        The partition to plot.
    path : str, optional
        If given, the figure is saved to this file.
    max_points : int, optional
        Only every n-th orbital is drawn if there are more than this.

    Returns
    -------
    plt.Figure

    """
    coords = get_host(orbital_coordinates)
    owner = get_host(partition.owner)
    lattice = np.asarray(lattice_vectors)

    # Subsample for dense devices.
    step = max(1, int(np.ceil(len(coords) / max_points)))
    coords, owner = coords[::step], owner[::step]

    cmap = plt.get_cmap("tab10" if partition.n_domains <= 10 else "tab20")
    edges = np.concatenate(
        [_domain_edges(partition, lattice, k) for k in range(partition.n_domains)]
    )

    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    for ax, (a, b) in zip(axes, [(0, 1), (0, 2), (1, 2)]):
        ax.scatter(coords[:, a], coords[:, b], c=cmap(owner % cmap.N), s=8)
        ax.add_collection(
            LineCollection(edges[:, :, [a, b]], colors="k", linewidths=0.8)
        )
        ax.set_xlabel("xyz"[a] + " (Å)")
        ax.set_ylabel("xyz"[b] + " (Å)")
        ax.set_aspect("equal", adjustable="datalim")
        ax.autoscale_view()

    # A legend with the domain sizes is only readable for few domains.
    if partition.n_domains <= 20:
        handles = [
            Line2D(
                [],
                [],
                marker="o",
                ls="",
                color=cmap(k % cmap.N),
                label=f"{k} {partition.grid_index(k)}: {len(idx)} orbitals",
            )
            for k, idx in enumerate(partition.core_indices)
        ]
        fig.legend(handles=handles, loc="lower center", ncol=min(len(handles), 5))

    fig.suptitle(f"Core partition {partition.partitions}")
    fig.tight_layout(rect=(0, 0.1 if partition.n_domains <= 20 else 0, 1, 0.97))

    if path is not None:
        fig.savefig(path, dpi=150)
    return fig


def plot_overlapping_partition(
    orbital_coordinates: NDArray,
    lattice_vectors: NDArray,
    overlapping_partition: OverlappingPartition,
    quantity: str = "distance",
    domains: list[int] | None = None,
    path: str | None = None,
    max_points: int = 100_000,
) -> plt.Figure:
    """Plot the extended domains in the xy, xz and yz projections.

    Every domain gets one row of three projections. The orbitals of the
    extended domain are colored by the chosen quantity, all other
    orbitals are drawn in gray. The core box of the domain is drawn as
    thin black lines, including its periodic images along periodic axes.

    Parameters
    ----------
    orbital_coordinates : NDArray
        Cartesian orbital positions with shape: (n_orbitals, 3)
    lattice_vectors : NDArray
        Lattice vectors (shape: (3, 3)) of the device cell, one per row.
    overlapping_partition : OverlappingPartition
        The partition with overlap to plot.
    quantity : str, optional
        What to color the orbitals by: "distance" (to the core, in Å) or
        "weight" (of the partition of unity).
    domains : list[int], optional
        The domains to plot. By default, all domains are plotted.
    path : str, optional
        If given, the figure is saved to this file.
    max_points : int, optional
        Only every n-th orbital is drawn if there are more than this.

    Returns
    -------
    plt.Figure

    """
    if quantity not in ("distance", "weight"):
        raise ValueError("quantity must be 'distance' or 'weight'.")

    partition = overlapping_partition.core
    coords = get_host(orbital_coordinates)
    lattice = np.asarray(lattice_vectors)
    if domains is None:
        domains = list(range(partition.n_domains))

    if quantity == "distance":
        label, all_values = "distance to core (Å)", overlapping_partition.distances
        vmax = max(float(get_host(all_values[k]).max()) for k in domains) or 1.0
    else:
        label, all_values = "weight (partition of unity)", overlapping_partition.weights
        vmax = 1.0

    # Subsample for dense devices.
    step = max(1, int(np.ceil(len(coords) / max_points)))

    fig, axes = plt.subplots(
        len(domains),
        3,
        figsize=(16, 3.5 * len(domains) + 1),
        layout="constrained",
        squeeze=False,
    )
    for row_axes, domain_id in zip(axes, domains):
        indices = get_host(overlapping_partition.indices[domain_id])
        values = get_host(all_values[domain_id])[::step]

        is_other = np.ones(len(coords), dtype=bool)
        is_other[indices] = False
        other = coords[is_other][::step]
        extended = coords[indices][::step]

        # Core box and its periodic images.
        shifts = itertools.product(
            *[(-1, 0, 1) if periodic else (0,) for periodic in partition.periodic]
        )
        core_corners = _domain_corners(partition, lattice, domain_id)
        boxes = [core_corners + np.array(shift) @ lattice for shift in shifts]
        edges = np.array([[box[i], box[j]] for box in boxes for i, j in _EDGES])

        for ax, (a, b) in zip(row_axes, [(0, 1), (0, 2), (1, 2)]):
            # Light background for the core box (behind the orbitals).
            ax.add_collection(
                PolyCollection(
                    [_convex_hull(box[:, [a, b]]) for box in boxes],
                    facecolors="tab:red",
                    alpha=0.1,
                    edgecolors="none",
                    zorder=0,
                ),
                autolim=False,
            )
            ax.scatter(other[:, a], other[:, b], color="0.85", s=4)
            scatter = ax.scatter(
                extended[:, a], extended[:, b], c=values, s=8, vmin=0.0, vmax=vmax
            )
            ax.add_collection(
                LineCollection(edges[:, :, [a, b]], colors="k", linewidths=0.8),
                autolim=False,
            )
            ax.set_xlabel("xyz"[a] + " (Å)")
            ax.set_ylabel("xyz"[b] + " (Å)")
            ax.set_aspect("equal", adjustable="datalim")
            ax.autoscale_view()

        n_core = overlapping_partition.n_core(domain_id)
        row_axes[1].set_title(
            f"Domain {domain_id} {partition.grid_index(domain_id)}: "
            f"{n_core} core + {len(indices) - n_core} overlap orbitals"
        )

    fig.colorbar(scatter, ax=axes, shrink=0.6, label=label)
    fig.suptitle(f"Overlapping partition {partition.partitions}")

    if path is not None:
        fig.savefig(path, dpi=150)
    return fig
