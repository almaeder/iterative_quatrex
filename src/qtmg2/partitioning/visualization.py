# Copyright (c) 2024-2026 ETH Zurich and the authors of the qtmg package.

"""Visualization of the orbital partitioning."""

import itertools

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import LineCollection
from matplotlib.lines import Line2D

from qtmg2.partitioning.core_partitioner import Partition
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

    """
    grid = np.array(partition.partitions)
    grid_index = np.array(partition.grid_index(domain_id))
    fractional = (grid_index + _CORNERS) / grid
    corners = get_host(partition.origin) + fractional @ lattice_vectors
    return np.array([[corners[i], corners[j]] for i, j in _EDGES])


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
