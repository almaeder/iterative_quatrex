# Copyright (c) 2024-2026 ETH Zurich and the authors of the qtmg package.

"""Partition orbitals into a 3D grid of core domains.

The device is the parallelepiped spanned by the lattice vectors (as in an
extended xyz file), anchored at the minimal orbital coordinates. It is
divided into ``px * py * pz`` equally sized cells in *fractional*
coordinates, so skewed cells work the same way as orthorhombic ones.

"""

from dataclasses import dataclass

import numpy as np

from qttools import NDArray, xp


@dataclass(frozen=True)
class Partition:
    """Core partitioning of the orbitals.

    Attributes
    ----------
    partitions : tuple[int, int, int]
        Number of domains along each lattice vector.
    origin : NDArray
        Corner of the partitioned cell (minimal orbital coordinates).
    owner : NDArray
        Flat domain id of every orbital.
    core_indices : list[NDArray]
        ``core_indices[k]`` holds the (sorted) global orbital indices of
        domain k.

    """

    partitions: tuple
    origin: NDArray
    owner: NDArray
    core_indices: list

    @property
    def n_domains(self) -> int:
        return len(self.core_indices)

    def grid_index(self, domain_id: int) -> tuple:
        """The (ix, iy, iz) position of a domain in the grid."""
        return tuple(int(i) for i in np.unravel_index(domain_id, self.partitions))


def partition_orbitals(
    orbital_coordinates: NDArray,
    lattice_vectors: NDArray,
    partitions: tuple[int, int, int],
    tol: float = 1e-9,
) -> Partition:
    """Assign every orbital to one box of a regular 3D grid.

    Parameters
    ----------
    orbital_coordinates : NDArray
        Cartesian orbital positions with shape: (n_orbitals, 3)
    lattice_vectors : NDArray
        Lattice vectors (shape: (3, 3)) of the device cell, one per row.
    partitions : tuple[int, int, int]
        Number of domains along each lattice vector.
    tol : float, optional
        Tolerance (in fractional coordinates) for orbitals lying on the
        cell faces.

    Returns
    -------
    Partition

    """
    partitions = tuple(int(p) for p in partitions)
    if len(partitions) != 3 or min(partitions) < 1:
        raise ValueError("partitions must be 3 positive integers.")

    coords = xp.asarray(orbital_coordinates)
    if coords.ndim != 2 or coords.shape[1] != 3:
        raise ValueError("orbital_coordinates must have shape (n_orbitals, 3).")

    lattice = np.asarray(lattice_vectors)
    if lattice.shape != (3, 3):
        raise ValueError("lattice_vectors must have shape (3, 3).")
    if abs(np.linalg.det(lattice)) < 1e-12:
        raise ValueError("lattice_vectors are linearly dependent.")

    # The cell starts at the minimal coordinates (arbitrary global shift).
    origin = coords.min(axis=0)

    # Cartesian -> fractional: coords - origin = fractional @ lattice.
    fractional = (coords - origin) @ xp.asarray(np.linalg.inv(lattice))
    if fractional.min() < -tol or fractional.max() > 1 + tol:
        raise ValueError("Orbitals lie outside the cell spanned by lattice_vectors.")

    # Cell index along each lattice vector. The clip only affects
    # orbitals on the closed upper faces (fractional coordinate of 1).
    grid = xp.asarray(partitions)
    cell = xp.floor(fractional * grid).astype(xp.int64)
    cell = xp.clip(cell, 0, grid - 1)

    # Flat C-order domain id.
    owner = (cell[:, 0] * partitions[1] + cell[:, 1]) * partitions[2] + cell[:, 2]

    # Group orbital indices by domain.
    n_domains = int(np.prod(partitions))
    order = xp.argsort(owner, kind="stable")
    counts = xp.bincount(owner, minlength=n_domains)
    boundaries = xp.cumsum(counts)[:-1]
    core_indices = xp.split(order, [int(b) for b in boundaries])

    return Partition(partitions, origin, owner, core_indices)
