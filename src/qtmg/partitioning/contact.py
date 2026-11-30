# Copyright (c) 2024-2026 ETH Zurich and the authors of the qtmg package.

"""Contact blocks (open-boundary regions) of the device.

A contact is a parallelepiped in space. The orbitals inside it are located
once and stored as global index lists. These live in the index space of
the matrix, so they are independent of the partitioning.

"""

import itertools
from dataclasses import dataclass
from typing import Sequence

import numpy as np

from qtmg.partitioning.overlap_addition import OverlappingPartition
from qttools import NDArray, xp
from qttools.profiling import Profiler

profiler = Profiler()


@dataclass(frozen=True, eq=False)
class Contact:
    """Parallelepiped ``origin + f0*v0 + f1*v1 + f2*v2`` with ``f_k`` in [0, 1].

    Attributes
    ----------
    origin : np.ndarray
        Corner of the contact, shape: (3,)
    vectors : np.ndarray
        Edge vectors of the contact (shape: (3, 3)), one per row.
    name : str
        Optional name used in messages.

    """

    origin: np.ndarray
    vectors: np.ndarray
    name: str = ""

    def __post_init__(self) -> None:
        origin = np.asarray(self.origin, dtype=float)
        vectors = np.asarray(self.vectors, dtype=float)
        if origin.shape != (3,):
            raise ValueError("origin must have shape (3,).")
        if vectors.shape != (3, 3):
            raise ValueError("vectors must have shape (3, 3).")
        if abs(np.linalg.det(vectors)) < 1e-12:
            raise ValueError("vectors are linearly dependent (zero volume).")
        object.__setattr__(self, "origin", origin)
        object.__setattr__(self, "vectors", vectors)

    @classmethod
    def from_box(cls, lower: NDArray, upper: NDArray, name: str = "") -> "Contact":
        """Creates an axis-aligned contact.

        Parameters
        ----------
        lower : NDArray
            Lower corner of the box, shape: (3,)
        upper : NDArray
            Upper corner of the box, shape: (3,)
        name : str, optional
            Name used in messages.

        Returns
        -------
        Contact

        """
        lower = np.asarray(lower, dtype=float)
        upper = np.asarray(upper, dtype=float)
        if lower.shape != (3,) or upper.shape != (3,) or np.any(upper <= lower):
            raise ValueError("Need lower < upper with shape (3,) each.")
        return cls(lower, np.diag(upper - lower), name)

    def corners(self) -> np.ndarray:
        """The 8 corners of the contact, shape: (8, 3)."""
        fractional = np.array(list(itertools.product((0, 1), repeat=3)), dtype=float)
        return self.origin + fractional @ self.vectors

    def contains(self, orbital_coordinates: NDArray, tol: float = 1e-6) -> NDArray:
        """Finds the orbitals inside the contact.

        Parameters
        ----------
        orbital_coordinates : NDArray
            Cartesian orbital positions with shape: (n_orbitals, 3)
        tol : float, optional
            Tolerance in Å. Orbitals on the faces of the contact count as
            inside.

        Returns
        -------
        NDArray
            Boolean mask of the orbitals inside, shape: (n_orbitals,)

        """
        inverse = np.linalg.inv(self.vectors)
        # Å -> fractional units: the face distance along vector k is
        # 1 / norm(inverse[:, k]).
        fractional_tol = xp.asarray(tol * np.linalg.norm(inverse, axis=0))

        coords = xp.asarray(orbital_coordinates)
        fractional = (coords - xp.asarray(self.origin)) @ xp.asarray(inverse)
        inside = (fractional >= -fractional_tol) & (fractional <= 1 + fractional_tol)
        return xp.all(inside, axis=1)


@dataclass(frozen=True)
class ContactOrbitals:
    """The orbitals of the contacts of a device.

    Attributes
    ----------
    contacts : list[Contact]
        The contact definitions.
    indices : list[NDArray]
        ``indices[c]`` holds the global orbital indices inside contact c.
    contact_id : NDArray
        Contact of every orbital, shape: (n_orbitals,). It is -1 for
        orbitals outside all contacts, and the first matching contact for
        orbitals in several contacts.

    """

    contacts: list
    indices: list
    contact_id: NDArray

    @property
    def n_contacts(self) -> int:
        return len(self.contacts)


@profiler.profile(label="Partitioning: find_contact_orbitals", level="default")
def find_contact_orbitals(
    orbital_coordinates: NDArray,
    contacts: Sequence[Contact],
    tol: float = 1e-6,
) -> ContactOrbitals:
    """Locates the orbitals of every contact.

    Parameters
    ----------
    orbital_coordinates : NDArray
        Cartesian orbital positions with shape: (n_orbitals, 3). The
        contacts are compared with these coordinates as given, without
        periodic wrapping.
    contacts : Sequence[Contact]
        The contact definitions.
    tol : float, optional
        Tolerance in Å for orbitals on the faces of a contact.

    Returns
    -------
    ContactOrbitals

    """
    coords = xp.asarray(orbital_coordinates)
    contact_id = xp.full(coords.shape[0], -1, dtype=xp.int32)

    indices = []
    for c, contact in enumerate(contacts):
        inside = xp.flatnonzero(contact.contains(coords, tol))
        indices.append(inside)
        contact_id[inside[contact_id[inside] < 0]] = c

    return ContactOrbitals(list(contacts), indices, contact_id)


def contact_mask(
    contact_orbitals: ContactOrbitals,
    overlapping_partition: OverlappingPartition,
    domain_id: int,
) -> NDArray:
    """Marks the contact orbitals of an extended domain.

    Parameters
    ----------
    contact_orbitals : ContactOrbitals
        The contact orbitals of the device.
    overlapping_partition : OverlappingPartition
        The partition with overlap.
    domain_id : int
        The domain to mark.

    Returns
    -------
    NDArray
        Boolean mask aligned with ``overlapping_partition.indices[domain_id]``.

    """
    return contact_orbitals.contact_id[overlapping_partition.indices[domain_id]] >= 0
