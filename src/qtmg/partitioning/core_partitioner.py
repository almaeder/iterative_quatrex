# Copyright (c) 2024-2026 ETH Zurich and the authors of the qtmg package.

"""Partition orbitals into a 3D grid of core domains.

The device is the parallelepiped spanned by the lattice vectors (as in an
extended xyz file), anchored at the minimal orbital coordinates. It is
divided into ``px * py * pz`` equally sized cells in *fractional*
coordinates, so skewed cells work the same way as orthorhombic ones.

On periodic axes, orbitals are wrapped back into the cell.

"""

from dataclasses import dataclass

import numpy as np

from qttools import NDArray, xp
from qttools.profiling import Profiler
from qttools.utils.gpu_utils import get_host

profiler = Profiler()

_BALANCE_MODES = ("uniform", "core", "extended")


@dataclass(frozen=True)
class Partition:
    """Core partitioning of the orbitals.

    Attributes
    ----------
    partitions : tuple[int, int, int]
        Number of domains along each lattice vector.
    periodic : tuple[bool, bool, bool]
        Whether the device is periodic along each lattice vector.
    origin : NDArray
        Corner of the partitioned cell (minimal orbital coordinates).
    owner : NDArray
        Flat domain id of every orbital.
    core_indices : list[NDArray]
        ``core_indices[k]`` holds the (sorted) global orbital indices of
        domain k.
    cuts : tuple[np.ndarray, np.ndarray, np.ndarray] or None, optional
        Optional per-axis fractional cell boundaries. When ``None``
        (default), uniform boundaries ``[0, 1/p, ..., 1]`` are used.
        When provided, ``cuts[axis]`` is a sorted 1D host float64 array
        of length ``partitions[axis] + 1`` starting at ``0.0`` and ending
        at ``1.0``.

    """

    partitions: tuple
    periodic: tuple
    origin: NDArray
    owner: NDArray
    core_indices: list
    cuts: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None

    @property
    def n_domains(self) -> int:
        return len(self.core_indices)

    def grid_index(self, domain_id: int) -> tuple:
        """The (ix, iy, iz) position of a domain in the grid."""
        return tuple(int(i) for i in np.unravel_index(domain_id, self.partitions))

    def cell_bounds(
        self, grid_index: tuple[int, int, int]
    ) -> tuple[tuple[float, float], ...]:
        """Returns fractional ``((lo_a, hi_a), (lo_b, hi_b), (lo_c, hi_c))`` bounds."""
        if self.cuts is not None:
            return tuple(
                (
                    float(self.cuts[axis][grid_index[axis]]),
                    float(self.cuts[axis][grid_index[axis] + 1]),
                )
                for axis in range(3)
            )
        return tuple(
            (
                grid_index[axis] / self.partitions[axis],
                (grid_index[axis] + 1) / self.partitions[axis],
            )
            for axis in range(3)
        )


def fractional_coordinates(
    orbital_coordinates: NDArray,
    lattice_vectors: NDArray,
    origin: NDArray,
    periodic: tuple[bool, bool, bool],
) -> NDArray:
    """Converts Cartesian coordinates to fractional cell coordinates.

    Along periodic axes, the coordinates are wrapped into [0, 1).

    Parameters
    ----------
    orbital_coordinates : NDArray
        Cartesian orbital positions with shape: (n_orbitals, 3)
    lattice_vectors : NDArray
        Lattice vectors (shape: (3, 3)) of the device cell, one per row.
    origin : NDArray
        Corner of the cell, shape: (3,)
    periodic : tuple[bool, bool, bool]
        Whether the device is periodic along each lattice vector.

    Returns
    -------
    NDArray
        Fractional coordinates with shape: (n_orbitals, 3)

    """
    inverse = np.linalg.inv(np.asarray(lattice_vectors))
    # Cartesian -> fractional: coords - origin = fractional @ lattice.
    fractional = (orbital_coordinates - origin) @ xp.asarray(inverse)

    for axis in range(3):
        if periodic[axis]:
            wrapped = fractional[:, axis] % 1.0
            # Tiny negative values wrap to exactly 1 because of round-off.
            fractional[:, axis] = xp.where(wrapped >= 1.0, 0.0, wrapped)
    return fractional


def _compute_core_cuts(f_sorted: np.ndarray, n_parts: int) -> np.ndarray:
    """Computes 1D quantile cut points in ``[0, 1]`` equalizing core orbital counts."""
    if n_parts <= 1 or f_sorted.size == 0:
        return np.linspace(0.0, 1.0, n_parts + 1, dtype=np.float64)
    probs = np.linspace(0.0, 1.0, n_parts + 1, dtype=np.float64)
    cuts = np.quantile(f_sorted, probs).astype(np.float64)
    cuts[0] = 0.0
    cuts[-1] = 1.0
    if not np.all(np.diff(cuts) > 0.0):
        # Degenerate duplicate coordinates: fall back to uniform spacing.
        return np.linspace(0.0, 1.0, n_parts + 1, dtype=np.float64)
    return cuts


def _compute_extended_cuts(
    f_sorted: np.ndarray, n_parts: int, delta: float
) -> np.ndarray:
    """Computes 1D cut points in ``[0, 1]`` equalizing extended (core + overlap) counts.

    Solves for ``0 = c_0 < c_1 < ... < c_{p-1} < c_p = 1`` via scalar
    bisection on the target extended orbital fraction ``tau`` so that
    every non-periodic slice ``[max(0, c_k - delta), min(1, c_{k+1} + delta)]``
    contains the same number of orbitals. Falls back to quantile core cuts
    if ``delta`` is too large to admit strictly increasing cuts.
    """
    n_orb = f_sorted.size
    if n_parts <= 1 or n_orb == 0 or delta <= 0.0:
        return _compute_core_cuts(f_sorted, n_parts)

    def _eval_cuts(tau: float) -> tuple[np.ndarray, float, bool]:
        cuts = np.empty(n_parts + 1, dtype=np.float64)
        cuts[0] = 0.0
        cuts[-1] = 1.0
        # Cell 0: extended interval [0, c_1 + delta] has fraction tau.
        c_prev = float(np.quantile(f_sorted, min(1.0, max(0.0, tau)))) - delta
        cuts[1] = c_prev
        overshot = False
        for k in range(1, n_parts - 1):
            lo_frac = (
                float(np.searchsorted(f_sorted, c_prev - delta, side="left")) / n_orb
            )
            hi_frac = lo_frac + tau
            if hi_frac >= 1.0:
                overshot = True
                cuts[k + 1 :] = 1.0
                return cuts, -1.0, True
            c_next = float(np.quantile(f_sorted, hi_frac)) - delta
            cuts[k + 1] = c_next
            c_prev = c_next
        last_lo = (
            float(np.searchsorted(f_sorted, cuts[-2] - delta, side="left")) / n_orb
        )
        last_frac = 1.0 - last_lo
        return cuts, last_frac - tau, overshot

    lo_tau = 1.0 / n_parts
    hi_tau = 1.0
    best_cuts = _compute_core_cuts(f_sorted, n_parts)
    for _ in range(36):
        mid = 0.5 * (lo_tau + hi_tau)
        cuts, residual, overshot = _eval_cuts(mid)
        if overshot or residual < 0.0:
            hi_tau = mid
        else:
            lo_tau = mid
            best_cuts = cuts

    if not np.all(np.diff(best_cuts) > 1e-12):
        return _compute_core_cuts(f_sorted, n_parts)
    return best_cuts


@profiler.profile(label="Partitioning: partition_orbitals", level="default")
def partition_orbitals(
    orbital_coordinates: NDArray,
    lattice_vectors: NDArray,
    partitions: tuple[int, int, int],
    periodic: tuple[bool, bool, bool] = (False, False, False),
    tol: float = 1e-9,
    *,
    balance: str = "uniform",
    overlap_distance: float | None = None,
) -> Partition:
    """Assign every orbital to one box of a 3D rectilinear grid.

    Parameters
    ----------
    orbital_coordinates : NDArray
        Cartesian orbital positions with shape: (n_orbitals, 3)
    lattice_vectors : NDArray
        Lattice vectors (shape: (3, 3)) of the device cell, one per row.
    partitions : tuple[int, int, int]
        Number of domains along each lattice vector.
    periodic : tuple[bool, bool, bool], optional
        Whether the device is periodic along each lattice vector. The
        orbitals are wrapped into the cell along periodic axes.
    tol : float, optional
        Tolerance (in fractional coordinates) for orbitals lying on the
        faces of the cell along non-periodic axes.
    balance : str, optional
        Axis cut-point strategy:

        - ``"uniform"`` (default): equal-width fractional boxes.
        - ``"core"``: quantile cuts equalizing core orbital counts along
          each split axis.
        - ``"extended"``: overlap-aware cuts equalizing extended
          (core + overlap) orbital counts along each non-periodic split
          axis (requires ``overlap_distance``).
    overlap_distance : float, optional
        Overlap distance in Å used when ``balance="extended"``.

    Returns
    -------
    Partition

    """
    partitions = tuple(int(p) for p in partitions)
    if len(partitions) != 3 or min(partitions) < 1:
        raise ValueError("partitions must be 3 positive integers.")

    periodic = tuple(bool(p) for p in periodic)
    if len(periodic) != 3:
        raise ValueError("periodic must be 3 booleans.")

    if balance not in _BALANCE_MODES:
        raise ValueError(f"balance must be one of {_BALANCE_MODES}, got {balance!r}.")
    if balance == "extended":
        if overlap_distance is None or float(overlap_distance) < 0.0:
            raise ValueError(
                "balance='extended' requires a non-negative overlap_distance."
            )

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
    fractional = fractional_coordinates(coords, lattice, origin, periodic)

    for axis in range(3):
        if not periodic[axis] and (
            fractional[:, axis].min() < -tol or fractional[:, axis].max() > 1 + tol
        ):
            raise ValueError(
                f"Orbitals lie outside the cell along non-periodic axis {axis}."
            )

    cuts: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None
    if balance == "uniform":
        # Cell index along each lattice vector. The clip only affects
        # orbitals on the closed upper faces (fractional coordinate of 1).
        grid = xp.asarray(partitions)
        cell = xp.floor(fractional * grid).astype(xp.int64)
        cell = xp.clip(cell, 0, grid - 1)
    else:
        frac_host = np.asarray(get_host(fractional), dtype=np.float64)
        heights = 1.0 / np.linalg.norm(np.linalg.inv(lattice), axis=0)
        axis_cuts: list[np.ndarray] = []
        cell_cols = []
        for axis in range(3):
            p_axis = partitions[axis]
            if p_axis <= 1:
                c_axis = np.array([0.0, 1.0], dtype=np.float64)
                cell_cols.append(xp.zeros(coords.shape[0], dtype=xp.int64))
            else:
                f_sorted = np.sort(frac_host[:, axis])
                if balance == "extended" and not periodic[axis]:
                    delta = float(overlap_distance) / float(heights[axis])
                    c_axis = _compute_extended_cuts(f_sorted, p_axis, delta)
                else:
                    c_axis = _compute_core_cuts(f_sorted, p_axis)
                inner = xp.asarray(c_axis[1:-1], dtype=fractional.dtype)
                idx = xp.searchsorted(inner, fractional[:, axis], side="right").astype(
                    xp.int64
                )
                cell_cols.append(xp.clip(idx, 0, p_axis - 1))
            axis_cuts.append(c_axis)
        cuts = (axis_cuts[0], axis_cuts[1], axis_cuts[2])
        cell = xp.stack(cell_cols, axis=1)

    # Flat C-order domain id.
    owner = (cell[:, 0] * partitions[1] + cell[:, 1]) * partitions[2] + cell[:, 2]

    # Group orbital indices by domain.
    n_domains = int(np.prod(partitions))
    order = xp.argsort(owner, kind="stable")
    counts = xp.bincount(owner, minlength=n_domains)
    boundaries = xp.cumsum(counts)[:-1]
    core_indices = xp.split(order, [int(b) for b in boundaries])

    return Partition(partitions, periodic, origin, owner, core_indices, cuts=cuts)
