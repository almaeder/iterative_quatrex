# Copyright (c) 2024-2026 ETH Zurich and the authors of the qtmg package.

"""Mode selectors for filtering local subdomain spectra."""

from abc import ABC, abstractmethod
from collections.abc import Callable

from qttools import NDArray, xp


class ModeSelector(ABC):
    """Abstract base class for selecting modes from a domain's spectrum.

    Mode selectors are decoupled from :class:`LocalEigenSolver` so the
    same selection logic works across dense ``eigh``, shift-invert, and
    contour-based eigensolvers, and can be re-applied cheaply to a
    cached :class:`LocalSpectrum`.

    """

    @abstractmethod
    def select(self, eigenvalues: NDArray, eigenvectors: NDArray) -> NDArray:
        """Returns 1D integer indices of the selected eigenpairs.

        Parameters
        ----------
        eigenvalues : NDArray
            1D array of local eigenvalues of length ``n_computed``.
        eigenvectors : NDArray
            2D array of local eigenvectors of shape
            ``(n_local, n_computed)``.

        Returns
        -------
        NDArray
            1D integer array of column indices to keep.

        """
        ...


class AllModesSelector(ModeSelector):
    """Keeps all computed modes."""

    def select(self, eigenvalues: NDArray, eigenvectors: NDArray) -> NDArray:
        """Returns indices for all computed modes."""
        return xp.arange(eigenvalues.size, dtype=xp.int64)


class SmallestModesSelector(ModeSelector):
    """Keeps the ``n_modes`` modes with smallest (real part of) eigenvalues.

    Parameters
    ----------
    n_modes : int
        Maximum number of modes to keep per domain.

    """

    def __init__(self, n_modes: int) -> None:
        if n_modes < 0:
            raise ValueError("n_modes must be non-negative.")
        self.n_modes = int(n_modes)

    def select(self, eigenvalues: NDArray, eigenvectors: NDArray) -> NDArray:
        """Returns indices of up to ``n_modes`` modes with smallest real part."""
        if eigenvalues.size == 0 or self.n_modes == 0:
            return xp.empty(0, dtype=xp.int64)
        order = xp.argsort(xp.real(eigenvalues))
        return order[: self.n_modes].astype(xp.int64)


class NearestModesSelector(ModeSelector):
    """Keeps the ``n_modes`` modes closest to ``target_energy``.

    Parameters
    ----------
    target_energy : float or complex
        Target energy :math:`E` around which to select standing-wave
        modes (ordered by :math:`|\\lambda - E|`).
    n_modes : int
        Maximum number of modes to keep per domain.

    """

    def __init__(self, target_energy: complex, n_modes: int) -> None:
        if n_modes < 0:
            raise ValueError("n_modes must be non-negative.")
        self.target_energy = target_energy
        self.n_modes = int(n_modes)

    def select(self, eigenvalues: NDArray, eigenvectors: NDArray) -> NDArray:
        """Returns indices of up to ``n_modes`` modes closest to ``target_energy``."""
        if eigenvalues.size == 0 or self.n_modes == 0:
            return xp.empty(0, dtype=xp.int64)
        dist = xp.abs(eigenvalues - self.target_energy)
        order = xp.argsort(dist)
        return order[: self.n_modes].astype(xp.int64)


class WindowSelector(ModeSelector):
    """Keeps modes whose eigenvalue real part lies in ``[e_min, e_max]``.

    Parameters
    ----------
    e_min : float
        Lower bound of the energy window (inclusive).
    e_max : float
        Upper bound of the energy window (inclusive).
    max_modes : int, optional
        If provided, cap the number of selected modes per domain to
        ``max_modes`` (keeping those closest to the window midpoint
        ``0.5 * (e_min + e_max)``).

    """

    def __init__(
        self,
        e_min: float,
        e_max: float,
        *,
        max_modes: int | None = None,
    ) -> None:
        if e_min > e_max:
            raise ValueError(f"e_min ({e_min}) must be <= e_max ({e_max}).")
        if max_modes is not None and max_modes < 0:
            raise ValueError("max_modes must be non-negative.")
        self.e_min = float(e_min)
        self.e_max = float(e_max)
        self.max_modes = None if max_modes is None else int(max_modes)

    def select(self, eigenvalues: NDArray, eigenvectors: NDArray) -> NDArray:
        """Returns indices of modes inside ``[e_min, e_max]`` ordered by real part."""
        if eigenvalues.size == 0 or self.max_modes == 0:
            return xp.empty(0, dtype=xp.int64)
        re = xp.real(eigenvalues)
        in_window = xp.flatnonzero((re >= self.e_min) & (re <= self.e_max))
        if in_window.size == 0:
            return xp.empty(0, dtype=xp.int64)
        if self.max_modes is not None and in_window.size > self.max_modes:
            mid = 0.5 * (self.e_min + self.e_max)
            dist = xp.abs(eigenvalues[in_window] - mid)
            keep = xp.argsort(dist)[: self.max_modes]
            in_window = in_window[keep]
        # Order kept modes by ascending real eigenvalue.
        order = xp.argsort(xp.real(eigenvalues[in_window]))
        return in_window[order].astype(xp.int64)


def validate_selector(selector: ModeSelector | Callable | None) -> None:
    """Validates that ``selector`` is a :class:`ModeSelector`, callable, or ``None``.

    Parameters
    ----------
    selector : ModeSelector, Callable, or None
        Mode selector to validate.

    Raises
    ------
    TypeError
        If ``selector`` is neither a :class:`ModeSelector` instance, a
        callable, nor ``None``.

    """
    if (
        selector is not None
        and not isinstance(selector, ModeSelector)
        and not callable(selector)
    ):
        raise TypeError(
            "selector must be a ModeSelector instance, a callable, or None."
        )


def call_selector(
    selector: ModeSelector | Callable | None,
    eigenvalues: NDArray,
    eigenvectors: NDArray,
) -> NDArray:
    """Applies ``selector`` to local eigenpairs and returns 1D int64 indices.

    Parameters
    ----------
    selector : ModeSelector, Callable, or None
        Mode selector to invoke. If ``None``, all modes are selected.
    eigenvalues : NDArray
        1D array of local eigenvalues.
    eigenvectors : NDArray
        2D array of local eigenvectors.

    Returns
    -------
    NDArray
        1D ``int64`` array of selected column indices.

    """
    if selector is None:
        return xp.arange(eigenvalues.size, dtype=xp.int64)
    if isinstance(selector, ModeSelector):
        return selector.select(eigenvalues, eigenvectors)
    if callable(selector):
        return xp.asarray(selector(eigenvalues, eigenvectors), dtype=xp.int64)
    raise TypeError("selector must be a ModeSelector instance, a callable, or None.")


def filter_eigenpairs(
    eigenvalues: NDArray,
    eigenvectors: NDArray,
    selector: ModeSelector | Callable,
) -> tuple[NDArray, NDArray]:
    """Filters eigenpairs and returns compact copies to release full buffers.

    Parameters
    ----------
    eigenvalues : NDArray
        1D array of local eigenvalues.
    eigenvectors : NDArray
        2D array of local eigenvectors of shape ``(n_local, n_computed)``.
    selector : ModeSelector or Callable
        Mode selector determining which eigenpairs to keep.

    Returns
    -------
    filtered_eigenvalues : NDArray
        Compact contiguous 1D array of selected eigenvalues.
    filtered_eigenvectors : NDArray
        Compact contiguous 2D array of selected eigenvectors.

    """
    sel = call_selector(selector, eigenvalues, eigenvectors)
    if sel.size == 0:
        return (
            xp.empty(0, dtype=eigenvalues.dtype),
            xp.empty((eigenvectors.shape[0], 0), dtype=eigenvectors.dtype),
        )
    return (
        xp.ascontiguousarray(eigenvalues[sel]),
        xp.ascontiguousarray(eigenvectors[:, sel]),
    )
