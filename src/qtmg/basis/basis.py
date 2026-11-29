# Copyright (c) 2024-2026 ETH Zurich and the authors of the qtmg package.

"""Modular Hk-GenEO local basis construction with partition of unity.

The basis construction is split into two decoupled stages so that
expensive local eigensolves can be reused across multiple energies and
mode-selection strategies can be shared across eigensolvers:

1. **Local spectral solve** (:func:`solve_local_eigenproblems`):
   Combines a :class:`LocalEigenproblem` (which builds the local pair
   ``(lhs_k, rhs_k)`` on each domain of an ``OverlappingPartition``)
   with a :class:`LocalEigenSolver` to produce a reusable
   :class:`LocalSpectrum`.
2. **Mode selection and partition-of-unity assembly**
   (:func:`assemble_basis`):
   Applies a :class:`ModeSelector` to each domain's eigenpairs, weights
   the selected eigenvectors by the partition of unity
   :math:`D_k = \\operatorname{diag}(w_k)`, drops near-zero boundary
   modes, optionally normalizes columns, and assembles the global
   sparse prolongation matrix :math:`P \\in \\mathbb{C}^{N \\times N_c}`.

"""

from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import dataclass

from qtmg.partitioning.overlap_addition import OverlappingPartition
from qttools import NDArray, sparse, xp
from qttools.kernels import linalg


@dataclass(frozen=True)
class LocalSpectrum:
    """Raw per-domain eigenpairs computed on an ``OverlappingPartition``.

    Holding the unfiltered eigenpairs separately from :class:`CoarseBasis`
    allows reusing one local spectral solve across multiple energies or
    selection criteria.

    Attributes
    ----------
    eigenvalues : list[NDArray]
        ``eigenvalues[k]`` is a 1D array of eigenvalues computed on
        domain ``k`` (empty array if domain ``k`` has no orbitals).
    eigenvectors : list[NDArray]
        ``eigenvectors[k]`` is a 2D array of shape
        ``(n_local_k, n_computed_k)`` whose columns are the local
        eigenvectors on domain ``k``.

    """

    eigenvalues: list[NDArray]
    eigenvectors: list[NDArray]

    @property
    def n_domains(self) -> int:
        """Number of domains in the spectrum."""
        return len(self.eigenvalues)


@dataclass(frozen=True)
class CoarseBasis:
    """Global sparse coarse basis assembled from local domain modes.

    Attributes
    ----------
    prolongation : sparse.csc_matrix
        Global sparse prolongation matrix :math:`P` of shape
        ``(n_orbitals, n_coarse)``.
    domain_offsets : NDArray
        1D integer array of length ``n_domains + 1`` such that columns
        ``domain_offsets[k]:domain_offsets[k + 1]`` belong to domain
        ``k``.
    eigenvalues : list[NDArray]
        ``eigenvalues[k]`` holds the selected local eigenvalues kept for
        domain ``k`` (after selection and zero-norm filtering).

    """

    prolongation: sparse.csc_matrix
    domain_offsets: NDArray
    eigenvalues: list[NDArray]

    @property
    def n_orbitals(self) -> int:
        """Fine-space dimension."""
        return int(self.prolongation.shape[0])

    @property
    def n_coarse(self) -> int:
        """Coarse-space dimension (total number of basis columns)."""
        return int(self.prolongation.shape[1])

    @property
    def n_domains(self) -> int:
        """Number of domains."""
        return len(self.eigenvalues)

    @property
    def domain_sizes(self) -> NDArray:
        """Number of basis columns contributed by each domain."""
        return xp.diff(self.domain_offsets)


# ----------------------------------------------------------------------
# Local eigenvalue problem builders
# ----------------------------------------------------------------------


class LocalEigenproblem(ABC):
    """Abstract builder for local subdomain (generalized) eigenproblems.

    Subclasses define how the local matrix pair ``(lhs_k, rhs_k)`` is
    assembled for domain ``k`` of an :class:`OverlappingPartition`,
    representing :math:`\\text{lhs}_k v = \\lambda \\,\\text{rhs}_k v`
    (or :math:`\\text{lhs}_k v = \\lambda v` when ``rhs_k is None``).

    """

    @abstractmethod
    def build(
        self,
        domain_id: int,
        overlapping: OverlappingPartition,
    ) -> tuple[sparse.spmatrix, sparse.spmatrix | None]:
        """Builds the local eigenproblem matrices for ``domain_id``.

        Parameters
        ----------
        domain_id : int
            Index of the domain in ``overlapping``.
        overlapping : OverlappingPartition
            The overlapping orbital partitioning.

        Returns
        -------
        lhs : sparse.spmatrix
            Local left-hand-side sparse matrix of shape ``(n_k, n_k)``.
        rhs : sparse.spmatrix or None
            Local right-hand-side sparse matrix of shape ``(n_k, n_k)``,
            or ``None`` for a standard eigenvalue problem.

        """
        ...


class HamiltonianOverlapProblem(LocalEigenproblem):
    """Standing-wave local GEP :math:`H_k v = \\lambda S_k v`.

    Extracts the principal submatrices :math:`H_k = H[I_k, I_k]` and
    :math:`S_k = S[I_k, I_k]` (optional) on each overlapping domain
    :math:`\\Omega_k`. Optionally adds a quadratic Complex Absorbing
    Potential (CAP) to :math:`H_k` in the overlap region (disabled by
    default).

    Parameters
    ----------
    h : sparse.spmatrix
        Global Hamiltonian (or effective operator) matrix of shape
        ``(n_orbitals, n_orbitals)``.
    s : sparse.spmatrix, optional
        Global overlap matrix of shape ``(n_orbitals, n_orbitals)``.
        If ``None``, a standard eigenvalue problem ``H_k v = lam v`` is
        formed.
    cap_strength : float, optional
        Strength :math:`s` of an optional quadratic CAP potential
        :math:`i s (d_k / \\text{reach})^2` added to the diagonal of
        ``H_k``. Default is ``0.0`` (no CAP).
    dtype : data-type, optional
        Optional target dtype for the extracted submatrices. If
        ``None``, preserves the input matrix dtype (promoting to
        complex if ``cap_strength != 0``).

    """

    def __init__(
        self,
        h: sparse.spmatrix,
        s: sparse.spmatrix | None = None,
        *,
        cap_strength: float = 0.0,
        dtype=None,
    ) -> None:
        if h.ndim != 2 or h.shape[0] != h.shape[1]:
            raise ValueError(f"h must be a square 2D matrix, got shape {h.shape}.")
        if s is not None and s.shape != h.shape:
            raise ValueError(f"s shape {s.shape} does not match h shape {h.shape}.")

        self._h = h.tocsr()
        self._s = s.tocsr() if s is not None else None
        self.cap_strength = float(cap_strength)
        if dtype is None:
            base_dtype = (
                xp.result_type(self._h.dtype, self._s.dtype)
                if self._s is not None
                else self._h.dtype
            )
            if self.cap_strength != 0.0:
                base_dtype = xp.result_type(base_dtype, xp.complex128)
            self.dtype = xp.dtype(base_dtype)
        else:
            self.dtype = xp.dtype(dtype)

    def build(
        self,
        domain_id: int,
        overlapping: OverlappingPartition,
    ) -> tuple[sparse.spmatrix, sparse.spmatrix | None]:
        """Extracts ``(H_k, S_k)`` for domain ``domain_id``."""
        n_orbitals = int(overlapping.core.owner.size)
        if self._h.shape != (n_orbitals, n_orbitals):
            raise ValueError(
                f"Matrix shape {self._h.shape} does not match partition size "
                f"{(n_orbitals, n_orbitals)}."
            )

        idx = overlapping.indices[domain_id]
        h_k = self._h[idx, :][:, idx].astype(self.dtype).tocsc()

        if self.cap_strength != 0.0:
            reach = max(
                (float(d.max()) for d in overlapping.distances if d.size),
                default=0.0,
            )
            if reach > 0.0:
                ramp = (overlapping.distances[domain_id] / reach) ** 2
                cap = sparse.diags(
                    1j * self.cap_strength * ramp,
                    format="csc",
                    dtype=self.dtype,
                )
                h_k = h_k + cap

        s_k = (
            self._s[idx, :][:, idx].astype(self.dtype).tocsc()
            if self._s is not None
            else None
        )
        return h_k, s_k


# ----------------------------------------------------------------------
# Local eigensolvers
# ----------------------------------------------------------------------


class LocalEigenSolver(ABC):
    """Abstract base class for local subdomain eigensolvers."""

    @abstractmethod
    def solve(
        self,
        lhs: sparse.spmatrix,
        rhs: sparse.spmatrix | None = None,
    ) -> tuple[NDArray, NDArray]:
        """Solves ``lhs @ v = lam * rhs @ v`` (or ``lhs @ v = lam * v``).

        Parameters
        ----------
        lhs : sparse.spmatrix
            Local left-hand-side matrix of shape ``(n_k, n_k)``.
        rhs : sparse.spmatrix, optional
            Local right-hand-side matrix of shape ``(n_k, n_k)``, or
            ``None`` for a standard eigenvalue problem.

        Returns
        -------
        eigenvalues : NDArray
            1D array of computed eigenvalues.
        eigenvectors : NDArray
            2D array of shape ``(n_k, n_computed)`` whose columns are
            the eigenvectors corresponding to ``eigenvalues``.

        """
        ...


class DenseHermitianEigenSolver(LocalEigenSolver):
    """Dense Hermitian (generalized) eigensolver using ``qttools.kernels.linalg.eigh``.

    Computes the local eigendecomposition on either CPU or GPU
    (matching the active ``xp`` array module). By default all eigenpairs
    are returned so the resulting :class:`LocalSpectrum` can be reused
    across multiple energies and :class:`ModeSelector` instances; an
    optional coarse ``selector`` can be supplied to immediately discard
    out-of-range modes per domain and keep memory bounded while still
    supporting reuse across an energy sweep.

    Parameters
    ----------
    compute_module : str, optional
        Array module on which to run ``eigh`` (``"numpy"`` or
        ``"cupy"``). If ``None``, uses the active ``xp`` module.
    symmetrize : bool, optional
        If ``True`` (default), explicitly Hermitian-symmetrizes the
        local matrices :math:`\\frac{1}{2}(M + M^H)` in sparse format
        before converting to dense to suppress round-off asymmetry.
    selector : ModeSelector, Callable, or None, optional
        Optional coarse-grained mode selector applied immediately after
        each local ``eigh`` call. When provided, only the selected
        eigenpairs are retained as compact contiguous copies and the
        full ``(n_k, n_k)`` eigenvector matrix is freed immediately.

    """

    def __init__(
        self,
        compute_module: str | None = None,
        *,
        symmetrize: bool = True,
        selector: "ModeSelector | Callable | None" = None,
    ) -> None:
        _validate_selector(selector)
        self.compute_module = compute_module
        self.symmetrize = bool(symmetrize)
        self.selector = selector

    def solve(
        self,
        lhs: sparse.spmatrix,
        rhs: sparse.spmatrix | None = None,
    ) -> tuple[NDArray, NDArray]:
        """Solves the dense Hermitian (generalized) eigenvalue problem."""
        if self.symmetrize:
            lhs = 0.5 * (lhs + lhs.conj().T)
            if rhs is not None:
                rhs = 0.5 * (rhs + rhs.conj().T)

        vals, vecs = linalg.eigh(
            lhs.toarray(),
            B=rhs.toarray() if rhs is not None else None,
            compute_module=self.compute_module,
            output_module=xp.__name__,
            overwrite_a=True,
            overwrite_b=True,
        )

        if self.selector is not None:
            vals, vecs = _filter_eigenpairs(vals, vecs, self.selector)

        return vals, vecs


class DenseGeneralEigenSolver(LocalEigenSolver):
    """Dense general (non-Hermitian / indefinite) eigensolver using ``qttools.kernels.linalg.eig``.

    Solves :math:`A v = \\lambda B v` (by forming :math:`B^{-1} A` via
    ``xp.linalg.solve``) or :math:`A v = \\lambda v` (when ``rhs is None``)
    without requiring :math:`B` to be strictly positive definite or
    :math:`A` to be Hermitian. Suitable for numerically indefinite DFT
    overlap matrices or non-Hermitian operators (e.g., with CAP).

    Parameters
    ----------
    compute_module : str, optional
        Backend for ``qttools.kernels.linalg.eig`` (``"numpy"``,
        ``"cupy"``, or ``"nvmath"``). If ``None``, selects ``"cupy"``
        when running on GPU with ``cupy.linalg.eig`` available, and
        ``"numpy"`` otherwise.
    selector : ModeSelector, Callable, or None, optional
        Optional coarse-grained mode selector applied immediately after
        each local ``eig`` call. When provided, only the selected
        eigenpairs are retained as compact contiguous copies and the
        full ``(n_k, n_k)`` eigenvector matrix is freed immediately.

    """

    def __init__(
        self,
        compute_module: str | None = None,
        *,
        selector: "ModeSelector | Callable | None" = None,
    ) -> None:
        _validate_selector(selector)
        if compute_module is not None and compute_module not in (
            "numpy",
            "cupy",
            "nvmath",
        ):
            raise ValueError(
                "compute_module must be 'numpy', 'cupy', 'nvmath', or None, "
                f"got '{compute_module}'."
            )
        self.compute_module = compute_module
        self.selector = selector

    def _resolve_compute_module(self) -> str:
        if self.compute_module is not None:
            return self.compute_module
        if xp.__name__ == "cupy" and hasattr(xp.linalg, "eig"):
            return "cupy"
        return "numpy"

    def solve(
        self,
        lhs: sparse.spmatrix,
        rhs: sparse.spmatrix | None = None,
    ) -> tuple[NDArray, NDArray]:
        """Solves the dense general (generalized) eigenvalue problem."""
        lhs_dense = lhs.toarray()
        if rhs is None:
            a_eff = lhs_dense
            del lhs_dense
        else:
            rhs_dense = rhs.toarray()
            a_eff = xp.linalg.solve(rhs_dense, lhs_dense)
            del lhs_dense, rhs_dense

        compute_module = self._resolve_compute_module()
        # _eig_numpy (numba) and _eig_nvmath require complex input arrays;
        # cupy.linalg.eig handles real float64 natively and returns complex128.
        if compute_module in ("numpy", "nvmath") and not xp.iscomplexobj(a_eff):
            a_eff = a_eff.astype(xp.complex128, copy=False)

        vals, vecs = linalg.eig(
            a_eff,
            compute_module=compute_module,
            output_module=xp.__name__,
        )
        del a_eff

        if self.selector is not None:
            vals, vecs = _filter_eigenpairs(vals, vecs, self.selector)

        return vals, vecs


# ----------------------------------------------------------------------
# Shared mode selectors
# ----------------------------------------------------------------------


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


# ----------------------------------------------------------------------
# Pipeline functions and orchestrator
# ----------------------------------------------------------------------


def _call_problem(
    eigenproblem: LocalEigenproblem | Callable,
    domain_id: int,
    overlapping: OverlappingPartition,
) -> tuple[sparse.spmatrix, sparse.spmatrix | None]:
    if isinstance(eigenproblem, LocalEigenproblem):
        return eigenproblem.build(domain_id, overlapping)
    if callable(eigenproblem):
        return eigenproblem(domain_id, overlapping)
    raise TypeError("eigenproblem must be a LocalEigenproblem instance or a callable.")


def _call_solver(
    eigensolver: LocalEigenSolver | Callable,
    lhs: sparse.spmatrix,
    rhs: sparse.spmatrix | None,
) -> tuple[NDArray, NDArray]:
    if isinstance(eigensolver, LocalEigenSolver):
        return eigensolver.solve(lhs, rhs)
    if callable(eigensolver):
        return eigensolver(lhs, rhs)
    raise TypeError("eigensolver must be a LocalEigenSolver instance or a callable.")


def _validate_selector(selector: ModeSelector | Callable | None) -> None:
    """Validates that ``selector`` is a ``ModeSelector``, callable, or ``None``."""
    if (
        selector is not None
        and not isinstance(selector, ModeSelector)
        and not callable(selector)
    ):
        raise TypeError(
            "selector must be a ModeSelector instance, a callable, or None."
        )


def _call_selector(
    selector: ModeSelector | Callable | None,
    eigenvalues: NDArray,
    eigenvectors: NDArray,
) -> NDArray:
    if selector is None:
        return xp.arange(eigenvalues.size, dtype=xp.int64)
    if isinstance(selector, ModeSelector):
        return selector.select(eigenvalues, eigenvectors)
    if callable(selector):
        return xp.asarray(selector(eigenvalues, eigenvectors), dtype=xp.int64)
    raise TypeError("selector must be a ModeSelector instance, a callable, or None.")


def _filter_eigenpairs(
    eigenvalues: NDArray,
    eigenvectors: NDArray,
    selector: ModeSelector | Callable,
) -> tuple[NDArray, NDArray]:
    """Filters eigenpairs and returns compact copies to release full buffers."""
    sel = _call_selector(selector, eigenvalues, eigenvectors)
    if sel.size == 0:
        return (
            xp.empty(0, dtype=eigenvalues.dtype),
            xp.empty((eigenvectors.shape[0], 0), dtype=eigenvectors.dtype),
        )
    return (
        xp.ascontiguousarray(eigenvalues[sel]),
        xp.ascontiguousarray(eigenvectors[:, sel]),
    )


def solve_local_eigenproblems(
    overlapping: OverlappingPartition,
    eigenproblem: LocalEigenproblem | Callable,
    eigensolver: LocalEigenSolver | Callable,
    selector: ModeSelector | Callable | None = None,
) -> LocalSpectrum:
    """Solves the local eigenproblem on every domain of ``overlapping``.

    Parameters
    ----------
    overlapping : OverlappingPartition
        The overlapping orbital partitioning.
    eigenproblem : LocalEigenproblem or Callable
        Builds ``(lhs_k, rhs_k)`` for each ``domain_id``.
    eigensolver : LocalEigenSolver or Callable
        Solves ``(lhs_k, rhs_k)`` and returns ``(eigenvalues, eigenvectors)``.
    selector : ModeSelector, Callable, or None, optional
        Optional per-domain mode selector applied immediately after each
        domain solve. Keeps only the selected eigenpairs as compact
        copies so full ``(n_k, n_k)`` eigenvector matrices are not
        accumulated across domains. Default is ``None`` (keep all
        eigenpairs returned by ``eigensolver``).

    Returns
    -------
    LocalSpectrum
        Per-domain eigenpairs (optionally pre-filtered by ``selector``),
        reusable across energies.

    """
    _validate_selector(selector)
    eigenvalues: list[NDArray] = []
    eigenvectors: list[NDArray] = []

    for k, idx in enumerate(overlapping.indices):
        if idx.size == 0:
            eigenvalues.append(xp.empty(0, dtype=xp.float64))
            eigenvectors.append(xp.empty((0, 0), dtype=xp.float64))
            continue

        lhs_k, rhs_k = _call_problem(eigenproblem, k, overlapping)
        vals_k, vecs_k = _call_solver(eigensolver, lhs_k, rhs_k)
        del lhs_k, rhs_k

        vals_k = xp.asarray(vals_k)
        vecs_k = xp.asarray(vecs_k)
        if vecs_k.ndim != 2 or vecs_k.shape[0] != idx.size:
            raise ValueError(
                f"Domain {k}: expected eigenvectors of shape ({idx.size}, m), "
                f"got {vecs_k.shape}."
            )
        if vals_k.ndim != 1 or vals_k.shape[0] != vecs_k.shape[1]:
            raise ValueError(
                f"Domain {k}: eigenvalues length {vals_k.shape} does not match "
                f"eigenvector count {vecs_k.shape[1]}."
            )

        if selector is not None:
            vals_k, vecs_k = _filter_eigenpairs(vals_k, vecs_k, selector)

        eigenvalues.append(vals_k)
        eigenvectors.append(vecs_k)

    return LocalSpectrum(eigenvalues=eigenvalues, eigenvectors=eigenvectors)


def assemble_basis(
    overlapping: OverlappingPartition,
    spectrum: LocalSpectrum,
    selector: ModeSelector | Callable | None = None,
    *,
    apply_pou: bool = True,
    normalize_columns: bool = True,
    norm_tol: float = 1e-12,
) -> CoarseBasis:
    """Assembles a global sparse :class:`CoarseBasis` from a :class:`LocalSpectrum`.

    For each domain :math:`k`, selects modes via ``selector``, multiplies
    them by the partition-of-unity weights :math:`D_k = \\operatorname{diag}(w_k)`
    (if ``apply_pou=True``), drops columns with 2-norm ``<= norm_tol``,
    optionally normalizes kept columns to unit 2-norm, and places the
    resulting local blocks into a global sparse CSC prolongation matrix
    :math:`P`.

    Parameters
    ----------
    overlapping : OverlappingPartition
        The overlapping orbital partitioning.
    spectrum : LocalSpectrum
        Precomputed per-domain eigenpairs.
    selector : ModeSelector, Callable, or None, optional
        Selects which local eigenpairs to keep per domain. If ``None``,
        all modes in ``spectrum`` are kept.
    apply_pou : bool, optional
        Whether to multiply each domain's eigenvectors by its partition
        of unity weights ``overlapping.weights[k]``. Default is
        ``True``.
    normalize_columns : bool, optional
        Whether to normalize each kept column of :math:`D_k V_k` to unit
        2-norm. Preserves :math:`\\operatorname{span}(P)` while
        improving conditioning of :math:`A_c`. Default is ``True``.
    norm_tol : float, optional
        Columns whose 2-norm after partition-of-unity weighting is at or
        below ``norm_tol`` are dropped to prevent rank deficiency.
        Default is ``1e-12``.

    Returns
    -------
    CoarseBasis
        The assembled global coarse basis.

    """
    if spectrum.n_domains != overlapping.n_domains:
        raise ValueError(
            f"spectrum has {spectrum.n_domains} domains, expected "
            f"{overlapping.n_domains}."
        )
    if norm_tol < 0.0:
        raise ValueError("norm_tol must be non-negative.")

    n_orbitals = int(overlapping.core.owner.size)
    row_blocks: list[NDArray] = []
    col_blocks: list[NDArray] = []
    val_blocks: list[NDArray] = []
    kept_eigenvalues: list[NDArray] = []
    offsets = [0]
    col_cursor = 0
    dtypes = []

    for k, idx in enumerate(overlapping.indices):
        vals_k = spectrum.eigenvalues[k]
        vecs_k = spectrum.eigenvectors[k]

        if idx.size == 0 or vals_k.size == 0:
            kept_eigenvalues.append(xp.empty(0, dtype=vals_k.dtype))
            offsets.append(col_cursor)
            continue

        sel = _call_selector(selector, vals_k, vecs_k)
        if sel.size == 0:
            kept_eigenvalues.append(xp.empty(0, dtype=vals_k.dtype))
            offsets.append(col_cursor)
            continue

        sel_vals = vals_k[sel]
        block = vecs_k[:, sel]

        if apply_pou:
            weights_k = overlapping.weights[k]
            block = weights_k[:, None] * block

        col_norms = xp.linalg.norm(block, axis=0)
        valid = col_norms > norm_tol
        if not bool(xp.all(valid)):
            block = block[:, valid]
            sel_vals = sel_vals[valid]
            col_norms = col_norms[valid]

        m_k = int(block.shape[1])
        if m_k == 0:
            kept_eigenvalues.append(xp.empty(0, dtype=vals_k.dtype))
            offsets.append(col_cursor)
            continue

        if normalize_columns:
            block = block / col_norms[None, :]

        # Flatten column-major so (rows, cols, data) match CSC layout cleanly.
        rows_k = xp.tile(idx.astype(xp.int64), m_k)
        cols_k = xp.repeat(
            xp.arange(col_cursor, col_cursor + m_k, dtype=xp.int64),
            idx.size,
        )
        data_k = block.T.ravel()

        row_blocks.append(rows_k)
        col_blocks.append(cols_k)
        val_blocks.append(data_k)
        dtypes.append(block.dtype)
        kept_eigenvalues.append(sel_vals)
        col_cursor += m_k
        offsets.append(col_cursor)

    if col_cursor == 0:
        prolongation = sparse.csc_matrix((n_orbitals, 0), dtype=xp.float64)
    else:
        out_dtype = xp.result_type(*dtypes)
        all_rows = xp.concatenate(row_blocks)
        all_cols = xp.concatenate(col_blocks)
        all_vals = xp.concatenate([v.astype(out_dtype, copy=False) for v in val_blocks])
        prolongation = sparse.csc_matrix(
            (all_vals, (all_rows, all_cols)),
            shape=(n_orbitals, col_cursor),
            dtype=out_dtype,
        )

    return CoarseBasis(
        prolongation=prolongation,
        domain_offsets=xp.asarray(offsets, dtype=xp.int64),
        eigenvalues=kept_eigenvalues,
    )


class BasisBuilder:
    """Two-stage builder for Hk-GenEO coarse bases.

    Composes an :class:`OverlappingPartition`, a
    :class:`LocalEigenproblem`, a :class:`LocalEigenSolver`, and an
    optional :class:`ModeSelector`. Caches the computed
    :class:`LocalSpectrum` so :meth:`build` can be called repeatedly
    with different selectors (e.g., for different energies) without
    re-solving the local eigenproblems.

    Parameters
    ----------
    overlapping : OverlappingPartition
        The overlapping orbital partitioning.
    eigenproblem : LocalEigenproblem or Callable
        Builds ``(lhs_k, rhs_k)`` on each domain.
    eigensolver : LocalEigenSolver or Callable
        Solves ``(lhs_k, rhs_k)`` on each domain.
    selector : ModeSelector, Callable, or None, optional
        Default mode selector used by :meth:`build`. Default is ``None``
        (keep all modes).
    spectrum_selector : ModeSelector, Callable, or None, optional
        Optional coarse-grained selector applied per domain inside
        :meth:`compute_spectrum` to limit cached spectrum memory while
        still allowing :meth:`build` to re-select modes across energies.
        Default is ``None``.
    apply_pou : bool, optional
        Whether to weight local modes by the partition of unity. Default
        is ``True``.
    normalize_columns : bool, optional
        Whether to normalize each basis column after weighting. Default
        is ``True``.
    norm_tol : float, optional
        Threshold below which weighted columns are dropped. Default is
        ``1e-12``.

    """

    def __init__(
        self,
        overlapping: OverlappingPartition,
        eigenproblem: LocalEigenproblem | Callable,
        eigensolver: LocalEigenSolver | Callable,
        selector: ModeSelector | Callable | None = None,
        *,
        spectrum_selector: ModeSelector | Callable | None = None,
        apply_pou: bool = True,
        normalize_columns: bool = True,
        norm_tol: float = 1e-12,
    ) -> None:
        _validate_selector(selector)
        _validate_selector(spectrum_selector)
        self.overlapping = overlapping
        self.eigenproblem = eigenproblem
        self.eigensolver = eigensolver
        self.selector = selector
        self.spectrum_selector = spectrum_selector
        self.apply_pou = bool(apply_pou)
        self.normalize_columns = bool(normalize_columns)
        self.norm_tol = float(norm_tol)
        self._spectrum: LocalSpectrum | None = None

    @property
    def spectrum(self) -> LocalSpectrum | None:
        """The cached :class:`LocalSpectrum`, or ``None`` if not yet computed."""
        return self._spectrum

    def compute_spectrum(self) -> LocalSpectrum:
        """Solves the local eigenproblems and caches the :class:`LocalSpectrum`."""
        self._spectrum = solve_local_eigenproblems(
            self.overlapping,
            self.eigenproblem,
            self.eigensolver,
            selector=self.spectrum_selector,
        )
        return self._spectrum

    def build(
        self,
        selector: ModeSelector | Callable | None = None,
        *,
        recompute_spectrum: bool = False,
    ) -> CoarseBasis:
        """Builds a :class:`CoarseBasis`, reusing the cached spectrum if available.

        Parameters
        ----------
        selector : ModeSelector, Callable, or None, optional
            Override the builder's default selector for this call.
        recompute_spectrum : bool, optional
            If ``True``, forces re-solving the local eigenproblems even
            if a cached spectrum exists. Default is ``False``.

        Returns
        -------
        CoarseBasis
            The assembled global coarse basis.

        """
        if self._spectrum is None or recompute_spectrum:
            self.compute_spectrum()
        assert self._spectrum is not None
        active_selector = self.selector if selector is None else selector
        return assemble_basis(
            self.overlapping,
            self._spectrum,
            active_selector,
            apply_pou=self.apply_pou,
            normalize_columns=self.normalize_columns,
            norm_tol=self.norm_tol,
        )


def build_basis(
    overlapping: OverlappingPartition,
    eigenproblem: LocalEigenproblem | Callable,
    eigensolver: LocalEigenSolver | Callable,
    selector: ModeSelector | Callable | None = None,
    *,
    apply_pou: bool = True,
    normalize_columns: bool = True,
    norm_tol: float = 1e-12,
) -> CoarseBasis:
    """One-shot local basis construction with per-domain filtering.

    Filters each domain's eigenpairs immediately after its local solve
    so that full dense eigenvector matrices are never accumulated across
    domains when spectrum reuse is not needed.

    """
    spectrum = solve_local_eigenproblems(
        overlapping=overlapping,
        eigenproblem=eigenproblem,
        eigensolver=eigensolver,
        selector=selector,
    )
    return assemble_basis(
        overlapping=overlapping,
        spectrum=spectrum,
        selector=None,
        apply_pou=apply_pou,
        normalize_columns=normalize_columns,
        norm_tol=norm_tol,
    )
