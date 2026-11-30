# Copyright (c) 2024-2026 ETH Zurich and the authors of the qtmg package.

"""Modular Hk-GenEO local basis construction with partition of unity.

The basis construction is split into two decoupled stages so that
expensive local eigensolves can be reused across multiple energies and
mode-selection strategies can be shared across eigensolvers:

1. **Local spectral solve** (:func:`solve_local_eigenproblems`):
   Combines a :class:`~qtmg.basis.eigen_problem.LocalEigenproblem`
   (which builds the local pair ``(lhs_k, rhs_k)`` on each domain of an
   ``OverlappingPartition``) with a
   :class:`~qtmg.basis.eigen_solver.LocalEigenSolver` to produce a
   reusable :class:`LocalSpectrum`.
2. **Mode selection and partition-of-unity assembly**
   (:func:`assemble_basis`):
   Applies a :class:`~qtmg.basis.mode_selector.ModeSelector` to each
   domain's eigenpairs, weights the selected eigenvectors by the
   partition of unity :math:`D_k = \\operatorname{diag}(w_k)`, drops
   near-zero boundary modes, optionally normalizes columns, and
   assembles the global sparse prolongation matrix
   :math:`P \\in \\mathbb{C}^{N \\times N_c}`.

"""

from collections.abc import Callable
from dataclasses import dataclass

from qtmg.basis.eigen_problem import LocalEigenproblem
from qtmg.basis.eigen_solver import LocalEigenSolver
from qtmg.basis.mode_selector import (
    ModeSelector,
    call_selector,
    filter_eigenpairs,
    validate_selector,
)
from qtmg.partitioning.overlap_addition import OverlappingPartition
from qttools import NDArray, sparse, xp
from qttools.profiling import Profiler

profiler = Profiler()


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


@profiler.profile(label="Basis: solve_local_eigenproblems", level="default")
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
    validate_selector(selector)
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
            vals_k, vecs_k = filter_eigenpairs(vals_k, vecs_k, selector)

        eigenvalues.append(vals_k)
        eigenvectors.append(vecs_k)

    return LocalSpectrum(eigenvalues=eigenvalues, eigenvectors=eigenvectors)


@profiler.profile(label="Basis: assemble_basis", level="default")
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

        sel = call_selector(selector, vals_k, vecs_k)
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
        validate_selector(selector)
        validate_selector(spectrum_selector)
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

    Parameters
    ----------
    overlapping : OverlappingPartition
        The overlapping orbital partitioning.
    eigenproblem : LocalEigenproblem or Callable
        Builds ``(lhs_k, rhs_k)`` for each domain.
    eigensolver : LocalEigenSolver or Callable
        Solves ``(lhs_k, rhs_k)`` for each domain.
    selector : ModeSelector, Callable, or None, optional
        Selects which local eigenpairs to keep per domain. Default is
        ``None`` (keep all modes).
    apply_pou : bool, optional
        Whether to weight local modes by the partition of unity. Default
        is ``True``.
    normalize_columns : bool, optional
        Whether to normalize each basis column after weighting. Default
        is ``True``.
    norm_tol : float, optional
        Threshold below which weighted columns are dropped. Default is
        ``1e-12``.

    Returns
    -------
    CoarseBasis
        The assembled global coarse basis.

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
