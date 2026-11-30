# Copyright (c) 2024-2026 ETH Zurich and the authors of the qtmg package.

"""Local subdomain eigensolvers for coarse basis construction."""

from abc import ABC, abstractmethod
from collections.abc import Callable

from qtmg.basis.mode_selector import ModeSelector, filter_eigenpairs, validate_selector
from qttools import NDArray, sparse, xp
from qttools.kernels import linalg
from qttools.profiling import Profiler

profiler = Profiler()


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
        selector: ModeSelector | Callable | None = None,
    ) -> None:
        validate_selector(selector)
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
            vals, vecs = filter_eigenpairs(vals, vecs, self.selector)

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
        selector: ModeSelector | Callable | None = None,
    ) -> None:
        validate_selector(selector)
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

        with profiler.profile_range("DenseGeneralEigenSolver: Eig", level="debug"):
            vals, vecs = linalg.eig(
                a_eff,
                compute_module=compute_module,
                output_module=xp.__name__,
            )
        del a_eff

        if self.selector is not None:
            vals, vecs = filter_eigenpairs(vals, vecs, self.selector)

        return vals, vecs
