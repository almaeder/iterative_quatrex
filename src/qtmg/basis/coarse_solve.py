# Copyright (c) 2024-2026 ETH Zurich and the authors of the qtmg package.

"""Coarse-space Galerkin / Petrov-Galerkin preconditioner."""

from collections.abc import Callable

from qtmg.basis.basis import CoarseBasis
from qttools import NDArray, sparse, xp
from qttools.profiling import Profiler
from qttools.wave_function_solver.solver import WFSolver

if sparse.__name__ == "cupyx.scipy.sparse":
    from cupyx.scipy.sparse.linalg import LinearOperator
else:
    from scipy.sparse.linalg import LinearOperator

_RESTRICTION_MODES = ("galerkin", "transpose", "least_squares")
# Bound dense buffer size during SpMM projection and avoid cupyx SpGEMM silent failures on large nnz.
_PROJECTION_CHUNK_SIZE = 64

profiler = Profiler()


class CoarsePreconditioner(LinearOperator):
    """Coarse-space correction operator :math:`M_c^{-1} = P A_c^{-1} R`.

    Projects the fine system matrix :math:`A` onto a coarse subspace
    spanned by the columns of :math:`P \\in \\mathbb{C}^{N \\times N_c}`
    as :math:`A_c = R A P`, factorizes :math:`A_c` via a
    :class:`~qttools.wave_function_solver.solver.WFSolver`, and exposes
    :math:`M_c^{-1} = P A_c^{-1} R` as a ``LinearOperator`` compatible
    with :class:`~qtmg.gmres.gmres.BlockGMRES` and two-level
    preconditioner pipelines (e.g., combined with
    :class:`~qtmg.schwarz.schwarz.SchwarzPreconditioner`).

    Parameters
    ----------
    basis : CoarseBasis or sparse.spmatrix
        Coarse basis (or raw sparse prolongation matrix :math:`P` of
        shape ``(n_orbitals, n_coarse)``).
    solver : WFSolver or Callable[[], WFSolver]
        A ``WFSolver`` instance or zero-argument factory (such as
        ``SuperLU``) used to factorize and solve the coarse system
        :math:`A_c y_c = r_c`.
    restriction : sparse.spmatrix or str, optional
        How the restriction operator :math:`R` of shape
        ``(n_coarse, n_orbitals)`` is defined:

        - ``"galerkin"`` (default): Hermitian adjoint :math:`R = P^H`.
        - ``"transpose"``: Unconjugated transpose :math:`R = P^T`
          (preserves complex symmetry when :math:`A = A^T`).
        - ``"least_squares"``: Least-squares Petrov-Galerkin (LSPG) with
          :math:`R = (A P)^H`, forming the normal equations
          :math:`A_c = (A P)^H (A P)` during :meth:`preprocess`.
        - A custom sparse matrix :math:`R = W^H` of shape
          ``(n_coarse, n_orbitals)`` for general Petrov-Galerkin
          projection.
    dtype : data-type, optional
        Operator and coarse-matrix data type. Default is
        ``xp.complex128``.

    """

    def __init__(
        self,
        basis: CoarseBasis | sparse.spmatrix,
        solver: WFSolver | Callable[[], WFSolver],
        *,
        restriction: sparse.spmatrix | str = "galerkin",
        dtype=xp.complex128,
    ) -> None:
        if isinstance(basis, CoarseBasis):
            prolongation = basis.prolongation
        elif sparse.issparse(basis):
            prolongation = basis
        else:
            raise TypeError("basis must be a CoarseBasis instance or a sparse matrix.")

        if prolongation.ndim != 2:
            raise ValueError(
                f"Prolongation matrix must be 2D, got shape {prolongation.shape}."
            )

        if isinstance(solver, WFSolver):
            wf_solver = solver
        elif callable(solver):
            wf_solver = solver()
            if not isinstance(wf_solver, WFSolver):
                raise TypeError("solver factory must return a WFSolver instance.")
        else:
            raise TypeError(
                "solver must be a WFSolver instance or a callable returning one."
            )

        self._dtype = xp.dtype(dtype)
        n_orbitals, n_coarse = prolongation.shape
        super().__init__(dtype=self._dtype, shape=(n_orbitals, n_orbitals))

        self._n_coarse = int(n_coarse)
        self._prolongation = prolongation.astype(self._dtype).tocsc()
        self._solver = wf_solver

        if isinstance(restriction, str):
            if restriction not in _RESTRICTION_MODES:
                raise ValueError(
                    f"restriction must be one of {_RESTRICTION_MODES} or a "
                    f"sparse matrix, got '{restriction}'."
                )
            self._restriction_mode: str = restriction
            if restriction == "galerkin":
                self._restriction: sparse.csr_matrix | None = (
                    self._prolongation.conj().T.tocsr()
                )
            elif restriction == "transpose":
                self._restriction = self._prolongation.T.tocsr()
            else:  # "least_squares": built in preprocess(a)
                self._restriction = None
        elif sparse.issparse(restriction):
            if restriction.shape != (n_coarse, n_orbitals):
                raise ValueError(
                    f"Expected restriction of shape {(n_coarse, n_orbitals)}, "
                    f"got {restriction.shape}."
                )
            self._restriction_mode = "custom"
            self._restriction = restriction.astype(self._dtype).tocsr()
        else:
            raise TypeError("restriction must be a mode string or a sparse matrix.")

        self._coarse_matrix: sparse.csc_matrix | None = None
        self._is_preprocessed = False

    @property
    def n_coarse(self) -> int:
        """Dimension of the coarse space."""
        return self._n_coarse

    @property
    def prolongation(self) -> sparse.csc_matrix:
        """Global sparse prolongation matrix :math:`P`."""
        return self._prolongation

    @property
    def restriction(self) -> sparse.csr_matrix | None:
        """Global sparse restriction matrix :math:`R` (available after preprocess for LSPG)."""
        return self._restriction

    @property
    def coarse_matrix(self) -> sparse.csc_matrix | None:
        """Projected coarse operator :math:`A_c = R A P`, or ``None`` before preprocess."""
        return self._coarse_matrix

    @profiler.profile(label="CoarsePreconditioner: preprocess", level="default")
    def preprocess(self, a: sparse.spmatrix) -> None:
        """Projects :math:`A_c = R A P` and factorizes the coarse system.

        Can be called repeatedly for different fine matrices (e.g., at
        different energies) while reusing the same coarse basis.

        Parameters
        ----------
        a : sparse.spmatrix
            Global fine-grid system matrix of shape
            ``(n_orbitals, n_orbitals)``.

        """
        if a.shape != self.shape:
            raise ValueError(f"Expected matrix of shape {self.shape}, got {a.shape}.")

        if self._n_coarse == 0:
            self._coarse_matrix = sparse.csc_matrix((0, 0), dtype=self._dtype)
            self._is_preprocessed = True
            return

        with profiler.profile_range(
            label="CoarsePreconditioner: project", level="default"
        ):
            a_csr = a.astype(self._dtype).tocsr()

            if self._restriction_mode == "least_squares":
                ap_dense = xp.empty((self.shape[0], self._n_coarse), dtype=self._dtype)
                for j0 in range(0, self._n_coarse, _PROJECTION_CHUNK_SIZE):
                    j1 = min(j0 + _PROJECTION_CHUNK_SIZE, self._n_coarse)
                    p_chunk = self._prolongation[:, j0:j1].toarray()
                    ap_dense[:, j0:j1] = a_csr @ p_chunk
                self._restriction = sparse.csr_matrix(ap_dense.conj().T)
                a_c = sparse.csc_matrix(ap_dense.conj().T @ ap_dense)
            else:
                assert self._restriction is not None
                a_c_dense = xp.empty(
                    (self._n_coarse, self._n_coarse), dtype=self._dtype
                )
                for j0 in range(0, self._n_coarse, _PROJECTION_CHUNK_SIZE):
                    j1 = min(j0 + _PROJECTION_CHUNK_SIZE, self._n_coarse)
                    p_chunk = self._prolongation[:, j0:j1].toarray()
                    ap_chunk = a_csr @ p_chunk
                    a_c_dense[:, j0:j1] = self._restriction @ ap_chunk
                a_c = sparse.csc_matrix(a_c_dense)

        # Trigger fresh numerical factorization (reuse symbolic analysis if already run).
        with profiler.profile_range(
            label="CoarsePreconditioner: factorize", level="default"
        ):
            self._solver.solve(
                a_c,
                xp.zeros(self._n_coarse, dtype=self._dtype),
                reuse_analysis=self._is_preprocessed,
                reuse_factorization=False,
            )
        self._coarse_matrix = a_c
        self._is_preprocessed = True

    @profiler.profile(label="CoarsePreconditioner: apply", level="debug")
    def _apply(self, x: NDArray) -> NDArray:
        if not self._is_preprocessed or self._coarse_matrix is None:
            raise RuntimeError(
                "CoarsePreconditioner must be preprocessed before applying."
            )

        x = xp.asarray(x, dtype=self._dtype)
        is_1d = x.ndim == 1
        if self._n_coarse == 0:
            return xp.zeros_like(x)

        assert self._restriction is not None
        x_2d = x[:, None] if is_1d else x
        r_c = self._restriction @ x_2d
        y_c = self._solver.solve(
            self._coarse_matrix,
            r_c,
            reuse_analysis=True,
            reuse_factorization=True,
        )
        if y_c.ndim == 1:
            y_c = y_c[:, None]
        y = self._prolongation @ y_c
        return y[:, 0] if is_1d else y

    def _matvec(self, x: NDArray) -> NDArray:
        return self._apply(x)

    def _matmat(self, x: NDArray) -> NDArray:
        return self._apply(x)
