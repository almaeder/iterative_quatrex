# Copyright (c) 2024-2026 ETH Zurich and the authors of the qtmg package.

"""Local subdomain eigensolvers for coarse basis construction."""

from abc import ABC, abstractmethod
from collections.abc import Callable

from qtmg.basis.mode_selector import (
    ModeSelector,
    NearestModesSelector,
    filter_eigenpairs,
    validate_selector,
)
from qttools import NDArray, sparse, xp
from qttools.kernels import linalg
from qttools.profiling import Profiler
from qttools.utils.gpu_utils import free_mempool
from qttools.wave_function_solver.solver import WFSolver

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


def _resolve_eig_module() -> str:
    """Selects the dense eigensolver backend matching the active ``xp`` module."""
    if xp.__name__ == "cupy" and hasattr(xp.linalg, "eig"):
        return "cupy"
    return "numpy"


def _small_eig(mat: NDArray) -> tuple[NDArray, NDArray]:
    """Solves the small Hessenberg eigenproblem and returns unit-norm eigenvectors."""
    compute_module = _resolve_eig_module()
    if compute_module in ("numpy", "nvmath") and not xp.iscomplexobj(mat):
        mat = mat.astype(xp.complex128, copy=False)
    vals, vecs = linalg.eig(
        mat,
        compute_module=compute_module,
        output_module=xp.__name__,
    )
    norms = xp.linalg.norm(vecs, axis=0)
    norms = xp.where(norms > 0, norms, 1.0)
    return vals, vecs / norms[None, :]


def _krylov_schur(
    apply_op: Callable[[NDArray], NDArray],
    n: int,
    n_modes: int,
    ncv: int,
    tol: float,
    max_restarts: int,
    dtype: xp.dtype,
    seed: int = 0,
) -> tuple[NDArray, NDArray]:
    """Computes the ``n_modes`` largest-magnitude eigenpairs of ``apply_op``."""
    rng = xp.random.default_rng(seed)
    m = min(n, ncv)
    q = xp.zeros((n, m + 1), dtype=dtype)
    h_mat = xp.zeros((m + 1, m), dtype=dtype)

    v0 = rng.standard_normal(n)
    if xp.issubdtype(dtype, xp.complexfloating):
        v0 = v0 + 1j * rng.standard_normal(n)
    v0 = xp.asarray(v0, dtype=dtype)
    v0 = v0 / xp.linalg.norm(v0)
    q[:, 0] = v0

    p_keep = min(
        max(n_modes + 5, n_modes + 1),
        m - max(2, (m - n_modes) // 2),
    )
    p_keep = max(n_modes, min(p_keep, m - 2))

    start = 0
    m_eff = m
    for _ in range(max_restarts + 1):
        m_eff = m
        for j in range(start, m):
            w = xp.asarray(apply_op(q[:, j]), dtype=dtype).ravel()
            q_sub = q[:, : j + 1]
            # Two-pass Modified Gram-Schmidt for numerical orthogonality.
            h_col = q_sub.conj().T @ w
            w = w - q_sub @ h_col
            corr = q_sub.conj().T @ w
            w = w - q_sub @ corr
            h_mat[: j + 1, j] = h_col + corr

            beta = float(xp.linalg.norm(w))
            col_scale = max(1.0, float(xp.linalg.norm(h_mat[: j + 1, j])))
            if beta <= 1e-13 * col_scale:
                if j + 1 >= n_modes:
                    m_eff = j + 1
                    break
                # Restart direction orthogonal to current Krylov basis.
                v_new = rng.standard_normal(n)
                if xp.issubdtype(dtype, xp.complexfloating):
                    v_new = v_new + 1j * rng.standard_normal(n)
                v_new = xp.asarray(v_new, dtype=dtype)
                v_new = v_new - q_sub @ (q_sub.conj().T @ v_new)
                v_new = v_new - q_sub @ (q_sub.conj().T @ v_new)
                v_norm = float(xp.linalg.norm(v_new))
                q[:, j + 1] = v_new / v_norm
                h_mat[j + 1, j] = 0.0
            else:
                h_mat[j + 1, j] = beta
                q[:, j + 1] = w / beta

        mu, y_vecs = _small_eig(h_mat[:m_eff, :m_eff])
        order = xp.argsort(-xp.abs(mu))
        sel = order[:n_modes]
        beta_last = float(xp.abs(h_mat[m_eff, m_eff - 1])) if m_eff == m else 0.0
        res_norms = beta_last * xp.abs(y_vecs[m_eff - 1, sel])
        thresholds = tol * xp.maximum(xp.abs(mu[sel]), 1e-15)
        if m_eff < m or bool(xp.all(res_norms <= thresholds)):
            vecs = q[:, :m_eff] @ y_vecs[:, sel]
            v_norms = xp.linalg.norm(vecs, axis=0)
            v_norms = xp.where(v_norms > 0, v_norms, 1.0)
            return mu[sel], vecs / v_norms[None, :]

        # Krylov-Schur thick restart using QR of the wanted Ritz vectors.
        y_keep = y_vecs[:, order[:p_keep]]
        u_p, _ = xp.linalg.qr(y_keep, mode="reduced")
        q_keep = q[:, :m_eff] @ u_p
        f_unit = q[:, m_eff]
        s_p = u_p.conj().T @ h_mat[:m_eff, :m_eff] @ u_p
        b_p = h_mat[m_eff, m_eff - 1] * u_p[m_eff - 1, :]

        q[:, :p_keep] = q_keep
        q[:, p_keep] = f_unit
        h_mat.fill(0)
        h_mat[:p_keep, :p_keep] = s_p
        h_mat[p_keep, :p_keep] = b_p
        start = p_keep

    vecs = q[:, :m_eff] @ y_vecs[:, sel]
    v_norms = xp.linalg.norm(vecs, axis=0)
    v_norms = xp.where(v_norms > 0, v_norms, 1.0)
    return mu[sel], vecs / v_norms[None, :]


class ShiftInvertEigenSolver(LocalEigenSolver):
    """Shift-invert Krylov-Schur eigensolver using a ``WFSolver``.

    Solves the local (generalized) eigenvalue problem
    :math:`A v = \\lambda B v` (or :math:`A v = \\lambda v` when ``rhs is None``)
    around a shift :math:`\\sigma` by applying Krylov-Schur iteration to
    the shift-invert operator :math:`(A - \\sigma B)^{-1} B`:

    .. math::

        (A - \\sigma B)^{-1} B v = \\mu v, \\qquad
        \\lambda = \\sigma + \\frac{1}{\\mu}.

    Does not require :math:`B` to be positive definite or :math:`A` to be
    Hermitian. Factorizes :math:`A - \\sigma B` once per domain via the
    supplied ``WFSolver`` and reuses that factorization across all Krylov
    matvecs. When ``solver`` uses a real ``matrix_dtype`` (e.g.
    ``float64`` with ``matrix_view="upper"`` for real symmetric
    :math:`(A, B)` and real :math:`\\sigma`), the shifted matrix is
    assembled and factorized in real arithmetic to reduce memory and
    factorization time.

    Parameters
    ----------
    solver : WFSolver or Callable[[], WFSolver]
        A ``WFSolver`` instance or zero-argument factory (such as
        ``cuDSS`` or ``SuperLU``) used to factorize and solve
        :math:`(A - \\sigma B) y = B x`.
    shift : float or complex
        Target energy shift :math:`\\sigma`.
    n_modes : int
        Number of eigenvalues closest to ``shift`` to compute.
    ncv : int, optional
        Krylov subspace dimension. Defaults to
        ``max(2 * n_modes + 10, n_modes + 20)``.
    tol : float, optional
        Relative Ritz residual tolerance. Default is ``1e-8``.
    max_restarts : int, optional
        Maximum number of Krylov-Schur restarts. Default is ``20``.
    selector : ModeSelector, Callable, or None, optional
        Optional mode selector applied to the converged eigenpairs.

    """

    def __init__(
        self,
        solver: WFSolver | Callable[[], WFSolver],
        shift: complex,
        n_modes: int,
        *,
        ncv: int | None = None,
        tol: float = 1e-8,
        max_restarts: int = 20,
        selector: ModeSelector | Callable | None = None,
    ) -> None:
        if not (isinstance(solver, WFSolver) or callable(solver)):
            raise TypeError(
                "solver must be a WFSolver instance or a callable returning one."
            )
        if n_modes <= 0:
            raise ValueError(f"n_modes must be positive, got {n_modes}.")
        if ncv is not None and ncv <= n_modes + 1:
            raise ValueError(f"ncv ({ncv}) must be > n_modes + 1 ({n_modes + 1}).")
        if tol <= 0.0:
            raise ValueError(f"tol must be positive, got {tol}.")
        if max_restarts < 0:
            raise ValueError(f"max_restarts must be non-negative, got {max_restarts}.")
        validate_selector(selector)

        self.solver = solver
        self.shift = shift
        self.n_modes = int(n_modes)
        self.ncv = None if ncv is None else int(ncv)
        self.tol = float(tol)
        self.max_restarts = int(max_restarts)
        self.selector = selector

    def solve(
        self,
        lhs: sparse.spmatrix,
        rhs: sparse.spmatrix | None = None,
    ) -> tuple[NDArray, NDArray]:
        """Computes the ``n_modes`` eigenpairs closest to ``self.shift``."""
        n_k = int(lhs.shape[0])
        if n_k == 0:
            return xp.empty(0, dtype=xp.complex128), xp.empty(
                (0, 0), dtype=xp.complex128
            )

        # Small domains cannot form a larger Krylov subspace; solve densely.
        if n_k <= max(self.n_modes + 2, 32):
            dense_solver = DenseGeneralEigenSolver(
                selector=NearestModesSelector(
                    target_energy=self.shift,
                    n_modes=min(self.n_modes, n_k),
                )
            )
            vals, vecs = dense_solver.solve(lhs, rhs)
            if self.selector is not None:
                vals, vecs = filter_eigenpairs(vals, vecs, self.selector)
            return vals, vecs

        # Krylov-Schur uses complex Hessenberg/QR arithmetic uniformly, while
        # the shifted linear solver matches wf_solver.matrix_dtype (allowing
        # real symmetric/upper factorizations for real (A, B, shift)).
        work_dtype = xp.dtype(xp.complex128)
        owns_solver = callable(self.solver)
        wf_solver = self.solver() if owns_solver else self.solver
        if not isinstance(wf_solver, WFSolver):
            raise TypeError("solver factory must return a WFSolver instance.")

        solver_dtype = xp.dtype(wf_solver.matrix_dtype)
        solver_is_real = not bool(xp.issubdtype(solver_dtype, xp.complexfloating))
        shift_complex = complex(self.shift)
        if solver_is_real and (
            xp.iscomplexobj(lhs)
            or (rhs is not None and xp.iscomplexobj(rhs))
            or shift_complex.imag != 0.0
        ):
            if owns_solver:
                wf_solver.close()
            raise ValueError(
                f"Real-valued solver dtype ({solver_dtype}) cannot be used with "
                "complex lhs, rhs, or shift."
            )

        shift_val = shift_complex.real if solver_is_real else self.shift
        lhs_s = lhs.astype(solver_dtype, copy=False).tocsc()
        if rhs is None:
            rhs_s = None
            m_sigma = (
                lhs_s - shift_val * sparse.eye(n_k, dtype=solver_dtype, format="csc")
            ).tocsc()
        else:
            rhs_s = rhs.astype(solver_dtype, copy=False).tocsr()
            m_sigma = (lhs_s - shift_val * rhs_s.tocsc()).tocsc()
        del lhs_s

        fmt = wf_solver.preferred_format
        if wf_solver.matrix_view == "upper":
            m_sigma = sparse.triu(m_sigma, format=fmt)
        elif wf_solver.matrix_view == "lower":
            m_sigma = sparse.tril(m_sigma, format=fmt)
        else:
            m_sigma = m_sigma.asformat(fmt)
        if fmt == "csr":
            m_sigma.indptr = m_sigma.indptr.astype(xp.int32, copy=False)
            m_sigma.indices = m_sigma.indices.astype(xp.int32, copy=False)

        try:
            # Perform symbolic analysis and numerical factorization for this domain.
            wf_solver.analyze(m_sigma)
            wf_solver.factorize(m_sigma)

            if solver_is_real:

                def apply_op(v: NDArray) -> NDArray:
                    v_ri = xp.stack((v.real, v.imag), axis=1).astype(
                        solver_dtype, copy=False
                    )
                    rhs_v = rhs_s @ v_ri if rhs_s is not None else v_ri
                    sol_ri = wf_solver.solve(rhs_v)
                    return sol_ri[:, 0] + 1j * sol_ri[:, 1]

            else:

                def apply_op(v: NDArray) -> NDArray:
                    rhs_v = rhs_s @ v if rhs_s is not None else v
                    return wf_solver.solve(rhs_v)

            ncv = (
                self.ncv
                if self.ncv is not None
                else max(2 * self.n_modes + 10, self.n_modes + 20)
            )
            mu, vecs = _krylov_schur(
                apply_op,
                n=n_k,
                n_modes=self.n_modes,
                ncv=ncv,
                tol=self.tol,
                max_restarts=self.max_restarts,
                dtype=work_dtype,
            )
        finally:
            if owns_solver:
                wf_solver.close()
            del m_sigma
            free_mempool()

        valid = xp.abs(mu) > 0
        if not bool(xp.all(valid)):
            mu = mu[valid]
            vecs = vecs[:, valid]

        vals = self.shift + 1.0 / mu
        order = xp.argsort(xp.abs(vals - self.shift))
        vals = vals[order]
        vecs = vecs[:, order]

        if self.selector is not None:
            vals, vecs = filter_eigenpairs(vals, vecs, self.selector)

        return vals, vecs
