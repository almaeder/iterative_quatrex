# Copyright (c) 2024-2026 ETH Zurich and the authors of the qtmg package.

"""Synthetic unit tests for the coarse-space preconditioner."""

import numpy as np
import pytest

from qtmg.basis import (
    CoarsePreconditioner,
    DenseHermitianEigenSolver,
    HamiltonianOverlapProblem,
    NearestModesSelector,
    SmallestModesSelector,
    build_basis,
)
from qtmg.gmres.gmres import BlockGMRES
from qtmg.partitioning.core_partitioner import partition_orbitals
from qtmg.partitioning.overlap_addition import add_overlap
from qtmg.pipelines import two_level_preconditioner
from qtmg.schwarz.schwarz import SchwarzPreconditioner
from qttools import sparse, xp
from qttools.wave_function_solver.superlu import SuperLU

if sparse.__name__ == "cupyx.scipy.sparse":
    from cupyx.scipy.sparse.linalg import LinearOperator
else:
    from scipy.sparse.linalg import LinearOperator


def _open_chain(
    n: int = 12,
    partitions: tuple[int, int, int] = (3, 1, 1),
    overlap_hops: int = 1,
    energy: float = 1.5,
    boundary_sigma: complex = -0.5j,
):
    """1D tight-binding chain with non-orthogonal S and open-boundary Sigma."""
    coords = xp.zeros((n, 3), dtype=float)
    coords[:, 0] = xp.arange(n, dtype=float)
    lattice = np.diag([float(n), 1.0, 1.0])
    partition = partition_orbitals(coords, lattice, partitions)

    h_diag = xp.full(n, 2.0, dtype=xp.float64)
    h_off = xp.full(n - 1, -1.0, dtype=xp.float64)
    h = sparse.diags([h_off, h_diag, h_off], offsets=[-1, 0, 1], format="csr")

    s_diag = xp.full(n, 1.0, dtype=xp.float64)
    s_off = xp.full(n - 1, 0.1, dtype=xp.float64)
    s = sparse.diags([s_off, s_diag, s_off], offsets=[-1, 0, 1], format="csr")

    sig_diag = xp.zeros(n, dtype=xp.complex128)
    sig_diag[0] = boundary_sigma
    sig_diag[-1] = boundary_sigma
    sigma = sparse.diags([sig_diag], offsets=[0], format="csr")

    a = (energy * s - h - sigma).tocsr()
    op = add_overlap(partition, coords, lattice, overlap_hops=overlap_hops, graph=h)
    return h, s, sigma, a, op


def test_requires_preprocess():
    """Applying CoarsePreconditioner before preprocess() raises RuntimeError."""
    h, s, _, _, op = _open_chain(n=8, partitions=(2, 1, 1))
    basis = build_basis(
        op,
        HamiltonianOverlapProblem(h, s),
        DenseHermitianEigenSolver(),
        SmallestModesSelector(2),
    )
    coarse = CoarsePreconditioner(basis, SuperLU)

    with pytest.raises(RuntimeError, match="preprocessed"):
        _ = coarse @ xp.ones(8, dtype=xp.complex128)


@pytest.mark.parametrize("restriction", ["galerkin", "transpose", "least_squares"])
def test_galerkin_orthogonality_and_range_reproduction(restriction: str):
    """Verify R (b - A M_c^-1 b) == 0 and exact reproduction on range(P)."""
    h, s, _, a, op = _open_chain(n=12, partitions=(3, 1, 1), overlap_hops=1)
    basis = build_basis(
        op,
        HamiltonianOverlapProblem(h, s),
        DenseHermitianEigenSolver(),
        NearestModesSelector(target_energy=1.5, n_modes=2),
    )

    coarse = CoarsePreconditioner(basis, SuperLU, restriction=restriction)
    coarse.preprocess(a)

    assert isinstance(coarse, LinearOperator)
    assert coarse.shape == (12, 12)
    assert coarse.n_coarse == 6

    rng = np.random.default_rng(42)
    b = xp.asarray(rng.standard_normal(12) + 1j * rng.standard_normal(12))
    x_c = coarse @ b

    # Residual must be orthogonal to the test space R: R (b - A x_c) = 0.
    assert coarse.restriction is not None
    res = b - a @ x_c
    xp.testing.assert_allclose(
        coarse.restriction @ res,
        xp.zeros(coarse.n_coarse, dtype=xp.complex128),
        atol=1e-11,
    )

    # For LSPG, x_c strictly minimizes ||b - A P c||_2.
    if restriction == "least_squares":
        res_norm = float(xp.linalg.norm(res))
        perturb = xp.asarray(rng.standard_normal(coarse.n_coarse)) * 1e-2
        alt_x = x_c + coarse.prolongation @ perturb
        assert res_norm <= float(xp.linalg.norm(b - a @ alt_x)) + 1e-12

    # Exact reproduction of any vector x = P c (1D and 2D block RHS).
    c_vec = xp.asarray(
        rng.standard_normal(coarse.n_coarse) + 1j * rng.standard_normal(coarse.n_coarse)
    )
    x_exact = coarse.prolongation @ c_vec
    b_exact = a @ x_exact
    xp.testing.assert_allclose(coarse @ b_exact, x_exact, atol=1e-11)

    c_block = xp.asarray(
        rng.standard_normal((coarse.n_coarse, 3))
        + 1j * rng.standard_normal((coarse.n_coarse, 3))
    )
    x_block = coarse.prolongation @ c_block
    b_block = a @ x_block
    y_block = coarse @ b_block
    assert y_block.shape == (12, 3)
    xp.testing.assert_allclose(y_block, x_block, atol=1e-11)


def test_custom_petrov_galerkin_restriction():
    """Custom sparse restriction matrix R = W^H satisfies R (b - A M_c^-1 b) == 0."""
    h, s, _, a, op = _open_chain(n=10, partitions=(2, 1, 1), overlap_hops=1)
    basis_p = build_basis(
        op,
        HamiltonianOverlapProblem(h, s),
        DenseHermitianEigenSolver(),
        NearestModesSelector(target_energy=1.5, n_modes=2),
    )
    # Build a distinct left basis W by shifting H slightly.
    h_shift = h + 0.05 * sparse.eye(10, format="csr")
    basis_w = build_basis(
        op,
        HamiltonianOverlapProblem(h_shift, s),
        DenseHermitianEigenSolver(),
        NearestModesSelector(target_energy=1.5, n_modes=2),
    )
    r_custom = basis_w.prolongation.conj().T.tocsr()

    coarse = CoarsePreconditioner(basis_p, SuperLU(), restriction=r_custom)
    coarse.preprocess(a)

    b = xp.arange(1, 11, dtype=xp.complex128)
    x = coarse @ b
    xp.testing.assert_allclose(
        r_custom @ (b - a @ x),
        xp.zeros(basis_p.n_coarse, dtype=xp.complex128),
        atol=1e-11,
    )


def test_full_rank_basis_exact_inverse():
    """When span(P) == C^N (single domain, all modes), CoarsePreconditioner is exact A^-1."""
    h, s, _, a, op = _open_chain(n=8, partitions=(1, 1, 1), overlap_hops=0)
    basis = build_basis(
        op,
        HamiltonianOverlapProblem(h, s),
        DenseHermitianEigenSolver(),
    )
    assert basis.n_coarse == 8

    coarse = CoarsePreconditioner(basis, SuperLU)
    coarse.preprocess(a)

    b = xp.arange(1, 9, dtype=xp.complex128)
    x = coarse @ b
    xp.testing.assert_allclose(a @ x, b, atol=1e-11)


def test_repreprocess_across_energies():
    """Calling preprocess() again with a new energy A(E2) updates the factorization."""
    h, s, sigma, a1, op = _open_chain(
        n=8, partitions=(1, 1, 1), overlap_hops=0, energy=1.2
    )
    a2 = (2.8 * s - h - sigma).tocsr()

    basis = build_basis(
        op,
        HamiltonianOverlapProblem(h, s),
        DenseHermitianEigenSolver(),
    )
    coarse = CoarsePreconditioner(basis, SuperLU)

    b = xp.arange(1, 9, dtype=xp.complex128)

    coarse.preprocess(a1)
    x1 = coarse @ b
    xp.testing.assert_allclose(a1 @ x1, b, atol=1e-11)

    coarse.preprocess(a2)
    x2 = coarse @ b
    xp.testing.assert_allclose(a2 @ x2, b, atol=1e-11)
    assert float(xp.linalg.norm(x1 - x2)) > 1e-2


def test_empty_basis_handled():
    """Zero-column basis produces zero output without failing."""
    _, _, _, a, _ = _open_chain(n=6, partitions=(2, 1, 1))
    empty_p = sparse.csc_matrix((6, 0), dtype=xp.complex128)
    coarse = CoarsePreconditioner(empty_p, SuperLU)
    coarse.preprocess(a)

    b = xp.ones(6, dtype=xp.complex128)
    xp.testing.assert_allclose(coarse @ b, xp.zeros(6, dtype=xp.complex128))


def test_two_level_schwarz_plus_coarse_reduces_gmres_iterations():
    """Multiplicative two-level preconditioner (Schwarz + Coarse) beats single-level Schwarz."""
    n = 96
    energy = 0.5
    h, s, _, a, op = _open_chain(
        n=n,
        partitions=(12, 1, 1),
        overlap_hops=3,
        energy=energy,
        boundary_sigma=-0.5j,
    )

    schwarz = SchwarzPreconditioner(op, SuperLU, cap_strength=0.0, mode="ras")
    basis = build_basis(
        op,
        HamiltonianOverlapProblem(h, s),
        DenseHermitianEigenSolver(),
        NearestModesSelector(target_energy=energy, n_modes=4),
    )
    coarse = CoarsePreconditioner(basis, SuperLU, restriction="galerkin")

    two_level = two_level_preconditioner(schwarz, coarse, mode="vcycle")
    two_level.preprocess(a)

    b = xp.zeros((n, 2), dtype=xp.complex128)
    b[0, 0] = 1.0
    b[-1, 1] = 1.0

    gmres = BlockGMRES(rtol=1e-6, restart=6, maxiter=50, debug=True)

    _, info_1lvl, hist_1lvl, _ = gmres.solve(a, b, M=schwarz)
    x_2lvl, info_2lvl, hist_2lvl, _ = gmres.solve(a, b, M=two_level)

    assert info_1lvl == 0 and info_2lvl == 0
    xp.testing.assert_allclose(a @ x_2lvl, b, atol=1e-5)

    iters_1lvl = len(hist_1lvl[0])
    iters_2lvl = len(hist_2lvl[0])
    assert iters_2lvl < iters_1lvl


def test_invalid_arguments():
    """Invalid basis, solver, restriction, or preprocess matrix shape raise errors."""
    h, s, _, a, op = _open_chain(n=6, partitions=(2, 1, 1))
    basis = build_basis(
        op,
        HamiltonianOverlapProblem(h, s),
        DenseHermitianEigenSolver(),
        SmallestModesSelector(2),
    )

    with pytest.raises(TypeError, match="CoarseBasis"):
        CoarsePreconditioner("bad", SuperLU)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="WFSolver"):
        CoarsePreconditioner(basis, "bad")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="restriction"):
        CoarsePreconditioner(basis, SuperLU, restriction="invalid")
    with pytest.raises(ValueError, match="shape"):
        CoarsePreconditioner(basis, SuperLU, restriction=sparse.eye(3, format="csr"))

    coarse = CoarsePreconditioner(basis, SuperLU)
    with pytest.raises(ValueError, match="shape"):
        coarse.preprocess(a[:4, :4])


@pytest.mark.parametrize("restriction", ["galerkin", "transpose", "least_squares"])
def test_chunked_projection_matches_dense_reference(restriction: str):
    """Chunked SpMM projection matches exact dense R A P when n_coarse > chunk size."""
    n = 120
    n_coarse = 80
    rng = np.random.default_rng(7)
    a_dense = xp.asarray(rng.standard_normal((n, n)) + 1j * rng.standard_normal((n, n)))
    a = sparse.csr_matrix(a_dense)
    p_dense = xp.asarray(
        rng.standard_normal((n, n_coarse)) + 1j * rng.standard_normal((n, n_coarse))
    )
    p_mat = sparse.csc_matrix(p_dense)

    coarse = CoarsePreconditioner(p_mat, SuperLU, restriction=restriction)
    coarse.preprocess(a)

    assert coarse.coarse_matrix is not None
    ap_ref = a_dense @ p_dense
    if restriction == "galerkin":
        r_ref = p_dense.conj().T
    elif restriction == "transpose":
        r_ref = p_dense.T
    else:
        r_ref = ap_ref.conj().T

    ac_ref = r_ref @ ap_ref
    xp.testing.assert_allclose(coarse.coarse_matrix.toarray(), ac_ref, atol=1e-10)
    assert coarse.restriction is not None
    xp.testing.assert_allclose(coarse.restriction.toarray(), r_ref, atol=1e-10)


class _CountingSuperLU(SuperLU):
    """SuperLU subclass counting analyze and factorize invocations."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.analyze_calls = 0
        self.factorize_calls = 0

    def _analyze(self, a):
        self.analyze_calls += 1
        super()._analyze(a)

    def _factorize(self, a):
        self.factorize_calls += 1
        super()._factorize(a)


def test_coarse_analyze_factorize_reset_lifecycle():
    """Explicit analyze -> factorize -> reset lifecycle and state guards."""
    h, s, _, a, op = _open_chain(n=12, partitions=(3, 1, 1), overlap_hops=1)
    basis = build_basis(
        op,
        HamiltonianOverlapProblem(h, s),
        DenseHermitianEigenSolver(),
        SmallestModesSelector(2),
    )
    b = xp.arange(1, 13, dtype=xp.complex128)

    ref = CoarsePreconditioner(basis, SuperLU)
    ref.preprocess(a)

    with CoarsePreconditioner(basis, _CountingSuperLU) as c:
        assert not c.is_analyzed
        assert not c.is_factorized

        with pytest.raises(RuntimeError, match="analyzed"):
            c.factorize(a)

        c.analyze(a)
        assert c.is_analyzed
        assert not c.is_factorized

        with pytest.raises(RuntimeError, match="factorized"):
            _ = c @ b

        c.factorize(a)
        assert c.is_analyzed
        assert c.is_factorized
        xp.testing.assert_allclose(c @ b, ref @ b, atol=1e-12)

        c.reset()
        assert not c.is_analyzed
        assert not c.is_factorized
        assert c.coarse_matrix is None
        with pytest.raises(RuntimeError, match="analyzed"):
            c.factorize(a)

        c.analyze(a)
        c.factorize(a)
        xp.testing.assert_allclose(c @ b, ref @ b, atol=1e-12)

    ref.close()


def test_coarse_analyze_once_factorize_multiple_energies():
    """CoarsePreconditioner reuses symbolic analysis across factorize() calls."""
    h, s, _, a1, op = _open_chain(
        n=12, partitions=(3, 1, 1), overlap_hops=1, energy=0.5
    )
    a2 = (a1 + 1.25 * s).tocsr()
    basis = build_basis(
        op,
        HamiltonianOverlapProblem(h, s),
        DenseHermitianEigenSolver(),
        SmallestModesSelector(2),
    )
    b = xp.arange(1, 13, dtype=xp.complex128)

    ref1 = CoarsePreconditioner(basis, SuperLU)
    ref1.preprocess(a1)
    ref2 = CoarsePreconditioner(basis, SuperLU)
    ref2.preprocess(a2)

    with CoarsePreconditioner(basis, _CountingSuperLU) as c:
        c.analyze(a1)
        assert c._coarse_solver_matrix is not None
        indptr_ref = c._coarse_solver_matrix.indptr
        indices_ref = c._coarse_solver_matrix.indices

        c.factorize(a1)
        xp.testing.assert_allclose(c @ b, ref1 @ b, atol=1e-12)

        c.factorize(a2)
        xp.testing.assert_allclose(c @ b, ref2 @ b, atol=1e-12)

        assert c._solver.analyze_calls == 1
        assert c._solver.factorize_calls == 2
        assert c._coarse_solver_matrix.indptr is indptr_ref
        assert c._coarse_solver_matrix.indices is indices_ref

    ref1.close()
    ref2.close()


def test_coarse_factorize_changed_sparsity_raises():
    """Calling factorize() when coarse matrix sparsity changes raises ValueError."""
    n = 6
    p = sparse.eye(n, format="csc", dtype=xp.complex128)
    a1 = sparse.diags([xp.full(n, 2.0, dtype=xp.complex128)], offsets=[0], format="csr")
    a2 = (
        a1
        + sparse.csr_matrix(
            (
                xp.asarray([0.5 + 0.0j], dtype=xp.complex128),
                (xp.asarray([0]), xp.asarray([n - 1])),
            ),
            shape=(n, n),
        )
    ).tocsr()

    with CoarsePreconditioner(p, SuperLU) as c:
        c.analyze(a1)
        with pytest.raises(ValueError, match="sparsity pattern changed"):
            c.factorize(a2)


def test_coarse_cudss_analyze_once_factorize_multiple():
    """cuDSS coarse solver reuses symbolic analysis across factorize() calls."""
    from qttools.wave_function_solver.cudss import cuDSS, cudss_available

    if xp.__name__ != "cupy" or not cudss_available:
        pytest.skip("cuDSS requires the CuPy backend and nvmath cuDSS bindings.")

    h, s, _, a1, op = _open_chain(
        n=12, partitions=(3, 1, 1), overlap_hops=1, energy=0.5
    )
    a2 = (a1 + 1.5 * s).tocsr()
    basis = build_basis(
        op,
        HamiltonianOverlapProblem(h, s),
        DenseHermitianEigenSolver(),
        SmallestModesSelector(2),
    )
    b = xp.arange(1, 13, dtype=xp.complex128)

    ref1 = CoarsePreconditioner(basis, SuperLU)
    ref1.preprocess(a1)
    ref2 = CoarsePreconditioner(basis, SuperLU)
    ref2.preprocess(a2)

    with CoarsePreconditioner(basis, cuDSS) as c:
        c.analyze(a1)
        c.factorize(a1)
        xp.testing.assert_allclose(c @ b, ref1 @ b, atol=1e-11)

        c.factorize(a2)
        xp.testing.assert_allclose(c @ b, ref2 @ b, atol=1e-11)

    ref1.close()
    ref2.close()
