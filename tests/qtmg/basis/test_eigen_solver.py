# Copyright (c) 2024-2026 ETH Zurich and the authors of the qtmg package.

"""Synthetic unit tests for local subdomain eigensolvers."""

import pytest

from qtmg.basis import (
    BasisBuilder,
    DenseGeneralEigenSolver,
    DenseHermitianEigenSolver,
    HamiltonianOverlapProblem,
    NearestModesSelector,
    ShiftInvertEigenSolver,
    build_basis,
    solve_local_eigenproblems,
)
from qttools import sparse, xp
from qttools.wave_function_solver.superlu import SuperLU


@pytest.mark.parametrize("complex_hopping", [False, True])
@pytest.mark.parametrize("non_orthogonal", [False, True])
def test_local_gep_residual_and_orthonormality(
    chain_hs, complex_hopping: bool, non_orthogonal: bool
):
    """DenseHermitianEigenSolver satisfies H_k V_k = S_k V_k Lambda_k and V_k^H S_k V_k = I."""
    h, s, op = chain_hs(
        n=12,
        partitions=(3, 1, 1),
        overlap_hops=1,
        complex_hopping=complex_hopping,
        non_orthogonal=non_orthogonal,
    )
    problem = HamiltonianOverlapProblem(h, s)
    solver = DenseHermitianEigenSolver()
    spectrum = solve_local_eigenproblems(op, problem, solver)

    assert spectrum.n_domains == op.n_domains
    for k in range(op.n_domains):
        lhs_k, rhs_k = problem.build(k, op)
        vals_k = spectrum.eigenvalues[k]
        vecs_k = spectrum.eigenvectors[k]
        n_k = op.indices[k].size

        assert vals_k.shape == (n_k,)
        assert vecs_k.shape == (n_k, n_k)

        lhs_d = lhs_k.toarray()
        rhs_d = rhs_k.toarray() if rhs_k is not None else xp.eye(n_k, dtype=lhs_d.dtype)
        xp.testing.assert_allclose(
            lhs_d @ vecs_k, (rhs_d @ vecs_k) * vals_k[None, :], atol=1e-11
        )
        xp.testing.assert_allclose(
            vecs_k.conj().T @ rhs_d @ vecs_k,
            xp.eye(n_k, dtype=vecs_k.dtype),
            atol=1e-11,
        )


def test_dense_solver_coarse_selector_and_energy_reuse(chain_hs):
    """DenseHermitianEigenSolver(selector=...) filters per domain and supports energy reuse."""
    h, s, op = chain_hs(n=18, partitions=(3, 1, 1), overlap_hops=1)
    problem = HamiltonianOverlapProblem(h, s)

    # Coarse filter keeping 6 modes around the midpoint of the energy sweep [1.0, 2.5].
    coarse_selector = NearestModesSelector(target_energy=1.75, n_modes=6)
    coarse_solver = DenseHermitianEigenSolver(selector=coarse_selector)

    call_count = 0

    def counting_solver(lhs, rhs):
        nonlocal call_count
        call_count += 1
        return coarse_solver.solve(lhs, rhs)

    builder_coarse = BasisBuilder(op, problem, counting_solver)
    spectrum_coarse = builder_coarse.compute_spectrum()
    assert call_count == op.n_domains

    # Verify per-domain filtered shapes, compact buffers, and GEP residuals.
    for k in range(op.n_domains):
        lhs_k, rhs_k = problem.build(k, op)
        vals_k = spectrum_coarse.eigenvalues[k]
        vecs_k = spectrum_coarse.eigenvectors[k]
        n_k = int(op.indices[k].size)
        m_k = min(6, n_k)

        assert vals_k.shape == (m_k,)
        assert vecs_k.shape == (n_k, m_k)
        assert vecs_k.base is None  # Compact copy, not a view of full (n_k, n_k).

        lhs_d = lhs_k.toarray()
        rhs_d = rhs_k.toarray()
        xp.testing.assert_allclose(
            lhs_d @ vecs_k, (rhs_d @ vecs_k) * vals_k[None, :], atol=1e-11
        )
        xp.testing.assert_allclose(
            vecs_k.conj().T @ rhs_d @ vecs_k,
            xp.eye(m_k, dtype=vecs_k.dtype),
            atol=1e-11,
        )

    # Compare fine energy selections against an unfiltered reference builder.
    builder_ref = BasisBuilder(op, problem, DenseHermitianEigenSolver())
    for energy in (1.2, 1.8, 2.3):
        fine_sel = NearestModesSelector(target_energy=energy, n_modes=2)
        basis_coarse = builder_coarse.build(selector=fine_sel)
        basis_ref = builder_ref.build(selector=fine_sel)

        assert basis_coarse.n_coarse == basis_ref.n_coarse
        for k in range(op.n_domains):
            xp.testing.assert_allclose(
                basis_coarse.eigenvalues[k], basis_ref.eigenvalues[k], atol=1e-11
            )

    # No additional eigensolves occurred during the energy sweep.
    assert call_count == op.n_domains


@pytest.mark.parametrize("complex_hopping", [False, True])
@pytest.mark.parametrize("non_orthogonal", [False, True])
def test_dense_general_solver_residual(
    chain_hs, complex_hopping: bool, non_orthogonal: bool
):
    """DenseGeneralEigenSolver satisfies H_k V_k = S_k V_k Lambda_k and matches eigh."""
    h, s, op = chain_hs(
        n=12,
        partitions=(3, 1, 1),
        overlap_hops=1,
        complex_hopping=complex_hopping,
        non_orthogonal=non_orthogonal,
    )
    problem = HamiltonianOverlapProblem(h, s)
    spec_gen = solve_local_eigenproblems(op, problem, DenseGeneralEigenSolver())
    spec_herm = solve_local_eigenproblems(op, problem, DenseHermitianEigenSolver())

    for k in range(op.n_domains):
        lhs_k, rhs_k = problem.build(k, op)
        vals_k = spec_gen.eigenvalues[k]
        vecs_k = spec_gen.eigenvectors[k]
        n_k = int(op.indices[k].size)

        assert vals_k.shape == (n_k,)
        assert vecs_k.shape == (n_k, n_k)

        lhs_d = lhs_k.toarray()
        rhs_d = rhs_k.toarray() if rhs_k is not None else xp.eye(n_k, dtype=lhs_d.dtype)
        xp.testing.assert_allclose(
            lhs_d @ vecs_k, (rhs_d @ vecs_k) * vals_k[None, :], atol=1e-10
        )
        xp.testing.assert_allclose(
            xp.sort(xp.real(vals_k)),
            xp.sort(xp.real(spec_herm.eigenvalues[k])),
            atol=1e-10,
        )
        xp.testing.assert_allclose(xp.imag(vals_k), xp.zeros(n_k), atol=1e-10)


def test_dense_general_solver_indefinite_overlap_and_cap(chain_hs):
    """DenseGeneralEigenSolver handles indefinite S (where eigh raises) and CAP."""
    h, s, op = chain_hs(n=12, partitions=(2, 1, 1), overlap_hops=1)
    assert s is not None

    # Make S slightly indefinite (negative eigenvalue) like an ill-conditioned DFT overlap.
    shift = xp.zeros(12, dtype=s.dtype)
    shift[0] = -1.2
    s_indef = (s + sparse.diags([shift], offsets=[0], format="csr")).tocsr()

    indef_problem = HamiltonianOverlapProblem(h, s_indef)
    with pytest.raises(xp.linalg.LinAlgError):
        solve_local_eigenproblems(op, indef_problem, DenseHermitianEigenSolver())

    spec_indef = solve_local_eigenproblems(op, indef_problem, DenseGeneralEigenSolver())
    for k in range(op.n_domains):
        lhs_k, rhs_k = indef_problem.build(k, op)
        vals_k = spec_indef.eigenvalues[k]
        vecs_k = spec_indef.eigenvectors[k]
        assert bool(xp.all(xp.isfinite(vals_k)))
        assert bool(xp.all(xp.isfinite(vecs_k)))
        xp.testing.assert_allclose(
            lhs_k.toarray() @ vecs_k,
            (rhs_k.toarray() @ vecs_k) * vals_k[None, :],
            atol=1e-10,
        )

    # Non-Hermitian problem with quadratic CAP in overlap region.
    cap_problem = HamiltonianOverlapProblem(h, s, cap_strength=0.5)
    basis_cap = build_basis(
        op,
        cap_problem,
        DenseGeneralEigenSolver(),
        NearestModesSelector(target_energy=1.5, n_modes=3),
    )
    assert basis_cap.n_coarse == 6
    assert any(float(xp.max(xp.abs(xp.imag(v)))) > 1e-6 for v in basis_cap.eigenvalues)


def test_dense_general_solver_coarse_selector_and_energy_reuse(chain_hs):
    """DenseGeneralEigenSolver(selector=...) filters compactly and supports energy reuse."""
    h, s, op = chain_hs(n=18, partitions=(3, 1, 1), overlap_hops=1)
    problem = HamiltonianOverlapProblem(h, s)

    coarse_solver = DenseGeneralEigenSolver(
        selector=NearestModesSelector(target_energy=1.75, n_modes=6)
    )
    call_count = 0

    def counting_solver(lhs, rhs):
        nonlocal call_count
        call_count += 1
        return coarse_solver.solve(lhs, rhs)

    builder = BasisBuilder(op, problem, counting_solver)
    spec = builder.compute_spectrum()
    assert call_count == op.n_domains

    for k in range(op.n_domains):
        n_k = int(op.indices[k].size)
        m_k = min(6, n_k)
        assert spec.eigenvalues[k].shape == (m_k,)
        assert spec.eigenvectors[k].shape == (n_k, m_k)
        assert spec.eigenvectors[k].base is None

    for energy in (1.2, 1.8, 2.3):
        basis = builder.build(
            selector=NearestModesSelector(target_energy=energy, n_modes=2)
        )
        assert basis.n_coarse == 6

    assert call_count == op.n_domains


def test_eigen_solver_invalid_arguments():
    """Invalid eigensolver arguments raise clear ValueError / TypeError."""
    with pytest.raises(TypeError, match="selector"):
        DenseHermitianEigenSolver(selector="bad")  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="selector"):
        DenseGeneralEigenSolver(selector="bad")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="compute_module"):
        DenseGeneralEigenSolver(compute_module="bad")
    with pytest.raises(TypeError, match="solver"):
        ShiftInvertEigenSolver("bad", shift=0.0, n_modes=4)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="n_modes"):
        ShiftInvertEigenSolver(SuperLU, shift=0.0, n_modes=0)
    with pytest.raises(ValueError, match="ncv"):
        ShiftInvertEigenSolver(SuperLU, shift=0.0, n_modes=4, ncv=5)
    with pytest.raises(ValueError, match="tol"):
        ShiftInvertEigenSolver(SuperLU, shift=0.0, n_modes=4, tol=0.0)
    with pytest.raises(ValueError, match="max_restarts"):
        ShiftInvertEigenSolver(SuperLU, shift=0.0, n_modes=4, max_restarts=-1)


@pytest.mark.parametrize("non_orthogonal", [False, True])
@pytest.mark.parametrize("cap_strength", [0.0, 0.4])
def test_shift_invert_matches_dense_general(
    chain_hs, non_orthogonal: bool, cap_strength: float
):
    """ShiftInvertEigenSolver matches DenseGeneralEigenSolver on GEP and CAP."""
    h, s, op = chain_hs(
        n=60,
        partitions=(1, 1, 1),
        overlap_hops=0,
        non_orthogonal=non_orthogonal,
    )
    rhs = s if non_orthogonal else None
    problem = HamiltonianOverlapProblem(h, rhs, cap_strength=cap_strength)
    lhs_0, rhs_0 = problem.build(0, op)

    shift = 1.65
    n_modes = 6
    si_solver = ShiftInvertEigenSolver(SuperLU, shift=shift, n_modes=n_modes, tol=1e-9)
    vals_si, vecs_si = si_solver.solve(lhs_0, rhs_0)

    ref_solver = DenseGeneralEigenSolver(
        selector=NearestModesSelector(target_energy=shift, n_modes=n_modes)
    )
    vals_ref, _ = ref_solver.solve(lhs_0, rhs_0)

    assert vals_si.shape == (n_modes,)
    assert vecs_si.shape == (60, n_modes)

    # Verify GEP residual ||lhs v - lam rhs v||_2.
    lhs_d = lhs_0.toarray()
    rhs_d = rhs_0.toarray() if rhs_0 is not None else xp.eye(60, dtype=lhs_d.dtype)
    xp.testing.assert_allclose(
        lhs_d @ vecs_si, (rhs_d @ vecs_si) * vals_si[None, :], atol=1e-7
    )

    # Verify closest eigenvalues match dense reference.
    dist_si = xp.sort(xp.abs(vals_si - shift))
    dist_ref = xp.sort(xp.abs(vals_ref - shift))
    xp.testing.assert_allclose(dist_si, dist_ref, atol=1e-7)


def test_shift_invert_indefinite_overlap_and_solver_instance():
    """ShiftInvertEigenSolver handles indefinite S and a WFSolver instance."""
    n = 50
    h = sparse.diags(
        [xp.full(n - 1, -1.0), xp.full(n, 2.0), xp.full(n - 1, -1.0)],
        offsets=[-1, 0, 1],
        format="csc",
    )
    s_diag = xp.full(n, 1.0)
    s_diag[0] = -0.02
    s_diag[-1] = -0.02
    s = sparse.diags(
        [xp.full(n - 1, 0.1), s_diag, xp.full(n - 1, 0.1)],
        offsets=[-1, 0, 1],
        format="csc",
    )

    shift = 1.5
    n_modes = 5
    si_solver = ShiftInvertEigenSolver(
        SuperLU(), shift=shift, n_modes=n_modes, tol=1e-9
    )
    vals_si, vecs_si = si_solver.solve(h, s)

    ref_solver = DenseGeneralEigenSolver(
        selector=NearestModesSelector(target_energy=shift, n_modes=n_modes)
    )
    vals_ref, _ = ref_solver.solve(h, s)

    xp.testing.assert_allclose(
        h.toarray() @ vecs_si,
        (s.toarray() @ vecs_si) * vals_si[None, :],
        atol=1e-7,
    )
    xp.testing.assert_allclose(
        xp.sort(xp.abs(vals_si - shift)),
        xp.sort(xp.abs(vals_ref - shift)),
        atol=1e-7,
    )
