# Copyright (c) 2024-2026 ETH Zurich and the authors of the qtmg package.

"""Synthetic unit tests for Hk-GenEO local basis construction."""

import numpy as np
import pytest

from qtmg.basis import (
    AllModesSelector,
    BasisBuilder,
    DenseGeneralEigenSolver,
    DenseHermitianEigenSolver,
    HamiltonianOverlapProblem,
    LocalEigenproblem,
    LocalSpectrum,
    NearestModesSelector,
    SmallestModesSelector,
    WindowSelector,
    assemble_basis,
    build_basis,
    solve_local_eigenproblems,
)
from qtmg.partitioning.core_partitioner import partition_orbitals
from qtmg.partitioning.overlap_addition import OverlappingPartition, add_overlap
from qttools import sparse, xp


def _chain_hs(
    n: int = 12,
    partitions: tuple[int, int, int] = (3, 1, 1),
    overlap_hops: int = 1,
    *,
    complex_hopping: bool = False,
    non_orthogonal: bool = True,
):
    """1D tight-binding chain with Hermitian H and SPD overlap S."""
    coords = xp.zeros((n, 3), dtype=float)
    coords[:, 0] = xp.arange(n, dtype=float)
    lattice = np.diag([float(n), 1.0, 1.0])
    partition = partition_orbitals(coords, lattice, partitions)

    dtype = xp.complex128 if complex_hopping else xp.float64
    t = -1.0 + 0.25j if complex_hopping else -1.0
    h_diag = xp.full(n, 2.0, dtype=dtype)
    h_off = xp.full(n - 1, t, dtype=dtype)
    h = sparse.diags(
        [xp.conj(h_off), h_diag, h_off], offsets=[-1, 0, 1], format="csr", dtype=dtype
    )

    if non_orthogonal:
        s_off_val = 0.15 + 0.05j if complex_hopping else 0.15
        s_diag = xp.full(n, 1.0, dtype=dtype)
        s_off = xp.full(n - 1, s_off_val, dtype=dtype)
        s = sparse.diags(
            [xp.conj(s_off), s_diag, s_off],
            offsets=[-1, 0, 1],
            format="csr",
            dtype=dtype,
        )
    else:
        s = None

    op = add_overlap(partition, coords, lattice, overlap_hops=overlap_hops, graph=h)
    return h, s, op


@pytest.mark.parametrize("complex_hopping", [False, True])
@pytest.mark.parametrize("non_orthogonal", [False, True])
def test_local_gep_residual_and_orthonormality(
    complex_hopping: bool, non_orthogonal: bool
):
    """solve_local_eigenproblems satisfies H_k V_k = S_k V_k Lambda_k and V_k^H S_k V_k = I."""
    h, s, op = _chain_hs(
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


def test_spectrum_reuse_across_energies():
    """BasisBuilder caches LocalSpectrum so re-selecting at new energies does not re-solve."""
    h, s, op = _chain_hs(n=12, partitions=(3, 1, 1), overlap_hops=1)
    problem = HamiltonianOverlapProblem(h, s)
    base_solver = DenseHermitianEigenSolver()

    call_count = 0

    def counting_solver(lhs, rhs):
        nonlocal call_count
        call_count += 1
        return base_solver.solve(lhs, rhs)

    builder = BasisBuilder(op, problem, counting_solver)
    basis_e1 = builder.build(
        selector=NearestModesSelector(target_energy=0.5, n_modes=2)
    )
    assert call_count == op.n_domains

    # Re-build for a different energy using the cached spectrum.
    basis_e2 = builder.build(
        selector=NearestModesSelector(target_energy=3.5, n_modes=2)
    )
    assert call_count == op.n_domains  # No additional local eigensolves!

    assert basis_e1.n_coarse == 6
    assert basis_e2.n_coarse == 6
    # Selected eigenvalues around 0.5 vs 3.5 must differ.
    for k in range(op.n_domains):
        assert float(xp.mean(basis_e1.eigenvalues[k])) < float(
            xp.mean(basis_e2.eigenvalues[k])
        )

    # Explicit recompute_spectrum=True triggers a fresh solve.
    builder.build(
        selector=NearestModesSelector(target_energy=2.0, n_modes=2),
        recompute_spectrum=True,
    )
    assert call_count == 2 * op.n_domains


def test_mode_selectors():
    """Verify All, Smallest, Nearest, Window, and callable selectors."""
    h, s, op = _chain_hs(n=12, partitions=(2, 1, 1), overlap_hops=1)
    spectrum = solve_local_eigenproblems(
        op, HamiltonianOverlapProblem(h, s), DenseHermitianEigenSolver()
    )

    # AllModesSelector keeps every local mode.
    b_all = assemble_basis(op, spectrum, AllModesSelector())
    expected_all = sum(int(idx.size) for idx in op.indices)
    assert b_all.n_coarse == expected_all

    # SmallestModesSelector keeps k smallest modes.
    b_small = assemble_basis(op, spectrum, SmallestModesSelector(2))
    assert b_small.n_coarse == 4
    for k in range(op.n_domains):
        xp.testing.assert_allclose(
            b_small.eigenvalues[k], xp.sort(spectrum.eigenvalues[k])[:2], atol=1e-12
        )

    # WindowSelector keeps modes inside [e_min, e_max], optionally capped by max_modes.
    b_win = assemble_basis(op, spectrum, WindowSelector(1.0, 3.0))
    for k in range(op.n_domains):
        vals = b_win.eigenvalues[k]
        if vals.size > 0:
            assert bool(xp.all((vals >= 1.0) & (vals <= 3.0)))

    b_win_cap = assemble_basis(op, spectrum, WindowSelector(0.0, 5.0, max_modes=2))
    assert all(int(sz) <= 2 for sz in b_win_cap.domain_sizes)

    # Empty window yields 0-column basis cleanly.
    b_empty = assemble_basis(op, spectrum, WindowSelector(100.0, 200.0))
    assert b_empty.n_coarse == 0
    assert b_empty.prolongation.shape == (12, 0)

    # Custom callable selector (pick the largest eigenvalue per domain).
    b_custom = assemble_basis(
        op, spectrum, lambda vals, vecs: xp.asarray([int(xp.argmax(vals))])
    )
    assert b_custom.n_coarse == op.n_domains
    for k in range(op.n_domains):
        xp.testing.assert_allclose(
            b_custom.eigenvalues[k], xp.asarray([xp.max(spectrum.eigenvalues[k])])
        )


def test_partition_of_unity_and_constant_reproduction():
    """With PoU enabled, global constant vector lies in range(P) if 1_k is in each local basis."""
    n = 10
    coords = xp.zeros((n, 3), dtype=float)
    coords[:, 0] = xp.arange(n, dtype=float)
    lattice = np.diag([float(n), 1.0, 1.0])
    partition = partition_orbitals(coords, lattice, (2, 1, 1))
    # Graph Laplacian (Neumann-like): constant vector is in nullspace -> exact local mode 1_k.
    h_off = xp.full(n - 1, -1.0)
    h_diag = xp.full(n, 2.0)
    h_diag[0] = 1.0
    h_diag[-1] = 1.0
    h = sparse.diags([h_off, h_diag, h_off], offsets=[-1, 0, 1], format="csr")
    op = add_overlap(partition, coords, lattice, overlap_hops=2, graph=h)

    # Inject exact constant local vector on each domain.
    spectrum = LocalSpectrum(
        eigenvalues=[xp.asarray([0.0]) for _ in range(op.n_domains)],
        eigenvectors=[xp.ones((idx.size, 1), dtype=xp.float64) for idx in op.indices],
    )

    # Without normalization: sum of columns of P equals sum_k R_k^T D_k 1_k = 1 exactly.
    basis_raw = assemble_basis(op, spectrum, apply_pou=True, normalize_columns=False)
    p_raw = basis_raw.prolongation.toarray()
    xp.testing.assert_allclose(p_raw.sum(axis=1), xp.ones(n), atol=1e-12)

    # With normalization: columns have unit 2-norm and 1 still lies in range(P).
    basis_norm = assemble_basis(op, spectrum, apply_pou=True, normalize_columns=True)
    p_norm = basis_norm.prolongation.toarray()
    xp.testing.assert_allclose(
        xp.linalg.norm(p_norm, axis=0), xp.ones(op.n_domains), atol=1e-12
    )
    coeffs, *_ = xp.linalg.lstsq(p_norm, xp.ones(n), rcond=None)
    xp.testing.assert_allclose(p_norm @ coeffs, xp.ones(n), atol=1e-12)


def test_zero_norm_boundary_mode_dropped():
    """Modes supported only where PoU weight is 0 are dropped cleanly."""
    coords = xp.asarray(
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.5, 0.0, 0.0], [3.8, 0.0, 0.0]]
    )
    lattice = np.diag([4.0, 1.0, 1.0])
    partition = partition_orbitals(coords, lattice, (2, 1, 1))
    op = add_overlap(partition, coords, lattice, overlap_distance=1.1)

    # In domain 1, the outermost overlap orbital has distance == reach -> weight == 0.
    assert float(op.weights[1][-1]) == 0.0

    # Domain 0: 1 normal mode. Domain 1: 1 boundary-only mode (zero after D_1) + 1 core mode.
    v0 = xp.ones((op.indices[0].size, 1))
    v1_zero = xp.zeros((op.indices[1].size, 1))
    v1_zero[-1, 0] = 1.0
    v1_core = xp.zeros((op.indices[1].size, 1))
    v1_core[0, 0] = 1.0
    v1 = xp.concatenate([v1_zero, v1_core], axis=1)

    spectrum = LocalSpectrum(
        eigenvalues=[xp.asarray([1.0]), xp.asarray([2.0, 3.0])],
        eigenvectors=[v0, v1],
    )
    basis = assemble_basis(op, spectrum, apply_pou=True, normalize_columns=True)

    # Zero-norm mode in domain 1 must be dropped.
    assert basis.n_coarse == 2
    xp.testing.assert_allclose(basis.eigenvalues[1], xp.asarray([3.0]))
    xp.testing.assert_allclose(
        xp.linalg.norm(basis.prolongation.toarray(), axis=0), xp.ones(2), atol=1e-12
    )


def test_empty_domain_handled():
    """Domains with zero orbitals are skipped without error."""
    coords = xp.asarray([[0.0, 0.0, 0.0], [4.0, 0.0, 0.0]])
    lattice = np.diag([4.0, 1.0, 1.0])
    partition = partition_orbitals(coords, lattice, (4, 1, 1))
    op = add_overlap(partition, coords, lattice, overlap_distance=0.5)
    h = sparse.diags([xp.asarray([2.0, 3.0])], offsets=[0], format="csr")

    basis = build_basis(
        op,
        HamiltonianOverlapProblem(h),
        DenseHermitianEigenSolver(),
        SmallestModesSelector(2),
    )
    assert basis.n_domains == 4
    assert basis.n_coarse == 2
    assert [int(s) for s in basis.domain_sizes] == [1, 0, 0, 1]


def test_custom_local_eigenproblem_composition():
    """A custom LocalEigenproblem subclass (e.g., adding Re(Sigma)) composes seamlessly."""
    h, s, op = _chain_hs(n=8, partitions=(2, 1, 1), overlap_hops=1)
    sigma_diag = xp.zeros(8, dtype=xp.complex128)
    sigma_diag[0] = -0.3 - 0.5j
    sigma_diag[-1] = -0.3 - 0.5j
    sigma = sparse.diags([sigma_diag], offsets=[0], format="csr")

    class ShiftedRealSigmaProblem(LocalEigenproblem):
        def __init__(self, h_mat, s_mat, sig_mat):
            self._h_eff = (h_mat + 0.5 * (sig_mat + sig_mat.conj().T)).real.tocsr()
            self._s = s_mat.tocsr()

        def build(
            self, domain_id: int, overlapping: OverlappingPartition
        ) -> tuple[sparse.spmatrix, sparse.spmatrix | None]:
            idx = overlapping.indices[domain_id]
            return self._h_eff[idx, :][:, idx].tocsc(), self._s[idx, :][:, idx].tocsc()

    basis = build_basis(
        op,
        ShiftedRealSigmaProblem(h, s, sigma),
        DenseHermitianEigenSolver(),
        NearestModesSelector(target_energy=1.5, n_modes=2),
    )
    assert basis.n_coarse == 4
    assert basis.prolongation.shape == (8, 4)


def test_dense_solver_coarse_selector_and_energy_reuse():
    """DenseHermitianEigenSolver(selector=...) filters per domain and supports energy reuse."""
    h, s, op = _chain_hs(n=18, partitions=(3, 1, 1), overlap_hops=1)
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


def test_solve_local_eigenproblems_and_builder_spectrum_selector():
    """solve_local_eigenproblems and BasisBuilder.spectrum_selector filter per domain."""
    h, s, op = _chain_hs(n=12, partitions=(2, 1, 1), overlap_hops=1)
    problem = HamiltonianOverlapProblem(h, s)
    solver = DenseHermitianEigenSolver()

    spectrum = solve_local_eigenproblems(
        op, problem, solver, selector=SmallestModesSelector(3)
    )
    for k in range(op.n_domains):
        assert spectrum.eigenvalues[k].shape == (3,)
        assert spectrum.eigenvectors[k].shape == (op.indices[k].size, 3)
        assert spectrum.eigenvectors[k].base is None

    # Empty selection produces 0-column arrays cleanly.
    empty_spec = solve_local_eigenproblems(
        op, problem, solver, selector=WindowSelector(100.0, 200.0)
    )
    for k in range(op.n_domains):
        assert empty_spec.eigenvalues[k].shape == (0,)
        assert empty_spec.eigenvectors[k].shape == (op.indices[k].size, 0)

    # BasisBuilder with spectrum_selector caches only the pre-filtered modes.
    builder = BasisBuilder(
        op,
        problem,
        solver,
        selector=SmallestModesSelector(2),
        spectrum_selector=SmallestModesSelector(4),
    )
    basis = builder.build()
    assert builder.spectrum is not None
    assert all(v.shape[1] == 4 for v in builder.spectrum.eigenvectors)
    assert basis.n_coarse == 4


def test_build_basis_filters_during_solve():
    """One-shot build_basis invokes selector once per domain and matches BasisBuilder."""
    h, s, op = _chain_hs(n=12, partitions=(3, 1, 1), overlap_hops=1)
    problem = HamiltonianOverlapProblem(h, s)
    solver = DenseHermitianEigenSolver()
    inner_selector = NearestModesSelector(target_energy=1.5, n_modes=2)

    selector_calls = 0

    def counting_selector(vals, vecs):
        nonlocal selector_calls
        selector_calls += 1
        return inner_selector.select(vals, vecs)

    basis_oneshot = build_basis(op, problem, solver, selector=counting_selector)
    assert selector_calls == op.n_domains

    basis_ref = BasisBuilder(op, problem, solver).build(selector=inner_selector)
    assert basis_oneshot.n_coarse == basis_ref.n_coarse
    for k in range(op.n_domains):
        xp.testing.assert_allclose(
            basis_oneshot.eigenvalues[k], basis_ref.eigenvalues[k], atol=1e-12
        )


@pytest.mark.parametrize("complex_hopping", [False, True])
@pytest.mark.parametrize("non_orthogonal", [False, True])
def test_dense_general_solver_residual(complex_hopping: bool, non_orthogonal: bool):
    """DenseGeneralEigenSolver satisfies H_k V_k = S_k V_k Lambda_k and matches eigh."""
    h, s, op = _chain_hs(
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


def test_dense_general_solver_indefinite_overlap_and_cap():
    """DenseGeneralEigenSolver handles indefinite S (where eigh raises) and CAP."""
    h, s, op = _chain_hs(n=12, partitions=(2, 1, 1), overlap_hops=1)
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


def test_dense_general_solver_coarse_selector_and_energy_reuse():
    """DenseGeneralEigenSolver(selector=...) filters compactly and supports energy reuse."""
    h, s, op = _chain_hs(n=18, partitions=(3, 1, 1), overlap_hops=1)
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


def test_invalid_arguments():
    """Invalid inputs raise clear ValueError / TypeError."""
    h, s, op = _chain_hs(n=6, partitions=(2, 1, 1), overlap_hops=1)

    with pytest.raises(ValueError, match="square"):
        HamiltonianOverlapProblem(h[:4, :])
    with pytest.raises(ValueError, match="match"):
        HamiltonianOverlapProblem(h, s[:4, :4])
    with pytest.raises(ValueError, match="non-negative"):
        SmallestModesSelector(-1)
    with pytest.raises(ValueError, match="non-negative"):
        NearestModesSelector(1.0, -1)
    with pytest.raises(ValueError, match="e_min"):
        WindowSelector(3.0, 1.0)
    with pytest.raises(TypeError, match="LocalEigenproblem"):
        solve_local_eigenproblems(op, "bad", DenseHermitianEigenSolver())  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="LocalEigenSolver"):
        solve_local_eigenproblems(op, HamiltonianOverlapProblem(h), "bad")  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="selector"):
        DenseHermitianEigenSolver(selector="bad")  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="selector"):
        DenseGeneralEigenSolver(selector="bad")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="compute_module"):
        DenseGeneralEigenSolver(compute_module="bad")
    with pytest.raises(TypeError, match="selector"):
        solve_local_eigenproblems(
            op, HamiltonianOverlapProblem(h), DenseHermitianEigenSolver(), selector="bad"  # type: ignore[arg-type]
        )
    with pytest.raises(TypeError, match="selector"):
        BasisBuilder(
            op,
            HamiltonianOverlapProblem(h),
            DenseHermitianEigenSolver(),
            spectrum_selector="bad",  # type: ignore[arg-type]
        )
