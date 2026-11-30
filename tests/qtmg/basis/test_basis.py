# Copyright (c) 2024-2026 ETH Zurich and the authors of the qtmg package.

"""Synthetic unit tests for Hk-GenEO local basis assembly and orchestration."""

import numpy as np
import pytest

from qtmg.basis import (
    BasisBuilder,
    DenseHermitianEigenSolver,
    HamiltonianOverlapProblem,
    LocalSpectrum,
    NearestModesSelector,
    SmallestModesSelector,
    WindowSelector,
    assemble_basis,
    build_basis,
    solve_local_eigenproblems,
)
from qtmg.partitioning.core_partitioner import partition_orbitals
from qtmg.partitioning.overlap_addition import add_overlap
from qttools import sparse, xp


def test_spectrum_reuse_across_energies(chain_hs):
    """BasisBuilder caches LocalSpectrum so re-selecting at new energies does not re-solve."""
    h, s, op = chain_hs(n=12, partitions=(3, 1, 1), overlap_hops=1)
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


def test_solve_local_eigenproblems_and_builder_spectrum_selector(chain_hs):
    """solve_local_eigenproblems and BasisBuilder.spectrum_selector filter per domain."""
    h, s, op = chain_hs(n=12, partitions=(2, 1, 1), overlap_hops=1)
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


def test_build_basis_filters_during_solve(chain_hs):
    """One-shot build_basis invokes selector once per domain and matches BasisBuilder."""
    h, s, op = chain_hs(n=12, partitions=(3, 1, 1), overlap_hops=1)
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


def test_invalid_arguments(chain_hs):
    """Invalid pipeline inputs raise clear ValueError / TypeError."""
    h, _, op = chain_hs(n=6, partitions=(2, 1, 1), overlap_hops=1)
    problem = HamiltonianOverlapProblem(h)
    solver = DenseHermitianEigenSolver()

    with pytest.raises(TypeError, match="LocalEigenproblem"):
        solve_local_eigenproblems(op, "bad", solver)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="LocalEigenSolver"):
        solve_local_eigenproblems(op, problem, "bad")  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="selector"):
        solve_local_eigenproblems(
            op, problem, solver, selector="bad"  # type: ignore[arg-type]
        )
    with pytest.raises(TypeError, match="selector"):
        BasisBuilder(
            op,
            problem,
            solver,
            spectrum_selector="bad",  # type: ignore[arg-type]
        )

    spectrum = solve_local_eigenproblems(op, problem, solver)
    with pytest.raises(ValueError, match="norm_tol"):
        assemble_basis(op, spectrum, norm_tol=-1.0)

    wrong_spectrum = LocalSpectrum(
        eigenvalues=spectrum.eigenvalues[:1],
        eigenvectors=spectrum.eigenvectors[:1],
    )
    with pytest.raises(ValueError, match="domains"):
        assemble_basis(op, wrong_spectrum)
