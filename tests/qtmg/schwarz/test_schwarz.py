# Copyright (c) 2024-2026 ETH Zurich and the authors of the qtmg package.

"""Synthetic unit tests for the single-level Schwarz preconditioner."""

import numpy as np
import pytest

from qtmg.partitioning.core_partitioner import partition_orbitals
from qtmg.partitioning.overlap_addition import add_overlap
from qtmg.schwarz.schwarz import SchwarzPreconditioner
from qttools import sparse, xp
from qttools.wave_function_solver.superlu import SuperLU


def _chain_system(
    n: int = 8,
    partitions: tuple[int, int, int] = (2, 1, 1),
    overlap_hops: int = 1,
    boundary_sigma: complex = -0.5j,
):
    """1D tight-binding chain with open-boundary self-energy at both ends."""
    coords = xp.zeros((n, 3), dtype=float)
    coords[:, 0] = xp.arange(n, dtype=float)
    lattice = np.diag([float(n), 1.0, 1.0])
    partition = partition_orbitals(coords, lattice, partitions)

    # Tridiagonal matrix: 2.5 on diagonal, -1.0 on off-diagonals + boundary Sigma.
    diag = xp.full(n, 2.5 + 0.0j, dtype=xp.complex128)
    diag[0] += boundary_sigma
    diag[-1] += boundary_sigma
    off = xp.full(n - 1, -1.0 + 0.0j, dtype=xp.complex128)
    a = sparse.diags([off, diag, off], offsets=[-1, 0, 1], format="csr")

    op = add_overlap(partition, coords, lattice, overlap_hops=overlap_hops, graph=a)
    return coords, lattice, a, op


def test_requires_preprocess():
    """Applying the preconditioner before preprocess() raises RuntimeError."""
    _, _, _, op = _chain_system(n=4)
    precond = SchwarzPreconditioner(op, SuperLU)

    with pytest.raises(RuntimeError, match="preprocessed"):
        _ = precond @ xp.ones(4, dtype=xp.complex128)


def test_single_domain_exact_solve():
    """With a single domain and no CAP, Schwarz reproduces the exact inverse."""
    _, _, a, op = _chain_system(n=6, partitions=(1, 1, 1), overlap_hops=0)
    precond = SchwarzPreconditioner(op, SuperLU, cap_strength=0.0)
    precond.preprocess(a)

    b = xp.arange(1, 7, dtype=xp.complex128)
    x = precond @ b
    xp.testing.assert_allclose(a @ x, b, atol=1e-12)

    # 2D block RHS (for block GMRES).
    b_block = xp.stack([b, b.conj() + 1j], axis=1)
    x_block = precond @ b_block
    assert x_block.shape == b_block.shape
    xp.testing.assert_allclose(a @ x_block, b_block, atol=1e-12)


@pytest.mark.parametrize("cap_strength", [2.0, -1.5])
def test_quadratic_cap_potential_values(cap_strength: float):
    """CAP adds i * cap_strength * (d / reach)**2 to the diagonal of A_kk."""
    # Asymmetric orbital positions so domain 0 and domain 1 have different overlap distances:
    # Domain 0: x in [0, 2) -> {0.0, 1.0}; Domain 1: x in [2, 4] -> {2.5, 3.8}.
    # Global reach = 1.0 (from domain 1's overlap orbital at x=1.0).
    coords = xp.asarray(
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.5, 0.0, 0.0], [3.8, 0.0, 0.0]]
    )
    lattice = np.diag([4.0, 1.0, 1.0])
    partition = partition_orbitals(coords, lattice, (2, 1, 1))
    op = add_overlap(partition, coords, lattice, overlap_distance=1.1)

    a = sparse.eye(4, format="csr", dtype=xp.complex128) * 3.0
    precond = SchwarzPreconditioner(op, SuperLU, cap_strength=cap_strength)
    precond.preprocess(a)

    # Domain 0: core [0, 1] (d=0), overlap [2] (d=0.5) -> CAP = i * s * [0, 0, 0.25].
    diag_0 = precond._submatrices[0].diagonal()
    xp.testing.assert_allclose(
        diag_0,
        xp.asarray([3.0, 3.0, 3.0 + 1j * cap_strength * 0.25]),
        atol=1e-12,
    )

    # Domain 1: core [2, 3] (d=0), overlap [1] (d=1.0) -> CAP = i * s * [0, 0, 1.0].
    diag_1 = precond._submatrices[1].diagonal()
    xp.testing.assert_allclose(
        diag_1,
        xp.asarray([3.0, 3.0, 3.0 + 1j * cap_strength * 1.0]),
        atol=1e-12,
    )


def test_ras_vs_weighted_mode():
    """Verify RAS and weighted partition-of-unity combination against dense solves."""
    _, _, a, op = _chain_system(n=6, partitions=(2, 1, 1), overlap_hops=1)
    a_dense = a.toarray()
    b = xp.arange(1, 7, dtype=xp.complex128)

    # Hand-computed local solves.
    z = []
    for k in range(op.n_domains):
        idx = op.indices[k]
        z.append(xp.linalg.solve(a_dense[xp.ix_(idx, idx)], b[idx]))

    expected_ras = xp.zeros(6, dtype=xp.complex128)
    expected_weighted = xp.zeros(6, dtype=xp.complex128)
    for k in range(op.n_domains):
        idx = op.indices[k]
        n_core = op.n_core(k)
        expected_ras[idx[:n_core]] = z[k][:n_core]
        expected_weighted[idx] += op.weights[k] * z[k]

    ras = SchwarzPreconditioner(op, SuperLU, cap_strength=0.0, mode="ras")
    ras.preprocess(a)
    xp.testing.assert_allclose(ras @ b, expected_ras, atol=1e-12)

    weighted = SchwarzPreconditioner(op, SuperLU, cap_strength=0.0, mode="weighted")
    weighted.preprocess(a)
    xp.testing.assert_allclose(weighted @ b, expected_weighted, atol=1e-12)


def test_linear_operator_and_block_matmat():
    """SchwarzPreconditioner works as a LinearOperator for 1D and 2D block RHS."""
    _, _, a, op = _chain_system(n=8, partitions=(2, 1, 1), overlap_hops=1)
    precond = SchwarzPreconditioner(op, lambda: SuperLU(), cap_strength=1.0)
    precond.preprocess(a)

    assert isinstance(precond, sparse.linalg.LinearOperator)
    assert precond.shape == (8, 8)
    assert precond.dtype == xp.dtype(xp.complex128)

    rng = np.random.default_rng(0)
    x_block = xp.asarray(rng.standard_normal((8, 3)) + 1j * rng.standard_normal((8, 3)))
    y_block = precond @ x_block
    assert y_block.shape == (8, 3)

    for col in range(3):
        xp.testing.assert_allclose(
            y_block[:, col], precond @ x_block[:, col], atol=1e-12
        )


def test_empty_domain_handled():
    """Domains with zero orbitals are skipped without error."""
    coords = xp.asarray([[0.0, 0.0, 0.0], [4.0, 0.0, 0.0]])
    lattice = np.diag([4.0, 1.0, 1.0])
    partition = partition_orbitals(coords, lattice, (4, 1, 1))
    op = add_overlap(partition, coords, lattice, overlap_distance=0.5)
    a = sparse.diags(
        [xp.asarray([2.0, 3.0], dtype=xp.complex128)], offsets=[0], format="csr"
    )

    precond = SchwarzPreconditioner(op, SuperLU, cap_strength=1.0)
    precond.preprocess(a)

    b = xp.asarray([4.0, 9.0], dtype=xp.complex128)
    xp.testing.assert_allclose(precond @ b, xp.asarray([2.0, 3.0]), atol=1e-12)


def test_reduces_gmres_iterations():
    """Preconditioned GMRES converges faster than unpreconditioned GMRES."""
    _, _, a, op = _chain_system(n=40, partitions=(4, 1, 1), overlap_hops=2)
    b = xp.zeros(40, dtype=xp.complex128)
    b[0] = 1.0

    precond = SchwarzPreconditioner(op, SuperLU, cap_strength=0.5)
    precond.preprocess(a)

    iters_unpre = 0
    iters_pre = 0

    def _cb_unpre(_):
        nonlocal iters_unpre
        iters_unpre += 1

    def _cb_pre(_):
        nonlocal iters_pre
        iters_pre += 1

    x_unpre, info_unpre = sparse.linalg.gmres(
        a, b, rtol=1e-10, restart=5, callback=_cb_unpre
    )
    x_pre, info_pre = sparse.linalg.gmres(
        a, b, M=precond, rtol=1e-10, restart=5, callback=_cb_pre
    )

    assert info_unpre == 0 and info_pre == 0
    xp.testing.assert_allclose(a @ x_pre, b, atol=1e-9)
    xp.testing.assert_allclose(x_pre, x_unpre, atol=1e-9)
    assert iters_pre < iters_unpre


def test_invalid_arguments():
    """Invalid solver_factory, mode, or preprocess matrix shape raise errors."""
    _, _, a, op = _chain_system(n=4)

    with pytest.raises(TypeError, match="callable"):
        SchwarzPreconditioner(op, SuperLU())  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="mode"):
        SchwarzPreconditioner(op, SuperLU, mode="invalid")

    precond = SchwarzPreconditioner(op, SuperLU)
    with pytest.raises(ValueError, match="shape"):
        precond.preprocess(a[:3, :3])


def test_close_and_context_manager():
    """Closing the preconditioner releases submatrices and resets solvers."""
    _, _, a, op = _chain_system(n=6, partitions=(2, 1, 1), overlap_hops=1)
    b = xp.ones(6, dtype=xp.complex128)

    with SchwarzPreconditioner(op, SuperLU, cap_strength=0.5) as precond:
        precond.preprocess(a)
        y = precond @ b
        assert y.shape == b.shape
        assert precond._submatrices is not None

    assert precond._submatrices is None
    assert not precond.is_analyzed
    assert not precond.is_factorized
    assert all(not solver.is_factorized for solver in precond._solvers)
    with pytest.raises(RuntimeError, match="preprocessed"):
        _ = precond @ b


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


def test_analyze_and_factorize_lifecycle():
    """Explicit analyze -> factorize -> reset lifecycle and state guards."""
    _, _, a, op = _chain_system(n=8, partitions=(2, 1, 1), overlap_hops=1)
    b = xp.arange(1, 9, dtype=xp.complex128)

    ref = SchwarzPreconditioner(op, SuperLU, cap_strength=0.5, mode="ras")
    ref.preprocess(a)

    with SchwarzPreconditioner(op, _CountingSuperLU, cap_strength=0.5, mode="ras") as p:
        assert not p.is_analyzed
        assert not p.is_factorized

        with pytest.raises(RuntimeError, match="analyzed"):
            p.factorize(a)

        p.analyze(a)
        assert p.is_analyzed
        assert not p.is_factorized

        with pytest.raises(RuntimeError, match="factorized"):
            _ = p @ b

        p.factorize(a)
        assert p.is_analyzed
        assert p.is_factorized
        xp.testing.assert_allclose(p @ b, ref @ b, atol=1e-12)

        p.reset()
        assert not p.is_analyzed
        assert not p.is_factorized
        assert p._submatrices is None
        with pytest.raises(RuntimeError, match="analyzed"):
            p.factorize(a)

        p.analyze(a)
        p.factorize(a)
        xp.testing.assert_allclose(p @ b, ref @ b, atol=1e-12)

    ref.close()


def test_analyze_once_factorize_multiple_energies():
    """Symbolic analysis is reused across multiple factorize calls on same sparsity."""
    _, _, a1, op = _chain_system(n=8, partitions=(2, 1, 1), overlap_hops=1)
    a2 = (a1 + sparse.eye(8, format="csr", dtype=xp.complex128) * 1.75).tocsr()
    b = xp.arange(1, 9, dtype=xp.complex128)

    ref1 = SchwarzPreconditioner(op, SuperLU, cap_strength=0.5, mode="ras")
    ref1.preprocess(a1)
    ref2 = SchwarzPreconditioner(op, SuperLU, cap_strength=0.5, mode="ras")
    ref2.preprocess(a2)

    with SchwarzPreconditioner(op, _CountingSuperLU, cap_strength=0.5, mode="ras") as p:
        p.analyze(a1)
        indptr_refs = [m.indptr for m in p._submatrices]
        indices_refs = [m.indices for m in p._submatrices]

        p.factorize(a1)
        xp.testing.assert_allclose(p @ b, ref1 @ b, atol=1e-12)

        p.factorize(a2)
        xp.testing.assert_allclose(p @ b, ref2 @ b, atol=1e-12)

        for k, solver in enumerate(p._solvers):
            assert solver.base_solver.analyze_calls == 1
            assert solver.base_solver.factorize_calls == 2
            assert p._submatrices[k].indptr is indptr_refs[k]
            assert p._submatrices[k].indices is indices_refs[k]

    ref1.close()
    ref2.close()


def test_factorize_changed_sparsity_raises():
    """Calling factorize() with a different sparsity pattern raises ValueError."""
    _, _, a1, op = _chain_system(n=8, partitions=(2, 1, 1), overlap_hops=1)
    # Add a new nonzero entry (0, 2) inside domain 0.
    extra = sparse.csr_matrix(
        (
            xp.asarray([0.25 + 0.0j], dtype=xp.complex128),
            (xp.asarray([0]), xp.asarray([2])),
        ),
        shape=(8, 8),
    )
    a_changed = (a1 + extra).tocsr()

    with SchwarzPreconditioner(op, SuperLU, cap_strength=0.5) as p:
        p.analyze(a1)
        with pytest.raises(ValueError, match="sparsity pattern changed"):
            p.factorize(a_changed)


def test_preprocess_reuses_analysis_on_same_sparsity():
    """Repeated preprocess() calls reuse symbolic analysis when sparsity matches."""
    _, _, a1, op = _chain_system(n=8, partitions=(2, 1, 1), overlap_hops=1)
    a2 = (a1 + sparse.eye(8, format="csr", dtype=xp.complex128) * 2.5).tocsr()
    b = xp.arange(1, 9, dtype=xp.complex128)

    ref2 = SchwarzPreconditioner(op, SuperLU, cap_strength=0.5, mode="ras")
    ref2.preprocess(a2)

    with SchwarzPreconditioner(op, _CountingSuperLU, cap_strength=0.5, mode="ras") as p:
        p.preprocess(a1)
        p.preprocess(a2)
        xp.testing.assert_allclose(p @ b, ref2 @ b, atol=1e-12)
        for solver in p._solvers:
            assert solver.base_solver.analyze_calls == 1
            assert solver.base_solver.factorize_calls == 2

    ref2.close()


def test_cudss_analyze_once_factorize_multiple():
    """cuDSS subdomain solvers reuse symbolic analysis across factorize() calls."""
    from qttools.wave_function_solver.cudss import cuDSS, cudss_available

    if xp.__name__ != "cupy" or not cudss_available:
        pytest.skip("cuDSS requires the CuPy backend and nvmath cuDSS bindings.")

    _, _, a1, op = _chain_system(n=12, partitions=(2, 1, 1), overlap_hops=1)
    a2 = (a1 + sparse.eye(12, format="csr", dtype=xp.complex128) * 1.5).tocsr()
    b = xp.arange(1, 13, dtype=xp.complex128)

    ref1 = SchwarzPreconditioner(op, SuperLU, cap_strength=0.5, mode="ras")
    ref1.preprocess(a1)
    ref2 = SchwarzPreconditioner(op, SuperLU, cap_strength=0.5, mode="ras")
    ref2.preprocess(a2)

    with SchwarzPreconditioner(op, cuDSS, cap_strength=0.5, mode="ras") as p:
        p.analyze(a1)
        p.factorize(a1)
        xp.testing.assert_allclose(p @ b, ref1 @ b, atol=1e-11)

        p.factorize(a2)
        xp.testing.assert_allclose(p @ b, ref2 @ b, atol=1e-11)

    ref1.close()
    ref2.close()


@pytest.mark.parametrize("mode", ["ras", "weighted"])
@pytest.mark.parametrize("base_dtype", [xp.float64, xp.complex128])
def test_schwarz_woodbury_cap_matches_direct_cap(mode: str, base_dtype):
    """SchwarzPreconditioner with woodbury_cap=True matches direct CAP to machine precision."""
    n = 12
    coords = xp.zeros((n, 3), dtype=float)
    coords[:, 0] = xp.arange(n, dtype=float)
    lattice = np.diag([float(n), 1.0, 1.0])
    partition = partition_orbitals(coords, lattice, (3, 1, 1))

    diag = xp.full(n, 3.0, dtype=base_dtype)
    off = xp.full(n - 1, -1.0, dtype=base_dtype)
    a0 = sparse.diags([off, diag, off], offsets=[-1, 0, 1], format="csr")
    op = add_overlap(partition, coords, lattice, overlap_hops=2, graph=a0)

    rng = np.random.default_rng(21)
    b = xp.asarray(rng.standard_normal((n, 3)) + 1j * rng.standard_normal((n, 3)))

    ref = SchwarzPreconditioner(
        op, SuperLU, cap_strength=1.5, mode=mode, dtype=xp.complex128
    )
    ref.preprocess(a0.astype(xp.complex128))

    w_precond = SchwarzPreconditioner(
        op,
        lambda: SuperLU(matrix_dtype=base_dtype),
        cap_strength=1.5,
        mode=mode,
        dtype=xp.complex128,
        woodbury_cap=True,
    )
    w_precond.preprocess(a0)

    xp.testing.assert_allclose(w_precond @ b, ref @ b, atol=1e-11)
    xp.testing.assert_allclose(w_precond @ b[:, 0], ref @ b[:, 0], atol=1e-11)

    ref.close()
    w_precond.close()


@pytest.mark.parametrize("mode", ["ras", "weighted"])
@pytest.mark.parametrize("woodbury_cap", [False, True])
def test_schwarz_woodbury_obc_and_cap_matches_full_matrix(
    mode: str, woodbury_cap: bool
):
    """SchwarzPreconditioner on LowRankOperator matches full A_0 + U C V matrix."""
    from qtmg.basis.coarse_solve import CoarsePreconditioner
    from qtmg.gmres.gmres import gmres
    from qtmg.pipelines import two_level_preconditioner
    from qtmg.woodbury import LowRankBlock, LowRankOperator, LowRankUpdate

    n = 12
    coords = xp.zeros((n, 3), dtype=float)
    coords[:, 0] = xp.arange(n, dtype=float)
    lattice = np.diag([float(n), 1.0, 1.0])
    partition = partition_orbitals(coords, lattice, (3, 1, 1))

    diag = xp.full(n, 3.0, dtype=xp.float64)
    off = xp.full(n - 1, -1.0, dtype=xp.float64)
    a0 = sparse.diags([off, diag, off], offsets=[-1, 0, 1], format="csr")
    op = add_overlap(partition, coords, lattice, overlap_hops=1, graph=a0)

    rng = np.random.default_rng(31)
    blocks = []
    for orb_idx in (np.arange(0, 2), np.arange(n - 2, n)):
        u = xp.asarray(rng.standard_normal((2, 2)) + 1j * rng.standard_normal((2, 2)))
        v = xp.asarray(rng.standard_normal((2, 2)) + 1j * rng.standard_normal((2, 2)))
        eig = xp.asarray([2.0 + 0.5j, 1.8 + 0.7j])
        blocks.append(
            LowRankBlock(
                row_indices=xp.asarray(orb_idx, dtype=xp.int64),
                col_indices=xp.asarray(orb_idx, dtype=xp.int64),
                u=u,
                v=v,
                c_inv=-eig,
            )
        )
    obc_upd = LowRankUpdate.from_blocks(blocks, shape=(n, n))
    a_lr = LowRankOperator(a0, obc_upd)
    a_full = sparse.csr_matrix(a0.toarray().astype(xp.complex128) + obc_upd.to_dense())

    b = xp.asarray(rng.standard_normal((n, 2)) + 1j * rng.standard_normal((n, 2)))

    ref = SchwarzPreconditioner(
        op, SuperLU, cap_strength=0.8, mode=mode, dtype=xp.complex128
    )
    ref.preprocess(a_full)

    solver_dtype = xp.float64 if woodbury_cap else xp.complex128
    w_precond = SchwarzPreconditioner(
        op,
        lambda: SuperLU(matrix_dtype=solver_dtype),
        cap_strength=0.8,
        mode=mode,
        dtype=xp.complex128,
        woodbury_cap=woodbury_cap,
    )
    w_precond.preprocess(a_lr)

    xp.testing.assert_allclose(w_precond @ b, ref @ b, atol=1e-11)

    # Also verify CoarsePreconditioner + two_level_preconditioner work with LowRankOperator.
    p_mat = sparse.csc_matrix(
        xp.asarray(rng.standard_normal((n, 4)) + 1j * rng.standard_normal((n, 4)))
    )
    coarse_ref = CoarsePreconditioner(p_mat, SuperLU, dtype=xp.complex128)
    coarse_lr = CoarsePreconditioner(p_mat, SuperLU, dtype=xp.complex128)
    pipe_ref = two_level_preconditioner(ref, coarse_ref, mode="vcycle")
    pipe_lr = two_level_preconditioner(w_precond, coarse_lr, mode="vcycle")
    pipe_ref.preprocess(a_full)
    pipe_lr.preprocess(a_lr)
    xp.testing.assert_allclose(pipe_lr @ b, pipe_ref @ b, atol=1e-11)

    x_sol, info = gmres(a_lr, b, M=pipe_lr, rtol=1e-10, restart=n, maxiter=2)
    assert info == 0
    xp.testing.assert_allclose(a_full @ x_sol, b, atol=1e-9)

    pipe_ref.close()
    pipe_lr.close()


def test_cudss_woodbury_real_ldlt():
    """cuDSS with symmetric_indefinite + upper view works with Woodbury CAP & OBC."""
    from qtmg.woodbury import LowRankBlock, LowRankOperator, LowRankUpdate
    from qttools.wave_function_solver.cudss import cuDSS, cudss_available

    if xp.__name__ != "cupy" or not cudss_available:
        pytest.skip("cuDSS requires the CuPy backend and nvmath cuDSS bindings.")

    n = 12
    coords = xp.zeros((n, 3), dtype=float)
    coords[:, 0] = xp.arange(n, dtype=float)
    lattice = np.diag([float(n), 1.0, 1.0])
    partition = partition_orbitals(coords, lattice, (2, 1, 1))

    diag = xp.full(n, 3.0, dtype=xp.float64)
    off = xp.full(n - 1, -1.0, dtype=xp.float64)
    a0 = sparse.diags([off, diag, off], offsets=[-1, 0, 1], format="csr")
    op = add_overlap(partition, coords, lattice, overlap_hops=1, graph=a0)

    rng = np.random.default_rng(42)
    u = xp.asarray(rng.standard_normal((2, 2)) + 1j * rng.standard_normal((2, 2)))
    v = xp.asarray(rng.standard_normal((2, 2)) + 1j * rng.standard_normal((2, 2)))
    eig = xp.asarray([2.1 + 0.4j, 1.7 + 0.6j])
    obc_upd = LowRankUpdate.from_blocks(
        [
            LowRankBlock(
                row_indices=xp.asarray([0, 1], dtype=xp.int64),
                col_indices=xp.asarray([0, 1], dtype=xp.int64),
                u=u,
                v=v,
                c_inv=-eig,
            )
        ],
        shape=(n, n),
    )
    a_lr = LowRankOperator(a0, obc_upd)
    a_full = sparse.csr_matrix(a0.toarray().astype(xp.complex128) + obc_upd.to_dense())
    b = xp.asarray(rng.standard_normal((n, 2)) + 1j * rng.standard_normal((n, 2)))

    ref = SchwarzPreconditioner(
        op, SuperLU, cap_strength=0.8, mode="ras", dtype=xp.complex128
    )
    ref.preprocess(a_full)

    with SchwarzPreconditioner(
        op,
        lambda: cuDSS(
            matrix_dtype=xp.float64,
            matrix_property="symmetric_indefinite",
            matrix_view="upper",
        ),
        cap_strength=0.8,
        mode="ras",
        dtype=xp.complex128,
        woodbury_cap=True,
    ) as w_cudss:
        w_cudss.analyze(a_lr)
        w_cudss.factorize(a_lr)
        xp.testing.assert_allclose(w_cudss @ b, ref @ b, atol=1e-11)

    ref.close()


def test_cudss_direct_cap_complex_symmetric_upper():
    """cuDSS complex symmetric_indefinite + upper matches full reference for direct CAP on real symmetric A_0."""
    from qtmg.woodbury import LowRankBlock, LowRankOperator, LowRankUpdate
    from qttools.wave_function_solver.cudss import cuDSS, cudss_available

    if xp.__name__ != "cupy" or not cudss_available:
        pytest.skip("cuDSS requires the CuPy backend and nvmath cuDSS bindings.")

    n = 12
    coords = xp.zeros((n, 3), dtype=float)
    coords[:, 0] = xp.arange(n, dtype=float)
    lattice = np.diag([float(n), 1.0, 1.0])
    partition = partition_orbitals(coords, lattice, (2, 1, 1))

    diag = xp.full(n, 3.0, dtype=xp.float64)
    off = xp.full(n - 1, -1.0, dtype=xp.float64)
    a0 = sparse.diags([off, diag, off], offsets=[-1, 0, 1], format="csr")
    op = add_overlap(partition, coords, lattice, overlap_hops=1, graph=a0)

    rng = np.random.default_rng(43)
    u = xp.asarray(rng.standard_normal((2, 2)) + 1j * rng.standard_normal((2, 2)))
    v = xp.asarray(rng.standard_normal((2, 2)) + 1j * rng.standard_normal((2, 2)))
    eig = xp.asarray([2.1 + 0.4j, 1.7 + 0.6j])
    obc_upd = LowRankUpdate.from_blocks(
        [
            LowRankBlock(
                row_indices=xp.asarray([0, 1], dtype=xp.int64),
                col_indices=xp.asarray([0, 1], dtype=xp.int64),
                u=u,
                v=v,
                c_inv=-eig,
            )
        ],
        shape=(n, n),
    )
    a_lr = LowRankOperator(a0, obc_upd)
    a_full = sparse.csr_matrix(a0.toarray().astype(xp.complex128) + obc_upd.to_dense())
    b = xp.asarray(rng.standard_normal((n, 2)) + 1j * rng.standard_normal((n, 2)))

    ref = SchwarzPreconditioner(
        op, SuperLU, cap_strength=0.8, mode="ras", dtype=xp.complex128
    )
    ref.preprocess(a_full)

    with SchwarzPreconditioner(
        op,
        lambda: cuDSS(
            matrix_dtype=xp.complex128,
            matrix_property="symmetric_indefinite",
            matrix_view="upper",
        ),
        cap_strength=0.8,
        mode="ras",
        dtype=xp.complex128,
        woodbury_cap=False,
    ) as cs_cudss:
        cs_cudss.analyze(a_lr)
        cs_cudss.factorize(a_lr)
        xp.testing.assert_allclose(cs_cudss @ b, ref @ b, atol=1e-11)

    ref.close()


def test_schwarz_clear_woodbury_state_preserves_analysis():
    """clear_woodbury_state frees Woodbury buffers while preserving symbolic analysis."""
    n = 12
    coords = xp.zeros((n, 3), dtype=float)
    coords[:, 0] = xp.arange(n, dtype=float)
    lattice = np.diag([float(n), 1.0, 1.0])
    partition = partition_orbitals(coords, lattice, (2, 1, 1))

    diag = xp.full(n, 3.0, dtype=xp.float64)
    off = xp.full(n - 1, -1.0, dtype=xp.float64)
    a0 = sparse.diags([off, diag, off], offsets=[-1, 0, 1], format="csr")
    op = add_overlap(partition, coords, lattice, overlap_hops=1, graph=a0)

    rng = np.random.default_rng(44)
    b = xp.asarray(rng.standard_normal((n, 2)) + 1j * rng.standard_normal((n, 2)))

    with SchwarzPreconditioner(
        op,
        lambda: SuperLU(matrix_dtype=xp.float64),
        cap_strength=0.5,
        mode="ras",
        dtype=xp.complex128,
        woodbury_cap=True,
    ) as precond:
        precond.analyze(a0)
        precond.factorize(a0)
        y1 = precond @ b
        assert precond.get_memory_info()["woodbury_total_bytes"] > 0

        precond.clear_woodbury_state()
        assert precond.is_analyzed
        assert not precond.is_factorized
        assert precond.get_memory_info()["woodbury_total_bytes"] == 0

        # Re-factorize without re-analyzing.
        precond.factorize(a0)
        y2 = precond @ b
        xp.testing.assert_allclose(y2, y1, atol=1e-12)


@pytest.mark.parametrize("mode", ["ras", "weighted"])
def test_schwarz_fp32_preconditioner_with_fp64_gmres(mode):
    """complex64 subdomain solves inside complex128 GMRES converge to fp64 rtol=1e-6."""
    from qtmg.gmres.gmres import gmres

    _, _, a, op = _chain_system(n=24, partitions=(4, 1, 1), overlap_hops=2)
    rng = np.random.default_rng(77)
    b = xp.asarray(rng.standard_normal((24, 3)) + 1j * rng.standard_normal((24, 3)))

    with SchwarzPreconditioner(
        op,
        lambda: SuperLU(matrix_dtype=xp.complex64),
        cap_strength=0.5,
        mode=mode,
        dtype=xp.complex128,
    ) as precond:
        precond.preprocess(a)
        assert precond.get_memory_info()["solver_dtype"] == "complex64"
        x, info = gmres(a, b, M=precond, rtol=1e-6, restart=30, maxiter=5)
        assert info == 0
        assert x.dtype == xp.complex128
        rel_res = float(xp.linalg.norm(a @ x - b) / xp.linalg.norm(b))
        assert rel_res < 1e-6


def test_schwarz_grumps_subdomain_solver():
    """SchwarzPreconditioner with GRUMPS complex symmetric LDL^T converges in GMRES."""
    if xp.__name__ != "cupy":
        pytest.skip("GRUMPS Schwarz test requires CuPy GPU backend.")

    from qtmg.gmres.gmres import gmres
    from qttools.wave_function_solver.grumps import Grumps, grumps_available

    if not grumps_available:
        pytest.skip("GRUMPS shim library is not available.")

    _, _, a, op = _chain_system(n=24, partitions=(4, 1, 1), overlap_hops=2)
    rng = np.random.default_rng(88)
    b = xp.asarray(rng.standard_normal((24, 3)) + 1j * rng.standard_normal((24, 3)))

    with SchwarzPreconditioner(
        op,
        lambda: Grumps(
            matrix_dtype=xp.complex128,
            matrix_property="symmetric_indefinite",
            matrix_view="full",
        ),
        cap_strength=0.5,
        mode="ras",
        dtype=xp.complex128,
    ) as precond:
        precond.preprocess(a)
        mem_info = precond.get_memory_info()
        assert mem_info["solver_dtype"] == "complex128"
        assert mem_info["solver_view"] == "full"
        x, info = gmres(a, b, M=precond, rtol=1e-6, restart=30, maxiter=5)
        assert info == 0
        rel_res = float(xp.linalg.norm(a @ x - b) / xp.linalg.norm(b))
        assert rel_res < 1e-6
