# Copyright (c) 2024-2026 ETH Zurich and the authors of the qtmg package.

"""Unit tests for the restarted Block GMRES solver."""

import numpy as np
import pytest

from qtmg.gmres.gmres import BlockGMRES, _balanced_chunk_bounds, gmres
from qtmg.partitioning.core_partitioner import partition_orbitals
from qtmg.partitioning.overlap_addition import add_overlap
from qtmg.schwarz.schwarz import SchwarzPreconditioner
from qttools import sparse, xp
from qttools.wave_function_solver.superlu import SuperLU


def _chain_system(
    n: int = 24,
    partitions: tuple[int, int, int] = (3, 1, 1),
    overlap_hops: int = 2,
    boundary_sigma: complex = -0.5j,
):
    """1D tight-binding chain with open-boundary self-energy at both ends."""
    coords = xp.zeros((n, 3), dtype=float)
    coords[:, 0] = xp.arange(n, dtype=float)
    lattice = np.diag([float(n), 1.0, 1.0])
    partition = partition_orbitals(coords, lattice, partitions)

    diag = xp.full(n, 2.5 + 0.0j, dtype=xp.complex128)
    diag[0] += boundary_sigma
    diag[-1] += boundary_sigma
    off = xp.full(n - 1, -1.0 + 0.0j, dtype=xp.complex128)
    a = sparse.diags([off, diag, off], offsets=[-1, 0, 1], format="csr")

    op = add_overlap(partition, coords, lattice, overlap_hops=overlap_hops, graph=a)
    return a, op


@pytest.mark.parametrize("dtype", [xp.float64, xp.complex128])
def test_1d_and_2d_unpreconditioned(dtype):
    """BlockGMRES and gmres solve 1D and 2D systems accurately."""
    n = 16
    rng = np.random.default_rng(42)
    diag = xp.full(n, 4.0, dtype=dtype)
    off = xp.full(n - 1, -1.0, dtype=dtype)
    a = sparse.diags([off, diag, off], offsets=[-1, 0, 1], format="csr")

    b_1d = xp.asarray(rng.standard_normal(n), dtype=dtype)
    if xp.issubdtype(dtype, xp.complexfloating):
        b_1d = b_1d + 1j * xp.asarray(rng.standard_normal(n), dtype=dtype)

    x_1d, info_1d = gmres(a, b_1d, rtol=1e-10)
    assert info_1d == 0
    assert x_1d.shape == (n,)
    xp.testing.assert_allclose(a @ x_1d, b_1d, atol=1e-9)

    b_2d = xp.asarray(rng.standard_normal((n, 4)), dtype=dtype)
    if xp.issubdtype(dtype, xp.complexfloating):
        b_2d = b_2d + 1j * xp.asarray(rng.standard_normal((n, 4)), dtype=dtype)

    solver = BlockGMRES(rtol=1e-10, restart=8)
    x_2d, info_2d = solver.solve(a, b_2d)
    assert info_2d == 0
    assert x_2d.shape == (n, 4)
    xp.testing.assert_allclose(a @ x_2d, b_2d, atol=1e-9)


@pytest.mark.parametrize("precond_side", ["right", "left"])
def test_preconditioning_sides_with_schwarz(precond_side: str):
    """Both right and left preconditioning work with SchwarzPreconditioner."""
    a, op = _chain_system(n=36, partitions=(4, 1, 1), overlap_hops=2)
    precond = SchwarzPreconditioner(op, SuperLU, cap_strength=0.5)
    precond.preprocess(a)

    rng = np.random.default_rng(7)
    b = xp.asarray(
        rng.standard_normal((36, 3)) + 1j * rng.standard_normal((36, 3)),
        dtype=xp.complex128,
    )

    x_unpre, info_unpre, hist_unpre, _ = gmres(
        a, b, rtol=1e-10, restart=5, maxiter=50, debug=True
    )
    x_pre, info_pre, hist_pre, col_res_pre = gmres(
        a,
        b,
        M=precond,
        precond_side=precond_side,
        rtol=1e-10,
        restart=5,
        maxiter=50,
        debug=True,
    )

    assert info_unpre == 0 and info_pre == 0
    xp.testing.assert_allclose(a @ x_pre, b, atol=1e-8)
    xp.testing.assert_allclose(x_pre, x_unpre, atol=1e-8)
    assert len(hist_pre) == 3
    assert len(hist_pre[0]) < len(hist_unpre[0])
    xp.testing.assert_allclose(
        col_res_pre, xp.linalg.norm(b - a @ x_pre, axis=0), atol=1e-12
    )


@pytest.mark.parametrize("chunk_size", [None, 1, 2, 3])
def test_rhs_chunking(chunk_size: int | None):
    """Chunking over RHS columns produces the same solution as solving all at once."""
    a, op = _chain_system(n=20, partitions=(2, 1, 1), overlap_hops=1)
    precond = SchwarzPreconditioner(op, SuperLU, cap_strength=0.5)
    precond.preprocess(a)

    rng = np.random.default_rng(123)
    b = xp.asarray(
        rng.standard_normal((20, 5)) + 1j * rng.standard_normal((20, 5)),
        dtype=xp.complex128,
    )

    x, info, hist, col_res = gmres(
        a,
        b,
        M=precond,
        rtol=1e-10,
        restart=6,
        chunk_size=chunk_size,
        debug=True,
    )

    assert info == 0
    assert x.shape == (20, 5)
    assert len(hist) == 5
    assert col_res.shape == (5,)
    xp.testing.assert_allclose(a @ x, b, atol=1e-9)
    assert bool(xp.all(col_res <= 1e-8))


@pytest.mark.parametrize(
    ("m", "max_chunk", "expected_sizes"),
    [
        (42, 20, [14, 14, 14]),
        (41, 20, [14, 14, 13]),
        (21, 20, [11, 10]),
        (20, 20, [20]),
        (5, 3, [3, 2]),
        (7, 3, [3, 2, 2]),
        (4, 1, [1, 1, 1, 1]),
    ],
)
def test_balanced_chunk_bounds(m: int, max_chunk: int, expected_sizes: list[int]):
    """Chunk bounds cover all columns contiguously with balanced sizes <= max_chunk."""
    bounds = _balanced_chunk_bounds(m, max_chunk)
    sizes = [end - start for start, end in bounds]
    assert sizes == expected_sizes
    assert bounds[0][0] == 0
    assert bounds[-1][1] == m
    for (_, end_prev), (start_next, _) in zip(bounds, bounds[1:]):
        assert end_prev == start_next


def test_balanced_chunking_in_solve():
    """BlockGMRES.solve dispatches balanced chunks instead of a tiny tail chunk."""
    a, _ = _chain_system(n=20, partitions=(2, 1, 1), overlap_hops=1)
    rng = np.random.default_rng(99)
    b = xp.asarray(
        rng.standard_normal((20, 7)) + 1j * rng.standard_normal((20, 7)),
        dtype=xp.complex128,
    )

    seen_widths: list[int] = []

    def identity_precond(x):
        seen_widths.append(x.shape[1])
        return x

    x, info = gmres(
        a,
        b,
        M=identity_precond,
        rtol=1e-10,
        restart=10,
        chunk_size=3,
    )

    assert info == 0
    xp.testing.assert_allclose(a @ x, b, atol=1e-9)
    # 7 columns with chunk_size=3 must split as [3, 2, 2], never [3, 3, 1].
    assert set(seen_widths) == {2, 3}


def test_rank_deficient_rhs_and_zero_rhs():
    """Duplicate/zero RHS columns are handled cleanly without breakdown."""
    a, _ = _chain_system(n=12, partitions=(2, 1, 1), overlap_hops=1)
    b0 = xp.zeros((12, 2), dtype=xp.complex128)
    x0, info0 = gmres(a, b0, rtol=1e-8, atol=1e-12)
    assert info0 == 0
    xp.testing.assert_allclose(x0, b0, atol=1e-12)

    col = xp.arange(1, 13, dtype=xp.complex128)
    b_dup = xp.stack([col, 2.0 * col, xp.zeros_like(col)], axis=1)
    x_dup, info_dup = gmres(a, b_dup, rtol=1e-10)
    assert info_dup == 0
    xp.testing.assert_allclose(a @ x_dup, b_dup, atol=1e-9)


def test_non_convergence_and_callbacks():
    """Non-convergent solve returns positive info; callbacks are invoked."""
    a, _ = _chain_system(n=30, partitions=(3, 1, 1), overlap_hops=1)
    b = xp.ones((30, 2), dtype=xp.complex128)

    norms = []
    xs = []

    x_nc, info_nc = gmres(
        a,
        b,
        rtol=1e-14,
        restart=2,
        maxiter=2,
        callback=norms.append,
        callback_type="pr_norm",
    )
    assert info_nc == 2
    assert len(norms) == 4
    assert x_nc.shape == (30, 2)

    gmres(
        a,
        b,
        rtol=1e-14,
        restart=2,
        maxiter=1,
        callback=xs.append,
        callback_type="x",
    )
    assert len(xs) == 2
    assert xs[0].shape == (30, 2)


def test_callable_preconditioner_and_x0():
    """Callable preconditioner and non-zero initial guess x0 work properly."""
    n = 10
    a = sparse.diags([xp.full(n, 5.0, dtype=xp.float64)], offsets=[0], format="csr")
    b = xp.arange(1, n + 1, dtype=xp.float64)
    x0 = b / 5.0 + 1e-3

    x, info = gmres(a, b, x0=x0, M=lambda v: v / 5.0, rtol=1e-12)
    assert info == 0
    xp.testing.assert_allclose(a @ x, b, atol=1e-11)


def test_invalid_arguments():
    """Invalid parameters or incompatible shapes raise ValueError."""
    a = sparse.eye(4, format="csr", dtype=xp.complex128)
    b = xp.ones((4, 2), dtype=xp.complex128)

    with pytest.raises(ValueError, match="precond_side"):
        BlockGMRES(precond_side="both")
    with pytest.raises(ValueError, match="restart"):
        BlockGMRES(restart=0)
    with pytest.raises(ValueError, match="chunk_size"):
        BlockGMRES(chunk_size=0)
    with pytest.raises(ValueError, match="deflation_tol"):
        BlockGMRES(deflation_tol=-1e-6)
    with pytest.raises(ValueError, match="Incompatible shapes"):
        BlockGMRES().solve(a, xp.ones((3, 2), dtype=xp.complex128))
    with pytest.raises(ValueError, match="x0 shape"):
        BlockGMRES().solve(a, b, x0=xp.ones((4, 1), dtype=xp.complex128))
    with pytest.raises(ValueError, match="callback_type"):
        BlockGMRES().solve(a, b, callback=lambda _: None, callback_type="invalid")


def test_initial_deflation_and_imbalanced_scales():
    """Initial rank-deficient and wildly scaled RHS columns deflate cleanly."""
    a, _ = _chain_system(n=24, partitions=(3, 1, 1), overlap_hops=1)
    rng = np.random.default_rng(11)
    v1 = xp.asarray(rng.standard_normal(24) + 1j * rng.standard_normal(24))
    v2 = xp.asarray(rng.standard_normal(24) + 1j * rng.standard_normal(24))
    # Cols 0 & 1 are linearly dependent; col 2 is 1e-6 scaled; col 3 is zero.
    b = xp.stack([v1, 3.5 * v1, 1e-6 * v2, xp.zeros_like(v1)], axis=1)

    seen_widths: list[int] = []

    def tracking_precond(x):
        seen_widths.append(x.shape[1])
        return x

    x, info = gmres(
        a,
        b,
        M=tracking_precond,
        rtol=1e-10,
        restart=15,
        deflation_tol=1e-12,
    )
    assert info == 0
    # Zero col locked out + duplicate col deflated -> all Arnoldi steps have width 2;
    # the final right-preconditioned reconstruction applies M to the 3 non-zero RHS cols.
    assert max(seen_widths[:-1]) == 2
    assert seen_widths[-1] == 3
    col_res = xp.linalg.norm(b - a @ x, axis=0)
    col_b = xp.linalg.norm(b, axis=0)
    assert float(col_res[0] / col_b[0]) <= 1e-9
    assert float(col_res[1] / col_b[1]) <= 1e-9
    assert float(col_res[2] / col_b[2]) <= 1e-9
    assert float(col_res[3]) <= 1e-12


def test_in_cycle_krylov_deflation_and_happy_breakdown():
    """In-cycle invariant subspace triggers Krylov deflation (p_j shrinks and hits 0)."""
    # Block-diagonal operator: top 2x2 has minimal polynomial degree 2,
    # bottom 18x18 is a tridiagonal chain needing many iterations.
    n = 20
    diag = xp.full(n, 4.0 + 0.0j, dtype=xp.complex128)
    diag[0] = 2.0 + 0.0j
    diag[1] = 3.0 + 0.0j
    off = xp.full(n - 1, -1.0 + 0.0j, dtype=xp.complex128)
    off[0] = 0.0
    off[1] = 0.0
    a = sparse.diags([off, diag, off], offsets=[-1, 0, 1], format="csr")

    b = xp.zeros((n, 2), dtype=xp.complex128)
    b[0, 0] = 1.0  # eigenvector -> 1-step invariant subspace
    b[2:, 1] = xp.linspace(1.0, 2.0, n - 2)

    seen_widths: list[int] = []

    def tracking_precond(x):
        seen_widths.append(x.shape[1])
        return x

    x, info = gmres(
        a, b, M=tracking_precond, rtol=1e-10, restart=20, deflation_tol=1e-12
    )
    assert info == 0
    xp.testing.assert_allclose(a @ x, b, atol=1e-9)
    # First step has width 2, then eigenvector direction deflates to width 1.
    assert seen_widths[0] == 2
    assert 1 in seen_widths


def test_converged_rhs_locking_across_restarts():
    """Already-converged columns are dropped on subsequent restart cycles."""
    n = 24
    diag = xp.full(n, 3.0 + 0.0j, dtype=xp.complex128)
    diag[0] = 5.0
    off = xp.full(n - 1, -1.0 + 0.0j, dtype=xp.complex128)
    off[0] = 0.0
    a = sparse.diags([off, diag, off], offsets=[-1, 0, 1], format="csr")

    b = xp.zeros((n, 2), dtype=xp.complex128)
    b[0, 0] = 1.0  # converges in 1 step
    b[1:, 1] = xp.arange(1, n, dtype=xp.complex128)

    seen_widths: list[int] = []

    def tracking_precond(x):
        seen_widths.append(x.shape[1])
        return x

    x, info = gmres(
        a,
        b,
        M=tracking_precond,
        rtol=1e-10,
        restart=3,
        maxiter=30,
        deflation_tol=None,  # test locking independently of Krylov deflation
    )
    assert info == 0
    xp.testing.assert_allclose(a @ x, b, atol=1e-8)
    # Cycle 0 runs with width 2; later cycles lock out col 0 and run with width 1.
    assert seen_widths[0] == 2
    assert seen_widths[-1] == 1


def test_multi_slab_krylov_basis():
    """Multi-slab _KrylovBasis (>16 Arnoldi steps) matches exact solution."""
    a, _ = _chain_system(n=40, partitions=(4, 1, 1), overlap_hops=1)
    rng = np.random.default_rng(77)
    b = xp.asarray(
        rng.standard_normal((40, 2)) + 1j * rng.standard_normal((40, 2)),
        dtype=xp.complex128,
    )
    # Unpreconditioned 40-node chain takes >16 steps -> crosses multiple slabs.
    x, info, hist, col_res = gmres(a, b, rtol=1e-10, restart=35, maxiter=5, debug=True)
    assert info == 0
    assert len(hist[0]) > 17
    xp.testing.assert_allclose(a @ x, b, atol=1e-8)
    assert bool(xp.all(col_res <= 1e-8))
