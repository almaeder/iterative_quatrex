# Copyright (c) 2024-2026 ETH Zurich and the authors of the qtmg package.

"""Unit tests for ``qtmg.woodbury`` (LowRankUpdate, LowRankOperator, WoodburySolver)."""

import numpy as np
import pytest

from qtmg.gmres.gmres import gmres
from qtmg.woodbury import (
    LowRankBlock,
    LowRankOperator,
    LowRankUpdate,
    WoodburySolver,
    real_aware_solve,
    real_aware_spmm,
)
from qttools import sparse, xp
from qttools.wave_function_solver.superlu import SuperLU


def _tridiagonal_real(n: int, diag_val: float = 3.5) -> sparse.csr_matrix:
    """Real symmetric non-singular tridiagonal test matrix."""
    diag = xp.full(n, diag_val, dtype=xp.float64)
    off = xp.full(n - 1, -1.0, dtype=xp.float64)
    return sparse.diags([off, diag, off], offsets=[-1, 0, 1], format="csr")


def _contact_obc_update(n: int, seed: int = 0) -> LowRankUpdate:
    """Synthetic two-contact low-rank OBC update U diag(-1/eig) V."""
    rng = np.random.default_rng(seed)
    blocks = []
    for orb_idx, rank in [(np.arange(0, 3), 2), (np.arange(n - 3, n), 2)]:
        u = xp.asarray(
            rng.standard_normal((len(orb_idx), rank))
            + 1j * rng.standard_normal((len(orb_idx), rank))
        )
        v = xp.asarray(
            rng.standard_normal((rank, len(orb_idx)))
            + 1j * rng.standard_normal((rank, len(orb_idx)))
        )
        eig = xp.asarray(
            1.5 + 0.3 * rng.standard_normal(rank) + 0.4j * (1.0 + rng.random(rank))
        )
        blocks.append(
            LowRankBlock(
                row_indices=xp.asarray(orb_idx, dtype=xp.int64),
                col_indices=xp.asarray(orb_idx, dtype=xp.int64),
                u=u,
                v=v,
                c_inv=-eig,
            )
        )
    return LowRankUpdate.from_blocks(blocks, shape=(n, n))


def test_real_aware_spmm_matches_complex_cast():
    """real_aware_spmm on float64 matrix with complex128 input matches dense."""
    n = 10
    a_real = _tridiagonal_real(n)
    rng = np.random.default_rng(1)
    x1 = xp.asarray(rng.standard_normal(n) + 1j * rng.standard_normal(n))
    x2 = xp.asarray(rng.standard_normal((n, 4)) + 1j * rng.standard_normal((n, 4)))

    a_complex = a_real.astype(xp.complex128)
    xp.testing.assert_allclose(real_aware_spmm(a_real, x1), a_complex @ x1, atol=1e-13)
    xp.testing.assert_allclose(real_aware_spmm(a_real, x2), a_complex @ x2, atol=1e-13)


def test_low_rank_update_from_diagonal_and_apply():
    """from_diagonal filters zeros, preserves real U/V, and matches dense diag."""
    n = 8
    idx = xp.asarray([1, 3, 5, 6], dtype=xp.int64)
    vals = xp.asarray([0.0 + 0.0j, 0.5j, -1.2j, 2.0j], dtype=xp.complex128)
    upd = LowRankUpdate.from_diagonal(idx, vals, n)

    assert upd.rank == 3
    assert upd.shape == (n, n)
    assert xp.issubdtype(xp.dtype(upd.u.dtype), xp.floating)

    expected = xp.zeros((n, n), dtype=xp.complex128)
    expected[3, 3] = 0.5j
    expected[5, 5] = -1.2j
    expected[6, 6] = 2.0j
    xp.testing.assert_allclose(upd.to_dense(), expected, atol=1e-14)

    rng = np.random.default_rng(2)
    x = xp.asarray(rng.standard_normal((n, 3)) + 1j * rng.standard_normal((n, 3)))
    xp.testing.assert_allclose(upd @ x, expected @ x, atol=1e-13)
    xp.testing.assert_allclose(upd @ x[:, 0], expected @ x[:, 0], atol=1e-13)


def test_low_rank_update_combine_restrict_and_slice_rows():
    """Combining, restricting to subdomains, and row-slicing match dense algebra."""
    n = 12
    obc = _contact_obc_update(n, seed=4)
    cap = LowRankUpdate.from_diagonal(
        xp.asarray([4, 5, 6], dtype=xp.int64),
        xp.asarray([0.2j, 0.5j, 0.9j], dtype=xp.complex128),
        n,
    )
    combined = obc + cap
    assert combined.rank == obc.rank + cap.rank
    expected = obc.to_dense() + cap.to_dense()
    xp.testing.assert_allclose(combined.to_dense(), expected, atol=1e-13)

    # Interior subdomain (no contact orbitals): obc.restrict should prune to rank 0.
    interior_idx = xp.asarray([4, 5, 6, 7], dtype=xp.int64)
    assert obc.restrict(interior_idx).rank == 0

    # Partial contact subdomain: restrict matches principal submatrix exactly.
    partial_idx = xp.asarray([1, 2, 3, 4, 5], dtype=xp.int64)
    sub_combined = combined.restrict(partial_idx)
    xp.testing.assert_allclose(
        sub_combined.to_dense(),
        expected[xp.ix_(partial_idx, partial_idx)],
        atol=1e-13,
    )

    # Row slicing for distributed operators.
    sliced = obc.slice_rows(2, 9)
    rng = np.random.default_rng(5)
    x = xp.asarray(rng.standard_normal((n, 2)) + 1j * rng.standard_normal((n, 2)))
    xp.testing.assert_allclose(sliced @ x, obc.to_dense()[2:9, :] @ x, atol=1e-13)


def test_low_rank_operator_two_step_matmul_and_gmres():
    """LowRankOperator matches dense sum and works directly inside BlockGMRES."""
    n = 14
    a0 = _tridiagonal_real(n)
    obc = _contact_obc_update(n, seed=6)
    a_op = LowRankOperator(a0, obc)
    a_dense = a0.toarray().astype(xp.complex128) + obc.to_dense()

    rng = np.random.default_rng(7)
    b = xp.asarray(rng.standard_normal((n, 3)) + 1j * rng.standard_normal((n, 3)))
    xp.testing.assert_allclose(a_op @ b, a_dense @ b, atol=1e-13)
    xp.testing.assert_allclose(a_op @ b[:, 0], a_dense @ b[:, 0], atol=1e-13)

    x_gmres, info = gmres(a_op, b, rtol=1e-11, restart=n, maxiter=2)
    assert info == 0
    x_ref = xp.linalg.solve(a_dense, b)
    xp.testing.assert_allclose(x_gmres, x_ref, atol=1e-10)


@pytest.mark.parametrize("base_dtype", [xp.float64, xp.complex128])
@pytest.mark.parametrize("rhs_chunk_size", [None, 2])
def test_woodbury_solver_matches_direct_solve(base_dtype, rhs_chunk_size):
    """WoodburySolver matches direct solve of (A_0 + U C V) x = b."""
    n = 12
    a0 = _tridiagonal_real(n).astype(base_dtype).tocsc()
    obc = _contact_obc_update(n, seed=9)
    cap = LowRankUpdate.from_diagonal(
        xp.asarray([2, 3, 8, 9], dtype=xp.int64),
        xp.asarray([0.3j, 0.7j, 0.4j, 0.8j], dtype=xp.complex128),
        n,
    )
    upd = obc + cap

    rng = np.random.default_rng(10)
    b_1d = xp.asarray(rng.standard_normal(n) + 1j * rng.standard_normal(n))
    b_2d = xp.asarray(rng.standard_normal((n, 4)) + 1j * rng.standard_normal((n, 4)))

    a_full = a0.toarray().astype(xp.complex128) + upd.to_dense()
    x_ref_1d = xp.linalg.solve(a_full, b_1d)
    x_ref_2d = xp.linalg.solve(a_full, b_2d)

    with WoodburySolver(
        SuperLU(matrix_dtype=base_dtype), rhs_chunk_size=rhs_chunk_size
    ) as ws:
        ws.analyze(a0)
        ws.factorize(a0, update=upd)
        assert ws.rank == upd.rank
        xp.testing.assert_allclose(ws.solve(b_1d), x_ref_1d, atol=1e-11)
        xp.testing.assert_allclose(ws.solve(b_2d), x_ref_2d, atol=1e-11)

        # Test output_rows (RAS core slice) optimization.
        ws.factorize(a0, update=upd, output_rows=slice(0, 6))
        xp.testing.assert_allclose(ws.solve(b_1d), x_ref_1d[:6], atol=1e-11)
        xp.testing.assert_allclose(ws.solve(b_2d), x_ref_2d[:6, :], atol=1e-11)

        # Reuse symbolic analysis with rank-0 update (bare solve).
        ws.factorize(a0, update=None)
        assert ws.rank == 0
        x_bare_ref = xp.linalg.solve(a0.toarray().astype(xp.complex128), b_2d)
        xp.testing.assert_allclose(ws.solve(b_2d), x_bare_ref, atol=1e-11)


def test_woodbury_solver_dense_2d_core_and_real_cap_only():
    """WoodburySolver handles dense 2D core C and real W for CAP-only on real A_0."""
    n = 10
    a0 = _tridiagonal_real(n).tocsc()
    rng = np.random.default_rng(12)

    # Dense 2D core C.
    u = xp.asarray(rng.standard_normal((n, 3)) + 1j * rng.standard_normal((n, 3)))
    v = xp.asarray(rng.standard_normal((3, n)) + 1j * rng.standard_normal((3, n)))
    c = xp.asarray(
        np.eye(3) * 2.0
        + 0.2 * rng.standard_normal((3, 3))
        + 0.3j * rng.standard_normal((3, 3))
    )
    upd_2d = LowRankUpdate(u, v, c=c)
    b = xp.asarray(rng.standard_normal((n, 2)) + 1j * rng.standard_normal((n, 2)))

    with WoodburySolver(SuperLU(matrix_dtype=xp.float64)) as ws:
        ws.analyze(a0)
        ws.factorize(a0, update=upd_2d)
        x_ref = xp.linalg.solve(
            a0.toarray().astype(xp.complex128) + upd_2d.to_dense(), b
        )
        xp.testing.assert_allclose(ws.solve(b), x_ref, atol=1e-11)

        # Real CAP-only update keeps W real float64.
        cap = LowRankUpdate.from_diagonal(
            xp.asarray([0, 1, 8, 9], dtype=xp.int64),
            xp.asarray([0.5j, 0.2j, 0.2j, 0.5j], dtype=xp.complex128),
            n,
        )
        ws.factorize(a0, update=cap)
        assert ws._w is not None
        assert ws._w.dtype == xp.float64
        x_cap_ref = xp.linalg.solve(
            a0.toarray().astype(xp.complex128) + cap.to_dense(), b
        )
        xp.testing.assert_allclose(ws.solve(b), x_cap_ref, atol=1e-11)


def test_real_aware_solve_helper():
    """real_aware_solve solves complex RHS with a real float64 WFSolver."""
    n = 8
    a0 = _tridiagonal_real(n).tocsc()
    solver = SuperLU(matrix_dtype=xp.float64)
    solver.analyze(a0)
    solver.factorize(a0)

    rng = np.random.default_rng(15)
    b = xp.asarray(rng.standard_normal((n, 3)) + 1j * rng.standard_normal((n, 3)))
    x = real_aware_solve(solver, b)
    xp.testing.assert_allclose(a0.astype(xp.complex128) @ x, b, atol=1e-12)
    solver.close()


@pytest.mark.parametrize("rhs_chunk_size", [None, 2])
def test_woodbury_output_rows_owns_buffer_and_clear_state(rhs_chunk_size):
    """output_rows copies out of full W (no view retention) and clear_woodbury_state preserves analysis."""
    n = 14
    a0 = _tridiagonal_real(n).tocsc()
    rng = np.random.default_rng(21)

    cap = LowRankUpdate.from_diagonal(
        xp.asarray([0, 1, 10, 11, 12, 13], dtype=xp.int64),
        xp.asarray([0.5j, 0.2j, 0.1j, 0.2j, 0.4j, 0.6j], dtype=xp.complex128),
        n,
    )
    b = xp.asarray(rng.standard_normal((n, 3)) + 1j * rng.standard_normal((n, 3)))
    x_ref = xp.linalg.solve(a0.toarray().astype(xp.complex128) + cap.to_dense(), b)

    with WoodburySolver(
        SuperLU(matrix_dtype=xp.float64), rhs_chunk_size=rhs_chunk_size
    ) as ws:
        ws.analyze(a0)
        ws.factorize(a0, update=cap, output_rows=slice(0, 8))
        assert ws._w is not None
        assert ws._w.shape == (8, cap.rank)
        assert ws._w.base is None
        xp.testing.assert_allclose(ws.solve(b), x_ref[:8, :], atol=1e-11)

        # clear_woodbury_state releases W and K_lu while keeping symbolic analysis.
        ws.clear_woodbury_state()
        assert ws.is_analyzed
        assert ws.rank == 0
        mem = ws.get_memory_info()
        assert mem["total_woodbury_bytes"] == 0

        # Re-factorize without re-analyzing.
        ws.factorize(a0, update=cap, output_rows=slice(0, 8))
        xp.testing.assert_allclose(ws.solve(b), x_ref[:8, :], atol=1e-11)


@pytest.mark.parametrize("solver_dtype", [xp.complex64, xp.float32])
@pytest.mark.parametrize("rhs_chunk_size", [None, 2])
def test_woodbury_fp32_mixed_precision(solver_dtype, rhs_chunk_size):
    """fp32 base solver keeps W in fp32 and K in complex128 while solving complex128 RHS."""
    n = 14
    a0 = _tridiagonal_real(n).astype(solver_dtype).tocsc()
    obc = _contact_obc_update(n, seed=31)
    rng = np.random.default_rng(32)
    b = xp.asarray(rng.standard_normal((n, 3)) + 1j * rng.standard_normal((n, 3)))
    x_ref = xp.linalg.solve(a0.toarray().astype(xp.complex128) + obc.to_dense(), b)

    with WoodburySolver(
        SuperLU(matrix_dtype=solver_dtype), rhs_chunk_size=rhs_chunk_size
    ) as ws:
        ws.analyze(a0)
        ws.factorize(a0, update=obc, output_rows=slice(0, 10))
        assert ws._w is not None
        assert ws._w.dtype == xp.complex64
        assert ws._k_dtype == xp.complex128
        x = ws.solve(b)
        xp.testing.assert_allclose(x, x_ref[:10, :], rtol=1e-4, atol=1e-5)
