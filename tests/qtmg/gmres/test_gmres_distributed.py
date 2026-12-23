# Copyright (c) 2024-2026 ETH Zurich and the authors of the qtmg package.

"""MPI unit tests for the distributed restarted Block GMRES solver."""

import numpy as np
import pytest

from qtmg.gmres.gmres import BlockGMRES, gmres
from qttools import NDArray, sparse, xp
from qttools.comm import comm
from qttools.datastructures.dcsx import DCSX
from qttools.utils.mpi_utils import get_section_sizes

pytestmark = pytest.mark.mpi


def _configure_block_comm(block_comm_size: int) -> None:
    """Configures the global singleton communicator for a given block size."""
    comm.configure(block_comm_size=block_comm_size, override=True)


def _row_slice(n: int) -> tuple[int, int]:
    """Returns the local ``(start, end)`` row range for ``comm.block.rank``."""
    section_sizes, _ = get_section_sizes(n, comm.block.size)
    row_offsets = np.cumsum([0] + section_sizes)
    return int(row_offsets[comm.block.rank]), int(row_offsets[comm.block.rank + 1])


def _tridiag_matrix(n: int, dtype) -> sparse.csr_matrix:
    """Creates a non-Hermitian diagonally dominant tridiagonal matrix."""
    diag = xp.full(n, 4.0, dtype=dtype)
    if xp.issubdtype(dtype, xp.complexfloating):
        diag = diag.copy()
        diag[0] -= 0.5j
        diag[-1] -= 0.5j
    off_lo = xp.full(n - 1, -1.0, dtype=dtype)
    off_hi = xp.full(n - 1, -0.8, dtype=dtype)
    return sparse.diags([off_lo, diag, off_hi], offsets=[-1, 0, 1], format="csr")


def _random_array(shape: tuple[int, ...], dtype, seed: int) -> NDArray:
    """Generates a deterministic random array identical across all ranks."""
    rng = np.random.default_rng(seed)
    arr = xp.asarray(rng.standard_normal(shape), dtype=dtype)
    if xp.issubdtype(dtype, xp.complexfloating):
        arr = arr + 1j * xp.asarray(rng.standard_normal(shape), dtype=dtype)
    return arr


@pytest.mark.parametrize("dtype", [xp.float64, xp.complex128])
@pytest.mark.parametrize("n", [24, 29])
@pytest.mark.parametrize("use_dcsx", [False, True])
def test_distributed_1d_and_2d_unpreconditioned(dtype, n: int, use_dcsx: bool):
    """Distributed BlockGMRES matches serial solves for 1D/2D RHS and CSR/DCSX."""
    _configure_block_comm(comm.size)
    start, end = _row_slice(n)

    a_global = _tridiag_matrix(n, dtype)
    a_local_sp = a_global[start:end, :]
    a_local = DCSX.from_sparray(a_local_sp, symmetry=None) if use_dcsx else a_local_sp

    # 1D right-hand side
    b_1d_global = _random_array((n,), dtype, seed=42)
    b_1d_local = b_1d_global[start:end]

    x_1d_ref, info_ref = gmres(a_global, b_1d_global, rtol=1e-10, restart=10)
    x_1d_local, info_dist = gmres(
        a_local, b_1d_local, rtol=1e-10, restart=10, comm=comm.block
    )

    assert info_ref == 0
    assert info_dist == 0
    assert x_1d_local.shape == (end - start,)
    x_1d_gathered = comm.block.all_gather_v(x_1d_local, axis=0)
    xp.testing.assert_allclose(x_1d_gathered, x_1d_ref, atol=1e-8)
    xp.testing.assert_allclose(a_global @ x_1d_gathered, b_1d_global, atol=1e-8)

    # 2D right-hand side
    b_2d_global = _random_array((n, 4), dtype, seed=43)
    b_2d_local = b_2d_global[start:end, :]

    solver = BlockGMRES(rtol=1e-10, restart=10, comm=comm.block)
    x_2d_local, info_2d = solver.solve(a_local, b_2d_local)

    assert info_2d == 0
    assert x_2d_local.shape == (end - start, 4)
    x_2d_gathered = comm.block.all_gather_v(x_2d_local, axis=0)
    xp.testing.assert_allclose(a_global @ x_2d_gathered, b_2d_global, atol=1e-8)


def test_distributed_real_dcsx_complex_rhs():
    """Real DCSX matrix with complex RHS promotes output dtype properly."""
    _configure_block_comm(comm.size)
    n = 25
    start, end = _row_slice(n)

    a_global = _tridiag_matrix(n, xp.float64)
    a_local = DCSX.from_sparray(a_global[start:end, :], symmetry=None)
    b_global = _random_array((n, 3), xp.complex128, seed=101)
    b_local = b_global[start:end, :]

    x_local, info = gmres(a_local, b_local, rtol=1e-10, restart=10, comm=comm.block)
    assert info == 0
    assert xp.issubdtype(x_local.dtype, xp.complexfloating)

    x_gathered = comm.block.all_gather_v(x_local, axis=0)
    xp.testing.assert_allclose(a_global @ x_gathered, b_global, atol=1e-8)


def test_distributed_chunking_x0_debug_callbacks():
    """Chunking, initial guess x0, debug outputs, and callbacks work in MPI."""
    _configure_block_comm(comm.size)
    n = 27
    start, end = _row_slice(n)

    a_global = _tridiag_matrix(n, xp.complex128)
    a_local = DCSX.from_sparray(a_global[start:end, :], symmetry=None)
    b_global = _random_array((n, 5), xp.complex128, seed=77)
    x0_global = _random_array((n, 5), xp.complex128, seed=78) * 0.1

    pr_norms: list[float] = []
    x_local, info, hist, col_res = gmres(
        a_local,
        b_global[start:end, :],
        x0=x0_global[start:end, :],
        rtol=1e-10,
        restart=8,
        chunk_size=2,
        callback=pr_norms.append,
        callback_type="pr_norm",
        debug=True,
        comm=comm.block,
    )

    assert info == 0
    assert len(hist) == 5
    assert col_res.shape == (5,)
    assert len(pr_norms) > 0

    x_gathered = comm.block.all_gather_v(x_local, axis=0)
    expected_res = xp.linalg.norm(b_global - a_global @ x_gathered, axis=0)
    xp.testing.assert_allclose(col_res, expected_res, atol=1e-11)
    assert bool(xp.all(col_res <= 1e-8))

    # Also verify callback_type="x" receives local-shaped iterates
    seen_shapes: list[tuple[int, ...]] = []
    gmres(
        a_local,
        b_global[start:end, :2],
        rtol=1e-14,
        restart=2,
        maxiter=1,
        callback=lambda x_tmp: seen_shapes.append(x_tmp.shape),
        callback_type="x",
        comm=comm.block,
    )
    assert seen_shapes == [(end - start, 2), (end - start, 2)]


def test_distributed_edge_cases():
    """Zero RHS, rank-deficient RHS, and n_local < p are handled cleanly."""
    _configure_block_comm(comm.size)

    # 1. Zero RHS and rank-deficient RHS
    n = 19
    start, end = _row_slice(n)
    a_global = _tridiag_matrix(n, xp.complex128)
    a_local = a_global[start:end, :]

    b0_local = xp.zeros((end - start, 2), dtype=xp.complex128)
    x0_local, info0 = gmres(a_local, b0_local, rtol=1e-8, atol=1e-12, comm=comm.block)
    assert info0 == 0
    xp.testing.assert_allclose(x0_local, b0_local, atol=1e-12)

    col = xp.arange(1, n + 1, dtype=xp.complex128)
    b_dup_global = xp.stack([col, 2.0 * col, xp.zeros_like(col)], axis=1)
    x_dup_local, info_dup = gmres(
        a_local, b_dup_global[start:end, :], rtol=1e-10, comm=comm.block
    )
    assert info_dup == 0
    x_dup_gathered = comm.block.all_gather_v(x_dup_local, axis=0)
    xp.testing.assert_allclose(a_global @ x_dup_gathered, b_dup_global, atol=1e-8)

    # 2. n_local < p (e.g. n=10 across 4 ranks -> n_local in {2, 3} < p=5)
    n_small = max(6, comm.size * 2 + 1)
    p_wide = min(n_small, (n_small // comm.size) + 3)
    s_start, s_end = _row_slice(n_small)
    a_small_global = _tridiag_matrix(n_small, xp.complex128)
    b_wide_global = _random_array((n_small, p_wide), xp.complex128, seed=99)

    x_wide_local, info_wide = gmres(
        a_small_global[s_start:s_end, :],
        b_wide_global[s_start:s_end, :],
        rtol=1e-10,
        restart=10,
        comm=comm.block,
    )
    assert info_wide == 0
    x_wide_gathered = comm.block.all_gather_v(x_wide_local, axis=0)
    xp.testing.assert_allclose(
        a_small_global @ x_wide_gathered, b_wide_global, atol=1e-8
    )


@pytest.mark.parametrize("precond_side", ["right", "left"])
def test_distributed_preconditioning_sides(precond_side: str):
    """Both right and left distributed diagonal preconditioning work."""
    _configure_block_comm(comm.size)
    n = 30
    start, end = _row_slice(n)

    a_global = _tridiag_matrix(n, xp.complex128)
    diag_local = a_global.diagonal()[start:end]
    inv_diag_local = 1.0 / diag_local

    def diag_precond(x: NDArray) -> NDArray:
        return inv_diag_local[:, None] * x if x.ndim == 2 else inv_diag_local * x

    b_global = _random_array((n, 3), xp.complex128, seed=55)
    x_local, info = gmres(
        a_global[start:end, :],
        b_global[start:end, :],
        M=diag_precond,
        precond_side=precond_side,
        rtol=1e-10,
        restart=8,
        comm=comm.block,
    )

    assert info == 0
    x_gathered = comm.block.all_gather_v(x_local, axis=0)
    xp.testing.assert_allclose(a_global @ x_gathered, b_global, atol=1e-8)


def test_distributed_subcommunicator():
    """BlockGMRES works over a proper subcommunicator (block_comm_size < comm.size)."""
    if comm.size < 4 or comm.size % 2 != 0:
        pytest.skip("Requires an even number of ranks >= 4.")

    _configure_block_comm(2)
    n = 21
    start, end = _row_slice(n)

    # Give each stack group a distinct RHS to verify subcommunicators are isolated.
    a_global = _tridiag_matrix(n, xp.complex128)
    b_global = _random_array((n, 2), xp.complex128, seed=200 + comm.stack.rank)

    x_local, info = gmres(
        a_global[start:end, :],
        b_global[start:end, :],
        rtol=1e-10,
        restart=10,
        comm=comm.block,
    )
    assert info == 0
    x_gathered = comm.block.all_gather_v(x_local, axis=0)
    xp.testing.assert_allclose(a_global @ x_gathered, b_global, atol=1e-8)


def test_distributed_invalid_arguments():
    """Symmetric DCSX or mismatched distributed shapes raise ValueError."""
    _configure_block_comm(comm.size)
    n = 16
    start, end = _row_slice(n)

    a_global = _tridiag_matrix(n, xp.complex128)
    a_sym = DCSX.from_sparray(
        sparse.triu(a_global, format="csr")[start:end, :], symmetry="hermitian"
    )
    b_local = xp.ones((end - start, 2), dtype=xp.complex128)

    with pytest.raises(ValueError, match="full matrix"):
        BlockGMRES(comm=comm.block).solve(a_sym, b_local)

    with pytest.raises(ValueError, match="Incompatible shapes"):
        BlockGMRES(comm=comm.block).solve(
            a_global[start:end, :], xp.ones((end - start + 1, 2), dtype=xp.complex128)
        )


def test_distributed_dcsx_and_low_rank_skip_allgather(monkeypatch):
    """BlockGMRES uses distributed SpMM without allgathering for DCSX and LowRankOperator."""
    import qtmg.gmres.gmres as gmres_mod
    from qtmg.woodbury import LowRankBlock, LowRankOperator, LowRankUpdate

    _configure_block_comm(comm.size)
    n = 24
    start, end = _row_slice(n)

    def _forbid_allgather(*args, **kwargs):
        raise AssertionError(
            "_all_gather_rows must not be called for DCSX/LowRankOperator"
        )

    monkeypatch.setattr(gmres_mod, "_all_gather_rows", _forbid_allgather)

    # 1. Plain DCSX
    a_global = _tridiag_matrix(n, xp.float64)
    a_dcsx = DCSX.from_sparray(a_global[start:end, :], symmetry=None)
    b_global = _random_array((n, 3), xp.complex128, seed=314)

    x_local, info = gmres(
        a_dcsx, b_global[start:end, :], rtol=1e-10, restart=10, comm=comm.block
    )
    assert info == 0
    x_gathered = comm.block.all_gather_v(x_local, axis=0)
    xp.testing.assert_allclose(a_global @ x_gathered, b_global, atol=1e-8)

    # 2. LowRankOperator wrapping DCSX
    rng = np.random.default_rng(315)
    u = xp.asarray(rng.standard_normal((4, 2)) + 1j * rng.standard_normal((4, 2)))
    v = xp.asarray(rng.standard_normal((2, 4)) + 1j * rng.standard_normal((2, 4)))
    eig = xp.asarray([2.0 + 0.5j, 1.8 + 0.6j])
    obc_update = LowRankUpdate.from_blocks(
        [
            LowRankBlock(
                row_indices=xp.arange(0, 4, dtype=xp.int64),
                col_indices=xp.arange(0, 4, dtype=xp.int64),
                u=u,
                v=v,
                c_inv=-eig,
            )
        ],
        shape=(n, n),
    )
    a_lr = LowRankOperator(a_dcsx, obc_update, local_rows=(start, end), comm=comm.block)
    assert a_lr.is_distributed_input

    x_lr_local, info_lr = gmres(
        a_lr, b_global[start:end, :], rtol=1e-10, restart=10, comm=comm.block
    )
    assert info_lr == 0
    x_lr_gathered = comm.block.all_gather_v(x_lr_local, axis=0)
    a_full_dense = a_global.toarray().astype(xp.complex128) + obc_update.to_dense()
    xp.testing.assert_allclose(a_full_dense @ x_lr_gathered, b_global, atol=1e-8)


def test_distributed_deflation_and_locking():
    """Distributed Krylov deflation, column equilibration, and restart locking."""
    _configure_block_comm(comm.size)
    n = 28
    start, end = _row_slice(n)

    diag = xp.full(n, 3.5 + 0.0j, dtype=xp.complex128)
    diag[0] = 5.0
    off = xp.full(n - 1, -1.0 + 0.0j, dtype=xp.complex128)
    off[0] = 0.0
    a_global = sparse.diags([off, diag, off], offsets=[-1, 0, 1], format="csr")
    a_local = DCSX.from_sparray(a_global[start:end, :], symmetry=None)

    b_global = xp.zeros((n, 4), dtype=xp.complex128)
    b_global[0, 0] = 1.0  # 1-step eigenvector
    b_global[1:, 1] = xp.linspace(1.0, 2.0, n - 1)
    b_global[:, 2] = 2.5 * b_global[:, 1]  # linearly dependent
    b_global[1:, 3] = 1e-6 * xp.linspace(2.0, 1.0, n - 1)  # tiny scale

    x_local, info = gmres(
        a_local,
        b_global[start:end, :],
        rtol=1e-10,
        restart=4,
        maxiter=30,
        deflation_tol=1e-12,
        comm=comm.block,
    )
    assert info == 0
    x_gathered = comm.block.all_gather_v(x_local, axis=0)
    col_res = xp.linalg.norm(b_global - a_global @ x_gathered, axis=0)
    col_b = xp.linalg.norm(b_global, axis=0)
    assert bool(xp.all(col_res / col_b <= 1e-9))
