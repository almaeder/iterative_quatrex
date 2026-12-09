# Copyright (c) 2024-2026 ETH Zurich and the authors of the qtmg package.

"""Serial and MPI unit tests for distributed ``SchwarzPreconditioner``."""

import numpy as np
import pytest

from qtmg.gmres.gmres import BlockGMRES
from qtmg.partitioning.core_partitioner import partition_orbitals
from qtmg.partitioning.overlap_addition import add_overlap
from qtmg.redistribution import DomainRedistributor
from qtmg.schwarz.schwarz import SchwarzPreconditioner
from qttools import sparse, xp
from qttools.comm import comm
from qttools.datastructures.dcsx import DCSX
from qttools.utils.mpi_utils import get_section_sizes
from qttools.wave_function_solver import SuperLU


def _configure_block_comm(block_comm_size: int) -> None:
    comm.configure(block_comm_size=block_comm_size, override=True)


def _row_offsets(n: int, size: int) -> np.ndarray:
    section_sizes, _ = get_section_sizes(n, size)
    return np.cumsum([0] + section_sizes, dtype=np.int64)


def _grid_problem(
    nx: int,
    ny: int = 2,
    partitions: tuple[int, int, int] = (4, 1, 1),
    periodic: bool = False,
    hops: int = 1,
    dtype=xp.complex128,
    seed: int = 0,
):
    """Builds a 2D-grid sparse non-symmetric diagonally dominant system."""
    n = nx * ny
    rng = np.random.default_rng(seed)

    coords = np.zeros((n, 3), dtype=np.float64)
    for ix in range(nx):
        for iy in range(ny):
            idx = ix * ny + iy
            coords[idx, 0] = float(ix)
            coords[idx, 1] = float(iy)
    lattice = np.diag([float(nx), float(ny), 1.0])

    rows = []
    cols = []
    vals = []
    is_complex = xp.issubdtype(xp.dtype(dtype), xp.complexfloating)

    def _rand_val():
        if is_complex:
            return complex(rng.standard_normal(), rng.standard_normal())
        return float(rng.standard_normal())

    for ix in range(nx):
        for iy in range(ny):
            u = ix * ny + iy
            rows.append(u)
            cols.append(u)
            vals.append(5.0 + (0.5j if is_complex else 0.0) + 0.1 * _rand_val())
            neighbors = []
            if ix + 1 < nx:
                neighbors.append((ix + 1) * ny + iy)
            elif periodic and nx > 2:
                neighbors.append(0 * ny + iy)
            if ix - 1 >= 0:
                neighbors.append((ix - 1) * ny + iy)
            elif periodic and nx > 2:
                neighbors.append((nx - 1) * ny + iy)
            if iy + 1 < ny:
                neighbors.append(ix * ny + (iy + 1))
            if iy - 1 >= 0:
                neighbors.append(ix * ny + (iy - 1))
            for v in neighbors:
                rows.append(u)
                cols.append(v)
                vals.append(0.2 * _rand_val())

    a_full = sparse.csr_matrix(
        (
            xp.asarray(vals, dtype=dtype),
            (xp.asarray(rows, dtype=xp.int64), xp.asarray(cols, dtype=xp.int64)),
        ),
        shape=(n, n),
    )

    coords_xp = xp.asarray(coords)
    partition = partition_orbitals(
        coords_xp, lattice, partitions, periodic=(periodic, False, False)
    )
    overlapping = add_overlap(
        partition,
        coords_xp,
        lattice,
        overlap_hops=hops,
        graph=a_full,
    )
    return a_full, overlapping


def _chain_problem(
    n: int = 32,
    partitions: tuple[int, int, int] = (4, 1, 1),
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
    a_full = sparse.diags([off, diag, off], offsets=[-1, 0, 1], format="csr")

    op = add_overlap(
        partition, coords, lattice, overlap_hops=overlap_hops, graph=a_full
    )
    return a_full, op


def _distribute_matrix(a_full: sparse.csr_matrix, kind: str, offsets: np.ndarray):
    start = int(offsets[comm.block.rank])
    end = int(offsets[comm.block.rank + 1])
    local_sp = a_full[start:end, :]
    if kind == "csr":
        return local_sp
    if kind == "dcsx":
        return DCSX.from_sparray(local_sp, symmetry=None, allocate=True)
    raise ValueError(f"Unknown kind: {kind}")


# ---------------------------------------------------------------------------
# Serial tests (run without MPI)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("mode", ["ras", "weighted"])
def test_serial_dcsx_and_redistributor_parity(mode: str):
    """Serial DCSX input and explicit serial DomainRedistributor match reference."""
    _configure_block_comm(1)
    a_full, op = _grid_problem(nx=8, ny=2, partitions=(4, 1, 1), hops=1)
    n = a_full.shape[0]
    rng = np.random.default_rng(11)
    x_1d = xp.asarray(rng.standard_normal(n) + 1j * rng.standard_normal(n))
    x_2d = xp.asarray(rng.standard_normal((n, 3)) + 1j * rng.standard_normal((n, 3)))

    ref = SchwarzPreconditioner(op, SuperLU, cap_strength=1.2, mode=mode)
    ref.preprocess(a_full)
    y_ref_1d = ref @ x_1d
    y_ref_2d = ref @ x_2d

    a_dcsx = DCSX.from_sparray(a_full, symmetry=None, allocate=True)
    dcsx_precond = SchwarzPreconditioner(op, SuperLU, cap_strength=1.2, mode=mode)
    dcsx_precond.preprocess(a_dcsx)
    xp.testing.assert_allclose(dcsx_precond @ x_1d, y_ref_1d, atol=1e-12)
    xp.testing.assert_allclose(dcsx_precond @ x_2d, y_ref_2d, atol=1e-12)

    redist = DomainRedistributor(op, comm=None)
    redist_precond = SchwarzPreconditioner(
        op, SuperLU, cap_strength=1.2, mode=mode, redistributor=redist
    )
    redist_precond.preprocess(a_dcsx)
    xp.testing.assert_allclose(redist_precond @ x_1d, y_ref_1d, atol=1e-12)
    xp.testing.assert_allclose(redist_precond @ x_2d, y_ref_2d, atol=1e-12)

    ref.close()
    dcsx_precond.close()
    redist_precond.close()


def test_invalid_distributed_arguments():
    """Passing both comm and redistributor or mismatched overlapping raises ValueError."""
    _configure_block_comm(1)
    _, op1 = _grid_problem(nx=6, ny=2, partitions=(2, 1, 1), hops=1, seed=0)
    _, op2 = _grid_problem(nx=6, ny=2, partitions=(3, 1, 1), hops=1, seed=1)
    redist1 = DomainRedistributor(op1, comm=None)

    with pytest.raises(ValueError, match="not both"):
        SchwarzPreconditioner(op1, SuperLU, comm=comm.block, redistributor=redist1)

    with pytest.raises(ValueError, match="overlapping"):
        SchwarzPreconditioner(op2, SuperLU, redistributor=redist1)


# ---------------------------------------------------------------------------
# MPI tests (run with pytest --only-mpi)
# ---------------------------------------------------------------------------


@pytest.mark.mpi
@pytest.mark.parametrize("mode", ["ras", "weighted"])
@pytest.mark.parametrize("cap_strength", [0.0, 1.5])
@pytest.mark.parametrize("matrix_kind", ["csr", "dcsx"])
@pytest.mark.parametrize("periodic", [False, True])
@pytest.mark.parametrize("hops", [0, 1, 2])
def test_distributed_parity_with_serial(
    mode: str,
    cap_strength: float,
    matrix_kind: str,
    periodic: bool,
    hops: int,
):
    """Distributed SchwarzPreconditioner matches serial reference across configurations."""
    _configure_block_comm(comm.size)
    a_full, op = _grid_problem(
        nx=10,
        ny=2,
        partitions=(4, 1, 1),
        periodic=periodic,
        hops=hops,
        dtype=xp.complex128,
        seed=3,
    )
    n = a_full.shape[0]
    offsets = _row_offsets(n, comm.block.size)
    start, end = int(offsets[comm.block.rank]), int(offsets[comm.block.rank + 1])

    rng = np.random.default_rng(7)
    x_1d = xp.asarray(rng.standard_normal(n) + 1j * rng.standard_normal(n))
    x_2d = xp.asarray(rng.standard_normal((n, 3)) + 1j * rng.standard_normal((n, 3)))

    ref = SchwarzPreconditioner(op, SuperLU, cap_strength=cap_strength, mode=mode)
    ref.preprocess(a_full)
    y_ref_1d = ref @ x_1d
    y_ref_2d = ref @ x_2d

    a_loc = _distribute_matrix(a_full, matrix_kind, offsets)
    dist = SchwarzPreconditioner(
        op, SuperLU, cap_strength=cap_strength, mode=mode, comm=comm.block
    )
    assert dist.shape == (end - start, end - start)
    dist.preprocess(a_loc)

    y_dist_1d = dist @ x_1d[start:end]
    y_dist_2d = dist @ x_2d[start:end, :]

    assert y_dist_1d.shape == (end - start,)
    assert y_dist_2d.shape == (end - start, 3)
    xp.testing.assert_allclose(y_dist_1d, y_ref_1d[start:end], atol=1e-12)
    xp.testing.assert_allclose(y_dist_2d, y_ref_2d[start:end, :], atol=1e-12)

    ref.close()
    dist.close()


@pytest.mark.mpi
def test_distributed_asymmetric_cap_global_reach():
    """CAP ramps use global_reach so every rank matches serial CAP diagonals exactly."""
    _configure_block_comm(comm.size)
    # Domain 0 has max overlap distance 0.5; Domain 1 has max overlap distance 1.0.
    coords = xp.asarray(
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.5, 0.0, 0.0], [3.8, 0.0, 0.0]]
    )
    lattice = np.diag([4.0, 1.0, 1.0])
    partition = partition_orbitals(coords, lattice, (2, 1, 1))
    op = add_overlap(partition, coords, lattice, overlap_distance=1.1)

    a_full = sparse.eye(4, format="csr", dtype=xp.complex128) * 3.0
    offsets = _row_offsets(4, comm.block.size)
    start, end = int(offsets[comm.block.rank]), int(offsets[comm.block.rank + 1])

    ref = SchwarzPreconditioner(op, SuperLU, cap_strength=2.0, mode="ras")
    ref.preprocess(a_full)

    dist = SchwarzPreconditioner(
        op, SuperLU, cap_strength=2.0, mode="ras", comm=comm.block
    )
    dist.preprocess(a_full[start:end, :])

    # Verify each owned domain's CAP-shifted diagonal matches the serial reference.
    assert dist.redistributor is not None
    for k_loc, k_glob in enumerate(dist.redistributor.local_domain_ids):
        xp.testing.assert_allclose(
            dist._submatrices[k_loc].diagonal(),
            ref._submatrices[k_glob].diagonal(),
            atol=1e-12,
        )

    b = xp.asarray([1.0, 2.0, 3.0, 4.0], dtype=xp.complex128)
    xp.testing.assert_allclose(dist @ b[start:end], (ref @ b)[start:end], atol=1e-12)

    ref.close()
    dist.close()


@pytest.mark.mpi
@pytest.mark.parametrize("mode", ["ras", "weighted"])
def test_distributed_shared_redistributor_custom_splits(mode: str):
    """Shared DomainRedistributor with non-uniform row_offsets and custom domain_owner."""
    _configure_block_comm(comm.size)
    a_full, op = _grid_problem(
        nx=9, ny=2, partitions=(5, 1, 1), hops=1, dtype=xp.complex128, seed=19
    )
    n = a_full.shape[0]
    p = comm.block.size

    # Non-uniform row split (rank 0 gets extra rows).
    counts = np.full(p, n // p, dtype=np.int64)
    counts[0] += n - int(counts.sum())
    if p >= 2 and counts[1] > 1:
        counts[0] += 1
        counts[1] -= 1
    offsets = np.concatenate([np.array([0], dtype=np.int64), np.cumsum(counts)])
    start, end = int(offsets[comm.block.rank]), int(offsets[comm.block.rank + 1])

    # Reversed / interleaved domain ownership.
    domain_owner = np.array([(p - 1 - (k % p)) for k in range(op.n_domains)])
    redist = DomainRedistributor(
        op, comm=comm.block, row_offsets=offsets, domain_owner=domain_owner
    )

    rng = np.random.default_rng(23)
    x = xp.asarray(rng.standard_normal((n, 2)) + 1j * rng.standard_normal((n, 2)))

    ref = SchwarzPreconditioner(op, SuperLU, cap_strength=0.75, mode=mode)
    ref.preprocess(a_full)
    y_ref = ref @ x

    a_dcsx = _distribute_matrix(a_full, "dcsx", offsets)
    dist = SchwarzPreconditioner(
        op, SuperLU, cap_strength=0.75, mode=mode, redistributor=redist
    )
    dist.preprocess(a_dcsx)
    xp.testing.assert_allclose(dist @ x[start:end, :], y_ref[start:end, :], atol=1e-12)

    ref.close()
    dist.close()


@pytest.mark.mpi
@pytest.mark.parametrize("mode", ["ras", "weighted"])
def test_distributed_idle_ranks_and_empty_domains(mode: str):
    """Handles n_domains < comm.size (idle ranks) and empty subdomains without deadlock."""
    _configure_block_comm(comm.size)

    # Case 1: 1 domain across multiple ranks -> ranks 1..P-1 are idle.
    a_full, op_single = _grid_problem(nx=6, ny=2, partitions=(1, 1, 1), hops=0, seed=5)
    n = a_full.shape[0]
    offsets = _row_offsets(n, comm.block.size)
    start, end = int(offsets[comm.block.rank]), int(offsets[comm.block.rank + 1])

    b = xp.arange(1, n + 1, dtype=xp.complex128)
    ref = SchwarzPreconditioner(op_single, SuperLU, cap_strength=0.0, mode=mode)
    ref.preprocess(a_full)

    dist = SchwarzPreconditioner(
        op_single, SuperLU, cap_strength=0.0, mode=mode, comm=comm.block
    )
    dist.preprocess(a_full[start:end, :])
    xp.testing.assert_allclose(dist @ b[start:end], (ref @ b)[start:end], atol=1e-12)
    ref.close()
    dist.close()

    # Case 2: Empty subdomains (4 partitions, only 2 orbitals).
    coords = xp.asarray([[0.0, 0.0, 0.0], [4.0, 0.0, 0.0]])
    lattice = np.diag([4.0, 1.0, 1.0])
    part = partition_orbitals(coords, lattice, (4, 1, 1))
    op_empty = add_overlap(part, coords, lattice, overlap_distance=0.5)
    a_diag = sparse.diags(
        [xp.asarray([2.0, 3.0], dtype=xp.complex128)], offsets=[0], format="csr"
    )
    offsets2 = _row_offsets(2, comm.block.size)
    s2, e2 = int(offsets2[comm.block.rank]), int(offsets2[comm.block.rank + 1])

    dist_empty = SchwarzPreconditioner(
        op_empty, SuperLU, cap_strength=1.0, mode=mode, comm=comm.block
    )
    dist_empty.preprocess(a_diag[s2:e2, :])
    b2 = xp.asarray([4.0, 9.0], dtype=xp.complex128)
    expected2 = xp.asarray([2.0, 3.0], dtype=xp.complex128)
    xp.testing.assert_allclose(dist_empty @ b2[s2:e2], expected2[s2:e2], atol=1e-12)
    dist_empty.close()


@pytest.mark.mpi
def test_distributed_subcommunicator():
    """Works on a subcommunicator (block_comm_size=2 on >= 4 MPI ranks)."""
    if comm.size < 4:
        pytest.skip("Requires at least 4 MPI ranks to test block_comm_size=2.")

    _configure_block_comm(2)
    a_full, op = _grid_problem(nx=10, ny=2, partitions=(4, 1, 1), hops=1, seed=31)
    n = a_full.shape[0]
    offsets = _row_offsets(n, comm.block.size)
    start, end = int(offsets[comm.block.rank]), int(offsets[comm.block.rank + 1])

    rng = np.random.default_rng(31)
    x = xp.asarray(rng.standard_normal(n) + 1j * rng.standard_normal(n))

    ref = SchwarzPreconditioner(op, SuperLU, cap_strength=0.5, mode="ras")
    ref.preprocess(a_full)

    a_dcsx = _distribute_matrix(a_full, "dcsx", offsets)
    dist = SchwarzPreconditioner(
        op, SuperLU, cap_strength=0.5, mode="ras", comm=comm.block
    )
    dist.preprocess(a_dcsx)
    xp.testing.assert_allclose(dist @ x[start:end], (ref @ x)[start:end], atol=1e-12)

    ref.close()
    dist.close()


@pytest.mark.mpi
def test_distributed_context_manager_and_repreprocess():
    """Context manager releases resources and re-calling preprocess updates factors."""
    _configure_block_comm(comm.size)
    a_full, op = _grid_problem(nx=8, ny=2, partitions=(4, 1, 1), hops=1, seed=41)
    n = a_full.shape[0]
    offsets = _row_offsets(n, comm.block.size)
    start, end = int(offsets[comm.block.rank]), int(offsets[comm.block.rank + 1])

    x = xp.ones(n, dtype=xp.complex128)
    a_shifted = (
        a_full + sparse.eye(n, format="csr", dtype=xp.complex128) * 2.0
    ).tocsr()

    ref_shifted = SchwarzPreconditioner(op, SuperLU, cap_strength=0.5, mode="ras")
    ref_shifted.preprocess(a_shifted)

    with SchwarzPreconditioner(
        op, SuperLU, cap_strength=0.5, mode="ras", comm=comm.block
    ) as dist:
        dist.preprocess(a_full[start:end, :])
        _ = dist @ x[start:end]
        # Re-preprocess with updated matrix.
        dist.preprocess(a_shifted[start:end, :])
        xp.testing.assert_allclose(
            dist @ x[start:end], (ref_shifted @ x)[start:end], atol=1e-12
        )

    assert dist._submatrices is None
    with pytest.raises(RuntimeError, match="preprocessed"):
        _ = dist @ x[start:end]

    ref_shifted.close()


@pytest.mark.mpi
def test_distributed_analyze_once_factorize_multiple():
    """Distributed Schwarz analyzes once and factorizes multiple shifted matrices."""
    _configure_block_comm(comm.size)
    a_full, op = _grid_problem(nx=8, ny=2, partitions=(4, 1, 1), hops=1, seed=42)
    n = a_full.shape[0]
    offsets = _row_offsets(n, comm.block.size)
    start, end = int(offsets[comm.block.rank]), int(offsets[comm.block.rank + 1])

    x = xp.ones(n, dtype=xp.complex128)
    a_shifted = (
        a_full + sparse.eye(n, format="csr", dtype=xp.complex128) * 1.5
    ).tocsr()

    ref1 = SchwarzPreconditioner(op, SuperLU, cap_strength=0.5, mode="ras")
    ref1.preprocess(a_full)
    ref2 = SchwarzPreconditioner(op, SuperLU, cap_strength=0.5, mode="ras")
    ref2.preprocess(a_shifted)

    with SchwarzPreconditioner(
        op, SuperLU, cap_strength=0.5, mode="ras", comm=comm.block
    ) as dist:
        dist.analyze(a_full[start:end, :])
        assert dist.is_analyzed
        assert not dist.is_factorized

        dist.factorize(a_full[start:end, :])
        xp.testing.assert_allclose(
            dist @ x[start:end], (ref1 @ x)[start:end], atol=1e-12
        )

        dist.factorize(a_shifted[start:end, :])
        xp.testing.assert_allclose(
            dist @ x[start:end], (ref2 @ x)[start:end], atol=1e-12
        )

        dist.reset()
        assert not dist.is_analyzed
        assert not dist.is_factorized

    ref1.close()
    ref2.close()


@pytest.mark.mpi
@pytest.mark.parametrize("mode", ["ras", "weighted"])
@pytest.mark.parametrize("precond_side", ["right", "left"])
def test_distributed_block_gmres_integration(mode: str, precond_side: str):
    """End-to-end distributed BlockGMRES with distributed SchwarzPreconditioner."""
    _configure_block_comm(comm.size)
    a_full, op = _chain_problem(n=32, partitions=(4, 1, 1), overlap_hops=2)
    n = a_full.shape[0]
    offsets = _row_offsets(n, comm.block.size)
    start, end = int(offsets[comm.block.rank]), int(offsets[comm.block.rank + 1])

    # Two right-hand sides (unit impulses at opposite ends of the chain).
    b_full = xp.zeros((n, 2), dtype=xp.complex128)
    b_full[0, 0] = 1.0
    b_full[-1, 1] = 1.0 - 0.5j
    b_loc = b_full[start:end, :]

    # Serial reference solve.
    ref_schwarz = SchwarzPreconditioner(op, SuperLU, cap_strength=0.5, mode=mode)
    ref_schwarz.preprocess(a_full)
    ref_gmres = BlockGMRES(
        rtol=1e-10, restart=10, maxiter=50, precond_side=precond_side
    )
    x_ref, info_ref = ref_gmres.solve(a_full, b_full, M=ref_schwarz)
    assert info_ref == 0

    # Distributed solve with DCSX matrix.
    a_dcsx = _distribute_matrix(a_full, "dcsx", offsets)
    dist_schwarz = SchwarzPreconditioner(
        op, SuperLU, cap_strength=0.5, mode=mode, comm=comm.block
    )
    dist_schwarz.preprocess(a_dcsx)

    iters_pre = 0
    iters_unpre = 0

    def _cb_pre(_):
        nonlocal iters_pre
        iters_pre += 1

    def _cb_unpre(_):
        nonlocal iters_unpre
        iters_unpre += 1

    dist_gmres = BlockGMRES(
        rtol=1e-10,
        restart=10,
        maxiter=50,
        precond_side=precond_side,
        comm=comm.block,
    )
    x_dist, info_dist = dist_gmres.solve(
        a_dcsx, b_loc, M=dist_schwarz, callback=_cb_pre
    )
    assert info_dist == 0
    assert x_dist.shape == b_loc.shape
    xp.testing.assert_allclose(x_dist, x_ref[start:end, :], atol=1e-9)

    # Verify preconditioning reduces iteration count vs unpreconditioned distributed GMRES.
    x_unpre, info_unpre = dist_gmres.solve(a_dcsx, b_loc, callback=_cb_unpre)
    assert info_unpre == 0
    xp.testing.assert_allclose(x_unpre, x_ref[start:end, :], atol=1e-8)
    assert iters_pre < iters_unpre

    ref_schwarz.close()
    dist_schwarz.close()


def test_real_matrix_with_complex_cap_schwarz_gmres():
    """Real float64 DCSX + real RHS works with complex128 CAP Schwarz in BlockGMRES."""
    _configure_block_comm(1)
    a_real, op = _grid_problem(
        nx=24, ny=2, partitions=(4, 1, 1), hops=1, dtype=xp.float64, seed=21
    )
    a_dcsx = DCSX.from_sparray(a_real)

    rng = np.random.default_rng(22)
    b_real = xp.asarray(rng.standard_normal((a_real.shape[0], 3)), dtype=xp.float64)
    x_exact = xp.linalg.solve(a_real.toarray(), b_real)

    with SchwarzPreconditioner(
        op, SuperLU, cap_strength=0.5, mode="ras", dtype=xp.complex128
    ) as precond:
        precond.preprocess(a_dcsx)
        solver = BlockGMRES(rtol=1e-10, restart=10, maxiter=50, precond_side="right")
        x_sol, info = solver.solve(a_dcsx, b_real, M=precond)

    assert info == 0
    assert a_dcsx.dtype == xp.float64
    assert x_sol.dtype == xp.complex128
    xp.testing.assert_allclose(xp.real(x_sol), x_exact, atol=1e-9)
    xp.testing.assert_allclose(xp.imag(x_sol), 0.0, atol=1e-9)


@pytest.mark.mpi
def test_distributed_real_matrix_with_complex_cap_schwarz_gmres():
    """Distributed real float64 DCSX + real RHS works with complex128 CAP Schwarz."""
    _configure_block_comm(comm.size)
    a_real, op = _grid_problem(
        nx=32, ny=2, partitions=(4, 1, 1), hops=1, dtype=xp.float64, seed=23
    )
    n = a_real.shape[0]
    offsets = _row_offsets(n, comm.block.size)
    start, end = int(offsets[comm.block.rank]), int(offsets[comm.block.rank + 1])

    rng = np.random.default_rng(24)
    b_full = xp.asarray(rng.standard_normal((n, 3)), dtype=xp.float64)
    b_loc = b_full[start:end, :]
    x_exact = xp.linalg.solve(a_real.toarray(), b_full)

    a_dcsx = _distribute_matrix(a_real, "dcsx", offsets)
    with SchwarzPreconditioner(
        op,
        SuperLU,
        cap_strength=0.5,
        mode="ras",
        dtype=xp.complex128,
        comm=comm.block,
    ) as precond:
        precond.preprocess(a_dcsx)
        solver = BlockGMRES(
            rtol=1e-10, restart=10, maxiter=50, precond_side="right", comm=comm.block
        )
        x_dist, info = solver.solve(a_dcsx, b_loc, M=precond)

    assert info == 0
    assert a_dcsx.dtype == xp.float64
    assert x_dist.dtype == xp.complex128
    xp.testing.assert_allclose(xp.real(x_dist), x_exact[start:end, :], atol=1e-9)
    xp.testing.assert_allclose(xp.imag(x_dist), 0.0, atol=1e-9)


@pytest.mark.mpi
@pytest.mark.parametrize("woodbury_cap", [False, True])
def test_distributed_woodbury_obc_and_cap_schwarz_gmres(woodbury_cap: bool):
    """Distributed LowRankOperator + Woodbury Schwarz + BlockGMRES matches exact solve."""
    from qtmg.woodbury import LowRankBlock, LowRankOperator, LowRankUpdate

    _configure_block_comm(comm.size)
    a_real, op = _grid_problem(
        nx=16, ny=2, partitions=(4, 1, 1), hops=1, dtype=xp.float64, seed=29
    )
    n = a_real.shape[0]
    offsets = _row_offsets(n, comm.block.size)
    start, end = int(offsets[comm.block.rank]), int(offsets[comm.block.rank + 1])

    rng = np.random.default_rng(30)
    blocks = []
    for orb_idx in (np.arange(0, 4), np.arange(n - 4, n)):
        u = xp.asarray(rng.standard_normal((4, 2)) + 1j * rng.standard_normal((4, 2)))
        v = xp.asarray(rng.standard_normal((2, 4)) + 1j * rng.standard_normal((2, 4)))
        eig = xp.asarray([2.0 + 0.5j, 1.8 + 0.6j])
        blocks.append(
            LowRankBlock(
                row_indices=xp.asarray(orb_idx, dtype=xp.int64),
                col_indices=xp.asarray(orb_idx, dtype=xp.int64),
                u=u,
                v=v,
                c_inv=-eig,
            )
        )
    obc_update = LowRankUpdate.from_blocks(blocks, shape=(n, n))
    a_full_dense = a_real.toarray().astype(xp.complex128) + obc_update.to_dense()

    b_full = xp.asarray(rng.standard_normal((n, 3)) + 1j * rng.standard_normal((n, 3)))
    b_loc = b_full[start:end, :]
    x_exact = xp.linalg.solve(a_full_dense, b_full)

    a_dcsx = _distribute_matrix(a_real, "dcsx", offsets)
    a_lr_loc = LowRankOperator(a_dcsx, obc_update, local_rows=(start, end))

    solver_dtype = xp.float64 if woodbury_cap else xp.complex128
    with SchwarzPreconditioner(
        op,
        lambda: SuperLU(matrix_dtype=solver_dtype),
        cap_strength=0.6,
        mode="ras",
        dtype=xp.complex128,
        comm=comm.block,
        woodbury_cap=woodbury_cap,
    ) as precond:
        precond.analyze(a_lr_loc)
        precond.factorize(a_lr_loc)
        solver = BlockGMRES(
            rtol=1e-10, restart=12, maxiter=50, precond_side="right", comm=comm.block
        )
        x_dist, info = solver.solve(a_lr_loc, b_loc, M=precond)

    assert info == 0
    xp.testing.assert_allclose(x_dist, x_exact[start:end, :], atol=1e-9)
