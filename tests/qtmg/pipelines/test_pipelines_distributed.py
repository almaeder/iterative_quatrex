# Copyright (c) 2024-2026 ETH Zurich and the authors of the qtmg package.

"""MPI unit and integration tests for distributed ``qtmg.pipelines``."""

import numpy as np
import pytest

from qtmg.basis import (
    CoarsePreconditioner,
    DenseHermitianEigenSolver,
    HamiltonianOverlapProblem,
    NearestModesSelector,
    build_basis,
)
from qtmg.gmres.gmres import BlockGMRES
from qtmg.partitioning.core_partitioner import partition_orbitals
from qtmg.partitioning.overlap_addition import add_overlap
from qtmg.pipelines import (
    AdditivePreconditioner,
    MultiplicativePreconditioner,
    two_level_preconditioner,
)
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


def _chain_system(
    n: int = 48,
    partitions: tuple[int, int, int] = (6, 1, 1),
    overlap_hops: int = 3,
    energy: float = 0.5,
):
    """1D tight-binding chain with open-boundary self-energy."""
    coords = xp.zeros((n, 3), dtype=float)
    coords[:, 0] = xp.arange(n, dtype=float)
    lattice = np.diag([float(n), 1.0, 1.0])
    partition = partition_orbitals(coords, lattice, partitions)

    h_diag = xp.full(n, 2.0, dtype=xp.float64) + xp.linspace(
        0.0, 0.02, n, dtype=xp.float64
    )
    h_off = xp.full(n - 1, -1.0, dtype=xp.float64)
    h = sparse.diags([h_off, h_diag, h_off], offsets=[-1, 0, 1], format="csr")
    s = sparse.eye(n, format="csr", dtype=xp.float64)

    sig_diag = xp.zeros(n, dtype=xp.complex128)
    sig_diag[0] = -0.5j
    sig_diag[-1] = -0.5j
    a = (energy * s - h - sparse.diags([sig_diag], offsets=[0], format="csr")).tocsr()

    op = add_overlap(partition, coords, lattice, overlap_hops=overlap_hops, graph=h)
    return h, s, a, op


def _distribute_matrix(mat: sparse.csr_matrix, kind: str, offsets: np.ndarray):
    start = int(offsets[comm.block.rank])
    end = int(offsets[comm.block.rank + 1])
    local_sp = mat[start:end, :]
    if kind == "csr":
        return local_sp
    if kind == "dcsx":
        return DCSX.from_sparray(local_sp, symmetry=None, allocate=True)
    raise ValueError(f"Unknown kind: {kind}")


@pytest.mark.mpi
@pytest.mark.parametrize(
    "mode", ["vcycle", "multiplicative", "coarse_first", "additive"]
)
@pytest.mark.parametrize("matrix_kind", ["csr", "dcsx"])
def test_distributed_two_level_parity_with_serial(mode: str, matrix_kind: str):
    """All two_level_preconditioner modes match serial reference for 1D and 2D RHS."""
    _configure_block_comm(comm.size)
    n = 33  # Non-divisible by 2 and 4 to test non-uniform row blocks.
    energy = 0.5
    h, s, a, op = _chain_system(
        n=n, partitions=(4, 1, 1), overlap_hops=2, energy=energy
    )
    offsets = _row_offsets(n, comm.block.size)
    start, end = int(offsets[comm.block.rank]), int(offsets[comm.block.rank + 1])

    selector = NearestModesSelector(target_energy=energy, n_modes=3)

    # Serial reference.
    ref_schwarz = SchwarzPreconditioner(op, SuperLU, cap_strength=0.5, mode="ras")
    ref_basis = build_basis(
        op, HamiltonianOverlapProblem(h, s), DenseHermitianEigenSolver(), selector
    )
    ref_coarse = CoarsePreconditioner(ref_basis, SuperLU, restriction="galerkin")
    ref_precond = two_level_preconditioner(ref_schwarz, ref_coarse, mode=mode)
    ref_precond.preprocess(a)

    # Distributed two-level sharing a single DomainRedistributor.
    redist = DomainRedistributor(op, comm=comm.block, row_offsets=offsets)
    dist_schwarz = SchwarzPreconditioner(
        op, SuperLU, cap_strength=0.5, mode="ras", redistributor=redist
    )
    dist_basis = build_basis(
        op,
        HamiltonianOverlapProblem(
            _distribute_matrix(h, matrix_kind, offsets),
            _distribute_matrix(s, matrix_kind, offsets),
            redistributor=redist,
        ),
        DenseHermitianEigenSolver(),
        selector,
        redistributor=redist,
    )
    dist_coarse = CoarsePreconditioner(dist_basis, SuperLU, restriction="galerkin")

    # Test automatic comm inference (no explicit comm passed to two_level_preconditioner).
    dist_precond = two_level_preconditioner(dist_schwarz, dist_coarse, mode=mode)
    assert dist_precond.comm is comm.block

    a_loc = _distribute_matrix(a, matrix_kind, offsets)
    dist_precond.preprocess(a_loc)

    rng = np.random.default_rng(101)
    x_1d = xp.asarray(rng.standard_normal(n) + 1j * rng.standard_normal(n))
    x_2d = xp.asarray(rng.standard_normal((n, 3)) + 1j * rng.standard_normal((n, 3)))

    xp.testing.assert_allclose(
        dist_precond @ x_1d[start:end], (ref_precond @ x_1d)[start:end], atol=1e-11
    )
    xp.testing.assert_allclose(
        dist_precond @ x_2d[start:end, :],
        (ref_precond @ x_2d)[start:end, :],
        atol=1e-11,
    )

    ref_precond.close()
    dist_precond.close()


@pytest.mark.mpi
def test_distributed_nested_pipeline_and_context_manager():
    """Nested AdditivePreconditioner inside MultiplicativePreconditioner works distributed."""
    _configure_block_comm(comm.size)
    n = 24
    energy = 0.5
    h, s, a, op = _chain_system(
        n=n, partitions=(4, 1, 1), overlap_hops=2, energy=energy
    )
    offsets = _row_offsets(n, comm.block.size)
    start, end = int(offsets[comm.block.rank]), int(offsets[comm.block.rank + 1])

    selector = NearestModesSelector(target_energy=energy, n_modes=2)

    ref_s = SchwarzPreconditioner(op, SuperLU, cap_strength=0.3, mode="ras")
    ref_c = CoarsePreconditioner(
        build_basis(
            op, HamiltonianOverlapProblem(h, s), DenseHermitianEigenSolver(), selector
        ),
        SuperLU,
    )
    ref_nested = MultiplicativePreconditioner(
        [AdditivePreconditioner([ref_s, ref_c], weights=[0.5, 0.5]), ref_s]
    )
    ref_nested.preprocess(a)

    redist = DomainRedistributor(op, comm=comm.block, row_offsets=offsets)
    dist_s = SchwarzPreconditioner(
        op, SuperLU, cap_strength=0.3, mode="ras", redistributor=redist
    )
    dist_c = CoarsePreconditioner(
        build_basis(
            op,
            HamiltonianOverlapProblem(
                h[start:end, :], s[start:end, :], redistributor=redist
            ),
            DenseHermitianEigenSolver(),
            selector,
            redistributor=redist,
        ),
        SuperLU,
    )

    rng = np.random.default_rng(7)
    x = xp.asarray(rng.standard_normal((n, 2)) + 1j * rng.standard_normal((n, 2)))

    with MultiplicativePreconditioner(
        [
            AdditivePreconditioner(
                [dist_s, dist_c], weights=[0.5, 0.5], comm=comm.block
            ),
            dist_s,
        ],
        comm=comm.block,
    ) as dist_nested:
        dist_nested.preprocess(_distribute_matrix(a, "dcsx", offsets))
        xp.testing.assert_allclose(
            dist_nested @ x[start:end, :], (ref_nested @ x)[start:end, :], atol=1e-11
        )

    ref_nested.close()


@pytest.mark.mpi
@pytest.mark.parametrize("precond_side", ["right", "left"])
def test_distributed_two_level_gmres_beats_single_level(precond_side: str):
    """End-to-end distributed two-level Schwarz + Hk-GenEO Coarse beats single-level Schwarz."""
    _configure_block_comm(comm.size)
    n = 96
    energy = 0.5
    h, s, a, op = _chain_system(
        n=n, partitions=(12, 1, 1), overlap_hops=3, energy=energy
    )
    offsets = _row_offsets(n, comm.block.size)
    start, end = int(offsets[comm.block.rank]), int(offsets[comm.block.rank + 1])

    b_full = xp.zeros((n, 2), dtype=xp.complex128)
    b_full[0, 0] = 1.0
    b_full[-1, 1] = 1.0
    b_loc = b_full[start:end, :]

    # Serial reference solution.
    x_exact = xp.linalg.solve(a.toarray(), b_full)

    # Distributed setup sharing one DomainRedistributor.
    a_dcsx = _distribute_matrix(a, "dcsx", offsets)
    redist = DomainRedistributor(op, comm=comm.block, row_offsets=a_dcsx.row_offsets)
    schwarz = SchwarzPreconditioner(
        op, SuperLU, cap_strength=0.0, mode="ras", redistributor=redist
    )
    basis = build_basis(
        op,
        HamiltonianOverlapProblem(
            _distribute_matrix(h, "dcsx", offsets),
            _distribute_matrix(s, "dcsx", offsets),
            redistributor=redist,
        ),
        DenseHermitianEigenSolver(),
        NearestModesSelector(target_energy=energy, n_modes=4),
        redistributor=redist,
    )
    coarse = CoarsePreconditioner(basis, SuperLU, restriction="galerkin")

    with two_level_preconditioner(schwarz, coarse, mode="vcycle") as two_level:
        two_level.preprocess(a_dcsx)

        gmres = BlockGMRES(
            rtol=1e-6,
            restart=10,
            maxiter=100,
            precond_side=precond_side,
            debug=True,
            comm=comm.block,
        )

        _, info_1lvl, hist_1lvl, _ = gmres.solve(a_dcsx, b_loc, M=schwarz)
        x_2lvl, info_2lvl, hist_2lvl, _ = gmres.solve(a_dcsx, b_loc, M=two_level)

        assert info_1lvl == 0 and info_2lvl == 0
        xp.testing.assert_allclose(x_2lvl, x_exact[start:end, :], atol=1e-5)
        assert len(hist_2lvl[0]) < len(hist_1lvl[0])


@pytest.mark.mpi
@pytest.mark.parametrize("mode", ["vcycle", "additive"])
def test_distributed_two_level_analyze_factorize_reuse(mode: str):
    """Distributed two-level pipeline splits analyze/factorize and reuses analysis across energies."""
    _configure_block_comm(comm.size)
    n = 33
    h, s, a1, op = _chain_system(n=n, partitions=(4, 1, 1), overlap_hops=2, energy=0.5)
    a2 = (a1 + 0.75 * s).tocsr()
    offsets = _row_offsets(n, comm.block.size)
    start, end = int(offsets[comm.block.rank]), int(offsets[comm.block.rank + 1])

    selector = NearestModesSelector(target_energy=0.5, n_modes=3)

    ref_s = SchwarzPreconditioner(op, SuperLU, cap_strength=0.5, mode="ras")
    ref_b = build_basis(
        op, HamiltonianOverlapProblem(h, s), DenseHermitianEigenSolver(), selector
    )
    ref_c = CoarsePreconditioner(ref_b, SuperLU, restriction="galerkin")
    ref_p = two_level_preconditioner(ref_s, ref_c, mode=mode)

    redist = DomainRedistributor(op, comm=comm.block, row_offsets=offsets)
    dist_s = SchwarzPreconditioner(
        op, SuperLU, cap_strength=0.5, mode="ras", redistributor=redist
    )
    dist_b = build_basis(
        op,
        HamiltonianOverlapProblem(
            _distribute_matrix(h, "dcsx", offsets),
            _distribute_matrix(s, "dcsx", offsets),
            redistributor=redist,
        ),
        DenseHermitianEigenSolver(),
        selector,
        redistributor=redist,
    )
    dist_c = CoarsePreconditioner(dist_b, SuperLU, restriction="galerkin")

    a1_dcsx = _distribute_matrix(a1, "dcsx", offsets)
    a2_dcsx = _distribute_matrix(a2, "dcsx", offsets)

    rng = np.random.default_rng(202)
    x = xp.asarray(rng.standard_normal((n, 2)) + 1j * rng.standard_normal((n, 2)))

    with two_level_preconditioner(dist_s, dist_c, mode=mode) as dist_p:
        assert not dist_p.is_analyzed
        assert not dist_p.is_factorized

        dist_p.analyze(a1_dcsx)
        assert dist_p.is_analyzed
        assert not dist_p.is_factorized

        dist_p.factorize(a1_dcsx)
        assert dist_p.is_factorized
        ref_p.preprocess(a1)
        xp.testing.assert_allclose(
            dist_p @ x[start:end, :], (ref_p @ x)[start:end, :], atol=1e-11
        )

        # Reuse symbolic analysis for second energy.
        dist_p.factorize(a2_dcsx)
        ref_p.preprocess(a2)
        xp.testing.assert_allclose(
            dist_p @ x[start:end, :], (ref_p @ x)[start:end, :], atol=1e-11
        )

    ref_p.close()
