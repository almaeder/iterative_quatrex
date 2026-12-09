# Copyright (c) 2024-2026 ETH Zurich and the authors of the qtmg package.

"""Serial and MPI unit tests for distributed ``CoarsePreconditioner``."""

import numpy as np
import pytest

from qtmg.basis import (
    CoarsePreconditioner,
    DenseHermitianEigenSolver,
    HamiltonianOverlapProblem,
    NearestModesSelector,
    build_basis,
)
from qtmg.partitioning.core_partitioner import partition_orbitals
from qtmg.partitioning.overlap_addition import add_overlap
from qtmg.redistribution import DomainRedistributor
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


def _open_chain(
    n: int = 24,
    partitions: tuple[int, int, int] = (4, 1, 1),
    overlap_hops: int = 2,
    energy: float = 1.5,
    boundary_sigma: complex = -0.5j,
):
    """1D tight-binding chain with non-orthogonal S and open-boundary Sigma."""
    coords = xp.zeros((n, 3), dtype=float)
    coords[:, 0] = xp.arange(n, dtype=float)
    lattice = np.diag([float(n), 1.0, 1.0])
    partition = partition_orbitals(coords, lattice, partitions)

    h_diag = xp.full(n, 2.0, dtype=xp.float64) + xp.linspace(
        0.0, 0.05, n, dtype=xp.float64
    )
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


def _distribute_matrix(mat: sparse.csr_matrix, kind: str, offsets: np.ndarray):
    start = int(offsets[comm.block.rank])
    end = int(offsets[comm.block.rank + 1])
    local_sp = mat[start:end, :]
    if kind == "csr":
        return local_sp
    if kind == "dcsx":
        return DCSX.from_sparray(local_sp, symmetry=None, allocate=True)
    raise ValueError(f"Unknown kind: {kind}")


# ---------------------------------------------------------------------------
# Serial tests (run without MPI)
# ---------------------------------------------------------------------------


def test_serial_coarse_dcsx_and_context_manager():
    """Serial CoarsePreconditioner accepts DCSX and supports context manager cleanup."""
    _configure_block_comm(1)
    h, s, _, a, op = _open_chain(n=12, partitions=(3, 1, 1), overlap_hops=1)
    basis = build_basis(
        op,
        HamiltonianOverlapProblem(h, s),
        DenseHermitianEigenSolver(),
        NearestModesSelector(target_energy=1.5, n_modes=2),
    )

    ref = CoarsePreconditioner(basis, SuperLU, restriction="galerkin")
    ref.preprocess(a)

    b = xp.arange(1, 13, dtype=xp.complex128)
    y_ref = ref @ b

    a_dcsx = DCSX.from_sparray(a, symmetry=None, allocate=True)
    with CoarsePreconditioner(basis, SuperLU, restriction="galerkin") as coarse:
        coarse.preprocess(a_dcsx)
        xp.testing.assert_allclose(coarse @ b, y_ref, atol=1e-12)

    assert coarse.coarse_matrix is None
    with pytest.raises(RuntimeError, match="preprocessed"):
        _ = coarse @ b
    ref.close()


# ---------------------------------------------------------------------------
# MPI tests (run with pytest --only-mpi)
# ---------------------------------------------------------------------------


@pytest.mark.mpi
@pytest.mark.parametrize("restriction", ["galerkin", "transpose", "least_squares"])
@pytest.mark.parametrize("matrix_kind", ["csr", "dcsx"])
def test_distributed_coarse_parity_with_serial(restriction: str, matrix_kind: str):
    """Distributed CoarsePreconditioner matches serial reference across modes."""
    _configure_block_comm(comm.size)
    h, s, _, a, op = _open_chain(n=25, partitions=(5, 1, 1), overlap_hops=2)
    n = a.shape[0]
    offsets = _row_offsets(n, comm.block.size)
    start, end = int(offsets[comm.block.rank]), int(offsets[comm.block.rank + 1])

    rng = np.random.default_rng(13)
    x_1d = xp.asarray(rng.standard_normal(n) + 1j * rng.standard_normal(n))
    x_2d = xp.asarray(rng.standard_normal((n, 3)) + 1j * rng.standard_normal((n, 3)))

    selector = NearestModesSelector(target_energy=1.5, n_modes=3)
    ref_basis = build_basis(
        op, HamiltonianOverlapProblem(h, s), DenseHermitianEigenSolver(), selector
    )
    ref = CoarsePreconditioner(ref_basis, SuperLU, restriction=restriction)
    ref.preprocess(a)
    y_ref_1d = ref @ x_1d
    y_ref_2d = ref @ x_2d

    redist = DomainRedistributor(op, comm=comm.block, row_offsets=offsets)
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

    a_loc = _distribute_matrix(a, matrix_kind, offsets)
    # Inherits comm automatically from dist_basis.
    dist = CoarsePreconditioner(dist_basis, SuperLU, restriction=restriction)
    assert dist.comm is comm.block
    assert dist.shape == (end - start, end - start)
    dist.preprocess(a_loc)

    y_dist_1d = dist @ x_1d[start:end]
    y_dist_2d = dist @ x_2d[start:end, :]
    assert y_dist_1d.shape == (end - start,)
    assert y_dist_2d.shape == (end - start, 3)

    xp.testing.assert_allclose(y_dist_1d, y_ref_1d[start:end], atol=1e-11)
    xp.testing.assert_allclose(y_dist_2d, y_ref_2d[start:end, :], atol=1e-11)

    ref.close()
    dist.close()


@pytest.mark.mpi
def test_distributed_custom_restriction_and_chunked_projection():
    """Custom row-block restriction and chunked projection (>64 cols) match serial."""
    _configure_block_comm(comm.size)
    n = 90
    n_coarse = 72  # > _PROJECTION_CHUNK_SIZE (64)
    offsets = _row_offsets(n, comm.block.size)
    start, end = int(offsets[comm.block.rank]), int(offsets[comm.block.rank + 1])

    rng = np.random.default_rng(19)
    a_dense = xp.asarray(
        rng.standard_normal((n, n)) + 1j * rng.standard_normal((n, n))
    ) + 20.0 * xp.eye(n, dtype=xp.complex128)
    a_full = sparse.csr_matrix(a_dense)

    p_dense = xp.asarray(
        rng.standard_normal((n, n_coarse)) + 1j * rng.standard_normal((n, n_coarse))
    )
    r_dense = xp.asarray(
        rng.standard_normal((n_coarse, n)) + 1j * rng.standard_normal((n_coarse, n))
    )
    p_full = sparse.csc_matrix(p_dense)
    r_full = sparse.csr_matrix(r_dense)

    ref = CoarsePreconditioner(p_full, SuperLU, restriction=r_full)
    ref.preprocess(a_full)

    p_loc = p_full[start:end, :].tocsc()
    r_loc = r_full[:, start:end].tocsr()
    dist = CoarsePreconditioner(p_loc, SuperLU, restriction=r_loc, comm=comm.block)
    dist.preprocess(_distribute_matrix(a_full, "dcsx", offsets))

    assert ref.coarse_matrix is not None and dist.coarse_matrix is not None
    xp.testing.assert_allclose(
        dist.coarse_matrix.toarray(), ref.coarse_matrix.toarray(), atol=1e-10
    )

    x = xp.asarray(rng.standard_normal((n, 2)) + 1j * rng.standard_normal((n, 2)))
    xp.testing.assert_allclose(
        dist @ x[start:end, :], (ref @ x)[start:end, :], atol=1e-10
    )

    ref.close()
    dist.close()


@pytest.mark.mpi
def test_distributed_empty_basis_and_repreprocess():
    """Handles 0-column distributed basis and re-preprocessing across energies."""
    _configure_block_comm(comm.size)
    h, s, sigma, a1, op = _open_chain(n=16, partitions=(4, 1, 1), energy=1.2)
    a2 = (2.8 * s - h - sigma).tocsr()
    n = a1.shape[0]
    offsets = _row_offsets(n, comm.block.size)
    start, end = int(offsets[comm.block.rank]), int(offsets[comm.block.rank + 1])

    # Empty basis.
    empty_p = sparse.csc_matrix((end - start, 0), dtype=xp.complex128)
    empty_coarse = CoarsePreconditioner(empty_p, SuperLU, comm=comm.block)
    empty_coarse.preprocess(a1[start:end, :])
    b_loc = xp.ones(end - start, dtype=xp.complex128)
    xp.testing.assert_allclose(
        empty_coarse @ b_loc, xp.zeros(end - start, dtype=xp.complex128)
    )
    empty_coarse.close()

    # Re-preprocess across two energies.
    redist = DomainRedistributor(op, comm=comm.block, row_offsets=offsets)
    dist_basis = build_basis(
        op,
        HamiltonianOverlapProblem(
            h[start:end, :], s[start:end, :], redistributor=redist
        ),
        DenseHermitianEigenSolver(),
        NearestModesSelector(target_energy=1.5, n_modes=2),
        redistributor=redist,
    )
    ref_basis = build_basis(
        op,
        HamiltonianOverlapProblem(h, s),
        DenseHermitianEigenSolver(),
        NearestModesSelector(target_energy=1.5, n_modes=2),
    )

    b_full = xp.arange(1, n + 1, dtype=xp.complex128)
    ref = CoarsePreconditioner(ref_basis, SuperLU)
    with CoarsePreconditioner(dist_basis, SuperLU) as dist:
        ref.preprocess(a1)
        dist.preprocess(a1[start:end, :])
        xp.testing.assert_allclose(
            dist @ b_full[start:end], (ref @ b_full)[start:end], atol=1e-11
        )

        ref.preprocess(a2)
        dist.preprocess(a2[start:end, :])
        xp.testing.assert_allclose(
            dist @ b_full[start:end], (ref @ b_full)[start:end], atol=1e-11
        )
    ref.close()


@pytest.mark.mpi
def test_distributed_coarse_subcommunicator():
    """Works on a subcommunicator (block_comm_size=2 on >= 4 MPI ranks)."""
    if comm.size < 4:
        pytest.skip("Requires at least 4 MPI ranks to test block_comm_size=2.")

    _configure_block_comm(2)
    h, s, _, a, op = _open_chain(n=20, partitions=(4, 1, 1), overlap_hops=1)
    offsets = _row_offsets(20, comm.block.size)
    start, end = int(offsets[comm.block.rank]), int(offsets[comm.block.rank + 1])

    redist = DomainRedistributor(op, comm=comm.block, row_offsets=offsets)
    selector = NearestModesSelector(target_energy=1.5, n_modes=2)
    ref_basis = build_basis(
        op, HamiltonianOverlapProblem(h, s), DenseHermitianEigenSolver(), selector
    )
    dist_basis = build_basis(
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

    ref = CoarsePreconditioner(ref_basis, SuperLU)
    ref.preprocess(a)
    dist = CoarsePreconditioner(dist_basis, SuperLU)
    dist.preprocess(_distribute_matrix(a, "dcsx", offsets))

    x = xp.arange(1, 21, dtype=xp.complex128)
    xp.testing.assert_allclose(dist @ x[start:end], (ref @ x)[start:end], atol=1e-11)

    ref.close()
    dist.close()
