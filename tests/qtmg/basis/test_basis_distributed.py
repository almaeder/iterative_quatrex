# Copyright (c) 2024-2026 ETH Zurich and the authors of the qtmg package.

"""Serial and MPI unit tests for distributed ``qtmg.basis`` construction."""

import numpy as np
import pytest

from qtmg.basis import (
    BasisBuilder,
    DenseGeneralEigenSolver,
    DenseHermitianEigenSolver,
    HamiltonianOverlapProblem,
    NearestModesSelector,
    SmallestModesSelector,
    WindowSelector,
    build_basis,
)
from qtmg.partitioning.core_partitioner import partition_orbitals
from qtmg.partitioning.overlap_addition import add_overlap
from qtmg.redistribution import DomainRedistributor
from qttools import sparse, xp
from qttools.comm import comm
from qttools.datastructures.dcsx import DCSX
from qttools.utils.mpi_utils import get_section_sizes


def _configure_block_comm(block_comm_size: int) -> None:
    comm.configure(block_comm_size=block_comm_size, override=True)


def _row_offsets(n: int, size: int) -> np.ndarray:
    section_sizes, _ = get_section_sizes(n, size)
    return np.cumsum([0] + section_sizes, dtype=np.int64)


def _chain_problem(
    n: int = 24,
    partitions: tuple[int, int, int] = (4, 1, 1),
    overlap_hops: int = 2,
    non_orthogonal: bool = True,
    complex_hopping: bool = False,
):
    """Builds a 1D Hermitian tight-binding chain (H, S, OverlappingPartition)."""
    coords = xp.zeros((n, 3), dtype=float)
    coords[:, 0] = xp.arange(n, dtype=float)
    lattice = np.diag([float(n), 1.0, 1.0])
    partition = partition_orbitals(coords, lattice, partitions)

    dtype = xp.complex128 if complex_hopping else xp.float64
    h_diag = xp.full(n, 2.0, dtype=dtype)
    # Break degeneracy slightly so eigenvector ordering is unique across ranks.
    h_diag = h_diag + xp.linspace(0.0, 0.05, n, dtype=xp.float64).astype(dtype)
    hop = (-1.0 - 0.1j) if complex_hopping else -1.0
    h_upper = xp.full(n - 1, hop, dtype=dtype)
    h_lower = xp.full(n - 1, np.conj(hop), dtype=dtype)
    h = sparse.diags([h_lower, h_diag, h_upper], offsets=[-1, 0, 1], format="csr")

    if non_orthogonal:
        s_diag = xp.full(n, 1.0, dtype=dtype)
        s_off = xp.full(n - 1, 0.1, dtype=dtype)
        s = sparse.diags([s_off, s_diag, s_off], offsets=[-1, 0, 1], format="csr")
    else:
        s = None

    op = add_overlap(partition, coords, lattice, overlap_hops=overlap_hops, graph=h)
    return h, s, op


def _distribute_matrix(mat: sparse.csr_matrix, kind: str, offsets: np.ndarray):
    start = int(offsets[comm.block.rank])
    end = int(offsets[comm.block.rank + 1])
    local_sp = mat[start:end, :]
    if kind == "csr":
        return local_sp
    if kind == "dcsx":
        return DCSX.from_sparray(local_sp, symmetry=None, allocate=True)
    raise ValueError(f"Unknown kind: {kind}")


def _assert_basis_columns_match_up_to_phase(
    p_dist_block, p_ref_block, atol: float = 1e-11
):
    """Compares basis columns up to arbitrary unit-modulus eigenvector phase."""
    a = p_dist_block.toarray()
    b = p_ref_block.toarray()
    assert a.shape == b.shape
    for j in range(a.shape[1]):
        col_a = a[:, j]
        col_b = b[:, j]
        # Align phase using largest-magnitude entry in col_b.
        if float(xp.linalg.norm(col_b)) == 0.0:
            xp.testing.assert_allclose(col_a, col_b, atol=atol)
            continue
        k_max = int(xp.argmax(xp.abs(col_b)))
        if float(xp.abs(col_a[k_max])) > 1e-12:
            phase = col_b[k_max] / col_a[k_max]
            phase = phase / xp.abs(phase)
            xp.testing.assert_allclose(col_a * phase, col_b, atol=atol)
        else:
            xp.testing.assert_allclose(col_a, col_b, atol=atol)


# ---------------------------------------------------------------------------
# Serial tests (run without MPI)
# ---------------------------------------------------------------------------


def test_serial_dcsx_and_redistributor_parity():
    """Serial DCSX input and explicit serial DomainRedistributor match reference."""
    _configure_block_comm(1)
    h, s, op = _chain_problem(n=16, partitions=(4, 1, 1), overlap_hops=1)
    selector = NearestModesSelector(target_energy=1.5, n_modes=2)

    ref = build_basis(
        op,
        HamiltonianOverlapProblem(h, s),
        DenseHermitianEigenSolver(),
        selector,
    )

    h_dcsx = DCSX.from_sparray(h, symmetry=None, allocate=True)
    s_dcsx = DCSX.from_sparray(s, symmetry=None, allocate=True)
    basis_dcsx = build_basis(
        op,
        HamiltonianOverlapProblem(h_dcsx, s_dcsx),
        DenseHermitianEigenSolver(),
        selector,
    )
    xp.testing.assert_array_equal(basis_dcsx.domain_offsets, ref.domain_offsets)
    _assert_basis_columns_match_up_to_phase(basis_dcsx.prolongation, ref.prolongation)

    redist = DomainRedistributor(op, comm=None)
    basis_redist = build_basis(
        op,
        HamiltonianOverlapProblem(h_dcsx, s_dcsx, redistributor=redist),
        DenseHermitianEigenSolver(),
        selector,
        redistributor=redist,
    )
    assert basis_redist.n_orbitals == ref.n_orbitals
    assert basis_redist.n_local_rows == ref.n_orbitals
    xp.testing.assert_array_equal(basis_redist.domain_offsets, ref.domain_offsets)
    _assert_basis_columns_match_up_to_phase(basis_redist.prolongation, ref.prolongation)


def test_invalid_distributed_basis_arguments():
    """Passing both comm and redistributor or mismatched overlapping raises ValueError."""
    _configure_block_comm(1)
    h, s, op1 = _chain_problem(n=12, partitions=(2, 1, 1), overlap_hops=1)
    _, _, op2 = _chain_problem(n=12, partitions=(3, 1, 1), overlap_hops=1)
    redist1 = DomainRedistributor(op1, comm=None)
    prob = HamiltonianOverlapProblem(h, s)
    solver = DenseHermitianEigenSolver()

    with pytest.raises(ValueError, match="not both"):
        build_basis(op1, prob, solver, comm=comm.block, redistributor=redist1)

    with pytest.raises(ValueError, match="overlapping"):
        BasisBuilder(op2, prob, solver, redistributor=redist1)


# ---------------------------------------------------------------------------
# MPI tests (run with pytest --only-mpi)
# ---------------------------------------------------------------------------


@pytest.mark.mpi
@pytest.mark.parametrize("matrix_kind", ["csr", "dcsx"])
@pytest.mark.parametrize("non_orthogonal", [False, True])
@pytest.mark.parametrize("complex_hopping", [False, True])
def test_distributed_build_basis_parity(
    matrix_kind: str, non_orthogonal: bool, complex_hopping: bool
):
    """Distributed build_basis matches serial reference on CSR and DCSX inputs."""
    _configure_block_comm(comm.size)
    h, s, op = _chain_problem(
        n=24,
        partitions=(4, 1, 1),
        overlap_hops=2,
        non_orthogonal=non_orthogonal,
        complex_hopping=complex_hopping,
    )
    n = h.shape[0]
    offsets = _row_offsets(n, comm.block.size)
    start, end = int(offsets[comm.block.rank]), int(offsets[comm.block.rank + 1])

    selector = NearestModesSelector(target_energy=1.5, n_modes=3)
    ref = build_basis(
        op,
        HamiltonianOverlapProblem(h, s),
        DenseHermitianEigenSolver(),
        selector,
    )

    h_loc = _distribute_matrix(h, matrix_kind, offsets)
    s_loc = _distribute_matrix(s, matrix_kind, offsets) if s is not None else None
    redist = DomainRedistributor(op, comm=comm.block, row_offsets=offsets)

    dist = build_basis(
        op,
        HamiltonianOverlapProblem(h_loc, s_loc, redistributor=redist),
        DenseHermitianEigenSolver(),
        selector,
        redistributor=redist,
    )

    assert dist.n_orbitals == n
    assert dist.n_local_rows == end - start
    assert dist.n_coarse == ref.n_coarse
    assert dist.n_domains == ref.n_domains
    assert dist.comm is comm.block
    xp.testing.assert_array_equal(dist.domain_offsets, ref.domain_offsets)
    for k in range(ref.n_domains):
        xp.testing.assert_allclose(dist.eigenvalues[k], ref.eigenvalues[k], atol=1e-11)

    _assert_basis_columns_match_up_to_phase(
        dist.prolongation, ref.prolongation[start:end, :], atol=1e-11
    )


@pytest.mark.mpi
def test_distributed_basis_builder_spectrum_reuse_and_custom_splits():
    """Distributed BasisBuilder reuses local spectra across energies with custom splits."""
    _configure_block_comm(comm.size)
    h, s, op = _chain_problem(n=25, partitions=(5, 1, 1), overlap_hops=2)
    n = h.shape[0]
    p = comm.block.size

    # Non-uniform row split and reversed domain ownership.
    counts = np.full(p, n // p, dtype=np.int64)
    counts[0] += n - int(counts.sum())
    if p >= 2 and counts[1] > 1:
        counts[0] += 1
        counts[1] -= 1
    offsets = np.concatenate([np.array([0], dtype=np.int64), np.cumsum(counts)])
    start, end = int(offsets[comm.block.rank]), int(offsets[comm.block.rank + 1])

    domain_owner = np.array([(p - 1 - (k % p)) for k in range(op.n_domains)])
    redist = DomainRedistributor(
        op, comm=comm.block, row_offsets=offsets, domain_owner=domain_owner
    )

    h_dcsx = _distribute_matrix(h, "dcsx", offsets)
    s_dcsx = _distribute_matrix(s, "dcsx", offsets)

    base_solver = DenseHermitianEigenSolver()
    local_calls = 0

    def counting_solver(lhs, rhs):
        nonlocal local_calls
        local_calls += 1
        return base_solver.solve(lhs, rhs)

    builder = BasisBuilder(
        op,
        HamiltonianOverlapProblem(h_dcsx, s_dcsx, redistributor=redist),
        counting_solver,
        redistributor=redist,
    )

    sel1 = NearestModesSelector(target_energy=0.5, n_modes=2)
    sel2 = NearestModesSelector(target_energy=3.2, n_modes=3)

    b1 = builder.build(selector=sel1)
    assert local_calls == len(redist.local_domain_ids)

    b2 = builder.build(selector=sel2)
    assert local_calls == len(redist.local_domain_ids)  # Cached spectrum reused!

    ref_builder = BasisBuilder(
        op, HamiltonianOverlapProblem(h, s), DenseHermitianEigenSolver()
    )
    ref1 = ref_builder.build(selector=sel1)
    ref2 = ref_builder.build(selector=sel2)

    xp.testing.assert_array_equal(b1.domain_offsets, ref1.domain_offsets)
    xp.testing.assert_array_equal(b2.domain_offsets, ref2.domain_offsets)
    _assert_basis_columns_match_up_to_phase(
        b1.prolongation, ref1.prolongation[start:end, :]
    )
    _assert_basis_columns_match_up_to_phase(
        b2.prolongation, ref2.prolongation[start:end, :]
    )

    # Explicit recompute_spectrum triggers fresh solves on owned domains only.
    builder.build(selector=sel1, recompute_spectrum=True)
    assert local_calls == 2 * len(redist.local_domain_ids)


@pytest.mark.mpi
def test_distributed_asymmetric_cap_global_reach():
    """HamiltonianOverlapProblem uses global_reach so CAP eigenproblems match serial."""
    _configure_block_comm(comm.size)
    coords = xp.asarray(
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.5, 0.0, 0.0], [3.8, 0.0, 0.0]]
    )
    lattice = np.diag([4.0, 1.0, 1.0])
    partition = partition_orbitals(coords, lattice, (2, 1, 1))
    op = add_overlap(partition, coords, lattice, overlap_distance=1.1)

    h = sparse.diags(
        [xp.asarray([1.0, 2.0, 3.0, 4.0], dtype=xp.float64)], offsets=[0], format="csr"
    )
    offsets = _row_offsets(4, comm.block.size)
    start, end = int(offsets[comm.block.rank]), int(offsets[comm.block.rank + 1])

    ref_prob = HamiltonianOverlapProblem(h, cap_strength=1.5)
    redist = DomainRedistributor(op, comm=comm.block, row_offsets=offsets)
    dist_prob = HamiltonianOverlapProblem(
        h[start:end, :], cap_strength=1.5, redistributor=redist
    )

    for k_loc, k_glob in enumerate(redist.local_domain_ids):
        h_ref, _ = ref_prob.build(k_glob, op)
        h_loc, _ = dist_prob.build(k_loc, redist.local_overlapping)
        xp.testing.assert_allclose(h_loc.toarray(), h_ref.toarray(), atol=1e-12)

    # End-to-end complex CAP basis construction.
    ref_basis = build_basis(
        op, ref_prob, DenseGeneralEigenSolver(), SmallestModesSelector(1)
    )
    dist_basis = build_basis(
        op,
        dist_prob,
        DenseGeneralEigenSolver(),
        SmallestModesSelector(1),
        redistributor=redist,
    )
    assert dist_basis.n_coarse == ref_basis.n_coarse
    for k in range(op.n_domains):
        xp.testing.assert_allclose(
            dist_basis.eigenvalues[k], ref_basis.eigenvalues[k], atol=1e-11
        )


@pytest.mark.mpi
def test_distributed_idle_ranks_empty_domains_and_empty_selection():
    """Handles idle ranks, empty domains, and zero selected modes without deadlock."""
    _configure_block_comm(comm.size)

    # Case 1: 1 domain across multiple ranks -> ranks 1..P-1 are idle.
    h, s, op_single = _chain_problem(n=12, partitions=(1, 1, 1), overlap_hops=0)
    offsets = _row_offsets(12, comm.block.size)
    start, end = int(offsets[comm.block.rank]), int(offsets[comm.block.rank + 1])
    redist = DomainRedistributor(op_single, comm=comm.block, row_offsets=offsets)

    ref = build_basis(
        op_single,
        HamiltonianOverlapProblem(h, s),
        DenseHermitianEigenSolver(),
        SmallestModesSelector(3),
    )
    dist = build_basis(
        op_single,
        HamiltonianOverlapProblem(
            h[start:end, :], s[start:end, :], redistributor=redist
        ),
        DenseHermitianEigenSolver(),
        SmallestModesSelector(3),
        redistributor=redist,
    )
    assert dist.n_coarse == 3
    _assert_basis_columns_match_up_to_phase(
        dist.prolongation, ref.prolongation[start:end, :]
    )

    # Case 2: Empty selection (0 modes globally).
    empty_basis = build_basis(
        op_single,
        HamiltonianOverlapProblem(
            h[start:end, :], s[start:end, :], redistributor=redist
        ),
        DenseHermitianEigenSolver(),
        WindowSelector(100.0, 200.0),
        redistributor=redist,
    )
    assert empty_basis.n_coarse == 0
    assert empty_basis.prolongation.shape == (end - start, 0)

    # Case 3: Empty subdomains (4 partitions, only 2 orbitals).
    coords = xp.asarray([[0.0, 0.0, 0.0], [4.0, 0.0, 0.0]])
    lattice = np.diag([4.0, 1.0, 1.0])
    part = partition_orbitals(coords, lattice, (4, 1, 1))
    op_empty = add_overlap(part, coords, lattice, overlap_distance=0.5)
    h2 = sparse.diags([xp.asarray([2.0, 3.0])], offsets=[0], format="csr")
    offsets2 = _row_offsets(2, comm.block.size)
    s2, e2 = int(offsets2[comm.block.rank]), int(offsets2[comm.block.rank + 1])
    redist2 = DomainRedistributor(op_empty, comm=comm.block, row_offsets=offsets2)

    b_empty = build_basis(
        op_empty,
        HamiltonianOverlapProblem(h2[s2:e2, :], redistributor=redist2),
        DenseHermitianEigenSolver(),
        SmallestModesSelector(2),
        redistributor=redist2,
    )
    assert b_empty.n_coarse == 2
    assert [int(sz) for sz in b_empty.domain_sizes] == [1, 0, 0, 1]


@pytest.mark.mpi
def test_distributed_basis_subcommunicator():
    """Works on a subcommunicator (block_comm_size=2 on >= 4 MPI ranks)."""
    if comm.size < 4:
        pytest.skip("Requires at least 4 MPI ranks to test block_comm_size=2.")

    _configure_block_comm(2)
    h, s, op = _chain_problem(n=20, partitions=(4, 1, 1), overlap_hops=1)
    offsets = _row_offsets(20, comm.block.size)
    start, end = int(offsets[comm.block.rank]), int(offsets[comm.block.rank + 1])

    redist = DomainRedistributor(op, comm=comm.block, row_offsets=offsets)
    ref = build_basis(
        op,
        HamiltonianOverlapProblem(h, s),
        DenseHermitianEigenSolver(),
        SmallestModesSelector(2),
    )
    dist = build_basis(
        op,
        HamiltonianOverlapProblem(
            _distribute_matrix(h, "dcsx", offsets),
            _distribute_matrix(s, "dcsx", offsets),
            redistributor=redist,
        ),
        DenseHermitianEigenSolver(),
        SmallestModesSelector(2),
        redistributor=redist,
    )
    assert dist.n_coarse == ref.n_coarse
    _assert_basis_columns_match_up_to_phase(
        dist.prolongation, ref.prolongation[start:end, :]
    )
