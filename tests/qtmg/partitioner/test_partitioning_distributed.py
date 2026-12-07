# Copyright (c) 2024-2026 ETH Zurich and the authors of the qtmg package.

"""MPI unit tests for distributed graph-based overlap addition and verification."""

import warnings

import numpy as np
import pytest

from qtmg.partitioning.contact import Contact, find_contact_orbitals
from qtmg.partitioning.core_partitioner import partition_orbitals
from qtmg.partitioning.overlap_addition import add_overlap
from qtmg.partitioning.verification import verify_partition
from qttools import sparse, xp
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


def _chain_graph(n: int, periodic: bool = False) -> sparse.csr_matrix:
    """Builds a symmetric nearest-neighbor 1D chain graph."""
    rows = xp.arange(n - 1)
    cols = rows + 1
    if periodic:
        rows = xp.concatenate([rows, xp.asarray([n - 1])])
        cols = xp.concatenate([cols, xp.asarray([0])])
    data = xp.ones(2 * rows.size, dtype=xp.float64)
    return sparse.csr_matrix(
        (data, (xp.concatenate([rows, cols]), xp.concatenate([cols, rows]))),
        shape=(n, n),
    )


def _chain_coords_and_partition(
    n: int, partitions: tuple[int, int, int] = (3, 1, 1), periodic: bool = False
):
    coords = xp.zeros((n, 3), dtype=xp.float64)
    coords[:, 0] = xp.arange(n, dtype=xp.float64)
    lattice = np.diag([float(n), 1.0, 1.0])
    partition = partition_orbitals(
        coords, lattice, partitions, periodic=(periodic, False, False)
    )
    return coords, lattice, partition


def _distribute_graph(graph: sparse.csr_matrix, kind: str):
    start, end = _row_slice(graph.shape[0])
    local_sp = graph[start:end, :]
    if kind == "csr":
        return local_sp
    if kind == "dcsx":
        return DCSX.from_sparray(local_sp, symmetry=None, allocate=True)
    if kind == "dcsx_unallocated":
        return DCSX.from_sparray(local_sp, symmetry=None, allocate=False)
    raise ValueError(f"Unknown kind: {kind}")


def _codes(issues) -> set[str]:
    return {issue.code for issue in issues}


@pytest.mark.parametrize("n", [16, 21])
@pytest.mark.parametrize("periodic", [False, True])
@pytest.mark.parametrize("hops", [0, 1, 2])
@pytest.mark.parametrize("graph_kind", ["csr", "dcsx", "dcsx_unallocated"])
def test_distributed_add_overlap_hops(
    n: int, periodic: bool, hops: int, graph_kind: str
):
    """Distributed hop-based overlap matches serial add_overlap identically."""
    _configure_block_comm(comm.size)
    coords, lattice, partition = _chain_coords_and_partition(
        n, partitions=(3, 1, 1), periodic=periodic
    )
    graph_global = _chain_graph(n, periodic=periodic)
    graph_local = _distribute_graph(graph_global, graph_kind)

    op_ref = add_overlap(
        partition, coords, lattice, overlap_hops=hops, graph=graph_global
    )
    op_dist = add_overlap(
        partition,
        coords,
        lattice,
        overlap_hops=hops,
        graph=graph_local,
        comm=comm.block,
    )

    assert op_dist.n_domains == op_ref.n_domains
    for k in range(op_ref.n_domains):
        xp.testing.assert_array_equal(op_dist.indices[k], op_ref.indices[k])
        xp.testing.assert_allclose(op_dist.distances[k], op_ref.distances[k])
        xp.testing.assert_allclose(op_dist.weights[k], op_ref.weights[k])


def test_distributed_add_overlap_distance_noop():
    """Passing comm with overlap_distance works and matches serial."""
    _configure_block_comm(comm.size)
    coords, lattice, partition = _chain_coords_and_partition(
        19, partitions=(3, 1, 1), periodic=True
    )
    op_ref = add_overlap(partition, coords, lattice, overlap_distance=2.1)
    op_dist = add_overlap(
        partition, coords, lattice, overlap_distance=2.1, comm=comm.block
    )
    for k in range(op_ref.n_domains):
        xp.testing.assert_array_equal(op_dist.indices[k], op_ref.indices[k])
        xp.testing.assert_allclose(op_dist.distances[k], op_ref.distances[k])
        xp.testing.assert_allclose(op_dist.weights[k], op_ref.weights[k])


@pytest.mark.parametrize("n", [16, 21])
@pytest.mark.parametrize("graph_kind", ["csr", "dcsx", "dcsx_unallocated"])
def test_distributed_verify_partition_clean(n: int, graph_kind: str):
    """Clean distributed verification matches serial report and stats."""
    _configure_block_comm(comm.size)
    coords, lattice, partition = _chain_coords_and_partition(
        n, partitions=(2, 1, 1), periodic=False
    )
    graph_global = _chain_graph(n, periodic=False)
    graph_local = _distribute_graph(graph_global, graph_kind)
    op = add_overlap(
        partition, coords, lattice, overlap_hops=1, graph=graph_local, comm=comm.block
    )
    contacts = find_contact_orbitals(
        coords,
        [
            Contact.from_box([-0.5, -0.5, -0.5], [1.5, 0.5, 0.5], name="left"),
            Contact.from_box(
                [float(n - 2) - 0.5, -0.5, -0.5],
                [float(n - 1) + 0.5, 0.5, 0.5],
                name="right",
            ),
        ],
    )

    rep_ref = verify_partition(
        op, coords, lattice, graph=graph_global, contacts=contacts, emit_warnings=False
    )
    rep_dist = verify_partition(
        op,
        coords,
        lattice,
        graph=graph_local,
        contacts=contacts,
        emit_warnings=False,
        comm=comm.block,
    )

    assert rep_dist.ok
    assert rep_dist.warnings == []
    assert rep_dist.stats == rep_ref.stats


def test_distributed_verify_asymmetric_and_explicit_zeros():
    """Asymmetric distributed graphs warn (rank 0 only); explicit zeros do not."""
    _configure_block_comm(comm.size)
    n = 15
    coords, lattice, partition = _chain_coords_and_partition(
        n, partitions=(2, 1, 1), periodic=False
    )
    graph_global = _chain_graph(n, periodic=False)
    op = add_overlap(partition, coords, lattice, overlap_hops=1, graph=graph_global)

    # Explicit zero off-diagonal entry must not warn.
    coo = graph_global.tocoo()
    with_zero = sparse.csr_matrix(
        (
            xp.concatenate([coo.data, xp.asarray([0.0])]),
            (
                xp.concatenate([coo.row, xp.asarray([0])]),
                xp.concatenate([coo.col, xp.asarray([n - 1])]),
            ),
        ),
        shape=(n, n),
    )
    rep_zero = verify_partition(
        op,
        coords,
        lattice,
        graph=_distribute_graph(with_zero, "csr"),
        emit_warnings=False,
        comm=comm.block,
    )
    assert "graph-asymmetric" not in _codes(rep_zero.warnings)

    # Directed non-zero edge (0 -> n-1) must warn; warnings.warn only on rank 0.
    asym_edge = sparse.csr_matrix(
        (xp.asarray([1.0]), (xp.asarray([0]), xp.asarray([n - 1]))), shape=(n, n)
    )
    asym_global = (graph_global + asym_edge).tocsr()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        rep_asym = verify_partition(
            op,
            coords,
            lattice,
            graph=_distribute_graph(asym_global, "dcsx"),
            emit_warnings=True,
            comm=comm.block,
        )

    assert "graph-asymmetric" in _codes(rep_asym.warnings)
    if comm.block.rank == 0:
        assert len(caught) > 0
    else:
        assert len(caught) == 0


def test_distributed_verify_periodicity_and_dropped_couplings():
    """Periodicity, non-adjacent coupling, and dropped coupling checks match serial."""
    _configure_block_comm(comm.size)
    n = 17
    coords, lattice, partition = _chain_coords_and_partition(
        n, partitions=(4, 1, 1), periodic=False
    )
    open_graph = _chain_graph(n, periodic=False)
    per_graph = _chain_graph(n, periodic=True)

    # 1. periodic-missing
    op_np = add_overlap(partition, coords, lattice, overlap_hops=1, graph=per_graph)
    rep_miss = verify_partition(
        op_np,
        coords,
        lattice,
        graph=_distribute_graph(per_graph, "dcsx"),
        emit_warnings=False,
        comm=comm.block,
    )
    assert "periodic-missing" in _codes(rep_miss.warnings)

    # 2. periodic-no-coupling
    _, _, part_per = _chain_coords_and_partition(n, partitions=(4, 1, 1), periodic=True)
    op_per = add_overlap(part_per, coords, lattice, overlap_hops=1, graph=open_graph)
    rep_no = verify_partition(
        op_per,
        coords,
        lattice,
        graph=_distribute_graph(open_graph, "csr"),
        emit_warnings=False,
        comm=comm.block,
    )
    assert "periodic-no-coupling" in _codes(rep_no.warnings)

    # 3. non-adjacent-coupling and dropped-couplings
    long_edge = sparse.csr_matrix(
        (xp.asarray([1.0, 1.0]), (xp.asarray([0, 9]), xp.asarray([9, 0]))),
        shape=(n, n),
    )
    long_graph = (open_graph + long_edge).tocsr()
    op_short = add_overlap(partition, coords, lattice, overlap_hops=1, graph=open_graph)

    rep_ref = verify_partition(
        op_short, coords, lattice, graph=long_graph, emit_warnings=False
    )
    rep_dist = verify_partition(
        op_short,
        coords,
        lattice,
        graph=_distribute_graph(long_graph, "dcsx"),
        emit_warnings=False,
        comm=comm.block,
    )
    assert "non-adjacent-coupling" in _codes(rep_dist.warnings)
    assert "dropped-couplings" in _codes(rep_dist.warnings)
    assert rep_dist.stats["neighbors"] == rep_ref.stats["neighbors"]
    assert rep_dist.stats["dropped_couplings"] == rep_ref.stats["dropped_couplings"]
    assert rep_dist.stats["dropped_reach"] == pytest.approx(
        rep_ref.stats["dropped_reach"]
    )


def test_distributed_subcommunicator():
    """Distributed add_overlap and verify_partition work on proper subcommunicators."""
    if comm.size < 4 or comm.size % 2 != 0:
        pytest.skip("Requires an even number of ranks >= 4.")

    _configure_block_comm(2)
    n = 15
    coords, lattice, partition = _chain_coords_and_partition(
        n, partitions=(3, 1, 1), periodic=True
    )
    graph_global = _chain_graph(n, periodic=True)
    graph_local = _distribute_graph(graph_global, "dcsx")

    op_ref = add_overlap(partition, coords, lattice, overlap_hops=2, graph=graph_global)
    op_dist = add_overlap(
        partition, coords, lattice, overlap_hops=2, graph=graph_local, comm=comm.block
    )
    for k in range(op_ref.n_domains):
        xp.testing.assert_array_equal(op_dist.indices[k], op_ref.indices[k])

    rep = verify_partition(
        op_dist,
        coords,
        lattice,
        graph=graph_local,
        emit_warnings=False,
        comm=comm.block,
    )
    assert rep.ok
    assert rep.warnings == []


def test_distributed_invalid_arguments():
    """Symmetric DCSX or mismatched distributed graph shapes raise ValueError."""
    _configure_block_comm(comm.size)
    n = 16
    start, end = _row_slice(n)
    coords, lattice, partition = _chain_coords_and_partition(n, partitions=(2, 1, 1))
    graph_global = _chain_graph(n)
    op = add_overlap(partition, coords, lattice, overlap_hops=1, graph=graph_global)

    sym_dcsx = DCSX.from_sparray(
        sparse.triu(graph_global, format="csr")[start:end, :], symmetry="hermitian"
    )
    with pytest.raises(ValueError, match="full matrix"):
        add_overlap(
            partition, coords, lattice, overlap_hops=1, graph=sym_dcsx, comm=comm.block
        )
    with pytest.raises(ValueError, match="full matrix"):
        verify_partition(
            op, coords, lattice, graph=sym_dcsx, emit_warnings=False, comm=comm.block
        )

    bad_graph = graph_global[start:end, : n - 1]
    with pytest.raises(ValueError, match="global shape"):
        add_overlap(
            partition, coords, lattice, overlap_hops=1, graph=bad_graph, comm=comm.block
        )
    with pytest.raises(ValueError, match="global shape"):
        verify_partition(
            op, coords, lattice, graph=bad_graph, emit_warnings=False, comm=comm.block
        )
