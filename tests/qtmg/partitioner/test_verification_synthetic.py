# Copyright (c) 2024-2026 ETH Zurich and the authors of the qtmg package.

"""Synthetic unit tests for the partition verification step."""

import warnings
from dataclasses import replace

import numpy as np
import pytest

from qtmg.partitioning.contact import Contact, find_contact_orbitals
from qtmg.partitioning.core_partitioner import partition_orbitals
from qtmg.partitioning.overlap_addition import add_overlap
from qtmg.partitioning.verification import PartitionError, verify_partition
from qttools import sparse, xp


def _chain_setup(
    n: int = 8,
    partitions: tuple[int, int, int] = (2, 1, 1),
    periodic: bool = False,
    overlap_hops: int = 1,
):
    """1D chain of `n` orbitals at x = 0..n-1 with nearest-neighbor graph."""
    coords = xp.zeros((n, 3), dtype=float)
    coords[:, 0] = xp.arange(n, dtype=float)
    lattice = np.diag([float(n), 1.0, 1.0])
    partition = partition_orbitals(
        coords, lattice, partitions, periodic=(periodic, False, False)
    )

    rows = xp.arange(n - 1)
    cols = rows + 1
    if periodic:
        rows = xp.concatenate([rows, xp.asarray([n - 1])])
        cols = xp.concatenate([cols, xp.asarray([0])])
    data = xp.ones(2 * rows.size, dtype=float)
    graph = sparse.csr_matrix(
        (data, (xp.concatenate([rows, cols]), xp.concatenate([cols, rows]))),
        shape=(n, n),
    )
    op = add_overlap(partition, coords, lattice, overlap_hops=overlap_hops, graph=graph)
    return coords, lattice, partition, graph, op


def _make_csr(shape, rows, cols, data):
    return sparse.csr_matrix(
        (xp.asarray(data, dtype=float), (xp.asarray(rows), xp.asarray(cols))),
        shape=shape,
    )


def _codes(issues) -> set[str]:
    return {issue.code for issue in issues}


def test_clean_partition_passes():
    """Valid partition, overlap, graph, and contacts pass with no issues."""
    coords, lattice, _, graph, op = _chain_setup(n=8, partitions=(2, 1, 1))
    contacts = find_contact_orbitals(
        coords,
        [
            Contact.from_box([-0.5, -0.5, -0.5], [1.5, 0.5, 0.5], name="left"),
            Contact.from_box([5.5, -0.5, -0.5], [7.5, 0.5, 0.5], name="right"),
        ],
    )

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        report = verify_partition(op, coords, lattice, graph=graph, contacts=contacts)

    assert caught == []
    assert report.ok
    assert report.errors == []
    assert report.warnings == []
    assert report.stats["n_core"] == [4, 4]
    assert report.stats["imbalance"] == 1.0
    assert report.stats["n_overlap"] == [1, 1]
    assert report.stats["neighbors"] == {0: [1], 1: [0]}
    assert report.stats["dropped_couplings"] == [0, 0]
    assert report.stats["dropped_reach"] == 0.0
    assert [c["name"] for c in report.stats["contacts"]] == ["left", "right"]
    assert [c["owners"] for c in report.stats["contacts"]] == [[0], [1]]

    summary = report.summary()
    assert "0 error(s), 0 warning(s)" in summary
    assert "core orbitals per domain" in summary
    assert "overlap reach per domain" in summary


def test_invalid_input_shapes():
    """Mismatched coordinate or graph shapes raise ValueError."""
    coords, lattice, _, graph, op = _chain_setup(n=4)

    with pytest.raises(ValueError, match="orbital_coordinates"):
        verify_partition(op, coords[:, :2], lattice)
    with pytest.raises(ValueError, match="graph"):
        verify_partition(op, coords, lattice, graph=graph[:3, :3])


def test_raise_on_error_and_emit_warnings():
    """`raise_on_error` and `emit_warnings` control exceptions and warnings."""
    coords, lattice, partition, _, op = _chain_setup(n=4)
    bad_core = replace(
        partition,
        core_indices=[partition.core_indices[0], xp.asarray([], dtype=xp.int64)],
    )
    bad_op = replace(op, core=bad_core)

    with pytest.raises(PartitionError, match="core-coverage"):
        verify_partition(bad_op, coords, lattice, raise_on_error=True)

    report = verify_partition(bad_op, coords, lattice, raise_on_error=False)
    assert not report.ok
    assert "core-coverage" in _codes(report.errors)
    # Overlap checks are skipped when core checks fail.
    assert "n_overlap" not in report.stats

    # Trigger a warning (load-imbalance) and check emit_warnings True vs False.
    imbalanced_coords = xp.asarray(
        [[0.0, 0.0, 0.0], [0.2, 0.0, 0.0], [0.4, 0.0, 0.0], [3.5, 0.0, 0.0]]
    )
    imb_part = partition_orbitals(
        imbalanced_coords, np.diag([4.0, 1.0, 1.0]), (2, 1, 1)
    )
    imb_op = add_overlap(
        imb_part, imbalanced_coords, np.diag([4.0, 1.0, 1.0]), overlap_distance=0.5
    )

    with pytest.warns(UserWarning, match=r"\[load-imbalance\]"):
        verify_partition(
            imb_op,
            imbalanced_coords,
            np.diag([4.0, 1.0, 1.0]),
            max_imbalance=1.1,
            emit_warnings=True,
        )

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        rep_quiet = verify_partition(
            imb_op,
            imbalanced_coords,
            np.diag([4.0, 1.0, 1.0]),
            max_imbalance=1.1,
            emit_warnings=False,
        )
    assert caught == []
    assert "load-imbalance" in _codes(rep_quiet.warnings)


def test_core_coverage_and_owner_errors():
    """Detect missing/duplicate core orbitals and owner mismatches."""
    coords, lattice, partition, _, op = _chain_setup(n=4)

    # Duplicate orbital in core_indices -> core-coverage.
    dup_core = replace(
        partition,
        core_indices=[xp.asarray([0, 1, 1]), xp.asarray([2, 3])],
    )
    rep_dup = verify_partition(
        replace(op, core=dup_core), coords, lattice, raise_on_error=False
    )
    assert "core-coverage" in _codes(rep_dup.errors)

    # Owner disagrees with core_indices -> core-owner.
    bad_owner = partition.owner.copy()
    bad_owner[0] = 1
    owner_core = replace(partition, owner=bad_owner)
    rep_owner = verify_partition(
        replace(op, core=owner_core), coords, lattice, raise_on_error=False
    )
    assert "core-owner" in _codes(rep_owner.errors)


def test_empty_domain_and_load_imbalance_warnings():
    """Empty domains and high imbalance emit warnings without failing."""
    coords = xp.asarray([[0.0, 0.0, 0.0], [4.0, 0.0, 0.0]])
    lattice = np.diag([4.0, 1.0, 1.0])
    partition = partition_orbitals(coords, lattice, (4, 1, 1))
    op = add_overlap(partition, coords, lattice, overlap_distance=0.5)
    graph = _make_csr((2, 2), [0, 1], [1, 0], [1.0, 1.0])

    report = verify_partition(
        op, coords, lattice, graph=graph, max_imbalance=1.5, emit_warnings=False
    )
    assert report.ok
    assert "empty-domain" in _codes(report.warnings)
    assert "load-imbalance" in _codes(report.warnings)
    assert report.stats["n_core"] == [1, 0, 0, 1]


def test_overlap_errors():
    """Each overlap invariant violation produces its specific error code."""
    coords, lattice, _, _, op = _chain_setup(n=6)

    # 1. core orbitals not first -> overlap-core-prefix
    bad_prefix = replace(op, indices=[op.indices[0][::-1], op.indices[1]])
    rep = verify_partition(bad_prefix, coords, lattice, raise_on_error=False)
    assert "overlap-core-prefix" in _codes(rep.errors)

    # 2. duplicate orbital in extended set -> overlap-duplicates
    ext0 = xp.concatenate([op.indices[0], op.indices[0][-1:]])
    d0 = xp.concatenate([op.distances[0], op.distances[0][-1:]])
    w0 = xp.concatenate([op.weights[0], op.weights[0][-1:]])
    bad_dup = replace(
        op,
        indices=[ext0, op.indices[1]],
        distances=[d0, op.distances[1]],
        weights=[w0, op.weights[1]],
    )
    rep = verify_partition(bad_dup, coords, lattice, raise_on_error=False)
    assert "overlap-duplicates" in _codes(rep.errors)

    # 3. mismatched distance/weight shape -> overlap-shape
    bad_shape = replace(op, distances=[op.distances[0][:-1], op.distances[1]])
    rep = verify_partition(bad_shape, coords, lattice, raise_on_error=False)
    assert "overlap-shape" in _codes(rep.errors)

    # 4. non-zero core distance / negative distance -> overlap-distance
    d_bad = op.distances[0].copy()
    d_bad[0] = 0.5
    rep = verify_partition(
        replace(op, distances=[d_bad, op.distances[1]]),
        coords,
        lattice,
        raise_on_error=False,
    )
    assert "overlap-distance" in _codes(rep.errors)

    # 5. weights outside [0, 1] -> weights-range
    w_range = op.weights[0].copy()
    w_range[-1] = 1.5
    rep = verify_partition(
        replace(op, weights=[w_range, op.weights[1]]),
        coords,
        lattice,
        raise_on_error=False,
    )
    assert "weights-range" in _codes(rep.errors)

    # 6. core orbital with non-positive weight -> weights-core
    w_core = op.weights[0].copy()
    w_core[0] = 0.0
    rep = verify_partition(
        replace(op, weights=[w_core, op.weights[1]]),
        coords,
        lattice,
        raise_on_error=False,
    )
    assert "weights-core" in _codes(rep.errors)

    # 7. overlap_distance exceeded -> overlap-exceeded
    dist_op = add_overlap(op.core, coords, lattice, overlap_distance=1.0)
    rep = verify_partition(
        replace(dist_op, overlap_distance=0.5),
        coords,
        lattice,
        raise_on_error=False,
    )
    assert "overlap-exceeded" in _codes(rep.errors)

    # 8. partition of unity violated -> weights-sum
    w_sum = op.weights[0].copy()
    w_sum[0] = 0.5
    rep = verify_partition(
        replace(op, weights=[w_sum, op.weights[1]]),
        coords,
        lattice,
        raise_on_error=False,
    )
    assert "weights-sum" in _codes(rep.errors)


def test_graph_asymmetric_and_explicit_zeros():
    """Asymmetric graphs warn, while explicit zeros are ignored."""
    coords, lattice, _, graph, op = _chain_setup(n=6)

    # Add an explicit zero off-diagonal entry: must not trigger graph-asymmetric.
    coo = graph.tocoo()
    with_zero = _make_csr(
        graph.shape,
        xp.concatenate([coo.row, xp.asarray([0])]),
        xp.concatenate([coo.col, xp.asarray([5])]),
        xp.concatenate([coo.data, xp.asarray([0.0])]),
    )
    rep_zero = verify_partition(
        op, coords, lattice, graph=with_zero, emit_warnings=False
    )
    assert "graph-asymmetric" not in _codes(rep_zero.warnings)

    # Add a directed non-zero edge (0 -> 4, no 4 -> 0): must warn.
    asym = graph + _make_csr(graph.shape, [0], [4], [1.0])
    rep_asym = verify_partition(op, coords, lattice, graph=asym, emit_warnings=False)
    assert "graph-asymmetric" in _codes(rep_asym.warnings)


def test_graph_periodicity_warnings():
    """Detect missing periodic coupling and missing periodic flag."""
    # 1. periodic=True, but graph has no boundary-crossing edge -> periodic-no-coupling.
    coords, lattice, partition, _, _ = _chain_setup(n=6, periodic=True)
    _, _, _, open_graph, _ = _chain_setup(n=6, periodic=False)
    op = add_overlap(partition, coords, lattice, overlap_hops=1, graph=open_graph)
    rep_no = verify_partition(
        op, coords, lattice, graph=open_graph, emit_warnings=False
    )
    assert "periodic-no-coupling" in _codes(rep_no.warnings)

    # 2. periodic=False, but graph couples 0 <-> 5 (> half cell) -> periodic-missing.
    coords_np, lattice_np, part_np, per_graph, _ = _chain_setup(n=6, periodic=False)
    _, _, _, per_graph, _ = _chain_setup(n=6, periodic=True)
    op_np = add_overlap(part_np, coords_np, lattice_np, overlap_hops=1, graph=per_graph)
    rep_miss = verify_partition(
        op_np, coords_np, lattice_np, graph=per_graph, emit_warnings=False
    )
    assert "periodic-missing" in _codes(rep_miss.warnings)

    # 3. Unpartitioned axis (partitions[axis] == 1): no periodic warning even with > 0.5 jump.
    _, lattice_1d, part_1d, _, _ = _chain_setup(
        n=6, partitions=(1, 1, 1), periodic=False
    )
    op_1d = add_overlap(part_1d, coords_np, lattice_1d, overlap_hops=1, graph=per_graph)
    rep_1d = verify_partition(
        op_1d, coords_np, lattice_1d, graph=per_graph, emit_warnings=False
    )
    assert "periodic-missing" not in _codes(rep_1d.warnings)


def test_graph_non_adjacent_and_dropped_couplings():
    """Detect non-adjacent domain couplings and couplings leaving the overlap."""
    coords, lattice, partition, graph, op = _chain_setup(
        n=8, partitions=(4, 1, 1), periodic=False, overlap_hops=1
    )
    # Add a symmetric long-range edge between domain 0 (orbital 0) and domain 2 (orbital 4).
    long_graph = graph + _make_csr(graph.shape, [0, 4], [4, 0], [1.0, 1.0])

    # Keep `op` built with the original nearest-neighbor graph so (0, 4) leaves the overlap.
    rep = verify_partition(op, coords, lattice, graph=long_graph, emit_warnings=False)
    assert "non-adjacent-coupling" in _codes(rep.warnings)
    assert "dropped-couplings" in _codes(rep.warnings)
    assert rep.stats["dropped_couplings"] == [1, 0, 1, 0]
    assert rep.stats["dropped_reach"] > 0.0
    assert 2 in rep.stats["neighbors"][0]

    # With zero overlap, dropped_couplings is recorded but no warning is emitted.
    zero_op = add_overlap(partition, coords, lattice, overlap_hops=0, graph=long_graph)
    rep_zero = verify_partition(
        zero_op, coords, lattice, graph=long_graph, emit_warnings=False
    )
    assert "dropped-couplings" not in _codes(rep_zero.warnings)
    assert sum(rep_zero.stats["dropped_couplings"]) > 0


def test_contact_warnings():
    """Detect empty, split, overlapping, and foreign-overlap contacts."""
    coords, lattice, _, graph, op = _chain_setup(
        n=8, partitions=(2, 1, 1), overlap_hops=1
    )
    # Core 0 = [0, 1, 2, 3], Overlap 0 = [4]
    # Core 1 = [4, 5, 6, 7], Overlap 1 = [3]

    # 1. Empty contact + split contact (spans x in [2.5, 5.5] -> domains 0 and 1).
    contacts_1 = find_contact_orbitals(
        coords,
        [
            Contact.from_box([10.0, -0.5, -0.5], [11.0, 0.5, 0.5], name="empty"),
            Contact.from_box([2.5, -0.5, -0.5], [5.5, 0.5, 0.5], name="split"),
        ],
    )
    rep_1 = verify_partition(
        op, coords, lattice, graph=graph, contacts=contacts_1, emit_warnings=False
    )
    assert "contact-empty" in _codes(rep_1.warnings)
    assert "contact-split" in _codes(rep_1.warnings)

    # 2. Overlapping contacts + foreign overlap:
    # Use 2-hop overlap so domain 0's overlap reaches orbital 5 (x=5.0, distance 1.0 from cell 0 [0, 4]).
    op_2hop = add_overlap(op.core, coords, lattice, overlap_hops=2, graph=graph)
    # Left contact at [0, 1] (owned only by 0; overlap of 1 is [2, 3], no foreign overlap).
    # Right contact at [4.5, 6.5] -> orbitals [5, 6] (owned only by 1, but orbital 5 is
    # in domain 0's 2-hop overlap -> contact-foreign-overlap with clearance 1.0!).
    # Extra contact at [5.5, 6.5] -> orbital [6] (shares orbital 6 with right -> contact-overlap).
    contacts_2 = find_contact_orbitals(
        coords,
        [
            Contact.from_box([-0.5, -0.5, -0.5], [1.5, 0.5, 0.5], name="left"),
            Contact.from_box([4.5, -0.5, -0.5], [6.5, 0.5, 0.5], name="right"),
            Contact.from_box([5.5, -0.5, -0.5], [6.5, 0.5, 0.5], name="extra"),
        ],
    )
    rep_2 = verify_partition(
        op_2hop, coords, lattice, graph=graph, contacts=contacts_2, emit_warnings=False
    )
    assert "contact-overlap" in _codes(rep_2.warnings)
    assert "contact-foreign-overlap" in _codes(rep_2.warnings)
    assert rep_2.stats["contacts"][1]["clearance"] == pytest.approx(1.0)
