# Copyright (c) 2024-2026 ETH Zurich and the authors of the quatrex package.

"""Tests for centered geometric nested dissection."""

import numpy as np
import pytest
import scipy.sparse as sp

from qttools import sparse
from qttools.comm import comm
from qttools.datastructures.dcsx import DCSX
from qttools.utils.mpi_utils import get_section_sizes
from quatrex.device.nested_dissection import (
    atom_graph_from_cutoff,
    atom_graph_from_dcsx,
    atom_graph_from_matrices,
    nested_dissection_orbitals,
)


def _make_grid_atoms(nx: int, ny: int, nz: int) -> np.ndarray:
    """Creates a regular 3D cubic lattice of atoms."""
    xs, ys, zs = np.meshgrid(
        np.arange(nx, dtype=float),
        np.arange(ny, dtype=float),
        np.arange(nz, dtype=float),
        indexing="ij",
    )
    return np.column_stack((xs.ravel(), ys.ravel(), zs.ravel()))


def _collect_subtree_atoms(blocks, idx: int) -> np.ndarray:
    blk = blocks[idx]
    parts = [blk.atoms]
    for child in blk.children:
        parts.append(_collect_subtree_atoms(blocks, child))
    return np.concatenate(parts)


def test_centered_separator_is_balanced_and_valid():
    """Verifies that centered ND produces exact minimal separators and balanced halves."""
    # 1D chain of 40 planes with coupling range 3 planes (cutoff = 3.1).
    coords = _make_grid_atoms(40, 2, 2)
    orbitals_per_atom = np.full(len(coords), 2, dtype=np.int64)
    graph = atom_graph_from_cutoff(coords, cutoff=3.1)

    nd = nested_dissection_orbitals(
        atom_coordinates=coords,
        orbitals_per_atom=orbitals_per_atom,
        max_depth=2,
        graph=graph,
        max_leaf_orbitals=0,
        complete_tree=True,
    )

    # Every separator must cleanly disconnect its left and right subtrees.
    for blk in nd.blocks:
        if blk.kind != "separator":
            continue
        left_atoms = _collect_subtree_atoms(nd.blocks, blk.children[0])
        right_atoms = _collect_subtree_atoms(nd.blocks, blk.children[1])
        assert graph[left_atoms][:, right_atoms].nnz == 0

    # At root split: 40 planes with range 3 -> minimal separator is 3 planes (12 atoms = 24 orbs),
    # leaving 18 and 19 planes (diff <= 1 plane = 8 orbitals), NOT 17 vs 20 (diff = 3 planes).
    root = nd.blocks[-1]
    assert root.kind == "separator"
    assert root.depth == 0
    left_root = _collect_subtree_atoms(nd.blocks, root.children[0])
    right_root = _collect_subtree_atoms(nd.blocks, root.children[1])
    assert len(root.atoms) == 12  # minimal 3-plane separator (3 * 2 * 2)
    assert abs(len(left_root) - len(right_root)) <= 4  # at most 1 plane imbalance


def test_cudss_partition_tree_complete():
    """Verifies bottom-up level-order partition tree matches cuDSS format."""
    coords = _make_grid_atoms(24, 3, 2)
    orbitals_per_atom = np.full(len(coords), 3, dtype=np.int64)
    nlevels = 4  # 8 leaves, 7 separators, 15 nodes total

    nd = nested_dissection_orbitals(
        atom_coordinates=coords,
        orbitals_per_atom=orbitals_per_atom,
        max_depth=nlevels - 1,
        cutoff=1.5,
        max_leaf_orbitals=0,
        complete_tree=True,
    )

    tree = nd.cudss_partition_tree(nlevels)
    assert tree.dtype == np.int32
    assert tree.shape == ((1 << nlevels) - 1,)
    assert int(tree.sum()) == int(orbitals_per_atom.sum())

    # First 2^(nlevels - 1) entries are leaves, last entry is root separator.
    leaf_sizes = [b.orb_stop - b.orb_start for b in nd.leaves]
    assert list(tree[: 1 << (nlevels - 1)]) == leaf_sizes
    assert int(tree[-1]) == nd.blocks[-1].orb_stop - nd.blocks[-1].orb_start


def test_cudss_ordering_leaf_size_and_subleaf_dissection():
    """Verifies leaf-size nlevels inference, subtree collapsing, and non-uniform orbitals."""
    coords = _make_grid_atoms(16, 4, 4)
    rng = np.random.default_rng(42)
    orbitals_per_atom = rng.integers(1, 5, size=len(coords), dtype=np.int64)
    n_orb = int(orbitals_per_atom.sum())
    graph = atom_graph_from_cutoff(coords, cutoff=1.5)

    nd = nested_dissection_orbitals(
        atom_coordinates=coords,
        orbitals_per_atom=orbitals_per_atom,
        max_depth=None,
        graph=graph,
        max_leaf_orbitals=32,
        complete_depth=1,
    )

    # Verify vectorized orbital_perm is a valid bijection and preserves atom grouping.
    assert np.array_equal(np.sort(nd.orbital_perm), np.arange(n_orb))
    assert np.array_equal(nd.orbital_inv[nd.orbital_perm], np.arange(n_orb))

    # Infer nlevels for a target cuDSS leaf size larger than internal max_leaf_orbitals.
    target_leaf = 128
    nlevels = nd.cudss_nlevels_for_leaf_size(target_leaf, min_nlevels=2)
    perm, tree = nd.cudss_ordering(nlevels)

    assert perm.dtype == np.int32
    assert tree.dtype == np.int32
    assert len(perm) == n_orb
    assert len(tree) == (1 << nlevels) - 1
    assert int(tree.sum()) == n_orb
    assert np.array_equal(np.sort(perm), np.arange(n_orb, dtype=np.int32))

    # Every cuDSS leaf must be <= target_leaf and disconnected from all other leaves.
    n_leaves = 1 << (nlevels - 1)
    leaf_sizes = tree[:n_leaves]
    assert int(leaf_sizes.max()) <= target_leaf

    orb_to_atom = np.repeat(np.arange(len(coords), dtype=np.int64), orbitals_per_atom)
    offsets = np.cumsum(np.concatenate(([0], leaf_sizes)))
    leaf_atoms = [
        np.unique(orb_to_atom[perm[offsets[i] : offsets[i + 1]]])
        for i in range(n_leaves)
    ]
    for i in range(n_leaves):
        for j in range(i + 1, n_leaves):
            if len(leaf_atoms[i]) > 0 and len(leaf_atoms[j]) > 0:
                assert graph[leaf_atoms[i]][:, leaf_atoms[j]].nnz == 0

    # Padding when min_nlevels exceeds natural tree depth should still produce a valid tree.
    padded_nlevels = max(b.depth for b in nd.blocks) + 3
    p_perm, p_tree = nd.cudss_ordering(padded_nlevels)
    assert len(p_tree) == (1 << padded_nlevels) - 1
    assert int(p_tree.sum()) == n_orb
    assert np.array_equal(np.sort(p_perm), np.arange(n_orb, dtype=np.int32))


def _build_orbital_matrix(
    coords: np.ndarray, orbs_per_atom: np.ndarray
) -> sp.csr_matrix:
    """Builds a symmetric upper-triangular orbital sparse matrix from atom cutoff."""
    atom_g = atom_graph_from_cutoff(coords, cutoff=1.5)
    atom_g = sp.triu(atom_g, format="coo")
    orb_starts = np.concatenate(([0], np.cumsum(orbs_per_atom)[:-1]))
    rows, cols = [], []
    for a, b in zip(atom_g.row, atom_g.col):
        ra = np.arange(orb_starts[a], orb_starts[a] + orbs_per_atom[a])
        cb = np.arange(orb_starts[b], orb_starts[b] + orbs_per_atom[b])
        rr, cc = np.meshgrid(ra, cb, indexing="ij")
        rows.append(rr.ravel())
        cols.append(cc.ravel())
    n_orb = int(orbs_per_atom.sum())
    r = np.concatenate(rows)
    c = np.concatenate(cols)
    return sp.csr_matrix((np.ones(len(r)), (r, c)), shape=(n_orb, n_orb))


def test_atom_graph_from_dcsx_serial():
    """Verifies atom_graph_from_dcsx matches atom_graph_from_matrices on 1 rank."""
    comm.configure(block_comm_size=comm.size, override=True)
    if comm.block.size != 1:
        pytest.skip("Serial test requires 1 rank.")

    coords = _make_grid_atoms(8, 3, 2)
    orbs_per_atom = np.full(len(coords), 2, dtype=np.int64)
    orb_mat = _build_orbital_matrix(coords, orbs_per_atom)

    ref_graph = atom_graph_from_matrices([orb_mat], orbs_per_atom)
    dcsx = DCSX.from_sparray(sparse.csr_matrix(orb_mat), symmetry="upper-triangular")
    got_graph = atom_graph_from_dcsx([dcsx], orbs_per_atom)

    assert (ref_graph != got_graph).nnz == 0


@pytest.mark.mpi(min_size=2)
def test_atom_graph_from_dcsx_mpi():
    """Verifies distributed atom_graph_from_dcsx matches serial reference across ranks."""
    comm.configure(block_comm_size=comm.size, override=True)

    coords = _make_grid_atoms(12, 3, 2)
    orbs_per_atom = np.full(len(coords), 2, dtype=np.int64)
    orb_mat = _build_orbital_matrix(coords, orbs_per_atom)
    ref_graph = atom_graph_from_matrices([orb_mat], orbs_per_atom)

    section_sizes, _ = get_section_sizes(orb_mat.shape[0], comm.block.size)
    offsets = np.cumsum([0] + section_sizes)
    r0, r1 = int(offsets[comm.block.rank]), int(offsets[comm.block.rank + 1])

    local_sp = sparse.csr_matrix(orb_mat[r0:r1, :])
    dcsx = DCSX.from_sparray(local_sp, symmetry="upper-triangular")
    got_graph = atom_graph_from_dcsx([dcsx], orbs_per_atom)

    assert (ref_graph != got_graph).nnz == 0
