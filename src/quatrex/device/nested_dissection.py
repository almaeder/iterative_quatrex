# Copyright (c) 2024-2026 ETH Zurich and the authors of the quatrex package.

"""Geometric nested dissection ordering for sparse device matrices."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import scipy.sparse as sp
from scipy.sparse.csgraph import reverse_cuthill_mckee
from scipy.spatial import cKDTree

from qttools import NDArray, xp
from qttools.comm import comm
from qttools.datastructures.dcsx import DCSX
from qttools.utils.gpu_utils import get_host


@dataclass
class Block:
    """A leaf or separator node in the nested dissection binary tree."""

    # "leaf" or "separator"
    kind: str
    # depth of the tree node that created it (0 = root separator)
    depth: int
    # original atom indices (in new order)
    atoms: np.ndarray
    # orbital range in the NEW ordering
    orb_start: int = 0
    orb_stop: int = 0
    children: list[int] = field(default_factory=list)
    parent: int = -1


@dataclass
class NDResult:
    """Result of a geometric nested dissection ordering."""

    # new atom position i <- old atom atom_perm[i]
    atom_perm: np.ndarray
    # new orbital position i <- old orbital orbital_perm[i]
    orbital_perm: np.ndarray
    # old orbital j -> new position orbital_inv[j]
    orbital_inv: np.ndarray
    # post-order: leaves and separators as they appear
    blocks: list[Block]

    @property
    def leaves(self) -> list[Block]:
        """Returns all leaf blocks in post-order."""
        return [b for b in self.blocks if b.kind == "leaf"]

    @property
    def separators(self) -> list[Block]:
        """Returns all separator blocks in post-order."""
        return [b for b in self.blocks if b.kind == "separator"]

    @property
    def n_leaves(self) -> int:
        """Returns the number of leaf blocks."""
        return len(self.leaves)

    def _subtree_orb_ranges(self) -> list[tuple[int, int]]:
        """Returns ``(start, stop)`` orbital ranges covering each block's subtree."""
        ranges: list[tuple[int, int]] = [(0, 0)] * len(self.blocks)
        for i, blk in enumerate(self.blocks):
            start = blk.orb_start
            for child in blk.children:
                c_start, _ = ranges[child]
                if c_start < start:
                    start = c_start
            ranges[i] = (start, blk.orb_stop)
        return ranges

    def cudss_nlevels_for_leaf_size(
        self,
        max_leaf_orbitals: int,
        min_nlevels: int = 2,
    ) -> int:
        """Infers the cuDSS ``nlevels`` needed to keep leaves within ``max_leaf_orbitals``.

        Finds the smallest ``nlevels >= min_nlevels`` such that every
        splittable subtree rooted at depth ``nlevels - 1`` contains at
        most ``max_leaf_orbitals`` orbitals.

        Parameters
        ----------
        max_leaf_orbitals : int
            Target maximum number of orbitals per cuDSS partition-tree leaf.
        min_nlevels : int, optional
            Minimum number of levels to return (e.g., to ensure at least
            one leaf per MPI rank in cuDSS MGMN mode). Default is ``2``.

        Returns
        -------
        int
            Number of levels ``nlevels`` to pass to :meth:`cudss_ordering`.

        """
        if max_leaf_orbitals < 1:
            raise ValueError(
                f"max_leaf_orbitals must be >= 1, got {max_leaf_orbitals}."
            )
        if min_nlevels < 1:
            raise ValueError(f"min_nlevels must be >= 1, got {min_nlevels}.")
        if not self.blocks:
            return min_nlevels

        ranges = self._subtree_orb_ranges()
        needed = min_nlevels
        for i, blk in enumerate(self.blocks):
            if blk.children and (ranges[i][1] - ranges[i][0]) > max_leaf_orbitals:
                needed = max(needed, blk.depth + 2)
        return needed

    def cudss_ordering(self, nlevels: int) -> tuple[np.ndarray, np.ndarray]:
        """Returns ``(user_perm, user_nd_partition_tree)`` for cuDSS.

        cuDSS expects both ``CUDSS_DATA_USER_PERM`` and
        ``CUDSS_DATA_USER_ND_PARTITION_TREE`` in bottom-up level order:
        all ``2**(nlevels - 1)`` leaves first (left to right), followed
        by separator blocks level by level up to the root separator at
        the end.

        If the dissection tree continues deeper than ``nlevels - 1``,
        each subtree rooted at depth ``nlevels - 1`` is collapsed into a
        single cuDSS leaf while preserving its internal nested-dissection
        orbital ordering. Branches that terminate above ``nlevels - 1``
        are padded with empty separators and empty right subtrees so the
        returned partition tree is always complete of length
        ``2**nlevels - 1``.

        Parameters
        ----------
        nlevels : int
            Number of levels in the complete binary tree.

        Returns
        -------
        tuple[np.ndarray, np.ndarray]
            ``(user_perm, user_nd_partition_tree)`` as contiguous 1D
            ``int32`` arrays of lengths ``num_orbitals`` and
            ``2**nlevels - 1`` respectively.

        """
        if nlevels < 1:
            raise ValueError(f"nlevels must be >= 1, got {nlevels}.")

        if not self.blocks:
            return (
                np.empty(0, dtype=np.int32),
                np.zeros((1 << nlevels) - 1, dtype=np.int32),
            )

        ranges = self._subtree_orb_ranges()
        target_depth = nlevels - 1
        levels: list[list[tuple[int, int]]] = [[] for _ in range(nlevels)]

        def _fill(blk_idx: int | None, depth: int) -> None:
            if blk_idx is None:
                levels[depth].append((0, 0))
                if depth < target_depth:
                    _fill(None, depth + 1)
                    _fill(None, depth + 1)
                return

            blk = self.blocks[blk_idx]
            if depth == target_depth:
                levels[depth].append(ranges[blk_idx])
                return

            if blk.children:
                levels[depth].append((blk.orb_start, blk.orb_stop))
                _fill(blk.children[0], depth + 1)
                _fill(blk.children[1], depth + 1)
            else:
                levels[depth].append((0, 0))
                _fill(blk_idx, depth + 1)
                _fill(None, depth + 1)

        _fill(len(self.blocks) - 1, 0)

        perm_parts: list[np.ndarray] = []
        tree_sizes: list[int] = []
        for depth in range(target_depth, -1, -1):
            for start, stop in levels[depth]:
                if stop > start:
                    perm_parts.append(self.orbital_perm[start:stop])
                tree_sizes.append(int(stop - start))

        perm = (
            np.concatenate(perm_parts).astype(np.int32, copy=False)
            if perm_parts
            else np.empty(0, dtype=np.int32)
        )
        tree = np.asarray(tree_sizes, dtype=np.int32)
        if int(tree.sum()) != len(self.orbital_perm):
            raise ValueError(
                f"Partition tree sizes sum to {int(tree.sum())}, expected "
                f"{len(self.orbital_perm)}."
            )
        return perm, tree

    def cudss_partition_tree(self, nlevels: int) -> np.ndarray:
        """Returns the cuDSS ``CUDSS_DATA_USER_ND_PARTITION_TREE`` array."""
        _, tree = self.cudss_ordering(nlevels)
        return tree


def atom_graph_from_matrices(
    matrices: list,
    orbitals_per_atom: NDArray,
) -> sp.csr_matrix:
    """Builds the atom-level graph from the union of sparse matrix patterns.

    Parameters
    ----------
    matrices : list of array-like
        Orbital-level sparse matrices in the original ordering.
    orbitals_per_atom : NDArray
        Number of orbitals per atom (length ``num_atoms``).

    Returns
    -------
    sp.csr_matrix
        Symmetric binary CSR adjacency matrix of shape
        ``(num_atoms, num_atoms)`` with zero diagonal.

    """
    orbitals_per_atom = np.asarray(get_host(orbitals_per_atom), dtype=np.int64)
    num_atoms, num_orbitals = len(orbitals_per_atom), int(orbitals_per_atom.sum())
    p_mat = sp.csr_matrix(
        (
            np.ones(num_orbitals, dtype=np.float64),
            (
                np.arange(num_orbitals),
                np.repeat(np.arange(num_atoms), orbitals_per_atom),
            ),
        ),
        shape=(num_orbitals, num_atoms),
    )
    union_mat = None
    for mat in matrices:
        csr = sp.csr_matrix(mat.get() if hasattr(mat, "get") else mat)
        csr.eliminate_zeros()
        pat = csr.copy()
        pat.data = np.ones(len(pat.data), dtype=np.float64)
        union_mat = pat if union_mat is None else union_mat + pat
    graph = (p_mat.T @ union_mat @ p_mat).tocsr()
    graph = graph + graph.T
    graph.setdiag(0)
    graph.eliminate_zeros()
    graph.data[:] = 1.0
    return graph


def atom_graph_from_dcsx(
    matrices: list[DCSX],
    orbitals_per_atom: NDArray,
) -> sp.csr_matrix:
    """Builds the global atom-level graph directly from distributed ``DCSX`` matrices.

    Maps each rank's local orbital edges to atom edges, deduplicates
    locally on the active backend (reducing edge count by roughly
    ``(orbitals_per_atom)**2``), gathers the compact atom-edge keys
    across ``comm.block``, and constructs the symmetric host CSR graph.

    Parameters
    ----------
    matrices : list[DCSX]
        Distributed ``DCSX`` matrices sharing the same row distribution
        across ``comm.block``.
    orbitals_per_atom : NDArray
        Number of orbitals per atom (length ``num_atoms``).

    Returns
    -------
    sp.csr_matrix
        Symmetric binary CSR adjacency matrix of shape
        ``(num_atoms, num_atoms)`` with zero diagonal, replicated on all
        ranks in ``comm.block``.

    """
    if not matrices:
        raise ValueError("Expected at least one DCSX matrix.")

    orbitals_per_atom_host = np.asarray(get_host(orbitals_per_atom), dtype=np.int64)
    num_atoms = len(orbitals_per_atom_host)
    orb_to_atom = xp.asarray(
        np.repeat(np.arange(num_atoms, dtype=np.int32), orbitals_per_atom_host)
    )

    local_key_parts: list[NDArray] = []
    for mat in matrices:
        if mat.nnz == 0:
            continue
        row_start = int(mat.row_offsets[comm.block.rank])
        atom_r = orb_to_atom[mat.row_ind + row_start].astype(xp.int64)
        atom_c = orb_to_atom[mat.col_ind].astype(xp.int64)
        off_diag = atom_r != atom_c
        if not bool(get_host(xp.any(off_diag))):
            continue
        keys = (atom_r[off_diag] << 32) | atom_c[off_diag]
        local_key_parts.append(xp.unique(keys))

    if local_key_parts:
        local_keys = (
            local_key_parts[0]
            if len(local_key_parts) == 1
            else xp.unique(xp.concatenate(local_key_parts))
        )
    else:
        local_keys = xp.empty(0, dtype=xp.int64)

    if comm.block.size > 1:
        all_keys_host = np.asarray(
            get_host(comm.block.all_gather_v(local_keys, axis=0)), dtype=np.int64
        )
    else:
        all_keys_host = np.asarray(get_host(local_keys), dtype=np.int64)

    if all_keys_host.size == 0:
        return sp.csr_matrix((num_atoms, num_atoms), dtype=np.float64)

    unique_keys = np.unique(all_keys_host)
    rows = (unique_keys >> 32).astype(np.int32)
    cols = (unique_keys & 0xFFFFFFFF).astype(np.int32)
    graph = sp.coo_matrix(
        (np.ones(len(rows), dtype=np.float64), (rows, cols)),
        shape=(num_atoms, num_atoms),
    ).tocsr()
    graph = (graph + graph.T).tocsr()
    graph.setdiag(0)
    graph.eliminate_zeros()
    graph.data[:] = 1.0
    return graph


def atom_graph_from_cutoff(
    atom_coords: np.ndarray,
    cutoff: float,
) -> sp.csr_matrix:
    """Builds the atom graph by coupling atoms closer than ``cutoff``.

    Parameters
    ----------
    atom_coords : np.ndarray
        Atom coordinates of shape ``(num_atoms, 3)``.
    cutoff : float
        Positive Euclidean distance cutoff.

    Returns
    -------
    sp.csr_matrix
        Symmetric binary CSR adjacency matrix of shape
        ``(num_atoms, num_atoms)``.

    """
    if cutoff <= 0:
        raise ValueError(f"cutoff must be positive, got {cutoff}")

    pairs = cKDTree(atom_coords).query_pairs(cutoff, output_type="ndarray")
    num_atoms = len(atom_coords)
    if len(pairs) == 0:
        return sp.csr_matrix((num_atoms, num_atoms), dtype=np.float64)
    graph = sp.coo_matrix(
        (np.ones(len(pairs), dtype=np.float64), (pairs[:, 0], pairs[:, 1])),
        shape=(num_atoms, num_atoms),
    )
    graph = (graph + graph.T).tocsr()
    graph.data[:] = 1.0
    return graph


def nested_dissection_orbitals(
    atom_coordinates: NDArray,
    orbitals_per_atom: NDArray,
    max_depth: int | None = None,
    matrices: list | None = None,
    cutoff: float | None = None,
    graph: sp.csr_matrix | None = None,
    plane_tol: float = 1e-3,
    block_order: str = "geometric",
    max_leaf_orbitals: int = 1024,
    complete_tree: bool = False,
    complete_depth: int | None = None,
) -> NDResult:
    """Computes a centered geometric nested dissection ordering of orbitals.

    At each recursive bisection, the cut plane is shifted so that the
    resulting minimal one-sided vertex separator is centered at the
    orbital midpoint of the block, keeping ``left`` and ``right``
    children balanced while guaranteeing zero direct edges between them.

    Parameters
    ----------
    atom_coordinates : NDArray
        Atom coordinates of shape ``(num_atoms, 3)``.
    orbitals_per_atom : NDArray
        Number of orbitals per atom (length ``num_atoms``).
    max_depth : int or None, optional
        Maximum recursion depth of the nested dissection tree. If
        ``None``, splits until leaf blocks have at most
        ``max_leaf_orbitals`` orbitals.
    matrices : list or None, optional
        Sparse matrices (or ``DCSX`` instances) defining the orbital
        coupling graph. Mutually exclusive with ``cutoff`` and ``graph``.
    cutoff : float or None, optional
        Distance cutoff for building the atom graph via ``cKDTree``.
        Mutually exclusive with ``matrices`` and ``graph``.
    graph : sp.csr_matrix or None, optional
        Precomputed symmetric atom-level adjacency matrix of shape
        ``(num_atoms, num_atoms)``. Mutually exclusive with ``matrices``
        and ``cutoff``.
    plane_tol : float, optional
        Tolerance for grouping atoms into coordinate planes. Default is
        ``1e-3``.
    block_order : str, optional
        Atom ordering inside each leaf/separator: ``"geometric"``,
        ``"rcm"``, or ``"none"``. Default is ``"geometric"``.
    max_leaf_orbitals : int, optional
        Maximum number of orbitals in a leaf block before splitting.
        Default is ``1024``.
    complete_tree : bool, optional
        If ``True`` (requires ``max_depth`` to be set), always produces a
        complete binary tree of exact depth ``max_depth`` (emitting empty
        children/separators only if a block cannot be split further), as
        required by ``NDResult.cudss_partition_tree(max_depth + 1)``.
        Default is ``False``.
    complete_depth : int or None, optional
        Minimum tree depth to keep complete (splitting regardless of
        ``max_leaf_orbitals`` and padding unsplittable blocks with empty
        subtrees), while allowing deeper recursion down to
        ``max_leaf_orbitals`` (or ``max_depth``) inside each block.
        Default is ``None``.

    Returns
    -------
    NDResult
        Atom permutation, orbital permutation, inverse orbital
        permutation, and post-order list of ``Block`` instances.

    """
    atom_coordinates = np.asarray(get_host(atom_coordinates), dtype=float)
    orbitals_per_atom = np.asarray(get_host(orbitals_per_atom), dtype=np.int64)
    num_atoms = len(atom_coordinates)
    if len(orbitals_per_atom) != num_atoms:
        raise ValueError(
            f"orbitals_per_atom has {len(orbitals_per_atom)} entries, expected {num_atoms}"
        )
    num_orbitals = int(orbitals_per_atom.sum())

    if complete_tree and max_depth is None:
        raise ValueError("complete_tree=True requires max_depth to be set.")
    if complete_depth is not None:
        if complete_depth < 0:
            raise ValueError(f"complete_depth must be >= 0, got {complete_depth}.")
        if max_depth is not None and complete_depth > max_depth:
            raise ValueError(
                f"complete_depth ({complete_depth}) cannot exceed max_depth ({max_depth})."
            )
    elif complete_tree:
        complete_depth = max_depth

    sources_given = sum(x is not None for x in (matrices, cutoff, graph))
    if sources_given != 1:
        raise ValueError(
            "Pass exactly one of `matrices`, `cutoff`, or `graph` to define "
            "the coupling graph."
        )

    if graph is not None:
        g_mat = sp.csr_matrix(graph)
        if g_mat.shape != (num_atoms, num_atoms):
            raise ValueError(
                f"graph has shape {g_mat.shape}, expected {(num_atoms, num_atoms)}."
            )
    elif matrices is not None:
        if len(matrices) > 0 and isinstance(matrices[0], DCSX):
            g_mat = atom_graph_from_dcsx(matrices, orbitals_per_atom)
        else:
            g_mat = atom_graph_from_matrices(matrices, orbitals_per_atom)
    else:
        assert cutoff is not None
        g_mat = atom_graph_from_cutoff(atom_coordinates, cutoff)

    # Global transport axis (longest extent of the whole device), used for
    # ordering atoms inside every block so that all blocks are consistent.
    g_axis = int(np.argmax(atom_coordinates.max(axis=0) - atom_coordinates.min(axis=0)))
    g_a, g_b = [i for i in range(3) if i != g_axis]

    # Reusable CSR views and boolean mask for fast vertex-separator queries.
    g_indptr = g_mat.indptr
    g_indices = g_mat.indices
    in_side = np.zeros(num_atoms, dtype=np.bool_)

    def _order_block(atoms: np.ndarray) -> np.ndarray:
        """Orders atoms inside a leaf/separator for banded local structure."""
        atoms = np.asarray(atoms, dtype=np.int64)
        if len(atoms) <= 2 or block_order == "none":
            return np.sort(atoms)

        if block_order == "rcm":
            sub = g_mat[atoms][:, atoms].tocsr()
            if sub.nnz > 0:
                perm = reverse_cuthill_mckee(sub, symmetric_mode=True)
                return atoms[perm]

        pts = atom_coordinates[atoms]
        key = np.round(pts[:, g_axis] / plane_tol).astype(np.int64)
        order = np.lexsort((pts[:, g_b], pts[:, g_a], key))
        return atoms[order]

    def _boundary_mask(src: np.ndarray, dst: np.ndarray) -> np.ndarray:
        """Boolean mask of atoms in ``src`` that have at least one edge into ``dst``."""
        if len(src) == 0 or len(dst) == 0:
            return np.zeros(len(src), dtype=np.bool_)
        starts = g_indptr[src]
        ends = g_indptr[src + 1]
        deg = ends - starts
        total_edges = int(deg.sum())
        if total_edges == 0:
            return np.zeros(len(src), dtype=np.bool_)
        seg_starts = np.cumsum(deg) - deg
        edge_pos = np.repeat(starts - seg_starts, deg) + np.arange(
            total_edges, dtype=np.int64
        )
        nbrs = g_indices[edge_pos]
        in_side[dst] = True
        hits = in_side[nbrs]
        in_side[dst] = False
        touch = np.zeros(len(src), dtype=np.bool_)
        non_empty = deg > 0
        touch[non_empty] = np.logical_or.reduceat(hits, seg_starts[non_empty])
        return touch

    def _split_and_separate_centered(
        atoms: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Splits ``atoms`` along its longest axis with a centered vertex separator."""
        pts = atom_coordinates[atoms]
        axis = int(np.argmax(pts.max(axis=0) - pts.min(axis=0)))
        a, b = [i for i in range(3) if i != axis]
        key = np.round(pts[:, axis] / plane_tol).astype(np.int64)
        order = np.lexsort((pts[:, b], pts[:, a], key))
        sorted_atoms, sorted_key = atoms[order], key[order]
        cum = np.cumsum(orbitals_per_atom[sorted_atoms])
        total_orb = float(cum[-1])

        bounds = np.nonzero(np.diff(sorted_key))[0] + 1
        if len(bounds) == 0:
            bounds = np.arange(1, len(sorted_atoms))

        def _nearest_bound(target_orb: float) -> int:
            return int(bounds[np.argmin(np.abs(cum[bounds - 1] - target_orb))])

        k0 = _nearest_bound(total_orb / 2.0)
        left0, right0 = sorted_atoms[:k0], sorted_atoms[k0:]
        left_touch0 = _boundary_mask(left0, right0)
        right_touch0 = _boundary_mask(right0, left0)
        w_left = float(orbitals_per_atom[left0[left_touch0]].sum())
        w_right = float(orbitals_per_atom[right0[right_touch0]].sum())

        candidates: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []

        # Candidate 1: shift cut right by w_left / 2 so left-touch separator is centered.
        k_left = _nearest_bound((total_orb + w_left) / 2.0)
        if k_left == k0:
            candidates.append((left0[~left_touch0], right0, left0[left_touch0]))
        else:
            l_cand, r_cand = sorted_atoms[:k_left], sorted_atoms[k_left:]
            t_cand = _boundary_mask(l_cand, r_cand)
            candidates.append((l_cand[~t_cand], r_cand, l_cand[t_cand]))

        # Candidate 2: shift cut left by w_right / 2 so right-touch separator is centered.
        k_right = _nearest_bound((total_orb - w_right) / 2.0)
        if k_right == k0:
            candidates.append((left0, right0[~right_touch0], right0[right_touch0]))
        else:
            l_cand, r_cand = sorted_atoms[:k_right], sorted_atoms[k_right:]
            t_cand = _boundary_mask(r_cand, l_cand)
            candidates.append((l_cand, r_cand[~t_cand], r_cand[t_cand]))

        # Fallback: unshifted midpoint candidates in case shifted cuts emptied a side.
        valid = [c for c in candidates if len(c[0]) > 0 and len(c[1]) > 0]
        if not valid:
            fallback = [
                (left0[~left_touch0], right0, left0[left_touch0]),
                (left0, right0[~right_touch0], right0[right_touch0]),
            ]
            valid = [c for c in fallback if len(c[0]) > 0 and len(c[1]) > 0]

        if not valid:
            return candidates[0]

        def _score(cand: tuple[np.ndarray, np.ndarray, np.ndarray]) -> tuple[int, int]:
            l_part, r_part, s_part = cand
            s_orb = int(orbitals_per_atom[s_part].sum())
            imbalance = abs(
                int(orbitals_per_atom[l_part].sum())
                - int(orbitals_per_atom[r_part].sum())
            )
            return (s_orb, imbalance)

        return min(valid, key=_score)

    blocks: list[Block] = []

    def _emit_empty_subtree(depth: int) -> int:
        assert complete_depth is not None
        empty = np.empty(0, dtype=np.int64)
        if depth < complete_depth:
            lc = _emit_empty_subtree(depth + 1)
            rc = _emit_empty_subtree(depth + 1)
            blocks.append(Block("separator", depth, empty, children=[lc, rc]))
            return len(blocks) - 1
        blocks.append(Block("leaf", depth, empty))
        return len(blocks) - 1

    def _recurse(atoms: np.ndarray, depth: int) -> int:
        must_complete = complete_depth is not None and depth < complete_depth
        can_split = (
            len(atoms) >= 2
            and (max_depth is None or depth < max_depth)
            and (
                must_complete or int(orbitals_per_atom[atoms].sum()) > max_leaf_orbitals
            )
        )
        if can_split:
            left, right, sep = _split_and_separate_centered(atoms)
            if len(left) > 0 and len(right) > 0:
                lc = _recurse(left, depth + 1)
                rc = _recurse(right, depth + 1)
                blocks.append(
                    Block("separator", depth, _order_block(sep), children=[lc, rc])
                )
                return len(blocks) - 1

        if must_complete:
            lc = _recurse(atoms, depth + 1)
            rc = _emit_empty_subtree(depth + 1)
            blocks.append(
                Block(
                    "separator",
                    depth,
                    np.empty(0, dtype=np.int64),
                    children=[lc, rc],
                )
            )
            return len(blocks) - 1

        blocks.append(Block("leaf", depth, _order_block(atoms)))
        return len(blocks) - 1

    _recurse(np.arange(num_atoms, dtype=np.int64), 0)
    for i, blk in enumerate(blocks):
        for child in blk.children:
            blocks[child].parent = i

    atom_perm = np.concatenate([b.atoms for b in blocks]).astype(np.int64, copy=False)
    orb_start = np.concatenate(([0], np.cumsum(orbitals_per_atom)[:-1]))
    if num_orbitals > 0:
        counts = orbitals_per_atom[atom_perm]
        starts = np.repeat(orb_start[atom_perm], counts)
        group_offsets = np.cumsum(counts) - counts
        local_offsets = np.arange(num_orbitals, dtype=np.int64) - np.repeat(
            group_offsets, counts
        )
        orbital_perm = starts + local_offsets
    else:
        orbital_perm = np.empty(0, dtype=np.int64)
    orbital_inv = np.empty_like(orbital_perm)
    orbital_inv[orbital_perm] = np.arange(num_orbitals, dtype=np.int64)

    pos = 0
    for blk in blocks:
        blk.orb_start = pos
        pos += int(orbitals_per_atom[blk.atoms].sum())
        blk.orb_stop = pos

    assert np.array_equal(np.sort(atom_perm), np.arange(num_atoms))
    assert pos == num_orbitals
    return NDResult(atom_perm, orbital_perm, orbital_inv, blocks)
