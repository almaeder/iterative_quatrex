# Copyright (c) 2024-2026 ETH Zurich and the authors of the qtmg package.

"""Shared fixtures for synthetic tests of the ``qtmg.basis`` package."""

import numpy as np
import pytest

from qtmg.partitioning.core_partitioner import partition_orbitals
from qtmg.partitioning.overlap_addition import add_overlap
from qttools import sparse, xp


@pytest.fixture
def chain_hs():
    """Factory fixture building a 1D tight-binding chain ``(h, s, op)``."""

    def _chain_hs(
        n: int = 12,
        partitions: tuple[int, int, int] = (3, 1, 1),
        overlap_hops: int = 1,
        *,
        complex_hopping: bool = False,
        non_orthogonal: bool = True,
    ):
        """1D tight-binding chain with Hermitian H and SPD overlap S."""
        coords = xp.zeros((n, 3), dtype=float)
        coords[:, 0] = xp.arange(n, dtype=float)
        lattice = np.diag([float(n), 1.0, 1.0])
        partition = partition_orbitals(coords, lattice, partitions)

        dtype = xp.complex128 if complex_hopping else xp.float64
        t = -1.0 + 0.25j if complex_hopping else -1.0
        h_diag = xp.full(n, 2.0, dtype=dtype)
        h_off = xp.full(n - 1, t, dtype=dtype)
        h = sparse.diags(
            [xp.conj(h_off), h_diag, h_off],
            offsets=[-1, 0, 1],
            format="csr",
            dtype=dtype,
        )

        if non_orthogonal:
            s_off_val = 0.15 + 0.05j if complex_hopping else 0.15
            s_diag = xp.full(n, 1.0, dtype=dtype)
            s_off = xp.full(n - 1, s_off_val, dtype=dtype)
            s = sparse.diags(
                [xp.conj(s_off), s_diag, s_off],
                offsets=[-1, 0, 1],
                format="csr",
                dtype=dtype,
            )
        else:
            s = None

        op = add_overlap(partition, coords, lattice, overlap_hops=overlap_hops, graph=h)
        return h, s, op

    return _chain_hs
