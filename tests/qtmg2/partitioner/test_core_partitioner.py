# Copyright (c) 2024-2026 ETH Zurich and the authors of the qtmg package.

"""Tests for the core partitioning step of the qtmg package."""

import numpy as np
import pytest

from qttools import xp
from tests.qtmg2.conftest import DeviceSetup


@pytest.mark.mpi_skip()
def test_partition_orbitals(device_setup: DeviceSetup):
    """Test the partitioning of orbitals into a 3D grid of core domains."""
    s = device_setup
    partition = s.partition
    partitions = s.partitions
    n_orbitals = s.n_orbitals
    n_domains = int(np.prod(partitions))

    # 1. Structure and metadata.
    assert partition.partitions == tuple(partitions)
    assert partition.n_domains == n_domains
    assert partition.origin.shape == (3,)
    assert partition.owner.shape == (n_orbitals,)
    assert xp.issubdtype(partition.owner.dtype, xp.integer)
    assert len(partition.core_indices) == n_domains

    # 2. Valid domain IDs; owner and core_indices agree.
    assert partition.owner.min() >= 0
    assert partition.owner.max() < n_domains

    for domain_id, indices in enumerate(partition.core_indices):
        assert indices.ndim == 1
        assert xp.issubdtype(indices.dtype, xp.integer)
        assert xp.all(indices[:-1] < indices[1:])  # strictly increasing
        assert xp.all(partition.owner[indices] == domain_id)

    # The core_indices are disjoint and cover every orbital exactly once.
    xp.testing.assert_array_equal(
        xp.sort(xp.concatenate(partition.core_indices)),
        xp.arange(n_orbitals),
    )

    # 3. Origin shift, spatial binning, and grid_index round-trip.
    lattice_vectors = xp.asarray(s.lattice)
    grid = xp.asarray(partitions)

    rel_fractional = (s.coords - partition.origin) @ xp.linalg.inv(lattice_vectors)
    assert xp.all(rel_fractional >= -1e-12)

    expected_cell = xp.clip(
        xp.floor(rel_fractional * grid).astype(xp.int64), 0, grid - 1
    )
    expected_owner = (
        expected_cell[:, 0] * partitions[1] + expected_cell[:, 1]
    ) * partitions[2] + expected_cell[:, 2]
    xp.testing.assert_array_equal(partition.owner, expected_owner)

    for domain_id, indices in enumerate(partition.core_indices):
        grid_pos = partition.grid_index(domain_id)
        assert grid_pos == tuple(
            int(i) for i in np.unravel_index(domain_id, partitions)
        )

        if len(indices) > 0:
            xp.testing.assert_array_equal(
                expected_cell[indices],
                xp.broadcast_to(xp.asarray(grid_pos), (len(indices), 3)),
            )
