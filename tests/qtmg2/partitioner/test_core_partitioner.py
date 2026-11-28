# Copyright (c) 2024-2026 ETH Zurich and the authors of the qtmg package.

"""Tests for the core partitioning step of the qtmg package."""

import re
from pathlib import Path
from typing import Callable

import numpy as np
import pytest

from qtmg2.partitioning.core_partitioner import partition_orbitals
from qttools import xp
from quatrex.core.config import parse_config, setup_context
from quatrex.device import create_device


def _expand_lattice(device, config) -> np.ndarray:
    """Return the lattice vectors spanning the region to be partitioned."""
    lattice_vectors = np.array(device.lattice_vectors)

    if config.device.construct_from_unit_cell:
        transport_ind = "abc".index(config.device.transport_direction)
        lattice_vectors[:, transport_ind] *= (
            config.device.num_transport_cells
            * config.device.neighbor_cell_cutoff[transport_ind]
        )

    return lattice_vectors


@pytest.mark.mpi_skip()
def test_partition_orbitals(
    example: tuple[Path, bool],
    tmp_path: Path,
    adjust_config_paths: Callable,
    partitions: tuple[int, int, int],
):
    """Test the partitioning of orbitals into a 3D grid of core domains."""

    example_path, distributed = example
    if distributed:
        pytest.skip("Skipping single-rank test for distributed example.")

    # Set up the device from a temporary copy of the reference config.
    tmp_config_path = tmp_path / "quatrex_config.toml"
    adjust_config_paths(example_path / "quatrex_config.toml", tmp_config_path)

    config = parse_config(tmp_config_path)
    setup_context(config)
    device = create_device(config)

    orbital_coordinates = device.orbital_coordinates
    lattice_vectors = _expand_lattice(device, config)

    # Extract periodicity form the `structure.xyz` file
    # in the input directiony
    input_structure_file = config.input_dir / "structure.xyz"
    with open(input_structure_file, "r", encoding="utf-8") as f:
        _ = f.readline()  # Skip atom count
        header = f.readline().strip()
    pbc_match = re.search(r'pbc="([^"]+)"', header)
    pbc = [val.upper() in ("T", "TRUE", "1") for val in pbc_match.group(1).split()]

    partition = partition_orbitals(
        orbital_coordinates,
        lattice_vectors,
        partitions,
        periodic=tuple(pbc),
    )

    n_orbitals = orbital_coordinates.shape[0]
    n_domains = int(np.prod(partitions))

    # 1. Structure and metadata.
    assert partition.partitions == tuple(partitions)
    assert partition.n_domains == n_domains
    assert partition.origin.shape == (3,)
    assert partition.owner.shape == (n_orbitals,)
    assert np.issubdtype(partition.owner.dtype, np.integer)
    assert len(partition.core_indices) == n_domains

    # 2. Valid domain IDs; owner and core_indices agree.
    assert partition.owner.min() >= 0
    assert partition.owner.max() < n_domains

    for domain_id, indices in enumerate(partition.core_indices):
        assert indices.ndim == 1
        assert np.issubdtype(indices.dtype, np.integer)
        assert np.all(indices[:-1] < indices[1:])  # strictly increasing
        assert np.all(partition.owner[indices] == domain_id)

    # The core_indices are disjoint and cover every orbital exactly once.
    xp.testing.assert_array_equal(
        xp.sort(xp.concatenate(partition.core_indices)),
        xp.arange(n_orbitals),
    )

    # 3. Origin shift, spatial binning, and grid_index round-trip.
    lattice_vectors = xp.asarray(lattice_vectors)
    grid = xp.asarray(partitions)

    rel_fractional = (orbital_coordinates - partition.origin) @ xp.linalg.inv(
        lattice_vectors
    )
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
