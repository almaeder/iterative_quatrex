# Copyright (c) 2024-2026 ETH Zurich and the authors of the quatrex package.
import re
import tomllib
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np
import pytest

from qtmg.partitioning.core_partitioner import Partition, partition_orbitals
from qttools import NDArray, xp
from quatrex.core.config import parse_config, setup_context
from quatrex.device import create_device

EXAMPLES_DIR = Path(__file__).parents[2].resolve() / "examples"

assert EXAMPLES_DIR.exists()

CONFIGS = list(EXAMPLES_DIR.glob("**/quatrex_config.toml"))
EXAMPLES = [
    pytest.param(
        (config.parent, "dist" in config.parent.stem),
        id="-".join(config.parent.parts[-3:]),
    )
    for config in CONFIGS
]


PARTITIONS = [
    (2, 1, 1),
    (2, 2, 2),
]

OVERLAP_DISTANCES = [
    10.0,
    15.0,
]

OVERLAP_HOPS = [
    1,
    2,
]


@pytest.fixture(params=EXAMPLES, scope="function")
def example(request: pytest.FixtureRequest) -> tuple[Path, bool]:
    return request.param


@pytest.fixture(params=PARTITIONS)
def partitions(request: pytest.FixtureRequest) -> tuple[int, int, int]:
    return request.param


@pytest.fixture(params=OVERLAP_DISTANCES)
def overlap_distance(request: pytest.FixtureRequest) -> float:
    return request.param


@pytest.fixture(params=OVERLAP_HOPS)
def overlap_hops(request: pytest.FixtureRequest) -> int:
    return request.param


@pytest.fixture
def adjust_config_paths():
    """
    A factory fixture that returns a function to adjust config paths.
    """

    def _adjust_config_paths(quatrex_config_path: Path, tmp_config_path: Path):
        """Adjusts the input directory path in the temporary config to point
        to the example's input directory.

        Parameters
        ----------
        quatrex_config_path : Path
            The path to the original config file in the example directory.
        tmp_config_path : Path
            The path to the temporary config file that will be used for
            testing.

        """
        # Read the original config to find the input directory.
        with open(quatrex_config_path, "rb") as f:
            config = tomllib.load(f)

        config_text = quatrex_config_path.read_text()

        input_dir = config.get("input_dir")
        if input_dir is None:
            # If the input directory is not specified, we assume it is
            # "inputs" relative to the config file.
            abs_input_dir = str((quatrex_config_path.parent / "inputs").resolve())
            config_text = f'input_dir = "{abs_input_dir}"\n' + config_text

        elif not Path(input_dir).is_absolute():
            abs_input_dir = str((quatrex_config_path.parent / input_dir).resolve())
            config_text = config_text.replace(input_dir, abs_input_dir)

        # Copy the config and replace the input directory with the absolute path.
        tmp_config_path.write_text(config_text)

    return _adjust_config_paths


@dataclass
class DeviceSetup:
    """Device, coordinates, lattice, and core partition for a test."""

    config: object
    device: object
    coords: NDArray
    lattice: np.ndarray
    periodic: tuple[bool, bool, bool]
    partitions: tuple[int, int, int]
    partition: Partition

    @property
    def n_orbitals(self) -> int:
        return self.coords.shape[0]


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


def _read_periodicity(config) -> tuple[bool, bool, bool]:
    """Read the periodic boundary conditions from the `structure.xyz` file."""
    structure_file = config.input_dir / "structure.xyz"
    with open(structure_file, "r", encoding="utf-8") as f:
        f.readline()  # Skip atom count.
        header = f.readline()

    match = re.search(r'pbc="([^"]+)"', header)
    if match is None:
        raise ValueError(f'No pbc="..." entry found in header of {structure_file}.')

    pbc = tuple(val.upper() in ("T", "TRUE", "1") for val in match.group(1).split())
    if len(pbc) != 3:
        raise ValueError(f"Expected 3 pbc entries in {structure_file}, got {len(pbc)}.")
    return pbc


@pytest.fixture
def device_setup(
    example: tuple[Path, bool],
    tmp_path: Path,
    adjust_config_paths: Callable,
    partitions: tuple[int, int, int],
) -> DeviceSetup:
    """Build the device and its core partition from a temporary config."""
    example_path, distributed = example
    if distributed:
        pytest.skip("Skipping single-rank test for distributed example.")

    tmp_config_path = tmp_path / "quatrex_config.toml"
    adjust_config_paths(example_path / "quatrex_config.toml", tmp_config_path)

    config = parse_config(tmp_config_path)
    setup_context(config)
    device = create_device(config)

    coords = device.orbital_coordinates
    lattice = _expand_lattice(device, config)
    periodic = _read_periodicity(config)
    partition = partition_orbitals(coords, lattice, partitions, periodic=periodic)

    return DeviceSetup(
        config=config,
        device=device,
        coords=coords,
        lattice=lattice,
        periodic=periodic,
        partitions=partitions,
        partition=partition,
    )


@pytest.fixture
def hops_graph(device_setup: DeviceSetup):
    """Symmetrized orbital graph used for hop-based overlaps."""
    formalism = device_setup.config.formalism
    if formalism == "negf":
        pytest.skip(
            "The negf formalism handles the graph differently and needs no iterative solving."
        )
    if formalism != "wf":
        raise ValueError(f"Unknown formalism: {formalism}")

    tmp = device_setup.device.hamiltonians[(0, 0, 0)].tocsr()
    tmp = (tmp.conj().T + tmp).tocsr()
    tmp.eliminate_zeros()

    diff = tmp - tmp.conj().T
    assert diff.nnz == 0 or xp.allclose(diff.data, 0), "Hamiltonian is not Hermitian"
    return tmp
