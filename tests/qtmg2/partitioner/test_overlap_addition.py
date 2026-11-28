# Copyright (c) 2024-2026 ETH Zurich and the authors of the qtmg package.

"""Tests for the overlap addition step of the qtmg package."""

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np
import pytest
import scipy.sparse as sp

from qtmg2.partitioning.core_partitioner import Partition, partition_orbitals
from qtmg2.partitioning.overlap_addition import OverlappingPartition, add_overlap
from qttools import xp
from quatrex.core.config import parse_config, setup_context
from quatrex.device import create_device

# Tolerance for quantities that must hold to machine precision.
_ATOL = 1e-12
# Tolerance (in Å) for geometric comparisons and cutoff decisions.
_ATOL_DIST = 1e-8


# ---------------------------------------------------------------------------
# Setup helpers and fixtures
# ---------------------------------------------------------------------------


def _np(array) -> np.ndarray:
    """Convert a NumPy or CuPy array to a NumPy array."""
    return array.get() if hasattr(array, "get") else np.asarray(array)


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
        f.readline()  # Skip the atom count.
        header = f.readline()

    match = re.search(r'pbc="([^"]+)"', header)
    if match is None:
        raise ValueError(f'No pbc="..." entry found in header of {structure_file}.')

    pbc = tuple(val.upper() in ("T", "TRUE", "1") for val in match.group(1).split())
    if len(pbc) != 3:
        raise ValueError(f"Expected 3 pbc entries in {structure_file}, got {len(pbc)}.")
    return pbc


@dataclass
class DeviceSetup:
    """Everything the overlap tests need, built once per test."""

    config: object
    device: object
    coords: object  # (n_orbitals, 3), as stored on the device.
    lattice: np.ndarray  # (3, 3), one lattice vector per row.
    periodic: tuple[bool, bool, bool]
    partitions: tuple[int, int, int]
    partition: Partition

    @property
    def n_orbitals(self) -> int:
        return self.coords.shape[0]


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
    """The orbital graph used for hop-based overlaps."""
    formalism = device_setup.config.formalism
    if formalism == "negf":
        pytest.skip(
            "The negf formalism handles the graph differently and needs no iterative solving."
        )
    if formalism != "wf":
        raise ValueError(f"Unknown formalism: {formalism}")

    tmp = device_setup.device.hamiltonians[(0, 0, 0)]
    tmp = (tmp.conj().T + tmp).tocsr()
    tmp.eliminate_zeros()

    assert xp.allclose(
        tmp.toarray(), tmp.toarray().T.conj()
    ), "Hamiltonian is not Hermitian"

    return tmp


def _call_add_overlap(s: DeviceSetup, **kwargs) -> OverlappingPartition:
    """Call `add_overlap` and check that it leaves its inputs untouched."""

    def snapshot():
        return (
            _np(s.partition.owner).copy(),
            [_np(c).copy() for c in s.partition.core_indices],
            _np(s.coords).copy(),
            s.lattice.copy(),
        )

    before = snapshot()
    overlapping = add_overlap(
        partition=s.partition,
        orbital_coordinates=s.coords,
        lattice_vectors=s.lattice,
        **kwargs,
    )
    after = snapshot()

    np.testing.assert_array_equal(
        before[0], after[0], err_msg="partition.owner modified"
    )
    for k, (b, a) in enumerate(zip(before[1], after[1])):
        np.testing.assert_array_equal(b, a, err_msg=f"core_indices[{k}] modified")
    np.testing.assert_array_equal(
        before[2], after[2], err_msg="orbital_coordinates modified"
    )
    np.testing.assert_array_equal(
        before[3], after[3], err_msg="lattice_vectors modified"
    )

    return overlapping


# ---------------------------------------------------------------------------
# Independent reference implementations
# ---------------------------------------------------------------------------


def _reference_distances(s: DeviceSetup, domain_id: int) -> np.ndarray:
    """Distance of every orbital to the core cell of a domain.

    The distance is measured perpendicular to the faces of the core cell
    (per lattice direction), and combined as a Euclidean norm. Along
    periodic directions the nearest periodic image is used. Core
    orbitals have distance 0.

    """
    partition = s.partition
    inv_lattice = np.linalg.inv(s.lattice)
    frac = (_np(s.coords) - _np(partition.origin)) @ inv_lattice

    grid = np.asarray(s.partitions)
    cell = np.asarray(partition.grid_index(domain_id))
    lo, hi = cell / grid, (cell + 1) / grid

    # Perpendicular distance corresponding to a fractional offset along
    # each axis: the spacing of the lattice planes is 1 / |column of inv|.
    plane_spacing = 1.0 / np.linalg.norm(inv_lattice, axis=0)

    delta = np.maximum(np.maximum(lo - frac, frac - hi), 0.0)
    for axis, is_periodic in enumerate(s.periodic):
        if is_periodic:
            shifted = [
                np.maximum(
                    np.maximum(
                        lo[axis] - (frac[:, axis] + shift),
                        (frac[:, axis] + shift) - hi[axis],
                    ),
                    0.0,
                )
                for shift in (-1.0, 0.0, 1.0)
            ]
            delta[:, axis] = np.minimum.reduce(shifted)

    distances = np.linalg.norm(delta * plane_spacing, axis=1)
    distances[_np(partition.core_indices[domain_id])] = 0.0
    return distances


def _to_pattern(graph) -> sp.csr_matrix:
    """Return the sparsity pattern of a (possibly GPU) sparse matrix as CSR of ones."""
    if hasattr(graph, "get"):
        graph = graph.get()
    pattern = sp.csr_matrix(graph, copy=True)
    pattern.data = np.ones_like(pattern.data, dtype=float)
    return pattern


def _reference_hop_overlap(pattern: sp.csr_matrix, core: np.ndarray, hops: int) -> set:
    """Orbitals reachable from `core` within `hops` hops, excluding the core."""
    reached = np.zeros(pattern.shape[0], dtype=bool)
    reached[core] = True
    for _ in range(hops):
        reached |= (pattern @ reached.astype(float)) > 0
    reached[core] = False
    return set(np.flatnonzero(reached).tolist())


def _overlap_sets(op: OverlappingPartition) -> list[set]:
    """The set of overlap (non-core) orbitals of every domain."""
    return [set(_np(idx)[op.n_core(k) :].tolist()) for k, idx in enumerate(op.indices)]


# ---------------------------------------------------------------------------
# Shared property checks
# ---------------------------------------------------------------------------


def _check_structure(s: DeviceSetup, op: OverlappingPartition) -> None:
    """Container sizes, dtypes, index ranges and the link to the core."""
    n_domains = s.partition.n_domains

    assert op.core is s.partition
    assert op.n_domains == n_domains
    assert len(op.indices) == len(op.distances) == len(op.weights) == n_domains

    for k in range(n_domains):
        indices, distances, weights = (
            _np(a) for a in (op.indices[k], op.distances[k], op.weights[k])
        )

        assert indices.ndim == distances.ndim == weights.ndim == 1, f"domain {k}"
        assert indices.shape == distances.shape == weights.shape, f"domain {k}"
        assert np.issubdtype(indices.dtype, np.integer), f"domain {k}"
        assert indices.min(initial=0) >= 0, f"domain {k}"
        assert indices.max(initial=0) < s.n_orbitals, f"domain {k}"
        assert np.unique(indices).size == indices.size, f"domain {k}: duplicate indices"
        assert op.n_core(k) == len(s.partition.core_indices[k]), f"domain {k}"


def _check_core_and_overlap_split(s: DeviceSetup, op: OverlappingPartition) -> None:
    """Core orbitals come first and unchanged; overlap orbitals are foreign."""
    owner = _np(s.partition.owner)

    for k in range(op.n_domains):
        indices = _np(op.indices[k])
        n_core = op.n_core(k)

        np.testing.assert_array_equal(
            indices[:n_core],
            _np(s.partition.core_indices[k]),
            err_msg=f"domain {k}: core orbitals are not first / not preserved",
        )
        assert np.all(
            owner[indices[n_core:]] != k
        ), f"domain {k}: overlap contains own core orbitals"


def _check_distances(s: DeviceSetup, op: OverlappingPartition) -> None:
    """Distances are sane and agree with the geometric reference."""
    for k in range(op.n_domains):
        indices, distances = _np(op.indices[k]), _np(op.distances[k])
        n_core = op.n_core(k)

        assert np.all(np.isfinite(distances)), f"domain {k}"
        assert np.all(distances >= -_ATOL), f"domain {k}: negative distance"
        np.testing.assert_array_equal(
            distances[:n_core], 0.0, err_msg=f"domain {k}: core distance must be 0"
        )
        np.testing.assert_allclose(
            distances,
            _reference_distances(s, k)[indices],
            atol=_ATOL_DIST,
            err_msg=f"domain {k}: distances differ from the geometric reference",
        )


def _check_weights(s: DeviceSetup, op: OverlappingPartition) -> None:
    """Weights form a partition of unity over the whole orbital set."""
    all_indices = np.concatenate([_np(i) for i in op.indices])
    all_weights = np.concatenate([_np(w) for w in op.weights])

    assert np.all(np.isfinite(all_weights))
    assert np.all(all_weights >= -_ATOL), "negative weight"
    assert np.all(all_weights <= 1 + _ATOL), "weight above 1"

    counts = np.bincount(all_indices, minlength=s.n_orbitals)
    assert np.all(counts >= 1), f"{np.sum(counts == 0)} orbitals are in no domain"

    # Global partition of unity: every orbital sums to exactly one.
    totals = np.bincount(all_indices, weights=all_weights, minlength=s.n_orbitals)
    np.testing.assert_allclose(
        totals, 1.0, atol=1e-10, err_msg="weights do not sum to 1"
    )

    # An orbital that lives in a single domain must carry the full weight.
    single = counts[all_indices] == 1
    np.testing.assert_allclose(all_weights[single], 1.0, atol=1e-10)


def _check_common(s: DeviceSetup, op: OverlappingPartition) -> None:
    """All checks that hold for every overlap method."""
    _check_structure(s, op)
    _check_core_and_overlap_split(s, op)
    _check_distances(s, op)
    _check_weights(s, op)


def _check_linear_ramp(s: DeviceSetup, op: OverlappingPartition, cutoff: float) -> None:
    """Weights are a normalized linear ramp: 1 in the core, 0 at the cutoff."""
    raw = [np.clip(1.0 - _np(d) / cutoff, 0.0, 1.0) for d in op.distances]
    all_indices = np.concatenate([_np(i) for i in op.indices])
    totals = np.bincount(
        all_indices, weights=np.concatenate(raw), minlength=s.n_orbitals
    )

    for k in range(op.n_domains):
        np.testing.assert_allclose(
            _np(op.weights[k]),
            raw[k] / totals[_np(op.indices[k])],
            atol=1e-10,
            err_msg=f"domain {k}: weights are not the normalized linear ramp",
        )


def _check_superset(small: OverlappingPartition, large: OverlappingPartition) -> None:
    """Every domain's overlap in `small` is contained in the one of `large`."""
    for k, (s_set, l_set) in enumerate(zip(_overlap_sets(small), _overlap_sets(large))):
        assert (
            s_set <= l_set
        ), f"domain {k}: {len(s_set - l_set)} orbitals lost with a larger overlap"


# ---------------------------------------------------------------------------
# Hop-based overlap
# ---------------------------------------------------------------------------


@pytest.mark.mpi_skip()
def test_overlap_addition_hops(
    device_setup: DeviceSetup, hops_graph, overlap_hops: int
):
    """Hop-based overlap: generic invariants and an independent BFS reference."""
    s = device_setup
    op = _call_add_overlap(s, overlap_hops=overlap_hops, graph=hops_graph)

    _check_common(s, op)

    # The overlap must be exactly what a brute-force BFS reaches.
    pattern = _to_pattern(hops_graph)

    assert (pattern != pattern.T).nnz == 0, "graph is not structurally symmetric"

    for k, got in enumerate(_overlap_sets(op)):
        expected = _reference_hop_overlap(
            pattern, _np(s.partition.core_indices[k]), overlap_hops
        )
        assert got == expected, (
            f"domain {k}: {len(got - expected)} unexpected and "
            f"{len(expected - got)} missing overlap orbitals"
        )


@pytest.mark.mpi_skip()
def test_overlap_addition_hops_monotonic(
    device_setup: DeviceSetup, hops_graph, overlap_hops: int
):
    """More hops never remove orbitals from an overlap."""
    s = device_setup
    smaller = _call_add_overlap(s, overlap_hops=overlap_hops, graph=hops_graph)
    larger = _call_add_overlap(s, overlap_hops=overlap_hops + 1, graph=hops_graph)

    _check_superset(smaller, larger)
    _check_weights(s, larger)


@pytest.mark.mpi_skip()
def test_overlap_addition_zero_hops(device_setup: DeviceSetup, hops_graph):
    """Zero hops give back the bare core partition with unit weights."""
    s = device_setup
    op = _call_add_overlap(s, overlap_hops=0, graph=hops_graph)

    _check_common(s, op)
    for k in range(op.n_domains):
        assert len(op.indices[k]) == op.n_core(k), f"domain {k}: overlap is not empty"
        np.testing.assert_allclose(_np(op.weights[k]), 1.0, atol=_ATOL)


# ---------------------------------------------------------------------------
# Distance-based overlap
# ---------------------------------------------------------------------------


@pytest.mark.mpi_skip()
def test_overlap_addition_distance(device_setup: DeviceSetup, overlap_distance: float):
    """Distance-based overlap: generic invariants, cutoff and ramp weights."""
    s = device_setup
    op = _call_add_overlap(s, overlap_distance=overlap_distance)

    _check_common(s, op)
    _check_linear_ramp(s, op, overlap_distance)

    for k in range(op.n_domains):
        indices, distances = _np(op.indices[k]), _np(op.distances[k])
        n_core = op.n_core(k)
        assert np.all(
            distances[n_core:] <= overlap_distance + _ATOL_DIST
        ), f"domain {k}: overlap orbital beyond the cutoff"

        # Completeness and soundness against the brute-force reference.
        # Orbitals within a tolerance band of the cutoff are ignored, so
        # the test does not depend on a strict or inclusive comparison.
        reference = _reference_distances(s, k)
        is_core = np.zeros(s.n_orbitals, dtype=bool)
        is_core[_np(s.partition.core_indices[k])] = True
        selected = np.zeros(s.n_orbitals, dtype=bool)
        selected[indices[n_core:]] = True

        must_be_in = ~is_core & (reference < overlap_distance - _ATOL_DIST)
        must_be_out = ~is_core & (reference > overlap_distance + _ATOL_DIST)
        assert np.all(
            selected[must_be_in]
        ), f"domain {k}: orbitals within the cutoff are missing"
        assert not np.any(
            selected[must_be_out]
        ), f"domain {k}: orbitals beyond the cutoff are included"


@pytest.mark.mpi_skip()
def test_overlap_addition_distance_monotonic(
    device_setup: DeviceSetup, overlap_distance: float
):
    """A larger cutoff never removes orbitals from an overlap."""
    s = device_setup
    small = _call_add_overlap(s, overlap_distance=0.5 * overlap_distance)
    mid = _call_add_overlap(s, overlap_distance=overlap_distance)
    large = _call_add_overlap(s, overlap_distance=2.0 * overlap_distance)

    _check_superset(small, mid)
    _check_superset(mid, large)
    _check_weights(s, large)


# ---------------------------------------------------------------------------
# Argument validation
# ---------------------------------------------------------------------------


@pytest.mark.mpi_skip()
@pytest.mark.parametrize(
    "kwargs",
    [
        pytest.param({}, id="neither"),
        pytest.param({"overlap_distance": 1.0, "overlap_hops": 1}, id="both"),
        pytest.param({"overlap_hops": 1}, id="hops-without-graph"),
    ],
)
def test_overlap_addition_invalid_arguments(device_setup: DeviceSetup, kwargs: dict):
    """Invalid argument combinations raise a ValueError."""
    with pytest.raises(ValueError):
        _call_add_overlap(device_setup, **kwargs)
