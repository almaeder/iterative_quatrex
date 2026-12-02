# Copyright (c) 2024-2026 ETH Zurich and the authors of the quatrex package.

"""Shared utilities for Schwarz and two-level GMRES benchmarks."""

import re
import sys
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np

from qtmg.gmres.gmres import _balanced_chunk_bounds, gmres
from qtmg.partitioning.core_partitioner import partition_orbitals
from qtmg.partitioning.overlap_addition import OverlappingPartition, add_overlap
from qtmg.partitioning.verification import verify_partition
from qtmg.partitioning.visualization import plot_overlapping_partition
from qttools import sparse, xp
from qttools.comm import comm
from qttools.profiling import Profiler
from qttools.utils.gpu_utils import (
    free_mempool,
    get_device,
    get_host,
    synchronize_device,
)
from qttools.utils.memory_utils import _get_host_meminfo
from qttools.wave_function_solver import SuperLU, cuDSS
from qttools.wave_function_solver.solver import WFSolver
from quatrex.core.config import parse_config, setup_context

# Ensure sibling generate.py is importable regardless of cwd.
_BENCHMARK_DIR = Path(__file__).resolve().parent
if str(_BENCHMARK_DIR) not in sys.path:
    sys.path.insert(0, str(_BENCHMARK_DIR))

import generate  # noqa: E402

DEFAULT_PLOT_ROOT = _BENCHMARK_DIR.parent / "dev" / "plots"


def default_solver_factory() -> Callable[[], WFSolver]:
    """Returns the default direct subdomain/coarse solver factory for the active backend."""
    return cuDSS if xp.__name__ == "cupy" else SuperLU


def to_host_sparse(mat: Any) -> Any:
    """Moves a sparse matrix to host memory (no-op on CPU)."""
    if mat is None:
        return None
    if hasattr(mat, "get"):
        return mat.get()
    return mat


def to_device_sparse(mat: Any) -> Any:
    """Moves a host sparse matrix to the active array backend (no-op on CPU)."""
    if mat is None:
        return None
    if xp.__name__ == "cupy":
        return sparse.csr_matrix(mat)
    return mat


def print_memory_usage(
    message: str | None = None,
    only_zero_rank: bool = True,
) -> None:
    """Prints CPU and GPU (including CuPy pool) memory usage for rank 0."""
    if comm.rank != 0 and only_zero_rank:
        return

    header = f"\n[Memory, rank {comm.rank}]: {message or ''}"
    lines = [header, "-" * 80]

    host_mem_free, host_mem_total = _get_host_meminfo()
    host_mem_used = host_mem_total - host_mem_free
    lines.append(f"CPU {host_mem_used / 1024**2:.2f}/{host_mem_total / 1024**2:.2f} GB")

    if xp.__name__ == "cupy":
        synchronize_device()
        gpu_mem_free, gpu_mem_total = xp.cuda.Device().mem_info
        gpu_mem_used = gpu_mem_total - gpu_mem_free
        lines.append(
            f"GPU {gpu_mem_used / 1024**3:.2f}/{gpu_mem_total / 1024**3:.2f} GB"
        )

        pool = xp.get_default_memory_pool()
        lines.append(
            f"cupy memory pool used: {pool.used_bytes() / 1024**3:.2f}/"
            f"{pool.total_bytes() / 1024**3:.2f} GB"
        )
        lines.append(
            f"cupy memory pool total: {pool.total_bytes() / 1024**3:.2f}/"
            f"{gpu_mem_total / 1024**3:.2f} GB"
        )
        lines.append(
            f"outside memory pool: {(gpu_mem_used - pool.total_bytes()) / 1024**3:.2f}/"
            f"{gpu_mem_total / 1024**3:.2f} GB"
        )

    lines.append("-" * 80 + "\n")
    print("\n".join(lines), flush=True)


def expand_lattice(device: Any, config: Any) -> np.ndarray:
    """Returns the lattice vectors spanning the full partitioned device cell."""
    lattice_vectors = np.array(device.lattice_vectors, dtype=float)
    if config.device.construct_from_unit_cell:
        transport_ind = "abc".index(config.device.transport_direction)
        lattice_vectors[:, transport_ind] *= (
            config.device.num_transport_cells
            * config.device.neighbor_cell_cutoff[transport_ind]
        )
    return lattice_vectors


def read_periodicity(config: Any) -> tuple[bool, bool, bool]:
    """Reads periodic boundary conditions from structure.xyz if available."""
    structure_file = config.input_dir / "structure.xyz"
    if not structure_file.exists():
        return (False, False, False)

    with open(structure_file, "r", encoding="utf-8") as f:
        f.readline()  # Skip atom count.
        header = f.readline()

    match = re.search(r'pbc="([^"]+)"', header)
    if match is None:
        return (False, False, False)

    pbc = tuple(val.upper() in ("T", "TRUE", "1") for val in match.group(1).split())
    if len(pbc) != 3:
        raise ValueError(f"Expected 3 pbc entries in {structure_file}, got {len(pbc)}.")
    return pbc


def infer_partitions(
    lattice_vectors: np.ndarray,
    domain_size: float,
    transport_direction: int = 0,
) -> tuple[int, int, int]:
    """Infers a 1D transport-axis partition count from target domain length."""
    length = float(np.linalg.norm(lattice_vectors[transport_direction]))
    n_splits = max(1, int(round(length / domain_size)))
    partitions = [1, 1, 1]
    partitions[transport_direction] = n_splits
    return (partitions[0], partitions[1], partitions[2])


@dataclass
class StagedDevice:
    """Host-staged device geometry, sparse systems, and RHS blocks for sweeps."""

    name: str
    plot_path: Path
    transport_direction: int
    orbital_coordinates: Any
    lattice_vectors: np.ndarray
    periodic: tuple[bool, bool, bool]
    ref_graph: Any
    energies: list[float]
    host_systems: list[Any]
    host_rhs: list[np.ndarray | None]
    h_eff_host: Any = None
    s_host: Any = None


@dataclass
class SolveResult:
    """Metrics recorded for a single energy point GMRES solve."""

    energy: float
    rhs_cols: int
    converged: bool
    chunk_iters: list[int]
    max_iters: int
    total_matvecs: int
    max_rel_res: float
    t_pre: float
    t_solve: float


def load_and_stage_device(
    device_dir: Path,
    energies: Sequence[float],
    *,
    profiler_prefix: str,
    plot_root: Path = DEFAULT_PLOT_ROOT,
    keep_h_eff_s: bool = False,
) -> tuple[StagedDevice, Profiler] | None:
    """Loads a device, configures profiling, and stages all energy systems on host.

    Parameters
    ----------
    device_dir : Path
        Path to the device directory (containing ``quatrex_config.toml``)
        or directly to the TOML config file.
    energies : Sequence[float]
        Energy points (eV) to assemble and stage.
    profiler_prefix : str
        Filename prefix for the profiler output file.
    plot_root : Path, optional
        Root output directory for plots and profiler logs.
    keep_h_eff_s : bool, optional
        If ``True``, also compute ``H_eff = H + 0.5 * (V S + S V)`` and
        stage both ``H_eff`` and ``S`` on host (for two-level coarse
        basis construction).

    Returns
    -------
    tuple[StagedDevice, Profiler] or None
        The staged device data and configured ``Profiler``, or ``None``
        if the config file does not exist.

    """
    config_path = (
        device_dir / "quatrex_config.toml" if device_dir.is_dir() else device_dir
    )
    if not config_path.exists():
        print(f"Skipping missing device config: {config_path}", flush=True)
        return None

    device_name = device_dir.name
    plot_path = plot_root / device_name
    plot_path.mkdir(parents=True, exist_ok=True)

    config = parse_config(config_path)
    setup_context(config)
    transport_direction = "abc".index(config.device.transport_direction)

    profiler = Profiler()
    profiler.set_parameters(
        print_path=plot_path / f"{profiler_prefix}_{device_name}.out",
    )

    with profiler.profile_range("generate_device", level="default"):
        h_mat, s_mat, device = generate.generate_device(config_path)

    orbital_coordinates = device.orbital_coordinates
    lattice_vectors = expand_lattice(device, config)
    periodic = read_periodicity(config)

    h_eff_host = None
    s_host = None
    if keep_h_eff_s:
        # Match generate.py: bare_system = E * S - H_eff with H_eff = H + (V S + S V) / 2.
        h_eff = h_mat + 0.5 * (
            s_mat.multiply(device.potential[:, xp.newaxis])
            + s_mat.multiply(device.potential[xp.newaxis, :])
        )
        h_eff_host = to_host_sparse(h_eff)
        s_host = to_host_sparse(s_mat)
        ref_graph = h_eff_host
        del h_eff
    else:
        ref_graph = to_host_sparse(h_mat)

    # Clear raw device matrices no longer needed after H and S are assembled.
    device.hamiltonians.clear()
    device.overlap_matrices.clear()

    energy_list = [float(e) for e in energies]
    host_systems: list[Any] = []
    host_rhs: list[np.ndarray | None] = []
    for energy in energy_list:
        _, _, full_systems, all_rhs = generate.generate_system(
            device, h_mat, s_mat, energies=[energy]
        )
        host_systems.append(to_host_sparse(full_systems[0]))
        host_rhs.append(get_host(all_rhs[0]) if all_rhs[0] is not None else None)
        del full_systems, all_rhs

    del h_mat, s_mat, device
    free_mempool()

    staged = StagedDevice(
        name=device_name,
        plot_path=plot_path,
        transport_direction=transport_direction,
        orbital_coordinates=orbital_coordinates,
        lattice_vectors=lattice_vectors,
        periodic=periodic,
        ref_graph=ref_graph,
        energies=energy_list,
        host_systems=host_systems,
        host_rhs=host_rhs,
        h_eff_host=h_eff_host,
        s_host=s_host,
    )
    return staged, profiler


def build_verified_partition(
    staged: StagedDevice,
    domain_size: float,
    overlap: float,
    *,
    save_plot: bool = True,
) -> tuple[tuple[int, int, int], OverlappingPartition]:
    """Builds, verifies, and optionally plots an overlapping orbital partition."""
    partitions = infer_partitions(
        staged.lattice_vectors,
        domain_size,
        transport_direction=staged.transport_direction,
    )
    partition = partition_orbitals(
        staged.orbital_coordinates,
        staged.lattice_vectors,
        partitions,
        periodic=staged.periodic,
    )
    overlapping = add_overlap(
        partition,
        staged.orbital_coordinates,
        staged.lattice_vectors,
        overlap_distance=overlap,
    )

    graph_dev = to_device_sparse(staged.ref_graph)
    report = verify_partition(
        overlapping,
        staged.orbital_coordinates,
        staged.lattice_vectors,
        graph=graph_dev,
        emit_warnings=True,
    )
    del graph_dev
    free_mempool()
    if not report.ok:
        raise RuntimeError(
            f"Partition verification failed for {staged.name}: {report.errors}"
        )

    if save_plot:
        fig_part = plot_overlapping_partition(
            staged.orbital_coordinates,
            staged.lattice_vectors,
            overlapping,
            path=str(
                staged.plot_path
                / f"overlapping_partition_dom{domain_size}_ov{overlap}.png"
            ),
        )
        plt.close(fig_part)

    return partitions, overlapping


def solve_energy_point(
    a_host: Any,
    rhs_host: np.ndarray,
    precond: Any,
    *,
    energy: float,
    rtol: float,
    restart: int,
    maxiter: int,
    chunk_size: int | None,
    profiler: Profiler | None = None,
    pre_label: str = "preprocess",
    log_memory: bool = False,
) -> SolveResult:
    """Preprocesses ``precond`` and solves ``A X = B`` with Block GMRES for one energy."""
    a_mat = to_device_sparse(a_host)
    rhs = get_device(rhs_host)

    if log_memory:
        print_memory_usage(
            f"Before {pre_label}, energy={energy:.3f} eV",
            only_zero_rank=True,
        )

    t0 = time.perf_counter()
    if profiler is not None:
        with profiler.profile_range(f"{pre_label}, energy={energy}", level="default"):
            precond.preprocess(a_mat)
    else:
        precond.preprocess(a_mat)
    t_pre = time.perf_counter() - t0

    if log_memory:
        print_memory_usage(
            f"After {pre_label}, energy={energy:.3f} eV",
            only_zero_rank=True,
        )

    t1 = time.perf_counter()
    if profiler is not None:
        with profiler.profile_range(f"gmres_solve, energy={energy}", level="default"):
            _, info, history, col_residuals = gmres(
                a_mat,
                rhs,
                rtol=rtol,
                restart=restart,
                maxiter=maxiter,
                M=precond,
                precond_side="right",
                debug=True,
                chunk_size=chunk_size,
            )
    else:
        _, info, history, col_residuals = gmres(
            a_mat,
            rhs,
            rtol=rtol,
            restart=restart,
            maxiter=maxiter,
            M=precond,
            precond_side="right",
            debug=True,
            chunk_size=chunk_size,
        )
    t_solve = time.perf_counter() - t1

    if log_memory:
        print_memory_usage(
            f"After GMRES solve, energy={energy:.3f} eV",
            only_zero_rank=True,
        )

    rhs_norms = xp.linalg.norm(rhs, axis=0)
    max_rel_res = float(get_host(xp.max(col_residuals / rhs_norms)))
    n_rows, n_cols = rhs.shape
    step = min(chunk_size, n_rows) if chunk_size is not None else min(n_cols, n_rows)
    chunk_bounds = _balanced_chunk_bounds(n_cols, step) if n_cols > 0 else []
    chunk_iters = [max(len(history[start]) - 1, 0) for start, _ in chunk_bounds]
    max_iters = max(chunk_iters, default=0)
    total_matvecs = sum(max(len(h) - 1, 0) for h in history)

    del a_mat, rhs, history, col_residuals
    free_mempool()

    return SolveResult(
        energy=energy,
        rhs_cols=n_cols,
        converged=(info == 0),
        chunk_iters=chunk_iters,
        max_iters=max_iters,
        total_matvecs=total_matvecs,
        max_rel_res=max_rel_res,
        t_pre=t_pre,
        t_solve=t_solve,
    )


def plot_sweep_results(
    results: Sequence[SolveResult],
    *,
    title: str,
    output_path: Path,
) -> None:
    """Plots per-chunk GMRES iterations (boxplot + scatter) and max relative residuals."""
    if not results:
        return

    valid_energies = [r.energy for r in results]
    iters_per_chunk = [r.chunk_iters for r in results]
    residuals = [r.max_rel_res for r in results]

    fig, axes = plt.subplots(2, 1, sharex=True)

    if len(valid_energies) > 1:
        e_spacing = float(np.min(np.diff(sorted(valid_energies))))
        box_width = 0.35 * e_spacing
    else:
        box_width = 0.02

    multi_positions = [
        e for e, ci in zip(valid_energies, iters_per_chunk) if len(ci) > 1
    ]
    multi_data = [ci for ci in iters_per_chunk if len(ci) > 1]
    if multi_data:
        axes[0].boxplot(
            multi_data,
            positions=multi_positions,
            widths=box_width,
            manage_ticks=False,
            showfliers=False,
            zorder=2,
        )

    medians = [float(np.median(ci)) if ci else 0.0 for ci in iters_per_chunk]
    axes[0].plot(valid_energies, medians, linestyle="--", alpha=0.5, zorder=1)
    for e, ci in zip(valid_energies, iters_per_chunk):
        axes[0].scatter([e] * len(ci), ci, color="C0", alpha=0.85, zorder=3)

    axes[0].set_ylabel("GMRES iterations / chunk")
    axes[0].set_ylim(bottom=0)
    axes[0].grid()

    axes[1].plot(valid_energies, residuals, marker="o")
    axes[1].set_xlabel("Energy (eV)")
    axes[1].set_ylabel("Max relative residual")
    axes[1].set_yscale("log")
    axes[1].grid()

    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(output_path, dpi=300)
    plt.close(fig)
