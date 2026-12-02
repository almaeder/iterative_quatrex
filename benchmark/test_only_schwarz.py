# Copyright (c) 2024-2026 ETH Zurich and the authors of the quatrex package.

"""Benchmark single-level Overlapping Schwarz + Block GMRES using qtmg."""

import re
import sys
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

# Ensure sibling generate.py in tmp/ is importable regardless of cwd.
sys.path.insert(0, str(Path(__file__).resolve().parent))
import os

import generate

from qtmg.gmres.gmres import gmres
from qtmg.partitioning.core_partitioner import partition_orbitals
from qtmg.partitioning.overlap_addition import add_overlap
from qtmg.partitioning.verification import verify_partition
from qtmg.partitioning.visualization import plot_overlapping_partition
from qtmg.schwarz.schwarz import SchwarzPreconditioner
from qttools import sparse, xp
from qttools.comm import comm
from qttools.profiling import Profiler
from qttools.utils.gpu_utils import (
    free_mempool,
    get_device,
    get_host,
    synchronize_device,
)
from qttools.wave_function_solver import cuDSS
from quatrex.core.config import parse_config, setup_context


def _to_host_sparse(mat):
    """Moves a sparse matrix to host memory (no-op on CPU)."""
    if mat is None:
        return None
    if hasattr(mat, "get"):
        return mat.get()
    return mat


def _to_device_sparse(mat):
    """Moves a host sparse matrix to the active array backend (no-op on CPU)."""
    if mat is None:
        return None
    if xp.__name__ == "cupy":
        return sparse.csr_matrix(mat)
    return mat


def _expand_lattice(device, config) -> np.ndarray:
    """Returns the lattice vectors spanning the full partitioned device cell."""
    lattice_vectors = np.array(device.lattice_vectors, dtype=float)
    if config.device.construct_from_unit_cell:
        transport_ind = "abc".index(config.device.transport_direction)
        lattice_vectors[:, transport_ind] *= (
            config.device.num_transport_cells
            * config.device.neighbor_cell_cutoff[transport_ind]
        )
    return lattice_vectors


def _read_periodicity(config) -> tuple[bool, bool, bool]:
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


def _infer_partitions(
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


def _get_host_meminfo() -> tuple[float, float]:
    """Gets the total and free system memory in kB.

    Returns
    -------
    mem_free: float
        The free system memory in kB. Can be NaN if the information is
        not available.
    mem_total: float
        The total available system memory in kB. Can be NaN if the
        information is not available.

    """
    mem_total = float("nan")
    mem_free = float("nan")

    # Check whether /proc/meminfo is available and readable
    if not os.path.exists("/proc/meminfo") or not os.access("/proc/meminfo", os.R_OK):
        return mem_free, mem_total

    with open("/proc/meminfo", "r") as f:
        for line in f:
            if line.startswith("MemTotal:"):
                # The line looks like: "MemTotal:       16367432 kB"
                mem_total = float(line.split()[1])
            elif line.startswith("MemFree:"):
                # The line looks like: "MemFree:    8134524 kB"
                mem_free = float(line.split()[1])

    return mem_free, mem_total


def print_memory_usage(message: str | None = None, only_zero_rank: bool = True) -> None:
    """Print CPU/GPU memory usage for rank 0.

    Parameters
    ----------
    message: str | None, optional
        An optional message to print before the memory usage
        information.
    only_zero_rank: bool, optional
        If True, only print the memory usage for rank 0. If False, print
        the memory usage for all ranks.

    """
    if comm.rank != 0 and only_zero_rank:
        return

    if message is None:
        message = ""

    message = f"\n[Memory, rank {comm.rank}]: " + message

    message += "\n" + "-" * 80

    host_mem_free, host_mem_total = _get_host_meminfo()
    host_mem_used = host_mem_total - host_mem_free
    message += f"\nCPU {host_mem_used/1024**2:.2f}/{host_mem_total/1024**2:.2f} GB"

    if xp.__name__ == "cupy":
        synchronize_device()
        gpu_mem_free, gpu_mem_total = xp.cuda.Device().mem_info
        gpu_mem_used = gpu_mem_total - gpu_mem_free

        message += f"\nGPU {gpu_mem_used/1024**3:.2f}/{gpu_mem_total/1024**3:.2f} GB"

        pool = xp.get_default_memory_pool()
        message += f"\ncupy memory pool used: {pool.used_bytes()/1024**3:.2f}/{pool.total_bytes()/1024**3:.2f} GB"
        message += f"\ncupy memory pool total: {pool.total_bytes()/1024**3:.2f}/{gpu_mem_total/1024**3:.2f} GB"
        message += f"\noutside memory pool: {(gpu_mem_used - pool.total_bytes())/1024**3:.2f}/{gpu_mem_total/1024**3:.2f} GB"

    message += "\n" + "-" * 80 + "\n"

    print(message, flush=True)


def run_benchmark(
    device_dir: Path,
    energies: list[float],
    overlap_distances: list[float],
    domain_sizes: list[float],
    cap_strengths: list[float],
    chunk_sizes: list[float],
    *,
    rtol: float = 1e-6,
    restart: int = 100,
    maxiter: int = 100,
) -> None:
    """Runs the Schwarz + Block GMRES benchmark for a single device."""
    config_path = (
        device_dir / "quatrex_config.toml" if device_dir.is_dir() else device_dir
    )
    if not config_path.exists():
        print(f"Skipping missing device config: {config_path}", flush=True)
        return

    plot_path = (
        Path("/ritom/scratch/cscs/amaeder/tests_with_jiang/iterative_quatrex/dev/plots")
        / device_dir.name
    )
    plot_path.mkdir(parents=True, exist_ok=True)

    config = parse_config(config_path)
    setup_context(config)
    transport_direction = "abc".index(config.device.transport_direction)

    H, S, device = generate.generate_device(config_path)

    profiler = Profiler()
    profiler.set_parameters(
        print_path=plot_path / f"only_schwarz_benchmark_{device_dir.name}.out",
    )

    orbital_coordinates = device.orbital_coordinates
    lattice_vectors = _expand_lattice(device, config)
    periodic = _read_periodicity(config)

    # Clear raw device matrices no longer needed after H and S are assembled.
    device.hamiltonians.clear()
    device.overlap_matrices.clear()

    # Generate systems one energy at a time and stage on host to free GPU memory.
    host_systems = []
    host_rhs = []
    for energy in energies:
        _, _, full_systems, all_rhs = generate.generate_system(
            device, H, S, energies=[energy]
        )
        host_systems.append(_to_host_sparse(full_systems[0]))
        host_rhs.append(get_host(all_rhs[0]) if all_rhs[0] is not None else None)
        del full_systems, all_rhs

    ref_graph = _to_host_sparse(H)
    del H, S, device
    free_mempool()

    for overlap in overlap_distances:
        for domain_size in domain_sizes:
            partitions = _infer_partitions(
                lattice_vectors, domain_size, transport_direction=transport_direction
            )
            partition = partition_orbitals(
                orbital_coordinates,
                lattice_vectors,
                partitions,
                periodic=periodic,
            )
            overlapping = add_overlap(
                partition,
                orbital_coordinates,
                lattice_vectors,
                overlap_distance=overlap,
            )

            graph_dev = _to_device_sparse(ref_graph)
            report = verify_partition(
                overlapping,
                orbital_coordinates,
                lattice_vectors,
                graph=graph_dev,
                emit_warnings=True,
            )
            del graph_dev
            free_mempool()
            if not report.ok:
                raise RuntimeError(
                    f"Partition verification failed for {device_dir.name}: {report.errors}"
                )

            fig_part = plot_overlapping_partition(
                orbital_coordinates,
                lattice_vectors,
                overlapping,
                path=str(
                    plot_path
                    / f"overlapping_partition_dom{domain_size}_ov{overlap}.png"
                ),
            )
            plt.close(fig_part)
            for chunk_size in chunk_sizes:
                for cap_strength in cap_strengths:
                    valid_energies = []
                    iters = []
                    residuals = []

                    with SchwarzPreconditioner(
                        overlapping,
                        cuDSS,
                        cap_strength=cap_strength,
                        mode="ras",
                    ) as precond:
                        for energy, a_host, rhs_host in zip(
                            energies, host_systems, host_rhs
                        ):
                            if a_host is None or rhs_host is None:
                                continue

                            a_mat = _to_device_sparse(a_host)
                            rhs = get_device(rhs_host)

                            print_memory_usage(
                                f"Before Schwarz preprocessing, energy={energy:.3f} eV",
                                only_zero_rank=True,
                            )

                            t0 = time.perf_counter()
                            with profiler.profile_range(
                                f"schwarz preprocess, energy={energy}", level="default"
                            ):
                                precond.preprocess(a_mat)
                            t_pre = time.perf_counter() - t0

                            print_memory_usage(
                                f"After Schwarz preprocessing, energy={energy:.3f} eV",
                                only_zero_rank=True,
                            )

                            t1 = time.perf_counter()
                            with profiler.profile_range(
                                f"gmres_solve, energy={energy}", level="default"
                            ):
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

                            print_memory_usage(
                                f"After GMRES solve, energy={energy:.3f} eV",
                                only_zero_rank=True,
                            )

                            rhs_norms = xp.linalg.norm(rhs, axis=0)
                            max_rel_res = float(
                                get_host(xp.max(col_residuals / rhs_norms))
                            )
                            n_iter = max((len(h) for h in history), default=0)

                            print(
                                f"[{device_dir.name}] E={energy:.3f} eV | "
                                f"splits={partitions} ov={overlap} cap={cap_strength} | "
                                f"rhs_cols={rhs.shape[1]} converged={info == 0} iters={n_iter} "
                                f"max_rel_res={max_rel_res:.3e} "
                                f"(pre={t_pre:.2f}s, solve={t_solve:.2f}s)",
                                flush=True,
                            )

                            valid_energies.append(energy)
                            iters.append(n_iter)
                            residuals.append(max_rel_res)

                            del a_mat, rhs, history, col_residuals
                            free_mempool()

                    free_mempool()

                    if not valid_energies:
                        continue

                    fig, axes = plt.subplots(2, 1, sharex=True)
                    axes[0].plot(valid_energies, iters, marker="o")
                    axes[0].set_ylabel("GMRES iterations")
                    axes[0].set_ylim(bottom=0)
                    axes[0].grid()

                    axes[1].plot(valid_energies, residuals, marker="o")
                    axes[1].set_xlabel("Energy (eV)")
                    axes[1].set_ylabel("Max relative residual")
                    axes[1].set_yscale("log")
                    axes[1].grid()

                    fig.suptitle(
                        f"{device_dir.name}: splits={partitions}, overlap={overlap} Å, "
                        f"cap={cap_strength} eV"
                    )
                    fig.tight_layout()
                    fig.savefig(
                        plot_path
                        / f"cap_schwarz_iterations_dom{domain_size}_ov{overlap}_cap{cap_strength}_{chunk_size}.png",
                        dpi=300,
                    )
                    plt.close(fig)


if __name__ == "__main__":
    test_device_paths = [
        # Path(
        #     "/ritom/scratch/cscs/amaeder/tests_with_jiang/iterative_quatrex/examples/cp2k/graphene/qtbm"
        # ),
        Path(
            "/capstor/store/cscs/pasc/c33/iterative_solver_investigation/data/device_MoS2HfO2_2808a_29088o"
        ),
        # Path(
        #     "/capstor/store/cscs/pasc/c33/iterative_solver_investigation/data/device_MoS2HfO2_9072a_78912o"
        # ),
        # Path(
        #     "/capstor/store/cscs/pasc/c33/iterative_solver_investigation/data/device_MoS2HfO2_21600a_178560o"
        # ),
    ]

    test_energies = [float(e) for e in np.linspace(0.6, 1, 10)]

    for path in test_device_paths:
        run_benchmark(
            path,
            energies=test_energies,
            overlap_distances=[5.0, 1.0],
            domain_sizes=[25.0],
            cap_strengths=[0.0, 0.125, 0.5],
            chunk_sizes=[None, 20],
        )
