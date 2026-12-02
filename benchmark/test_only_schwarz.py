# Copyright (c) 2024-2026 ETH Zurich and the authors of the quatrex package.

"""Benchmark single-level Overlapping Schwarz + Block GMRES using qtmg."""

import sys
from collections.abc import Callable, Sequence
from pathlib import Path

import numpy as np

# Ensure sibling benchmark modules are importable regardless of cwd.
sys.path.insert(0, str(Path(__file__).resolve().parent))

from common import (
    build_verified_partition,
    default_solver_factory,
    load_and_stage_device,
    plot_sweep_results,
    solve_energy_point,
)

from qtmg.schwarz.schwarz import SchwarzPreconditioner
from qttools.utils.gpu_utils import free_mempool
from qttools.wave_function_solver.solver import WFSolver


def run_benchmark(
    device_dir: Path,
    energies: Sequence[float],
    overlap_distances: Sequence[float],
    domain_sizes: Sequence[float],
    cap_strengths: Sequence[float],
    chunk_sizes: Sequence[int | None],
    *,
    solver_factory: Callable[[], WFSolver] | None = None,
    rtol: float = 1e-6,
    restart: int = 100,
    maxiter: int = 100,
    log_memory: bool = True,
) -> None:
    """Runs the Schwarz + Block GMRES benchmark for a single device."""
    loaded = load_and_stage_device(
        device_dir,
        energies,
        profiler_prefix="only_schwarz_benchmark",
    )
    if loaded is None:
        return
    staged, profiler = loaded

    wf_solver_factory = (
        default_solver_factory() if solver_factory is None else solver_factory
    )

    for overlap in overlap_distances:
        for domain_size in domain_sizes:
            partitions, overlapping = build_verified_partition(
                staged, domain_size, overlap
            )

            for chunk_size in chunk_sizes:
                for cap_strength in cap_strengths:
                    results = []

                    with SchwarzPreconditioner(
                        overlapping,
                        wf_solver_factory,
                        cap_strength=cap_strength,
                        mode="ras",
                    ) as precond:
                        for energy, a_host, rhs_host in zip(
                            staged.energies, staged.host_systems, staged.host_rhs
                        ):
                            if a_host is None or rhs_host is None:
                                continue

                            res = solve_energy_point(
                                a_host,
                                rhs_host,
                                precond,
                                energy=energy,
                                rtol=rtol,
                                restart=restart,
                                maxiter=maxiter,
                                chunk_size=chunk_size,
                                profiler=profiler,
                                pre_label="schwarz preprocess",
                                log_memory=log_memory,
                            )

                            print(
                                f"[{staged.name}] E={res.energy:.3f} eV | "
                                f"splits={partitions} ov={overlap} cap={cap_strength} "
                                f"chunk={chunk_size} | "
                                f"rhs_cols={res.rhs_cols} converged={res.converged} "
                                f"chunk_iters={res.chunk_iters} max_iters={res.max_iters} "
                                f"matvecs={res.total_matvecs} "
                                f"max_rel_res={res.max_rel_res:.3e} "
                                f"(pre={res.t_pre:.2f}s, solve={res.t_solve:.2f}s)",
                                flush=True,
                            )
                            results.append(res)

                    free_mempool()

                    plot_sweep_results(
                        results,
                        title=(
                            f"{staged.name}: splits={partitions}, overlap={overlap} Å, "
                            f"cap={cap_strength} eV, chunk={chunk_size}"
                        ),
                        output_path=(
                            staged.plot_path
                            / f"cap_schwarz_iterations_dom{domain_size}_ov{overlap}_cap{cap_strength}_{chunk_size}.png"
                        ),
                    )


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
