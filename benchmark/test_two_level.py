# Copyright (c) 2024-2026 ETH Zurich and the authors of the quatrex package.

"""Benchmark two-level Overlapping Schwarz + Hk-GenEO Coarse + Block GMRES."""

import sys
import time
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
    to_device_sparse,
)

from qtmg.basis import (
    BasisBuilder,
    CoarsePreconditioner,
    HamiltonianOverlapProblem,
    NearestModesSelector,
    ShiftInvertEigenSolver,
)
from qtmg.pipelines import two_level_preconditioner
from qtmg.schwarz.schwarz import SchwarzPreconditioner
from qttools import xp
from qttools.utils.gpu_utils import free_mempool
from qttools.wave_function_solver.solver import WFSolver


def run_benchmark(
    device_dir: Path,
    energies: Sequence[float],
    overlap_distances: Sequence[float],
    domain_sizes: Sequence[float],
    cap_strengths: Sequence[float],
    n_modes_list: Sequence[int],
    *,
    chunk_sizes: Sequence[int | None] = (None,),
    coarse_n_modes: int | None = None,
    restrictions: Sequence[str] = ("galerkin",),
    two_level_modes: Sequence[str] = ("vcycle",),
    solver_factory: Callable[[], WFSolver] | None = None,
    rtol: float = 1e-6,
    restart: int = 100,
    maxiter: int = 100,
    log_memory: bool = False,
) -> None:
    """Runs the two-level Schwarz + Hk-GenEO Coarse + Block GMRES benchmark."""
    loaded = load_and_stage_device(
        device_dir,
        energies,
        profiler_prefix="two_level_benchmark",
        keep_h_eff_s=True,
    )
    if loaded is None:
        return
    staged, profiler = loaded

    wf_solver_factory = (
        default_solver_factory() if solver_factory is None else solver_factory
    )
    min_e, max_e = min(staged.energies), max(staged.energies)
    mid_energy = 0.5 * (min_e + max_e)
    n_coarse_keep = (
        max(max(n_modes_list, default=0) * 4, 200)
        if coarse_n_modes is None
        else coarse_n_modes
    )

    for overlap in overlap_distances:
        for domain_size in domain_sizes:
            partitions, overlapping = build_verified_partition(
                staged, domain_size, overlap
            )

            # Solve the local (H_eff, S) generalized eigenproblems once per partition,
            # keeping a coarse-grained subset of modes around the energy sweep midpoint
            # so the cached LocalSpectrum stays bounded in memory while supporting reuse.
            h_eff_dev = to_device_sparse(staged.h_eff_host)
            s_dev = to_device_sparse(staged.s_host)

            t_spec0 = time.perf_counter()
            builder = BasisBuilder(
                overlapping,
                HamiltonianOverlapProblem(h_eff_dev, s_dev),
                ShiftInvertEigenSolver(
                    wf_solver_factory,
                    shift=mid_energy,
                    n_modes=n_coarse_keep,
                ),
            )
            builder.compute_spectrum()
            t_spec = time.perf_counter() - t_spec0

            del h_eff_dev, s_dev
            free_mempool()

            print(
                f"[{staged.name}] Computed local spectrum on {overlapping.n_domains} "
                f"domains (splits={partitions}, ov={overlap} Å, "
                f"coarse_n_modes={n_coarse_keep}) in {t_spec:.2f}s",
                flush=True,
            )

            all_eigs = xp.concatenate(builder._spectrum.eigenvalues)
            min_coarse_eig = float(xp.real(xp.min(all_eigs)))
            max_coarse_eig = float(xp.real(xp.max(all_eigs)))
            print(
                f"[{staged.name}] Coarse eigenvalue range: "
                f"[{min_coarse_eig:.3e}, {max_coarse_eig:.3e}]",
                flush=True,
            )
            if min_coarse_eig > max_e or max_coarse_eig < min_e:
                raise RuntimeError(
                    f"Coarse eigenvalue range [{min_coarse_eig:.3e}, {max_coarse_eig:.3e}] "
                    f"does not cover energy sweep range [{min_e:.3e}, {max_e:.3e}]"
                )

            for chunk_size in chunk_sizes:
                for cap_strength in cap_strengths:
                    with SchwarzPreconditioner(
                        overlapping,
                        wf_solver_factory,
                        cap_strength=cap_strength,
                        mode="ras",
                    ) as schwarz:
                        for n_modes in n_modes_list:
                            for restriction in restrictions:
                                for two_level_mode in two_level_modes:
                                    results = []

                                    for energy, a_host, rhs_host in zip(
                                        staged.energies,
                                        staged.host_systems,
                                        staged.host_rhs,
                                    ):
                                        if a_host is None or rhs_host is None:
                                            continue

                                        t_b0 = time.perf_counter()
                                        basis = builder.build(
                                            selector=NearestModesSelector(
                                                target_energy=energy,
                                                n_modes=n_modes,
                                            )
                                        )
                                        t_basis = time.perf_counter() - t_b0

                                        coarse = CoarsePreconditioner(
                                            basis,
                                            wf_solver_factory,
                                            restriction=restriction,
                                        )
                                        precond = two_level_preconditioner(
                                            schwarz,
                                            coarse,
                                            mode=two_level_mode,
                                        )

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
                                            pre_label="two_level preprocess",
                                            log_memory=log_memory,
                                        )

                                        print(
                                            f"[{staged.name}] E={res.energy:.3f} eV | "
                                            f"splits={partitions} ov={overlap} "
                                            f"cap={cap_strength} chunk={chunk_size} "
                                            f"n_modes={n_modes} n_coarse={basis.n_coarse} "
                                            f"restr={restriction} 2lvl={two_level_mode} | "
                                            f"rhs_cols={res.rhs_cols} "
                                            f"converged={res.converged} "
                                            f"chunk_iters={res.chunk_iters} "
                                            f"max_iters={res.max_iters} "
                                            f"matvecs={res.total_matvecs} "
                                            f"max_rel_res={res.max_rel_res:.3e} "
                                            f"(basis={t_basis:.2f}s, pre={res.t_pre:.2f}s, "
                                            f"solve={res.t_solve:.2f}s)",
                                            flush=True,
                                        )
                                        results.append(res)

                                        del precond, coarse, basis
                                        free_mempool()

                                    plot_sweep_results(
                                        results,
                                        title=(
                                            f"{staged.name}: splits={partitions}, "
                                            f"overlap={overlap} Å, cap={cap_strength} eV, "
                                            f"chunk={chunk_size}, n_modes={n_modes}, "
                                            f"{restriction}/{two_level_mode}"
                                        ),
                                        output_path=(
                                            staged.plot_path
                                            / (
                                                f"two_level_iterations_dom{domain_size}"
                                                f"_ov{overlap}_cap{cap_strength}"
                                                f"_m{n_modes}_{restriction}"
                                                f"_{two_level_mode}_{chunk_size}.png"
                                            )
                                        ),
                                    )

                    free_mempool()


if __name__ == "__main__":
    test_device_paths = [
        Path(
            "/ritom/scratch/cscs/amaeder/tests_with_jiang/iterative_quatrex/examples/cp2k/graphene/qtbm"
        ),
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
            overlap_distances=[13.0],
            domain_sizes=[20.0],
            cap_strengths=[0.5],
            n_modes_list=[50],
            chunk_sizes=[None],
            restrictions=["galerkin"],
            two_level_modes=["vcycle"],
        )
