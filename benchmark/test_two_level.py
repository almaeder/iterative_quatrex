# Copyright (c) 2024-2026 ETH Zurich and the authors of the quatrex package.

"""Benchmark two-level Overlapping Schwarz + Hk-GenEO Coarse + Block GMRES (serial & distributed)."""

import argparse
import sys
import time
from collections.abc import Callable, Sequence
from pathlib import Path

import numpy as np

# Ensure sibling benchmark modules are importable regardless of cwd.
sys.path.insert(0, str(Path(__file__).resolve().parent))

from common import (
    DEFAULT_OUTPUT_ROOT,
    TwoLevelBenchmarkRow,
    append_two_level_result_csv,
    build_verified_partition,
    default_solver_factory,
    max_time_across_ranks,
    prepare_rhs_for_precond,
    print_memory_usage,
    solve_energy_point,
    sync_and_barrier,
    timed_analyze,
    timed_factorize,
)
from generate import BenchmarkSystem
from plot_results import format_obc_tag, format_schwarz_options_tag, generate_plots

from qtmg.basis import (
    BasisBuilder,
    CoarsePreconditioner,
    HamiltonianOverlapProblem,
    LocalSpectrum,
    NearestModesSelector,
    ShiftInvertEigenSolver,
)
from qtmg.pipelines import two_level_preconditioner
from qtmg.schwarz.schwarz import SchwarzPreconditioner
from qttools import xp
from qttools.comm import comm
from qttools.comm.comm import _SubCommunicator
from qttools.profiling import Profiler
from qttools.utils.gpu_utils import free_mempool, get_host
from qttools.wave_function_solver.solver import WFSolver


def _parse_chunk_size(val: str) -> int | None:
    if val.strip().lower() in ("none", "all", "0"):
        return None
    return int(val)


def _global_eigenvalue_range(
    spectrum: LocalSpectrum,
    subcomm: _SubCommunicator | None = None,
) -> tuple[float, float]:
    """Computes the global [min, max] real eigenvalue range across all ranks."""
    non_empty = [e for e in spectrum.eigenvalues if e.size > 0]
    if non_empty:
        all_eigs = xp.real(xp.concatenate(non_empty))
        local_min = float(get_host(xp.min(all_eigs)))
        local_max = float(get_host(xp.max(all_eigs)))
    else:
        local_min = float("inf")
        local_max = float("-inf")

    if subcomm is None or subcomm.size == 1:
        return local_min, local_max

    min_in = np.array([local_min], dtype=np.float64)
    min_out = np.zeros_like(min_in)
    subcomm.all_reduce(min_in, min_out, op="min", backend="device_mpi")

    max_in = np.array([local_max], dtype=np.float64)
    max_out = np.zeros_like(max_in)
    subcomm.all_reduce(max_in, max_out, op="max", backend="device_mpi")

    return float(min_out[0]), float(max_out[0])


def run_benchmark(
    device_dir: Path,
    energies: Sequence[float],
    overlap_distances: Sequence[float],
    domain_sizes: Sequence[float],
    cap_strengths: Sequence[float],
    n_modes_list: Sequence[int],
    chunk_sizes: Sequence[int | None] = (None,),
    *,
    coarse_n_modes: int | None = None,
    restrictions: Sequence[str] = ("galerkin",),
    two_level_modes: Sequence[str] = ("vcycle",),
    low_rank_obc: bool | None = None,
    solver_factory: Callable[[], WFSolver] | None = None,
    output_dir: Path = DEFAULT_OUTPUT_ROOT,
    csv_path: Path | None = None,
    rtol: float = 1e-6,
    restart: int = 100,
    maxiter: int = 100,
    reanalyze: bool = False,
    n_samples: int = 1,
    warmup: bool = False,
    save_plots: bool = True,
    save_partition_plots: bool = True,
    log_memory: bool = False,
) -> Path | None:
    """Runs the distributed two-level Schwarz + Hk-GenEO + Block GMRES benchmark.

    Parameters
    ----------
    device_dir : Path
        Path to the device directory (containing ``quatrex_config.toml``)
        or directly to the TOML config file.
    energies : Sequence[float]
        Energy points (eV) to assemble and solve on the fly.
    overlap_distances : Sequence[float]
        Overlap distances (in Angstrom) to sweep.
    domain_sizes : Sequence[float]
        Target transport-axis subdomain lengths (in Angstrom) to sweep.
    cap_strengths : Sequence[float]
        Quadratic CAP strengths (eV) to sweep.
    n_modes_list : Sequence[int]
        Number of selected coarse modes per domain to sweep.
    chunk_sizes : Sequence[int | None], optional
        Block GMRES RHS chunk sizes (``None`` solves all columns at once).
    coarse_n_modes : int, optional
        Number of local eigenmodes computed per domain around the energy
        sweep midpoint. Defaults to ``max(max(n_modes_list) * 4, 200)``.
    restrictions : Sequence[str], optional
        Coarse restriction modes (``"galerkin"``, ``"transpose"``,
        ``"least_squares"``).
    two_level_modes : Sequence[str], optional
        Two-level composition modes (``"vcycle"``, ``"multiplicative"``,
        ``"coarse_first"``, ``"additive"``).
    low_rank_obc : bool, optional
        If provided, overrides ``config.qtbm.low_rank_obc``.
    solver_factory : Callable[[], WFSolver], optional
        Factory returning subdomain and coarse direct solvers. Defaults to
        ``cuDSS`` on CuPy and ``SuperLU`` on NumPy.
    output_dir : Path, optional
        Root output directory for CSV results, partition plots, and profiler
        logs (never writes into the device directory).
    csv_path : Path, optional
        Explicit path for the output CSV file. Defaults to a descriptive
        filename under ``output_dir / device_name``.
    rtol : float, optional
        Relative GMRES convergence tolerance.
    restart : int, optional
        GMRES restart parameter.
    maxiter : int, optional
        Maximum number of GMRES outer cycles.
    reanalyze : bool, optional
        If ``True``, resets the two-level preconditioner before every sample
        at every energy point so both Schwarz and coarse ``analyze()`` are
        timed every time. If ``False`` (default), mirrors ``QTBM`` by reusing
        Schwarz symbolic analysis across energies while analyzing each newly
        built coarse operator.
    n_samples : int, optional
        Number of timed repetitions for analysis, factorization, and GMRES
        solves. Default is ``1``.
    warmup : bool, optional
        If ``True``, performs one untimed warmup analyze + factorize + solve
        using temporary preconditioners on the first valid energy point.
    save_plots : bool, optional
        If ``True`` (default), generates iteration and timing plots on rank 0
        into ``output_dir / device_name / "plots"`` at the end of the run.
    save_partition_plots : bool, optional
        Whether to save overlapping partition visualization PNGs on rank 0.
    log_memory : bool, optional
        Whether to print host/GPU memory usage around solves.

    Returns
    -------
    Path or None
        Path to the written CSV file, or ``None`` if the device config does
        not exist.

    """
    device_dir = Path(device_dir)
    config_path = (
        device_dir / "quatrex_config.toml" if device_dir.is_dir() else device_dir
    )
    if not config_path.exists():
        if comm.rank == 0:
            print(f"Skipping missing device config: {config_path}", flush=True)
        return None

    if n_samples < 1:
        raise ValueError(f"n_samples must be >= 1, got {n_samples}.")

    energy_list = [float(e) for e in energies]
    if not energy_list:
        raise ValueError("energies must be a non-empty sequence.")

    system = BenchmarkSystem.from_config(device_dir, low_rank_obc=low_rank_obc)
    subcomm = system.comm
    backend = xp.__name__

    device_out_dir = Path(output_dir) / system.name
    if comm.rank == 0:
        device_out_dir.mkdir(parents=True, exist_ok=True)
    sync_and_barrier(subcomm)

    obc_tag = format_obc_tag(low_rank_obc=system.low_rank_obc)
    run_tag = format_schwarz_options_tag(
        backend=backend,
        n_ranks=subcomm.size,
        low_rank_obc=system.low_rank_obc,
        domain_size=[float(d) for d in domain_sizes],
        overlap=[float(o) for o in overlap_distances],
        cap_strength=[float(c) for c in cap_strengths],
        chunk_size=list(chunk_sizes),
        rtol=rtol,
        restart=restart,
        maxiter=maxiter,
        reanalyze=reanalyze,
        is_two_level=True,
        n_modes=[int(m) for m in n_modes_list],
        restriction=list(restrictions),
        two_level_mode=list(two_level_modes),
    )
    if csv_path is None:
        csv_path = device_out_dir / f"two_level_{system.name}_{run_tag}.csv"
    else:
        csv_path = Path(csv_path)

    profiler = Profiler()
    profiler.set_parameters(
        print_path=device_out_dir / f"two_level_benchmark_{system.name}_{run_tag}.out",
    )

    wf_solver_factory = (
        default_solver_factory() if solver_factory is None else solver_factory
    )

    min_e, max_e = min(energy_list), max(energy_list)
    mid_energy = 0.5 * (min_e + max_e)
    n_coarse_keep = (
        max(max(n_modes_list, default=0) * 4, 200)
        if coarse_n_modes is None
        else int(coarse_n_modes)
    )

    # Build and verify all (overlap, domain_size) partitions and redistributors once.
    partition_configs = []
    for overlap in overlap_distances:
        for domain_size in domain_sizes:
            partitions, overlapping, redistributor = build_verified_partition(
                system,
                domain_size,
                overlap,
                save_plot=save_partition_plots,
                plot_path=device_out_dir,
            )
            partition_configs.append(
                (overlap, domain_size, partitions, overlapping, redistributor)
            )

    warmed_up = not warmup

    for (
        overlap,
        domain_size,
        partitions,
        overlapping,
        redistributor,
    ) in partition_configs:
        # Solve local (H_eff, S) generalized eigenproblems once per partition.
        h_eff, s_mat = system.assemble_h_eff_and_s()
        sync_and_barrier(subcomm)
        t_spec0 = time.perf_counter()
        with profiler.profile_range(
            f"basis spectrum, splits={partitions}, ov={overlap}",
            level="default",
            comm=subcomm,
        ):
            builder = BasisBuilder(
                overlapping,
                HamiltonianOverlapProblem(h_eff, s_mat, redistributor=redistributor),
                ShiftInvertEigenSolver(
                    wf_solver_factory,
                    shift=mid_energy,
                    n_modes=n_coarse_keep,
                ),
                redistributor=redistributor,
            )
            spectrum = builder.compute_spectrum()
        sync_and_barrier(subcomm)
        t_spectrum = max_time_across_ranks(time.perf_counter() - t_spec0, subcomm)

        del h_eff, s_mat
        free_mempool()

        min_coarse_eig, max_coarse_eig = _global_eigenvalue_range(spectrum, subcomm)
        if comm.rank == 0:
            print(
                f"[{system.name} | {backend} r={subcomm.size} obc={obc_tag}] "
                f"Computed local spectrum on {overlapping.n_domains} domains "
                f"(splits={partitions}, ov={overlap} Å, "
                f"coarse_n_modes={n_coarse_keep}) in {t_spectrum:.2f}s; "
                f"eigenvalue range: [{min_coarse_eig:.3e}, {max_coarse_eig:.3e}]",
                flush=True,
            )
        if min_coarse_eig > max_e or max_coarse_eig < min_e:
            raise RuntimeError(
                f"Coarse eigenvalue range [{min_coarse_eig:.3e}, {max_coarse_eig:.3e}] "
                f"does not cover energy sweep range [{min_e:.3e}, {max_e:.3e}]"
            )

        for cap_strength in cap_strengths:
            cap_val = float(cap_strength)
            precond_is_complex = (cap_val != 0.0) or (not system.system_matrix_is_real)
            precond_dtype = xp.complex128 if precond_is_complex else xp.float64

            with SchwarzPreconditioner(
                overlapping,
                wf_solver_factory,
                cap_strength=cap_val,
                mode="ras",
                dtype=precond_dtype,
                redistributor=redistributor,
            ) as schwarz:
                for energy in energy_list:
                    sync_and_barrier(subcomm)
                    t_asm0 = time.perf_counter()
                    with system.assemble_energy(energy) as (a_mat, rhs):
                        sync_and_barrier(subcomm)
                        t_assemble = max_time_across_ranks(
                            time.perf_counter() - t_asm0, subcomm
                        )

                        if a_mat is None or rhs is None:
                            continue

                        rhs_work = prepare_rhs_for_precond(
                            rhs,
                            system_matrix_is_real=system.system_matrix_is_real,
                            precond_is_complex=precond_is_complex,
                        )

                        if not warmed_up:
                            w_basis = builder.build(
                                selector=NearestModesSelector(
                                    target_energy=energy,
                                    n_modes=int(n_modes_list[0]),
                                )
                            )
                            with (
                                SchwarzPreconditioner(
                                    overlapping,
                                    wf_solver_factory,
                                    cap_strength=cap_val,
                                    mode="ras",
                                    dtype=precond_dtype,
                                    redistributor=redistributor,
                                ) as w_schwarz,
                                CoarsePreconditioner(
                                    w_basis,
                                    wf_solver_factory,
                                    restriction=restrictions[0],
                                    dtype=precond_dtype,
                                ) as w_coarse,
                            ):
                                w_precond = two_level_preconditioner(
                                    w_schwarz,
                                    w_coarse,
                                    mode=two_level_modes[0],
                                    dtype=precond_dtype,
                                )
                                w_precond.analyze(a_mat)
                                w_precond.factorize(a_mat)
                                solve_energy_point(
                                    a_mat,
                                    rhs_work,
                                    w_precond,
                                    energy=energy,
                                    n_global_rows=system.n_orbitals,
                                    subcomm=subcomm,
                                    rtol=rtol,
                                    restart=min(restart, 5),
                                    maxiter=1,
                                    chunk_size=chunk_sizes[0],
                                    t_pre=0.0,
                                    t_assemble=0.0,
                                    recover_system=(
                                        system if system.low_rank_obc else None
                                    ),
                                )
                            del w_basis
                            free_mempool()
                            sync_and_barrier(subcomm)
                            warmed_up = True

                        for n_modes in n_modes_list:
                            sync_and_barrier(subcomm)
                            t_b0 = time.perf_counter()
                            with profiler.profile_range(
                                f"basis build, energy={energy}, n_modes={n_modes}",
                                level="default",
                                comm=subcomm,
                            ):
                                basis = builder.build(
                                    selector=NearestModesSelector(
                                        target_energy=energy,
                                        n_modes=int(n_modes),
                                    )
                                )
                            sync_and_barrier(subcomm)
                            t_basis = max_time_across_ranks(
                                time.perf_counter() - t_b0, subcomm
                            )

                            for restriction in restrictions:
                                with CoarsePreconditioner(
                                    basis,
                                    wf_solver_factory,
                                    restriction=restriction,
                                    dtype=precond_dtype,
                                ) as coarse:
                                    for two_level_mode in two_level_modes:
                                        precond = two_level_preconditioner(
                                            schwarz,
                                            coarse,
                                            mode=two_level_mode,
                                            dtype=precond_dtype,
                                        )

                                        if log_memory:
                                            print_memory_usage(
                                                f"Before two-level analyze/factorize, "
                                                f"E={energy:.3f} eV",
                                                only_zero_rank=True,
                                            )

                                        analyze_times: list[float] | None = None
                                        schwarz_analyzed_here = False
                                        if not reanalyze and not schwarz.is_analyzed:
                                            schwarz_analyzed_here = True
                                            analyze_times = []
                                            for sample_idx in range(n_samples):
                                                if sample_idx > 0:
                                                    precond.reset()
                                                t_an = timed_analyze(
                                                    precond,
                                                    a_mat,
                                                    subcomm=subcomm,
                                                    profiler=profiler,
                                                    label=f"two_level analyze, energy={energy}",
                                                )
                                                analyze_times.append(t_an)
                                        elif not reanalyze and not coarse.is_analyzed:
                                            # Reuse Schwarz symbolic analysis; analyze the new coarse matrix.
                                            analyze_times = []
                                            for sample_idx in range(n_samples):
                                                if sample_idx > 0:
                                                    coarse.reset()
                                                t_an = timed_analyze(
                                                    coarse,
                                                    a_mat,
                                                    subcomm=subcomm,
                                                    profiler=profiler,
                                                    label=f"coarse analyze, energy={energy}",
                                                )
                                                analyze_times.append(t_an)

                                        for sample_idx in range(n_samples):
                                            if reanalyze:
                                                if precond.is_analyzed:
                                                    precond.reset()
                                                t_analyze = timed_analyze(
                                                    precond,
                                                    a_mat,
                                                    subcomm=subcomm,
                                                    profiler=profiler,
                                                    label=f"two_level analyze, energy={energy}",
                                                )
                                                did_analyze = True
                                            elif analyze_times is not None:
                                                t_analyze = analyze_times[sample_idx]
                                                did_analyze = schwarz_analyzed_here
                                            else:
                                                t_analyze = 0.0
                                                did_analyze = False

                                            t_factorize = timed_factorize(
                                                precond,
                                                a_mat,
                                                subcomm=subcomm,
                                                profiler=profiler,
                                                label=f"two_level factorize, energy={energy}",
                                            )
                                            t_pre = t_analyze + t_factorize

                                            if log_memory and sample_idx == 0:
                                                print_memory_usage(
                                                    f"After two-level factorize, "
                                                    f"E={energy:.3f} eV",
                                                    only_zero_rank=True,
                                                )

                                            for chunk_size in chunk_sizes:
                                                res = solve_energy_point(
                                                    a_mat,
                                                    rhs_work,
                                                    precond,
                                                    energy=energy,
                                                    n_global_rows=system.n_orbitals,
                                                    subcomm=subcomm,
                                                    rtol=rtol,
                                                    restart=restart,
                                                    maxiter=maxiter,
                                                    chunk_size=chunk_size,
                                                    t_pre=t_pre,
                                                    t_analyze=t_analyze,
                                                    t_factorize=t_factorize,
                                                    reanalyzed=did_analyze,
                                                    t_assemble=t_assemble,
                                                    recover_system=(
                                                        system
                                                        if system.low_rank_obc
                                                        else None
                                                    ),
                                                    profiler=profiler,
                                                    log_memory=log_memory
                                                    and sample_idx == 0,
                                                )

                                                row = TwoLevelBenchmarkRow(
                                                    device=system.name,
                                                    backend=backend,
                                                    n_ranks=subcomm.size,
                                                    low_rank_obc=system.low_rank_obc,
                                                    matrix_dtype=str(
                                                        xp.dtype(a_mat.dtype)
                                                    ),
                                                    precond_dtype=str(
                                                        xp.dtype(precond_dtype)
                                                    ),
                                                    energy=res.energy,
                                                    sample=sample_idx,
                                                    reanalyzed=res.reanalyzed,
                                                    domain_size=float(domain_size),
                                                    overlap=float(overlap),
                                                    partitions="x".join(
                                                        str(p) for p in partitions
                                                    ),
                                                    n_domains=overlapping.n_domains,
                                                    cap_strength=cap_val,
                                                    n_modes=int(n_modes),
                                                    n_coarse=basis.n_coarse,
                                                    restriction=str(restriction),
                                                    two_level_mode=str(two_level_mode),
                                                    chunk_size=(
                                                        "None"
                                                        if chunk_size is None
                                                        else str(chunk_size)
                                                    ),
                                                    rhs_cols=res.rhs_cols,
                                                    converged=res.converged,
                                                    chunk_iters=";".join(
                                                        str(i) for i in res.chunk_iters
                                                    ),
                                                    max_iters=res.max_iters,
                                                    total_matvecs=res.total_matvecs,
                                                    max_rel_res=res.max_rel_res,
                                                    t_spectrum=t_spectrum,
                                                    t_basis=t_basis,
                                                    t_assemble=res.t_assemble,
                                                    t_analyze=res.t_analyze,
                                                    t_factorize=res.t_factorize,
                                                    t_pre=res.t_pre,
                                                    t_solve=res.t_solve,
                                                    t_woodbury=res.t_woodbury,
                                                    rtol=rtol,
                                                    restart=restart,
                                                    maxiter=maxiter,
                                                    reanalyze=reanalyze,
                                                )
                                                append_two_level_result_csv(
                                                    csv_path, row
                                                )

                                                if comm.rank == 0:
                                                    sample_str = (
                                                        f" sample={sample_idx + 1}/{n_samples}"
                                                        if n_samples > 1
                                                        else ""
                                                    )
                                                    wb_str = (
                                                        f", woodbury={res.t_woodbury:.2f}s"
                                                        if system.low_rank_obc
                                                        else ""
                                                    )
                                                    print(
                                                        f"[{system.name} | {backend} r={subcomm.size} "
                                                        f"obc={obc_tag}] E={res.energy:.3f} eV{sample_str} | "
                                                        f"splits={partitions} ov={overlap} cap={cap_val} "
                                                        f"m={n_modes} nc={basis.n_coarse} "
                                                        f"restr={restriction} 2lvl={two_level_mode} "
                                                        f"chunk={chunk_size} | "
                                                        f"A={xp.dtype(a_mat.dtype)} M={xp.dtype(precond_dtype)} "
                                                        f"rhs_cols={res.rhs_cols} converged={res.converged} "
                                                        f"chunk_iters={res.chunk_iters} "
                                                        f"max_iters={res.max_iters} "
                                                        f"matvecs={res.total_matvecs} "
                                                        f"max_rel_res={res.max_rel_res:.3e} "
                                                        f"(asm={res.t_assemble:.2f}s, "
                                                        f"basis={t_basis:.2f}s, "
                                                        f"analyze={res.t_analyze:.2f}s, "
                                                        f"fact={res.t_factorize:.2f}s, "
                                                        f"solve={res.t_solve:.2f}s{wb_str})",
                                                        flush=True,
                                                    )

                            del basis
                            free_mempool()

                    free_mempool()

            free_mempool()

        del builder, spectrum
        free_mempool()

    sync_and_barrier(subcomm)
    if save_plots and comm.rank == 0 and csv_path.exists():
        written = generate_plots(
            [csv_path],
            out_dir=device_out_dir / "plots",
            device_filter=system.name,
            include_device_subdir=False,
            breakdown_tag=run_tag,
        )
        print(f"Wrote {len(written)} plot(s) to {device_out_dir / 'plots'}", flush=True)

    return csv_path


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Distributed Two-Level Schwarz + Hk-GenEO Coarse + Block GMRES benchmark."
    )
    parser.add_argument(
        "--device",
        type=Path,
        action="append",
        dest="devices",
        help="Device directory or quatrex_config.toml path (repeatable).",
    )
    parser.add_argument(
        "--energies",
        type=float,
        nargs="+",
        default=None,
        help="Explicit list of energy points (eV).",
    )
    parser.add_argument("--e-min", type=float, default=0.6)
    parser.add_argument("--e-max", type=float, default=1.2)
    parser.add_argument("--n-energies", type=int, default=5)
    obc_group = parser.add_mutually_exclusive_group()
    obc_group.add_argument(
        "--low-rank-obc",
        dest="low_rank_obc",
        action="store_true",
        default=None,
        help="Override config.qtbm.low_rank_obc = True.",
    )
    obc_group.add_argument(
        "--no-low-rank-obc",
        dest="low_rank_obc",
        action="store_false",
        help="Override config.qtbm.low_rank_obc = False.",
    )
    parser.add_argument(
        "--overlap",
        type=float,
        nargs="+",
        default=[5.0],
        help="Overlap distances (Angstrom).",
    )
    parser.add_argument(
        "--domain-size",
        type=float,
        nargs="+",
        default=[50.0],
        help="Target subdomain lengths along transport axis (Angstrom).",
    )
    parser.add_argument(
        "--cap-strength",
        type=float,
        nargs="+",
        default=[0.5],
        help="Quadratic CAP strengths (eV).",
    )
    parser.add_argument(
        "--n-modes",
        type=int,
        nargs="+",
        default=[50],
        help="Number of selected coarse modes per domain.",
    )
    parser.add_argument(
        "--coarse-n-modes",
        type=int,
        default=None,
        help="Number of local eigenmodes computed per domain (defaults to max(4*max(n_modes), 200)).",
    )
    parser.add_argument(
        "--restriction",
        type=str,
        nargs="+",
        default=["galerkin"],
        choices=["galerkin", "transpose", "least_squares"],
        help="Coarse restriction modes.",
    )
    parser.add_argument(
        "--two-level-mode",
        type=str,
        nargs="+",
        default=["vcycle"],
        choices=["vcycle", "multiplicative", "coarse_first", "additive"],
        help="Two-level composition modes.",
    )
    parser.add_argument(
        "--chunk-size",
        type=_parse_chunk_size,
        nargs="+",
        default=[None],
        help="GMRES RHS chunk sizes (use 'none' for full block).",
    )
    parser.add_argument("--rtol", type=float, default=1e-6)
    parser.add_argument("--restart", type=int, default=100)
    parser.add_argument("--maxiter", type=int, default=100)
    parser.add_argument(
        "--reanalyze",
        action="store_true",
        help="Reset preconditioner before every sample at every energy point.",
    )
    parser.add_argument(
        "--n-samples",
        type=int,
        default=1,
        help="Number of timed repetitions for analysis and per-energy factorize/solve.",
    )
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument(
        "--csv-path",
        type=Path,
        default=None,
        help="Explicit CSV output path (defaults to <output-dir>/<device>/two_level_*.csv).",
    )
    parser.add_argument("--warmup", action="store_true")
    parser.add_argument(
        "--no-plot",
        action="store_true",
        help="Disable automatic plot generation at the end of the benchmark.",
    )
    parser.add_argument("--no-partition-plot", action="store_true")
    parser.add_argument("--log-memory", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()

    device_paths = args.devices or [
        # Path(
        #     "/capstor/store/cscs/pasc/c33/iterative_solver_investigation/data/device_MoS2HfO2_2808a_29088o"
        # ),
        # Path(
        #     "/capstor/store/cscs/pasc/c33/iterative_solver_investigation/data/device_MoS2HfO2_9072a_78912o"
        # ),
        Path(
            "/capstor/store/cscs/pasc/c33/iterative_solver_investigation/data/device_MoS2HfO2_21600a_178560o"
        ),
    ]
    energies = (
        args.energies
        if args.energies is not None
        else [float(e) for e in np.linspace(args.e_min, args.e_max, args.n_energies)]
    )

    for path in device_paths:
        run_benchmark(
            path,
            energies=energies,
            overlap_distances=args.overlap,
            domain_sizes=args.domain_size,
            cap_strengths=args.cap_strength,
            n_modes_list=args.n_modes,
            chunk_sizes=args.chunk_size,
            coarse_n_modes=args.coarse_n_modes,
            restrictions=args.restriction,
            two_level_modes=args.two_level_mode,
            low_rank_obc=args.low_rank_obc,
            output_dir=args.output_dir,
            csv_path=args.csv_path,
            rtol=args.rtol,
            restart=args.restart,
            maxiter=args.maxiter,
            reanalyze=args.reanalyze,
            n_samples=args.n_samples,
            warmup=args.warmup,
            save_plots=not args.no_plot,
            save_partition_plots=not args.no_partition_plot,
            log_memory=args.log_memory,
        )
