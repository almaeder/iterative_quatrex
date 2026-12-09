# Copyright (c) 2024-2026 ETH Zurich and the authors of the quatrex package.

"""Benchmark direct wave function solvers (analysis, factorize, solve)."""

import argparse
import sys
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

# Ensure sibling benchmark modules are importable regardless of cwd.
sys.path.insert(0, str(Path(__file__).resolve().parent))

from common import (
    DEFAULT_OUTPUT_ROOT,
    DirectBenchmarkRow,
    append_direct_result_csv,
    distributed_col_norms,
    max_time_across_ranks,
    print_memory_usage,
    sync_and_barrier,
)
from generate import BenchmarkSystem
from plot_results import format_direct_obc_tag, format_sweep_values, generate_plots

from qttools import xp
from qttools.comm import comm
from qttools.comm.comm import _SubCommunicator
from qttools.profiling import Profiler
from qttools.utils.gpu_utils import free_mempool, get_host
from qttools.wave_function_solver import (
    PETSc,
    Strumpack,
    SuperLU,
    Thomas,
    WFSolver,
    configure_solver,
    cuDSS,
)
from qttools.wave_function_solver.cudss import cudss_available
from qttools.wave_function_solver.petsc import petsc_available

DEFAULT_STRUMPACK_OPTIONS: dict[str, Any] = {
    "Matching": "NONE",
    "KrylovSolver": "DIRECT",
    "SymmetricPattern": True,
    "ReorderingMethod": "NATURAL",  # "METIS", #
    "UseMatsolve": True,
}
DEFAULT_STRUMPACK_ARGS = (
    "--sp_enable_replace_tiny_pivots "
    "--sp_amalgamation_threshold 2 "
    "--sp_dense_tile_size 1024"
)


def _resolve_solver_class(
    solver_name: str, subcomm: _SubCommunicator
) -> tuple[str, type[WFSolver]]:
    """Resolves a solver name (including ``'auto'``) to its canonical name and class."""
    key = solver_name.strip().lower()
    mapping: dict[str, type[WFSolver]] = {
        "cudss": cuDSS,
        "petsc": PETSc,
        "strumpack": Strumpack,
        "superlu": SuperLU,
        "thomas": Thomas,
    }
    if key in mapping:
        return key, mapping[key]

    if key == "auto":
        if subcomm.size > 1:
            if xp.__name__ == "cupy" and cudss_available:
                return "cudss", cuDSS
            if petsc_available:
                return "petsc", PETSc
            raise ValueError(
                "Distributed execution requires cuDSS (GPU) or PETSc (CPU)."
            )
        if xp.__name__ == "cupy" and cudss_available:
            return "cudss", cuDSS
        return "superlu", SuperLU

    raise ValueError(f"Unknown direct solver: '{solver_name}'.")


def _matrix_spec_for_solver(
    system: BenchmarkSystem,
    solver_cls: type[WFSolver],
) -> tuple[xp.dtype, str, str, bool]:
    """Determines ``(dtype, property, view, expand_low_rank)`` matching ``QTBM``."""
    if not system.low_rank_obc:
        return xp.dtype("complex128"), "general", "full", False

    if system.system_matrix_is_real:
        matrix_dtype = xp.dtype("float64")
        matrix_property = "symmetric_indefinite"
    else:
        matrix_dtype = xp.dtype("complex128")
        matrix_property = "hermitian_indefinite"

    if "upper" in solver_cls.valid_views:
        return matrix_dtype, matrix_property, "upper", False

    return matrix_dtype, matrix_property, "full", True


def _create_direct_solver(
    solver_name: str,
    *,
    system: BenchmarkSystem,
    matrix_dtype: xp.dtype,
    matrix_property: str,
    matrix_view: str,
    strumpack_options: dict[str, Any] | None = None,
    strumpack_args: str | Sequence[str] | None = None,
) -> WFSolver:
    """Instantiates a configured ``WFSolver`` for serial or distributed execution."""
    subcomm = system.comm
    solver_comm = subcomm if subcomm.size > 1 else None
    solver_local_rows = system.local_rows if subcomm.size > 1 else None

    solver_options: dict[str, Any] = {}
    if system.config.electron.solver.petsc_options is not None:
        solver_options["petsc_options"] = system.config.electron.solver.petsc_options
    if solver_name == "strumpack":
        solver_options["strumpack_options"] = (
            dict(DEFAULT_STRUMPACK_OPTIONS)
            if strumpack_options is None
            else dict(strumpack_options)
        )
        solver_options["strumpack_args"] = (
            DEFAULT_STRUMPACK_ARGS if strumpack_args is None else strumpack_args
        )

    return configure_solver(
        solver_name,
        matrix_dtype=matrix_dtype,
        matrix_property=matrix_property,
        matrix_view=matrix_view,
        comm=solver_comm,
        local_rows=solver_local_rows,
        solver_options=solver_options,
    )


def _compute_max_rel_res(
    a_mat: Any,
    phi: Any,
    rhs: Any,
    subcomm: _SubCommunicator,
) -> float:
    """Computes ``max_j ||(A X - B)_j||_2 / ||B_j||_2`` across distributed rows."""
    if rhs.shape[1] == 0:
        return 0.0
    a_full = a_mat.expand_symmetry() if a_mat.symmetry is not None else a_mat
    phi_global = (
        subcomm.all_gather_v(xp.ascontiguousarray(phi), axis=0)
        if subcomm.size > 1
        else phi
    )
    try:
        residual = a_full @ phi_global - rhs
        res_norms = distributed_col_norms(residual, subcomm)
        rhs_norms = distributed_col_norms(rhs, subcomm)
        max_rel_res = float(get_host(xp.max(res_norms / rhs_norms)))
    finally:
        if phi_global is not phi:
            del phi_global
        if a_full is not a_mat:
            del a_full
    return max_rel_res


def run_benchmark(
    device_dir: Path,
    energies: Sequence[float],
    *,
    solvers: Sequence[str] = ("auto",),
    low_rank_obc: bool | None = None,
    reanalyze: bool = False,
    check_residual: bool = False,
    warmup: bool = False,
    save_plots: bool = True,
    output_dir: Path = DEFAULT_OUTPUT_ROOT,
    csv_path: Path | None = None,
    log_memory: bool = False,
    strumpack_options: dict[str, Any] | None = None,
    strumpack_args: str | Sequence[str] | None = None,
) -> Path | None:
    """Benchmarks direct wave function solver phases across energy points.

    Times symbolic analysis (``t_analyze``), numerical factorization
    (``t_factorize``), and triangular solve (``t_solve``) separately for
    each energy point.

    Parameters
    ----------
    device_dir : Path
        Path to the device directory (containing ``quatrex_config.toml``)
        or directly to the TOML config file.
    energies : Sequence[float]
        Energy points (eV) to assemble and solve on the fly.
    solvers : Sequence[str], optional
        Direct solver names to benchmark (``"auto"``, ``"cudss"``,
        ``"petsc"``, ``"strumpack"``, ``"superlu"``, ``"thomas"``).
        Defaults to ``("auto",)``.
    low_rank_obc : bool, optional
        If provided, overrides ``config.qtbm.low_rank_obc``.
    reanalyze : bool, optional
        If ``True``, resets the solver before every energy point so
        ``analyze()`` is timed at every energy. If ``False`` (default),
        mirrors ``QTBM.run()`` by analyzing once on the first valid
        energy point and reusing symbolic analysis afterward.
    check_residual : bool, optional
        If ``True``, computes ``max_rel_res = ||A X - B|| / ||B||`` after
        each solve. Disabled by default to avoid extra distributed
        all-gather memory on large devices.
    warmup : bool, optional
        If ``True``, runs one untimed analyze + factorize + solve using a
        separate temporary solver on the first valid energy point to warm
        up GPU/MPI/library state without affecting timed ``t_analyze``.
    save_plots : bool, optional
        If ``True`` (default), generates direct-solver timing plots on
        rank 0 after the benchmark finishes.
    output_dir : Path, optional
        Root output directory for CSV results, plots, and profiler logs
        (never writes into the device directory).
    csv_path : Path, optional
        Explicit path for the output CSV file. Defaults to a descriptive
        filename under ``output_dir / device_name``.
    log_memory : bool, optional
        Whether to print host/GPU memory usage around solver phases.

    Returns
    -------
    Path or None
        Path to the written CSV file, or ``None`` if the device config
        does not exist.

    """
    device_dir = Path(device_dir)
    config_path = (
        device_dir / "quatrex_config.toml" if device_dir.is_dir() else device_dir
    )
    if not config_path.exists():
        if comm.rank == 0:
            print(f"Skipping missing device config: {config_path}", flush=True)
        return None

    print("low_rank_obc override:", low_rank_obc, flush=True)

    system = BenchmarkSystem.from_config(device_dir, low_rank_obc=low_rank_obc)
    subcomm = system.comm
    backend = xp.__name__

    device_out_dir = Path(output_dir) / system.name
    if comm.rank == 0:
        device_out_dir.mkdir(parents=True, exist_ok=True)
    sync_and_barrier(subcomm)

    obc_tag = format_direct_obc_tag(
        low_rank_obc=system.low_rank_obc, reanalyze=reanalyze
    )
    resolved_solvers = [_resolve_solver_class(s, subcomm)[0] for s in solvers]
    run_tag = (
        f"{format_sweep_values(resolved_solvers)}_{backend}_r{subcomm.size}_{obc_tag}"
    )
    if csv_path is None:
        csv_path = device_out_dir / f"direct_{system.name}_{run_tag}.csv"
    else:
        csv_path = Path(csv_path)

    profiler = Profiler()
    profiler.set_parameters(
        print_path=device_out_dir
        / f"direct_solver_benchmark_{system.name}_{run_tag}.out",
    )

    energy_list = [float(e) for e in energies]

    for requested_solver in solvers:
        solver_label, solver_cls = _resolve_solver_class(requested_solver, subcomm)
        matrix_dtype, matrix_property, matrix_view, expand_low_rank = (
            _matrix_spec_for_solver(system, solver_cls)
        )

        warmed_up = not warmup

        with _create_direct_solver(
            solver_label,
            system=system,
            matrix_dtype=matrix_dtype,
            matrix_property=matrix_property,
            matrix_view=matrix_view,
            strumpack_options=strumpack_options,
            strumpack_args=strumpack_args,
        ) as solver:
            for energy in energy_list:
                sync_and_barrier(subcomm)
                t_asm0 = time.perf_counter()
                with system.assemble_energy(
                    energy, expand_low_rank=expand_low_rank
                ) as (a_mat, rhs):
                    if a_mat is None or rhs is None:
                        sync_and_barrier(subcomm)
                        continue

                    a_sp = a_mat.tocsr()
                    if solver.preferred_format != "csr":
                        a_sp = a_sp.asformat(solver.preferred_format)

                    sync_and_barrier(subcomm)
                    t_assemble = max_time_across_ranks(
                        time.perf_counter() - t_asm0, subcomm
                    )

                    if not warmed_up:
                        with _create_direct_solver(
                            solver_label,
                            system=system,
                            matrix_dtype=matrix_dtype,
                            matrix_property=matrix_property,
                            matrix_view=matrix_view,
                            strumpack_options=strumpack_options,
                            strumpack_args=strumpack_args,
                        ) as w_solver:
                            w_solver.analyze(a_sp)
                            w_solver.factorize(a_sp)
                            w_phi = w_solver.solve(rhs)
                            del w_phi
                        free_mempool()
                        sync_and_barrier(subcomm)
                        warmed_up = True

                    if reanalyze and solver.is_analyzed:
                        solver.reset()

                    if log_memory:
                        print_memory_usage(
                            f"Before {solver_label} analyze/factorize, E={energy:.3f} eV",
                            only_zero_rank=True,
                        )

                    # Phase 1: Symbolic analysis.
                    did_analyze = False
                    if not solver.is_analyzed:
                        sync_and_barrier(subcomm)
                        t_an0 = time.perf_counter()
                        with profiler.profile_range(
                            f"direct analyze ({solver_label}), energy={energy}",
                            level="default",
                            comm=subcomm,
                        ):
                            solver.analyze(a_sp)
                        sync_and_barrier(subcomm)
                        t_analyze = max_time_across_ranks(
                            time.perf_counter() - t_an0, subcomm
                        )
                        did_analyze = True
                    else:
                        t_analyze = 0.0

                    # Phase 2: Numerical factorization.
                    sync_and_barrier(subcomm)
                    t_fac0 = time.perf_counter()
                    with profiler.profile_range(
                        f"direct factorize ({solver_label}), energy={energy}",
                        level="default",
                        comm=subcomm,
                    ):
                        solver.factorize(a_sp)
                    sync_and_barrier(subcomm)
                    t_factorize = max_time_across_ranks(
                        time.perf_counter() - t_fac0, subcomm
                    )

                    if log_memory:
                        print_memory_usage(
                            f"After {solver_label} factorize, E={energy:.3f} eV",
                            only_zero_rank=True,
                        )

                    # Phase 3: Triangular / back-substitution solve.
                    sync_and_barrier(subcomm)
                    t_sol0 = time.perf_counter()
                    with profiler.profile_range(
                        f"direct solve ({solver_label}), energy={energy}",
                        level="default",
                        comm=subcomm,
                    ):
                        phi = solver.solve(rhs)
                    sync_and_barrier(subcomm)
                    t_solve = max_time_across_ranks(
                        time.perf_counter() - t_sol0, subcomm
                    )

                    t_total = t_analyze + t_factorize + t_solve

                    if check_residual:
                        max_rel_res = _compute_max_rel_res(a_mat, phi, rhs, subcomm)
                    else:
                        max_rel_res = float("nan")

                    nnz_local = int(a_sp.nnz)
                    rhs_cols = int(rhs.shape[1])

                    del phi, a_sp

                    row = DirectBenchmarkRow(
                        device=system.name,
                        backend=backend,
                        solver=solver_label,
                        n_ranks=subcomm.size,
                        low_rank_obc=system.low_rank_obc,
                        matrix_dtype=str(matrix_dtype),
                        matrix_property=matrix_property,
                        matrix_view=matrix_view,
                        reanalyzed=did_analyze,
                        energy=energy,
                        n_orbitals=system.n_orbitals,
                        nnz_local=nnz_local,
                        rhs_cols=rhs_cols,
                        t_assemble=t_assemble,
                        t_analyze=t_analyze,
                        t_factorize=t_factorize,
                        t_solve=t_solve,
                        t_total=t_total,
                        max_rel_res=max_rel_res,
                        reanalyze=reanalyze,
                    )
                    append_direct_result_csv(csv_path, row)

                    if comm.rank == 0:
                        res_str = (
                            f" max_rel_res={max_rel_res:.3e}" if check_residual else ""
                        )
                        print(
                            f"[{system.name} | {solver_label} {backend} "
                            f"r={subcomm.size} obc={obc_tag} view={matrix_view}] "
                            f"E={energy:.3f} eV | A={matrix_dtype} "
                            f"rhs_cols={rhs_cols}{res_str} | "
                            f"asm={t_assemble:.3f}s, "
                            f"analyze={t_analyze:.3f}s, "
                            f"fact={t_factorize:.3f}s, "
                            f"solve={t_solve:.3f}s, "
                            f"total={t_total:.3f}s",
                            flush=True,
                        )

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
        description=(
            "Direct wave function solver benchmark "
            "(separate analysis, factorize, and solve timings)."
        )
    )
    parser.add_argument(
        "--device",
        type=Path,
        action="append",
        dest="devices",
        help="Device directory or quatrex_config.toml path (repeatable).",
    )
    parser.add_argument(
        "--solver",
        type=str,
        nargs="+",
        default=["strumpack"],
        choices=("auto", "cudss", "petsc", "superlu", "thomas", "strumpack"),
        help="Direct solver(s) to benchmark (default: auto).",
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
        "--reanalyze",
        action="store_true",
        help="Reset solver before every energy point to time analysis per energy.",
    )
    parser.add_argument(
        "--check-residual",
        action="store_true",
        help="Compute max relative residual ||A X - B|| / ||B|| after each solve.",
    )
    parser.add_argument("--warmup", action="store_true")
    parser.add_argument(
        "--no-plot",
        action="store_true",
        help="Disable automatic plot generation at the end of the benchmark.",
    )
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument(
        "--csv-path",
        type=Path,
        default=Path(
            "/ritom/scratch/cscs/amaeder/tests_with_jiang/iterative_quatrex/benchmark/direct.csv"
        ),
    )
    parser.add_argument("--log-memory", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()

    device_paths = args.devices or [
        Path(
            "/capstor/store/cscs/pasc/c33/iterative_solver_investigation/data/device_MoS2HfO2_2808a_29088o"
        ),
        Path(
            "/capstor/store/cscs/pasc/c33/iterative_solver_investigation/data/device_MoS2HfO2_9072a_78912o"
        ),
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
            solvers=args.solver,
            low_rank_obc=args.low_rank_obc,
            reanalyze=args.reanalyze,
            check_residual=args.check_residual,
            warmup=args.warmup,
            save_plots=not args.no_plot,
            output_dir=args.output_dir,
            csv_path=args.csv_path,
            log_memory=args.log_memory,
        )
