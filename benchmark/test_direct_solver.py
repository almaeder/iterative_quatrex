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
    parse_grumps_cli_options,
    print_memory_usage,
    sync_and_barrier,
    timed_woodbury_recover,
)
from flops import estimate_direct_flops
from generate import BenchmarkSystem
from memory_tracker import (
    bytes_to_gib,
    elementwise_max_ranks,
    estimate_sparse_bytes,
    format_count,
    format_rank_gib,
    print_direct_memory_summary,
    reduce_max_sum_int,
    snapshot_memory,
    track_phase_memory,
)
from plot_results import format_direct_obc_tag, format_sweep_values, generate_plots

from qttools import xp
from qttools.comm import comm
from qttools.comm.comm import _SubCommunicator
from qttools.profiling import Profiler
from qttools.utils.gpu_utils import free_mempool, get_host
from qttools.wave_function_solver import (
    Grumps,
    PETSc,
    Strumpack,
    SuperLU,
    Thomas,
    WFSolver,
    configure_solver,
    cuDSS,
)
from qttools.wave_function_solver.cudss import CUDSS_REORDERING_ALGS, cudss_available
from qttools.wave_function_solver.petsc import petsc_available
from quatrex.device.nested_dissection import (
    atom_graph_from_dcsx,
    nested_dissection_orbitals,
)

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
        "grumps": Grumps,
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


def _log_phase(t0: float, msg: str) -> None:
    """Prints a rank-0 timestamped progress line (with GPU pool usage if CuPy)."""
    if comm.rank != 0:
        return
    elapsed = time.perf_counter() - t0
    if xp.__name__ == "cupy":
        pool_gib = bytes_to_gib(xp.get_default_memory_pool().used_bytes())
        print(f"[{elapsed:7.2f}s] {msg} | pool_used={pool_gib:.2f} GiB", flush=True)
    else:
        print(f"[{elapsed:7.2f}s] {msg}", flush=True)


def _create_direct_solver(
    solver_name: str,
    *,
    system: BenchmarkSystem,
    matrix_dtype: xp.dtype,
    matrix_property: str,
    matrix_view: str,
    strumpack_options: dict[str, Any] | None = None,
    strumpack_args: str | Sequence[str] | None = None,
    cudss_reordering: str | None = None,
    cudss_nd_nlevels: int | None = None,
    cudss_host_nthreads: int | None = None,
    cudss_threading_lib: str | None = None,
    cudss_user_perm: np.ndarray | None = None,
    cudss_user_nd_tree: np.ndarray | None = None,
    grumps_options: dict[str, Any] | None = None,
    grumps_partition_tree: np.ndarray | None = None,
    grumps_partition_perm: np.ndarray | None = None,
) -> WFSolver:
    """Instantiates a configured ``WFSolver`` for serial or distributed execution."""
    subcomm = system.comm
    solver_comm = subcomm if subcomm.size > 1 else None
    solver_local_rows = system.local_rows if subcomm.size > 1 else None

    solver_options: dict[str, Any] = {}
    if system.config.electron.solver.petsc_options is not None:
        solver_options["petsc_options"] = system.config.electron.solver.petsc_options
    if solver_name == "cudss":
        if cudss_reordering is not None and cudss_reordering != "geometric":
            solver_options["reordering_alg"] = cudss_reordering
        if cudss_nd_nlevels is not None:
            solver_options["nd_nlevels"] = cudss_nd_nlevels
        if cudss_host_nthreads is not None:
            solver_options["host_nthreads"] = cudss_host_nthreads
        if cudss_threading_lib is not None:
            solver_options["threading_lib"] = cudss_threading_lib
        if cudss_user_perm is not None:
            solver_options["user_perm"] = cudss_user_perm
        if cudss_user_nd_tree is not None:
            solver_options["user_nd_partition_tree"] = cudss_user_nd_tree
    if solver_name == "strumpack":
        solver_options["strumpack_options"] = (
            dict(DEFAULT_STRUMPACK_OPTIONS)
            if strumpack_options is None
            else dict(strumpack_options)
        )
        solver_options["strumpack_args"] = (
            DEFAULT_STRUMPACK_ARGS if strumpack_args is None else strumpack_args
        )
    if solver_name == "grumps":
        if grumps_options is not None:
            solver_options["grumps_options"] = dict(grumps_options)
        if grumps_partition_tree is not None:
            solver_options["partition_tree"] = grumps_partition_tree
        if grumps_partition_perm is not None:
            solver_options["partition_perm"] = grumps_partition_perm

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
    try:
        residual = a_full @ phi - rhs
        res_norms = distributed_col_norms(residual, subcomm)
        rhs_norms = distributed_col_norms(rhs, subcomm)
        max_rel_res = float(get_host(xp.max(res_norms / rhs_norms)))
    finally:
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
    append: bool = False,
    log_memory: bool = False,
    track_memory: bool = True,
    strumpack_options: dict[str, Any] | None = None,
    strumpack_args: str | Sequence[str] | None = None,
    cudss_reordering: str | None = None,
    cudss_nd_nlevels: int | None = None,
    cudss_nd_leaf_size: int = 2048,
    cudss_host_nthreads: int | None = None,
    cudss_threading_lib: str | None = None,
    grumps_options: dict[str, Any] | None = None,
    grumps_nd_leaf_size: int = 1024,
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
    append : bool, optional
        If ``True``, appends rows to an existing CSV file at ``csv_path``.
        If ``False`` (default), overwrites any existing CSV file at the
        start of the run so plots reflect only the current run.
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

    t_run0 = time.perf_counter()
    free_mempool()
    snap_baseline_local = snapshot_memory(None)

    system = BenchmarkSystem.from_config(device_dir, low_rank_obc=low_rank_obc)
    subcomm = system.comm
    backend = xp.__name__

    free_mempool()
    sync_and_barrier(subcomm)
    baseline_outside_max, _ = reduce_max_sum_int(
        snap_baseline_local.outside_pool, subcomm
    )
    snap_static = snapshot_memory(subcomm)
    static_system_max = snap_static.pool_used_max
    static_system_sum = snap_static.pool_used_sum
    _log_phase(
        t_run0,
        f"BenchmarkSystem ready ({system.name}, n_orbitals={system.n_orbitals}, "
        f"static_pool_max={bytes_to_gib(static_system_max):.2f} GiB)",
    )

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

    if not append:
        if comm.rank == 0 and csv_path.exists():
            csv_path.unlink()
        sync_and_barrier(subcomm)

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

        cudss_user_perm: np.ndarray | None = None
        cudss_user_nd_tree: np.ndarray | None = None
        effective_nd_nlevels = cudss_nd_nlevels
        effective_grumps_options = (
            dict(grumps_options) if grumps_options is not None else None
        )
        grumps_partition_tree: np.ndarray | None = None
        grumps_partition_perm: np.ndarray | None = None

        use_grumps_geometric = solver_label == "grumps" and (
            (
                effective_grumps_options is not None
                and str(effective_grumps_options.get("ReorderingMethod", "")).lower()
                == "geometric"
            )
            or (
                (
                    effective_grumps_options is None
                    or "ReorderingMethod" not in effective_grumps_options
                )
                and subcomm.size > 1
            )
        )

        if solver_label == "cudss" and cudss_reordering == "geometric":
            _log_phase(
                t_run0,
                "Computing centered geometric nested dissection for cuDSS...",
            )
            t_graph0 = time.perf_counter()
            orbitals_per_atom = np.diff(
                np.asarray(get_host(system.device.orbital_offsets), dtype=np.int64)
            )
            atom_graph = atom_graph_from_dcsx(
                [system.qtbm.bare_system_matrix], orbitals_per_atom
            )
            t_graph = max_time_across_ranks(time.perf_counter() - t_graph0, subcomm)

            t_nd0 = time.perf_counter()
            min_nd_nlevels = (
                max(2, int(np.ceil(np.log2(subcomm.size))) + 1)
                if subcomm.size > 1
                else 2
            )
            internal_leaf_orbitals = min(cudss_nd_leaf_size, 128)
            complete_depth = (
                effective_nd_nlevels - 1
                if effective_nd_nlevels is not None
                else min_nd_nlevels - 1
            )
            nd = nested_dissection_orbitals(
                atom_coordinates=system.device.atom_coordinates,
                orbitals_per_atom=orbitals_per_atom,
                max_depth=None,
                graph=atom_graph,
                max_leaf_orbitals=internal_leaf_orbitals,
                complete_depth=complete_depth,
            )
            if effective_nd_nlevels is None:
                effective_nd_nlevels = nd.cudss_nlevels_for_leaf_size(
                    cudss_nd_leaf_size, min_nlevels=min_nd_nlevels
                )
            cudss_user_perm, cudss_user_nd_tree = nd.cudss_ordering(
                effective_nd_nlevels
            )
            t_nd = max_time_across_ranks(time.perf_counter() - t_nd0, subcomm)
            n_cudss_leaves = 1 << (effective_nd_nlevels - 1)
            cudss_leaf_sizes = cudss_user_nd_tree[:n_cudss_leaves]
            root_sep = int(cudss_user_nd_tree[-1]) if len(cudss_user_nd_tree) > 0 else 0
            _log_phase(
                t_run0,
                f"Geometric ND done in {t_graph + t_nd:.2f}s "
                f"(graph={t_graph:.2f}s, nd={t_nd:.2f}s, "
                f"nlevels={effective_nd_nlevels}, target_leaf={cudss_nd_leaf_size}, "
                f"leaves={n_cudss_leaves} [{int(cudss_leaf_sizes.min())}..{int(cudss_leaf_sizes.max())}], "
                f"root_sep={root_sep})",
            )
        elif use_grumps_geometric:
            _log_phase(
                t_run0,
                "Computing centered geometric nested dissection for GRUMPS...",
            )
            t_graph0 = time.perf_counter()
            orbitals_per_atom = np.diff(
                np.asarray(get_host(system.device.orbital_offsets), dtype=np.int64)
            )
            atom_graph = atom_graph_from_dcsx(
                [system.qtbm.bare_system_matrix], orbitals_per_atom
            )
            t_graph = max_time_across_ranks(time.perf_counter() - t_graph0, subcomm)

            t_nd0 = time.perf_counter()
            nd = nested_dissection_orbitals(
                atom_coordinates=system.device.atom_coordinates,
                orbitals_per_atom=orbitals_per_atom,
                max_depth=None,
                graph=atom_graph,
                max_leaf_orbitals=grumps_nd_leaf_size,
                complete_depth=None,
            )
            grumps_partition_perm = np.ascontiguousarray(
                nd.orbital_perm, dtype=np.int64
            )
            grumps_partition_tree = np.ascontiguousarray(
                [(b.orb_start, b.orb_stop, b.parent) for b in nd.blocks],
                dtype=np.int64,
            )
            if effective_grumps_options is None:
                effective_grumps_options = {}
            effective_grumps_options["ReorderingMethod"] = "partition_tree"
            t_nd = max_time_across_ranks(time.perf_counter() - t_nd0, subcomm)
            root_sep = (
                int(nd.blocks[-1].orb_stop - nd.blocks[-1].orb_start)
                if nd.blocks
                else 0
            )
            _log_phase(
                t_run0,
                f"Geometric ND for GRUMPS done in {t_graph + t_nd:.2f}s "
                f"(graph={t_graph:.2f}s, nd={t_nd:.2f}s, "
                f"nodes={len(nd.blocks)}, leaves={nd.n_leaves}, "
                f"target_leaf={grumps_nd_leaf_size}, root_sep={root_sep})",
            )

        with _create_direct_solver(
            solver_label,
            system=system,
            matrix_dtype=matrix_dtype,
            matrix_property=matrix_property,
            matrix_view=matrix_view,
            strumpack_options=strumpack_options,
            strumpack_args=strumpack_args,
            cudss_reordering=cudss_reordering,
            cudss_nd_nlevels=effective_nd_nlevels,
            cudss_host_nthreads=cudss_host_nthreads,
            cudss_threading_lib=cudss_threading_lib,
            cudss_user_perm=cudss_user_perm,
            cudss_user_nd_tree=cudss_user_nd_tree,
            grumps_options=effective_grumps_options,
            grumps_partition_tree=grumps_partition_tree,
            grumps_partition_perm=grumps_partition_perm,
        ) as solver:
            for energy in energy_list:
                sync_and_barrier(subcomm)
                _log_phase(
                    t_run0,
                    f"Assembling {solver_label} system for E={energy:.3f} eV...",
                )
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
                    _log_phase(
                        t_run0,
                        f"Assembly done in {t_assemble:.2f}s "
                        f"(local nnz={format_count(a_sp.nnz)}, rhs={rhs.shape})",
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
                            cudss_reordering=cudss_reordering,
                            cudss_nd_nlevels=effective_nd_nlevels,
                            cudss_host_nthreads=cudss_host_nthreads,
                            cudss_threading_lib=cudss_threading_lib,
                            cudss_user_perm=cudss_user_perm,
                            cudss_user_nd_tree=cudss_user_nd_tree,
                            grumps_options=effective_grumps_options,
                            grumps_partition_tree=grumps_partition_tree,
                            grumps_partition_perm=grumps_partition_perm,
                        ) as w_solver:
                            w_solver.analyze(a_sp)
                            w_solver.factorize(a_sp)
                            w_phi = w_solver.solve(rhs)
                            if system.low_rank_obc:
                                w_phi_full = system.recover_full_rank_wavefunction(
                                    w_phi
                                )
                                del w_phi_full
                            del w_phi
                        free_mempool()
                        sync_and_barrier(subcomm)
                        warmed_up = True

                    if reanalyze and solver.is_analyzed:
                        solver.reset()

                    a_sp_bytes_max, _ = reduce_max_sum_int(
                        estimate_sparse_bytes(a_sp), subcomm
                    )
                    rhs_bytes_max, _ = reduce_max_sum_int(
                        estimate_sparse_bytes(rhs), subcomm
                    )

                    if log_memory:
                        print_memory_usage(
                            f"Before {solver_label} analyze/factorize, E={energy:.3f} eV",
                            only_zero_rank=True,
                        )

                    # Phase 1: Symbolic analysis.
                    did_analyze = False
                    if not solver.is_analyzed:
                        sync_and_barrier(subcomm)
                        _log_phase(
                            t_run0,
                            f"Starting {solver_label} analyze (E={energy:.3f} eV)...",
                        )
                        t_an0 = time.perf_counter()
                        with track_phase_memory(
                            subcomm, enable_hook=track_memory
                        ) as mem_an:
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
                        _log_phase(
                            t_run0,
                            f"Finished {solver_label} analyze in {t_analyze:.2f}s",
                        )
                        did_analyze = True
                        assert mem_an.stats is not None
                        an_peak_max = mem_an.stats.pool_peak_max
                        an_peak_sum = mem_an.stats.pool_peak_sum
                        after_an_max = mem_an.stats.after.pool_used_max
                        an_dev_max = mem_an.stats.device_peak_max
                        an_dev_sum = mem_an.stats.device_peak_sum
                        an_pool_ranks = mem_an.stats.pool_peak_per_rank
                        an_dev_ranks = mem_an.stats.device_peak_per_rank
                    else:
                        t_analyze = 0.0
                        snap_pre_fac = snapshot_memory(subcomm)
                        an_peak_max = 0
                        an_peak_sum = 0
                        after_an_max = snap_pre_fac.pool_used_max
                        an_dev_max = 0
                        an_dev_sum = 0
                        an_pool_ranks = [0] * subcomm.size
                        an_dev_ranks = [0] * subcomm.size

                    # Phase 2: Numerical factorization.
                    sync_and_barrier(subcomm)
                    _log_phase(
                        t_run0,
                        f"Starting {solver_label} factorize (E={energy:.3f} eV)...",
                    )
                    t_fac0 = time.perf_counter()
                    with track_phase_memory(
                        subcomm, enable_hook=track_memory
                    ) as mem_fac:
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
                    assert mem_fac.stats is not None
                    fac_peak_max = mem_fac.stats.pool_peak_max
                    fac_peak_sum = mem_fac.stats.pool_peak_sum
                    after_fac_max = mem_fac.stats.after.pool_used_max
                    cudss_live_max = mem_fac.stats.after.cudss_live_max
                    fac_dev_max = mem_fac.stats.device_peak_max
                    fac_dev_sum = mem_fac.stats.device_peak_sum
                    fac_pool_ranks = mem_fac.stats.pool_peak_per_rank
                    fac_dev_ranks = mem_fac.stats.device_peak_per_rank
                    after_fac_ranks = mem_fac.stats.after.pool_used_per_rank

                    fact_info = solver.get_factorization_info()
                    nnz_local = int(a_sp.nnz)
                    _, nnz_global = reduce_max_sum_int(nnz_local, subcomm)
                    if "lu_nnz" in fact_info:
                        _, lu_nnz_global = reduce_max_sum_int(
                            int(fact_info["lu_nnz"]), subcomm
                        )
                        fill_in_ratio = (
                            lu_nnz_global / nnz_global
                            if nnz_global > 0
                            else float("nan")
                        )
                    else:
                        lu_nnz_global = 0
                        fill_in_ratio = float("nan")

                    if "cudss_perm_dev_bytes" in fact_info:
                        cudss_perm_est_max, _ = reduce_max_sum_int(
                            int(fact_info["cudss_perm_dev_bytes"]), subcomm
                        )
                        cudss_peak_est_max, _ = reduce_max_sum_int(
                            int(fact_info.get("cudss_peak_dev_bytes", 0)), subcomm
                        )
                    else:
                        cudss_perm_est_max = None
                        cudss_peak_est_max = None

                    if log_memory:
                        print_memory_usage(
                            f"After {solver_label} factorize, E={energy:.3f} eV",
                            only_zero_rank=True,
                        )

                    # Phase 3: Triangular / back-substitution solve.
                    sync_and_barrier(subcomm)
                    _log_phase(
                        t_run0,
                        f"Starting {solver_label} solve (E={energy:.3f} eV)...",
                    )
                    t_sol0 = time.perf_counter()
                    with track_phase_memory(
                        subcomm, enable_hook=track_memory
                    ) as mem_sol:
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
                    assert mem_sol.stats is not None
                    sol_peak_max = mem_sol.stats.pool_peak_max
                    sol_peak_sum = mem_sol.stats.pool_peak_sum
                    sol_dev_max = mem_sol.stats.device_peak_max
                    sol_dev_sum = mem_sol.stats.device_peak_sum
                    sol_pool_ranks = mem_sol.stats.pool_peak_per_rank
                    sol_dev_ranks = mem_sol.stats.device_peak_per_rank

                    if check_residual:
                        max_rel_res = _compute_max_rel_res(a_mat, phi, rhs, subcomm)
                    else:
                        max_rel_res = float("nan")

                    # Phase 4: Low-rank OBC Woodbury wavefunction recovery.
                    if system.low_rank_obc:
                        phi_full, t_woodbury, wb_mem = timed_woodbury_recover(
                            system,
                            phi,
                            subcomm=subcomm,
                            profiler=profiler,
                            label=f"direct woodbury ({solver_label}), energy={energy}",
                            track_memory=track_memory,
                        )
                        wb_peak_max = wb_mem.pool_peak_max
                        wb_peak_sum = wb_mem.pool_peak_sum
                        wb_dev_max = wb_mem.device_peak_max
                        wb_dev_sum = wb_mem.device_peak_sum
                        wb_pool_ranks = wb_mem.pool_peak_per_rank
                        wb_dev_ranks = wb_mem.device_peak_per_rank
                        del phi_full
                    else:
                        t_woodbury = 0.0
                        wb_peak_max = 0
                        wb_peak_sum = 0
                        wb_dev_max = 0
                        wb_dev_sum = 0
                        wb_pool_ranks = [0] * subcomm.size
                        wb_dev_ranks = [0] * subcomm.size

                    peak_pool_per_rank = elementwise_max_ranks(
                        an_pool_ranks, fac_pool_ranks, sol_pool_ranks, wb_pool_ranks
                    )
                    peak_dev_per_rank = elementwise_max_ranks(
                        an_dev_ranks, fac_dev_ranks, sol_dev_ranks, wb_dev_ranks
                    )
                    peak_pool_max = max(
                        an_peak_max, fac_peak_max, sol_peak_max, wb_peak_max
                    )
                    peak_pool_sum = max(
                        an_peak_sum, fac_peak_sum, sol_peak_sum, wb_peak_sum
                    )
                    peak_dev_max = max(an_dev_max, fac_dev_max, sol_dev_max, wb_dev_max)
                    peak_dev_sum = max(an_dev_sum, fac_dev_sum, sol_dev_sum, wb_dev_sum)

                    t_total = t_analyze + t_factorize + t_solve + t_woodbury

                    rhs_cols = int(rhs.shape[1])
                    direct_flops = estimate_direct_flops(
                        fact_info,
                        rhs_cols=rhs_cols,
                        matrix_view=matrix_view,
                        mat_dtype=matrix_dtype,
                        rhs_dtype=rhs.dtype,
                        t_factorize=t_factorize,
                        t_solve=t_solve,
                        subcomm=subcomm,
                    )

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
                        t_woodbury=t_woodbury,
                        reanalyze=reanalyze,
                        matrix_is_complex=bool(fact_info.get("is_complex", False)),
                        nnz_global=nnz_global,
                        lu_nnz_global=lu_nnz_global,
                        fill_in_ratio=fill_in_ratio,
                        mem_baseline_outside_gib=bytes_to_gib(baseline_outside_max),
                        mem_static_system_gib=bytes_to_gib(static_system_max),
                        mem_assembled_a_gib=bytes_to_gib(a_sp_bytes_max),
                        mem_assembled_rhs_gib=bytes_to_gib(rhs_bytes_max),
                        mem_analyze_peak_gib=bytes_to_gib(an_peak_max),
                        mem_after_analyze_gib=bytes_to_gib(after_an_max),
                        mem_factor_peak_gib=bytes_to_gib(fac_peak_max),
                        mem_after_factor_gib=bytes_to_gib(after_fac_max),
                        mem_cudss_live_gib=bytes_to_gib(cudss_live_max),
                        mem_cudss_perm_est_gib=(
                            bytes_to_gib(cudss_perm_est_max)
                            if cudss_perm_est_max is not None
                            else float("nan")
                        ),
                        mem_cudss_peak_est_gib=(
                            bytes_to_gib(cudss_peak_est_max)
                            if cudss_peak_est_max is not None
                            else float("nan")
                        ),
                        mem_solve_peak_gib=bytes_to_gib(sol_peak_max),
                        mem_woodbury_recover_peak_gib=(
                            bytes_to_gib(wb_peak_max)
                            if system.low_rank_obc
                            else float("nan")
                        ),
                        mem_peak_pool_max_gib=bytes_to_gib(peak_pool_max),
                        mem_peak_pool_sum_gib=bytes_to_gib(peak_pool_sum),
                        mem_peak_device_max_gib=bytes_to_gib(peak_dev_max),
                        mem_peak_device_sum_gib=bytes_to_gib(peak_dev_sum),
                        mem_peak_pool_per_rank_gib=format_rank_gib(peak_pool_per_rank),
                        mem_peak_device_per_rank_gib=format_rank_gib(peak_dev_per_rank),
                        mem_after_factor_per_rank_gib=format_rank_gib(after_fac_ranks),
                        flops_factorize=direct_flops.flops_factorize,
                        flops_solve=direct_flops.flops_solve,
                        tflops_factorize=direct_flops.tflops_factorize,
                        tflops_solve=direct_flops.tflops_solve,
                    )
                    append_direct_result_csv(csv_path, row)

                    if comm.rank == 0:
                        res_str = (
                            f" max_rel_res={max_rel_res:.3e}" if check_residual else ""
                        )
                        fill_str = (
                            f" lu_nnz={format_count(lu_nnz_global)} ({fill_in_ratio:.2f}x)"
                            if lu_nnz_global > 0
                            else ""
                        )
                        wb_str = (
                            f"woodbury={t_woodbury:.3f}s, "
                            if system.low_rank_obc
                            else ""
                        )
                        tf_parts = []
                        if not np.isnan(direct_flops.tflops_factorize):
                            tf_parts.append(
                                f"fac={direct_flops.tflops_factorize:.2f}TF/s"
                            )
                        if not np.isnan(direct_flops.tflops_solve):
                            tf_parts.append(
                                f"solve={direct_flops.tflops_solve:.2f}TF/s"
                            )
                        tf_str = f" | {' '.join(tf_parts)}" if tf_parts else ""
                        print(
                            f"[{system.name} | {solver_label} {backend} "
                            f"r={subcomm.size} obc={obc_tag} view={matrix_view}] "
                            f"E={energy:.3f} eV | A={matrix_dtype}{fill_str} "
                            f"rhs_cols={rhs_cols}{res_str} | "
                            f"asm={t_assemble:.3f}s, "
                            f"analyze={t_analyze:.3f}s, "
                            f"fact={t_factorize:.3f}s, "
                            f"solve={t_solve:.3f}s, "
                            f"{wb_str}"
                            f"total={t_total:.3f}s{tf_str} | "
                            f"peak_pool={bytes_to_gib(peak_pool_max):.2f}GiB/GPU "
                            f"({bytes_to_gib(peak_pool_sum):.2f}GiB sum)",
                            flush=True,
                        )

                    if log_memory:
                        print_direct_memory_summary(
                            device=system.name,
                            solver=solver_label,
                            energy=energy,
                            n_ranks=subcomm.size,
                            matrix_dtype=str(matrix_dtype),
                            matrix_property=matrix_property,
                            matrix_view=matrix_view,
                            n_orbitals=system.n_orbitals,
                            nnz_global=nnz_global,
                            lu_nnz_global=lu_nnz_global if lu_nnz_global > 0 else None,
                            fill_in_ratio=fill_in_ratio,
                            rhs_cols=rhs_cols,
                            mem_baseline_outside_max=baseline_outside_max,
                            mem_static_system_max=static_system_max,
                            mem_static_system_sum=static_system_sum,
                            mem_a_max=a_sp_bytes_max,
                            mem_rhs_max=rhs_bytes_max,
                            mem_analyze_peak_max=an_peak_max,
                            mem_after_analyze_max=after_an_max,
                            mem_factor_peak_max=fac_peak_max,
                            mem_after_factor_max=after_fac_max,
                            mem_cudss_live_max=cudss_live_max,
                            mem_cudss_perm_est_max=cudss_perm_est_max,
                            mem_cudss_peak_est_max=cudss_peak_est_max,
                            mem_solve_peak_max=sol_peak_max,
                            mem_peak_pool_max=peak_pool_max,
                            mem_peak_pool_sum=peak_pool_sum,
                            mem_peak_device_max=peak_dev_max,
                            mem_peak_device_sum=peak_dev_sum,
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
        default=["cudss"],
        choices=("auto", "cudss", "grumps", "petsc", "superlu", "thomas", "strumpack"),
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
        default=None,
        help="Explicit CSV output path (defaults to <output-dir>/<device>/direct_*.csv).",
    )
    parser.add_argument(
        "--append",
        action="store_true",
        help="Append to an existing CSV file instead of overwriting it.",
    )
    parser.add_argument("--log-memory", action="store_true")
    parser.add_argument(
        "--no-memory-profile",
        action="store_true",
        help="Disable CuPy PeakMemoryHook during timed phases.",
    )
    parser.add_argument(
        "--cudss-reordering",
        type=str,
        choices=CUDSS_REORDERING_ALGS + ("geometric",),
        default=None,
        help=(
            "Override cuDSS reordering: one of CUDSS_CONFIG_REORDERING_ALG "
            "values or 'geometric' for centered geometric nested dissection."
        ),
    )
    parser.add_argument(
        "--cudss-nd-nlevels",
        type=int,
        default=None,
        help="Override cuDSS CUDSS_CONFIG_ND_NLEVELS.",
    )
    parser.add_argument(
        "--cudss-nd-leaf-size",
        type=int,
        default=2048,
        help=(
            "Target maximum orbitals per cuDSS ND leaf when using "
            "--cudss-reordering geometric (default: 2048). Used to infer "
            "nlevels automatically unless --cudss-nd-nlevels is set."
        ),
    )
    parser.add_argument(
        "--cudss-host-nthreads",
        type=int,
        default=None,
        help="Override cuDSS CUDSS_CONFIG_HOST_NTHREADS.",
    )
    parser.add_argument(
        "--cudss-threading-lib",
        type=str,
        default=None,
        help=(
            "Path to cuDSS host-threading library (e.g. libcudss_mtlayer_gomp.so.1) "
            "or 'auto' to locate it from CUDSS_THREADING_LIB / CUDSS_LIB_DIR."
        ),
    )
    parser.add_argument(
        "--grumps-provider",
        type=str,
        choices=("auto", "lu", "subtree_lu", "sparse_ldlt", "team_ldlt"),
        default=None,
        help="Override GRUMPS factorization provider.",
    )
    parser.add_argument(
        "--grumps-reordering",
        type=str,
        choices=(
            "geometric",
            "amd",
            "md",
            "metis",
            "natural",
            "band_envelope",
            "band_separator",
            "block_separator",
            "ordered",
            "partition_tree",
        ),
        default=None,
        help=(
            "Override GRUMPS ReorderingMethod (default: geometric for "
            "distributed runs, amd for single-rank)."
        ),
    )
    parser.add_argument(
        "--grumps-nd-leaf-size",
        type=int,
        default=1024,
        help=(
            "Target maximum orbitals per geometric ND leaf for GRUMPS "
            "(default: 1024)."
        ),
    )
    parser.add_argument(
        "--grumps-precision",
        type=str,
        choices=("fp32", "fp64"),
        default=None,
        help="Override GRUMPS factor precision (default: fp64).",
    )
    parser.add_argument(
        "--grumps-option",
        action="append",
        dest="grumps_extra_options",
        default=None,
        help="Additional GRUMPS option as KEY=VALUE (repeatable).",
    )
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
        # Path(
        #     "/capstor/store/cscs/pasc/c33/iterative_solver_investigation/data/device_MoS2HfO2_21600a_178560o"
        # ),
        # Path(
        #     "/ritom/scratch/cscs/amaeder/iwcn_width_scaling/mos2_devices/6nm_experiment"
        # ),
        Path(
            "/ritom/scratch/cscs/amaeder/iwcn_width_scaling/mos2_devices/12nm_experiment"
        ),
        # Path(
        #     "/ritom/scratch/cscs/amaeder/iwcn_width_scaling/mos2_devices/24nm_experiment"
        # ),
        # Path(
        #     "/ritom/scratch/cscs/amaeder/iwcn_width_scaling/fake_silicon_devices/dev_30x9x9"
        # ),
        # Path(
        #     "/ritom/scratch/cscs/amaeder/iwcn_width_scaling/fake_silicon_devices/dev_30x6x6"
        # ),
    ]
    energies = (
        args.energies
        if args.energies is not None
        else [float(e) for e in np.linspace(args.e_min, args.e_max, args.n_energies)]
    )

    grumps_options = parse_grumps_cli_options(
        provider=args.grumps_provider,
        reordering=args.grumps_reordering,
        precision=args.grumps_precision,
        extra_options=args.grumps_extra_options,
    )

    for idx, path in enumerate(device_paths):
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
            append=args.append or (args.csv_path is not None and idx > 0),
            log_memory=args.log_memory,
            track_memory=not args.no_memory_profile,
            cudss_reordering=args.cudss_reordering,
            cudss_nd_nlevels=args.cudss_nd_nlevels,
            cudss_nd_leaf_size=args.cudss_nd_leaf_size,
            cudss_host_nthreads=args.cudss_host_nthreads,
            cudss_threading_lib=args.cudss_threading_lib,
            grumps_options=grumps_options,
            grumps_nd_leaf_size=args.grumps_nd_leaf_size,
        )
