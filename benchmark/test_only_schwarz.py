# Copyright (c) 2024-2026 ETH Zurich and the authors of the quatrex package.

"""Benchmark single-level Overlapping Schwarz + Block GMRES (serial & distributed)."""

import argparse
import sys
import time
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import numpy as np

# Ensure sibling benchmark modules are importable regardless of cwd.
sys.path.insert(0, str(Path(__file__).resolve().parent))

from common import (
    DEFAULT_OUTPUT_ROOT,
    BenchmarkRow,
    DomainSizeSpec,
    PartitionSpec,
    append_result_csv,
    build_verified_partition,
    extract_factorize_breakdown,
    format_domain_size,
    format_partitions,
    infer_partitions,
    max_time_across_ranks,
    parse_domain_size,
    parse_grumps_cli_options,
    parse_partitions,
    prepare_rhs_for_precond,
    print_memory_usage,
    resolve_schwarz_dtypes_and_solver_factory,
    solve_energy_point,
    sync_and_barrier,
    timed_analyze,
    timed_factorize,
)
from flops import estimate_gmres_solve_flops, estimate_schwarz_factorize_flops
from generate import BenchmarkSystem
from memory_tracker import (
    bytes_to_gib,
    elementwise_max_ranks,
    estimate_sparse_bytes,
    format_count,
    format_rank_gib,
    print_schwarz_memory_summary,
    reduce_max_sum_int,
    snapshot_memory,
    track_phase_memory,
)
from plot_results import format_obc_tag, format_schwarz_options_tag, generate_plots

from qtmg.schwarz.schwarz import SchwarzPreconditioner
from qttools import xp
from qttools.comm import comm
from qttools.profiling import Profiler
from qttools.utils.gpu_utils import free_mempool, get_host
from qttools.wave_function_solver.solver import WFSolver
from quatrex.device.nested_dissection import (
    atom_graph_from_dcsx,
    nested_dissection_orbitals,
)


def _parse_chunk_size(val: str) -> int | None:
    if val.strip().lower() in ("none", "all", "0"):
        return None
    return int(val)


def _build_grumps_subdomain_nd(
    system: BenchmarkSystem,
    overlapping: Any,
    redistributor: Any,
    *,
    atom_graph: Any,
    orbitals_per_atom: np.ndarray,
    atom_of_orb: np.ndarray,
    leaf_size: int = 1024,
) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """Builds per-subdomain geometric ND ``(partition_tree, partition_perm)`` for GRUMPS."""
    local_domains = (
        list(redistributor.local_domain_ids)
        if redistributor is not None
        else list(range(overlapping.n_domains))
    )
    atom_coords = np.asarray(get_host(system.device.atom_coordinates), dtype=np.float64)
    trees: list[np.ndarray] = []
    perms: list[np.ndarray] = []
    for dom_id in local_domains:
        idx = np.asarray(get_host(overlapping.indices[dom_id]), dtype=np.int64)
        if idx.size == 0:
            trees.append(np.zeros((0, 3), dtype=np.int64))
            perms.append(np.zeros((0,), dtype=np.int64))
            continue
        sub_atoms = np.unique(atom_of_orb[idx])
        sub_opa = orbitals_per_atom[sub_atoms]
        if int(sub_opa.sum()) != int(idx.size):
            raise ValueError(
                f"Subdomain {dom_id} orbital set ({idx.size}) is not aligned to whole "
                f"atoms ({int(sub_opa.sum())}); cannot use atom-level geometric ND."
            )
        sub_coords = atom_coords[sub_atoms]
        sub_graph = atom_graph[sub_atoms, :][:, sub_atoms].tocsr()
        nd = nested_dissection_orbitals(
            atom_coordinates=sub_coords,
            orbitals_per_atom=sub_opa,
            max_depth=None,
            graph=sub_graph,
            max_leaf_orbitals=leaf_size,
            complete_depth=None,
        )
        trees.append(
            np.ascontiguousarray(
                [(b.orb_start, b.orb_stop, b.parent) for b in nd.blocks],
                dtype=np.int64,
            )
        )
        # overlapping.indices[dom_id] orders core orbitals before overlap orbitals,
        # whereas sub_atoms = np.unique(...) is sorted by global atom/orbital ID.
        # Compose with argsort(idx) so perm[new_pos] indexes into a_k's local order.
        sort_to_local = np.argsort(idx, kind="stable")
        perms.append(
            np.ascontiguousarray(sort_to_local[nd.orbital_perm], dtype=np.int64)
        )
    return trees, perms


def run_benchmark(
    device_dir: Path,
    energies: Sequence[float],
    overlap_distances: Sequence[float],
    domain_sizes: Sequence[DomainSizeSpec] | None,
    cap_strengths: Sequence[float],
    chunk_sizes: Sequence[int | None],
    *,
    partitions_list: Sequence[PartitionSpec] | None = None,
    low_rank_obc: bool | None = None,
    woodbury_obc: bool = False,
    woodbury_cap: bool = False,
    woodbury_rhs_chunk_size: int | None = None,
    split_contacts: bool = False,
    split_reflected: bool = False,
    solver_factory: Callable[[], WFSolver] | None = None,
    subdomain_solver: str = "auto",
    subdomain_precision: str = "fp64",
    partition_balance: str = "uniform",
    domain_owner_balance: str = "contiguous",
    grumps_options: dict[str, Any] | None = None,
    grumps_nd_leaf_size: int = 1024,
    output_dir: Path = DEFAULT_OUTPUT_ROOT,
    csv_path: Path | None = None,
    append: bool = False,
    rtol: float = 1e-6,
    restart: int = 100,
    maxiter: int = 100,
    reanalyze: bool = False,
    n_samples: int = 1,
    warmup: bool = False,
    save_plots: bool = True,
    save_partition_plots: bool = True,
    log_memory: bool = False,
    track_memory: bool = True,
) -> Path | None:
    """Runs the distributed Schwarz + Block GMRES benchmark for a single device.

    Parameters
    ----------
    device_dir : Path
        Path to the device directory (containing ``quatrex_config.toml``)
        or directly to the TOML config file.
    energies : Sequence[float]
        Energy points (eV) to assemble and solve on the fly.
    overlap_distances : Sequence[float]
        Overlap distances (in Angstrom) to sweep.
    domain_sizes : Sequence[DomainSizeSpec] or None
        Target 3D subdomain lengths ``(da, db, dc)`` (in Angstrom) along
        lattice vectors ``(a, b, c)`` to sweep (``None`` on an axis means no
        splitting). Mutually exclusive with ``partitions_list``.
    cap_strengths : Sequence[float]
        Quadratic CAP strengths (eV) to sweep.
    chunk_sizes : Sequence[int | None]
        Block GMRES RHS chunk sizes (``None`` solves all columns at once).
    partitions_list : Sequence[PartitionSpec], optional
        Explicit 3D partition counts ``(pa, pb, pc)`` along lattice vectors
        ``(a, b, c)`` to sweep. Mutually exclusive with ``domain_sizes``.
    low_rank_obc : bool, optional
        If provided, overrides ``config.qtbm.low_rank_obc``.
    solver_factory : Callable[[], WFSolver], optional
        Factory returning subdomain direct solvers. Defaults to ``cuDSS`` on
        CuPy and ``SuperLU`` on NumPy.
    output_dir : Path, optional
        Root output directory for CSV results, partition plots, and profiler
        logs (never writes into the device directory).
    csv_path : Path, optional
        Explicit path for the output CSV file. Defaults to a descriptive
        filename under ``output_dir / device_name``.
    append : bool, optional
        If ``True``, appends rows to an existing CSV file at ``csv_path``.
        If ``False`` (default), overwrites any existing CSV file at the
        start of the run so plots reflect only the current run.
    rtol : float, optional
        Relative GMRES convergence tolerance.
    restart : int, optional
        GMRES restart parameter.
    maxiter : int, optional
        Maximum number of GMRES outer cycles.
    reanalyze : bool, optional
        If ``True``, resets the preconditioner before every sample at every
        energy point so ``analyze()`` is timed every time. If ``False``
        (default), mirrors ``QTBM`` by sampling ``analyze()`` ``n_samples``
        times beforehand on the first valid energy point and reusing
        symbolic analysis afterward (only updating numerical values).
    n_samples : int, optional
        Number of timed repetitions for beforehand symbolic analysis and
        per-energy factorization and GMRES solves. Default is ``1``.
    warmup : bool, optional
        If ``True``, performs one untimed warmup analyze + factorize + solve
        using a separate temporary preconditioner on the first valid energy
        point to avoid first-call JIT/NCCL overhead.
    save_plots : bool, optional
        If ``True`` (default), generates Schwarz iteration and timing plots
        on rank 0 into ``output_dir / device_name / "plots"`` at the end of
        the run.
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

    if (domain_sizes is None) == (partitions_list is None):
        raise ValueError("Specify exactly one of 'domain_sizes' or 'partitions_list'.")
    if domain_sizes is not None and len(domain_sizes) == 0:
        raise ValueError("domain_sizes must be non-empty when provided.")
    if partitions_list is not None and len(partitions_list) == 0:
        raise ValueError("partitions_list must be non-empty when provided.")

    if split_reflected and not split_contacts:
        raise ValueError("--split-reflected requires --split-contacts.")

    print(
        f"low_rank_obc={low_rank_obc}, woodbury_obc={woodbury_obc}, "
        f"woodbury_cap={woodbury_cap}, split_contacts={split_contacts}, "
        f"split_reflected={split_reflected}",
        flush=True,
    )

    free_mempool()
    snap_baseline_local = snapshot_memory(None)

    system = BenchmarkSystem.from_config(
        device_dir,
        low_rank_obc=low_rank_obc,
        woodbury_obc=woodbury_obc,
    )
    if split_reflected and not system.low_rank_obc:
        raise ValueError("--split-reflected is only applicable when low_rank_obc=True.")
    subcomm = system.comm
    backend = xp.__name__

    free_mempool()
    sync_and_barrier(subcomm)
    baseline_outside_max, _ = reduce_max_sum_int(
        snap_baseline_local.outside_pool, subcomm
    )
    snap_static_sys = snapshot_memory(subcomm)
    static_system_max = snap_static_sys.pool_used_max
    static_system_sum = snap_static_sys.pool_used_sum

    device_out_dir = Path(output_dir) / system.name
    if comm.rank == 0:
        device_out_dir.mkdir(parents=True, exist_ok=True)
    sync_and_barrier(subcomm)

    if partitions_list is not None:
        split_specs: list[tuple[DomainSizeSpec | None, PartitionSpec]] = [
            (None, p) for p in partitions_list
        ]
    else:
        assert domain_sizes is not None
        split_specs = [
            (d, infer_partitions(system.lattice_vectors, d)) for d in domain_sizes
        ]

    obc_tag = format_obc_tag(
        low_rank_obc=system.low_rank_obc,
        woodbury_obc=system.woodbury_obc,
        woodbury_cap=woodbury_cap,
        woodbury_rhs_chunk_size=woodbury_rhs_chunk_size,
    )
    run_tag = format_schwarz_options_tag(
        backend=backend,
        n_ranks=subcomm.size,
        low_rank_obc=system.low_rank_obc,
        woodbury_obc=system.woodbury_obc,
        woodbury_cap=woodbury_cap,
        woodbury_rhs_chunk_size=woodbury_rhs_chunk_size,
        domain_size=(
            [format_domain_size(d) for d in domain_sizes]
            if domain_sizes is not None
            else None
        ),
        partitions=[format_partitions(p) for _, p in split_specs],
        overlap=[float(o) for o in overlap_distances],
        cap_strength=[float(c) for c in cap_strengths],
        chunk_size=list(chunk_sizes),
        rtol=rtol,
        restart=restart,
        maxiter=maxiter,
        reanalyze=reanalyze,
        split_contacts=split_contacts,
        split_reflected=split_reflected,
    )
    if csv_path is None:
        csv_path = device_out_dir / f"schwarz_{system.name}_{run_tag}.csv"
    else:
        csv_path = Path(csv_path)

    if not append:
        if comm.rank == 0 and csv_path.exists():
            csv_path.unlink()
        sync_and_barrier(subcomm)

    profiler = Profiler()
    profiler.set_parameters(
        print_path=device_out_dir
        / f"only_schwarz_benchmark_{system.name}_{run_tag}.out",
    )

    # Build and verify all (overlap, split) partitions and redistributors once.
    partition_configs = []
    for overlap in overlap_distances:
        for dom_spec, part_spec in split_specs:
            partitions, overlapping, redistributor = build_verified_partition(
                system,
                overlap,
                domain_size=dom_spec,
                partitions=part_spec if dom_spec is None else None,
                partition_balance=partition_balance,
                domain_owner_balance=domain_owner_balance,
                save_plot=save_partition_plots,
                plot_path=device_out_dir,
            )
            partition_configs.append(
                (
                    overlap,
                    format_domain_size(dom_spec),
                    partitions,
                    overlapping,
                    redistributor,
                )
            )

    free_mempool()
    sync_and_barrier(subcomm)
    snap_static_part = snapshot_memory(subcomm)
    static_partition_max = max(0, snap_static_part.pool_used_max - static_system_max)

    if n_samples < 1:
        raise ValueError(f"n_samples must be >= 1, got {n_samples}.")

    energy_list = [float(e) for e in energies]
    warmed_up = not warmup

    # Determine whether GRUMPS should use per-subdomain geometric nested dissection.
    effective_grumps_options = (
        dict(grumps_options) if grumps_options is not None else None
    )
    grumps_reord_opt = (
        str(effective_grumps_options.get("ReorderingMethod", "")).lower()
        if effective_grumps_options is not None
        else ""
    )
    use_grumps_geometric = subdomain_solver.strip().lower() == "grumps" and (
        grumps_reord_opt in ("", "geometric")
    )
    grumps_atom_graph = None
    grumps_opa = None
    grumps_atom_of_orb = None
    if use_grumps_geometric:
        t_graph0 = time.perf_counter()
        grumps_opa = np.diff(
            np.asarray(get_host(system.device.orbital_offsets), dtype=np.int64)
        )
        grumps_atom_of_orb = np.repeat(
            np.arange(grumps_opa.size, dtype=np.int64), grumps_opa
        )
        grumps_atom_graph = atom_graph_from_dcsx(
            [system.qtbm.bare_system_matrix], grumps_opa
        )
        t_graph = max_time_across_ranks(time.perf_counter() - t_graph0, subcomm)
        if comm.rank == 0:
            print(
                f"Built atom graph for GRUMPS subdomain geometric ND in {t_graph:.2f}s",
                flush=True,
            )

    # Keep one SchwarzPreconditioner alive per (partition, cap_strength) across energies
    # so symbolic analysis is reused while bounding GPU memory footprint.
    for (
        overlap,
        domain_size,
        partitions,
        overlapping,
        redistributor,
    ) in partition_configs:
        grumps_trees = None
        grumps_perms = None
        if use_grumps_geometric:
            assert grumps_opa is not None and grumps_atom_of_orb is not None
            t_nd0 = time.perf_counter()
            grumps_trees, grumps_perms = _build_grumps_subdomain_nd(
                system,
                overlapping,
                redistributor,
                atom_graph=grumps_atom_graph,
                orbitals_per_atom=grumps_opa,
                atom_of_orb=grumps_atom_of_orb,
                leaf_size=grumps_nd_leaf_size,
            )
            t_nd = max_time_across_ranks(time.perf_counter() - t_nd0, subcomm)
            if comm.rank == 0:
                print(
                    f"Computed per-subdomain GRUMPS geometric ND (leaf={grumps_nd_leaf_size}) "
                    f"for splits={partitions} ov={overlap} in {t_nd:.2f}s",
                    flush=True,
                )

        for cap_strength in cap_strengths:
            cap_val = float(cap_strength)
            precond_is_complex, precond_dtype, subdomain_solver_factory = (
                resolve_schwarz_dtypes_and_solver_factory(
                    system,
                    cap_strength=cap_val,
                    woodbury_cap=woodbury_cap,
                    solver_factory=solver_factory,
                    subdomain_solver=subdomain_solver,
                    subdomain_precision=subdomain_precision,
                    grumps_options=effective_grumps_options,
                    grumps_partition_trees=grumps_trees,
                    grumps_partition_perms=grumps_perms,
                )
            )

            with SchwarzPreconditioner(
                overlapping,
                subdomain_solver_factory,
                cap_strength=cap_val,
                mode="ras",
                dtype=precond_dtype,
                redistributor=redistributor,
                woodbury_cap=woodbury_cap,
                woodbury_rhs_chunk_size=woodbury_rhs_chunk_size,
            ) as precond:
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
                        is_real_packed = (
                            system.system_matrix_is_real
                            and not xp.iscomplexobj(rhs_work)
                        )
                        rhs_groups = system.get_rhs_column_groups(
                            split_contacts=split_contacts,
                            split_reflected=split_reflected,
                            is_real_packed=is_real_packed,
                        )
                        a_bytes_max, _ = reduce_max_sum_int(
                            estimate_sparse_bytes(a_mat), subcomm
                        )
                        rhs_bytes_max, _ = reduce_max_sum_int(
                            estimate_sparse_bytes(rhs_work), subcomm
                        )

                        if not warmed_up:
                            with SchwarzPreconditioner(
                                overlapping,
                                subdomain_solver_factory,
                                cap_strength=cap_val,
                                mode="ras",
                                dtype=precond_dtype,
                                redistributor=redistributor,
                                woodbury_cap=woodbury_cap,
                                woodbury_rhs_chunk_size=woodbury_rhs_chunk_size,
                            ) as w_precond:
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
                            free_mempool()
                            sync_and_barrier(subcomm)
                            warmed_up = True

                        if log_memory:
                            print_memory_usage(
                                f"Before schwarz analyze/factorize, E={energy:.3f} eV",
                                only_zero_rank=True,
                            )

                        # When reusing symbolic analysis, collect n_samples timed
                        # analysis samples beforehand on the first valid energy point,
                        # leaving precond analyzed after the final sample.
                        analyze_times: list[float] | None = None
                        analyze_mem_samples: (
                            list[tuple[int, int, int, int, int, list[int], list[int]]]
                            | None
                        ) = None
                        if not reanalyze and not precond.is_analyzed:
                            analyze_times = []
                            analyze_mem_samples = []
                            for sample_idx in range(n_samples):
                                if sample_idx > 0:
                                    precond.reset()
                                with track_phase_memory(
                                    subcomm, enable_hook=track_memory
                                ) as mem_an:
                                    t_an = timed_analyze(
                                        precond,
                                        a_mat,
                                        subcomm=subcomm,
                                        profiler=profiler,
                                        label=f"schwarz analyze, energy={energy}",
                                    )
                                assert mem_an.stats is not None
                                analyze_times.append(t_an)
                                analyze_mem_samples.append(
                                    (
                                        mem_an.stats.pool_peak_max,
                                        mem_an.stats.pool_peak_sum,
                                        mem_an.stats.after.pool_used_max,
                                        mem_an.stats.device_peak_max,
                                        mem_an.stats.device_peak_sum,
                                        mem_an.stats.pool_peak_per_rank,
                                        mem_an.stats.device_peak_per_rank,
                                    )
                                )

                        for sample_idx in range(n_samples):
                            if reanalyze:
                                if precond.is_analyzed:
                                    precond.reset()
                                with track_phase_memory(
                                    subcomm, enable_hook=track_memory
                                ) as mem_an:
                                    t_analyze = timed_analyze(
                                        precond,
                                        a_mat,
                                        subcomm=subcomm,
                                        profiler=profiler,
                                        label=f"schwarz analyze, energy={energy}",
                                    )
                                assert mem_an.stats is not None
                                an_peak_max = mem_an.stats.pool_peak_max
                                an_peak_sum = mem_an.stats.pool_peak_sum
                                after_an_max = mem_an.stats.after.pool_used_max
                                an_dev_max = mem_an.stats.device_peak_max
                                an_dev_sum = mem_an.stats.device_peak_sum
                                an_pool_ranks = mem_an.stats.pool_peak_per_rank
                                an_dev_ranks = mem_an.stats.device_peak_per_rank
                                did_analyze = True
                            elif (
                                analyze_times is not None
                                and analyze_mem_samples is not None
                            ):
                                t_analyze = analyze_times[sample_idx]
                                (
                                    an_peak_max,
                                    an_peak_sum,
                                    after_an_max,
                                    an_dev_max,
                                    an_dev_sum,
                                    an_pool_ranks,
                                    an_dev_ranks,
                                ) = analyze_mem_samples[sample_idx]
                                did_analyze = True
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
                                did_analyze = False

                            free_mempool()
                            fac_ev_start = len(profiler.eventlog)
                            with track_phase_memory(
                                subcomm, enable_hook=track_memory
                            ) as mem_fac:
                                t_factorize = timed_factorize(
                                    precond,
                                    a_mat,
                                    subcomm=subcomm,
                                    profiler=profiler,
                                    label=f"schwarz factorize, energy={energy}",
                                )
                            fac_breakdown = extract_factorize_breakdown(
                                profiler.eventlog[fac_ev_start:],
                                t_factorize,
                                subcomm,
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
                            t_pre = t_analyze + t_factorize

                            precond_mem = precond.get_memory_info()
                            fac_flops = estimate_schwarz_factorize_flops(
                                precond_mem,
                                t_factorize=t_factorize,
                                t_fac_cudss_max=(
                                    fac_breakdown.cudss[2]
                                    if fac_breakdown.cudss is not None
                                    else float("nan")
                                ),
                                subcomm=subcomm,
                            )
                            n_local_doms_max, _ = reduce_max_sum_int(
                                int(precond_mem["n_local_domains"]), subcomm
                            )
                            _, sub_nnz_global = reduce_max_sum_int(
                                int(precond_mem["submatrix_nnz_sum"]), subcomm
                            )
                            submatrices_max, _ = reduce_max_sum_int(
                                int(precond_mem["submatrix_bytes"]), subcomm
                            )
                            woodbury_max, _ = reduce_max_sum_int(
                                int(precond_mem["woodbury_total_bytes"]), subcomm
                            )
                            _, woodbury_rank_sum = reduce_max_sum_int(
                                int(precond_mem["woodbury_rank_sum"]), subcomm
                            )
                            if precond_mem["lu_nnz_sum"] is not None:
                                _, lu_nnz_global = reduce_max_sum_int(
                                    int(precond_mem["lu_nnz_sum"]), subcomm
                                )
                                fill_in_ratio = (
                                    lu_nnz_global / sub_nnz_global
                                    if sub_nnz_global > 0
                                    else float("nan")
                                )
                            else:
                                lu_nnz_global = 0
                                fill_in_ratio = float("nan")

                            if precond_mem["cudss_perm_dev_bytes_sum"] is not None:
                                cudss_perm_est_max, _ = reduce_max_sum_int(
                                    int(precond_mem["cudss_perm_dev_bytes_sum"]),
                                    subcomm,
                                )
                            else:
                                cudss_perm_est_max = None

                            if log_memory and sample_idx == 0:
                                print_memory_usage(
                                    f"After schwarz factorize, E={energy:.3f} eV",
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
                                        system if system.low_rank_obc else None
                                    ),
                                    rhs_groups=rhs_groups,
                                    profiler=profiler,
                                    log_memory=log_memory and sample_idx == 0,
                                    track_memory=track_memory,
                                )

                                gmres_dtype = xp.result_type(
                                    rhs_work.dtype, a_mat.dtype, precond_dtype
                                )
                                solve_flops = estimate_gmres_solve_flops(
                                    a_mat=a_mat,
                                    precond_mem=precond_mem,
                                    n_global_rows=system.n_orbitals,
                                    rhs_cols=res.rhs_cols,
                                    chunk_iters=res.chunk_iters,
                                    total_matvecs=res.total_matvecs,
                                    gmres_dtype=gmres_dtype,
                                    t_solve=res.t_solve,
                                    subcomm=subcomm,
                                    chunk_size=chunk_size,
                                    rhs_groups=rhs_groups,
                                    restart=restart,
                                )

                                peak_pool_per_rank = elementwise_max_ranks(
                                    an_pool_ranks,
                                    fac_pool_ranks,
                                    res.mem_solve_peak_per_rank,
                                    res.mem_woodbury_recover_peak_per_rank,
                                )
                                peak_dev_per_rank = elementwise_max_ranks(
                                    an_dev_ranks,
                                    fac_dev_ranks,
                                    res.mem_solve_device_peak_per_rank,
                                    res.mem_woodbury_recover_device_peak_per_rank,
                                )
                                peak_pool_max = max(
                                    an_peak_max,
                                    fac_peak_max,
                                    res.mem_solve_peak_max,
                                    res.mem_woodbury_recover_peak_max,
                                )
                                peak_pool_sum = max(
                                    an_peak_sum,
                                    fac_peak_sum,
                                    res.mem_solve_peak_sum,
                                    res.mem_woodbury_recover_peak_sum,
                                )
                                peak_dev_max = max(
                                    an_dev_max,
                                    fac_dev_max,
                                    res.mem_solve_device_peak_max,
                                    res.mem_woodbury_recover_device_peak_max,
                                )
                                peak_dev_sum = max(
                                    an_dev_sum,
                                    fac_dev_sum,
                                    res.mem_solve_device_peak_sum,
                                    res.mem_woodbury_recover_device_peak_sum,
                                )

                                row = BenchmarkRow(
                                    device=system.name,
                                    backend=backend,
                                    n_ranks=subcomm.size,
                                    low_rank_obc=system.low_rank_obc,
                                    matrix_dtype=str(xp.dtype(a_mat.dtype)),
                                    precond_dtype=str(xp.dtype(precond_dtype)),
                                    energy=res.energy,
                                    sample=sample_idx,
                                    reanalyzed=res.reanalyzed,
                                    domain_size=domain_size,
                                    overlap=float(overlap),
                                    partitions=format_partitions(partitions),
                                    n_domains=overlapping.n_domains,
                                    cap_strength=cap_val,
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
                                    t_assemble=res.t_assemble,
                                    t_analyze=res.t_analyze,
                                    t_factorize=res.t_factorize,
                                    t_pre=res.t_pre,
                                    t_solve=res.t_solve,
                                    t_woodbury=res.t_woodbury,
                                    woodbury_obc=system.woodbury_obc,
                                    woodbury_cap=woodbury_cap,
                                    woodbury_rhs_chunk_size=(
                                        "None"
                                        if woodbury_rhs_chunk_size is None
                                        else str(woodbury_rhs_chunk_size)
                                    ),
                                    rtol=rtol,
                                    restart=restart,
                                    maxiter=maxiter,
                                    reanalyze=reanalyze,
                                    split_contacts=split_contacts,
                                    split_reflected=split_reflected,
                                    solver_dtype=str(precond_mem["solver_dtype"]),
                                    solver_property=str(precond_mem["solver_property"]),
                                    solver_view=str(precond_mem["solver_view"]),
                                    solver_is_complex=bool(
                                        precond_mem["solver_is_complex"]
                                    ),
                                    n_local_domains_max=n_local_doms_max,
                                    sub_nnz_global=sub_nnz_global,
                                    lu_nnz_global=lu_nnz_global,
                                    fill_in_ratio=fill_in_ratio,
                                    woodbury_rank_sum=woodbury_rank_sum,
                                    mem_baseline_outside_gib=bytes_to_gib(
                                        baseline_outside_max
                                    ),
                                    mem_static_system_gib=bytes_to_gib(
                                        static_system_max
                                    ),
                                    mem_static_partition_gib=bytes_to_gib(
                                        static_partition_max
                                    ),
                                    mem_assembled_a_gib=bytes_to_gib(a_bytes_max),
                                    mem_assembled_rhs_gib=bytes_to_gib(rhs_bytes_max),
                                    mem_analyze_peak_gib=bytes_to_gib(an_peak_max),
                                    mem_after_analyze_gib=bytes_to_gib(after_an_max),
                                    mem_factor_peak_gib=bytes_to_gib(fac_peak_max),
                                    mem_after_factor_gib=bytes_to_gib(after_fac_max),
                                    mem_submatrices_gib=bytes_to_gib(submatrices_max),
                                    mem_cudss_live_gib=bytes_to_gib(cudss_live_max),
                                    mem_cudss_perm_est_gib=(
                                        bytes_to_gib(cudss_perm_est_max)
                                        if cudss_perm_est_max is not None
                                        else float("nan")
                                    ),
                                    mem_woodbury_gib=bytes_to_gib(woodbury_max),
                                    mem_gmres_peak_gib=bytes_to_gib(
                                        res.mem_solve_peak_max
                                    ),
                                    mem_woodbury_recover_peak_gib=(
                                        bytes_to_gib(res.mem_woodbury_recover_peak_max)
                                        if system.low_rank_obc
                                        else float("nan")
                                    ),
                                    mem_gmres_v_basis_alloc_gib=bytes_to_gib(
                                        res.mem_gmres_v_basis_alloc_max
                                    ),
                                    mem_gmres_v_basis_used_gib=bytes_to_gib(
                                        res.mem_gmres_v_basis_used_max
                                    ),
                                    mem_gmres_subspace_gib=bytes_to_gib(
                                        res.mem_gmres_subspace_max
                                    ),
                                    mem_gmres_subspace_sum_gib=bytes_to_gib(
                                        res.mem_gmres_subspace_sum
                                    ),
                                    mem_peak_pool_max_gib=bytes_to_gib(peak_pool_max),
                                    mem_peak_pool_sum_gib=bytes_to_gib(peak_pool_sum),
                                    mem_peak_device_max_gib=bytes_to_gib(peak_dev_max),
                                    mem_peak_device_sum_gib=bytes_to_gib(peak_dev_sum),
                                    mem_peak_pool_per_rank_gib=format_rank_gib(
                                        peak_pool_per_rank
                                    ),
                                    mem_peak_device_per_rank_gib=format_rank_gib(
                                        peak_dev_per_rank
                                    ),
                                    mem_after_factor_per_rank_gib=format_rank_gib(
                                        after_fac_ranks
                                    ),
                                    **fac_breakdown.to_csv_fields(),
                                    **res.solve_breakdown.to_csv_fields(),
                                    flops_factorize=fac_flops.flops_factorize,
                                    flops_factorize_cudss=fac_flops.flops_factorize_cudss,
                                    flops_solve=solve_flops.flops_solve,
                                    tflops_factorize=fac_flops.tflops_factorize,
                                    tflops_factorize_cudss=fac_flops.tflops_factorize_cudss,
                                    tflops_solve=solve_flops.tflops_solve,
                                )
                                append_result_csv(csv_path, row)

                                if comm.rank == 0:
                                    sample_str = (
                                        f" sample={sample_idx + 1}/{n_samples}"
                                        if n_samples > 1
                                        else ""
                                    )
                                    fill_str = (
                                        f" lu_nnz={format_count(lu_nnz_global)} ({fill_in_ratio:.2f}x)"
                                        if lu_nnz_global > 0
                                        else ""
                                    )
                                    wb_str = (
                                        f", woodbury={res.t_woodbury:.2f}s"
                                        if system.low_rank_obc
                                        else ""
                                    )
                                    tf_parts = []
                                    if not np.isnan(fac_flops.tflops_factorize):
                                        tf_parts.append(
                                            f"fac={fac_flops.tflops_factorize:.2f}TF/s"
                                        )
                                    if not np.isnan(solve_flops.tflops_solve):
                                        tf_parts.append(
                                            f"solve={solve_flops.tflops_solve:.2f}TF/s"
                                        )
                                    tf_str = (
                                        f" | {' '.join(tf_parts)}" if tf_parts else ""
                                    )
                                    print(
                                        f"[{system.name} | {backend} r={subcomm.size} "
                                        f"obc={obc_tag}] E={res.energy:.3f} eV{sample_str} | "
                                        f"splits={partitions} ov={overlap} cap={cap_val} "
                                        f"chunk={chunk_size} | "
                                        f"A={xp.dtype(a_mat.dtype)} M={xp.dtype(precond_dtype)} "
                                        f"sub={subdomain_solver}/{precond_mem['solver_dtype']}/{precond_mem['solver_view']}{fill_str} "
                                        f"rhs_cols={res.rhs_cols} converged={res.converged} "
                                        f"chunk_iters={res.chunk_iters} "
                                        f"max_iters={res.max_iters} "
                                        f"matvecs={res.total_matvecs} "
                                        f"max_rel_res={res.max_rel_res:.3e} "
                                        f"(asm={res.t_assemble:.2f}s, "
                                        f"analyze={res.t_analyze:.2f}s, "
                                        f"fact={res.t_factorize:.2f}s, "
                                        f"solve={res.t_solve:.2f}s{wb_str}){tf_str} | "
                                        f"peak_pool={bytes_to_gib(peak_pool_max):.2f}GiB/GPU "
                                        f"({bytes_to_gib(peak_pool_sum):.2f}GiB sum, "
                                        f"gmres_sub={bytes_to_gib(res.mem_gmres_subspace_max):.2f}GiB)",
                                        flush=True,
                                    )

                                if (
                                    log_memory
                                    and sample_idx == 0
                                    and res.gmres_estimate is not None
                                ):
                                    print_schwarz_memory_summary(
                                        device=system.name,
                                        energy=res.energy,
                                        n_ranks=subcomm.size,
                                        partitions=partitions,
                                        n_domains=overlapping.n_domains,
                                        n_local_domains_max=n_local_doms_max,
                                        solver_dtype=str(precond_mem["solver_dtype"]),
                                        solver_property=str(
                                            precond_mem["solver_property"]
                                        ),
                                        solver_view=str(precond_mem["solver_view"]),
                                        precond_dtype=str(xp.dtype(precond_dtype)),
                                        sub_nnz_global=sub_nnz_global,
                                        lu_nnz_global=(
                                            lu_nnz_global if lu_nnz_global > 0 else None
                                        ),
                                        fill_in_ratio=fill_in_ratio,
                                        woodbury_rank_sum=woodbury_rank_sum,
                                        rhs_cols=res.rhs_cols,
                                        chunk_size=chunk_size,
                                        restart=restart,
                                        max_iters=res.max_iters,
                                        mem_baseline_outside_max=baseline_outside_max,
                                        mem_static_system_max=static_system_max,
                                        mem_static_system_sum=static_system_sum,
                                        mem_static_partition_max=static_partition_max,
                                        mem_a_max=a_bytes_max,
                                        mem_rhs_max=rhs_bytes_max,
                                        mem_analyze_peak_max=an_peak_max,
                                        mem_after_analyze_max=after_an_max,
                                        mem_factor_peak_max=fac_peak_max,
                                        mem_after_factor_max=after_fac_max,
                                        mem_submatrices_max=submatrices_max,
                                        mem_cudss_live_max=cudss_live_max,
                                        mem_cudss_perm_est_max=cudss_perm_est_max,
                                        mem_woodbury_max=woodbury_max,
                                        mem_gmres_peak_max=res.mem_solve_peak_max,
                                        gmres_est_max=res.gmres_estimate,
                                        mem_gmres_subspace_sum=res.mem_gmres_subspace_sum,
                                        mem_peak_pool_max=peak_pool_max,
                                        mem_peak_pool_sum=peak_pool_sum,
                                        mem_peak_device_max=peak_dev_max,
                                        mem_peak_device_sum=peak_dev_sum,
                                    )

                    precond.clear_woodbury_state()
                    free_mempool()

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
        description="Distributed Overlapping Schwarz + Block GMRES benchmark."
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
        "--woodbury-obc",
        action="store_true",
        help=(
            "When benchmarking full OBC (--no-low-rank-obc), represent OBC "
            "as a low-rank update inside GMRES (two-step matmul) and Schwarz "
            "(Woodbury solver)."
        ),
    )
    parser.add_argument(
        "--woodbury-cap",
        action="store_true",
        help=(
            "Treat the overlap CAP potential as a low-rank update via Woodbury "
            "inside SchwarzPreconditioner."
        ),
    )
    parser.add_argument(
        "--woodbury-rhs-chunk-size",
        type=int,
        default=None,
        help="Optional RHS chunk size when computing W = A_0^{-1} U in WoodburySolver.",
    )
    parser.add_argument(
        "--overlap",
        type=float,
        nargs="+",
        default=[5.0],  # , 1.0],
        help="Overlap distances (Angstrom).",
    )
    split_group = parser.add_mutually_exclusive_group()
    split_group.add_argument(
        "--domain-size",
        type=parse_domain_size,
        nargs="+",
        default=None,
        help=(
            "Target 3D subdomain lengths 'axbxc' along lattice vectors (a, b, c) "
            "in Angstrom (use 0 or none for no split on an axis, e.g. '50x0x0' "
            "or '50x30x0'). Default: 50x0x0."
        ),
    )
    split_group.add_argument(
        "--partitions",
        type=parse_partitions,
        nargs="+",
        default=None,
        help=(
            "Explicit 3D partition counts 'pxxpyxpz' along lattice vectors "
            "(a, b, c) (e.g. '8x1x1' or '8x2x1'). Mutually exclusive with "
            "--domain-size."
        ),
    )
    parser.add_argument(
        "--cap-strength",
        type=float,
        nargs="+",
        default=[0.5],
        help="Quadratic CAP strengths (eV).",
    )
    parser.add_argument(
        "--chunk-size",
        type=_parse_chunk_size,
        nargs="+",
        default=[None],  # , 20],
        help="GMRES RHS chunk sizes (use 'none' for full block).",
    )
    parser.add_argument(
        "--split-contacts",
        action="store_true",
        help=(
            "Solve each contact's RHS modes in a separate Block GMRES call "
            "(chunk_size then splits further within each contact)."
        ),
    )
    parser.add_argument(
        "--split-reflected",
        action="store_true",
        help=(
            "For low-rank OBC, further separate each contact's injected and "
            "reflected modes into separate Block GMRES calls (requires "
            "--split-contacts and --low-rank-obc)."
        ),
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
        help="Explicit CSV output path (defaults to <output-dir>/<device>/schwarz_*.csv).",
    )
    parser.add_argument(
        "--append",
        action="store_true",
        help="Append to an existing CSV file instead of overwriting it.",
    )
    parser.add_argument("--warmup", action="store_true")
    parser.add_argument(
        "--no-plot",
        action="store_true",
        help="Disable automatic plot generation at the end of the benchmark.",
    )
    parser.add_argument("--no-partition-plot", action="store_true")
    parser.add_argument("--log-memory", action="store_true")
    parser.add_argument(
        "--no-memory-profile",
        action="store_true",
        help="Disable CuPy PeakMemoryHook during timed phases.",
    )
    parser.add_argument(
        "--subdomain-solver",
        type=str,
        choices=("auto", "cudss", "grumps", "strumpack", "superlu", "petsc"),
        default="auto",
        help="Direct solver used for Schwarz subdomains (default: auto).",
    )
    parser.add_argument(
        "--subdomain-precision",
        type=str,
        choices=("fp64", "fp32"),
        default="fp64",
        help=(
            "Floating-point precision for Schwarz subdomain direct solves "
            "inside fp64 Block GMRES (default: fp64)."
        ),
    )
    parser.add_argument(
        "--partition-balance",
        type=str,
        choices=("uniform", "core", "extended"),
        default="uniform",
        help=(
            "Axis cut-point balancing mode for domain decomposition: "
            "'uniform' (default), 'core' (equal core orbitals), or "
            "'extended' (equal core+overlap orbitals)."
        ),
    )
    parser.add_argument(
        "--domain-owner-balance",
        type=str,
        choices=("contiguous", "weighted"),
        default="contiguous",
        help=(
            "Domain-to-rank assignment strategy: 'contiguous' (default) or "
            "'weighted' (LPT bin-packing by extended domain size)."
        ),
    )
    parser.add_argument(
        "--grumps-provider",
        type=str,
        choices=("auto", "lu", "subtree_lu", "sparse_ldlt", "team_ldlt"),
        default=None,
        help="Override GRUMPS factorization provider when --subdomain-solver grumps.",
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
        help="Override GRUMPS ReorderingMethod (default: geometric per-subdomain ND).",
    )
    parser.add_argument(
        "--grumps-nd-leaf-size",
        type=int,
        default=1024,
        help="Target maximum leaf orbitals for GRUMPS per-subdomain geometric ND (default: 1024).",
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
        #     "/ritom/scratch/cscs/amaeder/iwcn_width_scaling/fake_silicon_devices/dev_30x6x6"
        # ),
        # Path(
        #     "/ritom/scratch/cscs/amaeder/iwcn_width_scaling/fake_silicon_devices/dev_30x9x9"
        # ),
    ]
    energies = (
        args.energies
        if args.energies is not None
        else [float(e) for e in np.linspace(args.e_min, args.e_max, args.n_energies)]
    )

    domain_sizes = (
        args.domain_size
        if args.domain_size is not None
        else (None if args.partitions is not None else [(50.0, None, None)])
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
            overlap_distances=args.overlap,
            domain_sizes=domain_sizes,
            cap_strengths=args.cap_strength,
            chunk_sizes=args.chunk_size,
            partitions_list=args.partitions,
            low_rank_obc=args.low_rank_obc,
            woodbury_obc=args.woodbury_obc,
            woodbury_cap=args.woodbury_cap,
            woodbury_rhs_chunk_size=args.woodbury_rhs_chunk_size,
            split_contacts=args.split_contacts,
            split_reflected=args.split_reflected,
            subdomain_solver=args.subdomain_solver,
            subdomain_precision=args.subdomain_precision,
            partition_balance=args.partition_balance,
            domain_owner_balance=args.domain_owner_balance,
            grumps_options=grumps_options,
            grumps_nd_leaf_size=args.grumps_nd_leaf_size,
            output_dir=args.output_dir,
            csv_path=args.csv_path,
            append=args.append or (args.csv_path is not None and idx > 0),
            rtol=args.rtol,
            restart=args.restart,
            maxiter=args.maxiter,
            reanalyze=args.reanalyze,
            n_samples=args.n_samples,
            warmup=args.warmup,
            save_plots=not args.no_plot,
            save_partition_plots=not args.no_partition_plot,
            log_memory=args.log_memory,
            track_memory=not args.no_memory_profile,
        )
