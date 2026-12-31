# Copyright (c) 2024-2026 ETH Zurich and the authors of the quatrex package.

"""Shared utilities for distributed Schwarz and two-level GMRES benchmarks."""

import csv
import sys
import time
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np

from qtmg.gmres.gmres import _balanced_chunk_bounds, gmres
from qtmg.partitioning.core_partitioner import partition_orbitals
from qtmg.partitioning.overlap_addition import OverlappingPartition, add_overlap
from qtmg.partitioning.verification import verify_partition
from qtmg.partitioning.visualization import plot_overlapping_partition
from qtmg.redistribution import DomainRedistributor, balanced_domain_owner
from qttools import NDArray, xp
from qttools.comm import comm
from qttools.comm.comm import _SubCommunicator
from qttools.profiling import Profiler
from qttools.utils.gpu_utils import free_mempool, get_host, synchronize_device
from qttools.utils.memory_utils import _get_host_meminfo
from qttools.wave_function_solver import Grumps, PETSc, Strumpack, SuperLU, cuDSS
from qttools.wave_function_solver.solver import WFSolver

# Ensure sibling generate.py is importable regardless of cwd.
_BENCHMARK_DIR = Path(__file__).resolve().parent
if str(_BENCHMARK_DIR) not in sys.path:
    sys.path.insert(0, str(_BENCHMARK_DIR))

from generate import (  # noqa: E402, F401
    BenchmarkSystem,
    expand_lattice,
    read_periodicity,
)
from memory_tracker import (  # noqa: E402
    GMRESMemoryEstimate,
    PhaseMemoryStats,
    estimate_gmres_memory,
    reduce_max_sum_int,
    track_phase_memory,
)

DEFAULT_OUTPUT_ROOT = _BENCHMARK_DIR.parent / "dev" / "benchmarks"

DomainSizeSpec = tuple[float | None, float | None, float | None]
PartitionSpec = tuple[int, int, int]
_NO_SPLIT_TOKENS = frozenset({"0", "0.0", "none", "inf"})


def parse_domain_size(val: str) -> DomainSizeSpec:
    """Parses a 3D target domain-size spec ``axbxc`` along lattice vectors ``(a, b, c)``.

    Use ``0`` or ``none`` on an axis for no splitting (1 partition) along that axis.
    1D and 2D shorthand inputs are rejected.
    """
    parts = [p.strip() for p in val.strip().lower().split("x")]
    if len(parts) != 3 or any(not p for p in parts):
        raise ValueError(
            f"Expected 3D domain size 'axbxc' along lattice vectors (a, b, c) "
            f"(use 0 or none for no split on an axis, e.g. '50x0x0' or '50x30x0'), "
            f"got {val!r}."
        )
    parsed: list[float | None] = []
    for axis, token in enumerate(parts):
        if token in _NO_SPLIT_TOKENS:
            parsed.append(None)
        else:
            try:
                num = float(token)
            except ValueError as exc:
                raise ValueError(
                    f"Invalid domain size component {token!r} on axis {axis} in {val!r}."
                ) from exc
            if num == 0.0:
                parsed.append(None)
            elif num < 0.0 or np.isnan(num):
                raise ValueError(
                    f"Domain size on axis {axis} must be > 0 or 0/none, got {token!r} in {val!r}."
                )
            elif np.isinf(num):
                parsed.append(None)
            else:
                parsed.append(num)
    return (parsed[0], parsed[1], parsed[2])


def parse_partitions(val: str) -> PartitionSpec:
    """Parses an explicit 3D partition grid ``pxxpyxpz`` along lattice vectors ``(a, b, c)``.

    1D and 2D shorthand inputs are rejected.
    """
    parts = [p.strip() for p in val.strip().lower().split("x")]
    if len(parts) != 3 or any(not p for p in parts):
        raise ValueError(
            f"Expected 3D partitions 'pxxpyxpz' along lattice vectors (a, b, c) "
            f"(e.g. '8x1x1' or '8x2x1'), got {val!r}."
        )
    parsed: list[int] = []
    for axis, token in enumerate(parts):
        try:
            num = int(token)
        except ValueError as exc:
            raise ValueError(
                f"Invalid integer partition count {token!r} on axis {axis} in {val!r}."
            ) from exc
        if num < 1:
            raise ValueError(
                f"Partition count on axis {axis} must be >= 1, got {num} in {val!r}."
            )
        parsed.append(num)
    return (parsed[0], parsed[1], parsed[2])


def format_domain_size(domain_size: DomainSizeSpec | None) -> str:
    """Formats a 3D domain-size spec as ``axbxc`` (or ``'None'`` when unset)."""
    if domain_size is None:
        return "None"
    return "x".join("0" if d is None else f"{float(d):g}" for d in domain_size)


def format_partitions(partitions: PartitionSpec) -> str:
    """Formats a 3D partition tuple as ``pxxpyxpz``."""
    return f"{int(partitions[0])}x{int(partitions[1])}x{int(partitions[2])}"


def default_solver_factory() -> Callable[[], WFSolver]:
    """Returns the default direct subdomain/coarse solver factory for the active backend."""
    return cuDSS if xp.__name__ == "cupy" else SuperLU


def parse_grumps_cli_options(
    *,
    provider: str | None = None,
    reordering: str | None = None,
    precision: str | None = None,
    extra_options: list[str] | None = None,
) -> dict[str, Any] | None:
    """Builds a `grumps_options` dict from CLI flags (`--grumps-*`)."""
    opts: dict[str, Any] = {}
    if provider is not None:
        opts["Provider"] = provider
    if reordering is not None:
        opts["ReorderingMethod"] = reordering
    if precision is not None:
        opts["Precision"] = precision
    for item in extra_options or ():
        if "=" not in item:
            raise ValueError(f"Invalid --grumps-option '{item}'; expected KEY=VALUE.")
        k, v = item.split("=", 1)
        opts[k.strip()] = v.strip()
    return opts or None


def resolve_schwarz_dtypes_and_solver_factory(
    system: BenchmarkSystem,
    *,
    cap_strength: float,
    woodbury_cap: bool,
    solver_factory: Callable[[], WFSolver] | None = None,
    subdomain_solver: str = "auto",
    subdomain_precision: str = "fp64",
    grumps_options: dict[str, Any] | None = None,
    grumps_partition_trees: Sequence[np.ndarray] | None = None,
    grumps_partition_perms: Sequence[np.ndarray] | None = None,
) -> tuple[bool, Any, Callable[[], WFSolver]]:
    """Resolves Schwarz preconditioner dtype and optimal subdomain direct solver factory."""
    prec_key = subdomain_precision.strip().lower()
    if prec_key not in ("fp64", "fp32"):
        raise ValueError(
            f"subdomain_precision must be 'fp64' or 'fp32', got {subdomain_precision!r}."
        )

    cap_val = float(cap_strength)
    base_is_real = (
        system.system_matrix_is_real
        if system.low_rank_obc
        else (system.bare_system_matrix_is_real if system.woodbury_obc else False)
    )
    precond_is_complex = (cap_val != 0.0) or (not base_is_real) or system.woodbury_obc
    precond_dtype = xp.complex128 if precond_is_complex else xp.float64

    bare_subdomain = (system.low_rank_obc or system.woodbury_obc) and (
        cap_val == 0.0 or woodbury_cap
    )
    complex_symmetric_cap = (
        (system.low_rank_obc or system.woodbury_obc)
        and base_is_real
        and cap_val != 0.0
        and not woodbury_cap
    )
    solver_is_complex = (not base_is_real) or (cap_val != 0.0 and not woodbury_cap)
    if prec_key == "fp32":
        solver_dtype = xp.complex64 if solver_is_complex else xp.float32
    else:
        solver_dtype = xp.complex128 if solver_is_complex else xp.float64

    solver_key = subdomain_solver.strip().lower()
    if solver_key == "auto":
        solver_key = "cudss" if xp.__name__ == "cupy" else "superlu"

    if solver_factory is not None:
        subdomain_solver_factory = solver_factory
    elif solver_key == "cudss":
        if bare_subdomain:
            m_prop = "symmetric_indefinite" if base_is_real else "hermitian_indefinite"
            m_view = "upper"
        elif complex_symmetric_cap:
            # Real symmetric A_0 + imaginary diagonal CAP i*D is
            # complex symmetric (A^T = A), enabling upper LDL^T.
            m_prop = "symmetric_indefinite"
            m_view = "upper"
        else:
            m_prop = "general"
            m_view = "full"

        def subdomain_solver_factory(
            _dtype=solver_dtype, _prop=m_prop, _view=m_view
        ) -> WFSolver:
            return cuDSS(
                matrix_dtype=_dtype,
                matrix_property=_prop,
                matrix_view=_view,
            )

    elif solver_key == "grumps":
        if bare_subdomain:
            m_prop = "symmetric_indefinite" if base_is_real else "hermitian_indefinite"
        elif complex_symmetric_cap:
            # Real symmetric A_0 + imaginary diagonal CAP i*D is
            # complex symmetric (A^T = A), enabling GRUMPS complex LDL^T.
            m_prop = "symmetric_indefinite"
        else:
            m_prop = "general"
        g_opts = dict(grumps_options) if grumps_options is not None else {}
        if prec_key == "fp32":
            g_opts.setdefault("Precision", "fp32")
        else:
            # FP64 Schwarz subdomain preconditioner solves do not need
            # internal SpMV residual verification / FGMRES refinement.
            g_opts.setdefault("DirectApply", True)
        if grumps_partition_trees is not None:
            g_opts["ReorderingMethod"] = "partition_tree"
        grumps_dtype = xp.complex128 if solver_is_complex else xp.float64
        g_opts_final = g_opts or None
        trees_list = (
            list(grumps_partition_trees) if grumps_partition_trees is not None else None
        )
        perms_list = (
            list(grumps_partition_perms) if grumps_partition_perms is not None else None
        )
        next_idx = [0]

        def subdomain_solver_factory(
            _dtype=grumps_dtype,
            _prop=m_prop,
            _opts=g_opts_final,
            _trees=trees_list,
            _perms=perms_list,
            _next_idx=next_idx,
        ) -> WFSolver:
            tree_k = None
            perm_k = None
            if _trees is not None and len(_trees) > 0:
                k = _next_idx[0] % len(_trees)
                _next_idx[0] += 1
                tree_k = _trees[k]
                perm_k = _perms[k] if _perms is not None else None
            return Grumps(
                matrix_dtype=_dtype,
                matrix_property=_prop,
                matrix_view="full",
                grumps_options=_opts,
                partition_tree=tree_k,
                partition_perm=perm_k,
            )

    elif solver_key == "strumpack":

        def subdomain_solver_factory(_dtype=solver_dtype) -> WFSolver:
            return Strumpack(matrix_dtype=_dtype)

    elif solver_key == "petsc":
        petsc_opts = system.config.electron.solver.petsc_options

        def subdomain_solver_factory(_dtype=solver_dtype, _opts=petsc_opts) -> WFSolver:
            return PETSc(matrix_dtype=_dtype, petsc_options=_opts)

    elif solver_key == "superlu":

        def subdomain_solver_factory(_dtype=solver_dtype) -> WFSolver:
            return SuperLU(matrix_dtype=_dtype)

    else:
        raise ValueError(f"Unknown Schwarz subdomain solver: '{subdomain_solver}'.")

    return precond_is_complex, precond_dtype, subdomain_solver_factory


def resolve_coarse_solver_factory(
    precond_dtype: Any,
    *,
    solver_factory: Callable[[], WFSolver] | None = None,
) -> Callable[[], WFSolver]:
    """Returns a general direct solver factory matching ``precond_dtype`` for the coarse operator."""
    if solver_factory is not None:
        return solver_factory
    if xp.__name__ == "cupy":

        def _coarse_factory(_dtype=precond_dtype) -> WFSolver:
            return cuDSS(
                matrix_dtype=_dtype,
                matrix_property="general",
                matrix_view="full",
            )

        return _coarse_factory

    def _coarse_factory(_dtype=precond_dtype) -> WFSolver:
        return SuperLU(matrix_dtype=_dtype)

    return _coarse_factory


def sync_and_barrier(subcomm: _SubCommunicator | None = None) -> None:
    """Synchronizes the active GPU device (if any) and barriers across ``subcomm``."""
    if xp.__name__ == "cupy":
        synchronize_device()
    if subcomm is not None and subcomm.size > 1:
        subcomm.barrier()


def max_time_across_ranks(
    elapsed: float, subcomm: _SubCommunicator | None = None
) -> float:
    """Returns the maximum wall time across all ranks in ``subcomm``."""
    if subcomm is None or subcomm.size == 1:
        return float(elapsed)
    local_t = np.array([elapsed], dtype=np.float64)
    global_t = np.zeros_like(local_t)
    subcomm.all_reduce(local_t, global_t, op="max", backend="device_mpi")
    return float(global_t[0])


def distributed_col_norms(
    x: NDArray, subcomm: _SubCommunicator | None = None
) -> NDArray:
    """Computes global column-wise Euclidean norms of a row-distributed 2D array."""
    if subcomm is None or subcomm.size == 1:
        return xp.linalg.norm(x, axis=0)
    local_sq = xp.sum(xp.abs(x) ** 2, axis=0).astype(xp.float64, copy=False)
    global_sq = xp.zeros_like(local_sq)
    subcomm.all_reduce(local_sq, global_sq, op="sum")
    return xp.sqrt(global_sq)


def prepare_rhs_for_precond(
    rhs: NDArray,
    *,
    system_matrix_is_real: bool,
    precond_is_complex: bool,
) -> NDArray:
    """Adapts a ``QTBM``-assembled RHS to match the preconditioner arithmetic.

    When ``QTBM`` enables its real-matrix optimization (``low_rank_obc=True``
    on a real Gamma-point Hamiltonian), ``_assemble_rhs`` packs the complex
    RHS ``(n_local, n_modes)`` as a real ``float64`` array of shape
    ``(n_local, 2 * n_modes)``. If the preconditioner uses complex arithmetic
    (e.g., ``cap_strength > 0``), unpacking back to ``complex128`` avoids
    solving twice as many complex columns while keeping the system matrix
    stored in ``float64``.
    """
    if system_matrix_is_real and precond_is_complex and not xp.iscomplexobj(rhs):
        rhs_c = xp.ascontiguousarray(rhs).view(xp.complex128)
        return xp.asfortranarray(rhs_c)
    return rhs


def print_memory_usage(
    message: str | None = None,
    only_zero_rank: bool = True,
) -> None:
    """Prints CPU and GPU (including CuPy pool) memory usage."""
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


def infer_partitions(
    lattice_vectors: np.ndarray,
    domain_size: DomainSizeSpec,
) -> PartitionSpec:
    """Infers 3D partition counts along lattice vectors ``(a, b, c)`` from target lengths."""
    if len(domain_size) != 3:
        raise ValueError(
            f"domain_size must be a 3-tuple along (a, b, c), got {domain_size!r}."
        )
    partitions: list[int] = []
    for axis, target in enumerate(domain_size):
        if target is None:
            partitions.append(1)
        else:
            if target <= 0.0:
                raise ValueError(
                    f"domain_size[{axis}] must be > 0 or None, got {target}."
                )
            length = float(np.linalg.norm(lattice_vectors[axis]))
            partitions.append(max(1, round(length / target)))
    return (partitions[0], partitions[1], partitions[2])


def format_triplet(vals: tuple[float, float, float] | None) -> str:
    """Formats a ``(min, mean, max)`` float triplet as ``'min;mean;max'``."""
    if vals is None or any(np.isnan(v) for v in vals):
        return ""
    return f"{vals[0]:.6f};{vals[1]:.6f};{vals[2]:.6f}"


def _gather_rank_matrix(
    local_vec: np.ndarray, subcomm: _SubCommunicator | None
) -> np.ndarray:
    """All-gathers a 1D float64 vector of length ``k`` into shape ``(n_ranks, k)``."""
    vec = np.ascontiguousarray(local_vec, dtype=np.float64)
    if subcomm is None or subcomm.size == 1:
        return vec[None, :]
    gathered = np.empty(subcomm.size * vec.size, dtype=np.float64)
    subcomm.all_gather(vec, gathered, backend="device_mpi")
    return gathered.reshape(subcomm.size, vec.size)


@dataclass
class FactorizeBreakdown:
    """Per-rank ``(min, mean, max)`` sub-phase timing breakdown for Schwarz factorize."""

    has_data: bool = False
    redistribute: tuple[float, float, float] | None = None
    extract: tuple[float, float, float] | None = None
    cudss: tuple[float, float, float] | None = None
    woodbury_w: tuple[float, float, float] | None = None
    woodbury_lu: tuple[float, float, float] | None = None
    other: tuple[float, float, float] | None = None
    total: tuple[float, float, float] | None = None

    def to_csv_fields(self) -> dict[str, str]:
        return {
            "t_fac_redistribute": format_triplet(self.redistribute),
            "t_fac_extract": format_triplet(self.extract),
            "t_fac_cudss": format_triplet(self.cudss),
            "t_fac_woodbury_w": format_triplet(self.woodbury_w),
            "t_fac_woodbury_lu": format_triplet(self.woodbury_lu),
            "t_fac_other": format_triplet(self.other),
            "t_fac_total_stats": format_triplet(self.total),
        }


@dataclass
class SolveBreakdown:
    """Per-rank ``(min, mean, max)`` sub-phase timing breakdown for Block GMRES solve."""

    has_data: bool = False
    cudss: tuple[float, float, float] | None = None
    woodbury: tuple[float, float, float] | None = None
    comm: tuple[float, float, float] | None = None
    matvec: tuple[float, float, float] | None = None
    ortho: tuple[float, float, float] | None = None
    lstsq: tuple[float, float, float] | None = None
    reconstruct: tuple[float, float, float] | None = None
    other: tuple[float, float, float] | None = None

    def to_csv_fields(self) -> dict[str, str]:
        return {
            "t_sol_cudss": format_triplet(self.cudss),
            "t_sol_woodbury": format_triplet(self.woodbury),
            "t_sol_comm": format_triplet(self.comm),
            "t_sol_matvec": format_triplet(self.matvec),
            "t_sol_ortho": format_triplet(self.ortho),
            "t_sol_lstsq": format_triplet(self.lstsq),
            "t_sol_reconstruct": format_triplet(self.reconstruct),
            "t_sol_other": format_triplet(self.other),
        }


def extract_factorize_breakdown(
    events: list[tuple],
    t_factorize: float,
    subcomm: _SubCommunicator | None = None,
) -> FactorizeBreakdown:
    """Extracts ``(min, mean, max)`` rank sub-phase timings summing to ``t_factorize``."""
    t_red = 0.0
    t_ext = 0.0
    t_cudss = 0.0
    t_wb_w = 0.0
    t_wb_lu = 0.0
    t_local_fac = 0.0

    for _ts, _depth, label, call_time, _after in events:
        if label == "DomainRedistributor: redistribute_matrix":
            t_red += float(call_time)
        elif label == "SchwarzPreconditioner: extract_submatrices":
            t_ext += float(call_time)
        elif label in (
            "cuDSS: factorization",
            "GRUMPS: factorization",
            "SuperLU: factorization",
        ):
            t_cudss += float(call_time)
        elif label == "WoodburySolver: compute_w_vw":
            t_wb_w += float(call_time)
        elif label == "WoodburySolver: capacitance_lu":
            t_wb_lu += float(call_time)
        elif label == "SchwarzPreconditioner: factorize":
            t_local_fac += float(call_time)

    local_vec = np.array(
        [t_red, t_ext, t_cudss, t_wb_w, t_wb_lu, t_local_fac], dtype=np.float64
    )
    mat = _gather_rank_matrix(local_vec, subcomm)

    # Require at least one sub-phase timer to be populated (e.g. debug profiling).
    if float(np.max(mat[:, :5])) <= 0.0:
        return FactorizeBreakdown(has_data=False)

    totals = mat[:, 5].copy()
    sub_sums = np.sum(mat[:, :5], axis=1)
    totals = np.maximum(totals, sub_sums)

    r_min = int(np.argmin(totals))
    r_max = int(np.argmax(totals))

    mean_sub = np.mean(mat[:, :5], axis=0)
    mean_tot = float(np.mean(totals))
    min_tot = float(totals[r_min])
    max_tot = float(t_factorize)

    min_other = max(0.0, min_tot - float(np.sum(mat[r_min, :5])))
    mean_other = max(0.0, mean_tot - float(np.sum(mean_sub)))
    max_other = max(0.0, max_tot - float(np.sum(mat[r_max, :5])))

    def _trip(col: int) -> tuple[float, float, float]:
        return (float(mat[r_min, col]), float(mean_sub[col]), float(mat[r_max, col]))

    return FactorizeBreakdown(
        has_data=True,
        redistribute=_trip(0),
        extract=_trip(1),
        cudss=_trip(2),
        woodbury_w=_trip(3),
        woodbury_lu=_trip(4),
        other=(min_other, mean_other, max_other),
        total=(min_tot, mean_tot, max_tot),
    )


def extract_solve_breakdown(
    events: list[tuple],
    t_solve: float,
    subcomm: _SubCommunicator | None = None,
) -> SolveBreakdown:
    """Extracts ``(min, mean, max)`` rank sub-phase timings summing to ``t_solve``."""
    t_cudss = 0.0
    t_wb_total = 0.0
    t_comm = 0.0
    t_matvec = 0.0
    t_ortho = 0.0
    t_lstsq = 0.0
    t_recon = 0.0

    for _ts, _depth, label, call_time, _after in events:
        if label in ("cuDSS: solve", "GRUMPS: solve", "SuperLU: solve"):
            t_cudss += float(call_time)
        elif label == "WoodburySolver: solve":
            t_wb_total += float(call_time)
        elif label in (
            "DomainRedistributor: gather_to_local",
            "DomainRedistributor: scatter_from_local",
        ):
            t_comm += float(call_time)
        elif label == "BlockGMRES: apply_a":
            t_matvec += float(call_time)
        elif label == "BlockGMRES: orthogonalize":
            t_ortho += float(call_time)
        elif label == "BlockGMRES: lstsq":
            t_lstsq += float(call_time)
        elif label == "BlockGMRES: linear_comb":
            t_recon += float(call_time)

    t_wb = max(0.0, t_wb_total - t_cudss)
    local_vec = np.array(
        [t_cudss, t_wb, t_comm, t_matvec, t_ortho, t_lstsq, t_recon],
        dtype=np.float64,
    )
    mat = _gather_rank_matrix(local_vec, subcomm)

    if float(np.max(mat)) <= 0.0:
        return SolveBreakdown(has_data=False)

    # Select fastest-compute and bottleneck-compute ranks by subdomain solve time.
    # On the bottleneck rank, communication wait is minimized and compute reflects
    # the true critical path.
    r_min = int(np.argmin(mat[:, 0]))
    r_max = int(np.argmax(mat[:, 0]))
    mean_sub = np.mean(mat, axis=0)

    min_other = max(0.0, float(t_solve) - float(np.sum(mat[r_min])))
    mean_other = max(0.0, float(t_solve) - float(np.sum(mean_sub)))
    max_other = max(0.0, float(t_solve) - float(np.sum(mat[r_max])))

    def _trip(col: int) -> tuple[float, float, float]:
        return (float(mat[r_min, col]), float(mean_sub[col]), float(mat[r_max, col]))

    return SolveBreakdown(
        has_data=True,
        cudss=_trip(0),
        woodbury=_trip(1),
        comm=_trip(2),
        matvec=_trip(3),
        ortho=_trip(4),
        lstsq=_trip(5),
        reconstruct=_trip(6),
        other=(min_other, mean_other, max_other),
    )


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
    t_assemble: float
    t_pre: float
    t_solve: float
    t_woodbury: float = 0.0
    t_analyze: float = 0.0
    t_factorize: float = 0.0
    reanalyzed: bool = False
    mem_solve_peak_max: int = 0
    mem_solve_peak_sum: int = 0
    mem_solve_after_max: int = 0
    mem_solve_device_peak_max: int = 0
    mem_solve_device_peak_sum: int = 0
    mem_woodbury_recover_peak_max: int = 0
    mem_woodbury_recover_peak_sum: int = 0
    mem_woodbury_recover_device_peak_max: int = 0
    mem_woodbury_recover_device_peak_sum: int = 0
    mem_gmres_v_basis_alloc_max: int = 0
    mem_gmres_v_basis_used_max: int = 0
    mem_gmres_hessenberg_max: int = 0
    mem_gmres_allgather_max: int = 0
    mem_gmres_subspace_max: int = 0
    mem_gmres_subspace_sum: int = 0
    gmres_estimate: GMRESMemoryEstimate | None = None
    mem_solve_peak_per_rank: list[int] = field(default_factory=list)
    mem_solve_device_peak_per_rank: list[int] = field(default_factory=list)
    mem_woodbury_recover_peak_per_rank: list[int] = field(default_factory=list)
    mem_woodbury_recover_device_peak_per_rank: list[int] = field(default_factory=list)
    solve_breakdown: SolveBreakdown = field(default_factory=SolveBreakdown)


@dataclass
class BenchmarkRow:
    """Flat CSV row recording one benchmark solve and its configuration."""

    device: str
    backend: str
    n_ranks: int
    low_rank_obc: bool
    matrix_dtype: str
    precond_dtype: str
    energy: float
    sample: int
    reanalyzed: bool
    domain_size: str
    overlap: float
    partitions: str
    n_domains: int
    cap_strength: float
    chunk_size: str
    rhs_cols: int
    converged: bool
    chunk_iters: str
    max_iters: int
    total_matvecs: int
    max_rel_res: float
    t_assemble: float
    t_analyze: float
    t_factorize: float
    t_pre: float
    t_solve: float
    t_woodbury: float = 0.0
    woodbury_obc: bool = False
    woodbury_cap: bool = False
    woodbury_rhs_chunk_size: str = "None"
    rtol: float = 1e-6
    restart: int = 100
    maxiter: int = 100
    reanalyze: bool = False
    split_contacts: bool = False
    split_reflected: bool = False
    # Factorization annotations (subdomain direct solver)
    solver_dtype: str = ""
    solver_property: str = ""
    solver_view: str = ""
    solver_is_complex: bool = False
    n_local_domains_max: int = 0
    sub_nnz_global: int = 0
    lu_nnz_global: int = 0
    fill_in_ratio: float = float("nan")
    woodbury_rank_sum: int = 0
    # GPU memory breakdown (GiB, max per rank unless *_sum_gib)
    mem_baseline_outside_gib: float = float("nan")
    mem_static_system_gib: float = float("nan")
    mem_static_partition_gib: float = float("nan")
    mem_assembled_a_gib: float = float("nan")
    mem_assembled_rhs_gib: float = float("nan")
    mem_analyze_peak_gib: float = float("nan")
    mem_after_analyze_gib: float = float("nan")
    mem_factor_peak_gib: float = float("nan")
    mem_after_factor_gib: float = float("nan")
    mem_submatrices_gib: float = float("nan")
    mem_cudss_live_gib: float = float("nan")
    mem_cudss_perm_est_gib: float = float("nan")
    mem_woodbury_gib: float = float("nan")
    mem_gmres_peak_gib: float = float("nan")
    mem_woodbury_recover_peak_gib: float = float("nan")
    mem_gmres_v_basis_alloc_gib: float = float("nan")
    mem_gmres_v_basis_used_gib: float = float("nan")
    mem_gmres_subspace_gib: float = float("nan")
    mem_gmres_subspace_sum_gib: float = float("nan")
    mem_peak_pool_max_gib: float = float("nan")
    mem_peak_pool_sum_gib: float = float("nan")
    mem_peak_device_max_gib: float = float("nan")
    mem_peak_device_sum_gib: float = float("nan")
    mem_peak_pool_per_rank_gib: str = ""
    mem_peak_device_per_rank_gib: str = ""
    mem_after_factor_per_rank_gib: str = ""
    # Sub-phase timing breakdowns ("min;mean;max" across ranks, seconds)
    t_fac_redistribute: str = ""
    t_fac_extract: str = ""
    t_fac_cudss: str = ""
    t_fac_woodbury_w: str = ""
    t_fac_woodbury_lu: str = ""
    t_fac_other: str = ""
    t_fac_total_stats: str = ""
    t_sol_cudss: str = ""
    t_sol_woodbury: str = ""
    t_sol_comm: str = ""
    t_sol_matvec: str = ""
    t_sol_ortho: str = ""
    t_sol_lstsq: str = ""
    t_sol_reconstruct: str = ""
    t_sol_other: str = ""
    # Algorithmic FLOPs & aggregate TFlop/s (across all GPUs)
    flops_factorize: float = float("nan")
    flops_factorize_cudss: float = float("nan")
    flops_solve: float = float("nan")
    tflops_factorize: float = float("nan")
    tflops_factorize_cudss: float = float("nan")
    tflops_solve: float = float("nan")


CSV_FIELDNAMES = [f.name for f in fields(BenchmarkRow)]


@dataclass
class TwoLevelBenchmarkRow:
    """Flat CSV row recording one two-level benchmark solve and its configuration."""

    device: str
    backend: str
    n_ranks: int
    low_rank_obc: bool
    matrix_dtype: str
    precond_dtype: str
    energy: float
    sample: int
    reanalyzed: bool
    domain_size: str
    overlap: float
    partitions: str
    n_domains: int
    cap_strength: float
    n_modes: int
    n_coarse: int
    restriction: str
    two_level_mode: str
    chunk_size: str
    rhs_cols: int
    converged: bool
    chunk_iters: str
    max_iters: int
    total_matvecs: int
    max_rel_res: float
    t_spectrum: float
    t_basis: float
    t_assemble: float
    t_analyze: float
    t_factorize: float
    t_pre: float
    t_solve: float
    t_woodbury: float = 0.0
    woodbury_obc: bool = False
    woodbury_cap: bool = False
    woodbury_rhs_chunk_size: str = "None"
    rtol: float = 1e-6
    restart: int = 100
    maxiter: int = 100
    reanalyze: bool = False
    split_contacts: bool = False
    split_reflected: bool = False
    # Factorization annotations (subdomain direct solver)
    solver_dtype: str = ""
    solver_property: str = ""
    solver_view: str = ""
    solver_is_complex: bool = False
    n_local_domains_max: int = 0
    sub_nnz_global: int = 0
    lu_nnz_global: int = 0
    fill_in_ratio: float = float("nan")
    woodbury_rank_sum: int = 0
    # GPU memory breakdown (GiB, max per rank unless *_sum_gib)
    mem_baseline_outside_gib: float = float("nan")
    mem_static_system_gib: float = float("nan")
    mem_static_partition_gib: float = float("nan")
    mem_assembled_a_gib: float = float("nan")
    mem_assembled_rhs_gib: float = float("nan")
    mem_analyze_peak_gib: float = float("nan")
    mem_after_analyze_gib: float = float("nan")
    mem_factor_peak_gib: float = float("nan")
    mem_after_factor_gib: float = float("nan")
    mem_submatrices_gib: float = float("nan")
    mem_cudss_live_gib: float = float("nan")
    mem_cudss_perm_est_gib: float = float("nan")
    mem_woodbury_gib: float = float("nan")
    mem_gmres_peak_gib: float = float("nan")
    mem_woodbury_recover_peak_gib: float = float("nan")
    mem_gmres_v_basis_alloc_gib: float = float("nan")
    mem_gmres_v_basis_used_gib: float = float("nan")
    mem_gmres_subspace_gib: float = float("nan")
    mem_gmres_subspace_sum_gib: float = float("nan")
    mem_peak_pool_max_gib: float = float("nan")
    mem_peak_pool_sum_gib: float = float("nan")
    mem_peak_device_max_gib: float = float("nan")
    mem_peak_device_sum_gib: float = float("nan")
    mem_peak_pool_per_rank_gib: str = ""
    mem_peak_device_per_rank_gib: str = ""
    mem_after_factor_per_rank_gib: str = ""


TWO_LEVEL_CSV_FIELDNAMES = [f.name for f in fields(TwoLevelBenchmarkRow)]


@dataclass
class DirectBenchmarkRow:
    """Flat CSV row recording one direct-solver energy solve and its timings."""

    device: str
    backend: str
    solver: str
    n_ranks: int
    low_rank_obc: bool
    matrix_dtype: str
    matrix_property: str
    matrix_view: str
    reanalyzed: bool
    energy: float
    n_orbitals: int
    nnz_local: int
    rhs_cols: int
    t_assemble: float
    t_analyze: float
    t_factorize: float
    t_solve: float
    t_total: float
    max_rel_res: float
    t_woodbury: float = 0.0
    reanalyze: bool = False
    # Factorization annotations
    matrix_is_complex: bool = False
    nnz_global: int = 0
    lu_nnz_global: int = 0
    fill_in_ratio: float = float("nan")
    # GPU memory breakdown (GiB, max per rank unless *_sum_gib)
    mem_baseline_outside_gib: float = float("nan")
    mem_static_system_gib: float = float("nan")
    mem_assembled_a_gib: float = float("nan")
    mem_assembled_rhs_gib: float = float("nan")
    mem_analyze_peak_gib: float = float("nan")
    mem_after_analyze_gib: float = float("nan")
    mem_factor_peak_gib: float = float("nan")
    mem_after_factor_gib: float = float("nan")
    mem_cudss_live_gib: float = float("nan")
    mem_cudss_perm_est_gib: float = float("nan")
    mem_cudss_peak_est_gib: float = float("nan")
    mem_solve_peak_gib: float = float("nan")
    mem_woodbury_recover_peak_gib: float = float("nan")
    mem_peak_pool_max_gib: float = float("nan")
    mem_peak_pool_sum_gib: float = float("nan")
    mem_peak_device_max_gib: float = float("nan")
    mem_peak_device_sum_gib: float = float("nan")
    mem_peak_pool_per_rank_gib: str = ""
    mem_peak_device_per_rank_gib: str = ""
    mem_after_factor_per_rank_gib: str = ""
    # Algorithmic FLOPs & aggregate TFlop/s (across all GPUs)
    flops_factorize: float = float("nan")
    flops_solve: float = float("nan")
    tflops_factorize: float = float("nan")
    tflops_solve: float = float("nan")


DIRECT_CSV_FIELDNAMES = [f.name for f in fields(DirectBenchmarkRow)]


def _append_csv_row(
    csv_path: Path, fieldnames: list[str], row_dict: dict[str, Any]
) -> None:
    """Appends ``row_dict`` to ``csv_path``, upgrading an older header if needed."""
    if comm.rank != 0:
        return
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    if csv_path.exists() and csv_path.stat().st_size > 0:
        with open(csv_path, "r", newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            existing_fields = list(reader.fieldnames or [])
            if existing_fields != fieldnames:
                existing_rows = list(reader)
            else:
                existing_rows = None
        if existing_rows is not None:
            merged_fields = list(fieldnames)
            for col in existing_fields:
                if col not in merged_fields:
                    merged_fields.append(col)
            with open(csv_path, "w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=merged_fields)
                writer.writeheader()
                for old_row in existing_rows:
                    writer.writerow({k: old_row.get(k, "") for k in merged_fields})
                writer.writerow({k: row_dict.get(k, "") for k in merged_fields})
            return
        with open(csv_path, "a", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writerow(row_dict)
    else:
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerow(row_dict)


def append_result_csv(csv_path: Path, row: BenchmarkRow) -> None:
    """Appends a ``BenchmarkRow`` to ``csv_path`` (rank 0 only)."""
    _append_csv_row(csv_path, CSV_FIELDNAMES, asdict(row))


def append_two_level_result_csv(csv_path: Path, row: TwoLevelBenchmarkRow) -> None:
    """Appends a ``TwoLevelBenchmarkRow`` to ``csv_path`` (rank 0 only)."""
    _append_csv_row(csv_path, TWO_LEVEL_CSV_FIELDNAMES, asdict(row))


def append_direct_result_csv(csv_path: Path, row: DirectBenchmarkRow) -> None:
    """Appends a ``DirectBenchmarkRow`` to ``csv_path`` (rank 0 only)."""
    _append_csv_row(csv_path, DIRECT_CSV_FIELDNAMES, asdict(row))


def build_verified_partition(
    system: BenchmarkSystem,
    overlap: float,
    *,
    domain_size: DomainSizeSpec | None = None,
    partitions: PartitionSpec | None = None,
    partition_balance: str = "uniform",
    domain_owner_balance: str = "contiguous",
    save_plot: bool = True,
    plot_path: Path | None = None,
) -> tuple[PartitionSpec, OverlappingPartition, DomainRedistributor | None]:
    """Builds, verifies, and prepares a distributed overlapping orbital partition."""
    if (domain_size is None) == (partitions is None):
        raise ValueError("Specify exactly one of 'domain_size' or 'partitions'.")
    if domain_owner_balance not in ("contiguous", "weighted"):
        raise ValueError(
            "domain_owner_balance must be 'contiguous' or 'weighted', "
            f"got {domain_owner_balance!r}."
        )

    if partitions is not None:
        if len(partitions) != 3 or min(partitions) < 1:
            raise ValueError(
                f"partitions must be 3 positive integers along (a, b, c), got {partitions!r}."
            )
        resolved_partitions: PartitionSpec = (
            int(partitions[0]),
            int(partitions[1]),
            int(partitions[2]),
        )
    else:
        assert domain_size is not None
        resolved_partitions = infer_partitions(system.lattice_vectors, domain_size)

    partition = partition_orbitals(
        system.orbital_coordinates,
        system.lattice_vectors,
        resolved_partitions,
        periodic=system.periodic,
        balance=partition_balance,
        overlap_distance=overlap if partition_balance == "extended" else None,
    )
    overlapping = add_overlap(
        partition,
        system.orbital_coordinates,
        system.lattice_vectors,
        overlap_distance=overlap,
    )

    with system.sparsity_graph() as graph:
        report = verify_partition(
            overlapping,
            system.orbital_coordinates,
            system.lattice_vectors,
            graph=graph,
            comm=system.comm,
            emit_warnings=(comm.rank == 0),
        )

    if not report.ok:
        raise RuntimeError(
            f"Partition verification failed for {system.name}: {report.errors}"
        )

    domain_owner = (
        balanced_domain_owner(overlapping, system.comm.size)
        if system.comm.size > 1 and domain_owner_balance == "weighted"
        else None
    )
    redistributor = (
        DomainRedistributor(
            overlapping,
            comm=system.comm,
            domain_owner=domain_owner,
        )
        if system.comm.size > 1
        else None
    )

    if save_plot and plot_path is not None and comm.rank == 0:
        plot_path.mkdir(parents=True, exist_ok=True)
        part_str = format_partitions(resolved_partitions)
        if domain_size is not None:
            dom_str = format_domain_size(domain_size)
            plot_name = (
                f"overlapping_partition_p{part_str}_dom{dom_str}_ov{overlap:g}.png"
            )
        else:
            plot_name = f"overlapping_partition_p{part_str}_ov{overlap:g}.png"
        fig_part = plot_overlapping_partition(
            system.orbital_coordinates,
            system.lattice_vectors,
            overlapping,
            path=str(plot_path / plot_name),
        )
        plt.close(fig_part)

    return resolved_partitions, overlapping, redistributor


def timed_analyze(
    precond: Any,
    a_mat: Any,
    *,
    subcomm: _SubCommunicator | None = None,
    profiler: Profiler | None = None,
    label: str = "analyze",
) -> float:
    """Times ``precond.analyze(a_mat)`` with GPU sync and MPI barrier."""
    sync_and_barrier(subcomm)
    t0 = time.perf_counter()
    if profiler is not None:
        with profiler.profile_range(label, level="default", comm=subcomm):
            precond.analyze(a_mat)
    else:
        precond.analyze(a_mat)
    sync_and_barrier(subcomm)
    return max_time_across_ranks(time.perf_counter() - t0, subcomm)


def timed_factorize(
    precond: Any,
    a_mat: Any,
    *,
    subcomm: _SubCommunicator | None = None,
    profiler: Profiler | None = None,
    label: str = "factorize",
) -> float:
    """Times ``precond.factorize(a_mat)`` with GPU sync and MPI barrier."""
    sync_and_barrier(subcomm)
    t0 = time.perf_counter()
    if profiler is not None:
        with profiler.profile_range(label, level="default", comm=subcomm):
            precond.factorize(a_mat)
    else:
        precond.factorize(a_mat)
    sync_and_barrier(subcomm)
    return max_time_across_ranks(time.perf_counter() - t0, subcomm)


def timed_preprocess(
    precond: Any,
    a_mat: Any,
    *,
    subcomm: _SubCommunicator | None = None,
    profiler: Profiler | None = None,
    label: str = "preprocess",
) -> float:
    """Times ``precond.preprocess(a_mat)`` with GPU sync and MPI barrier."""
    sync_and_barrier(subcomm)
    t0 = time.perf_counter()
    if profiler is not None:
        with profiler.profile_range(label, level="default", comm=subcomm):
            precond.preprocess(a_mat)
    else:
        precond.preprocess(a_mat)
    sync_and_barrier(subcomm)
    return max_time_across_ranks(time.perf_counter() - t0, subcomm)


def timed_woodbury_recover(
    system: BenchmarkSystem,
    phi: NDArray,
    *,
    subcomm: _SubCommunicator | None = None,
    profiler: Profiler | None = None,
    label: str = "woodbury_recover",
    track_memory: bool = True,
) -> tuple[NDArray, float, PhaseMemoryStats]:
    """Times low-rank OBC Woodbury wavefunction recovery with GPU sync and MPI barrier."""
    sync_and_barrier(subcomm)
    t0 = time.perf_counter()
    with track_phase_memory(subcomm, enable_hook=track_memory) as mem_wb:
        if profiler is not None:
            with profiler.profile_range(label, level="default", comm=subcomm):
                phi_full = system.recover_full_rank_wavefunction(phi)
        else:
            phi_full = system.recover_full_rank_wavefunction(phi)
    sync_and_barrier(subcomm)
    t_woodbury = max_time_across_ranks(time.perf_counter() - t0, subcomm)
    assert mem_wb.stats is not None
    return phi_full, t_woodbury, mem_wb.stats


def solve_energy_point(
    a_mat: Any,
    rhs: NDArray,
    precond: Any,
    *,
    energy: float,
    n_global_rows: int,
    subcomm: _SubCommunicator | None = None,
    rtol: float,
    restart: int,
    maxiter: int,
    chunk_size: int | None,
    t_pre: float | None = None,
    t_analyze: float = 0.0,
    t_factorize: float = 0.0,
    reanalyzed: bool = False,
    t_assemble: float = 0.0,
    recover_system: BenchmarkSystem | None = None,
    rhs_groups: list[np.ndarray] | None = None,
    profiler: Profiler | None = None,
    log_memory: bool = False,
    track_memory: bool = True,
) -> SolveResult:
    """Solves ``A X = B`` with distributed Block GMRES for one energy point.

    Assumes ``precond`` has already been factorized (via ``analyze`` +
    ``factorize`` or ``preprocess``) so that a single factorization can be
    reused across multiple ``chunk_size`` runs. When ``recover_system`` is
    provided and ``recover_system.low_rank_obc`` is ``True``, also runs and
    times the final Woodbury wavefunction recovery step matching ``QTBM``.
    When ``rhs_groups`` is provided, each column group is solved in its own
    ``gmres()`` call (further chunked by ``chunk_size``) and reassembled into
    the original column order.
    """
    dtypes = [rhs.dtype]
    if hasattr(a_mat, "dtype"):
        dtypes.append(a_mat.dtype)
    if precond is not None and hasattr(precond, "dtype"):
        dtypes.append(precond.dtype)
    gmres_dtype = xp.result_type(*dtypes)

    n_local_rows = int(rhs.shape[0])
    n_cols = int(rhs.shape[1])

    sync_and_barrier(subcomm)
    solve_ev_start = len(profiler.eventlog) if profiler is not None else 0
    t1 = time.perf_counter()
    with track_phase_memory(subcomm, enable_hook=track_memory) as mem_solve:
        if rhs_groups is None:
            if profiler is not None:
                with profiler.profile_range(
                    f"gmres_solve, energy={energy}", level="default", comm=subcomm
                ):
                    phi, info, history, col_residuals = gmres(
                        a_mat,
                        rhs,
                        rtol=rtol,
                        restart=restart,
                        maxiter=maxiter,
                        M=precond,
                        precond_side="right",
                        debug=True,
                        chunk_size=chunk_size,
                        comm=subcomm,
                    )
            else:
                phi, info, history, col_residuals = gmres(
                    a_mat,
                    rhs,
                    rtol=rtol,
                    restart=restart,
                    maxiter=maxiter,
                    M=precond,
                    precond_side="right",
                    debug=True,
                    chunk_size=chunk_size,
                    comm=subcomm,
                )
        else:
            phi = xp.empty((n_local_rows, n_cols), dtype=gmres_dtype, order="F")
            col_residuals = xp.zeros(n_cols, dtype=xp.float64)
            info = 0
            group_chunk_iters: list[int] = []
            group_total_matvecs = 0
            for group_idx, col_idx in enumerate(rhs_groups):
                rhs_g = xp.asfortranarray(rhs[:, col_idx])
                if profiler is not None:
                    with profiler.profile_range(
                        f"gmres_solve, energy={energy}, group={group_idx}",
                        level="default",
                        comm=subcomm,
                    ):
                        phi_g, info_g, hist_g, res_g = gmres(
                            a_mat,
                            rhs_g,
                            rtol=rtol,
                            restart=restart,
                            maxiter=maxiter,
                            M=precond,
                            precond_side="right",
                            debug=True,
                            chunk_size=chunk_size,
                            comm=subcomm,
                        )
                else:
                    phi_g, info_g, hist_g, res_g = gmres(
                        a_mat,
                        rhs_g,
                        rtol=rtol,
                        restart=restart,
                        maxiter=maxiter,
                        M=precond,
                        precond_side="right",
                        debug=True,
                        chunk_size=chunk_size,
                        comm=subcomm,
                    )
                phi[:, col_idx] = phi_g
                col_residuals[col_idx] = res_g
                if info_g != 0:
                    info = info_g
                g_cols = int(len(col_idx))
                if g_cols > 0:
                    step_g = (
                        min(chunk_size, n_global_rows)
                        if chunk_size is not None
                        else min(g_cols, n_global_rows)
                    )
                    bounds_g = _balanced_chunk_bounds(g_cols, step_g)
                    group_chunk_iters.extend(
                        max(len(hist_g[start]) - 1, 0) for start, _ in bounds_g
                    )
                    group_total_matvecs += sum(max(len(h) - 1, 0) for h in hist_g)
                del rhs_g, phi_g, hist_g, res_g
            history = None
    sync_and_barrier(subcomm)
    t_solve = max_time_across_ranks(time.perf_counter() - t1, subcomm)
    solve_breakdown = (
        extract_solve_breakdown(profiler.eventlog[solve_ev_start:], t_solve, subcomm)
        if profiler is not None
        else SolveBreakdown()
    )

    if log_memory:
        print_memory_usage(
            f"After GMRES solve, energy={energy:.3f} eV",
            only_zero_rank=True,
        )

    if n_cols > 0:
        rhs_norms = distributed_col_norms(rhs, subcomm)
        max_rel_res = float(get_host(xp.max(col_residuals / rhs_norms)))
        if rhs_groups is None:
            assert history is not None
            step = (
                min(chunk_size, n_global_rows)
                if chunk_size is not None
                else min(n_cols, n_global_rows)
            )
            chunk_bounds = _balanced_chunk_bounds(n_cols, step)
            chunk_iters = [max(len(history[start]) - 1, 0) for start, _ in chunk_bounds]
            max_iters = max(chunk_iters, default=0)
            total_matvecs = sum(max(len(h) - 1, 0) for h in history)
            est_rhs_cols = n_cols
        else:
            chunk_iters = group_chunk_iters
            max_iters = max(chunk_iters, default=0)
            total_matvecs = group_total_matvecs
            est_rhs_cols = max((int(len(g)) for g in rhs_groups), default=0)
    else:
        max_rel_res = 0.0
        chunk_iters = []
        max_iters = 0
        total_matvecs = 0
        est_rhs_cols = 0

    gmres_est_local = estimate_gmres_memory(
        n_local=n_local_rows,
        n_global=n_global_rows,
        rhs_cols=est_rhs_cols,
        chunk_size=chunk_size,
        restart=restart,
        max_iters=max_iters,
        dtype=gmres_dtype,
        n_ranks=subcomm.size if subcomm is not None else 1,
    )
    v_alloc_max, _ = reduce_max_sum_int(gmres_est_local.v_basis_alloc_bytes, subcomm)
    v_used_max, _ = reduce_max_sum_int(gmres_est_local.v_basis_used_bytes, subcomm)
    hess_max, _ = reduce_max_sum_int(gmres_est_local.hessenberg_bytes, subcomm)
    ag_max, _ = reduce_max_sum_int(gmres_est_local.allgather_bytes, subcomm)
    sub_max, sub_sum = reduce_max_sum_int(gmres_est_local.total_subspace_bytes, subcomm)
    gmres_est_max = GMRESMemoryEstimate(
        effective_chunk_size=gmres_est_local.effective_chunk_size,
        dtype=gmres_est_local.dtype,
        itemsize=gmres_est_local.itemsize,
        v_basis_alloc_bytes=v_alloc_max,
        v_basis_used_bytes=v_used_max,
        hessenberg_bytes=hess_max,
        sol_rhs_bytes=gmres_est_local.sol_rhs_bytes,
        allgather_bytes=ag_max,
        total_subspace_bytes=sub_max,
    )

    solve_stats = mem_solve.stats
    assert solve_stats is not None

    del history, col_residuals
    free_mempool()

    if recover_system is not None and recover_system.low_rank_obc:
        phi_full, t_woodbury, wb_stats = timed_woodbury_recover(
            recover_system,
            phi,
            subcomm=subcomm,
            profiler=profiler,
            label=f"woodbury_recover, energy={energy}",
            track_memory=track_memory,
        )
        wb_peak_max = wb_stats.pool_peak_max
        wb_peak_sum = wb_stats.pool_peak_sum
        wb_dev_max = wb_stats.device_peak_max
        wb_dev_sum = wb_stats.device_peak_sum
        wb_pool_ranks = wb_stats.pool_peak_per_rank
        wb_dev_ranks = wb_stats.device_peak_per_rank
        del phi_full
    else:
        t_woodbury = 0.0
        n_ranks = subcomm.size if subcomm is not None else 1
        wb_peak_max = 0
        wb_peak_sum = 0
        wb_dev_max = 0
        wb_dev_sum = 0
        wb_pool_ranks = [0] * n_ranks
        wb_dev_ranks = [0] * n_ranks

    del phi
    free_mempool()

    resolved_t_pre = (
        float(t_analyze) + float(t_factorize) if t_pre is None else float(t_pre)
    )
    return SolveResult(
        energy=float(energy),
        rhs_cols=n_cols,
        converged=(info == 0),
        chunk_iters=chunk_iters,
        max_iters=max_iters,
        total_matvecs=total_matvecs,
        max_rel_res=max_rel_res,
        t_assemble=float(t_assemble),
        t_pre=resolved_t_pre,
        t_solve=float(t_solve),
        t_woodbury=float(t_woodbury),
        t_analyze=float(t_analyze),
        t_factorize=float(t_factorize),
        reanalyzed=bool(reanalyzed),
        mem_solve_peak_max=solve_stats.pool_peak_max,
        mem_solve_peak_sum=solve_stats.pool_peak_sum,
        mem_solve_after_max=solve_stats.after.pool_used_max,
        mem_solve_device_peak_max=solve_stats.device_peak_max,
        mem_solve_device_peak_sum=solve_stats.device_peak_sum,
        mem_woodbury_recover_peak_max=wb_peak_max,
        mem_woodbury_recover_peak_sum=wb_peak_sum,
        mem_woodbury_recover_device_peak_max=wb_dev_max,
        mem_woodbury_recover_device_peak_sum=wb_dev_sum,
        mem_gmres_v_basis_alloc_max=v_alloc_max,
        mem_gmres_v_basis_used_max=v_used_max,
        mem_gmres_hessenberg_max=hess_max,
        mem_gmres_allgather_max=ag_max,
        mem_gmres_subspace_max=sub_max,
        mem_gmres_subspace_sum=sub_sum,
        gmres_estimate=gmres_est_max,
        mem_solve_peak_per_rank=solve_stats.pool_peak_per_rank,
        mem_solve_device_peak_per_rank=solve_stats.device_peak_per_rank,
        mem_woodbury_recover_peak_per_rank=wb_pool_ranks,
        mem_woodbury_recover_device_peak_per_rank=wb_dev_ranks,
        solve_breakdown=solve_breakdown,
    )
