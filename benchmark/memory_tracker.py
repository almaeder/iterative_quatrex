# Copyright (c) 2024-2026 ETH Zurich and the authors of the quatrex package.

"""GPU memory tracking, MPI aggregation, and analytical estimators for benchmarks."""

from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any

import numpy as np

from qtmg.gmres.gmres import _balanced_chunk_bounds
from qtmg.woodbury.low_rank import LowRankOperator, LowRankUpdate
from qttools import sparse, xp
from qttools.comm import comm
from qttools.comm.comm import _SubCommunicator
from qttools.datastructures.dcsx import DCSX
from qttools.utils.gpu_utils import synchronize_device
from qttools.utils.memory_utils import _get_host_meminfo
from qttools.wave_function_solver.cudss import (
    get_cudss_memory_usage,
    reset_cudss_peak_memory,
)

BYTES_PER_GIB = float(1024**3)
BYTES_PER_MIB = float(1024**2)


def bytes_to_gib(nbytes: float | int) -> float:
    """Converts a byte count to GiB (``1024**3`` bytes)."""
    return float(nbytes) / BYTES_PER_GIB


def format_bytes(nbytes: float | int) -> str:
    """Formats a byte count as GiB or MiB."""
    val = float(nbytes)
    if np.isnan(val):
        return "n/a"
    if abs(val) >= BYTES_PER_GIB:
        return f"{val / BYTES_PER_GIB:.3f} GiB"
    return f"{val / BYTES_PER_MIB:.1f} MiB"


def format_count(n: int | float | None) -> str:
    """Formats a large integer count with K/M/B suffixes."""
    if n is None or (isinstance(n, float) and np.isnan(n)):
        return "n/a"
    val = float(n)
    if abs(val) >= 1e9:
        return f"{val / 1e9:.2f}B"
    if abs(val) >= 1e6:
        return f"{val / 1e6:.2f}M"
    if abs(val) >= 1e3:
        return f"{val / 1e3:.1f}K"
    return f"{int(val)}"


def gather_rank_ints(
    local_val: int, subcomm: _SubCommunicator | None = None
) -> list[int]:
    """Gathers an integer metric from all ranks in ``subcomm`` (ordered by rank)."""
    val = int(local_val)
    if subcomm is None or subcomm.size == 1:
        return [val]
    send = np.array([val], dtype=np.int64)
    recv = np.empty(subcomm.size, dtype=np.int64)
    subcomm.all_gather(send, recv, backend="device_mpi")
    return [int(v) for v in recv]


def format_rank_gib(values_bytes: Sequence[int]) -> str:
    """Formats per-rank byte counts as a semicolon-separated GiB string for CSV."""
    return ";".join(f"{bytes_to_gib(v):.6f}" for v in values_bytes)


def elementwise_max_ranks(*rank_lists: Sequence[int]) -> list[int]:
    """Computes the per-rank maximum across multiple phases."""
    non_empty = [list(lst) for lst in rank_lists if lst]
    if not non_empty:
        return []
    n_ranks = max(len(lst) for lst in non_empty)
    out = [0] * n_ranks
    for lst in non_empty:
        for i, val in enumerate(lst):
            if val > out[i]:
                out[i] = int(val)
    return out


def reduce_max_sum_int(
    local_val: int, subcomm: _SubCommunicator | None = None
) -> tuple[int, int]:
    """Returns ``(max_across_ranks, sum_across_ranks)`` for an integer metric."""
    val = int(local_val)
    if subcomm is None or subcomm.size == 1:
        return val, val
    buf = np.array([val], dtype=np.int64)
    out_max = np.empty_like(buf)
    out_sum = np.empty_like(buf)
    subcomm.all_reduce(buf, out_max, op="max", backend="device_mpi")
    subcomm.all_reduce(buf, out_sum, op="sum", backend="device_mpi")
    return int(out_max[0]), int(out_sum[0])


def reduce_max_sum_float(
    local_val: float, subcomm: _SubCommunicator | None = None
) -> tuple[float, float]:
    """Returns ``(max_across_ranks, sum_across_ranks)`` for a float metric."""
    val = float(local_val)
    if subcomm is None or subcomm.size == 1:
        return val, val
    buf = np.array([val], dtype=np.float64)
    out_max = np.empty_like(buf)
    out_sum = np.empty_like(buf)
    subcomm.all_reduce(buf, out_max, op="max", backend="device_mpi")
    subcomm.all_reduce(buf, out_sum, op="sum", backend="device_mpi")
    return float(out_max[0]), float(out_sum[0])


if xp.__name__ == "cupy":

    class PeakMemoryHook(xp.cuda.MemoryHook):
        """CuPy MemoryHook tracking exact transient peak ``pool.used_bytes()``."""

        name = "PeakMemoryHook"

        def __init__(self) -> None:
            super().__init__()
            self._pool = xp.get_default_memory_pool()
            self.peak_used_bytes: int = int(self._pool.used_bytes())

        def alloc_postprocess(self, **kwargs: Any) -> None:
            used = int(self._pool.used_bytes())
            if used > self.peak_used_bytes:
                self.peak_used_bytes = used

        def malloc_postprocess(self, **kwargs: Any) -> None:
            used = int(self._pool.used_bytes())
            if used > self.peak_used_bytes:
                self.peak_used_bytes = used

else:

    class PeakMemoryHook:  # type: ignore[no-redef]
        """No-op peak memory hook for the NumPy CPU backend."""

        def __init__(self) -> None:
            self.peak_used_bytes: int = 0

        def __enter__(self) -> "PeakMemoryHook":
            return self

        def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
            return None


@dataclass
class MemorySnapshot:
    """Point-in-time host and GPU memory snapshot (local and MPI-aggregated)."""

    pool_used: int
    pool_total: int
    cudss_live: int
    device_used: int
    device_total: int
    outside_pool: int
    host_used: int
    pool_used_max: int
    pool_used_sum: int
    pool_total_max: int
    pool_total_sum: int
    cudss_live_max: int
    cudss_live_sum: int
    device_used_max: int
    device_used_sum: int
    outside_pool_max: int
    outside_pool_sum: int
    pool_used_per_rank: list[int]
    device_used_per_rank: list[int]


def snapshot_memory(subcomm: _SubCommunicator | None = None) -> MemorySnapshot:
    """Captures a synchronized local and MPI-aggregated memory snapshot."""
    host_free_kb, host_total_kb = _get_host_meminfo()
    if np.isnan(host_free_kb) or np.isnan(host_total_kb):
        host_used = 0
    else:
        host_used = max(0, int((host_total_kb - host_free_kb) * 1024))

    if xp.__name__ == "cupy":
        synchronize_device()
        gpu_free, gpu_total = xp.cuda.Device().mem_info
        device_used = max(0, int(gpu_total - gpu_free))
        device_total = int(gpu_total)
        pool = xp.get_default_memory_pool()
        pool_used = int(pool.used_bytes())
        pool_total = int(pool.total_bytes())
        outside_pool = max(0, device_used - pool_total)
        cudss_live, _ = get_cudss_memory_usage()
    else:
        device_used = 0
        device_total = 0
        pool_used = 0
        pool_total = 0
        outside_pool = 0
        cudss_live = 0

    pool_used_per_rank = gather_rank_ints(pool_used, subcomm)
    device_used_per_rank = gather_rank_ints(device_used, subcomm)
    pool_used_max = max(pool_used_per_rank)
    pool_used_sum = sum(pool_used_per_rank)
    pool_total_max, pool_total_sum = reduce_max_sum_int(pool_total, subcomm)
    cudss_live_max, cudss_live_sum = reduce_max_sum_int(cudss_live, subcomm)
    device_used_max = max(device_used_per_rank)
    device_used_sum = sum(device_used_per_rank)
    outside_pool_max, outside_pool_sum = reduce_max_sum_int(outside_pool, subcomm)

    return MemorySnapshot(
        pool_used=pool_used,
        pool_total=pool_total,
        cudss_live=cudss_live,
        device_used=device_used,
        device_total=device_total,
        outside_pool=outside_pool,
        host_used=host_used,
        pool_used_max=pool_used_max,
        pool_used_sum=pool_used_sum,
        pool_total_max=pool_total_max,
        pool_total_sum=pool_total_sum,
        cudss_live_max=cudss_live_max,
        cudss_live_sum=cudss_live_sum,
        device_used_max=device_used_max,
        device_used_sum=device_used_sum,
        outside_pool_max=outside_pool_max,
        outside_pool_sum=outside_pool_sum,
        pool_used_per_rank=pool_used_per_rank,
        device_used_per_rank=device_used_per_rank,
    )


@dataclass
class PhaseMemoryStats:
    """Memory statistics collected across a single benchmarked phase."""

    before: MemorySnapshot
    after: MemorySnapshot
    pool_peak_local: int
    pool_peak_max: int
    pool_peak_sum: int
    cudss_peak_local: int
    cudss_peak_max: int
    cudss_peak_sum: int
    device_peak_local: int
    device_peak_max: int
    device_peak_sum: int
    delta_used_max: int
    delta_used_sum: int
    pool_peak_per_rank: list[int]
    device_peak_per_rank: list[int]


class _PhaseMemoryBox:
    """Mutable container populated with ``PhaseMemoryStats`` on context exit."""

    def __init__(self) -> None:
        self.stats: PhaseMemoryStats | None = None


@contextmanager
def track_phase_memory(
    subcomm: _SubCommunicator | None = None,
    *,
    enable_hook: bool = True,
) -> Iterator[_PhaseMemoryBox]:
    """Tracks persistent delta and transient peak GPU memory over a code block."""
    box = _PhaseMemoryBox()
    before = snapshot_memory(subcomm)
    reset_cudss_peak_memory()

    if enable_hook and xp.__name__ == "cupy":
        hook = PeakMemoryHook()
        with hook:
            yield box
        after = snapshot_memory(subcomm)
        pool_peak_local = max(hook.peak_used_bytes, before.pool_used, after.pool_used)
    else:
        yield box
        after = snapshot_memory(subcomm)
        pool_peak_local = max(before.pool_used, after.pool_used)

    _, cudss_peak_local = get_cudss_memory_usage()
    cudss_peak_local = max(cudss_peak_local, before.cudss_live, after.cudss_live)

    device_peak_local = max(
        before.device_used,
        after.device_used,
        pool_peak_local + after.outside_pool,
    )

    pool_peak_per_rank = gather_rank_ints(pool_peak_local, subcomm)
    device_peak_per_rank = gather_rank_ints(device_peak_local, subcomm)
    pool_peak_max = max(pool_peak_per_rank)
    pool_peak_sum = sum(pool_peak_per_rank)
    cudss_peak_max, cudss_peak_sum = reduce_max_sum_int(cudss_peak_local, subcomm)
    device_peak_max = max(device_peak_per_rank)
    device_peak_sum = sum(device_peak_per_rank)
    delta_local = after.pool_used - before.pool_used
    delta_used_max, delta_used_sum = reduce_max_sum_int(delta_local, subcomm)

    box.stats = PhaseMemoryStats(
        before=before,
        after=after,
        pool_peak_local=pool_peak_local,
        pool_peak_max=pool_peak_max,
        pool_peak_sum=pool_peak_sum,
        cudss_peak_local=cudss_peak_local,
        cudss_peak_max=cudss_peak_max,
        cudss_peak_sum=cudss_peak_sum,
        device_peak_local=device_peak_local,
        device_peak_max=device_peak_max,
        device_peak_sum=device_peak_sum,
        delta_used_max=delta_used_max,
        delta_used_sum=delta_used_sum,
        pool_peak_per_rank=pool_peak_per_rank,
        device_peak_per_rank=device_peak_per_rank,
    )


def estimate_sparse_bytes(mat: Any) -> int:
    """Computes exact buffer byte size of a sparse matrix, DCSX, or LowRankOperator."""
    if mat is None:
        return 0
    if isinstance(mat, LowRankOperator):
        return estimate_sparse_bytes(mat.base) + estimate_sparse_bytes(mat.update)
    if isinstance(mat, LowRankUpdate):
        total = 0
        for buf in (mat.u, mat.v, mat._c, mat._c_inv):
            total += estimate_sparse_bytes(buf)
        return total
    if isinstance(mat, DCSX):
        total = 0
        if getattr(mat, "_data", None) is not None:
            total += int(mat._data.nbytes)
        for attr in ("rows", "cols", "row_ind", "col_ind", "indptr", "indices"):
            arr = getattr(mat, attr, None)
            if arr is not None and hasattr(arr, "nbytes"):
                total += int(arr.nbytes)
        return total
    if sparse.issparse(mat):
        total = int(mat.data.nbytes)
        if hasattr(mat, "indices"):
            total += int(mat.indices.nbytes)
        if hasattr(mat, "indptr"):
            total += int(mat.indptr.nbytes)
        if hasattr(mat, "row"):
            total += int(mat.row.nbytes + mat.col.nbytes)
        return total
    if hasattr(mat, "nbytes"):
        return int(mat.nbytes)
    return 0


@dataclass
class GMRESMemoryEstimate:
    """Analytical GPU memory breakdown for a restarted BlockGMRES solve."""

    effective_chunk_size: int
    dtype: str
    itemsize: int
    v_basis_alloc_bytes: int
    v_basis_used_bytes: int
    hessenberg_bytes: int
    sol_rhs_bytes: int
    allgather_bytes: int
    total_subspace_bytes: int


def estimate_gmres_memory(
    *,
    n_local: int,
    n_global: int,
    rhs_cols: int,
    chunk_size: int | None,
    restart: int,
    max_iters: int,
    dtype: Any,
    n_ranks: int,
) -> GMRESMemoryEstimate:
    """Estimates per-rank GPU memory allocated by ``BlockGMRES``."""
    dt = xp.dtype(dtype)
    itemsize = int(dt.itemsize)
    if rhs_cols <= 0 or n_local <= 0:
        return GMRESMemoryEstimate(
            effective_chunk_size=0,
            dtype=str(dt),
            itemsize=itemsize,
            v_basis_alloc_bytes=0,
            v_basis_used_bytes=0,
            hessenberg_bytes=0,
            sol_rhs_bytes=0,
            allgather_bytes=0,
            total_subspace_bytes=0,
        )

    step = (
        min(chunk_size, n_global) if chunk_size is not None else min(rhs_cols, n_global)
    )
    bounds = _balanced_chunk_bounds(rhs_cols, step)
    p = max((end - start for start, end in bounds), default=0)

    v_basis_alloc = (restart + 1) * n_local * p * itemsize
    used_steps = min(max_iters, restart)
    v_basis_used = (used_steps + 1) * n_local * p * itemsize
    hessenberg = ((restart + 1) * p * restart * p + (restart + 1) * p * p) * itemsize
    sol_rhs = 2 * n_local * rhs_cols * itemsize
    allgather = n_global * p * itemsize if n_ranks > 1 else 0
    total = v_basis_alloc + hessenberg + sol_rhs + allgather

    return GMRESMemoryEstimate(
        effective_chunk_size=p,
        dtype=str(dt),
        itemsize=itemsize,
        v_basis_alloc_bytes=v_basis_alloc,
        v_basis_used_bytes=v_basis_used,
        hessenberg_bytes=hessenberg,
        sol_rhs_bytes=sol_rhs,
        allgather_bytes=allgather,
        total_subspace_bytes=total,
    )


def print_direct_memory_summary(
    *,
    device: str,
    solver: str,
    energy: float,
    n_ranks: int,
    matrix_dtype: str,
    matrix_property: str,
    matrix_view: str,
    n_orbitals: int,
    nnz_global: int,
    lu_nnz_global: int | None,
    fill_in_ratio: float,
    rhs_cols: int,
    mem_baseline_outside_max: int,
    mem_static_system_max: int,
    mem_static_system_sum: int,
    mem_a_max: int,
    mem_rhs_max: int,
    mem_analyze_peak_max: int,
    mem_after_analyze_max: int,
    mem_factor_peak_max: int,
    mem_after_factor_max: int,
    mem_cudss_live_max: int,
    mem_cudss_perm_est_max: int | None,
    mem_cudss_peak_est_max: int | None,
    mem_solve_peak_max: int,
    mem_peak_pool_max: int,
    mem_peak_pool_sum: int,
    mem_peak_device_max: int,
    mem_peak_device_sum: int,
) -> None:
    """Prints a structured rank-0 GPU memory & factorization summary for direct solve."""
    if comm.rank != 0:
        return

    fill_str = f"{fill_in_ratio:.2f}x" if not np.isnan(fill_in_ratio) else "n/a"
    lines = [
        "",
        f"[Direct Memory Summary | {device} | {solver} r={n_ranks} | E={energy:.3f} eV]",
        "-" * 88,
        f"  Factorization : {matrix_dtype} ({matrix_property}, view={matrix_view}) | "
        f"N={format_count(n_orbitals)} | nnz(A)={format_count(nnz_global)} | "
        f"nnz(LU)={format_count(lu_nnz_global)} | fill-in={fill_str} | rhs_cols={rhs_cols}",
        "-" * 88,
        f"  {'Component':<38} {'Max / GPU':>14} {'Sum (all GPUs)':>16}",
        f"  {'-' * 38} {'-' * 14} {'-' * 16}",
        f"  {'Outside pool (CUDA/NCCL baseline)':<38} {format_bytes(mem_baseline_outside_max):>14} {'-':>16}",
        f"  {'Static BenchmarkSystem (pool)':<38} {format_bytes(mem_static_system_max):>14} {format_bytes(mem_static_system_sum):>16}",
        f"  {'Assembled A (CSR/CSC) + RHS':<38} {format_bytes(mem_a_max + mem_rhs_max):>14} {'-':>16}",
        f"  {'After analyze (pool used)':<38} {format_bytes(mem_after_analyze_max):>14} {'-':>16}",
        f"  {'Analyze peak (pool used)':<38} {format_bytes(mem_analyze_peak_max):>14} {'-':>16}",
        f"  {'After factorize (pool used)':<38} {format_bytes(mem_after_factor_max):>14} {'-':>16}",
        f"  {'  of which cuDSS live (handler)':<38} {format_bytes(mem_cudss_live_max):>14} {'-':>16}",
    ]
    if mem_cudss_perm_est_max is not None:
        lines.append(
            f"  {'  cuDSS estimate (perm / peak dev)':<38} "
            f"{format_bytes(mem_cudss_perm_est_max):>14} / {format_bytes(mem_cudss_peak_est_max or 0)}"
        )
    lines.extend(
        [
            f"  {'Factorize peak (pool used)':<38} {format_bytes(mem_factor_peak_max):>14} {'-':>16}",
            f"  {'Solve peak (pool used)':<38} {format_bytes(mem_solve_peak_max):>14} {'-':>16}",
            f"  {'-' * 38} {'-' * 14} {'-' * 16}",
            f"  {'TOTAL Peak CuPy+cuDSS Pool':<38} {format_bytes(mem_peak_pool_max):>14} {format_bytes(mem_peak_pool_sum):>16}",
            f"  {'TOTAL Peak Device (incl. outside)':<38} {format_bytes(mem_peak_device_max):>14} {format_bytes(mem_peak_device_sum):>16}",
            "-" * 88,
            "",
        ]
    )
    print("\n".join(lines), flush=True)


def print_schwarz_memory_summary(
    *,
    device: str,
    energy: float,
    n_ranks: int,
    partitions: tuple[int, int, int],
    n_domains: int,
    n_local_domains_max: int,
    solver_dtype: str,
    solver_property: str,
    solver_view: str,
    precond_dtype: str,
    sub_nnz_global: int,
    lu_nnz_global: int | None,
    fill_in_ratio: float,
    woodbury_rank_sum: int,
    rhs_cols: int,
    chunk_size: int | None,
    restart: int,
    max_iters: int,
    mem_baseline_outside_max: int,
    mem_static_system_max: int,
    mem_static_system_sum: int,
    mem_static_partition_max: int,
    mem_a_max: int,
    mem_rhs_max: int,
    mem_analyze_peak_max: int,
    mem_after_analyze_max: int,
    mem_factor_peak_max: int,
    mem_after_factor_max: int,
    mem_submatrices_max: int,
    mem_cudss_live_max: int,
    mem_cudss_perm_est_max: int | None,
    mem_woodbury_max: int,
    mem_gmres_peak_max: int,
    gmres_est_max: GMRESMemoryEstimate,
    mem_gmres_subspace_sum: int,
    mem_peak_pool_max: int,
    mem_peak_pool_sum: int,
    mem_peak_device_max: int,
    mem_peak_device_sum: int,
) -> None:
    """Prints a structured rank-0 GPU memory & factorization summary for Schwarz+GMRES."""
    if comm.rank != 0:
        return

    fill_str = f"{fill_in_ratio:.2f}x" if not np.isnan(fill_in_ratio) else "n/a"
    gmres_delta_max = max(0, mem_gmres_peak_max - mem_after_factor_max)
    gmres_overhead_max = max(0, gmres_delta_max - gmres_est_max.total_subspace_bytes)
    lines = [
        "",
        f"[Schwarz+GMRES Memory Summary | {device} | r={n_ranks} splits={partitions} | E={energy:.3f} eV]",
        "-" * 92,
        f"  Subdomain Fact: {solver_dtype} ({solver_property}, view={solver_view}) | "
        f"precond={precond_dtype} | domains={n_domains} (max {n_local_domains_max}/rank)",
        f"  Fill-in       : sub_nnz={format_count(sub_nnz_global)} | "
        f"lu_nnz={format_count(lu_nnz_global)} | fill-in={fill_str} | "
        f"woodbury_rank_sum={woodbury_rank_sum}",
        f"  GMRES         : rhs_cols={rhs_cols}, chunk={chunk_size} (p={gmres_est_max.effective_chunk_size}), "
        f"restart={restart}, max_iters={max_iters}, dtype={gmres_est_max.dtype}",
        "-" * 92,
        f"  {'Component':<42} {'Max / GPU':>14} {'Sum (all GPUs)':>16}",
        f"  {'-' * 42} {'-' * 14} {'-' * 16}",
        f"  {'Outside pool (CUDA/NCCL baseline)':<42} {format_bytes(mem_baseline_outside_max):>14} {'-':>16}",
        f"  {'Static BenchmarkSystem (pool)':<42} {format_bytes(mem_static_system_max):>14} {format_bytes(mem_static_system_sum):>16}",
        f"  {'Static Partition + Redistributor (delta)':<42} {format_bytes(mem_static_partition_max):>14} {'-':>16}",
        f"  {'Assembled A + RHS':<42} {format_bytes(mem_a_max + mem_rhs_max):>14} {'-':>16}",
        f"  {'After Schwarz analyze (pool used)':<42} {format_bytes(mem_after_analyze_max):>14} {'-':>16}",
        f"  {'Schwarz analyze peak (pool used)':<42} {format_bytes(mem_analyze_peak_max):>14} {'-':>16}",
        f"  {'After Schwarz factorize (pool used)':<42} {format_bytes(mem_after_factor_max):>14} {'-':>16}",
        f"  {'  Subdomain CSR templates':<42} {format_bytes(mem_submatrices_max):>14} {'-':>16}",
        f"  {'  cuDSS live factors (handler)':<42} {format_bytes(mem_cudss_live_max):>14} {'-':>16}",
    ]
    if mem_cudss_perm_est_max is not None:
        lines.append(
            f"  {'  cuDSS perm estimate (sum local)':<42} {format_bytes(mem_cudss_perm_est_max):>14} {'-':>16}"
        )
    lines.extend(
        [
            f"  {'  Woodbury state (W + K_lu + update)':<42} {format_bytes(mem_woodbury_max):>14} {'-':>16}",
            f"  {'Schwarz factorize peak (pool used)':<42} {format_bytes(mem_factor_peak_max):>14} {'-':>16}",
            f"  {'GMRES solve peak (pool used)':<42} {format_bytes(mem_gmres_peak_max):>14} {'-':>16}",
            f"  {'  GMRES peak delta above factorize':<42} {format_bytes(gmres_delta_max):>14} {'-':>16}",
            f"  {'  GMRES subspace (analytical total)':<42} {format_bytes(gmres_est_max.total_subspace_bytes):>14} {format_bytes(mem_gmres_subspace_sum):>16}",
            f"  {'    v_basis allocated (restart+1)':<42} {format_bytes(gmres_est_max.v_basis_alloc_bytes):>14} {'-':>16}",
            f"  {'    v_basis actually used (iters+1)':<42} {format_bytes(gmres_est_max.v_basis_used_bytes):>14} {'-':>16}",
            f"  {'    Hessenberg H + rhs_h':<42} {format_bytes(gmres_est_max.hessenberg_bytes):>14} {'-':>16}",
            f"  {'    all_gather buffer (apply_a)':<42} {format_bytes(gmres_est_max.allgather_bytes):>14} {'-':>16}",
            f"  {'  GMRES/Schwarz apply workspace overhead':<42} {format_bytes(gmres_overhead_max):>14} {'-':>16}",
            f"  {'-' * 42} {'-' * 14} {'-' * 16}",
            f"  {'TOTAL Peak CuPy+cuDSS Pool':<42} {format_bytes(mem_peak_pool_max):>14} {format_bytes(mem_peak_pool_sum):>16}",
            f"  {'TOTAL Peak Device (incl. outside)':<42} {format_bytes(mem_peak_device_max):>14} {format_bytes(mem_peak_device_sum):>16}",
            "-" * 92,
            "",
        ]
    )
    print("\n".join(lines), flush=True)
