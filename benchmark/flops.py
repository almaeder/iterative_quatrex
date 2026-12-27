# Copyright (c) 2024-2026 ETH Zurich and the authors of the quatrex package.

"""Shared algorithmic FLOP and TFlop/s accounting for direct and Schwarz benchmarks."""

from dataclasses import dataclass
from typing import Any

import numpy as np

from qtmg.gmres.gmres import _balanced_chunk_bounds
from qtmg.woodbury.low_rank import LowRankOperator
from qttools import sparse, xp
from qttools.comm.comm import _SubCommunicator


def _reduce_sum_float(val: float, subcomm: _SubCommunicator | None) -> float:
    """Sums a scalar float across all ranks in ``subcomm``."""
    if subcomm is None or subcomm.size == 1:
        return float(val)
    local = np.array([float(val)], dtype=np.float64)
    total = np.zeros_like(local)
    subcomm.all_reduce(local, total, op="sum", backend="device_mpi")
    return float(total[0])


def _reduce_max_float(val: float, subcomm: _SubCommunicator | None) -> float:
    """Takes the maximum of a scalar float across all ranks in ``subcomm``."""
    if subcomm is None or subcomm.size == 1:
        return float(val)
    local = np.array([float(val)], dtype=np.float64)
    out = np.zeros_like(local)
    subcomm.all_reduce(local, out, op="max", backend="device_mpi")
    return float(out[0])


def _safe_tflops(flops: float, elapsed_s: float) -> float:
    """Converts FLOP count and wall time (s) to TFlop/s."""
    if np.isnan(flops) or flops <= 0.0 or np.isnan(elapsed_s) or elapsed_s <= 0.0:
        return float("nan")
    return float(flops) / (float(elapsed_s) * 1e12)


def arith_flops_per_fma(mat_dtype: Any, vec_dtype: Any = None) -> int:
    """Returns real FLOPs per FMA for ``mat @ vec`` (including real-aware ops).

    - Real matrix × real vector: 2 FLOPs (1 mul + 1 add).
    - Real matrix × complex vector (via real-aware split): 4 FLOPs.
    - Complex matrix × any vector: 8 FLOPs (6 mul + 2 add).
    """
    mat_is_cplx = bool(xp.issubdtype(xp.dtype(mat_dtype), xp.complexfloating))
    if mat_is_cplx:
        return 8
    if vec_dtype is not None and bool(
        xp.issubdtype(xp.dtype(vec_dtype), xp.complexfloating)
    ):
        return 4
    return 2


def trsv_flops(
    lu_nnz: int | float,
    n_cols: int,
    *,
    matrix_view: str,
    mat_dtype: Any,
    rhs_dtype: Any = None,
) -> float:
    """Estimates real FLOPs for sparse triangular solve(s) with ``n_cols`` RHS columns.

    For ``"upper"`` or ``"lower"`` views (symmetric/Hermitian LDL^T), ``lu_nnz``
    stores only one triangle while the solve performs both forward and backward
    sweeps, giving a factor of 2.
    """
    if lu_nnz <= 0 or n_cols <= 0:
        return 0.0
    view_mult = 2 if matrix_view in ("upper", "lower") else 1
    fma = arith_flops_per_fma(mat_dtype, rhs_dtype)
    return float(view_mult * fma * float(lu_nnz) * int(n_cols))


def _operator_local_nnz_flops_per_col(a_mat: Any, vec_dtype: Any) -> float:
    """Returns local-rank FLOPs per RHS column for applying ``a_mat @ x``."""
    if isinstance(a_mat, LowRankOperator):
        base_nnz = int(getattr(a_mat.base, "nnz", 0))
        base_fma = arith_flops_per_fma(a_mat.base.dtype, vec_dtype)
        flops = float(base_fma * base_nnz)
        upd = a_mat.update
        if upd is not None and upd.rank > 0:
            u_nnz = int(upd.u.nnz) if sparse.issparse(upd.u) else int(upd.u.size)
            v_nnz = int(upd.v.nnz) if sparse.issparse(upd.v) else int(upd.v.size)
            u_fma = arith_flops_per_fma(upd.u.dtype, vec_dtype)
            v_fma = arith_flops_per_fma(upd.v.dtype, vec_dtype)
            # In distributed LowRankOperator, U is row-sliced per rank while V
            # may be replicated; divide V's FLOPs by nothing if V is local, or
            # count full V once when reducing. Since V is small (rank x n_contact),
            # counting U locally and V on rank 0 avoids overcounting.
            flops += float(u_fma * u_nnz + v_fma * v_nnz)
        return flops

    nnz = int(getattr(a_mat, "nnz", 0))
    mat_dtype = getattr(a_mat, "dtype", vec_dtype)
    return float(arith_flops_per_fma(mat_dtype, vec_dtype) * nnz)


@dataclass
class DirectFlopStats:
    """FLOP and TFlop/s summary for a direct solver energy point."""

    flops_factorize: float = float("nan")
    flops_solve: float = float("nan")
    tflops_factorize: float = float("nan")
    tflops_solve: float = float("nan")


@dataclass
class SchwarzFactorFlopStats:
    """FLOP and TFlop/s summary for a Schwarz factorization step."""

    flops_factorize: float = float("nan")
    flops_factorize_cudss: float = float("nan")
    flops_factorize_woodbury: float = 0.0
    tflops_factorize: float = float("nan")
    tflops_factorize_cudss: float = float("nan")


@dataclass
class GMRESFlopStats:
    """FLOP and TFlop/s summary for a Block GMRES solve step."""

    flops_solve: float = float("nan")
    flops_trsv: float = 0.0
    flops_woodbury: float = 0.0
    flops_matvec: float = 0.0
    flops_ortho: float = 0.0
    tflops_solve: float = float("nan")


def estimate_direct_flops(
    fact_info: dict[str, Any],
    *,
    rhs_cols: int,
    matrix_view: str,
    mat_dtype: Any,
    rhs_dtype: Any,
    t_factorize: float,
    t_solve: float,
    subcomm: _SubCommunicator | None = None,
) -> DirectFlopStats:
    """Computes aggregate FLOPs and TFlop/s for a direct solver (serial or MGMN).

    Handles both serial solvers (per-rank counts summed) and distributed cuDSS
    MGMN (where ``CUDSS_DATA_FLOPS`` and ``CUDSS_DATA_LU_NNZ`` already report
    the global total on every rank).
    """
    is_global = bool(fact_info.get("factor_flops_is_global", False))

    if "factor_flops" in fact_info and fact_info["factor_flops"] is not None:
        local_fac = float(fact_info["factor_flops"])
        flops_fac = (
            _reduce_max_float(local_fac, subcomm)
            if is_global
            else _reduce_sum_float(local_fac, subcomm)
        )
    else:
        flops_fac = float("nan")

    if "lu_nnz" in fact_info and fact_info["lu_nnz"] is not None:
        local_lu = float(fact_info["lu_nnz"])
        lu_nnz_total = (
            _reduce_max_float(local_lu, subcomm)
            if is_global
            else _reduce_sum_float(local_lu, subcomm)
        )
        flops_sol = trsv_flops(
            lu_nnz_total,
            rhs_cols,
            matrix_view=matrix_view,
            mat_dtype=mat_dtype,
            rhs_dtype=rhs_dtype,
        )
    else:
        flops_sol = float("nan")

    return DirectFlopStats(
        flops_factorize=flops_fac,
        flops_solve=flops_sol,
        tflops_factorize=_safe_tflops(flops_fac, t_factorize),
        tflops_solve=_safe_tflops(flops_sol, t_solve),
    )


def estimate_schwarz_factorize_flops(
    precond_mem: dict[str, Any],
    *,
    t_factorize: float,
    t_fac_cudss_max: float = float("nan"),
    subcomm: _SubCommunicator | None = None,
) -> SchwarzFactorFlopStats:
    """Computes aggregate FLOPs and TFlop/s for ``SchwarzPreconditioner.factorize``."""
    wb_local = float(precond_mem.get("woodbury_factor_flops_sum", 0.0))
    wb_global = _reduce_sum_float(wb_local, subcomm)

    raw_cudss = precond_mem.get("factor_flops_sum")
    if raw_cudss is not None:
        cudss_global = _reduce_sum_float(float(raw_cudss), subcomm)
        total_fac = cudss_global + wb_global
    else:
        cudss_global = float("nan")
        total_fac = float("nan")

    return SchwarzFactorFlopStats(
        flops_factorize=total_fac,
        flops_factorize_cudss=cudss_global,
        flops_factorize_woodbury=wb_global,
        tflops_factorize=_safe_tflops(total_fac, t_factorize),
        tflops_factorize_cudss=_safe_tflops(cudss_global, t_fac_cudss_max),
    )


def _chunk_widths_for_solve(
    rhs_cols: int,
    n_global_rows: int,
    chunk_size: int | None,
    rhs_groups: list[np.ndarray] | None,
) -> list[int]:
    """Reconstructs the column width of each GMRES chunk in ``chunk_iters`` order."""
    if rhs_cols <= 0:
        return []
    if rhs_groups is None:
        step = (
            min(chunk_size, n_global_rows)
            if chunk_size is not None
            else min(rhs_cols, n_global_rows)
        )
        return [end - start for start, end in _balanced_chunk_bounds(rhs_cols, step)]

    widths: list[int] = []
    for grp in rhs_groups:
        g_cols = int(len(grp))
        if g_cols <= 0:
            continue
        step_g = (
            min(chunk_size, n_global_rows)
            if chunk_size is not None
            else min(g_cols, n_global_rows)
        )
        widths.extend(
            end - start for start, end in _balanced_chunk_bounds(g_cols, step_g)
        )
    return widths


def estimate_gmres_solve_flops(
    *,
    a_mat: Any,
    precond_mem: dict[str, Any],
    n_global_rows: int,
    rhs_cols: int,
    chunk_iters: list[int],
    total_matvecs: int,
    gmres_dtype: Any,
    t_solve: float,
    subcomm: _SubCommunicator | None = None,
    chunk_size: int | None = None,
    rhs_groups: list[np.ndarray] | None = None,
    restart: int = 100,
) -> GMRESFlopStats:
    """Computes aggregate algorithmic FLOPs and TFlop/s for Block GMRES solve.

    Accounts for:
    1. Subdomain triangular solves (``cuDSS: solve``) across all iterations +
       right-preconditioned solution reconstruction.
    2. Woodbury solve corrections (``V y``, ``K^-1 (V y)``, ``W t``).
    3. System matrix-vector products (``A x``, including low-rank OBC if active).
    4. Block Arnoldi orthogonalization (CGS2 + distributed TSQR).
    """
    if rhs_cols <= 0:
        return GMRESFlopStats()

    trsv_per_col = _reduce_sum_float(
        float(precond_mem.get("trsv_flops_per_col", 0.0)), subcomm
    )
    wb_per_col = _reduce_sum_float(
        float(precond_mem.get("woodbury_solve_flops_per_col", 0.0)), subcomm
    )
    matvec_per_col = _reduce_sum_float(
        _operator_local_nnz_flops_per_col(a_mat, gmres_dtype), subcomm
    )

    # Right-preconditioned GMRES applies M^-1 once per inner iteration plus once
    # per outer cycle during solution reconstruction.
    n_cycles_est = sum(
        max(1, (it + max(1, restart) - 1) // max(1, restart))
        for it in chunk_iters
        if it > 0
    )
    n_chunks_active = sum(1 for it in chunk_iters if it > 0)
    avg_cycles = n_cycles_est / max(1, n_chunks_active)
    n_precond_cols = float(total_matvecs) + avg_cycles * float(rhs_cols)
    # System A is applied once per inner iteration + initial residual + final check.
    n_matvec_cols = float(total_matvecs) + (1.0 + avg_cycles) * float(rhs_cols)

    flops_trsv = trsv_per_col * n_precond_cols
    flops_wb = wb_per_col * n_precond_cols
    flops_mv = matvec_per_col * n_matvec_cols

    # CGS2 + TSQR orthogonalization FLOPs across chunks and restart cycles:
    # For a cycle of m inner iterations with block width p:
    #   sum_{j=0}^{m-1} (4 * fma * N * (j+1)*p * p + 2 * fma * N * p^2)
    #   = 2 * fma * N * p^2 * m * (m + 2).
    fma_gmres = arith_flops_per_fma(gmres_dtype, gmres_dtype)
    widths = _chunk_widths_for_solve(rhs_cols, n_global_rows, chunk_size, rhs_groups)
    flops_ortho = 0.0
    for p_c, it_c in zip(widths, chunk_iters):
        rem = int(it_c)
        while rem > 0:
            m_cyc = min(rem, max(1, int(restart)))
            flops_ortho += float(
                2 * fma_gmres * n_global_rows * (p_c * p_c) * m_cyc * (m_cyc + 2)
            )
            rem -= m_cyc

    total_solve = flops_trsv + flops_wb + flops_mv + flops_ortho
    if trsv_per_col <= 0.0 and matvec_per_col <= 0.0:
        total_solve = float("nan")

    return GMRESFlopStats(
        flops_solve=total_solve,
        flops_trsv=flops_trsv,
        flops_woodbury=flops_wb,
        flops_matvec=flops_mv,
        flops_ortho=flops_ortho,
        tflops_solve=_safe_tflops(total_solve, t_solve),
    )
