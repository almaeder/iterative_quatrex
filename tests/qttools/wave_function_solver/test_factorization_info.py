# Copyright (c) 2024-2026 ETH Zurich and the authors of the qttools package.

"""Tests for solver/preconditioner factorization introspection and memory tracking."""

import sys
from pathlib import Path

import numpy as np
import pytest

from qtmg.partitioning.core_partitioner import partition_orbitals
from qtmg.partitioning.overlap_addition import add_overlap
from qtmg.schwarz.schwarz import SchwarzPreconditioner
from qtmg.woodbury.low_rank import LowRankUpdate
from qtmg.woodbury.solver import WoodburySolver
from qttools import sparse, xp
from qttools.wave_function_solver import SuperLU, cuDSS
from qttools.wave_function_solver.cudss import (
    cudss_available,
    get_cudss_memory_usage,
    reset_cudss_peak_memory,
)

_BENCHMARK_DIR = Path(__file__).resolve().parents[3] / "benchmark"
if str(_BENCHMARK_DIR) not in sys.path:
    sys.path.insert(0, str(_BENCHMARK_DIR))

from common import (  # noqa: E402
    BenchmarkRow,
    DirectBenchmarkRow,
    append_direct_result_csv,
    append_result_csv,
)
from memory_tracker import (  # noqa: E402
    estimate_gmres_memory,
    estimate_sparse_bytes,
    track_phase_memory,
)
from plot_results import generate_plots  # noqa: E402


def _make_tridiag(n: int, dtype, fmt: str = "csr"):
    diag = xp.full(n, 4.0, dtype=dtype)
    off = xp.full(n - 1, -1.0, dtype=dtype)
    mat = sparse.diags([off, diag, off], [-1, 0, 1], format=fmt, dtype=dtype)
    if fmt == "csr":
        mat.indptr = mat.indptr.astype(xp.int32)
        mat.indices = mat.indices.astype(xp.int32)
    return mat


def test_superlu_factorization_info():
    """SuperLU exposes dtype metadata and positive LU nonzero count."""
    a = _make_tridiag(40, xp.float64, fmt="csc")
    with SuperLU(matrix_dtype=xp.float64) as solver:
        solver.analyze(a)
        solver.factorize(a)
        info = solver.get_factorization_info()

    assert info["matrix_dtype"] == "float64"
    assert info["is_complex"] is False
    assert info["bytes_per_entry"] == 8
    assert info["lu_nnz"] >= a.nnz
    assert info["lu_values_bytes"] == info["lu_nnz"] * 8


@pytest.mark.skipif(
    xp.__name__ != "cupy" or not cudss_available,
    reason="Requires CuPy and cuDSS",
)
def test_cudss_factorization_info_and_handler_bytes():
    """cuDSS exposes LU_NNZ, MEMORY_ESTIMATES, and live/peak handler bytes."""
    a = _make_tridiag(200, xp.float64, fmt="csr")
    a_upper = sparse.triu(a, format="csr")
    a_upper.indptr = a_upper.indptr.astype(xp.int32)
    a_upper.indices = a_upper.indices.astype(xp.int32)

    reset_cudss_peak_memory()
    with cuDSS(
        matrix_dtype=xp.float64,
        matrix_property="symmetric_indefinite",
        matrix_view="upper",
    ) as solver:
        solver.analyze(a_upper)
        solver.factorize(a_upper)
        info = solver.get_factorization_info()
        live_after, peak_after = get_cudss_memory_usage()

    assert info["matrix_dtype"] == "float64"
    assert info["is_complex"] is False
    assert info["matrix_view"] == "upper"
    assert info["lu_nnz"] > 0
    assert info["cudss_perm_dev_bytes"] > 0
    assert info["cudss_peak_dev_bytes"] >= info["cudss_perm_dev_bytes"]
    assert live_after > 0
    assert peak_after >= live_after


def test_woodbury_and_schwarz_memory_info():
    """WoodburySolver and SchwarzPreconditioner report submatrix, LU, and Woodbury stats."""
    n = 60
    coords = np.zeros((n, 3), dtype=float)
    coords[:, 0] = np.linspace(0.0, 60.0, n)
    lattice = np.diag([60.0, 10.0, 10.0])

    part = partition_orbitals(
        coords, lattice, (3, 1, 1), periodic=(False, False, False)
    )
    overlapping = add_overlap(part, coords, lattice, overlap_distance=5.0)
    a = _make_tridiag(n, xp.float64, fmt="csr")

    def factory():
        if xp.__name__ == "cupy" and cudss_available:
            return cuDSS(
                matrix_dtype=xp.float64,
                matrix_property="symmetric_indefinite",
                matrix_view="upper",
            )
        return SuperLU(matrix_dtype=xp.float64)

    with SchwarzPreconditioner(
        overlapping,
        factory,
        cap_strength=0.5,
        mode="ras",
        dtype=xp.complex128,
        woodbury_cap=True,
    ) as precond:
        precond.analyze(a)
        precond.factorize(a)
        mem = precond.get_memory_info()

    assert mem["n_local_domains"] == 3
    assert mem["solver_dtype"] == "float64"
    assert mem["solver_is_complex"] is False
    assert mem["submatrix_nnz_sum"] > 0
    assert mem["submatrix_bytes"] > 0
    assert mem["lu_nnz_sum"] is not None and mem["lu_nnz_sum"] > 0
    assert mem["woodbury_rank_sum"] > 0
    assert mem["woodbury_total_bytes"] > 0


def test_woodbury_solver_memory_info_direct():
    """WoodburySolver.get_memory_info accounts for W, K_lu, and update buffers."""
    a = _make_tridiag(30, xp.float64, fmt="csc")
    idx = xp.array([0, 1, 2], dtype=xp.int64)
    vals = xp.array([1j, 2j, 3j], dtype=xp.complex128)
    upd = LowRankUpdate.from_diagonal(idx, vals, 30)

    with WoodburySolver(SuperLU(matrix_dtype=xp.float64)) as wb:
        wb.analyze(a)
        wb.factorize(a, update=upd)
        info = wb.get_memory_info()

    assert info["rank"] == 3
    assert info["w_bytes"] > 0
    assert info["k_lu_bytes"] > 0
    assert info["update_bytes"] > 0
    assert info["total_woodbury_bytes"] == (
        info["w_bytes"] + info["k_lu_bytes"] + info["update_bytes"]
    )


def test_memory_tracker_and_plot_generation(tmp_path: Path):
    """Tests PeakMemoryHook, analytical estimators, CSV upgrade, and memory plots."""
    a = _make_tridiag(50, xp.complex128, fmt="csr")
    assert estimate_sparse_bytes(a) == (
        a.data.nbytes + a.indices.nbytes + a.indptr.nbytes
    )

    est = estimate_gmres_memory(
        n_local=1000,
        n_global=4000,
        rhs_cols=20,
        chunk_size=10,
        restart=50,
        max_iters=15,
        dtype=xp.complex128,
        n_ranks=4,
    )
    assert est.effective_chunk_size == 10
    assert est.v_basis_alloc_bytes == 51 * 1000 * 10 * 16
    assert est.v_basis_used_bytes == 16 * 1000 * 10 * 16
    assert est.allgather_bytes == 4000 * 10 * 16
    assert est.total_subspace_bytes > est.v_basis_alloc_bytes

    with track_phase_memory(None, enable_hook=True) as mem:
        buf = xp.ones((1024, 1024), dtype=xp.float64)
        del buf
    assert mem.stats is not None
    if xp.__name__ == "cupy":
        assert mem.stats.pool_peak_max >= 1024 * 1024 * 8

    # Smoke-test CSV writing and combined Direct + Schwarz memory breakdown plotting.
    direct_csv = tmp_path / "direct.csv"
    schwarz_csv = tmp_path / "schwarz.csv"
    append_direct_result_csv(
        direct_csv,
        DirectBenchmarkRow(
            device="test_dev",
            backend="cupy",
            solver="cudss",
            n_ranks=2,
            low_rank_obc=True,
            matrix_dtype="float64",
            matrix_property="symmetric_indefinite",
            matrix_view="upper",
            reanalyzed=True,
            energy=0.6,
            n_orbitals=10000,
            nnz_local=500000,
            rhs_cols=20,
            t_assemble=1.0,
            t_analyze=2.0,
            t_factorize=1.5,
            t_solve=0.2,
            t_total=3.7,
            max_rel_res=1e-12,
            matrix_is_complex=False,
            nnz_global=1000000,
            lu_nnz_global=5000000,
            fill_in_ratio=5.0,
            mem_baseline_outside_gib=0.5,
            mem_static_system_gib=1.2,
            mem_assembled_a_gib=0.3,
            mem_assembled_rhs_gib=0.05,
            mem_analyze_peak_gib=3.0,
            mem_after_analyze_gib=2.5,
            mem_factor_peak_gib=6.0,
            mem_after_factor_gib=4.8,
            mem_cudss_live_gib=3.2,
            mem_cudss_perm_est_gib=3.1,
            mem_cudss_peak_est_gib=5.5,
            mem_solve_peak_gib=5.0,
            mem_peak_pool_max_gib=6.0,
            mem_peak_pool_sum_gib=12.0,
            mem_peak_device_max_gib=6.5,
            mem_peak_device_sum_gib=13.0,
            mem_peak_pool_per_rank_gib="6.0;5.4",
            mem_peak_device_per_rank_gib="6.5;5.9",
            mem_after_factor_per_rank_gib="4.8;4.3",
        ),
    )
    append_result_csv(
        schwarz_csv,
        BenchmarkRow(
            device="test_dev",
            backend="cupy",
            n_ranks=2,
            low_rank_obc=False,
            matrix_dtype="complex128",
            precond_dtype="complex128",
            energy=0.6,
            sample=0,
            reanalyzed=True,
            domain_size=50.0,
            overlap=5.0,
            partitions="4x1x1",
            n_domains=4,
            cap_strength=0.5,
            chunk_size="None",
            rhs_cols=20,
            converged=True,
            chunk_iters="15",
            max_iters=15,
            total_matvecs=300,
            max_rel_res=1e-7,
            t_assemble=1.0,
            t_analyze=0.8,
            t_factorize=0.9,
            t_pre=1.7,
            t_solve=0.5,
            woodbury_obc=True,
            woodbury_cap=True,
            solver_dtype="float64",
            solver_property="symmetric_indefinite",
            solver_view="upper",
            solver_is_complex=False,
            n_local_domains_max=2,
            sub_nnz_global=1200000,
            lu_nnz_global=3000000,
            fill_in_ratio=2.5,
            woodbury_rank_sum=120,
            mem_baseline_outside_gib=0.5,
            mem_static_system_gib=1.2,
            mem_static_partition_gib=0.1,
            mem_assembled_a_gib=0.4,
            mem_assembled_rhs_gib=0.05,
            mem_analyze_peak_gib=2.2,
            mem_after_analyze_gib=2.0,
            mem_factor_peak_gib=3.5,
            mem_after_factor_gib=3.0,
            mem_submatrices_gib=0.3,
            mem_cudss_live_gib=0.9,
            mem_cudss_perm_est_gib=0.88,
            mem_woodbury_gib=0.2,
            mem_gmres_peak_gib=4.1,
            mem_gmres_v_basis_alloc_gib=0.8,
            mem_gmres_v_basis_used_gib=0.15,
            mem_gmres_subspace_gib=0.9,
            mem_gmres_subspace_sum_gib=1.8,
            mem_peak_pool_max_gib=4.1,
            mem_peak_pool_sum_gib=8.2,
            mem_peak_device_max_gib=4.6,
            mem_peak_device_sum_gib=9.2,
            mem_peak_pool_per_rank_gib="4.1;3.7",
            mem_peak_device_per_rank_gib="4.6;4.2",
            mem_after_factor_per_rank_gib="3.0;2.6",
        ),
    )

    written = generate_plots([direct_csv, schwarz_csv], out_dir=tmp_path / "plots")
    names = {p.name for p in written}
    assert "memory_breakdown_test_dev.png" in names
    assert "memory_per_rank_test_dev.png" in names
    assert any(n.startswith("direct_memory_") for n in names)
    assert any(n.startswith("schwarz_memory_") for n in names)


@pytest.mark.mpi(min_size=2)
def test_mpi_per_rank_memory_tracking():
    """Verifies per-rank memory gathering across MPI ranks."""
    from mpi4py.MPI import COMM_WORLD

    from qttools.comm.comm import _SubCommunicator

    subcomm = _SubCommunicator(COMM_WORLD)
    with track_phase_memory(subcomm, enable_hook=True) as mem:
        buf = xp.ones((512 * (subcomm.rank + 1), 1024), dtype=xp.float64)
        del buf
    assert mem.stats is not None
    assert len(mem.stats.pool_peak_per_rank) == subcomm.size
    assert len(mem.stats.device_peak_per_rank) == subcomm.size
    assert mem.stats.pool_peak_max == max(mem.stats.pool_peak_per_rank)
    assert mem.stats.pool_peak_sum == sum(mem.stats.pool_peak_per_rank)
    if xp.__name__ == "cupy":
        assert mem.stats.pool_peak_per_rank[1] >= mem.stats.pool_peak_per_rank[0]
