# Copyright (c) 2024-2026 ETH Zurich and the authors of the quatrex package.

"""Unit tests for benchmark FLOP accounting, sub-phase breakdowns, and NCU parsing."""

import sys
from pathlib import Path

import numpy as np
import pytest

_BENCHMARK_DIR = Path(__file__).resolve().parents[2] / "benchmark"
if str(_BENCHMARK_DIR) not in sys.path:
    sys.path.insert(0, str(_BENCHMARK_DIR))

from common import (  # noqa: E402
    BenchmarkRow,
    DirectBenchmarkRow,
    append_direct_result_csv,
    append_result_csv,
    extract_factorize_breakdown,
    extract_solve_breakdown,
)
from flops import (  # noqa: E402
    arith_flops_per_fma,
    estimate_direct_flops,
    estimate_gmres_solve_flops,
    estimate_schwarz_factorize_flops,
    trsv_flops,
)
from parse_ncu_flops import format_report, parse_ncu_csv  # noqa: E402
from plot_results import generate_plots  # noqa: E402


def test_arith_and_trsv_flops():
    assert arith_flops_per_fma(np.float64, np.float64) == 2
    assert arith_flops_per_fma(np.float64, np.complex128) == 4
    assert arith_flops_per_fma(np.complex128, np.complex128) == 8

    # Upper view doubles the sweep count relative to full view.
    f_full = trsv_flops(1000, 10, matrix_view="full", mat_dtype=np.float64)
    f_upper = trsv_flops(1000, 10, matrix_view="upper", mat_dtype=np.float64)
    assert f_full == pytest.approx(2 * 1000 * 10)
    assert f_upper == pytest.approx(2 * f_full)


def test_estimate_direct_flops_serial_and_global():
    fact_info = {
        "factor_flops": 4e12,
        "factor_flops_is_global": True,
        "lu_nnz": 1_000_000,
    }
    stats = estimate_direct_flops(
        fact_info,
        rhs_cols=20,
        matrix_view="upper",
        mat_dtype=np.complex128,
        rhs_dtype=np.complex128,
        t_factorize=2.0,
        t_solve=0.5,
        subcomm=None,
    )
    assert stats.flops_factorize == pytest.approx(4e12)
    assert stats.tflops_factorize == pytest.approx(2.0)
    expected_solve = 2 * 8 * 1_000_000 * 20
    assert stats.flops_solve == pytest.approx(expected_solve)
    assert stats.tflops_solve == pytest.approx(expected_solve / (0.5 * 1e12))


def test_estimate_schwarz_and_gmres_flops():
    precond_mem = {
        "factor_flops_sum": 10e12,
        "woodbury_factor_flops_sum": 2e12,
        "trsv_flops_per_col": 1e9,
        "woodbury_solve_flops_per_col": 2e8,
    }
    fac = estimate_schwarz_factorize_flops(
        precond_mem, t_factorize=4.0, t_fac_cudss_max=2.0, subcomm=None
    )
    assert fac.flops_factorize == pytest.approx(12e12)
    assert fac.tflops_factorize == pytest.approx(3.0)
    assert fac.tflops_factorize_cudss == pytest.approx(5.0)

    class _DummyMat:
        nnz = 500_000
        dtype = np.complex128

    sol = estimate_gmres_solve_flops(
        a_mat=_DummyMat(),
        precond_mem=precond_mem,
        n_global_rows=10_000,
        rhs_cols=10,
        chunk_iters=[5],
        total_matvecs=50,
        gmres_dtype=np.complex128,
        t_solve=1.0,
        subcomm=None,
        chunk_size=None,
        restart=100,
    )
    assert sol.flops_trsv > 0
    assert sol.flops_woodbury > 0
    assert sol.flops_matvec > 0
    assert sol.flops_ortho > 0
    assert sol.flops_solve == pytest.approx(
        sol.flops_trsv + sol.flops_woodbury + sol.flops_matvec + sol.flops_ortho
    )
    assert sol.tflops_solve == pytest.approx(sol.flops_solve / 1e12)


def test_extract_breakdowns_exact_summation():
    fac_events = [
        (0.0, 1, "DomainRedistributor: redistribute_matrix", 0.2, 0.2),
        (0.0, 1, "SchwarzPreconditioner: extract_submatrices", 0.3, 0.3),
        (0.0, 2, "cuDSS: factorization", 1.5, 1.5),
        (0.0, 2, "WoodburySolver: compute_w_vw", 0.4, 0.4),
        (0.0, 2, "WoodburySolver: capacitance_lu", 0.1, 0.1),
        (0.0, 0, "SchwarzPreconditioner: factorize", 2.6, 2.6),
    ]
    fbd = extract_factorize_breakdown(fac_events, t_factorize=2.8, subcomm=None)
    assert fbd.has_data
    assert fbd.redistribute is not None
    assert fbd.other is not None
    # Max (index 2) sums exactly to t_factorize = 2.8.
    max_sum = (
        fbd.redistribute[2]
        + fbd.extract[2]
        + fbd.cudss[2]
        + fbd.woodbury_w[2]
        + fbd.woodbury_lu[2]
        + fbd.other[2]
    )
    assert max_sum == pytest.approx(2.8)

    sol_events = [
        (0.0, 2, "DomainRedistributor: gather_to_local", 0.05, 0.05),
        (0.0, 3, "cuDSS: solve", 1.2, 1.2),
        (0.0, 2, "WoodburySolver: solve", 1.35, 1.35),
        (0.0, 2, "DomainRedistributor: scatter_from_local", 0.15, 0.15),
        (0.0, 1, "BlockGMRES: apply_a", 0.4, 0.4),
        (0.0, 1, "BlockGMRES: orthogonalize", 0.25, 0.25),
        (0.0, 1, "BlockGMRES: lstsq", 0.05, 0.05),
        (0.0, 1, "BlockGMRES: linear_comb", 0.02, 0.02),
    ]
    sbd = extract_solve_breakdown(sol_events, t_solve=2.5, subcomm=None)
    assert sbd.has_data
    assert sbd.woodbury is not None
    assert sbd.woodbury[2] == pytest.approx(0.15)
    sol_sum = (
        sbd.cudss[2]
        + sbd.woodbury[2]
        + sbd.comm[2]
        + sbd.matvec[2]
        + sbd.ortho[2]
        + sbd.lstsq[2]
        + sbd.reconstruct[2]
        + sbd.other[2]
    )
    assert sol_sum == pytest.approx(2.5)

    # Empty events gracefully yield has_data=False.
    assert not extract_factorize_breakdown([], 1.0, None).has_data
    assert not extract_solve_breakdown([], 1.0, None).has_data


def test_parse_ncu_csv_long_format(tmp_path: Path):
    csv_file = tmp_path / "ncu.csv"
    csv_file.write_text(
        "==PROF== Connected to process 12345\n"
        '"ID","Kernel Name","Metric Name","Metric Unit","Metric Value"\n'
        '"0","cudss_fact_kernel","sm__sass_thread_inst_executed_op_dadd_pred_on.sum","inst","1000000000"\n'
        '"0","cudss_fact_kernel","sm__sass_thread_inst_executed_op_dmul_pred_on.sum","inst","1000000000"\n'
        '"0","cudss_fact_kernel","sm__sass_thread_inst_executed_op_dfma_pred_on.sum","inst","4000000000"\n'
        '"0","cudss_fact_kernel","sm__ops_path_tensor_src_fp64.sum","","20000000000"\n'
        '"0","cudss_fact_kernel","gpu__time_duration.sum","ms","2.0"\n'
        '"0","cudss_fact_kernel","dram__bytes.sum","Mbyte","2000"\n',
        encoding="utf-8",
    )
    total, kernels = parse_ncu_csv(csv_file)
    assert total.launches == 1
    assert len(kernels) == 1
    # CUDA: 1e9 + 1e9 + 2 * 4e9 = 10e9; Tensor DMMA: 20e9 -> 30e9 FLOPs in 2ms -> 15.0 TFlop/s.
    assert total.fp64_flops == pytest.approx(30e9)
    assert total.tensor_fp64_flops == pytest.approx(20e9)
    assert total.gpu_time_s == pytest.approx(2e-3)
    assert total.tflops == pytest.approx(15.0)
    # 2000 MB in 2ms -> 1000 GB/s.
    assert total.hbm_gb_s == pytest.approx(1000.0)
    assert total.arithmetic_intensity == pytest.approx(15.0)
    report = format_report(csv_file, total, kernels)
    assert "15.000 TFlop/s" in report
    assert "Tensor Core (DMMA)" in report


def test_generate_plots_3row_and_direct(tmp_path: Path):
    schwarz_csv = tmp_path / "schwarz.csv"
    for e, tfac, tsol in ((0.6, 5.0, 3.5), (0.8, 4.8, 6.0)):
        row = BenchmarkRow(
            device="test_dev",
            backend="cupy",
            n_ranks=8,
            low_rank_obc=False,
            matrix_dtype="complex128",
            precond_dtype="complex128",
            energy=e,
            sample=0,
            reanalyzed=(e == 0.6),
            domain_size="50x50x0",
            overlap=5.0,
            partitions="8x3x1",
            n_domains=24,
            cap_strength=0.5,
            chunk_size="None",
            rhs_cols=20,
            converged=True,
            chunk_iters="30",
            max_iters=30,
            total_matvecs=600,
            max_rel_res=1e-7,
            t_assemble=1.0,
            t_analyze=10.0 if e == 0.6 else 0.0,
            t_factorize=tfac,
            t_pre=(10.0 if e == 0.6 else 0.0) + tfac,
            t_solve=tsol,
            woodbury_obc=True,
            t_fac_redistribute="0.1;0.15;0.2",
            t_fac_extract="0.1;0.15;0.2",
            t_fac_cudss=f"1.2;3.2;{tfac - 0.8:.6f}",
            t_fac_woodbury_w="0.1;0.2;0.25",
            t_fac_woodbury_lu="0.02;0.04;0.05",
            t_fac_other="0.05;0.08;0.1",
            t_fac_total_stats=f"1.57;3.82;{tfac:.6f}",
            t_sol_cudss=f"1.0;1.8;{tsol * 0.6:.6f}",
            t_sol_woodbury="0.05;0.08;0.1",
            t_sol_comm=f"{tsol * 0.4:.6f};{tsol * 0.2:.6f};0.2",
            t_sol_matvec="0.4;0.4;0.4",
            t_sol_ortho="0.2;0.2;0.2",
            t_sol_lstsq="0.05;0.05;0.05",
            t_sol_reconstruct="0.02;0.02;0.02",
            t_sol_other=f"0.1;0.1;{max(0.0, tsol - tsol * 0.6 - 0.97):.6f}",
            flops_factorize=50e12,
            flops_solve=12e12,
            tflops_factorize=50.0 / tfac,
            tflops_solve=12.0 / tsol,
        )
        append_result_csv(schwarz_csv, row)

    direct_csv = tmp_path / "direct.csv"
    drow = DirectBenchmarkRow(
        device="test_dev",
        backend="cupy",
        solver="cudss",
        n_ranks=8,
        low_rank_obc=True,
        matrix_dtype="float64",
        matrix_property="symmetric_indefinite",
        matrix_view="upper",
        reanalyzed=True,
        energy=0.6,
        n_orbitals=100000,
        nnz_local=1000000,
        rhs_cols=20,
        t_assemble=1.0,
        t_analyze=5.0,
        t_factorize=2.0,
        t_solve=0.5,
        t_total=7.5,
        max_rel_res=1e-12,
        flops_factorize=20e12,
        flops_solve=1e12,
        tflops_factorize=10.0,
        tflops_solve=2.0,
    )
    append_direct_result_csv(direct_csv, drow)

    written = generate_plots([schwarz_csv, direct_csv], out_dir=tmp_path / "plots")
    assert any("schwarz_breakdown_" in p.name for p in written)
    assert any("direct_breakdown_" in p.name for p in written)
    for p in written:
        assert p.exists() and p.stat().st_size > 0
