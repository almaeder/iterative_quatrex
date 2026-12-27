# Copyright (c) 2024-2026 ETH Zurich and the authors of the quatrex package.

"""Parse NVIDIA Nsight Compute (ncu --csv) outputs for FP64 TFlop/s and HBM bandwidth."""

import argparse
import csv
import io
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

_UNIT_SCALE_TIME_S = {
    "s": 1.0,
    "second": 1.0,
    "ms": 1e-3,
    "msecond": 1e-3,
    "us": 1e-6,
    "usecond": 1e-6,
    "ns": 1e-9,
    "nsecond": 1e-9,
}

_UNIT_SCALE_BYTES = {
    "byte": 1.0,
    "bytes": 1.0,
    "kbyte": 1e3,
    "kb": 1e3,
    "mbyte": 1e6,
    "mb": 1e6,
    "gbyte": 1e9,
    "gb": 1e9,
    "tbyte": 1e12,
    "tb": 1e12,
}

_UNIT_SCALE_COUNT = {
    "": 1.0,
    "inst": 1.0,
    "k": 1e3,
    "m": 1e6,
    "g": 1e9,
}


def _parse_float(val: str) -> float:
    cleaned = val.strip().replace(",", "")
    if not cleaned or cleaned.lower() in ("n/a", "nan"):
        return 0.0
    return float(cleaned)


def _scale_value(val: float, unit: str, table: dict[str, float]) -> float:
    key = unit.strip().lower()
    if key in table:
        return val * table[key]
    return val


@dataclass
class KernelProfile:
    """Aggregated hardware-counter metrics for one kernel or total run."""

    name: str
    launches: int = 0
    fp64_flops: float = 0.0
    tensor_fp64_flops: float = 0.0
    gpu_time_s: float = 0.0
    dram_bytes: float = 0.0

    @property
    def tflops(self) -> float:
        return (
            self.fp64_flops / (self.gpu_time_s * 1e12) if self.gpu_time_s > 0 else 0.0
        )

    @property
    def hbm_gb_s(self) -> float:
        return self.dram_bytes / (self.gpu_time_s * 1e9) if self.gpu_time_s > 0 else 0.0

    @property
    def arithmetic_intensity(self) -> float:
        return self.fp64_flops / self.dram_bytes if self.dram_bytes > 0 else 0.0


def parse_ncu_csv(csv_path: Path) -> tuple[KernelProfile, list[KernelProfile]]:
    """Parses an ``ncu --csv`` file into total and per-kernel ``KernelProfile``s.

    Supports both ``ncu``'s long format (``Metric Name``, ``Metric Unit``,
    ``Metric Value``) and wide format (one column per metric).
    """
    lines = csv_path.read_text(encoding="utf-8", errors="replace").splitlines()
    # Skip any non-CSV preamble lines (e.g. ==PROF== Connected to process ...).
    header_idx = None
    for idx, line in enumerate(lines):
        if line.startswith('"ID"') or line.startswith("ID,"):
            header_idx = idx
            break
    if header_idx is None:
        return KernelProfile(name=csv_path.name), []

    csv_text = "\n".join(lines[header_idx:])
    reader = csv.DictReader(io.StringIO(csv_text))
    fieldnames = reader.fieldnames or []

    by_launch: dict[tuple[str, str], dict[str, float]] = defaultdict(
        lambda: {
            "dadd": 0.0,
            "dmul": 0.0,
            "dfma": 0.0,
            "tensor_fp64": 0.0,
            "time_s": 0.0,
            "dram_b": 0.0,
        }
    )

    if "Metric Name" in fieldnames and "Metric Value" in fieldnames:
        for row in reader:
            launch_id = (row.get("ID") or "").strip()
            kname = (row.get("Kernel Name") or "unknown").strip()
            mname = (row.get("Metric Name") or "").strip()
            munit = (row.get("Metric Unit") or "").strip()
            mval = _parse_float(row.get("Metric Value") or "")
            rec = by_launch[(launch_id, kname)]
            if "op_dadd_pred_on" in mname:
                rec["dadd"] += _scale_value(mval, munit, _UNIT_SCALE_COUNT)
            elif "op_dmul_pred_on" in mname:
                rec["dmul"] += _scale_value(mval, munit, _UNIT_SCALE_COUNT)
            elif "op_dfma_pred_on" in mname:
                rec["dfma"] += _scale_value(mval, munit, _UNIT_SCALE_COUNT)
            elif "ops_path_tensor_src_fp64" in mname:
                rec["tensor_fp64"] += _scale_value(mval, munit, _UNIT_SCALE_COUNT)
            elif "gpu__time_duration" in mname:
                rec["time_s"] += _scale_value(mval, munit, _UNIT_SCALE_TIME_S)
            elif "dram__bytes" in mname:
                rec["dram_b"] += _scale_value(mval, munit, _UNIT_SCALE_BYTES)
    else:
        # Wide format: first row after header may contain units.
        rows_list = list(reader)
        unit_row: dict[str, str] = {}
        data_rows = rows_list
        if rows_list and not (rows_list[0].get("ID") or "").strip().isdigit():
            unit_row = rows_list[0]
            data_rows = rows_list[1:]
        for row in data_rows:
            launch_id = (row.get("ID") or "").strip()
            kname = (row.get("Kernel Name") or "unknown").strip()
            rec = by_launch[(launch_id, kname)]
            for col, raw_val in row.items():
                if not col:
                    continue
                unit = unit_row.get(col, "")
                if "op_dadd_pred_on" in col:
                    rec["dadd"] += _scale_value(
                        _parse_float(raw_val), unit, _UNIT_SCALE_COUNT
                    )
                elif "op_dmul_pred_on" in col:
                    rec["dmul"] += _scale_value(
                        _parse_float(raw_val), unit, _UNIT_SCALE_COUNT
                    )
                elif "op_dfma_pred_on" in col:
                    rec["dfma"] += _scale_value(
                        _parse_float(raw_val), unit, _UNIT_SCALE_COUNT
                    )
                elif "ops_path_tensor_src_fp64" in col:
                    rec["tensor_fp64"] += _scale_value(
                        _parse_float(raw_val), unit, _UNIT_SCALE_COUNT
                    )
                elif "gpu__time_duration" in col:
                    rec["time_s"] += _scale_value(
                        _parse_float(raw_val), unit, _UNIT_SCALE_TIME_S
                    )
                elif "dram__bytes" in col:
                    rec["dram_b"] += _scale_value(
                        _parse_float(raw_val), unit, _UNIT_SCALE_BYTES
                    )

    by_kernel: dict[str, KernelProfile] = {}
    total = KernelProfile(name="TOTAL")

    for (_lid, kname), rec in by_launch.items():
        # CUDA-core FP64 (1 DFMA = 2 FLOPs) + Tensor-Core FP64 (DMMA ops are already FLOPs).
        cuda_flops = rec["dadd"] + rec["dmul"] + 2.0 * rec["dfma"]
        tensor_flops = rec["tensor_fp64"]
        flops = cuda_flops + tensor_flops
        kp = by_kernel.setdefault(kname, KernelProfile(name=kname))
        kp.launches += 1
        kp.fp64_flops += flops
        kp.tensor_fp64_flops += tensor_flops
        kp.gpu_time_s += rec["time_s"]
        kp.dram_bytes += rec["dram_b"]

        total.launches += 1
        total.fp64_flops += flops
        total.tensor_fp64_flops += tensor_flops
        total.gpu_time_s += rec["time_s"]
        total.dram_bytes += rec["dram_b"]

    kernels = sorted(by_kernel.values(), key=lambda k: k.gpu_time_s, reverse=True)
    return total, kernels


def format_report(
    csv_path: Path, total: KernelProfile, kernels: list[KernelProfile], top_k: int = 10
) -> str:
    """Formats a human-readable TFlop/s and HBM bandwidth summary table."""
    lines = [
        f"=== Nsight Compute Hardware Counter Report: {csv_path.name} ===",
        f"  Captured kernel launches : {total.launches}",
        f"  Total GPU kernel time    : {total.gpu_time_s * 1e3:.3f} ms ({total.gpu_time_s:.4f} s)",
        f"  Total FP64 FLOPs         : {total.fp64_flops / 1e12:.4f} TFLOP ({total.fp64_flops:.3e})",
    ]
    if total.tensor_fp64_flops > 0.0 and total.fp64_flops > 0.0:
        pct_tc = 100.0 * total.tensor_fp64_flops / total.fp64_flops
        cuda_flops = total.fp64_flops - total.tensor_fp64_flops
        lines.append(
            f"    ├─ Tensor Core (DMMA)  : {total.tensor_fp64_flops / 1e12:.4f} TFLOP ({pct_tc:.1f}%)"
        )
        lines.append(
            f"    └─ CUDA Core (FP64)    : {cuda_flops / 1e12:.4f} TFLOP ({100.0 - pct_tc:.1f}%)"
        )
    lines.extend(
        [
            f"  Achieved FP64 Throughput : {total.tflops:.3f} TFlop/s (single GPU)",
            f"  Total DRAM traffic       : {total.dram_bytes / 1e9:.3f} GB",
            f"  Achieved HBM Bandwidth   : {total.hbm_gb_s:.1f} GB/s",
            f"  Arithmetic Intensity     : {total.arithmetic_intensity:.2f} FLOP/byte",
        ]
    )
    if kernels and top_k > 0:
        lines.append("")
        lines.append(f"  Top {min(top_k, len(kernels))} kernels by GPU time:")
        lines.append(
            f"  {'Time(ms)':>10}  {'%Time':>6}  {'TF/s':>7}  {'GB/s':>8}  {'AI':>6}  {'Calls':>5}  Kernel"
        )
        for kp in kernels[:top_k]:
            pct = (
                (100.0 * kp.gpu_time_s / total.gpu_time_s)
                if total.gpu_time_s > 0
                else 0.0
            )
            short_name = kp.name if len(kp.name) <= 68 else kp.name[:65] + "..."
            lines.append(
                f"  {kp.gpu_time_s * 1e3:10.3f}  {pct:5.1f}%  {kp.tflops:7.3f}  "
                f"{kp.hbm_gb_s:8.1f}  {kp.arithmetic_intensity:6.2f}  {kp.launches:5d}  {short_name}"
            )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Parse Nsight Compute (--csv) output for FP64 TFlop/s and HBM GB/s."
    )
    parser.add_argument(
        "csv_files", type=Path, nargs="+", help="ncu --csv output file(s)."
    )
    parser.add_argument(
        "--top-k", type=int, default=10, help="Number of top kernels to show."
    )
    args = parser.parse_args()

    for path in args.csv_files:
        total, kernels = parse_ncu_csv(path)
        print(format_report(path, total, kernels, top_k=args.top_k), flush=True)


if __name__ == "__main__":
    main()
