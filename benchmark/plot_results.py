# Copyright (c) 2024-2026 ETH Zurich and the authors of the quatrex package.

"""Standalone plotting script for Schwarz / GMRES benchmark CSV outputs."""

import argparse
import csv
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def _parse_chunk_iters(raw: str) -> list[int]:
    if not raw.strip():
        return []
    return [int(x) for x in raw.split(";") if x.strip()]


def load_rows(csv_paths: list[Path]) -> list[dict]:
    """Loads and parses benchmark rows from one or more CSV files."""
    rows: list[dict] = []
    for path in csv_paths:
        with open(path, "r", newline="", encoding="utf-8") as f:
            for raw in csv.DictReader(f):
                rows.append(
                    {
                        "device": raw["device"],
                        "backend": raw["backend"],
                        "n_ranks": int(raw["n_ranks"]),
                        "low_rank_obc": raw["low_rank_obc"].strip().lower() == "true",
                        "matrix_dtype": raw["matrix_dtype"],
                        "precond_dtype": raw["precond_dtype"],
                        "energy": float(raw["energy"]),
                        "domain_size": float(raw["domain_size"]),
                        "overlap": float(raw["overlap"]),
                        "partitions": raw["partitions"],
                        "n_domains": int(raw["n_domains"]),
                        "cap_strength": float(raw["cap_strength"]),
                        "chunk_size": raw["chunk_size"],
                        "rhs_cols": int(raw["rhs_cols"]),
                        "converged": raw["converged"].strip().lower() == "true",
                        "chunk_iters": _parse_chunk_iters(raw["chunk_iters"]),
                        "max_iters": int(raw["max_iters"]),
                        "total_matvecs": int(raw["total_matvecs"]),
                        "max_rel_res": float(raw["max_rel_res"]),
                        "t_assemble": float(raw["t_assemble"]),
                        "t_pre": float(raw["t_pre"]),
                        "t_solve": float(raw["t_solve"]),
                    }
                )
    return rows


def plot_iteration_sweep(
    group_rows: list[dict],
    *,
    title: str,
    output_path: Path,
) -> None:
    """Plots per-chunk GMRES iterations (boxplot + scatter) and max relative residuals."""
    if not group_rows:
        return

    group_rows = sorted(group_rows, key=lambda r: r["energy"])
    valid_energies = [r["energy"] for r in group_rows]
    iters_per_chunk = [r["chunk_iters"] for r in group_rows]
    residuals = [r["max_rel_res"] for r in group_rows]

    fig, axes = plt.subplots(2, 1, sharex=True)

    if len(valid_energies) > 1:
        diffs = np.diff(sorted(set(valid_energies)))
        e_spacing = float(np.min(diffs)) if diffs.size > 0 else 0.05
        box_width = 0.35 * e_spacing
    else:
        box_width = 0.02

    multi_positions = [
        e for e, ci in zip(valid_energies, iters_per_chunk) if len(ci) > 1
    ]
    multi_data = [ci for ci in iters_per_chunk if len(ci) > 1]
    if multi_data:
        axes[0].boxplot(
            multi_data,
            positions=multi_positions,
            widths=box_width,
            manage_ticks=False,
            showfliers=False,
            zorder=2,
        )

    medians = [float(np.median(ci)) if ci else 0.0 for ci in iters_per_chunk]
    axes[0].plot(valid_energies, medians, linestyle="--", alpha=0.5, zorder=1)
    for e, ci in zip(valid_energies, iters_per_chunk):
        axes[0].scatter([e] * len(ci), ci, color="C0", alpha=0.85, zorder=3)

    axes[0].set_ylabel("GMRES iterations / chunk")
    axes[0].set_ylim(bottom=0)
    axes[0].grid()

    axes[1].plot(valid_energies, residuals, marker="o")
    axes[1].set_xlabel("Energy (eV)")
    axes[1].set_ylabel("Max relative residual")
    axes[1].set_yscale("log")
    axes[1].grid()

    fig.suptitle(title)
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=300)
    plt.close(fig)


def plot_timing_comparison(
    rows_by_cap: dict[float, list[dict]],
    *,
    title: str,
    output_path: Path,
) -> None:
    """Plots preprocess and GMRES solve wall times vs. energy across CAP strengths."""
    if not rows_by_cap:
        return

    fig, axes = plt.subplots(2, 1, sharex=True)
    for cap, cap_rows in sorted(rows_by_cap.items()):
        cap_rows = sorted(cap_rows, key=lambda r: r["energy"])
        energies = [r["energy"] for r in cap_rows]
        t_pre = [r["t_pre"] for r in cap_rows]
        t_solve = [r["t_solve"] for r in cap_rows]
        axes[0].plot(energies, t_pre, marker="o", label=f"cap={cap} eV")
        axes[1].plot(energies, t_solve, marker="o", label=f"cap={cap} eV")

    axes[0].set_ylabel("Preprocess time (s)")
    axes[0].grid()
    axes[0].legend()

    axes[1].set_xlabel("Energy (eV)")
    axes[1].set_ylabel("GMRES solve time (s)")
    axes[1].grid()
    axes[1].legend()

    fig.suptitle(title)
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=300)
    plt.close(fig)


def generate_plots(csv_paths: list[Path], out_dir: Path | None = None) -> list[Path]:
    """Generates iteration/residual and timing plots from benchmark CSV files."""
    rows = load_rows(csv_paths)
    if not rows:
        print("No rows found in provided CSV files.", flush=True)
        return []

    base_out = out_dir if out_dir is not None else csv_paths[0].parent / "plots"
    written: list[Path] = []

    sweep_groups: dict[tuple, list[dict]] = defaultdict(list)
    timing_groups: dict[tuple, dict[float, list[dict]]] = defaultdict(
        lambda: defaultdict(list)
    )

    for r in rows:
        sweep_key = (
            r["device"],
            r["backend"],
            r["n_ranks"],
            r["low_rank_obc"],
            r["domain_size"],
            r["overlap"],
            r["partitions"],
            r["cap_strength"],
            r["chunk_size"],
        )
        sweep_groups[sweep_key].append(r)

        timing_key = (
            r["device"],
            r["backend"],
            r["n_ranks"],
            r["low_rank_obc"],
            r["domain_size"],
            r["overlap"],
            r["partitions"],
            r["chunk_size"],
        )
        timing_groups[timing_key][r["cap_strength"]].append(r)

    for key, group_rows in sweep_groups.items():
        (
            device,
            backend,
            n_ranks,
            low_rank_obc,
            domain_size,
            overlap,
            partitions,
            cap_strength,
            chunk_size,
        ) = key
        obc_tag = "lowrank" if low_rank_obc else "fullobc"
        out_path = (
            base_out
            / device
            / (
                f"schwarz_iters_{backend}_r{n_ranks}_{obc_tag}"
                f"_dom{domain_size}_ov{overlap}_cap{cap_strength}_chunk{chunk_size}.png"
            )
        )
        plot_iteration_sweep(
            group_rows,
            title=(
                f"{device} ({backend}, {n_ranks}r, {obc_tag}): "
                f"splits={partitions}, ov={overlap} Å, cap={cap_strength} eV, "
                f"chunk={chunk_size}"
            ),
            output_path=out_path,
        )
        written.append(out_path)

    for key, rows_by_cap in timing_groups.items():
        (
            device,
            backend,
            n_ranks,
            low_rank_obc,
            domain_size,
            overlap,
            partitions,
            chunk_size,
        ) = key
        obc_tag = "lowrank" if low_rank_obc else "fullobc"
        out_path = (
            base_out
            / device
            / (
                f"schwarz_timing_{backend}_r{n_ranks}_{obc_tag}"
                f"_dom{domain_size}_ov{overlap}_chunk{chunk_size}.png"
            )
        )
        plot_timing_comparison(
            rows_by_cap,
            title=(
                f"{device} ({backend}, {n_ranks}r, {obc_tag}): "
                f"splits={partitions}, ov={overlap} Å, chunk={chunk_size}"
            ),
            output_path=out_path,
        )
        written.append(out_path)

    return written


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Plot Schwarz + Block GMRES benchmark results from CSV files."
    )
    parser.add_argument(
        "csv_files",
        type=Path,
        nargs="+",
        help="One or more benchmark CSV files.",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="Output directory for generated PNGs (defaults to <csv_dir>/plots).",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    paths = generate_plots(args.csv_files, out_dir=args.out_dir)
    print(f"Wrote {len(paths)} plot(s):", flush=True)
    for p in paths:
        print(f"  {p}", flush=True)
