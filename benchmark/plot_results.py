# Copyright (c) 2024-2026 ETH Zurich and the authors of the quatrex package.

"""Standalone plotting script for Schwarz / GMRES and direct solver CSV outputs."""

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


def _parse_schwarz_row(raw: dict[str, str]) -> dict:
    return {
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


def _parse_direct_row(raw: dict[str, str]) -> dict:
    return {
        "device": raw["device"],
        "backend": raw["backend"],
        "solver": raw["solver"],
        "n_ranks": int(raw["n_ranks"]),
        "low_rank_obc": raw["low_rank_obc"].strip().lower() == "true",
        "matrix_dtype": raw["matrix_dtype"],
        "matrix_property": raw["matrix_property"],
        "matrix_view": raw["matrix_view"],
        "reanalyzed": raw["reanalyzed"].strip().lower() == "true",
        "energy": float(raw["energy"]),
        "n_orbitals": int(raw["n_orbitals"]),
        "nnz_local": int(raw["nnz_local"]),
        "rhs_cols": int(raw["rhs_cols"]),
        "t_assemble": float(raw["t_assemble"]),
        "t_analyze": float(raw["t_analyze"]),
        "t_factorize": float(raw["t_factorize"]),
        "t_solve": float(raw["t_solve"]),
        "t_total": float(raw["t_total"]),
        "max_rel_res": float(raw["max_rel_res"]),
    }


def load_all_rows(csv_paths: list[Path]) -> tuple[list[dict], list[dict]]:
    """Loads Schwarz and direct-solver rows from one or more CSV files."""
    schwarz_rows: list[dict] = []
    direct_rows: list[dict] = []
    for path in csv_paths:
        with open(path, "r", newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            fieldnames = set(reader.fieldnames or [])
            if "t_factorize" in fieldnames:
                for raw in reader:
                    direct_rows.append(_parse_direct_row(raw))
            elif "t_pre" in fieldnames:
                for raw in reader:
                    schwarz_rows.append(_parse_schwarz_row(raw))
    return schwarz_rows, direct_rows


def load_rows(csv_paths: list[Path]) -> list[dict]:
    """Loads and parses Schwarz benchmark rows from one or more CSV files."""
    schwarz_rows, _ = load_all_rows(csv_paths)
    return schwarz_rows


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


def plot_direct_phases(
    group_rows: list[dict],
    *,
    title: str,
    output_path: Path,
) -> None:
    """Plots direct-solver analysis, factorize, solve times and RHS count vs. energy."""
    if not group_rows:
        return

    group_rows = sorted(group_rows, key=lambda r: r["energy"])
    energies = [r["energy"] for r in group_rows]
    t_analyze = [r["t_analyze"] for r in group_rows]
    t_factorize = [r["t_factorize"] for r in group_rows]
    t_solve = [r["t_solve"] for r in group_rows]
    rhs_cols = [r["rhs_cols"] for r in group_rows]
    reanalyzed = [r["reanalyzed"] for r in group_rows]

    fig, axes = plt.subplots(4, 1, sharex=True, figsize=(8.5, 9.5))

    axes[0].plot(energies, t_analyze, linestyle="--", color="C0", alpha=0.5)
    an_e = [e for e, flag in zip(energies, reanalyzed) if flag]
    an_t = [t for t, flag in zip(t_analyze, reanalyzed) if flag]
    re_e = [e for e, flag in zip(energies, reanalyzed) if not flag]
    re_t = [t for t, flag in zip(t_analyze, reanalyzed) if not flag]
    if an_e:
        axes[0].scatter(an_e, an_t, color="C0", marker="o", label="analyzed", zorder=3)
    if re_e:
        axes[0].scatter(
            re_e,
            re_t,
            facecolors="none",
            edgecolors="C0",
            marker="o",
            label="reused (0 s)",
            zorder=3,
        )
    axes[0].set_ylabel("Analyze time (s)")
    axes[0].set_ylim(bottom=0)
    axes[0].grid()
    if an_e or re_e:
        axes[0].legend()

    axes[1].plot(energies, t_factorize, marker="s", color="C1")
    axes[1].set_ylabel("Factorize time (s)")
    axes[1].set_ylim(bottom=0)
    axes[1].grid()

    axes[2].plot(energies, t_solve, marker="^", color="C2")
    axes[2].set_ylabel("Solve time (s)")
    axes[2].set_ylim(bottom=0)
    axes[2].grid()

    axes[3].plot(energies, rhs_cols, marker="d", color="C3")
    axes[3].set_xlabel("Energy (eV)")
    axes[3].set_ylabel("RHS columns")
    axes[3].set_ylim(bottom=0)
    axes[3].grid()

    fig.suptitle(title)
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=300)
    plt.close(fig)


def plot_direct_phase_breakdown(
    groups_by_label: dict[str, list[dict]],
    *,
    title: str,
    output_path: Path,
) -> None:
    """Plots stacked bar charts of total and per-energy direct-solver phase times."""
    if not groups_by_label:
        return

    labels = sorted(groups_by_label.keys())
    x = np.arange(len(labels))

    tot_an = np.array(
        [sum(r["t_analyze"] for r in groups_by_label[k]) for k in labels], dtype=float
    )
    tot_fac = np.array(
        [sum(r["t_factorize"] for r in groups_by_label[k]) for k in labels], dtype=float
    )
    tot_sol = np.array(
        [sum(r["t_solve"] for r in groups_by_label[k]) for k in labels], dtype=float
    )

    mean_an = np.array(
        [
            float(
                np.mean(
                    [r["t_analyze"] for r in groups_by_label[k] if r["reanalyzed"]]
                    or [0.0]
                )
            )
            for k in labels
        ],
        dtype=float,
    )
    mean_fac = np.array(
        [
            float(np.mean([r["t_factorize"] for r in groups_by_label[k]]))
            for k in labels
        ],
        dtype=float,
    )
    mean_sol = np.array(
        [float(np.mean([r["t_solve"] for r in groups_by_label[k]])) for k in labels],
        dtype=float,
    )

    width = min(0.6, 0.8 / max(1, len(labels) / 3))
    fig, axes = plt.subplots(1, 2, figsize=(max(9.0, 2.2 * len(labels) + 4.0), 5.0))

    for ax, (an, fac, sol), subtitle in (
        (axes[0], (tot_an, tot_fac, tot_sol), "Total across energies"),
        (
            axes[1],
            (mean_an, mean_fac, mean_sol),
            "Mean per phase (analyzed / energy)",
        ),
    ):
        ax.bar(x, an, width=width, label="Analyze", color="C0")
        ax.bar(x, fac, width=width, bottom=an, label="Factorize", color="C1")
        ax.bar(x, sol, width=width, bottom=an + fac, label="Solve", color="C2")
        totals = an + fac + sol
        for xi, tot in zip(x, totals):
            ax.text(
                xi,
                tot,
                f"{tot:.3f}s",
                ha="center",
                va="bottom",
                fontsize=8,
            )
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=20, ha="right")
        ax.set_ylabel("Wall time (s)")
        ax.set_title(subtitle)
        ax.set_ylim(bottom=0, top=max(float(np.max(totals)) * 1.15, 1e-6))
        ax.grid(axis="y")
        ax.legend()

    fig.suptitle(title)
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=300)
    plt.close(fig)


def generate_plots(
    csv_paths: list[Path],
    out_dir: Path | None = None,
    *,
    device_filter: str | None = None,
    include_device_subdir: bool = True,
) -> list[Path]:
    """Generates plots from Schwarz and/or direct-solver benchmark CSV files."""
    rows, direct_rows = load_all_rows(csv_paths)
    if device_filter is not None:
        rows = [r for r in rows if r["device"] == device_filter]
        direct_rows = [r for r in direct_rows if r["device"] == device_filter]

    if not rows and not direct_rows:
        print("No rows found in provided CSV files.", flush=True)
        return []

    base_out = out_dir if out_dir is not None else csv_paths[0].parent / "plots"
    written: list[Path] = []

    def _device_dir(device: str) -> Path:
        if not include_device_subdir:
            return base_out
        if out_dir is None and base_out.parent.name == device:
            return base_out
        return base_out / device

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
        out_path = _device_dir(device) / (
            f"schwarz_iters_{backend}_r{n_ranks}_{obc_tag}"
            f"_dom{domain_size}_ov{overlap}_cap{cap_strength}_chunk{chunk_size}.png"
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
        out_path = _device_dir(device) / (
            f"schwarz_timing_{backend}_r{n_ranks}_{obc_tag}"
            f"_dom{domain_size}_ov{overlap}_chunk{chunk_size}.png"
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

    direct_groups: dict[tuple, list[dict]] = defaultdict(list)
    direct_by_device: dict[str, dict[str, list[dict]]] = defaultdict(
        lambda: defaultdict(list)
    )
    for r in direct_rows:
        d_key = (
            r["device"],
            r["solver"],
            r["backend"],
            r["n_ranks"],
            r["low_rank_obc"],
            r["matrix_view"],
        )
        direct_groups[d_key].append(r)
        obc_tag = "lowrank" if r["low_rank_obc"] else "fullobc"
        cfg_label = (
            f"{r['solver']} ({r['backend']}, r{r['n_ranks']}, "
            f"{obc_tag}, {r['matrix_view']})"
        )
        direct_by_device[r["device"]][cfg_label].append(r)

    for d_key, group_rows in direct_groups.items():
        device, solver, backend, n_ranks, low_rank_obc, matrix_view = d_key
        obc_tag = "lowrank" if low_rank_obc else "fullobc"
        out_path = _device_dir(device) / (
            f"direct_phases_{solver}_{backend}_r{n_ranks}"
            f"_{obc_tag}_{matrix_view}.png"
        )
        plot_direct_phases(
            group_rows,
            title=(
                f"{device} — {solver} ({backend}, {n_ranks}r, "
                f"{obc_tag}, view={matrix_view})"
            ),
            output_path=out_path,
        )
        written.append(out_path)

    for device, groups_by_label in direct_by_device.items():
        out_path = _device_dir(device) / f"direct_breakdown_{device}.png"
        plot_direct_phase_breakdown(
            groups_by_label,
            title=f"{device} — Direct Solver Phase Breakdown",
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
