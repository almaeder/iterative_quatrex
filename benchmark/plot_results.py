# Copyright (c) 2024-2026 ETH Zurich and the authors of the quatrex package.

"""Standalone plotting script for Schwarz / GMRES and direct solver CSV outputs."""

import argparse
import csv
import hashlib
from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def format_bool_flag(name: str, value: bool) -> str:
    """Formats a boolean benchmark option as ``<name>-on`` or ``<name>-off``."""
    return f"{name}-{'on' if value else 'off'}"


def format_sweep_values(values: Sequence[object]) -> str:
    """Formats a sequence of sweep values into a compact filename segment."""
    seen: list[str] = []
    for v in values:
        s = "None" if v is None or str(v).strip() == "" else str(v).strip()
        if s not in seen:
            seen.append(s)
    return "-".join(seen)


def format_obc_tag(
    *,
    low_rank_obc: bool,
    woodbury_obc: bool = False,
    woodbury_cap: bool = False,
    woodbury_rhs_chunk_size: int | str | None = None,
) -> str:
    """Builds an explicit, canonical tag encoding all OBC/Woodbury options."""
    wchunk_str = (
        "None"
        if woodbury_rhs_chunk_size is None or str(woodbury_rhs_chunk_size).strip() == ""
        else str(woodbury_rhs_chunk_size).strip()
    )
    return "_".join(
        [
            format_bool_flag("lrobc", low_rank_obc),
            format_bool_flag("wobc", woodbury_obc),
            format_bool_flag("wcap", woodbury_cap),
            f"wchunk-{wchunk_str}",
        ]
    )


def format_direct_obc_tag(*, low_rank_obc: bool, reanalyze: bool = False) -> str:
    """Builds an explicit, canonical tag for direct-solver OBC/reanalyze options."""
    return "_".join(
        [
            format_bool_flag("lrobc", low_rank_obc),
            format_bool_flag("reanalyze", reanalyze),
        ]
    )


def _fmt_seq_or_val(val: object) -> str:
    if isinstance(val, (list, tuple)):
        return format_sweep_values(val)
    return "None" if val is None or str(val).strip() == "" else str(val).strip()


def format_schwarz_options_tag(
    *,
    backend: str,
    n_ranks: int,
    low_rank_obc: bool,
    woodbury_obc: bool = False,
    woodbury_cap: bool = False,
    woodbury_rhs_chunk_size: int | str | None = None,
    domain_size: float | Sequence[float],
    overlap: float | Sequence[float],
    cap_strength: float | Sequence[float],
    chunk_size: int | str | None | Sequence[int | str | None],
    rtol: float = 1e-6,
    restart: int = 100,
    maxiter: int = 100,
    reanalyze: bool = False,
    is_two_level: bool = False,
    n_modes: int | Sequence[int] | None = None,
    restriction: str | Sequence[str] | None = None,
    two_level_mode: str | Sequence[str] | None = None,
) -> str:
    """Builds a unique, self-describing option tag (including defaults) for Schwarz plots."""
    obc_tag = format_obc_tag(
        low_rank_obc=low_rank_obc,
        woodbury_obc=woodbury_obc,
        woodbury_cap=woodbury_cap,
        woodbury_rhs_chunk_size=woodbury_rhs_chunk_size,
    )
    parts = [
        backend,
        f"r{n_ranks}",
        obc_tag,
        f"dom{_fmt_seq_or_val(domain_size)}",
        f"ov{_fmt_seq_or_val(overlap)}",
        f"cap{_fmt_seq_or_val(cap_strength)}",
    ]
    if is_two_level:
        parts.extend(
            [
                f"m{_fmt_seq_or_val(n_modes)}",
                _fmt_seq_or_val(restriction),
                _fmt_seq_or_val(two_level_mode),
            ]
        )
    parts.extend(
        [
            f"chunk-{_fmt_seq_or_val(chunk_size)}",
            f"rtol{float(rtol):g}",
            f"rst{int(restart)}",
            f"maxit{int(maxiter)}",
            format_bool_flag("reanalyze", reanalyze),
        ]
    )
    return "_".join(parts)


def _derive_schwarz_breakdown_tag(device_rows: list[dict]) -> str:
    """Derives a unique filename suffix from the option values present in ``device_rows``."""
    backends = format_sweep_values([r["backend"] for r in device_rows])
    ranks = format_sweep_values([r["n_ranks"] for r in device_rows])
    obc_tags = format_sweep_values(
        [
            format_obc_tag(
                low_rank_obc=r["low_rank_obc"],
                woodbury_obc=r["woodbury_obc"],
                woodbury_cap=r["woodbury_cap"],
                woodbury_rhs_chunk_size=r["woodbury_rhs_chunk_size"],
            )
            for r in device_rows
        ]
    )
    doms = format_sweep_values([r["domain_size"] for r in device_rows])
    ovs = format_sweep_values([r["overlap"] for r in device_rows])
    caps = format_sweep_values([r["cap_strength"] for r in device_rows])
    chunks = format_sweep_values([r["chunk_size"] for r in device_rows])
    rtols = format_sweep_values([f"{r['rtol']:g}" for r in device_rows])
    restarts = format_sweep_values([r["restart"] for r in device_rows])
    maxiters = format_sweep_values([r["maxiter"] for r in device_rows])
    reanalyzes = format_sweep_values(
        [format_bool_flag("reanalyze", r["reanalyze"]) for r in device_rows]
    )
    parts = [
        backends,
        f"r{ranks}",
        obc_tags,
        f"dom{doms}",
        f"ov{ovs}",
        f"cap{caps}",
    ]
    if any(r["is_two_level"] for r in device_rows):
        modes = format_sweep_values(
            [r["n_modes"] for r in device_rows if r["n_modes"] is not None]
        )
        restrs = format_sweep_values(
            [r["restriction"] for r in device_rows if r["restriction"] is not None]
        )
        tl_modes = format_sweep_values(
            [
                r["two_level_mode"]
                for r in device_rows
                if r["two_level_mode"] is not None
            ]
        )
        parts.extend([f"m{modes}", restrs, tl_modes])
    parts.extend(
        [
            f"chunk-{chunks}",
            f"rtol{rtols}",
            f"rst{restarts}",
            f"maxit{maxiters}",
            reanalyzes,
        ]
    )
    tag = "_".join(parts)
    if len(tag) > 180:
        digest = hashlib.sha1(tag.encode("utf-8")).hexdigest()[:10]
        tag = f"{tag[:165]}_h{digest}"
    return tag


def _derive_direct_breakdown_tag(device_rows: list[dict]) -> str:
    """Derives a unique filename suffix from direct-solver rows for one device."""
    solvers = format_sweep_values([r["solver"] for r in device_rows])
    backends = format_sweep_values([r["backend"] for r in device_rows])
    ranks = format_sweep_values([r["n_ranks"] for r in device_rows])
    lrobcs = format_sweep_values(
        [format_bool_flag("lrobc", r["low_rank_obc"]) for r in device_rows]
    )
    views = format_sweep_values([r["matrix_view"] for r in device_rows])
    reanalyzes = format_sweep_values(
        [format_bool_flag("reanalyze", r["reanalyze"]) for r in device_rows]
    )
    tag = "_".join(
        [solvers, backends, f"r{ranks}", lrobcs, f"view-{views}", reanalyzes]
    )
    if len(tag) > 180:
        digest = hashlib.sha1(tag.encode("utf-8")).hexdigest()[:10]
        tag = f"{tag[:165]}_h{digest}"
    return tag


def _parse_chunk_iters(raw: str) -> list[int]:
    if not raw.strip():
        return []
    return [int(x) for x in raw.split(";") if x.strip()]


def _parse_schwarz_row(raw: dict[str, str]) -> dict:
    has_split_pre = "t_analyze" in raw and "t_factorize" in raw
    sample = int(raw["sample"]) if raw.get("sample", "").strip() else 0
    if has_split_pre:
        t_analyze = float(raw["t_analyze"])
        t_factorize = float(raw["t_factorize"])
        t_pre = (
            float(raw["t_pre"])
            if raw.get("t_pre", "").strip()
            else (t_analyze + t_factorize)
        )
        reanalyzed = (
            raw["reanalyzed"].strip().lower() == "true"
            if raw.get("reanalyzed", "").strip()
            else (t_analyze > 0.0)
        )
    else:
        t_pre = float(raw["t_pre"])
        t_analyze = 0.0
        t_factorize = t_pre
        reanalyzed = True

    is_two_level = "two_level_mode" in raw and bool(raw["two_level_mode"].strip())
    return {
        "device": raw["device"],
        "backend": raw["backend"],
        "n_ranks": int(raw["n_ranks"]),
        "low_rank_obc": raw["low_rank_obc"].strip().lower() == "true",
        "matrix_dtype": raw["matrix_dtype"],
        "precond_dtype": raw["precond_dtype"],
        "energy": float(raw["energy"]),
        "sample": sample,
        "reanalyzed": reanalyzed,
        "has_split_pre": has_split_pre,
        "is_two_level": is_two_level,
        "domain_size": float(raw["domain_size"]),
        "overlap": float(raw["overlap"]),
        "partitions": raw["partitions"],
        "n_domains": int(raw["n_domains"]),
        "cap_strength": float(raw["cap_strength"]),
        "n_modes": int(raw["n_modes"]) if raw.get("n_modes", "").strip() else None,
        "n_coarse": int(raw["n_coarse"]) if raw.get("n_coarse", "").strip() else None,
        "restriction": raw.get("restriction", "").strip() or None,
        "two_level_mode": raw.get("two_level_mode", "").strip() or None,
        "chunk_size": raw["chunk_size"],
        "rhs_cols": int(raw["rhs_cols"]),
        "converged": raw["converged"].strip().lower() == "true",
        "chunk_iters": _parse_chunk_iters(raw["chunk_iters"]),
        "max_iters": int(raw["max_iters"]),
        "total_matvecs": int(raw["total_matvecs"]),
        "max_rel_res": float(raw["max_rel_res"]),
        "t_spectrum": (
            float(raw["t_spectrum"]) if raw.get("t_spectrum", "").strip() else 0.0
        ),
        "t_basis": float(raw["t_basis"]) if raw.get("t_basis", "").strip() else 0.0,
        "t_assemble": float(raw["t_assemble"]),
        "t_analyze": t_analyze,
        "t_factorize": t_factorize,
        "t_pre": t_pre,
        "t_solve": float(raw["t_solve"]),
        "woodbury_obc": raw.get("woodbury_obc", "").strip().lower() == "true",
        "woodbury_cap": raw.get("woodbury_cap", "").strip().lower() == "true",
        "woodbury_rhs_chunk_size": (
            raw.get("woodbury_rhs_chunk_size", "").strip() or "None"
        ),
        "rtol": float(raw["rtol"]) if raw.get("rtol", "").strip() else 1e-6,
        "restart": int(raw["restart"]) if raw.get("restart", "").strip() else 100,
        "maxiter": int(raw["maxiter"]) if raw.get("maxiter", "").strip() else 100,
        "reanalyze": raw.get("reanalyze", "").strip().lower() == "true",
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
        "reanalyze": raw.get("reanalyze", "").strip().lower() == "true",
    }


def load_all_rows(csv_paths: list[Path]) -> tuple[list[dict], list[dict]]:
    """Loads Schwarz and direct-solver rows from one or more CSV files."""
    schwarz_rows: list[dict] = []
    direct_rows: list[dict] = []
    for path in csv_paths:
        with open(path, "r", newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            fieldnames = set(reader.fieldnames or [])
            if "solver" in fieldnames and "t_factorize" in fieldnames:
                for raw in reader:
                    direct_rows.append(_parse_direct_row(raw))
            elif "cap_strength" in fieldnames:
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

    by_energy: dict[float, list[dict]] = defaultdict(list)
    for r in group_rows:
        by_energy[r["energy"]].append(r)

    valid_energies = sorted(by_energy.keys())
    iters_per_chunk = [by_energy[e][0]["chunk_iters"] for e in valid_energies]
    residuals = [max(r["max_rel_res"] for r in by_energy[e]) for e in valid_energies]
    rhs_cols = [by_energy[e][0]["rhs_cols"] for e in valid_energies]

    fig, axes = plt.subplots(3, 1, sharex=True, figsize=(8.5, 7.5))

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
    axes[1].set_ylabel("Max relative residual")
    axes[1].set_yscale("log")
    axes[1].grid()

    axes[2].plot(valid_energies, rhs_cols, marker="d", color="C3")
    axes[2].set_xlabel("Energy (eV)")
    axes[2].set_ylabel("RHS columns")
    axes[2].set_ylim(bottom=0)
    axes[2].grid()

    fig.suptitle(title)
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=300)
    plt.close(fig)


def _aggregate_by_energy(
    rows: list[dict],
) -> tuple[list[float], dict[float, list[dict]]]:
    """Groups rows by energy and returns sorted energies with their sample lists."""
    by_energy: dict[float, list[dict]] = defaultdict(list)
    for r in rows:
        by_energy[r["energy"]].append(r)
    return sorted(by_energy.keys()), by_energy


def _plot_series_with_samples(
    ax: plt.Axes,
    energies: list[float],
    samples_by_energy: list[list[float]],
    *,
    color: str,
    marker: str,
    label: str,
    filled_mask: list[bool] | None = None,
) -> None:
    """Plots mean values vs. energy, plus min-max band and scatter when multi-sample."""
    means = [float(np.mean(vals)) for vals in samples_by_energy]
    mins = [float(np.min(vals)) for vals in samples_by_energy]
    maxs = [float(np.max(vals)) for vals in samples_by_energy]
    has_multi = any(len(vals) > 1 for vals in samples_by_energy)

    if filled_mask is None:
        ax.plot(energies, means, marker=marker, color=color, label=label, zorder=3)
    else:
        ax.plot(energies, means, linestyle="--", color=color, alpha=0.55, zorder=2)
        filled_e = [e for e, flag in zip(energies, filled_mask) if flag]
        filled_v = [m for m, flag in zip(means, filled_mask) if flag]
        hollow_e = [e for e, flag in zip(energies, filled_mask) if not flag]
        hollow_v = [m for m, flag in zip(means, filled_mask) if not flag]
        if filled_e:
            ax.scatter(
                filled_e,
                filled_v,
                color=color,
                marker=marker,
                label=f"{label} (analyzed)",
                zorder=4,
            )
        if hollow_e:
            ax.scatter(
                hollow_e,
                hollow_v,
                facecolors="none",
                edgecolors=color,
                marker=marker,
                label=f"{label} (reused)",
                zorder=4,
            )

    if has_multi:
        ax.fill_between(energies, mins, maxs, color=color, alpha=0.18, zorder=1)
        for e, vals in zip(energies, samples_by_energy):
            if len(vals) > 1:
                ax.scatter(
                    [e] * len(vals),
                    vals,
                    color=color,
                    s=14,
                    alpha=0.45,
                    zorder=2,
                )


def plot_timing_comparison(
    rows_by_cap: dict[float, list[dict]],
    *,
    title: str,
    output_path: Path,
) -> None:
    """Plots Schwarz phase wall times vs. energy across CAP strengths."""
    if not rows_by_cap:
        return

    has_split = any(
        r["has_split_pre"] for cap_rows in rows_by_cap.values() for r in cap_rows
    )

    rhs_series: list[tuple[float, list[float], list[int]]] = []
    for cap, cap_rows in sorted(rows_by_cap.items()):
        energies, by_energy = _aggregate_by_energy(cap_rows)
        rhs_cols = [by_energy[e][0]["rhs_cols"] for e in energies]
        rhs_series.append((cap, energies, rhs_cols))

    rhs_varies_by_cap = len({(tuple(es), tuple(rc)) for _, es, rc in rhs_series}) > 1

    if has_split:
        fig, axes = plt.subplots(4, 1, sharex=True, figsize=(8.5, 9.5))
        for idx, (cap, cap_rows) in enumerate(sorted(rows_by_cap.items())):
            color = f"C{idx % 10}"
            energies, by_energy = _aggregate_by_energy(cap_rows)
            an_samples = [[r["t_analyze"] for r in by_energy[e]] for e in energies]
            fac_samples = [[r["t_factorize"] for r in by_energy[e]] for e in energies]
            sol_samples = [[r["t_solve"] for r in by_energy[e]] for e in energies]
            reanalyzed_mask = [
                any(r["reanalyzed"] for r in by_energy[e]) for e in energies
            ]
            lbl = f"cap={cap} eV"

            _plot_series_with_samples(
                axes[0],
                energies,
                an_samples,
                color=color,
                marker="o",
                label=lbl,
                filled_mask=reanalyzed_mask,
            )
            _plot_series_with_samples(
                axes[1],
                energies,
                fac_samples,
                color=color,
                marker="s",
                label=lbl,
            )
            _plot_series_with_samples(
                axes[2],
                energies,
                sol_samples,
                color=color,
                marker="^",
                label=lbl,
            )

        axes[0].set_ylabel("Analyze time (s)")
        axes[0].set_ylim(bottom=0)
        axes[0].grid()
        axes[0].legend()

        axes[1].set_ylabel("Factorize time (s)")
        axes[1].set_ylim(bottom=0)
        axes[1].grid()
        axes[1].legend()

        axes[2].set_ylabel("GMRES solve time (s)")
        axes[2].set_ylim(bottom=0)
        axes[2].grid()
        axes[2].legend()

        rhs_ax = axes[3]
    else:
        fig, axes = plt.subplots(3, 1, sharex=True, figsize=(8.5, 7.5))
        for idx, (cap, cap_rows) in enumerate(sorted(rows_by_cap.items())):
            color = f"C{idx % 10}"
            energies, by_energy = _aggregate_by_energy(cap_rows)
            pre_samples = [[r["t_pre"] for r in by_energy[e]] for e in energies]
            sol_samples = [[r["t_solve"] for r in by_energy[e]] for e in energies]
            lbl = f"cap={cap} eV"
            _plot_series_with_samples(
                axes[0], energies, pre_samples, color=color, marker="o", label=lbl
            )
            _plot_series_with_samples(
                axes[1], energies, sol_samples, color=color, marker="o", label=lbl
            )

        axes[0].set_ylabel("Preprocess time (s)")
        axes[0].set_ylim(bottom=0)
        axes[0].grid()
        axes[0].legend()

        axes[1].set_ylabel("GMRES solve time (s)")
        axes[1].set_ylim(bottom=0)
        axes[1].grid()
        axes[1].legend()

        rhs_ax = axes[2]

    if rhs_varies_by_cap:
        for idx, (cap, energies, rhs_cols) in enumerate(rhs_series):
            rhs_ax.plot(
                energies,
                rhs_cols,
                marker="d",
                color=f"C{idx % 10}",
                label=f"cap={cap} eV",
            )
        rhs_ax.legend()
    else:
        _, energies, rhs_cols = rhs_series[0]
        rhs_ax.plot(energies, rhs_cols, marker="d", color="C3")

    rhs_ax.set_xlabel("Energy (eV)")
    rhs_ax.set_ylabel("RHS columns")
    rhs_ax.set_ylim(bottom=0)
    rhs_ax.grid()

    fig.suptitle(title)
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=300)
    plt.close(fig)


def plot_schwarz_phase_breakdown(
    groups_by_label: dict[str, list[dict]],
    *,
    title: str,
    output_path: Path,
) -> None:
    """Plots stacked bar charts of total and per-energy Schwarz phase times."""
    if not groups_by_label:
        return

    labels = sorted(groups_by_label.keys())
    x = np.arange(len(labels))

    tot_an = np.zeros(len(labels), dtype=float)
    tot_fac = np.zeros(len(labels), dtype=float)
    tot_sol = np.zeros(len(labels), dtype=float)
    mean_an = np.zeros(len(labels), dtype=float)
    mean_fac = np.zeros(len(labels), dtype=float)
    mean_sol = np.zeros(len(labels), dtype=float)

    for idx, label in enumerate(labels):
        energies, by_energy = _aggregate_by_energy(groups_by_label[label])
        e_an = [
            float(np.mean([r["t_analyze"] for r in by_energy[e]])) for e in energies
        ]
        e_fac = [
            float(np.mean([r["t_factorize"] for r in by_energy[e]])) for e in energies
        ]
        e_sol = [float(np.mean([r["t_solve"] for r in by_energy[e]])) for e in energies]
        analyzed_an = [
            float(np.mean([r["t_analyze"] for r in by_energy[e] if r["reanalyzed"]]))
            for e in energies
            if any(r["reanalyzed"] for r in by_energy[e])
        ]

        tot_an[idx] = float(np.sum(e_an))
        tot_fac[idx] = float(np.sum(e_fac))
        tot_sol[idx] = float(np.sum(e_sol))
        mean_an[idx] = float(np.mean(analyzed_an)) if analyzed_an else 0.0
        mean_fac[idx] = float(np.mean(e_fac)) if e_fac else 0.0
        mean_sol[idx] = float(np.mean(e_sol)) if e_sol else 0.0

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
        ax.bar(x, sol, width=width, bottom=an + fac, label="GMRES Solve", color="C2")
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
    breakdown_tag: str | None = None,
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
    schwarz_by_device: dict[str, dict[str, list[dict]]] = defaultdict(
        lambda: defaultdict(list)
    )

    for r in rows:
        sweep_key = (
            r["device"],
            r["backend"],
            r["n_ranks"],
            r["low_rank_obc"],
            r["woodbury_obc"],
            r["woodbury_cap"],
            r["woodbury_rhs_chunk_size"],
            r["domain_size"],
            r["overlap"],
            r["partitions"],
            r["cap_strength"],
            r["chunk_size"],
            r["rtol"],
            r["restart"],
            r["maxiter"],
            r["reanalyze"],
            r["is_two_level"],
            r["n_modes"],
            r["restriction"],
            r["two_level_mode"],
        )
        sweep_groups[sweep_key].append(r)

        timing_key = (
            r["device"],
            r["backend"],
            r["n_ranks"],
            r["low_rank_obc"],
            r["woodbury_obc"],
            r["woodbury_cap"],
            r["woodbury_rhs_chunk_size"],
            r["domain_size"],
            r["overlap"],
            r["partitions"],
            r["chunk_size"],
            r["rtol"],
            r["restart"],
            r["maxiter"],
            r["reanalyze"],
            r["is_two_level"],
            r["n_modes"],
            r["restriction"],
            r["two_level_mode"],
        )
        timing_groups[timing_key][r["cap_strength"]].append(r)

        if r["has_split_pre"]:
            obc_tag = format_obc_tag(
                low_rank_obc=r["low_rank_obc"],
                woodbury_obc=r["woodbury_obc"],
                woodbury_cap=r["woodbury_cap"],
                woodbury_rhs_chunk_size=r["woodbury_rhs_chunk_size"],
            )
            tl_suffix = (
                f" 2lvl({r['two_level_mode']}/{r['restriction']}, m={r['n_modes']})"
                if r["is_two_level"]
                else ""
            )
            cfg_label = (
                f"{r['backend']} r{r['n_ranks']} {obc_tag}\n"
                f"dom{r['domain_size']} ov{r['overlap']} cap{r['cap_strength']} "
                f"chunk{r['chunk_size']} {format_bool_flag('reanalyze', r['reanalyze'])}"
                f"{tl_suffix}"
            )
            schwarz_by_device[r["device"]][cfg_label].append(r)

    for key, group_rows in sweep_groups.items():
        (
            device,
            backend,
            n_ranks,
            low_rank_obc,
            woodbury_obc,
            woodbury_cap,
            woodbury_rhs_chunk_size,
            domain_size,
            overlap,
            partitions,
            cap_strength,
            chunk_size,
            rtol,
            restart,
            maxiter,
            reanalyze,
            is_two_level,
            n_modes,
            restriction,
            two_level_mode,
        ) = key
        obc_tag = format_obc_tag(
            low_rank_obc=low_rank_obc,
            woodbury_obc=woodbury_obc,
            woodbury_cap=woodbury_cap,
            woodbury_rhs_chunk_size=woodbury_rhs_chunk_size,
        )
        opt_tag = format_schwarz_options_tag(
            backend=backend,
            n_ranks=n_ranks,
            low_rank_obc=low_rank_obc,
            woodbury_obc=woodbury_obc,
            woodbury_cap=woodbury_cap,
            woodbury_rhs_chunk_size=woodbury_rhs_chunk_size,
            domain_size=domain_size,
            overlap=overlap,
            cap_strength=cap_strength,
            chunk_size=chunk_size,
            rtol=rtol,
            restart=restart,
            maxiter=maxiter,
            reanalyze=reanalyze,
            is_two_level=is_two_level,
            n_modes=n_modes,
            restriction=restriction,
            two_level_mode=two_level_mode,
        )
        prefix = "two_level_iters" if is_two_level else "schwarz_iters"
        out_path = _device_dir(device) / f"{prefix}_{opt_tag}.png"
        if is_two_level:
            title = (
                f"{device} ({backend}, {n_ranks}r, {obc_tag}): "
                f"splits={partitions}, ov={overlap} Å, cap={cap_strength} eV, "
                f"m={n_modes}, {restriction}/{two_level_mode}, chunk={chunk_size}, "
                f"{format_bool_flag('reanalyze', reanalyze)}"
            )
        else:
            title = (
                f"{device} ({backend}, {n_ranks}r, {obc_tag}): "
                f"splits={partitions}, ov={overlap} Å, cap={cap_strength} eV, "
                f"chunk={chunk_size}, {format_bool_flag('reanalyze', reanalyze)}"
            )
        plot_iteration_sweep(
            group_rows,
            title=title,
            output_path=out_path,
        )
        written.append(out_path)

    for key, rows_by_cap in timing_groups.items():
        (
            device,
            backend,
            n_ranks,
            low_rank_obc,
            woodbury_obc,
            woodbury_cap,
            woodbury_rhs_chunk_size,
            domain_size,
            overlap,
            partitions,
            chunk_size,
            rtol,
            restart,
            maxiter,
            reanalyze,
            is_two_level,
            n_modes,
            restriction,
            two_level_mode,
        ) = key
        obc_tag = format_obc_tag(
            low_rank_obc=low_rank_obc,
            woodbury_obc=woodbury_obc,
            woodbury_cap=woodbury_cap,
            woodbury_rhs_chunk_size=woodbury_rhs_chunk_size,
        )
        opt_tag = format_schwarz_options_tag(
            backend=backend,
            n_ranks=n_ranks,
            low_rank_obc=low_rank_obc,
            woodbury_obc=woodbury_obc,
            woodbury_cap=woodbury_cap,
            woodbury_rhs_chunk_size=woodbury_rhs_chunk_size,
            domain_size=domain_size,
            overlap=overlap,
            cap_strength=sorted(rows_by_cap.keys()),
            chunk_size=chunk_size,
            rtol=rtol,
            restart=restart,
            maxiter=maxiter,
            reanalyze=reanalyze,
            is_two_level=is_two_level,
            n_modes=n_modes,
            restriction=restriction,
            two_level_mode=two_level_mode,
        )
        prefix = "two_level_timing" if is_two_level else "schwarz_timing"
        out_path = _device_dir(device) / f"{prefix}_{opt_tag}.png"
        if is_two_level:
            title = (
                f"{device} ({backend}, {n_ranks}r, {obc_tag}): "
                f"splits={partitions}, ov={overlap} Å, "
                f"m={n_modes}, {restriction}/{two_level_mode}, chunk={chunk_size}, "
                f"{format_bool_flag('reanalyze', reanalyze)}"
            )
        else:
            title = (
                f"{device} ({backend}, {n_ranks}r, {obc_tag}): "
                f"splits={partitions}, ov={overlap} Å, chunk={chunk_size}, "
                f"{format_bool_flag('reanalyze', reanalyze)}"
            )
        plot_timing_comparison(
            rows_by_cap,
            title=title,
            output_path=out_path,
        )
        written.append(out_path)

    for device, groups_by_label in schwarz_by_device.items():
        device_rows = [r for grp in groups_by_label.values() for r in grp]
        b_tag = (
            breakdown_tag
            if breakdown_tag is not None
            else _derive_schwarz_breakdown_tag(device_rows)
        )
        out_path = _device_dir(device) / f"schwarz_breakdown_{device}_{b_tag}.png"
        plot_schwarz_phase_breakdown(
            groups_by_label,
            title=f"{device} — Schwarz Phase Breakdown",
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
            r["reanalyze"],
        )
        direct_groups[d_key].append(r)
        obc_tag = format_direct_obc_tag(
            low_rank_obc=r["low_rank_obc"], reanalyze=r["reanalyze"]
        )
        cfg_label = (
            f"{r['solver']} ({r['backend']}, r{r['n_ranks']}, "
            f"{obc_tag}, view-{r['matrix_view']})"
        )
        direct_by_device[r["device"]][cfg_label].append(r)

    for d_key, group_rows in direct_groups.items():
        device, solver, backend, n_ranks, low_rank_obc, matrix_view, reanalyze = d_key
        obc_tag = format_direct_obc_tag(low_rank_obc=low_rank_obc, reanalyze=reanalyze)
        out_path = _device_dir(device) / (
            f"direct_phases_{solver}_{backend}_r{n_ranks}"
            f"_{obc_tag}_view-{matrix_view}.png"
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
        device_rows = [r for grp in groups_by_label.values() for r in grp]
        b_tag = (
            breakdown_tag
            if breakdown_tag is not None
            else _derive_direct_breakdown_tag(device_rows)
        )
        out_path = _device_dir(device) / f"direct_breakdown_{device}_{b_tag}.png"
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
