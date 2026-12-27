# Copyright (c) 2024-2026 ETH Zurich and the authors of the quatrex package.

"""Standalone plotting script for Schwarz / GMRES and direct solver CSV outputs."""

import argparse
import csv
import hashlib
import textwrap
from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def _format_schwarz_settings(
    *,
    backend: str,
    n_ranks: int,
    low_rank_obc: bool,
    woodbury_obc: bool = False,
    woodbury_cap: bool = False,
    woodbury_rhs_chunk_size: int | str | None = None,
    domain_size: str | float | None = None,
    partitions: str | None = None,
    overlap: float | None = None,
    cap_strength: float | Sequence[float] | None = None,
    chunk_size: int | str | None = None,
    rtol: float = 1e-6,
    restart: int = 100,
    maxiter: int = 100,
    reanalyze: bool = False,
    split_contacts: bool = False,
    split_reflected: bool = False,
    is_two_level: bool = False,
    n_modes: int | None = None,
    restriction: str | None = None,
    two_level_mode: str | None = None,
) -> list[tuple[str, str]]:
    """Builds structured ``(key, value)`` metadata pairs for a Schwarz plot header."""
    if woodbury_obc:
        obc_mode = "full (Woodbury)"
    elif low_rank_obc:
        obc_mode = "low-rank"
    else:
        obc_mode = "full (dense)"

    wb_parts = [
        f"OBC={'on' if woodbury_obc else 'off'}",
        f"CAP={'on' if woodbury_cap else 'off'}",
    ]
    if woodbury_rhs_chunk_size not in (None, "", "None"):
        wb_parts.append(f"wchunk={woodbury_rhs_chunk_size}")

    rhs_split = (
        "contacts + reflected"
        if split_reflected
        else ("contacts" if split_contacts else "none")
    )

    items: list[tuple[str, str]] = [
        ("Backend", f"{backend} ({n_ranks} rank{'s' if n_ranks != 1 else ''})"),
        ("OBC", obc_mode),
        ("Woodbury", ", ".join(wb_parts)),
    ]
    if partitions is not None:
        if domain_size is not None and str(domain_size).strip() not in ("", "None"):
            dom_val = (
                f"{domain_size:g}"
                if isinstance(domain_size, (int, float))
                else str(domain_size).strip()
            )
            dom_str = f" (dom={dom_val} Å)"
        else:
            dom_str = ""
        items.append(("Splits", f"{partitions}{dom_str}"))
    if overlap is not None:
        items.append(("Overlap", f"{overlap:g} Å"))
    if cap_strength is not None:
        if isinstance(cap_strength, (list, tuple)):
            cap_str = ", ".join(f"{c:g}" for c in cap_strength) + " eV"
        else:
            cap_str = f"{cap_strength:g} eV"
        items.append(("CAP", cap_str))
    if is_two_level:
        items.append(("Two-level", f"m={n_modes}, {restriction}/{two_level_mode}"))
    items.extend(
        [
            ("Chunk", str(chunk_size)),
            ("RHS split", rhs_split),
            (
                "GMRES",
                f"rtol={float(rtol):g}, rst={int(restart)}, maxit={int(maxiter)}",
            ),
            ("Reanalyze", "on" if reanalyze else "off"),
        ]
    )
    return items


def _format_direct_settings(
    *,
    solver: str,
    backend: str,
    n_ranks: int,
    low_rank_obc: bool,
    matrix_view: str,
    reanalyze: bool,
) -> list[tuple[str, str]]:
    """Builds structured ``(key, value)`` metadata pairs for a direct-solver plot header."""
    return [
        ("Solver", solver),
        ("Backend", f"{backend} ({n_ranks} rank{'s' if n_ranks != 1 else ''})"),
        ("OBC", "low-rank" if low_rank_obc else "full"),
        ("Matrix view", matrix_view),
        ("Reanalyze", "on" if reanalyze else "off"),
    ]


def _wrap_settings_lines(
    settings: Sequence[tuple[str, str]],
    max_chars: int,
) -> list[str]:
    """Packs ``(key, value)`` pairs into balanced lines of at most ``max_chars`` chars."""
    sep = "  |  "
    tokens = [f"{k}: {v}" for k, v in settings]
    lines: list[str] = []
    cur = ""
    for tok in tokens:
        if not cur:
            cur = tok
        elif len(cur) + len(sep) + len(tok) <= max_chars:
            cur = f"{cur}{sep}{tok}"
        else:
            lines.append(cur)
            cur = tok
    if cur:
        lines.append(cur)
    return lines


def _finalize_figure(
    fig: plt.Figure,
    output_path: Path,
    *,
    title: str,
    settings: Sequence[tuple[str, str]] | None = None,
) -> None:
    """Applies a non-clipping title + optional settings box, lays out, and saves."""
    fig_w, fig_h = fig.get_size_inches()
    max_title_chars = max(45, int(fig_w * 9.5))
    title_lines = textwrap.wrap(title, width=max_title_chars) or [title]
    wrapped_title = "\n".join(title_lines)

    header_lines: list[str] = []
    if settings:
        max_box_chars = max(55, int(fig_w * 11.5))
        header_lines = _wrap_settings_lines(settings, max_chars=max_box_chars)

    title_h = 0.28 * len(title_lines) + 0.10
    box_h = (0.19 * len(header_lines) + 0.20) if header_lines else 0.0
    extra_h = title_h + box_h + 0.08
    new_h = fig_h + extra_h
    fig.set_size_inches(fig_w, new_h, forward=True)

    title_y = 1.0 - (0.08 / new_h)
    fig.text(
        0.5,
        title_y,
        wrapped_title,
        ha="center",
        va="top",
        fontsize=11.5,
        fontweight="bold",
    )

    if header_lines:
        box_y = 1.0 - ((title_h + 0.06) / new_h)
        fig.text(
            0.5,
            box_y,
            "\n".join(header_lines),
            ha="center",
            va="top",
            fontsize=8.2,
            family="DejaVu Sans",
            color="#222222",
            linespacing=1.35,
            bbox={
                "boxstyle": "round,pad=0.4",
                "facecolor": "#f4f6f8",
                "edgecolor": "#cbd2d9",
                "linewidth": 0.8,
            },
        )

    top_rect = max(0.5, 1.0 - (extra_h / new_h))
    fig.tight_layout(rect=(0.0, 0.0, 1.0, top_rect))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=300, bbox_inches="tight", pad_inches=0.12)
    plt.close(fig)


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
    domain_size: str | float | Sequence[str | float] | None = None,
    partitions: str | Sequence[str] | None = None,
    overlap: float | Sequence[float],
    cap_strength: float | Sequence[float],
    chunk_size: int | str | None | Sequence[int | str | None],
    rtol: float = 1e-6,
    restart: int = 100,
    maxiter: int = 100,
    reanalyze: bool = False,
    split_contacts: bool = False,
    split_reflected: bool = False,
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
    ]
    if partitions is not None:
        part_seg = _fmt_seq_or_val(partitions)
        if part_seg and part_seg != "None":
            parts.append(f"p{part_seg}")
    if domain_size is not None:
        dom_seg = _fmt_seq_or_val(domain_size)
        if dom_seg and dom_seg != "None":
            parts.append(f"dom{dom_seg}")
    parts.extend(
        [
            f"ov{_fmt_seq_or_val(overlap)}",
            f"cap{_fmt_seq_or_val(cap_strength)}",
        ]
    )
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
    if split_contacts:
        parts.append("splitc-on")
    if split_reflected:
        parts.append("splitr-on")
    tag = "_".join(parts)
    if len(tag) > 180:
        digest = hashlib.sha1(tag.encode("utf-8")).hexdigest()[:10]
        tag = f"{tag[:165]}_h{digest}"
    return tag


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
    part_vals = format_sweep_values([r["partitions"] for r in device_rows])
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
    ]
    if part_vals and part_vals != "None":
        parts.append(f"p{part_vals}")
    if doms and doms != "None":
        parts.append(f"dom{doms}")
    parts.extend(
        [
            f"ov{ovs}",
            f"cap{caps}",
        ]
    )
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
    if any(r.get("split_contacts", False) for r in device_rows):
        split_c = format_sweep_values(
            [
                format_bool_flag("splitc", r.get("split_contacts", False))
                for r in device_rows
            ]
        )
        parts.append(split_c)
    if any(r.get("split_reflected", False) for r in device_rows):
        split_r = format_sweep_values(
            [
                format_bool_flag("splitr", r.get("split_reflected", False))
                for r in device_rows
            ]
        )
        parts.append(split_r)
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


def _opt_float(raw: dict[str, str], key: str, default: float = float("nan")) -> float:
    val = raw.get(key, "").strip()
    return float(val) if val else default


def _opt_int(raw: dict[str, str], key: str, default: int = 0) -> int:
    val = raw.get(key, "").strip()
    return int(val) if val else default


def _opt_bool(raw: dict[str, str], key: str, default: bool = False) -> bool:
    val = raw.get(key, "").strip().lower()
    if not val:
        return default
    return val == "true"


def _fmt_count_short(n: int) -> str:
    if n >= 1_000_000_000:
        return f"{n / 1e9:.2f}B"
    if n >= 1_000_000:
        return f"{n / 1e6:.1f}M"
    if n >= 1_000:
        return f"{n / 1e3:.0f}K"
    return str(n)


def _parse_rank_floats(raw: str) -> list[float]:
    if not raw.strip():
        return []
    return [float(x) for x in raw.split(";") if x.strip()]


def _parse_triplet(raw: str) -> tuple[float, float, float] | None:
    vals = _parse_rank_floats(raw)
    if len(vals) != 3 or any(np.isnan(v) for v in vals):
        return None
    return (vals[0], vals[1], vals[2])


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
        "domain_size": raw.get("domain_size", "").strip() or "None",
        "overlap": float(raw["overlap"]),
        "partitions": raw["partitions"].strip(),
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
        "t_woodbury": _opt_float(raw, "t_woodbury", default=0.0),
        "woodbury_obc": raw.get("woodbury_obc", "").strip().lower() == "true",
        "woodbury_cap": raw.get("woodbury_cap", "").strip().lower() == "true",
        "woodbury_rhs_chunk_size": (
            raw.get("woodbury_rhs_chunk_size", "").strip() or "None"
        ),
        "rtol": float(raw["rtol"]) if raw.get("rtol", "").strip() else 1e-6,
        "restart": int(raw["restart"]) if raw.get("restart", "").strip() else 100,
        "maxiter": int(raw["maxiter"]) if raw.get("maxiter", "").strip() else 100,
        "reanalyze": raw.get("reanalyze", "").strip().lower() == "true",
        "split_contacts": _opt_bool(raw, "split_contacts", False),
        "split_reflected": _opt_bool(raw, "split_reflected", False),
        "solver_dtype": raw.get("solver_dtype", "").strip(),
        "solver_property": raw.get("solver_property", "").strip(),
        "solver_view": raw.get("solver_view", "").strip(),
        "solver_is_complex": _opt_bool(raw, "solver_is_complex", False),
        "n_local_domains_max": _opt_int(raw, "n_local_domains_max", 0),
        "sub_nnz_global": _opt_int(raw, "sub_nnz_global", 0),
        "lu_nnz_global": _opt_int(raw, "lu_nnz_global", 0),
        "fill_in_ratio": _opt_float(raw, "fill_in_ratio"),
        "woodbury_rank_sum": _opt_int(raw, "woodbury_rank_sum", 0),
        "mem_baseline_outside_gib": _opt_float(raw, "mem_baseline_outside_gib"),
        "mem_static_system_gib": _opt_float(raw, "mem_static_system_gib"),
        "mem_static_partition_gib": _opt_float(raw, "mem_static_partition_gib"),
        "mem_assembled_a_gib": _opt_float(raw, "mem_assembled_a_gib"),
        "mem_assembled_rhs_gib": _opt_float(raw, "mem_assembled_rhs_gib"),
        "mem_analyze_peak_gib": _opt_float(raw, "mem_analyze_peak_gib"),
        "mem_after_analyze_gib": _opt_float(raw, "mem_after_analyze_gib"),
        "mem_factor_peak_gib": _opt_float(raw, "mem_factor_peak_gib"),
        "mem_after_factor_gib": _opt_float(raw, "mem_after_factor_gib"),
        "mem_submatrices_gib": _opt_float(raw, "mem_submatrices_gib"),
        "mem_cudss_live_gib": _opt_float(raw, "mem_cudss_live_gib"),
        "mem_cudss_perm_est_gib": _opt_float(raw, "mem_cudss_perm_est_gib"),
        "mem_woodbury_gib": _opt_float(raw, "mem_woodbury_gib"),
        "mem_gmres_peak_gib": _opt_float(raw, "mem_gmres_peak_gib"),
        "mem_gmres_v_basis_alloc_gib": _opt_float(raw, "mem_gmres_v_basis_alloc_gib"),
        "mem_gmres_v_basis_used_gib": _opt_float(raw, "mem_gmres_v_basis_used_gib"),
        "mem_gmres_subspace_gib": _opt_float(raw, "mem_gmres_subspace_gib"),
        "mem_gmres_subspace_sum_gib": _opt_float(raw, "mem_gmres_subspace_sum_gib"),
        "mem_peak_pool_max_gib": _opt_float(raw, "mem_peak_pool_max_gib"),
        "mem_peak_pool_sum_gib": _opt_float(raw, "mem_peak_pool_sum_gib"),
        "mem_peak_device_max_gib": _opt_float(raw, "mem_peak_device_max_gib"),
        "mem_peak_device_sum_gib": _opt_float(raw, "mem_peak_device_sum_gib"),
        "mem_peak_pool_per_rank_gib": _parse_rank_floats(
            raw.get("mem_peak_pool_per_rank_gib", "")
        ),
        "mem_peak_device_per_rank_gib": _parse_rank_floats(
            raw.get("mem_peak_device_per_rank_gib", "")
        ),
        "mem_after_factor_per_rank_gib": _parse_rank_floats(
            raw.get("mem_after_factor_per_rank_gib", "")
        ),
        "has_memory": not np.isnan(_opt_float(raw, "mem_peak_pool_max_gib")),
        "t_fac_redistribute": _parse_triplet(raw.get("t_fac_redistribute", "")),
        "t_fac_extract": _parse_triplet(raw.get("t_fac_extract", "")),
        "t_fac_cudss": _parse_triplet(raw.get("t_fac_cudss", "")),
        "t_fac_woodbury_w": _parse_triplet(raw.get("t_fac_woodbury_w", "")),
        "t_fac_woodbury_lu": _parse_triplet(raw.get("t_fac_woodbury_lu", "")),
        "t_fac_other": _parse_triplet(raw.get("t_fac_other", "")),
        "t_fac_total_stats": _parse_triplet(raw.get("t_fac_total_stats", "")),
        "has_factorize_breakdown": _parse_triplet(raw.get("t_fac_cudss", ""))
        is not None,
        "t_sol_cudss": _parse_triplet(raw.get("t_sol_cudss", "")),
        "t_sol_woodbury": _parse_triplet(raw.get("t_sol_woodbury", "")),
        "t_sol_comm": _parse_triplet(raw.get("t_sol_comm", "")),
        "t_sol_matvec": _parse_triplet(raw.get("t_sol_matvec", "")),
        "t_sol_ortho": _parse_triplet(raw.get("t_sol_ortho", "")),
        "t_sol_lstsq": _parse_triplet(raw.get("t_sol_lstsq", "")),
        "t_sol_reconstruct": _parse_triplet(raw.get("t_sol_reconstruct", "")),
        "t_sol_other": _parse_triplet(raw.get("t_sol_other", "")),
        "has_solve_breakdown": _parse_triplet(raw.get("t_sol_cudss", "")) is not None,
        "flops_factorize": _opt_float(raw, "flops_factorize"),
        "flops_factorize_cudss": _opt_float(raw, "flops_factorize_cudss"),
        "flops_solve": _opt_float(raw, "flops_solve"),
        "tflops_factorize": _opt_float(raw, "tflops_factorize"),
        "tflops_factorize_cudss": _opt_float(raw, "tflops_factorize_cudss"),
        "tflops_solve": _opt_float(raw, "tflops_solve"),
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
        "t_woodbury": _opt_float(raw, "t_woodbury", default=0.0),
        "t_total": float(raw["t_total"]),
        "max_rel_res": float(raw["max_rel_res"]),
        "reanalyze": raw.get("reanalyze", "").strip().lower() == "true",
        "matrix_is_complex": _opt_bool(
            raw, "matrix_is_complex", "complex" in raw.get("matrix_dtype", "")
        ),
        "nnz_global": _opt_int(raw, "nnz_global", 0),
        "lu_nnz_global": _opt_int(raw, "lu_nnz_global", 0),
        "fill_in_ratio": _opt_float(raw, "fill_in_ratio"),
        "mem_baseline_outside_gib": _opt_float(raw, "mem_baseline_outside_gib"),
        "mem_static_system_gib": _opt_float(raw, "mem_static_system_gib"),
        "mem_assembled_a_gib": _opt_float(raw, "mem_assembled_a_gib"),
        "mem_assembled_rhs_gib": _opt_float(raw, "mem_assembled_rhs_gib"),
        "mem_analyze_peak_gib": _opt_float(raw, "mem_analyze_peak_gib"),
        "mem_after_analyze_gib": _opt_float(raw, "mem_after_analyze_gib"),
        "mem_factor_peak_gib": _opt_float(raw, "mem_factor_peak_gib"),
        "mem_after_factor_gib": _opt_float(raw, "mem_after_factor_gib"),
        "mem_cudss_live_gib": _opt_float(raw, "mem_cudss_live_gib"),
        "mem_cudss_perm_est_gib": _opt_float(raw, "mem_cudss_perm_est_gib"),
        "mem_cudss_peak_est_gib": _opt_float(raw, "mem_cudss_peak_est_gib"),
        "mem_solve_peak_gib": _opt_float(raw, "mem_solve_peak_gib"),
        "mem_peak_pool_max_gib": _opt_float(raw, "mem_peak_pool_max_gib"),
        "mem_peak_pool_sum_gib": _opt_float(raw, "mem_peak_pool_sum_gib"),
        "mem_peak_device_max_gib": _opt_float(raw, "mem_peak_device_max_gib"),
        "mem_peak_device_sum_gib": _opt_float(raw, "mem_peak_device_sum_gib"),
        "mem_peak_pool_per_rank_gib": _parse_rank_floats(
            raw.get("mem_peak_pool_per_rank_gib", "")
        ),
        "mem_peak_device_per_rank_gib": _parse_rank_floats(
            raw.get("mem_peak_device_per_rank_gib", "")
        ),
        "mem_after_factor_per_rank_gib": _parse_rank_floats(
            raw.get("mem_after_factor_per_rank_gib", "")
        ),
        "has_memory": not np.isnan(_opt_float(raw, "mem_peak_pool_max_gib")),
        "flops_factorize": _opt_float(raw, "flops_factorize"),
        "flops_solve": _opt_float(raw, "flops_solve"),
        "tflops_factorize": _opt_float(raw, "tflops_factorize"),
        "tflops_solve": _opt_float(raw, "tflops_solve"),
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
    settings: Sequence[tuple[str, str]] | None = None,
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

    _finalize_figure(fig, output_path, title=title, settings=settings)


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
    settings: Sequence[tuple[str, str]] | None = None,
) -> None:
    """Plots Schwarz phase wall times vs. energy across CAP strengths."""
    if not rows_by_cap:
        return

    has_split = any(
        r["has_split_pre"] for cap_rows in rows_by_cap.values() for r in cap_rows
    )
    has_woodbury = any(
        r["low_rank_obc"] or r.get("t_woodbury", 0.0) > 0.0
        for cap_rows in rows_by_cap.values()
        for r in cap_rows
    )

    rhs_series: list[tuple[float, list[float], list[int]]] = []
    for cap, cap_rows in sorted(rows_by_cap.items()):
        energies, by_energy = _aggregate_by_energy(cap_rows)
        rhs_cols = [by_energy[e][0]["rhs_cols"] for e in energies]
        rhs_series.append((cap, energies, rhs_cols))

    rhs_varies_by_cap = len({(tuple(es), tuple(rc)) for _, es, rc in rhs_series}) > 1

    if has_split:
        n_rows = 5 if has_woodbury else 4
        fig, axes = plt.subplots(
            n_rows, 1, sharex=True, figsize=(8.5, 11.5 if has_woodbury else 9.5)
        )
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
            if has_woodbury:
                wb_samples = [
                    [r.get("t_woodbury", 0.0) for r in by_energy[e]] for e in energies
                ]
                _plot_series_with_samples(
                    axes[3],
                    energies,
                    wb_samples,
                    color=color,
                    marker="v",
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

        if has_woodbury:
            axes[3].set_ylabel("Woodbury time (s)")
            axes[3].set_ylim(bottom=0)
            axes[3].grid()
            axes[3].legend()
            rhs_ax = axes[4]
        else:
            rhs_ax = axes[3]
    else:
        n_rows = 4 if has_woodbury else 3
        fig, axes = plt.subplots(
            n_rows, 1, sharex=True, figsize=(8.5, 9.5 if has_woodbury else 7.5)
        )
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
            if has_woodbury:
                wb_samples = [
                    [r.get("t_woodbury", 0.0) for r in by_energy[e]] for e in energies
                ]
                _plot_series_with_samples(
                    axes[2], energies, wb_samples, color=color, marker="v", label=lbl
                )

        axes[0].set_ylabel("Preprocess time (s)")
        axes[0].set_ylim(bottom=0)
        axes[0].grid()
        axes[0].legend()

        axes[1].set_ylabel("GMRES solve time (s)")
        axes[1].set_ylim(bottom=0)
        axes[1].grid()
        axes[1].legend()

        if has_woodbury:
            axes[2].set_ylabel("Woodbury time (s)")
            axes[2].set_ylim(bottom=0)
            axes[2].grid()
            axes[2].legend()
            rhs_ax = axes[3]
        else:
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

    _finalize_figure(fig, output_path, title=title, settings=settings)


_FAC_SEGMENTS: list[tuple[str, str, str]] = [
    ("t_fac_redistribute", "Redistribute matrix", "#17becf"),
    ("t_fac_extract", "Extract submatrices", "#bcbd22"),
    ("t_fac_cudss", "Subdomain factorize", "#ff7f0e"),
    ("t_fac_woodbury_w", "Woodbury W = A0⁻¹U", "#9467bd"),
    ("t_fac_woodbury_lu", "Woodbury K dense LU", "#e377c2"),
    ("t_fac_other", "Other / Overhead", "#7f7f7f"),
]

_SOL_SEGMENTS: list[tuple[str, str, str]] = [
    ("t_sol_cudss", "Subdomain solve", "#2ca02c"),
    ("t_sol_woodbury", "Woodbury correction", "#9467bd"),
    ("t_sol_comm", "Schwarz comm (gather/scatter)", "#17becf"),
    ("t_sol_matvec", "System MatVec (A x)", "#1f77b4"),
    ("t_sol_ortho", "Orthogonalization (CGS2+TSQR)", "#ff7f0e"),
    ("t_sol_lstsq", "Least Squares / QR", "#d62728"),
    ("t_sol_reconstruct", "Reconstruct (V y)", "#bcbd22"),
    ("t_sol_other", "Other / Overhead", "#7f7f7f"),
]


def _mean_triplet_for_rows(rows: list[dict], key: str) -> tuple[float, float, float]:
    trips = [r[key] for r in rows if r.get(key) is not None]
    if not trips:
        return (0.0, 0.0, 0.0)
    arr = np.asarray(trips, dtype=float)
    return (
        float(np.mean(arr[:, 0])),
        float(np.mean(arr[:, 1])),
        float(np.mean(arr[:, 2])),
    )


def _fmt_tflops_note(flops: float, time_s: float, n_ranks: int) -> str:
    if np.isnan(flops) or flops <= 0.0 or time_s <= 0.0:
        return ""
    tf = flops / (time_s * 1e12)
    if n_ranks > 1:
        return f"\n{tf:.2f} TF/s\n({tf / n_ranks:.2f}/GPU)"
    return f"\n{tf:.2f} TF/s"


def _draw_critical_path_stacked_bars(
    ax: plt.Axes,
    *,
    group_labels: list[str],
    segment_defs: list[tuple[str, str, str]],
    values_by_group: list[dict[str, tuple[float, float, float]]],
    multi_rank: bool,
    mean_marker_mode: str = "none",
    mean_marker_label: str | None = None,
    max_annotations: list[str] | None = None,
    rotate_xticks: float = 0.0,
) -> None:
    """Draws single-bar-per-group critical-path stacked bars with optional mean-rank markers.

    Each bar displays the critical-path (bottleneck, ``max``) rank breakdown so
    that stacked segments sum cleanly to the wall-clock phase time without
    mixing inter-rank idle wait into communication segments. When
    ``multi_rank`` is True, a horizontal dashed marker overlays either the
    mean-rank total (``mean_marker_mode="total"``) or the mean-rank value of
    the first segment (``mean_marker_mode="first_segment"``) to highlight load
    imbalance.
    """
    n_groups = len(group_labels)
    x_centers = np.arange(n_groups, dtype=float)
    bar_w = 0.42 if n_groups == 1 else min(0.55, 0.8 / max(1, n_groups / 3))

    active_segs = [
        (key, lbl, col)
        for key, lbl, col in segment_defs
        if any(vals.get(key, (0.0, 0.0, 0.0))[2] > 1e-9 for vals in values_by_group)
    ]

    bottom = np.zeros(n_groups, dtype=float)
    for key, seg_label, color in active_segs:
        heights = np.array(
            [vals.get(key, (0.0, 0.0, 0.0))[2] for vals in values_by_group],
            dtype=float,
        )
        ax.bar(
            x_centers,
            heights,
            width=bar_w,
            bottom=bottom,
            label=seg_label,
            color=color,
            edgecolor="none",
        )
        bottom = bottom + heights

    max_height = float(np.max(bottom)) if bottom.size > 0 else 0.0

    # Overlay mean-rank dashed marker to visualize load imbalance cleanly.
    if multi_rank and mean_marker_mode in ("total", "first_segment") and segment_defs:
        first_key = segment_defs[0][0]
        mean_vals = np.zeros(n_groups, dtype=float)
        for g_idx, vals in enumerate(values_by_group):
            if mean_marker_mode == "total":
                mean_vals[g_idx] = sum(
                    vals.get(k, (0.0, 0.0, 0.0))[1] for k, _, _ in segment_defs
                )
            else:
                mean_vals[g_idx] = vals.get(first_key, (0.0, 0.0, 0.0))[1]

        half_w = bar_w * 0.52
        labeled_marker = False
        for g_idx in range(n_groups):
            ym = float(mean_vals[g_idx])
            if ym <= 1e-9:
                continue
            xi = float(x_centers[g_idx])
            ax.plot(
                [xi - half_w, xi + half_w],
                [ym, ym],
                color="white",
                linestyle="-",
                linewidth=2.8,
                alpha=0.85,
                zorder=4,
            )
            ax.plot(
                [xi - half_w, xi + half_w],
                [ym, ym],
                color="#111111",
                linestyle="--",
                linewidth=1.5,
                label=mean_marker_label if not labeled_marker else None,
                zorder=5,
            )
            labeled_marker = True

    for g_idx in range(n_groups):
        tot_max = float(bottom[g_idx])
        extra = (
            max_annotations[g_idx]
            if max_annotations is not None and g_idx < len(max_annotations)
            else ""
        )
        ax.text(
            x_centers[g_idx],
            tot_max,
            f"{tot_max:.2f}s{extra}",
            ha="center",
            va="bottom",
            fontsize=7.6 if n_groups > 3 else 8.2,
            fontweight="bold" if n_groups == 1 else "normal",
        )

    ax.set_xticks(x_centers)
    ax.set_xticklabels(
        group_labels,
        rotation=rotate_xticks,
        ha="right" if rotate_xticks > 0 else "center",
        fontsize=8.5 if n_groups <= 6 else 8.0,
    )
    if n_groups == 1:
        ax.set_xlim(-0.55, 0.55)
    else:
        ax.set_xlim(-0.6, n_groups - 0.4)

    ax.set_ylabel("Wall time (s)")
    top_mult = 1.32 if (max_annotations and any(max_annotations)) else 1.18
    ax.set_ylim(bottom=0, top=max(max_height * top_mult, 1e-6))
    ax.grid(axis="y")


def plot_schwarz_phase_breakdown(
    groups_by_label: dict[str, list[dict]],
    *,
    title: str,
    output_path: Path,
    settings: Sequence[tuple[str, str]] | None = None,
) -> None:
    """Plots unified multi-row stacked bar charts (overall, factorize, GMRES solve)."""
    if not groups_by_label:
        return

    labels = sorted(groups_by_label.keys())
    single_config = len(labels) == 1
    all_rows = [r for grp in groups_by_label.values() for r in grp]
    has_fac_bd = any(r.get("has_factorize_breakdown", False) for r in all_rows)
    has_sol_bd = any(r.get("has_solve_breakdown", False) for r in all_rows)
    multi_rank = any(r["n_ranks"] > 1 for r in all_rows)

    if settings is None and single_config and all_rows:
        r0 = all_rows[0]
        settings = _format_schwarz_settings(
            backend=r0["backend"],
            n_ranks=r0["n_ranks"],
            low_rank_obc=r0["low_rank_obc"],
            woodbury_obc=r0["woodbury_obc"],
            woodbury_cap=r0["woodbury_cap"],
            woodbury_rhs_chunk_size=r0["woodbury_rhs_chunk_size"],
            domain_size=r0["domain_size"],
            partitions=r0["partitions"],
            overlap=r0["overlap"],
            cap_strength=r0["cap_strength"],
            chunk_size=r0["chunk_size"],
            rtol=r0["rtol"],
            restart=r0["restart"],
            maxiter=r0["maxiter"],
            reanalyze=r0["reanalyze"],
            split_contacts=r0["split_contacts"],
            split_reflected=r0["split_reflected"],
            is_two_level=r0["is_two_level"],
            n_modes=r0["n_modes"],
            restriction=r0["restriction"],
            two_level_mode=r0["two_level_mode"],
        )

    n_rows = 1 + int(has_fac_bd) + int(has_sol_bd)
    if single_config:
        energies_single, by_energy_single = _aggregate_by_energy(
            groups_by_label[labels[0]]
        )
        n_e = len(energies_single)
        fig_w = max(11.0, 4.0 + 1.65 * n_e)
        width_ratios = [1.0, max(1.6, 0.55 * n_e)]
    else:
        energies_single, by_energy_single = [], {}
        fig_w = max(11.5, 2.4 * len(labels) + 5.0)
        width_ratios = [1.0, 1.0]

    fig, axes_grid = plt.subplots(
        n_rows,
        2,
        figsize=(fig_w, 4.1 * n_rows),
        gridspec_kw={"width_ratios": width_ratios},
        squeeze=False,
    )

    # ---- Row 0: Overall Phase Breakdown ----
    ax_ov_l, ax_ov_r = axes_grid[0, 0], axes_grid[0, 1]
    if single_config:
        e_an = np.array(
            [
                float(np.mean([r["t_analyze"] for r in by_energy_single[e]]))
                for e in energies_single
            ]
        )
        e_fac = np.array(
            [
                float(np.mean([r["t_factorize"] for r in by_energy_single[e]]))
                for e in energies_single
            ]
        )
        e_sol = np.array(
            [
                float(np.mean([r["t_solve"] for r in by_energy_single[e]]))
                for e in energies_single
            ]
        )
        e_wb = np.array(
            [
                float(np.mean([r.get("t_woodbury", 0.0) for r in by_energy_single[e]]))
                for e in energies_single
            ]
        )
        has_wb = bool(np.any(e_wb > 0.0))

        x0 = np.array([0.0])
        w0 = 0.42
        tot_an, tot_fac, tot_sol, tot_wb = (
            float(np.sum(e_an)),
            float(np.sum(e_fac)),
            float(np.sum(e_sol)),
            float(np.sum(e_wb)),
        )
        ax_ov_l.bar(x0, [tot_an], width=w0, label="Analyze", color="C0")
        ax_ov_l.bar(
            x0, [tot_fac], width=w0, bottom=[tot_an], label="Factorize", color="C1"
        )
        ax_ov_l.bar(
            x0,
            [tot_sol],
            width=w0,
            bottom=[tot_an + tot_fac],
            label="GMRES Solve",
            color="C2",
        )
        if has_wb:
            ax_ov_l.bar(
                x0,
                [tot_wb],
                width=w0,
                bottom=[tot_an + tot_fac + tot_sol],
                label="Woodbury",
                color="C4",
            )
        tot_all = tot_an + tot_fac + tot_sol + tot_wb
        ax_ov_l.text(
            0.0,
            tot_all,
            f"{tot_all:.2f}s",
            ha="center",
            va="bottom",
            fontsize=8.5,
            fontweight="bold",
        )
        ax_ov_l.set_xticks([0.0])
        ax_ov_l.set_xticklabels(["Total"], fontsize=8.5)
        ax_ov_l.set_xlim(-0.55, 0.55)
        ax_ov_l.set_ylabel("Wall time (s)")
        ax_ov_l.set_title("Overall — Total across energies")
        ax_ov_l.set_ylim(bottom=0, top=max(tot_all * 1.18, 1e-6))
        ax_ov_l.grid(axis="y")

        xe = np.arange(len(energies_single), dtype=float)
        we = 0.55
        ax_ov_r.bar(xe, e_an, width=we, label="Analyze", color="C0")
        ax_ov_r.bar(xe, e_fac, width=we, bottom=e_an, label="Factorize", color="C1")
        ax_ov_r.bar(
            xe, e_sol, width=we, bottom=e_an + e_fac, label="GMRES Solve", color="C2"
        )
        if has_wb:
            ax_ov_r.bar(
                xe,
                e_wb,
                width=we,
                bottom=e_an + e_fac + e_sol,
                label="Woodbury",
                color="C4",
            )
        e_tots = e_an + e_fac + e_sol + e_wb
        for xi, tot in zip(xe, e_tots):
            ax_ov_r.text(xi, tot, f"{tot:.2f}s", ha="center", va="bottom", fontsize=8.0)
        ax_ov_r.set_xticks(xe)
        ax_ov_r.set_xticklabels([f"{e:.2f} eV" for e in energies_single], fontsize=8.5)
        ax_ov_r.set_ylabel("Wall time (s)")
        ax_ov_r.set_title("Overall — Per energy")
        ax_ov_r.set_ylim(bottom=0, top=max(float(np.max(e_tots)) * 1.18, 1e-6))
        ax_ov_r.grid(axis="y")
        ax_ov_r.legend(loc="upper left", bbox_to_anchor=(1.02, 1.0), fontsize=8.5)
    else:
        x = np.arange(len(labels))
        tot_an = np.zeros(len(labels), dtype=float)
        tot_fac = np.zeros(len(labels), dtype=float)
        tot_sol = np.zeros(len(labels), dtype=float)
        tot_wb = np.zeros(len(labels), dtype=float)
        mean_an = np.zeros(len(labels), dtype=float)
        mean_fac = np.zeros(len(labels), dtype=float)
        mean_sol = np.zeros(len(labels), dtype=float)
        mean_wb = np.zeros(len(labels), dtype=float)

        for idx, label in enumerate(labels):
            energies, by_energy = _aggregate_by_energy(groups_by_label[label])
            e_an = [
                float(np.mean([r["t_analyze"] for r in by_energy[e]])) for e in energies
            ]
            e_fac = [
                float(np.mean([r["t_factorize"] for r in by_energy[e]]))
                for e in energies
            ]
            e_sol = [
                float(np.mean([r["t_solve"] for r in by_energy[e]])) for e in energies
            ]
            e_wb = [
                float(np.mean([r.get("t_woodbury", 0.0) for r in by_energy[e]]))
                for e in energies
            ]
            analyzed_an = [
                float(
                    np.mean([r["t_analyze"] for r in by_energy[e] if r["reanalyzed"]])
                )
                for e in energies
                if any(r["reanalyzed"] for r in by_energy[e])
            ]
            tot_an[idx] = float(np.sum(e_an))
            tot_fac[idx] = float(np.sum(e_fac))
            tot_sol[idx] = float(np.sum(e_sol))
            tot_wb[idx] = float(np.sum(e_wb))
            mean_an[idx] = float(np.mean(analyzed_an)) if analyzed_an else 0.0
            mean_fac[idx] = float(np.mean(e_fac)) if e_fac else 0.0
            mean_sol[idx] = float(np.mean(e_sol)) if e_sol else 0.0
            mean_wb[idx] = float(np.mean(e_wb)) if e_wb else 0.0

        width = min(0.6, 0.8 / max(1, len(labels) / 3))
        for ax, (an, fac, sol, wb), subtitle in (
            (
                ax_ov_l,
                (tot_an, tot_fac, tot_sol, tot_wb),
                "Overall — Total across energies",
            ),
            (
                ax_ov_r,
                (mean_an, mean_fac, mean_sol, mean_wb),
                "Overall — Mean per phase (analyzed / energy)",
            ),
        ):
            ax.bar(x, an, width=width, label="Analyze", color="C0")
            ax.bar(x, fac, width=width, bottom=an, label="Factorize", color="C1")
            ax.bar(
                x, sol, width=width, bottom=an + fac, label="GMRES Solve", color="C2"
            )
            if np.any(wb > 0.0):
                ax.bar(
                    x,
                    wb,
                    width=width,
                    bottom=an + fac + sol,
                    label="Woodbury",
                    color="C4",
                )
            totals = an + fac + sol + wb
            for xi, tot in zip(x, totals):
                ax.text(xi, tot, f"{tot:.2f}s", ha="center", va="bottom", fontsize=8)
            ax.set_xticks(x)
            ax.set_xticklabels(labels, rotation=18, ha="right", fontsize=7.5)
            ax.set_ylabel("Wall time (s)")
            ax.set_title(subtitle)
            ax.set_ylim(bottom=0, top=max(float(np.max(totals)) * 1.18, 1e-6))
            ax.grid(axis="y")
        ax_ov_r.legend(loc="upper left", bbox_to_anchor=(1.02, 1.0), fontsize=8.5)

    next_row = 1
    crit_hint = " (critical-path rank)" if multi_rank else ""

    # ---- Row 1: Factorization Sub-Phase Breakdown ----
    if has_fac_bd:
        ax_fl, ax_fr = axes_grid[next_row, 0], axes_grid[next_row, 1]
        next_row += 1
        if single_config:
            n_ranks = groups_by_label[labels[0]][0]["n_ranks"]
            per_e_vals: list[dict[str, tuple[float, float, float]]] = []
            per_e_ann: list[str] = []
            tot_dict: dict[str, tuple[float, float, float]] = {
                k: (0.0, 0.0, 0.0) for k, _, _ in _FAC_SEGMENTS
            }
            tot_flops = 0.0
            tot_time = 0.0
            has_any_flops = False

            for e in energies_single:
                erows = by_energy_single[e]
                ed: dict[str, tuple[float, float, float]] = {}
                for k, _, _ in _FAC_SEGMENTS:
                    tr = _mean_triplet_for_rows(erows, k)
                    ed[k] = tr
                    prev = tot_dict[k]
                    tot_dict[k] = (prev[0] + tr[0], prev[1] + tr[1], prev[2] + tr[2])
                per_e_vals.append(ed)
                e_t = float(np.mean([r["t_factorize"] for r in erows]))
                fl_vals = [
                    r["flops_factorize"]
                    for r in erows
                    if not np.isnan(r.get("flops_factorize", float("nan")))
                ]
                e_fl = float(np.mean(fl_vals)) if fl_vals else float("nan")
                if not np.isnan(e_fl):
                    has_any_flops = True
                    tot_flops += e_fl
                tot_time += e_t
                per_e_ann.append(_fmt_tflops_note(e_fl, e_t, n_ranks))

            tot_ann = [
                _fmt_tflops_note(
                    tot_flops if has_any_flops else float("nan"), tot_time, n_ranks
                )
            ]
            _draw_critical_path_stacked_bars(
                ax_fl,
                group_labels=["Total"],
                segment_defs=_FAC_SEGMENTS,
                values_by_group=[tot_dict],
                multi_rank=multi_rank,
                mean_marker_mode="total",
                mean_marker_label="Mean rank total",
                max_annotations=tot_ann,
            )
            ax_fl.set_title("Factorize — Total across energies")

            _draw_critical_path_stacked_bars(
                ax_fr,
                group_labels=[f"{e:.2f} eV" for e in energies_single],
                segment_defs=_FAC_SEGMENTS,
                values_by_group=per_e_vals,
                multi_rank=multi_rank,
                mean_marker_mode="total",
                mean_marker_label="Mean rank total",
                max_annotations=per_e_ann,
            )
            ax_fr.set_title(f"Factorize — Per energy{crit_hint}")
            ax_fr.legend(loc="upper left", bbox_to_anchor=(1.02, 1.0), fontsize=8.0)
        else:
            tot_groups: list[dict[str, tuple[float, float, float]]] = []
            mean_groups: list[dict[str, tuple[float, float, float]]] = []
            tot_anns: list[str] = []
            mean_anns: list[str] = []
            for label in labels:
                energies, by_energy = _aggregate_by_energy(groups_by_label[label])
                n_ranks = groups_by_label[label][0]["n_ranks"]
                td = {k: (0.0, 0.0, 0.0) for k, _, _ in _FAC_SEGMENTS}
                t_sum = 0.0
                fl_sum = 0.0
                has_fl = False
                for e in energies:
                    erows = by_energy[e]
                    for k, _, _ in _FAC_SEGMENTS:
                        tr = _mean_triplet_for_rows(erows, k)
                        prev = td[k]
                        td[k] = (prev[0] + tr[0], prev[1] + tr[1], prev[2] + tr[2])
                    t_sum += float(np.mean([r["t_factorize"] for r in erows]))
                    flv = [
                        r["flops_factorize"]
                        for r in erows
                        if not np.isnan(r.get("flops_factorize", float("nan")))
                    ]
                    if flv:
                        has_fl = True
                        fl_sum += float(np.mean(flv))
                n_e = max(1, len(energies))
                md = {k: (v[0] / n_e, v[1] / n_e, v[2] / n_e) for k, v in td.items()}
                tot_groups.append(td)
                mean_groups.append(md)
                note = _fmt_tflops_note(
                    fl_sum if has_fl else float("nan"), t_sum, n_ranks
                )
                tot_anns.append(note)
                mean_anns.append(note)

            _draw_critical_path_stacked_bars(
                ax_fl,
                group_labels=labels,
                segment_defs=_FAC_SEGMENTS,
                values_by_group=tot_groups,
                multi_rank=multi_rank,
                mean_marker_mode="total",
                mean_marker_label="Mean rank total",
                max_annotations=tot_anns,
                rotate_xticks=18.0,
            )
            ax_fl.set_title(f"Factorize — Total across energies{crit_hint}")
            _draw_critical_path_stacked_bars(
                ax_fr,
                group_labels=labels,
                segment_defs=_FAC_SEGMENTS,
                values_by_group=mean_groups,
                multi_rank=multi_rank,
                mean_marker_mode="total",
                mean_marker_label="Mean rank total",
                max_annotations=mean_anns,
                rotate_xticks=18.0,
            )
            ax_fr.set_title(f"Factorize — Mean per energy{crit_hint}")
            ax_fr.legend(loc="upper left", bbox_to_anchor=(1.02, 1.0), fontsize=8.0)

    # ---- Row 2: GMRES Solve Sub-Phase Breakdown ----
    if has_sol_bd:
        ax_sl, ax_sr = axes_grid[next_row, 0], axes_grid[next_row, 1]
        if single_config:
            n_ranks = groups_by_label[labels[0]][0]["n_ranks"]
            per_e_vals = []
            per_e_ann = []
            tot_dict = {k: (0.0, 0.0, 0.0) for k, _, _ in _SOL_SEGMENTS}
            tot_flops = 0.0
            tot_time = 0.0
            has_any_flops = False

            for e in energies_single:
                erows = by_energy_single[e]
                ed = {}
                for k, _, _ in _SOL_SEGMENTS:
                    tr = _mean_triplet_for_rows(erows, k)
                    ed[k] = tr
                    prev = tot_dict[k]
                    tot_dict[k] = (prev[0] + tr[0], prev[1] + tr[1], prev[2] + tr[2])
                per_e_vals.append(ed)
                e_t = float(np.mean([r["t_solve"] for r in erows]))
                fl_vals = [
                    r["flops_solve"]
                    for r in erows
                    if not np.isnan(r.get("flops_solve", float("nan")))
                ]
                e_fl = float(np.mean(fl_vals)) if fl_vals else float("nan")
                if not np.isnan(e_fl):
                    has_any_flops = True
                    tot_flops += e_fl
                tot_time += e_t
                per_e_ann.append(_fmt_tflops_note(e_fl, e_t, n_ranks))

            tot_ann = [
                _fmt_tflops_note(
                    tot_flops if has_any_flops else float("nan"), tot_time, n_ranks
                )
            ]
            _draw_critical_path_stacked_bars(
                ax_sl,
                group_labels=["Total"],
                segment_defs=_SOL_SEGMENTS,
                values_by_group=[tot_dict],
                multi_rank=multi_rank,
                mean_marker_mode="first_segment",
                mean_marker_label="Mean rank subdomain solve",
                max_annotations=tot_ann,
            )
            ax_sl.set_title("GMRES Solve — Total across energies")

            _draw_critical_path_stacked_bars(
                ax_sr,
                group_labels=[f"{e:.2f} eV" for e in energies_single],
                segment_defs=_SOL_SEGMENTS,
                values_by_group=per_e_vals,
                multi_rank=multi_rank,
                mean_marker_mode="first_segment",
                mean_marker_label="Mean rank subdomain solve",
                max_annotations=per_e_ann,
            )
            ax_sr.set_title(f"GMRES Solve — Per energy{crit_hint}")
            ax_sr.legend(loc="upper left", bbox_to_anchor=(1.02, 1.0), fontsize=8.0)
        else:
            tot_groups = []
            mean_groups = []
            tot_anns = []
            mean_anns = []
            for label in labels:
                energies, by_energy = _aggregate_by_energy(groups_by_label[label])
                n_ranks = groups_by_label[label][0]["n_ranks"]
                td = {k: (0.0, 0.0, 0.0) for k, _, _ in _SOL_SEGMENTS}
                t_sum = 0.0
                fl_sum = 0.0
                has_fl = False
                for e in energies:
                    erows = by_energy[e]
                    for k, _, _ in _SOL_SEGMENTS:
                        tr = _mean_triplet_for_rows(erows, k)
                        prev = td[k]
                        td[k] = (prev[0] + tr[0], prev[1] + tr[1], prev[2] + tr[2])
                    t_sum += float(np.mean([r["t_solve"] for r in erows]))
                    flv = [
                        r["flops_solve"]
                        for r in erows
                        if not np.isnan(r.get("flops_solve", float("nan")))
                    ]
                    if flv:
                        has_fl = True
                        fl_sum += float(np.mean(flv))
                n_e = max(1, len(energies))
                md = {k: (v[0] / n_e, v[1] / n_e, v[2] / n_e) for k, v in td.items()}
                tot_groups.append(td)
                mean_groups.append(md)
                note = _fmt_tflops_note(
                    fl_sum if has_fl else float("nan"), t_sum, n_ranks
                )
                tot_anns.append(note)
                mean_anns.append(note)

            _draw_critical_path_stacked_bars(
                ax_sl,
                group_labels=labels,
                segment_defs=_SOL_SEGMENTS,
                values_by_group=tot_groups,
                multi_rank=multi_rank,
                mean_marker_mode="first_segment",
                mean_marker_label="Mean rank subdomain solve",
                max_annotations=tot_anns,
                rotate_xticks=18.0,
            )
            ax_sl.set_title(f"GMRES Solve — Total across energies{crit_hint}")
            _draw_critical_path_stacked_bars(
                ax_sr,
                group_labels=labels,
                segment_defs=_SOL_SEGMENTS,
                values_by_group=mean_groups,
                multi_rank=multi_rank,
                mean_marker_mode="first_segment",
                mean_marker_label="Mean rank subdomain solve",
                max_annotations=mean_anns,
                rotate_xticks=18.0,
            )
            ax_sr.set_title(f"GMRES Solve — Mean per energy{crit_hint}")
            ax_sr.legend(loc="upper left", bbox_to_anchor=(1.02, 1.0), fontsize=8.0)

    _finalize_figure(fig, output_path, title=title, settings=settings)


def plot_direct_phases(
    group_rows: list[dict],
    *,
    title: str,
    output_path: Path,
    settings: Sequence[tuple[str, str]] | None = None,
) -> None:
    """Plots direct-solver analysis, factorize, solve times and RHS count vs. energy."""
    if not group_rows:
        return

    group_rows = sorted(group_rows, key=lambda r: r["energy"])
    energies = [r["energy"] for r in group_rows]
    t_analyze = [r["t_analyze"] for r in group_rows]
    t_factorize = [r["t_factorize"] for r in group_rows]
    t_solve = [r["t_solve"] for r in group_rows]
    t_woodbury = [r.get("t_woodbury", 0.0) for r in group_rows]
    rhs_cols = [r["rhs_cols"] for r in group_rows]
    reanalyzed = [r["reanalyzed"] for r in group_rows]
    has_woodbury = any(
        r["low_rank_obc"] or r.get("t_woodbury", 0.0) > 0.0 for r in group_rows
    )

    n_rows = 5 if has_woodbury else 4
    fig, axes = plt.subplots(
        n_rows, 1, sharex=True, figsize=(8.5, 11.5 if has_woodbury else 9.5)
    )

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

    if has_woodbury:
        axes[3].plot(energies, t_woodbury, marker="v", color="C4")
        axes[3].set_ylabel("Woodbury time (s)")
        axes[3].set_ylim(bottom=0)
        axes[3].grid()
        rhs_ax = axes[4]
    else:
        rhs_ax = axes[3]

    rhs_ax.plot(energies, rhs_cols, marker="d", color="C3")
    rhs_ax.set_xlabel("Energy (eV)")
    rhs_ax.set_ylabel("RHS columns")
    rhs_ax.set_ylim(bottom=0)
    rhs_ax.grid()

    _finalize_figure(fig, output_path, title=title, settings=settings)


def plot_direct_phase_breakdown(
    groups_by_label: dict[str, list[dict]],
    *,
    title: str,
    output_path: Path,
    settings: Sequence[tuple[str, str]] | None = None,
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
    tot_wb = np.array(
        [sum(r.get("t_woodbury", 0.0) for r in groups_by_label[k]) for k in labels],
        dtype=float,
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
    mean_wb = np.array(
        [
            float(np.mean([r.get("t_woodbury", 0.0) for r in groups_by_label[k]]))
            for k in labels
        ],
        dtype=float,
    )

    width = min(0.6, 0.8 / max(1, len(labels) / 3))
    fig, axes = plt.subplots(1, 2, figsize=(max(10.0, 2.2 * len(labels) + 4.5), 5.0))

    tf_notes: list[str] = []
    for k in labels:
        grp = groups_by_label[k]
        fl_f = [
            r["flops_factorize"]
            for r in grp
            if not np.isnan(r.get("flops_factorize", float("nan")))
        ]
        fl_s = [
            r["flops_solve"]
            for r in grp
            if not np.isnan(r.get("flops_solve", float("nan")))
        ]
        tf_f = (
            sum(fl_f) / (sum(r["t_factorize"] for r in grp) * 1e12)
            if fl_f and sum(r["t_factorize"] for r in grp) > 0
            else float("nan")
        )
        tf_s = (
            sum(fl_s) / (sum(r["t_solve"] for r in grp) * 1e12)
            if fl_s and sum(r["t_solve"] for r in grp) > 0
            else float("nan")
        )
        parts = []
        if not np.isnan(tf_f):
            parts.append(f"fac {tf_f:.2f}")
        if not np.isnan(tf_s):
            parts.append(f"sol {tf_s:.2f}")
        tf_notes.append(f"\n({', '.join(parts)} TF/s)" if parts else "")

    for ax_idx, (ax, (an, fac, sol, wb), subtitle) in enumerate(
        (
            (axes[0], (tot_an, tot_fac, tot_sol, tot_wb), "Total across energies"),
            (
                axes[1],
                (mean_an, mean_fac, mean_sol, mean_wb),
                "Mean per phase (analyzed / energy)",
            ),
        )
    ):
        ax.bar(x, an, width=width, label="Analyze", color="C0")
        ax.bar(x, fac, width=width, bottom=an, label="Factorize", color="C1")
        ax.bar(x, sol, width=width, bottom=an + fac, label="Solve", color="C2")
        if np.any(wb > 0.0):
            ax.bar(
                x,
                wb,
                width=width,
                bottom=an + fac + sol,
                label="Woodbury",
                color="C4",
            )
        totals = an + fac + sol + wb
        for xi, tot, note in zip(x, totals, tf_notes):
            ax.text(
                xi,
                tot,
                f"{tot:.3f}s{note if ax_idx == 0 else ''}",
                ha="center",
                va="bottom",
                fontsize=8,
            )
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=20, ha="right")
        ax.set_ylabel("Wall time (s)")
        ax.set_title(subtitle)
        ax.set_ylim(bottom=0, top=max(float(np.max(totals)) * 1.24, 1e-6))
        ax.grid(axis="y")
    axes[1].legend(loc="upper left", bbox_to_anchor=(1.02, 1.0), fontsize=8.5)

    _finalize_figure(fig, output_path, title=title, settings=settings)


def _safe_val(val: float) -> float:
    return 0.0 if np.isnan(val) else max(0.0, float(val))


def plot_memory_vs_energy(
    group_rows: list[dict],
    *,
    is_direct: bool,
    title: str,
    output_path: Path,
    settings: Sequence[tuple[str, str]] | None = None,
) -> None:
    """Plots GPU memory components and RHS column count as a function of energy."""
    mem_rows = [r for r in group_rows if r.get("has_memory", False)]
    if not mem_rows:
        return

    by_energy: dict[float, list[dict]] = defaultdict(list)
    for r in mem_rows:
        by_energy[r["energy"]].append(r)

    energies = sorted(by_energy.keys())
    peak_dev = [
        max(_safe_val(r["mem_peak_device_max_gib"]) for r in by_energy[e])
        for e in energies
    ]
    peak_pool = [
        max(_safe_val(r["mem_peak_pool_max_gib"]) for r in by_energy[e])
        for e in energies
    ]
    after_fac = [
        max(_safe_val(r["mem_after_factor_gib"]) for r in by_energy[e])
        for e in energies
    ]
    static_sys = [
        max(_safe_val(r["mem_static_system_gib"]) for r in by_energy[e])
        for e in energies
    ]
    rhs_cols = [by_energy[e][0]["rhs_cols"] for e in energies]

    fig, axes = plt.subplots(2, 1, sharex=True, figsize=(8.5, 6.5))

    axes[0].plot(
        energies, peak_dev, marker="o", label="Peak device (incl. outside pool)"
    )
    axes[0].plot(energies, peak_pool, marker="s", label="Peak CuPy+cuDSS pool")
    axes[0].plot(energies, after_fac, marker="^", label="Persistent after factorize")
    axes[0].plot(energies, static_sys, linestyle="--", label="Static BenchmarkSystem")

    if not is_direct:
        gmres_alloc = [
            max(_safe_val(r["mem_gmres_v_basis_alloc_gib"]) for r in by_energy[e])
            for e in energies
        ]
        gmres_used = [
            max(_safe_val(r["mem_gmres_v_basis_used_gib"]) for r in by_energy[e])
            for e in energies
        ]
        axes[0].plot(
            energies,
            gmres_alloc,
            marker="d",
            linestyle=":",
            label="GMRES v_basis (alloc)",
        )
        axes[0].plot(
            energies,
            gmres_used,
            marker="x",
            linestyle=":",
            label="GMRES v_basis (used)",
        )

    axes[0].set_ylabel("Max GPU Memory / Rank (GiB)")
    axes[0].set_ylim(bottom=0)
    axes[0].grid()
    axes[0].legend(fontsize=8)

    axes[1].plot(energies, rhs_cols, marker="d", color="C3")
    axes[1].set_xlabel("Energy (eV)")
    axes[1].set_ylabel("RHS columns")
    axes[1].set_ylim(bottom=0)
    axes[1].grid()

    _finalize_figure(fig, output_path, title=title, settings=settings)


def plot_memory_breakdown(
    entries: list[tuple[str, str, list[dict]]],
    *,
    title: str,
    output_path: Path,
    settings: Sequence[tuple[str, str]] | None = None,
) -> None:
    """Plots stacked GPU memory breakdown (max/GPU and sum across GPUs) with fill-in tags."""
    valid_entries: list[tuple[str, str, dict]] = []
    for label, kind, rows in entries:
        mem_rows = [r for r in rows if r.get("has_memory", False)]
        if not mem_rows:
            continue
        worst = max(mem_rows, key=lambda r: _safe_val(r["mem_peak_device_max_gib"]))
        valid_entries.append((label, kind, worst))

    if not valid_entries:
        return

    labels = [e[0] for e in valid_entries]
    x = np.arange(len(labels))
    width = min(0.6, 0.8 / max(1, len(labels) / 3))

    outside = np.zeros(len(labels))
    static = np.zeros(len(labels))
    assembled = np.zeros(len(labels))
    factors = np.zeros(len(labels))
    woodbury = np.zeros(len(labels))
    gmres_sub = np.zeros(len(labels))
    workspace = np.zeros(len(labels))

    pool_sum = np.zeros(len(labels))
    outside_sum = np.zeros(len(labels))
    annotations: list[str] = []

    for i, (_label, kind, r) in enumerate(valid_entries):
        out_i = _safe_val(r["mem_baseline_outside_gib"])
        stat_i = _safe_val(r["mem_static_system_gib"]) + (
            _safe_val(r.get("mem_static_partition_gib", float("nan")))
            if kind == "schwarz"
            else 0.0
        )
        asm_i = _safe_val(r["mem_assembled_a_gib"]) + _safe_val(
            r["mem_assembled_rhs_gib"]
        )
        wb_i = (
            _safe_val(r.get("mem_woodbury_gib", float("nan")))
            if kind == "schwarz"
            else 0.0
        )
        gsub_i = (
            _safe_val(r.get("mem_gmres_subspace_gib", float("nan")))
            if kind == "schwarz"
            else 0.0
        )

        if kind == "schwarz":
            fac_i = _safe_val(r["mem_cudss_live_gib"]) + _safe_val(
                r.get("mem_submatrices_gib", float("nan"))
            )
            if fac_i == 0.0:
                fac_i = max(
                    0.0, _safe_val(r["mem_after_factor_gib"]) - stat_i - asm_i - wb_i
                )
        else:
            fac_i = _safe_val(r["mem_cudss_live_gib"])
            if fac_i == 0.0:
                fac_i = max(0.0, _safe_val(r["mem_after_factor_gib"]) - stat_i - asm_i)

        peak_pool_i = _safe_val(r["mem_peak_pool_max_gib"])
        ws_i = max(0.0, peak_pool_i - (stat_i + asm_i + fac_i + wb_i + gsub_i))

        outside[i] = out_i
        static[i] = stat_i
        assembled[i] = asm_i
        factors[i] = fac_i
        woodbury[i] = wb_i
        gmres_sub[i] = gsub_i
        workspace[i] = ws_i

        pool_sum[i] = _safe_val(r["mem_peak_pool_sum_gib"])
        dev_sum_i = _safe_val(r["mem_peak_device_sum_gib"])
        outside_sum[i] = max(0.0, dev_sum_i - pool_sum[i])

        if kind == "schwarz":
            dt = r.get("solver_dtype") or r["precond_dtype"]
            vw = r.get("solver_view") or "full"
        else:
            dt = r["matrix_dtype"]
            vw = r["matrix_view"]
        dt_short = (
            "real64" if dt == "float64" else ("cplx128" if dt == "complex128" else dt)
        )
        lu_nnz = int(r.get("lu_nnz_global", 0))
        fill = r.get("fill_in_ratio", float("nan"))
        tot_i = out_i + stat_i + asm_i + fac_i + wb_i + gsub_i + ws_i
        if lu_nnz > 0 and not np.isnan(fill):
            annotations.append(
                f"{tot_i:.2f} GiB\n{dt_short}/{vw}\nLU {_fmt_count_short(lu_nnz)} ({fill:.1f}x)"
            )
        else:
            annotations.append(f"{tot_i:.2f} GiB\n{dt_short}/{vw}")

    fig, axes = plt.subplots(1, 2, figsize=(max(10.5, 2.5 * len(labels) + 4.5), 5.8))

    # Left: Max per GPU breakdown
    ax = axes[0]
    bottom = np.zeros(len(labels))
    for vals, name, color in (
        (outside, "Outside pool (CUDA/NCCL)", "#7f7f7f"),
        (static, "Static (System + Partition)", "#1f77b4"),
        (assembled, "Assembled (A + RHS)", "#17becf"),
        (factors, "Factors / Submatrices", "#ff7f0e"),
        (woodbury, "Woodbury (W + K_lu + U/V)", "#9467bd"),
        (gmres_sub, "GMRES Subspace (alloc)", "#2ca02c"),
        (workspace, "Transient Peak Workspace", "#d62728"),
    ):
        if np.any(vals > 0):
            ax.bar(x, vals, width=width, bottom=bottom, label=name, color=color)
            bottom = bottom + vals

    for xi, tot, ann in zip(x, bottom, annotations):
        ax.text(xi, tot, ann, ha="center", va="bottom", fontsize=7.5)

    # Overlay per-rank peak device memory scatter points when multi-rank data exists.
    plotted_rank_scatter = False
    for xi, (_label, _kind, r) in zip(x, valid_entries):
        dev_ranks = r.get("mem_peak_device_per_rank_gib", [])
        if len(dev_ranks) > 1:
            offsets = np.linspace(-width * 0.30, width * 0.30, len(dev_ranks))
            ax.scatter(
                xi + offsets,
                dev_ranks,
                color="black",
                edgecolors="white",
                linewidths=0.6,
                s=28,
                zorder=5,
                label="Per-rank peak device" if not plotted_rank_scatter else None,
            )
            plotted_rank_scatter = True

    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=20, ha="right", fontsize=8)
    ax.set_ylabel("Peak GPU Memory / Rank (GiB)")
    ax.set_title("Peak per GPU (worst-case energy)")
    ax.set_ylim(bottom=0, top=max(float(np.max(bottom)) * 1.28, 0.1))
    ax.grid(axis="y")
    ax.legend(fontsize=7.5, loc="upper right")

    # Right: Sum across all GPUs
    ax2 = axes[1]
    ax2.bar(
        x, pool_sum, width=width, label="Peak CuPy+cuDSS Pool (sum)", color="#1f77b4"
    )
    if np.any(outside_sum > 0):
        ax2.bar(
            x,
            outside_sum,
            width=width,
            bottom=pool_sum,
            label="Outside pool (sum)",
            color="#7f7f7f",
        )
    totals_sum = pool_sum + outside_sum
    for xi, tot, (_, _, r) in zip(x, totals_sum, valid_entries):
        ax2.text(
            xi,
            tot,
            f"{tot:.2f} GiB\n({r['n_ranks']} GPUs)",
            ha="center",
            va="bottom",
            fontsize=8,
        )
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, rotation=20, ha="right", fontsize=8)
    ax2.set_ylabel("Aggregate GPU Memory (GiB)")
    ax2.set_title("Total across all GPUs")
    ax2.set_ylim(bottom=0, top=max(float(np.max(totals_sum)) * 1.22, 0.1))
    ax2.grid(axis="y")
    ax2.legend(fontsize=8)

    _finalize_figure(fig, output_path, title=title, settings=settings)


def plot_memory_per_rank(
    entries: list[tuple[str, str, list[dict]]],
    *,
    title: str,
    output_path: Path,
    settings: Sequence[tuple[str, str]] | None = None,
) -> None:
    """Plots per-rank resolved GPU memory scatter (Peak Pool/Device & Post-Factorize)."""
    valid_entries: list[tuple[str, str, dict]] = []
    for label, kind, rows in entries:
        rank_rows = [
            r
            for r in rows
            if r.get("mem_peak_pool_per_rank_gib")
            or r.get("mem_peak_device_per_rank_gib")
        ]
        if not rank_rows:
            continue
        worst = max(rank_rows, key=lambda r: _safe_val(r["mem_peak_device_max_gib"]))
        valid_entries.append((label, kind, worst))

    if not valid_entries:
        return

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 5.2), sharey=False)
    max_rank_count = 1

    for idx, (label, _kind, r) in enumerate(valid_entries):
        color = f"C{idx % 10}"
        pool_ranks = r.get("mem_peak_pool_per_rank_gib", [])
        dev_ranks = r.get("mem_peak_device_per_rank_gib", [])
        fac_ranks = r.get("mem_after_factor_per_rank_gib", [])

        short_label = label.replace("\n", " ")
        if dev_ranks:
            ranks = np.arange(len(dev_ranks))
            max_rank_count = max(max_rank_count, len(dev_ranks))
            axes[0].scatter(
                ranks,
                dev_ranks,
                color=color,
                marker="o",
                s=45,
                zorder=4,
                label=f"{short_label} (device peak)",
            )
            axes[0].plot(ranks, dev_ranks, color=color, linestyle=":", alpha=0.45)
        if pool_ranks:
            ranks = np.arange(len(pool_ranks))
            max_rank_count = max(max_rank_count, len(pool_ranks))
            axes[0].scatter(
                ranks,
                pool_ranks,
                facecolors="none",
                edgecolors=color,
                marker="s",
                s=45,
                linewidths=1.4,
                zorder=4,
                label=f"{short_label} (pool peak)",
            )
        if fac_ranks:
            ranks = np.arange(len(fac_ranks))
            max_rank_count = max(max_rank_count, len(fac_ranks))
            axes[1].scatter(
                ranks,
                fac_ranks,
                color=color,
                marker="^",
                s=45,
                zorder=4,
                label=short_label,
            )
            axes[1].plot(ranks, fac_ranks, color=color, linestyle="--", alpha=0.45)

    for ax, subtitle in (
        (axes[0], "Peak GPU Memory per Rank (worst-case energy)"),
        (axes[1], "Persistent Post-Factorize Pool Memory per Rank"),
    ):
        ax.set_xlabel("MPI Rank")
        ax.set_ylabel("GPU Memory (GiB)")
        ax.set_xticks(np.arange(max_rank_count))
        ax.set_ylim(bottom=0)
        ax.set_title(subtitle)
        ax.grid(True)
        ax.legend(fontsize=7.5)

    _finalize_figure(fig, output_path, title=title, settings=settings)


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
            r["split_contacts"],
            r["split_reflected"],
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
            r["split_contacts"],
            r["split_reflected"],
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
            split_suffix = (
                " splitc+r"
                if r["split_reflected"]
                else (" splitc" if r["split_contacts"] else "")
            )
            dom_part = (
                f" dom{r['domain_size']}"
                if r["domain_size"] not in ("", "None")
                else ""
            )
            cfg_label = (
                f"{r['backend']} r{r['n_ranks']} {obc_tag}\n"
                f"p{r['partitions']}{dom_part} ov{r['overlap']} cap{r['cap_strength']} "
                f"chunk{r['chunk_size']} {format_bool_flag('reanalyze', r['reanalyze'])}"
                f"{split_suffix}{tl_suffix}"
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
            split_contacts,
            split_reflected,
            is_two_level,
            n_modes,
            restriction,
            two_level_mode,
        ) = key
        opt_tag = format_schwarz_options_tag(
            backend=backend,
            n_ranks=n_ranks,
            low_rank_obc=low_rank_obc,
            woodbury_obc=woodbury_obc,
            woodbury_cap=woodbury_cap,
            woodbury_rhs_chunk_size=woodbury_rhs_chunk_size,
            domain_size=domain_size,
            partitions=partitions,
            overlap=overlap,
            cap_strength=cap_strength,
            chunk_size=chunk_size,
            rtol=rtol,
            restart=restart,
            maxiter=maxiter,
            reanalyze=reanalyze,
            split_contacts=split_contacts,
            split_reflected=split_reflected,
            is_two_level=is_two_level,
            n_modes=n_modes,
            restriction=restriction,
            two_level_mode=two_level_mode,
        )
        prefix = "two_level_iters" if is_two_level else "schwarz_iters"
        out_path = _device_dir(device) / f"{prefix}_{opt_tag}.png"
        method_label = "Two-Level Schwarz" if is_two_level else "Schwarz"
        settings = _format_schwarz_settings(
            backend=backend,
            n_ranks=n_ranks,
            low_rank_obc=low_rank_obc,
            woodbury_obc=woodbury_obc,
            woodbury_cap=woodbury_cap,
            woodbury_rhs_chunk_size=woodbury_rhs_chunk_size,
            domain_size=domain_size,
            partitions=partitions,
            overlap=overlap,
            cap_strength=cap_strength,
            chunk_size=chunk_size,
            rtol=rtol,
            restart=restart,
            maxiter=maxiter,
            reanalyze=reanalyze,
            split_contacts=split_contacts,
            split_reflected=split_reflected,
            is_two_level=is_two_level,
            n_modes=n_modes,
            restriction=restriction,
            two_level_mode=two_level_mode,
        )
        plot_iteration_sweep(
            group_rows,
            title=f"{device} — {method_label} Iterations",
            settings=settings,
            output_path=out_path,
        )
        written.append(out_path)

        if any(r.get("has_memory", False) for r in group_rows):
            mem_prefix = "two_level_memory" if is_two_level else "schwarz_memory"
            mem_out = _device_dir(device) / f"{mem_prefix}_{opt_tag}.png"
            plot_memory_vs_energy(
                group_rows,
                is_direct=False,
                title=f"{device} — {method_label} GPU Memory",
                settings=settings,
                output_path=mem_out,
            )
            written.append(mem_out)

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
            split_contacts,
            split_reflected,
            is_two_level,
            n_modes,
            restriction,
            two_level_mode,
        ) = key
        cap_values = sorted(rows_by_cap.keys())
        opt_tag = format_schwarz_options_tag(
            backend=backend,
            n_ranks=n_ranks,
            low_rank_obc=low_rank_obc,
            woodbury_obc=woodbury_obc,
            woodbury_cap=woodbury_cap,
            woodbury_rhs_chunk_size=woodbury_rhs_chunk_size,
            domain_size=domain_size,
            partitions=partitions,
            overlap=overlap,
            cap_strength=cap_values,
            chunk_size=chunk_size,
            rtol=rtol,
            restart=restart,
            maxiter=maxiter,
            reanalyze=reanalyze,
            split_contacts=split_contacts,
            split_reflected=split_reflected,
            is_two_level=is_two_level,
            n_modes=n_modes,
            restriction=restriction,
            two_level_mode=two_level_mode,
        )
        prefix = "two_level_timing" if is_two_level else "schwarz_timing"
        out_path = _device_dir(device) / f"{prefix}_{opt_tag}.png"
        method_label = "Two-Level Schwarz" if is_two_level else "Schwarz"
        settings = _format_schwarz_settings(
            backend=backend,
            n_ranks=n_ranks,
            low_rank_obc=low_rank_obc,
            woodbury_obc=woodbury_obc,
            woodbury_cap=woodbury_cap,
            woodbury_rhs_chunk_size=woodbury_rhs_chunk_size,
            domain_size=domain_size,
            partitions=partitions,
            overlap=overlap,
            cap_strength=cap_values,
            chunk_size=chunk_size,
            rtol=rtol,
            restart=restart,
            maxiter=maxiter,
            reanalyze=reanalyze,
            split_contacts=split_contacts,
            split_reflected=split_reflected,
            is_two_level=is_two_level,
            n_modes=n_modes,
            restriction=restriction,
            two_level_mode=two_level_mode,
        )
        plot_timing_comparison(
            rows_by_cap,
            title=f"{device} — {method_label} Timing",
            settings=settings,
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
        d_settings = _format_direct_settings(
            solver=solver,
            backend=backend,
            n_ranks=n_ranks,
            low_rank_obc=low_rank_obc,
            matrix_view=matrix_view,
            reanalyze=reanalyze,
        )
        plot_direct_phases(
            group_rows,
            title=f"{device} — Direct Solver Phases",
            settings=d_settings,
            output_path=out_path,
        )
        written.append(out_path)

        if any(r.get("has_memory", False) for r in group_rows):
            mem_out = _device_dir(device) / (
                f"direct_memory_{solver}_{backend}_r{n_ranks}"
                f"_{obc_tag}_view-{matrix_view}.png"
            )
            plot_memory_vs_energy(
                group_rows,
                is_direct=True,
                title=f"{device} — Direct Solver GPU Memory",
                settings=d_settings,
                output_path=mem_out,
            )
            written.append(mem_out)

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

    # Combined (or standalone) GPU memory breakdown per device.
    all_mem_devices = sorted(
        set(schwarz_by_device.keys()) | set(direct_by_device.keys())
    )
    for device in all_mem_devices:
        mem_entries: list[tuple[str, str, list[dict]]] = []
        for cfg_label in sorted(direct_by_device.get(device, {}).keys()):
            rows_d = direct_by_device[device][cfg_label]
            if any(r.get("has_memory", False) for r in rows_d):
                mem_entries.append((f"Direct: {cfg_label}", "direct", rows_d))
        for cfg_label in sorted(schwarz_by_device.get(device, {}).keys()):
            rows_s = schwarz_by_device[device][cfg_label]
            if any(r.get("has_memory", False) for r in rows_s):
                mem_entries.append((f"Schwarz: {cfg_label}", "schwarz", rows_s))
        if mem_entries:
            out_path = _device_dir(device) / f"memory_breakdown_{device}.png"
            plot_memory_breakdown(
                mem_entries,
                title=f"{device} — GPU Memory Breakdown & Factorization Fill-in",
                output_path=out_path,
            )
            written.append(out_path)

            if any(
                r.get("mem_peak_pool_per_rank_gib")
                or r.get("mem_peak_device_per_rank_gib")
                for _, _, rows_grp in mem_entries
                for r in rows_grp
            ):
                rank_out = _device_dir(device) / f"memory_per_rank_{device}.png"
                plot_memory_per_rank(
                    mem_entries,
                    title=f"{device} — Per-Rank GPU Memory Distribution",
                    output_path=rank_out,
                )
                written.append(rank_out)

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
