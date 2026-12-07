#!/usr/bin/env python3
"""Publication-Grade Figure Generator for TOPOSHEAR (Stage 5).

Generates 5 high-craft Okabe-Ito colorblind-safe figures saved in BOTH
``300 DPI`` ``.png`` and vector ``.svg`` under ``figures/``, supporting both
``full`` and ``honest_negative`` Stage-5 trajectories seamlessly:

1. ``fig1_mechanistic_decomposition.{png,svg}``
2. ``fig2_confound_and_nulls.{png,svg}``
3. ``fig3_ood_and_ease_robustness.{png,svg}``
4. ``fig4_esl_fairness_and_isoppl.{png,svg}``
5. ``fig5_cross_partition_coupling.{png,svg}``

Also writes SHA-256 checksums for every emitted figure to
``manifests/stage5_figures.json``.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import sys
import tempfile
from typing import Any, Mapping, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

_REPO_ROOT_DEFAULT = Path(__file__).resolve().parent.parent
if (_REPO_ROOT_DEFAULT / "src").is_dir() and str(_REPO_ROOT_DEFAULT / "src") not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT_DEFAULT / "src"))

from toposhear.contracts import file_sha256  # noqa: E402

# Canonical Okabe-Ito colorblind-safe palette
OKABE_ITO = {
    "blue": "#0072B2",
    "vermilion": "#D55E00",
    "green": "#009E73",
    "purple": "#CC79A7",
    "orange": "#E69F00",
    "sky": "#56B4E9",
    "black": "#000000",
    "gray": "#595959",
}
PALETTE_CYCLE = (
    OKABE_ITO["blue"],
    OKABE_ITO["vermilion"],
    OKABE_ITO["green"],
    OKABE_ITO["purple"],
    OKABE_ITO["orange"],
    OKABE_ITO["sky"],
    OKABE_ITO["black"],
)


def configure_style() -> None:
    """Apply crisp publication-grade Matplotlib typography and layout defaults."""
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
            "font.size": 10.5,
            "axes.titlesize": 11.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 10.5,
            "axes.labelweight": "medium",
            "xtick.labelsize": 10.0,
            "ytick.labelsize": 10.0,
            "legend.fontsize": 9.5,
            "legend.frameon": True,
            "legend.framealpha": 0.92,
            "legend.edgecolor": "#CCCCCC",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "grid.linestyle": "--",
            "grid.linewidth": 0.7,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.facecolor": "white",
            "savefig.dpi": 300,
            "svg.hashsalt": "toposhear-stage5-20261206",
        }
    )


def _save_dual(fig: plt.Figure, figures_dir: Path, stem: str) -> list[Path]:
    figures_dir.mkdir(parents=True, exist_ok=True)
    png_path = figures_dir / f"{stem}.png"
    svg_path = figures_dir / f"{stem}.svg"
    fig.savefig(png_path, dpi=300, bbox_inches="tight", pad_inches=0.12)
    fig.savefig(svg_path, bbox_inches="tight", pad_inches=0.12)
    plt.close(fig)
    return [png_path, svg_path]


def _finite(val: Any, default: float = 0.0) -> float:
    if val is None:
        return default
    try:
        f = float(val)
        return f if math.isfinite(f) else default
    except (TypeError, ValueError):
        return default


def _err_from_ci(est: float, lo: Any, hi: Any) -> tuple[float, float]:
    if lo is None or hi is None:
        return (0.0, 0.0)
    lo_f = _finite(lo, est)
    hi_f = _finite(hi, est)
    return (max(0.0, est - lo_f), max(0.0, hi_f - est))


# ---------------------------------------------------------------------------
# Figure 1: Mechanistic Decomposition (TOPOSHEAR vs Static PH vs CPI-E vs Metric vs Null)
# ---------------------------------------------------------------------------


def make_fig1_mechanistic(summary: Mapping[str, Any], figures_dir: Path) -> list[Path]:
    rows = list(summary.get("mechanistic_decomposition") or [])
    mode = str(summary.get("mode", "full"))
    if not rows:
        rows = [{"label": "TOPOSHEAR-LR", "auroc": 0.5, "sauc_1pct": 0.0}]

    labels = [str(r.get("label", r.get("key", ""))) for r in rows][::-1]
    aurocs = [_finite(r.get("auroc"), 0.5) for r in rows][::-1]
    saucs = [_finite(r.get("sauc_1pct"), 0.0) for r in rows][::-1]

    auroc_errs = [_err_from_ci(_finite(r.get("auroc"), 0.5), r.get("auroc_ci_lo"), r.get("auroc_ci_hi")) for r in rows][::-1]
    sauc_errs = [_err_from_ci(_finite(r.get("sauc_1pct"), 0.0), r.get("sauc_ci_lo"), r.get("sauc_ci_hi")) for r in rows][::-1]

    colors = []
    for lbl in labels:
        if "TOPOSHEAR-LR" in lbl and "Infill" not in lbl:
            colors.append(OKABE_ITO["blue"])
        elif "Infill" in lbl:
            colors.append(OKABE_ITO["sky"])
        elif "CPI-E" in lbl:
            colors.append(OKABE_ITO["vermilion"])
        elif "Metric-Shear" in lbl:
            colors.append(OKABE_ITO["orange"])
        elif "Random-POS" in lbl:
            colors.append(OKABE_ITO["black"])
        else:
            colors.append(OKABE_ITO["purple"])

    y_pos = np.arange(len(labels))
    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(11.8, max(4.2, 0.55 * len(labels) + 1.8)), sharey=True, constrained_layout=True
    )

    # Panel A: AUROC
    xerr_a = np.array(auroc_errs).T if auroc_errs else None
    ax1.barh(y_pos, aurocs, color=colors, height=0.62, edgecolor="#222222", linewidth=0.6, alpha=0.92)
    if xerr_a is not None and np.any(xerr_a > 0):
        for y_i, val_i, err_i, col_i in zip(y_pos, aurocs, auroc_errs, colors, strict=True):
            if col_i == OKABE_ITO["black"]:
                # High-contrast white halo behind dark whisker on black Random-POS bar
                ax1.errorbar([val_i], [y_i], xerr=[[err_i[0]], [err_i[1]]], fmt="none", ecolor="white", elinewidth=2.6, capsize=4, zorder=4)
                ax1.errorbar([val_i], [y_i], xerr=[[err_i[0]], [err_i[1]]], fmt="none", ecolor="#222222", elinewidth=1.1, capsize=3, zorder=5)
            else:
                ax1.errorbar([val_i], [y_i], xerr=[[err_i[0]], [err_i[1]]], fmt="none", ecolor="#222222", elinewidth=1.1, capsize=3, zorder=4)
    ax1.axvline(0.5, color=OKABE_ITO["gray"], linestyle=":", linewidth=1.1, label="Chance (0.50)")
    for y, val, err in zip(y_pos, aurocs, auroc_errs, strict=True):
        ax1.text(min(0.95, val + err[1] + 0.014), y, f"{val:.3f}", va="center", ha="left", fontsize=9.5)
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(labels)
    ax1.set_xlim(0.35, 1.02)
    ax1.set_xlabel("AUROC (95% Component-Cluster CI)")
    ax1.set_title("A. Global Discrimination (AUROC)")
    ax1.legend(loc="lower right")

    # Panel B: sAUC@1%
    xerr_s = np.array(sauc_errs).T if sauc_errs else None
    ax2.barh(y_pos, saucs, color=colors, height=0.62, edgecolor="#222222", linewidth=0.6, alpha=0.92)
    if xerr_s is not None and np.any(xerr_s > 0):
        for y_i, val_i, err_i, col_i in zip(y_pos, saucs, sauc_errs, colors, strict=True):
            if col_i == OKABE_ITO["black"]:
                ax2.errorbar([val_i], [y_i], xerr=[[err_i[0]], [err_i[1]]], fmt="none", ecolor="white", elinewidth=2.6, capsize=4, zorder=4)
                ax2.errorbar([val_i], [y_i], xerr=[[err_i[0]], [err_i[1]]], fmt="none", ecolor="#222222", elinewidth=1.1, capsize=3, zorder=5)
            else:
                ax2.errorbar([val_i], [y_i], xerr=[[err_i[0]], [err_i[1]]], fmt="none", ecolor="#222222", elinewidth=1.1, capsize=3, zorder=4)
    max_s = max([s + e[1] for s, e in zip(saucs, sauc_errs, strict=True)] + [0.25])
    for y, val, err in zip(y_pos, saucs, sauc_errs, strict=True):
        ax2.text(val + err[1] + 0.015 * max(1.0, max_s), y, f"{val:.3f}", va="center", ha="left", fontsize=9.5)
    ax2.set_xlim(0.0, min(1.15, max_s + 0.14))
    ax2.set_xlabel("sAUC@1%FPR (95% Component-Cluster CI)")
    ax2.set_title("B. Low-FPR Operating Region (sAUC@1%)")

    subtitle = "Full Evaluation Spine" if mode == "full" else "Stage-0 Pilot (5-Fold Component OOF — Honest Negative Audit)"
    fig.suptitle(f"Mechanistic Decomposition: Counterfactual Topology vs. Controls ({subtitle})", fontsize=12.5, fontweight="bold")
    return _save_dual(fig, figures_dir, "fig1_mechanistic_decomposition")


# ---------------------------------------------------------------------------
# Figure 2: Confound Survival, Null-B R^2, [MASK] vs Gibbs Infill, & Disjoint Null-A
# ---------------------------------------------------------------------------


def make_fig2_confounds(summary: Mapping[str, Any], figures_dir: Path) -> list[Path]:
    cn = summary.get("confounds_and_nulls") or {}
    dets = summary.get("detectors") or {}
    mode = str(summary.get("mode", "full"))
    split_k = "eval_all" if mode == "full" else "pilot_raid_oof"

    fig, axes = plt.subplots(2, 2, figsize=(11.8, 8.2), constrained_layout=True)
    ax_a, ax_b, ax_c, ax_d = axes.ravel()

    # Panel A: Residualized AUROC survival
    ta = cn.get("tier_a_pooled") or {}
    tb = cn.get("tier_b_pooled") or {}
    nb_all = cn.get("null_b_all") or {}
    res_labels = ["Raw\nTOPOSHEAR"]
    res_vals = [_finite(ta.get("auroc_raw"), 0.5)]
    res_cols = [OKABE_ITO["blue"]]
    if ta.get("auroc_res_tier_a") is not None:
        res_labels.append("Tier-A\nResidualized")
        res_vals.append(_finite(ta.get("auroc_res_tier_a"), 0.5))
        res_cols.append(OKABE_ITO["green"])
    if nb_all.get("auroc_res_null_b") is not None:
        res_labels.append("Null-B\nResidualized")
        res_vals.append(_finite(nb_all.get("auroc_res_null_b"), 0.5))
        res_cols.append(OKABE_ITO["sky"])
    if tb.get("auroc_res_tier_b") is not None:
        res_labels.append("Tier-B\nResidualized")
        res_vals.append(_finite(tb.get("auroc_res_tier_b"), 0.5))
        res_cols.append(OKABE_ITO["purple"])

    xa = np.arange(len(res_labels))
    ax_a.bar(xa, res_vals, color=res_cols, width=0.55, edgecolor="#222222", linewidth=0.6)
    ax_a.axhline(0.62, color=OKABE_ITO["green"], linestyle="--", linewidth=1.1, label="H1a Pass (0.62)")
    ax_a.axhline(0.55, color=OKABE_ITO["vermilion"], linestyle=":", linewidth=1.1, label="Kill Floor (0.55)")
    for x, v in zip(xa, res_vals, strict=True):
        ax_a.text(x, v + 0.018, f"{v:.3f}", ha="center", va="bottom", fontsize=9.5)
    ax_a.set_xticks(xa)
    ax_a.set_xticklabels(res_labels)
    ymin_a = min(0.35, min(res_vals) - 0.06) if res_vals else 0.35
    ax_a.set_ylim(max(0.0, ymin_a), 1.08)
    ax_a.set_ylabel("AUROC")
    ax_a.set_title("A. Label-Free Confound Residualization")
    ax_a.legend(loc="upper right", fontsize=8.5)

    # Panel B: Null-B 18-dim OOF R^2 & Genre Cohen's d
    b_labels: list[str] = []
    b_raw_vals: list[float] = []
    b_cols: list[str] = []
    if nb_all.get("r2_null_b_oof") is not None:
        raw_r2 = _finite(nb_all.get("r2_null_b_oof"), 0.0)
        b_labels.append("Null-B $R^2$\n(All)")
        b_raw_vals.append(raw_r2)
        b_cols.append(OKABE_ITO["orange"])
    nb_38 = cn.get("null_b_ge38") or {}
    if nb_38.get("r2_null_b_oof") is not None:
        raw_r2_38 = _finite(nb_38.get("r2_null_b_oof"), 0.0)
        b_labels.append("Null-B $R^2$\n($|C| \\geq 38$)")
        b_raw_vals.append(raw_r2_38)
        b_cols.append(OKABE_ITO["vermilion"])
    gd = cn.get("genre_cohens_d") or {}
    if (gd.get("toposhear") or {}).get("abs_d_sci_vs_creative") is not None:
        v = _finite(gd["toposhear"]["abs_d_sci_vs_creative"], 0.0)
        b_labels.append("$|d|$ Genre\nTOPOSHEAR")
        b_raw_vals.append(v)
        b_cols.append(OKABE_ITO["blue"])
    if (gd.get("phd_modernbert_large") or {}).get("abs_d_sci_vs_creative") is not None:
        v = _finite(gd["phd_modernbert_large"]["abs_d_sci_vs_creative"], 0.0)
        b_labels.append("$|d|$ Genre\nPHD (MB-L)")
        b_raw_vals.append(v)
        b_cols.append(OKABE_ITO["sky"])
    if (gd.get("phd_roberta_base") or {}).get("abs_d_sci_vs_creative") is not None:
        v = _finite(gd["phd_roberta_base"]["abs_d_sci_vs_creative"], 0.0)
        b_labels.append("$|d|$ Genre\nPHD (RoB)")
        b_raw_vals.append(v)
        b_cols.append(OKABE_ITO["purple"])
    if not b_labels:
        b_labels, b_raw_vals, b_cols = ["Null-B $R^2$"], [0.0], [OKABE_ITO["orange"]]
    xb = np.arange(len(b_labels))
    ax_b.bar(xb, b_raw_vals, color=b_cols, width=0.52, edgecolor="#222222", linewidth=0.6, zorder=3)
    ax_b.axhline(0.0, color="#222222", linewidth=0.85, zorder=2)
    ax_b.axhline(0.85, color=OKABE_ITO["vermilion"], linestyle="--", linewidth=1.1, label="Null-B Kill (0.85)", zorder=2)
    ymax_b = max([max(0.0, v) for v in b_raw_vals] + [1.0]) * 1.18
    ymin_b = min(-0.14, min(b_raw_vals) - 0.11) if any(v < 0.0 for v in b_raw_vals) else 0.0
    for x, raw_v in zip(xb, b_raw_vals, strict=True):
        if raw_v < 0.0:
            ax_b.text(x, raw_v - 0.018 * ymax_b, f"{raw_v:.3f}", ha="center", va="top", fontsize=9.0, zorder=5)
        else:
            ax_b.text(x, raw_v + 0.02 * ymax_b, f"{raw_v:.3f}", ha="center", va="bottom", fontsize=9.2, zorder=5)
    ax_b.set_xticks(xb)
    ax_b.set_xticklabels(b_labels)
    ax_b.set_ylim(ymin_b, ymax_b)
    ax_b.set_ylabel("Value (OOF $R^2$ or $|$Cohen's $d|$)")
    ax_b.set_title("B. Null-B Attribution & Genre Confounding")
    ax_b.legend(loc="upper right", fontsize=8.5)

    # Panel C: [MASK] vs Gibbs MLM-Infill & Single-Subword-Only
    c_labels: list[str] = []
    c_vals: list[float] = []
    c_cols: list[str] = []
    primary_auc = ((dets.get("TOPOSHEAR-LR") or {}).get("splits") or {}).get(split_k, {}).get("auroc")
    if primary_auc is not None:
        c_labels.append("MB-L\n[MASK]")
        c_vals.append(_finite(primary_auc, 0.5))
        c_cols.append(OKABE_ITO["blue"])
    infill_auc = ((dets.get("TOPOSHEAR-LR-MLM-Infill") or {}).get("splits") or {}).get(split_k, {}).get("auroc")
    if infill_auc is not None:
        c_labels.append("MB-L\nMLM-Infill")
        c_vals.append(_finite(infill_auc, 0.5))
        c_cols.append(OKABE_ITO["sky"])
    rob_auc = ((dets.get("TOPOSHEAR-LR-RoBERTa-large") or {}).get("splits") or {}).get(split_k, {}).get("auroc")
    if rob_auc is not None:
        c_labels.append("RoBERTa-L\n[MASK]")
        c_vals.append(_finite(rob_auc, 0.5))
        c_cols.append(OKABE_ITO["green"])
    ss = cn.get("single_subword_only") or {}
    ss_auc = (ss.get("eval_metrics") or {}).get("auroc") if "eval_metrics" in ss else ss.get("auroc")
    if ss_auc is not None:
        c_labels.append("Single-\nSubword")
        c_vals.append(_finite(ss_auc, 0.5))
        c_cols.append(OKABE_ITO["orange"])
    if not c_labels:
        c_labels, c_vals, c_cols = ["[MASK]"], [0.5], [OKABE_ITO["blue"]]

    xc = np.arange(len(c_labels))
    ax_c.bar(xc, c_vals, color=c_cols, width=0.52, edgecolor="#222222", linewidth=0.6)
    ax_c.axhline(0.5, color=OKABE_ITO["gray"], linestyle=":", linewidth=1.0)
    for x, v in zip(xc, c_vals, strict=True):
        ax_c.text(x, v + 0.018, f"{v:.3f}", ha="center", va="bottom", fontsize=9.5)
    ax_c.set_xticks(xc)
    ax_c.set_xticklabels(c_labels)
    ymin_c = min(0.35, min(c_vals) - 0.06) if c_vals else 0.35
    ax_c.set_ylim(max(0.0, ymin_c), 1.08)
    ax_c.set_ylabel("AUROC")
    ax_c.set_title("C. Operator & Fertility Sensitivity")

    # Panel D: Disjoint Null-A Subset Invariance (|C|,|F|>=31 vs ov_C=ov_F=0)
    disj = cn.get("disjoint_null_a_sensitivity") or {}
    d_entries = [
        ("All Eligible", disj.get("all_eligible") or {}),
        (r"$|C|, |F| \geq 31$", disj.get("ge_31_subset") or {}),
        (r"$\mathrm{ov}_C = \mathrm{ov}_F = 0$", disj.get("ov_c_eq_ov_f_eq_0_subset") or {}),
    ]
    d_labels = [f"{lbl}\n($n={int(item.get('n') or 0)}$)" for lbl, item in d_entries]
    d_auroc = [_finite(item.get("auroc"), 0.5) for _, item in d_entries]
    d_sauc = [_finite(item.get("sauc_1pct"), 0.0) for _, item in d_entries]
    xd = np.arange(len(d_labels))
    w = 0.34
    ax_d.bar(xd - w / 2, d_auroc, width=w, color=OKABE_ITO["blue"], edgecolor="#222222", linewidth=0.6, label="AUROC")
    ax_d.bar(xd + w / 2, d_sauc, width=w, color=OKABE_ITO["vermilion"], edgecolor="#222222", linewidth=0.6, label="sAUC@1%")
    for x, va, vs in zip(xd, d_auroc, d_sauc, strict=True):
        ax_d.text(x - w / 2, va + 0.018, f"{va:.3f}", ha="center", va="bottom", fontsize=9.0)
        ax_d.text(x + w / 2, vs + 0.018, f"{vs:.3f}", ha="center", va="bottom", fontsize=9.0)
    ax_d.set_xticks(xd)
    ax_d.set_xticklabels(d_labels)
    ax_d.set_ylim(0.0, 1.12)
    ax_d.set_ylabel("Score")
    ax_d.set_title("D. Disjoint Null-A Sensitivity")
    ax_d.legend(loc="upper right", fontsize=8.5)

    fig.suptitle("Confound Survival, Matched-Null Attribution & Invariance Checks", fontsize=12.5, fontweight="bold")
    return _save_dual(fig, figures_dir, "fig2_confound_and_nulls")


# ---------------------------------------------------------------------------
# Figure 3: OOD Transfer & EASE / Attack Robustness (or Pilot Breakdown)
# ---------------------------------------------------------------------------


def make_fig3_ood_and_ease(summary: Mapping[str, Any], figures_dir: Path) -> list[Path]:
    mode = str(summary.get("mode", "full"))
    dets = summary.get("detectors") or {}
    atk = summary.get("attack_breakdown") or {}

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.9), constrained_layout=True)

    if mode == "full":
        ood_splits = ["eval_raid", "detectrl_x", "eval_slice3", "mage"]
        split_labels = ["RAID\n(ID-Domain)", "DetectRL-X\n(OOD)", "Slice-3\n(Fresh 2026)", "MAGE\n(OOD)"]
        cand_dets = [
            d for d in ("TOPOSHEAR-LR", "LAPD", "CPD-k1", "Binoculars", "Sup-ModernBERT-large-3seed", "Desklib-v1.01")
            if d in dets
        ]
        x = np.arange(len(ood_splits))
        width = 0.78 / max(1, len(cand_dets))
        for idx, dname in enumerate(cand_dets):
            vals = []
            for sp in ood_splits:
                sp_dict = (dets[dname].get("splits") or {}).get(sp) or {}
                vals.append(_finite(sp_dict.get("auroc"), float("nan")) if not sp_dict.get("barred") else float("nan"))
            offset = (idx - (len(cand_dets) - 1) / 2.0) * width
            short_lbl = dname.replace("Sup-ModernBERT-large-3seed", "Sup-MB-L").replace("Desklib-v1.01", "Desklib (OOD)")
            bars = ax1.bar(
                x + offset,
                [v if math.isfinite(v) else 0.0 for v in vals],
                width=width * 0.92,
                color=PALETTE_CYCLE[idx % len(PALETTE_CYCLE)],
                edgecolor="#222222",
                linewidth=0.5,
                label=short_lbl,
            )
            for b, v in zip(bars, vals, strict=True):
                if not math.isfinite(v):
                    b.set_alpha(0.0)
        ax1.axhline(0.5, color=OKABE_ITO["gray"], linestyle=":", linewidth=1.0)
        ax1.set_xticks(x)
        ax1.set_xticklabels(split_labels)
        ax1.set_ylim(0.40, 1.06)
        ax1.set_ylabel("AUROC")
        ax1.set_title("A. Cross-Corpus & Frontier OOD Transfer")
        ax1.legend(loc="lower left", ncol=2, fontsize=8.5)
    else:
        # Honest Negative mode: comprehensive pilot detector comparison (TOPOSHEAR + PHD + 1D)
        ordered_pilot = [
            d for d in (
                "TOPOSHEAR-LR", "TOPOSHEAR-LR-RoBERTa-large", "TOPOSHEAR-ZS-0",
                "LAPD", "CPD-k1", "RelPPR", "Binoculars", "Fast-DetectGPT", "DivEye",
                "PHD-ModernBERT-large", "PHD-roberta-base",
            )
            if d in dets
        ]
        if not ordered_pilot:
            ordered_pilot = list(dets.keys())[:8]
        y_idx = np.arange(len(ordered_pilot))
        aucs = [_finite(((dets[d].get("splits") or {}).get("pilot_raid_oof") or {}).get("auroc"), 0.5) for d in ordered_pilot]
        saucs = [_finite(((dets[d].get("splits") or {}).get("pilot_raid_oof") or {}).get("sauc_1pct"), 0.0) for d in ordered_pilot]
        h = 0.36
        ax1.barh(y_idx + h / 2, aucs, height=h, color=OKABE_ITO["blue"], edgecolor="#222222", linewidth=0.5, label="AUROC")
        ax1.barh(y_idx - h / 2, saucs, height=h, color=OKABE_ITO["vermilion"], edgecolor="#222222", linewidth=0.5, label="sAUC@1%")
        ax1.axvline(0.5, color=OKABE_ITO["gray"], linestyle=":", linewidth=1.0)
        ax1.set_yticks(y_idx)
        ax1.set_yticklabels([d.replace("TOPOSHEAR-LR-RoBERTa-large", "TOPOSHEAR-RoB-L") for d in ordered_pilot], fontsize=9.0)
        ax1.set_xlim(0.0, 1.08)
        ax1.set_xlabel("Score (5-Fold Component OOF)")
        ax1.set_title("A. Pilot Detector Benchmark (AUROC & sAUC@1%)")
        ax1.legend(loc="lower right", fontsize=8.5)

    # Panel B: Attack Robustness (TPR@1%FPR in full mode; AUROC in honest_negative mode)
    atk_names = [a for a in ("clean", "ease", "paraphrase", "synonym", "article_deletion") if a in atk]
    metric_key = "tpr_1pct" if mode == "full" else "auroc"
    metric_lbl = "TPR@1%FPR (Frozen Native Threshold)" if mode == "full" else "Pilot OOF AUROC"
    if atk_names:
        det_keys = [
            d for d in ("TOPOSHEAR-LR", "LAPD", "CPD-k1", "Binoculars", "Fast-DetectGPT")
            if any(d in atk[a] for a in atk_names)
        ]
        xa = np.arange(len(atk_names))
        w = 0.78 / max(1, len(det_keys))
        for idx, dk in enumerate(det_keys):
            vals = [_finite((atk[a].get(dk) or {}).get(metric_key), 0.0) for a in atk_names]
            off = (idx - (len(det_keys) - 1) / 2.0) * w
            ax2.bar(
                xa + off, vals, width=w * 0.92,
                color=PALETTE_CYCLE[idx % len(PALETTE_CYCLE)],
                edgecolor="#222222", linewidth=0.5, label=dk,
            )
        ax2.set_xticks(xa)
        ax2.set_xticklabels([a.replace("_", "\n") for a in atk_names])
        ax2.set_ylim(0.0, 1.24)
        ax2.set_ylabel(metric_lbl)
        ax2.set_title("B. Evasion & Attack Robustness" if mode == "full" else "B. Pilot Attack-Regime Breakdown")
        ax2.legend(loc="upper center", fontsize=8.3, ncol=3)
    else:
        ax2.text(0.5, 0.5, "No attack strata available", ha="center", va="center", transform=ax2.transAxes)
        ax2.set_title("B. Attack Breakdown")

    fig.suptitle(
        "OOD Transfer & Adversarial EASE / Attack Robustness"
        if mode == "full"
        else "Stage-0 Pilot Benchmark & Attack-Regime Diagnostics (Honest Negative)",
        fontsize=12.5, fontweight="bold",
    )
    return _save_dual(fig, figures_dir, "fig3_ood_and_ease_robustness")


# ---------------------------------------------------------------------------
# Figure 4: ESL Fairness (Clopper-Pearson Bounds), Paired Edit Drift & Iso-PPL
# ---------------------------------------------------------------------------


def make_fig4_esl_fairness(summary: Mapping[str, Any], figures_dir: Path) -> list[Path]:
    esl = (summary.get("esl_fairness") or {}).get("detectors") or {}
    det_order = [
        d for d in (
            "TOPOSHEAR-LR", "TOPOSHEAR-LR-MLM-Infill", "Study1-Static-PH",
            "Study4-POS-Centroid-CPI-E-RoBERTa-large", "LAPD", "CPD-k1",
            "RelPPR", "Binoculars", "Fast-DetectGPT", "Sup-ModernBERT-large-3seed",
        )
        if d in esl
    ]
    if not det_order:
        det_order = list(esl.keys())[:6]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.4, 5.2), constrained_layout=True)

    # Panel A: Pooled Raw ESL FPR@tau_1pct with 1-sided 95% Clopper-Pearson upper bound
    if det_order:
        x = np.arange(len(det_order))
        fprs = [100.0 * _finite(esl[d].get("esl_raw_fpr_1pct"), 0.0) for d in det_order]
        cp_uppers = [100.0 * _finite(esl[d].get("esl_raw_cp_one_sided_95_upper"), f / 100.0) for d, f in zip(det_order, fprs, strict=True)]
        upper_err = [max(0.0, u - f) for f, u in zip(fprs, cp_uppers, strict=True)]
        cols = [OKABE_ITO["blue"] if d.startswith("TOPOSHEAR") else PALETTE_CYCLE[(i + 1) % len(PALETTE_CYCLE)] for i, d in enumerate(det_order)]

        ax1.axhline(5.0, color=OKABE_ITO["vermilion"], linestyle="--", linewidth=1.2, label="H5a CP Ceiling (5.0%)", zorder=1)
        ax1.axhline(1.0, color=OKABE_ITO["green"], linestyle=":", linewidth=1.1, label="Nominal Native FPR (1.0%)", zorder=1)
        ax1.bar(x, fprs, color=cols, width=0.56, edgecolor="#222222", linewidth=0.6, alpha=0.9, zorder=2)
        ax1.errorbar(
            x, fprs, yerr=[np.zeros_like(upper_err), upper_err],
            fmt="none", ecolor="#111111", elinewidth=1.3, capsize=4, label="1-Sided 95% CP Upper", zorder=3,
        )
        ymax = max(cp_uppers + [10.0]) * 1.32
        lbl_bbox = dict(facecolor="white", edgecolor="none", pad=1.0, alpha=0.92)
        for xi, f, u in zip(x, fprs, cp_uppers, strict=True):
            y_lbl = u + 0.025 * ymax
            # Avoid colliding with the 5.0% dashed threshold line
            if 3.3 <= y_lbl <= 5.5:
                y_lbl = 5.45
            ax1.text(xi, y_lbl, f"{f:.1f}%\n(≤{u:.1f}%)", ha="center", va="bottom", fontsize=7.8, bbox=lbl_bbox, zorder=6)
        ax1.set_xticks(x)
        ax1.set_xticklabels(
            [
                d.replace("TOPOSHEAR-LR-", "TS-")
                .replace("Study4-POS-Centroid-CPI-E-RoBERTa-large", "CPI-E (RoB-L)")
                .replace("Study1-Static-PH", "Static PH")
                .replace("Sup-ModernBERT-large-3seed", "Sup-MB-L")
                for d in det_order
            ],
            rotation=22,
            ha="right",
            fontsize=9.2,
        )
        ax1.set_ylim(0.0, ymax)
        ax1.set_ylabel(r"Pooled Raw ESL FPR at Native $\tau_{1\%}$ (%)")
        ax1.set_title("A. ESL False-Positive Rate & Clopper-Pearson Upper Bound")
        ax1.legend(loc="upper left", fontsize=8.2)
    else:
        ax1.text(0.5, 0.5, "No ESL fairness data", ha="center", va="center", transform=ax1.transAxes)
        ax1.set_title("A. ESL FPR")

    # Panel B: Iso-PPL ESL-vs-AI AUROC & Paired Native-Edit Drift
    if det_order:
        x = np.arange(len(det_order))
        iso_aucs = [_finite(esl[d].get("iso_ppl_auroc"), 0.5) for d in det_order]
        drifts = [100.0 * _finite(esl[d].get("paired_edit_drift"), 0.0) for d in det_order]
        has_iso = any(esl[d].get("iso_ppl_auroc") is not None for d in det_order)
        has_drift = any(esl[d].get("paired_edit_drift") is not None for d in det_order)

        if has_iso:
            cols = [OKABE_ITO["blue"] if d.startswith("TOPOSHEAR") else OKABE_ITO["sky"] for d in det_order]
            ax2.axhline(0.72, color=OKABE_ITO["green"], linestyle="--", linewidth=1.1, label="H5b Pass (0.72)", zorder=1)
            ax2.axhline(0.50, color=OKABE_ITO["gray"], linestyle=":", linewidth=1.0, zorder=1)
            ax2.bar(x, iso_aucs, color=cols, width=0.52, edgecolor="#222222", linewidth=0.6, label="Iso-PPL AUROC", zorder=2)
            lbl_bbox = dict(facecolor="white", edgecolor="none", pad=1.0, alpha=0.92)
            for xi, v, dr in zip(x, iso_aucs, drifts, strict=True):
                ann = f"{v:.3f}" + (f"\nΔ={dr:.1f}pp" if has_drift else "")
                y_lbl = v + 0.018
                # Clear the 0.72 dashed threshold line cleanly for bars just below 0.72
                if 0.62 <= y_lbl <= 0.735:
                    y_lbl = 0.742
                ax2.text(xi, y_lbl, ann, ha="center", va="bottom", fontsize=7.8, bbox=lbl_bbox, zorder=6)
            ax2.set_ylim(0.35, 1.15)
            ax2.set_ylabel(r"Iso-PPL ESL-vs-AI AUROC ($\Delta\mathrm{PPL} \leq 0.5$)")
        else:
            ax2.bar(x, drifts, color=OKABE_ITO["orange"], width=0.52, edgecolor="#222222", linewidth=0.6)
            ax2.set_ylabel("Paired Native-Edit Drift (pp)")
        ax2.set_xticks(x)
        ax2.set_xticklabels(
            [
                d.replace("TOPOSHEAR-LR-", "TS-")
                .replace("Study4-POS-Centroid-CPI-E-RoBERTa-large", "CPI-E (RoB-L)")
                .replace("Study1-Static-PH", "Static PH")
                .replace("Sup-ModernBERT-large-3seed", "Sup-MB-L")
                for d in det_order
            ],
            rotation=22,
            ha="right",
            fontsize=9.2,
        )
        n_iso = int(((summary.get("esl_fairness") or {}).get("iso_ppl_matching") or {}).get("n_iso") or 0)
        ax2.set_title(rf"B. Iso-PPL ESL-vs-AI Separation ($N_{{\mathrm{{iso}}}} = {n_iso}$) & Edit Drift")
        ax2.legend(loc="lower right", fontsize=8.3)

    fig.suptitle("Non-Native (ESL) Fairness, Native-Edit Stability & Iso-Perplexity Separation", fontsize=12.5, fontweight="bold")
    return _save_dual(fig, figures_dir, "fig4_esl_fairness_and_isoppl")


# ---------------------------------------------------------------------------
# Figure 5: 2x2 Cross-Partition Coupling Matrix A_phi^(l) (+ Depth Sweep)
# ---------------------------------------------------------------------------


def make_fig5_coupling(summary: Mapping[str, Any], figures_dir: Path) -> list[Path]:
    coupling = summary.get("coupling_2x2_nts") or {}
    depth_sweep = summary.get("depth_sweep_28layers") or {}
    depths = [d for d in ("l35", "l70", "l90") if d in coupling]
    if not depths:
        depths = ["l35", "l70", "l90"]

    fig = plt.figure(figsize=(12.0, 6.8), constrained_layout=True)
    gs = fig.add_gridspec(2, 3, height_ratios=[1.15, 1.0])

    # Top row: 3 heatmaps of (AI - Human) 2x2 coupling shift A_NTS^(l) across l35, l70, l90
    diff_mats: list[np.ndarray] = []
    for d in depths:
        reg = coupling.get(d) or {}
        h = reg.get("human") or {}
        a = reg.get("ai") or {}
        mat = np.array(
            [
                [_finite(a.get("a_CC")) - _finite(h.get("a_CC")), _finite(a.get("a_CF")) - _finite(h.get("a_CF"))],
                [_finite(a.get("a_FC")) - _finite(h.get("a_FC")), _finite(a.get("a_FF")) - _finite(h.get("a_FF"))],
            ],
            dtype=np.float64,
        )
        diff_mats.append(mat)

    vmax = max([float(np.max(np.abs(m))) for m in diff_mats] + [0.05])
    cell_names = [[r"$a_{CC}$", r"$a_{CF}$"], [r"$a_{FC}$", r"$a_{FF}$"]]
    depth_titles = {"l35": r"Early Depth ($\ell_{35}$)", "l70": r"Middle Depth ($\ell_{70}$)", "l90": r"Late Depth ($\ell_{90}$)"}

    last_im = None
    for col_i, (d, mat) in enumerate(zip(depths, diff_mats, strict=True)):
        ax = fig.add_subplot(gs[0, col_i])
        ax.grid(False)
        last_im = ax.imshow(mat, cmap="RdBu_r", vmin=-vmax, vmax=vmax, aspect="equal")
        ax.set_xticks([0, 1])
        ax.set_xticklabels([r"Obs $U_C$", r"Obs $U_F$"])
        ax.set_yticks([0, 1])
        ax.set_yticklabels([r"Mask $M_C$", r"Mask $M_F$"])
        ax.set_title(depth_titles.get(d, d))
        for r in range(2):
            for c in range(2):
                val = mat[r, c]
                txt_col = "white" if abs(val) > 0.55 * vmax else "#111111"
                ax.text(c, r, f"{cell_names[r][c]}\n{val:+.3f}", ha="center", va="center", color=txt_col, fontsize=9.8, fontweight="bold")
    if last_im is not None:
        fig.colorbar(last_im, ax=fig.axes[: len(depths)], shrink=0.82, label=r"$\Delta A_{\mathrm{NTS}}$ (AI $-$ Human)")

    # Bottom row (spanning all 3 cols): 28-layer depth sweep if available, else regime Sigma_cross profile
    ax_bot = fig.add_subplot(gs[1, :])
    if depth_sweep.get("available") and depth_sweep.get("layers"):
        layers = depth_sweep["layers"]
        xs = [int(item["layer"]) for item in layers]
        sh = [_finite(item.get("sigma_cross_human"), 0.0) for item in layers]
        sa = [_finite(item.get("sigma_cross_ai"), 0.0) for item in layers]
        ax_bot.plot(xs, sh, marker="o", color=OKABE_ITO["blue"], linewidth=2.0, markersize=4.5, label=r"Human $\Sigma_{\mathrm{cross}}$ (NTS-M)")
        ax_bot.plot(xs, sa, marker="s", color=OKABE_ITO["vermilion"], linewidth=2.0, markersize=4.5, label=r"AI $\Sigma_{\mathrm{cross}}$ (NTS-M)")
        for hl in (10, 20, 26):
            ax_bot.axvline(hl, color=OKABE_ITO["green"], linestyle="--", linewidth=0.9, alpha=0.7)
        ax_bot.set_xlabel(r"ModernBERT-large Transformer Layer ($\ell = 1..28$; dashed = $\ell_{35}, \ell_{70}, \ell_{90}$)")
        ax_bot.set_ylabel(r"Mean $\Sigma_{\mathrm{cross}} = a_{FC} - a_{CF}$")
        ax_bot.set_title("28-Layer Cross-Partition Coupling Depth Sweep (Stage 4)")
        ax_bot.legend(loc="best")
    else:
        regime_keys = [
            r for r in ("human", "ai", "ease", "paraphrase", "article_deletion", "esl")
            if any(r in (coupling.get(d) or {}) for d in depths)
        ]
        if not regime_keys:
            regime_keys = ["human", "ai"]
        xd = np.arange(len(depths))
        for idx, rk in enumerate(regime_keys):
            ys = [_finite(((coupling.get(d) or {}).get(rk) or {}).get("sigma_cross"), 0.0) for d in depths]
            lbl = "AI" if rk == "ai" else ("ESL" if rk == "esl" else rk.replace("_", " ").title())
            ax_bot.plot(
                xd, ys, marker="o", linewidth=2.2, markersize=6.5,
                color=PALETTE_CYCLE[idx % len(PALETTE_CYCLE)],
                label=lbl,
            )
        ax_bot.axhline(0.0, color=OKABE_ITO["gray"], linestyle=":", linewidth=1.0)
        ax_bot.set_xticks(xd)
        ax_bot.set_xticklabels([depth_titles.get(d, d) for d in depths])
        ax_bot.set_ylabel(r"Mean Directional Cross-Coupling $\Sigma_{\mathrm{cross}}$ ($a_{FC} - a_{CF}$)")
        ax_bot.set_title("Cross-Partition Coupling Trajectory Across Depth & Attack Regimes")
        ax_bot.legend(loc="best", ncol=min(4, len(regime_keys)))

    fig.suptitle(r"Cross-Partition Counterfactual Coupling Matrix $A_{\mathrm{NTS}}^{(\ell)}$ & Depth Profile", fontsize=12.5, fontweight="bold")
    return _save_dual(fig, figures_dir, "fig5_cross_partition_coupling")


# ---------------------------------------------------------------------------
# Manifest writer & CLI
# ---------------------------------------------------------------------------


def _write_figures_manifest(
    *,
    repo_root: Path,
    manifests_dir: Path,
    emitted: Sequence[Path],
    mode: str,
) -> Path:
    manifests_dir.mkdir(parents=True, exist_ok=True)
    artifacts: dict[str, dict[str, Any]] = {}
    for fp in emitted:
        if not fp.is_file():
            continue
        try:
            key = fp.resolve().relative_to(repo_root.resolve()).as_posix()
        except ValueError:
            key = fp.name
        artifacts[key] = {"bytes": int(fp.stat().st_size), "sha256": file_sha256(fp)}

    payload = {
        "stage": "stage5_figures",
        "mode": mode,
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "script_sha256": file_sha256(Path(__file__).resolve()),
        "artifacts": artifacts,
    }
    out_path = manifests_dir / "stage5_figures.json"
    text = json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n"
    fd, tmp_name = tempfile.mkstemp(prefix=f".{out_path.name}.", suffix=".tmp", dir=str(manifests_dir))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(text)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_name, out_path)
    except Exception:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
        raise
    return out_path


def generate_all_figures(
    *,
    repo_root: Path,
    summary_path: Path,
    figures_dir: Path,
    manifests_dir: Path,
) -> list[Path]:
    if not summary_path.is_file():
        raise FileNotFoundError(f"Stage-5 summary JSON not found: {summary_path}")
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    configure_style()

    emitted: list[Path] = []
    emitted.extend(make_fig1_mechanistic(summary, figures_dir))
    emitted.extend(make_fig2_confounds(summary, figures_dir))
    emitted.extend(make_fig3_ood_and_ease(summary, figures_dir))
    emitted.extend(make_fig4_esl_fairness(summary, figures_dir))
    emitted.extend(make_fig5_coupling(summary, figures_dir))

    _write_figures_manifest(
        repo_root=repo_root,
        manifests_dir=manifests_dir,
        emitted=emitted,
        mode=str(summary.get("mode", "unknown")),
    )
    return emitted


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate TOPOSHEAR Stage-5 Okabe-Ito publication figures.")
    parser.add_argument("--repo-root", type=Path, default=_REPO_ROOT_DEFAULT)
    parser.add_argument("--summary-json", type=Path, default=None)
    parser.add_argument("--figures-dir", type=Path, default=None)
    parser.add_argument("--manifests-dir", type=Path, default=None)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    repo_root = args.repo_root.resolve()
    summary_path = (args.summary_json or (repo_root / "results" / "stage5_summary.json")).resolve()
    figures_dir = (args.figures_dir or (repo_root / "figures")).resolve()
    manifests_dir = (args.manifests_dir or (repo_root / "manifests")).resolve()

    emitted = generate_all_figures(
        repo_root=repo_root,
        summary_path=summary_path,
        figures_dir=figures_dir,
        manifests_dir=manifests_dir,
    )
    print(
        json.dumps(
            {
                "status": "OK",
                "figures_generated": len(emitted),
                "files": [p.name for p in emitted],
                "manifest_path": str(manifests_dir / "stage5_figures.json"),
            },
            indent=2,
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
