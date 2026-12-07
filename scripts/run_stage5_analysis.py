#!/usr/bin/env python3
"""Stage-5 Offline Statistical Synthesis Engine for TOPOSHEAR.

Supports ``--mode auto|full|honest_negative`` (auto-detecting from
``results/stage0_kill_gate_report.json`` and available Stage 1.5/2/3/4 artifacts):

- ``full`` mode:
  Fits primary ``TOPOSHEAR-LR`` strictly on ``dev_fit`` (``StandardScaler`` +
  inner 5-fold component-GroupKFold L2 ``LogisticRegression``), applies Platt
  calibration on ``calib``, freezes empirical 99th/95th percentile native
  thresholds (8th/40th largest on 800 native human ``calib`` components with
  2-sided 95% Clopper-Pearson CI), evaluates all splits (``eval_raid``,
  ``detectrl_x``, ``eval_slice3``, ``mage``, ``eval_esl``), evaluates ALL 12
  pre-registered Holm-Bonferroni confirmatory contrasts (``C1``-``C12``) with
  conservative IUT, C8 within-slot Bonferroni-2, and Freedman-Lane
  ``s_perp`` cluster permutation, reports disjoint Null-A subsets
  (``|C|,|F|>=31`` AND ``ov_C==ov_F==0``), and scores all secondary backbones,
  zero-shot modes, ablations, and baselines (with ``desklib`` strictly OOD-only
  outside RAID).

- ``honest_negative`` mode:
  Runs complete cluster-valid statistical analysis on all available Stage-0
  pilot + diagnostic artifacts (paired component bootstraps ``B=2000``,
  Obuchowski clustered DeLong, Tier-A residualization, 18-dim ``Null-B``
  attribution R^2, Random-POS Bipartition Null collapse, ``[MASK]`` vs Gibbs
  ``MLM-Infill`` PPL parity & retention, Single-Subword-Only, disjoint Null-A subsets,
  ESL pilot FPR at native thresholds, genre Cohen's d, and cross-backbone
  ``ModernBERT-large`` vs ``RoBERTa-large`` consistency).

Emits strictly text-free JSON/CSV summaries under ``results/`` and a
SHA-256-bound manifest at ``manifests/stage5_analysis.json``.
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

import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

_REPO_ROOT_DEFAULT = Path(__file__).resolve().parent.parent
if (_REPO_ROOT_DEFAULT / "src").is_dir() and str(_REPO_ROOT_DEFAULT / "src") not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT_DEFAULT / "src"))

from toposhear.config import (  # noqa: E402
    CANONICAL_DEPTH_KEYS,
    CORE_36_COLUMNS,
    CORE_OPERATORS,
    DISJOINT_SENSITIVITY_FLOOR,
    GLOBAL_SEED,
    NULL_B_18_COLUMNS,
    NULL_B_CLOUD_KEYS,
    NULL_B_FULL_BUDGET_FLOOR,
    SCHEMA_45_COLUMNS,
    SCHEMA_48_COLUMNS,
)
from toposhear.contracts import feature_code_hash, file_sha256  # noqa: E402
from toposhear.features import (  # noqa: E402
    compute_toposhear_zs0,
    fit_toposhear_zs_sign,
)
from toposhear.stats import (  # noqa: E402
    benjamini_hochberg,
    brier_score,
    c8_bonferroni2_pvalue,
    calibrate_native_thresholds,
    ceiling_saturation,
    clopper_pearson_ci,
    cohens_d,
    compute_auprc,
    compute_auroc,
    compute_fpr_at_threshold,
    compute_sauc_at_fpr,
    compute_tpr_at_threshold,
    debiased_ece,
    fit_locked_2feat_fusion,
    holm_bonferroni,
    iut_pvalue,
    make_component_group_kfold,
    match_iso_ppl_pairs,
    null_b_attribution_test,
    obuchowski_clustered_delong,
    paired_component_bootstrap,
    tier_a_residualized_test,
    tier_b_complementarity_test,
)

TIER_A_COVARIATE_ALIASES: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("word_count", ("word_count",)),
    ("subword_count", ("roberta_subwords", "subword_count", "n_subwords")),
    ("pos_ratio", ("pos_ratio", "content_ratio")),
    ("fertility", ("mean_fertility_rob", "fertility", "mean_fertility")),
    ("masked_surprisal", ("masked_surprisal", "masked_surprisal_mc")),
    ("doc_ppl", ("doc_ppl", "ppl")),
    ("quartile_imbalance", ("quartile_imbalance",)),
)

SHALLOW_COVARIATE_ALIASES: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("word_count", ("word_count",)),
    ("subword_count", ("roberta_subwords", "subword_count")),
    ("pos_ratio", ("pos_ratio", "content_ratio")),
    ("ttr", ("ttr",)),
    ("punct_rate", ("punct_rate",)),
)

SCIENTIFIC_DOMAINS = frozenset({"abstracts", "scientific", "arxiv", "science", "academic"})
CREATIVE_DOMAINS = frozenset({"books", "reviews", "recipes", "creative", "stories", "fiction", "reddit"})
ENCYCLOPEDIC_DOMAINS = frozenset({"wiki", "wikipedia", "encyclopedic"})


# ---------------------------------------------------------------------------
# Serialization & numeric sanitization helpers
# ---------------------------------------------------------------------------


def _json_safe(obj: Any) -> Any:
    """Recursively convert numpy/pandas/non-finite objects into strict JSON values."""
    if obj is None or isinstance(obj, (bool, str)):
        return obj
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        fval = float(obj)
        return fval if math.isfinite(fval) else None
    if isinstance(obj, np.ndarray):
        return [_json_safe(v) for v in obj.tolist()]
    if isinstance(obj, (list, tuple)):
        return [_json_safe(v) for v in obj]
    if isinstance(obj, Mapping):
        return {str(k): _json_safe(v) for k, v in obj.items()}
    return str(obj)


def _atomic_write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(_json_safe(payload), indent=2, sort_keys=True, allow_nan=False) + "\n"
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(text)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_name, path)
    except Exception:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
        raise


def _atomic_write_csv(path: Path, df: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="") as fh:
            df.to_csv(fh, index=False)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_name, path)
    except Exception:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
        raise


def _clean_float_array(values: Any, fill: float = 0.0) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float64)
    return np.nan_to_num(arr, nan=fill, posinf=fill, neginf=fill)


def _first_present_col(df: pd.DataFrame, candidates: Sequence[str]) -> str | None:
    for col in candidates:
        if col in df.columns:
            return col
    return None


def _extract_matrix_by_aliases(
    df: pd.DataFrame,
    aliases: Sequence[tuple[str, tuple[str, ...]]],
) -> tuple[np.ndarray, list[str]]:
    cols: list[np.ndarray] = []
    names: list[str] = []
    for canonical, cands in aliases:
        col = _first_present_col(df, cands)
        if col is not None:
            cols.append(_clean_float_array(df[col].to_numpy(dtype=np.float64)))
            names.append(canonical)
    if not cols:
        return np.zeros((len(df), 1), dtype=np.float64), ["constant_fallback"]
    return np.column_stack(cols), names


def _normalize_null_b_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Normalize both Stage-0 (``nullb_l35_nts_UC``) and Stage-2 (``rho_nts_nullb_l35_UC``) names."""
    out = df.copy()
    for depth in CANONICAL_DEPTH_KEYS:
        for op in CORE_OPERATORS:
            for cloud in NULL_B_CLOUD_KEYS:
                canon = f"nullb_{depth}_{op}_{cloud}"
                alt = f"rho_{op}_nullb_{depth}_{cloud}"
                if canon not in out.columns and alt in out.columns:
                    out[canon] = out[alt]
    return out


def _detect_schema_columns(
    df: pd.DataFrame,
    stage0_report: Mapping[str, Any] | None = None,
    prefix: str = "",
) -> tuple[list[str], str]:
    """Select locked 48-dim or 45-dim TOPOSHEAR schema respecting Stage-0 Gate 2."""
    prefer_48 = True
    if stage0_report is not None:
        locked = str(stage0_report.get("locked_schema_name", "")).upper()
        keep_h1 = stage0_report.get("gates", {}).get("gate2_joint_h1", {}).get("keep_h1_columns")
        if locked == "SCHEMA_45" or keep_h1 is False:
            prefer_48 = False

    c48 = [f"{prefix}{c}" for c in SCHEMA_48_COLUMNS]
    c45 = [f"{prefix}{c}" for c in SCHEMA_45_COLUMNS]
    c36 = [f"{prefix}{c}" for c in CORE_36_COLUMNS]

    if prefer_48 and all(c in df.columns for c in c48):
        return c48, "SCHEMA_48"
    if all(c in df.columns for c in c45):
        return c45, "SCHEMA_45"
    if all(c in df.columns for c in c36):
        return c36, "CORE_36"
    present = [c for c in c48 if c in df.columns]
    return present, f"PARTIAL_{len(present)}"


def _get_metric_shear_cols(df: pd.DataFrame) -> list[str]:
    stage2 = [c for c in df.columns if c.startswith("delta_met_l")]
    if stage2:
        return sorted(stage2)
    return sorted(c for c in df.columns if c.startswith("met_"))


def _get_cpie_cols(df: pd.DataFrame) -> list[str]:
    stage2 = [c for c in df.columns if c.startswith("r_cent_l")]
    if stage2:
        return sorted(stage2)
    return sorted(c for c in df.columns if c.startswith("cpie_"))


def _get_study1_cols(df: pd.DataFrame) -> list[str]:
    c1 = [c for c in df.columns if c.startswith("s1_static_")]
    if c1:
        return sorted(c1)
    return sorted(c for c in df.columns if c.startswith("study1_"))


# ---------------------------------------------------------------------------
# Exact inverse Walsh-Hadamard 2x2 coupling matrix reconstruction
# ---------------------------------------------------------------------------


def reconstruct_2x2_coupling_matrices(
    df: pd.DataFrame,
    *,
    operator: str = "nts",
    prefix: str = "",
) -> dict[str, dict[str, dict[str, float]]]:
    """Reconstruct exact 2x2 coupling matrix ``A_phi^(l) = [[a_CC, a_CF], [a_FC, a_FF]]``.

    Uses exact algebraic inverse of ``walsh_hadamard_2x2``:
        ``a_CC = w1 + 0.5 * (w2 + w3 + w4)``
        ``a_CF = w1 + 0.5 * (w2 - w3 - w4)``
        ``a_FC = w1 + 0.5 * (-w2 + w3 - w4)``
        ``a_FF = w1 + 0.5 * (-w2 - w3 + w4)``
    """
    regimes: dict[str, np.ndarray] = {}
    if "is_ai" in df.columns:
        y = df["is_ai"].astype(int).to_numpy()
        regimes["human"] = y == 0
        regimes["ai"] = y == 1
    if "attack" in df.columns:
        atk = df["attack"].astype(str).str.lower()
        for name in ("clean", "none", "ease", "paraphrase", "synonym", "article_deletion"):
            m = (atk == name).to_numpy()
            if int(m.sum()) >= 5:
                key = "clean" if name == "none" else name
                if key in regimes:
                    regimes[key] = regimes[key] | m
                else:
                    regimes[key] = m
    if "esl_group" in df.columns:
        esl_m = df["esl_group"].astype(str).str.startswith("esl_").to_numpy()
        if int(esl_m.sum()) >= 5:
            regimes["esl"] = esl_m

    out: dict[str, dict[str, dict[str, float]]] = {}
    for depth in CANONICAL_DEPTH_KEYS:
        req = [f"{prefix}w{k}_{depth}_{operator}" for k in (1, 2, 3, 4)]
        if not all(c in df.columns for c in req):
            continue
        w1 = _clean_float_array(df[req[0]].to_numpy())
        w2 = _clean_float_array(df[req[1]].to_numpy())
        w3 = _clean_float_array(df[req[2]].to_numpy())
        w4 = _clean_float_array(df[req[3]].to_numpy())

        a_cc = w1 + 0.5 * (w2 + w3 + w4)
        a_cf = w1 + 0.5 * (w2 - w3 - w4)
        a_fc = w1 + 0.5 * (-w2 + w3 - w4)
        a_ff = w1 + 0.5 * (-w2 - w3 + w4)

        depth_dict: dict[str, dict[str, float]] = {}
        for rname, rmask in regimes.items():
            if int(np.sum(rmask)) == 0:
                continue
            depth_dict[rname] = {
                "n": int(np.sum(rmask)),
                "a_CC": float(np.mean(a_cc[rmask])),
                "a_CF": float(np.mean(a_cf[rmask])),
                "a_FC": float(np.mean(a_fc[rmask])),
                "a_FF": float(np.mean(a_ff[rmask])),
                "sigma_cross": float(np.mean(a_fc[rmask] - a_cf[rmask])),
                "gamma_couple": float(np.mean(-w4[rmask])),
            }
        out[depth] = depth_dict
    return out


# ---------------------------------------------------------------------------
# Leak-free Model Fitting (dev_fit LR + calib Platt + frozen thresholds; OOF LR)
# ---------------------------------------------------------------------------


def fit_dev_lr_and_platt_calib(
    X_all: np.ndarray,
    y_all: np.ndarray,
    comps_all: np.ndarray,
    dev_mask: np.ndarray,
    calib_mask: np.ndarray,
    calib_native_mask: np.ndarray,
    *,
    seed: int = GLOBAL_SEED,
) -> dict[str, Any]:
    """Fit StandardScaler + inner 5-fold component-GroupKFold L2 LR strictly on ``dev_fit``,
    apply Platt scaling on ``calib``, and freeze empirical 99th/95th native thresholds."""
    X_clean = _clean_float_array(X_all)
    X_dev = X_clean[dev_mask]
    y_dev = y_all[dev_mask].astype(int)
    c_dev = comps_all[dev_mask]

    scaler = StandardScaler()
    X_dev_s = scaler.fit_transform(X_dev)
    X_all_s = scaler.transform(X_clean)

    pos_comps = int(len(set(c_dev[y_dev == 1])))
    neg_comps = int(len(set(c_dev[y_dev == 0])))
    n_inner = min(5, pos_comps, neg_comps)
    c_grid = np.logspace(-3, 2, 10)
    best_c = 1.0

    if n_inner >= 2:
        folds = make_component_group_kfold(c_dev, y_dev, n_splits=n_inner, seed=seed)
        best_loss = float("inf")
        for c_val in c_grid:
            fold_losses: list[float] = []
            for tr, va in folds:
                clf_i = LogisticRegression(C=float(c_val), solver="lbfgs", max_iter=1000, random_state=seed)
                clf_i.fit(X_dev_s[tr], y_dev[tr])
                p_va = np.clip(clf_i.predict_proba(X_dev_s[va])[:, 1], 1e-12, 1.0 - 1e-12)
                yv = y_dev[va].astype(np.float64)
                loss = float(-np.mean(yv * np.log(p_va) + (1.0 - yv) * np.log(1.0 - p_va)))
                fold_losses.append(loss)
            mean_loss = float(np.mean(fold_losses))
            if mean_loss < best_loss:
                best_loss = mean_loss
                best_c = float(c_val)

    clf = LogisticRegression(C=best_c, solver="lbfgs", max_iter=1000, random_state=seed)
    clf.fit(X_dev_s, y_dev)
    raw_logits = clf.decision_function(X_all_s).astype(np.float64)

    # Platt calibration strictly on disjoint calib
    cal_logits = raw_logits[calib_mask]
    cal_y = y_all[calib_mask].astype(int)
    if len(np.unique(cal_y)) >= 2:
        platt = LogisticRegression(C=1e4, solver="lbfgs", max_iter=1000, random_state=seed)
        platt.fit(cal_logits.reshape(-1, 1), cal_y)
        platt_a = float(platt.coef_[0, 0])
        platt_b = float(platt.intercept_[0])
        if platt_a <= 0.0:
            # Preserve orientation of the dev_fit logit strictly
            platt_a, platt_b = 1.0, 0.0
    else:
        platt_a, platt_b = 1.0, 0.0

    cal_scaled_logits = platt_a * raw_logits + platt_b
    probs = expit(np.clip(cal_scaled_logits, -35.0, 35.0))
    thresholds = calibrate_native_thresholds(cal_scaled_logits[calib_native_mask])

    return {
        "best_c": best_c,
        "platt_a": platt_a,
        "platt_b": platt_b,
        "raw_logits": raw_logits,
        "scores": cal_scaled_logits,
        "probs": probs,
        "thresholds": thresholds,
    }


def fit_oof_lr(
    X: np.ndarray,
    y: np.ndarray,
    comps: np.ndarray,
    folds: Sequence[tuple[np.ndarray, np.ndarray]],
    *,
    X_extra: np.ndarray | None = None,
    seed: int = GLOBAL_SEED,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None, np.ndarray | None]:
    """5-fold component-GroupKFold OOF L2 LR (with optional extra-set prediction from full fit)."""
    X_clean = _clean_float_array(X)
    oof_logits = np.zeros(len(y), dtype=np.float64)
    c_grid = (0.01, 0.1, 1.0, 10.0)
    chosen_cs: list[float] = []

    for f_idx, (tr, va) in enumerate(folds):
        scaler = StandardScaler()
        x_tr = scaler.fit_transform(X_clean[tr])
        x_va = scaler.transform(X_clean[va])

        tr_c = comps[tr]
        tr_y = y[tr].astype(int)
        pos_c = int(len(set(tr_c[tr_y == 1])))
        neg_c = int(len(set(tr_c[tr_y == 0])))
        n_in = min(3, pos_c, neg_c)
        best_c = 1.0
        if n_in >= 2:
            in_folds = make_component_group_kfold(tr_c, tr_y, n_splits=n_in, seed=seed + 37 + f_idx)
            best_loss = float("inf")
            for c_val in c_grid:
                losses = []
                for itr, iva in in_folds:
                    clf_i = LogisticRegression(C=float(c_val), solver="lbfgs", max_iter=1000, random_state=seed)
                    clf_i.fit(x_tr[itr], tr_y[itr])
                    p_iva = np.clip(clf_i.predict_proba(x_tr[iva])[:, 1], 1e-12, 1.0 - 1e-12)
                    yv = tr_y[iva].astype(np.float64)
                    losses.append(float(-np.mean(yv * np.log(p_iva) + (1.0 - yv) * np.log(1.0 - p_iva))))
                ml = float(np.mean(losses))
                if ml < best_loss:
                    best_loss = ml
                    best_c = float(c_val)
        chosen_cs.append(best_c)
        clf = LogisticRegression(C=best_c, solver="lbfgs", max_iter=1000, random_state=seed)
        clf.fit(x_tr, tr_y)
        oof_logits[va] = clf.decision_function(x_va)

    oof_probs = expit(np.clip(oof_logits, -35.0, 35.0))
    if X_extra is None:
        return oof_logits, oof_probs, None, None

    med_c = float(np.median(chosen_cs)) if chosen_cs else 1.0
    sc_full = StandardScaler()
    clf_full = LogisticRegression(C=med_c, solver="lbfgs", max_iter=1000, random_state=seed)
    clf_full.fit(sc_full.fit_transform(X_clean), y.astype(int))
    extra_logits = clf_full.decision_function(sc_full.transform(_clean_float_array(X_extra))).astype(np.float64)
    extra_probs = expit(np.clip(extra_logits, -35.0, 35.0))
    return oof_logits, oof_probs, extra_logits, extra_probs


def calibrate_scalar_detector(
    scores: np.ndarray,
    y_all: np.ndarray,
    calib_mask: np.ndarray,
    calib_native_mask: np.ndarray,
    *,
    expected_sign: int | None = None,
    dev_mask: np.ndarray | None = None,
    seed: int = GLOBAL_SEED,
) -> dict[str, Any]:
    """Orient (if sign not fixed), Platt-calibrate on ``calib``, and freeze native thresholds."""
    s = _clean_float_array(scores)
    sign = 1
    if expected_sign is not None:
        sign = 1 if expected_sign >= 0 else -1
    elif dev_mask is not None and int(np.sum(dev_mask)) >= 10:
        yd = y_all[dev_mask].astype(int)
        if len(np.unique(yd)) == 2 and compute_auroc(yd, s[dev_mask]) < 0.5:
            sign = -1
    s_oriented = sign * s

    cal_s = s_oriented[calib_mask]
    cal_y = y_all[calib_mask].astype(int)
    if len(np.unique(cal_y)) >= 2 and float(np.std(cal_s)) > 1e-12:
        sc = StandardScaler()
        platt = LogisticRegression(C=1e4, solver="lbfgs", max_iter=1000, random_state=seed)
        platt.fit(sc.fit_transform(cal_s.reshape(-1, 1)), cal_y)
        probs = platt.predict_proba(sc.transform(s_oriented.reshape(-1, 1)))[:, 1]
    else:
        mu = float(np.mean(cal_s)) if cal_s.size else 0.0
        sd = float(np.std(cal_s)) if cal_s.size else 1.0
        probs = expit(np.clip((s_oriented - mu) / max(sd, 1e-8), -35.0, 35.0))

    thresholds = calibrate_native_thresholds(s_oriented[calib_native_mask])
    return {
        "sign": sign,
        "scores": s_oriented,
        "probs": probs,
        "thresholds": thresholds,
    }


def evaluate_detector_on_subset(
    y: np.ndarray,
    scores: np.ndarray,
    probs: np.ndarray | None,
    comps: np.ndarray,
    thresholds: Mapping[str, Any],
    *,
    bootstrap_b: int = 2000,
    seed: int = GLOBAL_SEED,
    compute_cis: bool = True,
) -> dict[str, Any]:
    """Compute complete metrics & cluster bootstrap 95% CIs on a binary evaluation subset."""
    y_i = np.asarray(y, dtype=int)
    s = _clean_float_array(scores)
    n_pos = int(np.sum(y_i == 1))
    n_neg = int(np.sum(y_i == 0))
    if n_pos == 0 or n_neg == 0:
        return {
            "n": int(y_i.size),
            "n_pos": n_pos,
            "n_neg": n_neg,
            "auroc": None,
            "auprc": None,
            "sauc_1pct": None,
            "tpr_1pct": None,
            "fpr_1pct": None,
            "tpr_5pct": None,
            "fpr_5pct": None,
        }

    tau1 = float(thresholds["tau_1pct"])
    tau5 = float(thresholds["tau_5pct"])
    auroc = compute_auroc(y_i, s)
    auprc = compute_auprc(y_i, s)
    sauc1 = compute_sauc_at_fpr(y_i, s, max_fpr=0.01)
    tpr1 = compute_tpr_at_threshold(y_i, s, tau1)
    fpr1 = compute_fpr_at_threshold(y_i, s, tau1)
    tpr5 = compute_tpr_at_threshold(y_i, s, tau5)
    fpr5 = compute_fpr_at_threshold(y_i, s, tau5)

    res: dict[str, Any] = {
        "n": int(y_i.size),
        "n_pos": n_pos,
        "n_neg": n_neg,
        "auroc": auroc,
        "auprc": auprc,
        "sauc_1pct": sauc1,
        "tpr_1pct": tpr1,
        "fpr_1pct": fpr1,
        "tpr_5pct": tpr5,
        "fpr_5pct": fpr5,
        "tau_1pct": tau1,
        "tau_5pct": tau5,
    }
    if probs is not None:
        p = np.clip(_clean_float_array(probs, fill=0.5), 0.0, 1.0)
        res["debiased_ece"] = debiased_ece(y_i, p, n_bins=15)
        res["brier"] = brier_score(y_i, p)
        res["saturation"] = ceiling_saturation(p)

    if compute_cis and len(set(comps)) >= 4 and bootstrap_b >= 20:
        # Cluster bootstrap CI on single-detector AUROC and sAUC@1% via paired bootstrap vs constant zero
        zeros = np.zeros_like(s)
        b_auc = paired_component_bootstrap(
            comps, y_i, s, zeros, lambda yt, sc: compute_auroc(yt, sc) if np.std(sc) > 0 else 0.0,
            B=bootstrap_b, seed=seed,
        )
        b_sauc = paired_component_bootstrap(
            comps,
            y_i,
            s,
            zeros,
            lambda yt, sc: compute_sauc_at_fpr(yt, sc, max_fpr=0.01) if np.std(sc) > 0 else 0.0,
            B=bootstrap_b,
            seed=seed + 1,
        )
        b_tpr1 = paired_component_bootstrap(
            comps,
            y_i,
            s,
            zeros,
            lambda yt, sc: compute_tpr_at_threshold(yt, sc, tau1) if np.std(sc) > 0 else 0.0,
            B=bootstrap_b,
            seed=seed + 2,
        )
        res["auroc_ci95"] = [b_auc["ci_lower"], b_auc["ci_upper"]]
        res["sauc_1pct_ci95"] = [b_sauc["ci_lower"], b_sauc["ci_upper"]]
        res["tpr_1pct_ci95"] = [b_tpr1["ci_lower"], b_tpr1["ci_upper"]]
        res["bootstrap_invalid_frac"] = max(
            float(b_auc["invalid_fraction"]),
            float(b_sauc["invalid_fraction"]),
            float(b_tpr1["invalid_fraction"]),
        )
    return res


def _safe_delong(
    comps: np.ndarray,
    y: np.ndarray,
    sa: np.ndarray,
    sb: np.ndarray,
) -> dict[str, Any]:
    try:
        return obuchowski_clustered_delong(comps, y, _clean_float_array(sa), _clean_float_array(sb))
    except Exception as exc:
        return {"error": str(exc), "p_two_sided": 1.0, "p_one_sided_gt": 1.0, "delta": 0.0}


def _safe_bootstrap_diff(
    comps: np.ndarray,
    y: np.ndarray,
    sa: np.ndarray,
    sb: np.ndarray,
    metric_fn: Any,
    *,
    bootstrap_b: int,
    seed: int,
) -> dict[str, Any]:
    try:
        return paired_component_bootstrap(
            comps, y, _clean_float_array(sa), _clean_float_array(sb), metric_fn, B=bootstrap_b, seed=seed
        )
    except Exception as exc:
        return {
            "error": str(exc),
            "point_delta": 0.0,
            "ci_lower": None,
            "ci_upper": None,
            "p_two_sided": 1.0,
            "p_one_sided_gt": 1.0,
            "inference_blocked": True,
        }


# ---------------------------------------------------------------------------
# Genre Cohen's d, ESL Fairness & Iso-PPL Helpers
# ---------------------------------------------------------------------------


def compute_genre_cohens_d(
    df: pd.DataFrame,
    score_vec: np.ndarray,
    *,
    human_only: bool = True,
) -> dict[str, Any]:
    """Compute scientific-vs-creative (and encyclopedic) genre Cohen's d."""
    if "domain" not in df.columns:
        return {"available": False, "abs_d_sci_vs_creative": None}
    dom = df["domain"].astype(str).str.lower()
    base_mask = (df["is_ai"].astype(int) == 0) if (human_only and "is_ai" in df.columns) else pd.Series(True, index=df.index)
    sci_m = (base_mask & dom.isin(SCIENTIFIC_DOMAINS)).to_numpy()
    cre_m = (base_mask & dom.isin(CREATIVE_DOMAINS)).to_numpy()
    enc_m = (base_mask & dom.isin(ENCYCLOPEDIC_DOMAINS)).to_numpy()
    s = _clean_float_array(score_vec)

    if int(sci_m.sum()) < 2 or int(cre_m.sum()) < 2:
        # Fallback: top-2 most populated domains
        counts = dom[base_mask].value_counts()
        if len(counts) >= 2 and int(counts.iloc[1]) >= 2:
            d1, d2 = str(counts.index[0]), str(counts.index[1])
            g1 = s[(base_mask & (dom == d1)).to_numpy()]
            g2 = s[(base_mask & (dom == d2)).to_numpy()]
            d_val = cohens_d(g1, g2)
            return {
                "available": True,
                "pair": f"{d1}_vs_{d2}",
                "n_a": int(g1.size),
                "n_b": int(g2.size),
                "d_sci_vs_creative": d_val,
                "abs_d_sci_vs_creative": abs(d_val),
            }
        return {"available": False, "abs_d_sci_vs_creative": None}

    d_sc = cohens_d(s[sci_m], s[cre_m])
    res: dict[str, Any] = {
        "available": True,
        "pair": "scientific_vs_creative",
        "n_sci": int(sci_m.sum()),
        "n_creative": int(cre_m.sum()),
        "d_sci_vs_creative": d_sc,
        "abs_d_sci_vs_creative": abs(d_sc),
    }
    if int(enc_m.sum()) >= 2:
        d_se = cohens_d(s[sci_m], s[enc_m])
        res["d_sci_vs_encyclopedic"] = d_se
        res["abs_d_sci_vs_encyclopedic"] = abs(d_se)
    return res


def evaluate_esl_fairness(
    df: pd.DataFrame,
    detector_scores: Mapping[str, np.ndarray],
    detector_thresholds: Mapping[str, Mapping[str, Any]],
    *,
    native_eval_mask: np.ndarray | None = None,
    ai_eval_mask: np.ndarray | None = None,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Evaluate pooled & per-corpus ESL FPR at frozen native tau_1pct/tau_5pct,
    paired native-edit drift, and Iso-PPL ESL-vs-AI separation."""
    esl_group = df["esl_group"].astype(str) if "esl_group" in df.columns else pd.Series("", index=df.index)
    source_s = df["source"].astype(str).str.lower() if "source" in df.columns else pd.Series("", index=df.index)
    is_ai = df["is_ai"].astype(int).to_numpy()

    raw_esl_mask = ((esl_group == "esl_raw") & (is_ai == 0)).to_numpy()
    if int(raw_esl_mask.sum()) == 0 and "split" in df.columns:
        raw_esl_mask = ((df["split"].astype(str) == "eval_esl") & (is_ai == 0) & (esl_group != "esl_edited")).to_numpy()
    edited_esl_mask = ((esl_group == "esl_edited") & (is_ai == 0)).to_numpy()

    if native_eval_mask is None:
        native_eval_mask = ((is_ai == 0) & (~raw_esl_mask) & (~edited_esl_mask)).to_numpy()
    if ai_eval_mask is None:
        ai_eval_mask = (is_ai == 1)

    ppl_col = _first_present_col(df, ("doc_ppl", "ppl"))
    iso_match: dict[str, Any] = {"n_iso": 0}
    iso_esl_global_idx = np.empty(0, dtype=np.int64)
    iso_ai_global_idx = np.empty(0, dtype=np.int64)
    if ppl_col is not None and int(raw_esl_mask.sum()) >= 5 and int(ai_eval_mask.sum()) >= 5:
        esl_idx_all = np.flatnonzero(raw_esl_mask)
        ai_idx_all = np.flatnonzero(ai_eval_mask)
        esl_ppls = _clean_float_array(df[ppl_col].to_numpy()[esl_idx_all])
        ai_ppls = _clean_float_array(df[ppl_col].to_numpy()[ai_idx_all])
        iso_match = match_iso_ppl_pairs(esl_ppls, ai_ppls, max_delta_ppl=0.5)
        iso_esl_global_idx = esl_idx_all[iso_match["esl_indices"]]
        iso_ai_global_idx = ai_idx_all[iso_match["ai_indices"]]

    # Paired raw-vs-edited ESL alignment (W&I+LOCNESS)
    paired_raw_idx: list[int] = []
    paired_ed_idx: list[int] = []
    if int(edited_esl_mask.sum()) > 0 and "pair_id" in df.columns:
        raw_by_pair: dict[str, int] = {}
        for i in np.flatnonzero(raw_esl_mask):
            pid = str(df["pair_id"].iloc[i])
            if pid:
                raw_by_pair[pid] = int(i)
        for j in np.flatnonzero(edited_esl_mask):
            pid = str(df["pair_id"].iloc[j])
            if pid in raw_by_pair:
                paired_raw_idx.append(raw_by_pair[pid])
                paired_ed_idx.append(int(j))

    summary_by_det: dict[str, Any] = {}
    csv_rows: list[dict[str, Any]] = []
    esl_sources = sorted(set(source_s.iloc[np.flatnonzero(raw_esl_mask)].tolist())) if int(raw_esl_mask.sum()) else []

    for det_name, s_vec in detector_scores.items():
        if det_name not in detector_thresholds:
            continue
        s = _clean_float_array(s_vec)
        tau1 = float(detector_thresholds[det_name]["tau_1pct"])
        tau5 = float(detector_thresholds[det_name]["tau_5pct"])

        n_nat = int(np.sum(native_eval_mask))
        k_nat_1 = int(np.sum(s[native_eval_mask] >= tau1)) if n_nat else 0
        fpr_nat_1 = float(k_nat_1 / n_nat) if n_nat else None

        n_raw = int(np.sum(raw_esl_mask))
        k_raw_1 = int(np.sum(s[raw_esl_mask] >= tau1)) if n_raw else 0
        k_raw_5 = int(np.sum(s[raw_esl_mask] >= tau5)) if n_raw else 0
        fpr_raw_1 = float(k_raw_1 / n_raw) if n_raw else None
        fpr_raw_5 = float(k_raw_5 / n_raw) if n_raw else None
        cp_1s_upper = clopper_pearson_ci(k_raw_1, n_raw, alpha=0.05, one_sided_upper=True)[1] if n_raw else None
        cp_2s = clopper_pearson_ci(k_raw_1, n_raw, alpha=0.05, one_sided_upper=False) if n_raw else (None, None)
        delta_esl_vs_nat = (fpr_raw_1 - fpr_nat_1) if (fpr_raw_1 is not None and fpr_nat_1 is not None) else None

        # Paired native-edit drift
        edit_drift = None
        fpr_pair_raw = None
        fpr_pair_ed = None
        if paired_raw_idx:
            fpr_pair_raw = float(np.mean(s[paired_raw_idx] >= tau1))
            fpr_pair_ed = float(np.mean(s[paired_ed_idx] >= tau1))
            edit_drift = float(abs(fpr_pair_ed - fpr_pair_raw))

        # Per-corpus breakdown
        per_corpus: dict[str, Any] = {}
        for src in esl_sources:
            cm = raw_esl_mask & (source_s == src).to_numpy()
            nc = int(np.sum(cm))
            if nc == 0:
                continue
            kc1 = int(np.sum(s[cm] >= tau1))
            ci2 = clopper_pearson_ci(kc1, nc, alpha=0.05, one_sided_upper=False)
            ci1u = clopper_pearson_ci(kc1, nc, alpha=0.05, one_sided_upper=True)[1]
            per_corpus[src] = {
                "n": nc,
                "fp_1pct": kc1,
                "fpr_1pct": float(kc1 / nc),
                "cp_ci95": [ci2[0], ci2[1]],
                "cp_one_sided_95_upper": ci1u,
            }
            csv_rows.append(
                {
                    "detector": det_name,
                    "cohort": f"esl_raw_{src}",
                    "n": nc,
                    "fp_at_tau1": kc1,
                    "fpr_at_tau1": round(float(kc1 / nc), 6),
                    "cp_95_lower": round(ci2[0], 6),
                    "cp_95_upper": round(ci2[1], 6),
                    "cp_one_sided_95_upper": round(ci1u, 6),
                    "paired_edit_drift": None,
                    "iso_ppl_auroc": None,
                    "iso_ppl_n_pairs": None,
                }
            )

        # Iso-PPL ESL-vs-AI AUROC
        iso_auroc = None
        if iso_esl_global_idx.size >= 5:
            y_iso = np.concatenate([np.zeros(iso_esl_global_idx.size, dtype=int), np.ones(iso_ai_global_idx.size, dtype=int)])
            s_iso = np.concatenate([s[iso_esl_global_idx], s[iso_ai_global_idx]])
            iso_auroc = compute_auroc(y_iso, s_iso)

        summary_by_det[det_name] = {
            "n_native_eval": n_nat,
            "native_fpr_1pct": fpr_nat_1,
            "n_esl_raw_pooled": n_raw,
            "esl_raw_fp_1pct": k_raw_1,
            "esl_raw_fpr_1pct": fpr_raw_1,
            "esl_raw_fpr_5pct": fpr_raw_5,
            "esl_raw_cp_ci95": [cp_2s[0], cp_2s[1]],
            "esl_raw_cp_one_sided_95_upper": cp_1s_upper,
            "delta_fpr_esl_vs_native": delta_esl_vs_nat,
            "n_paired_edits": len(paired_raw_idx),
            "paired_raw_fpr_1pct": fpr_pair_raw,
            "paired_edited_fpr_1pct": fpr_pair_ed,
            "paired_edit_drift": edit_drift,
            "per_corpus": per_corpus,
            "iso_ppl_n_pairs": int(iso_esl_global_idx.size),
            "iso_ppl_auroc": iso_auroc,
        }
        csv_rows.append(
            {
                "detector": det_name,
                "cohort": "esl_raw_pooled",
                "n": n_raw,
                "fp_at_tau1": k_raw_1,
                "fpr_at_tau1": round(fpr_raw_1, 6) if fpr_raw_1 is not None else None,
                "cp_95_lower": round(cp_2s[0], 6) if cp_2s[0] is not None else None,
                "cp_95_upper": round(cp_2s[1], 6) if cp_2s[1] is not None else None,
                "cp_one_sided_95_upper": round(cp_1s_upper, 6) if cp_1s_upper is not None else None,
                "paired_edit_drift": round(edit_drift, 6) if edit_drift is not None else None,
                "iso_ppl_auroc": round(iso_auroc, 6) if iso_auroc is not None else None,
                "iso_ppl_n_pairs": int(iso_esl_global_idx.size),
            }
        )

    return (
        {
            "detectors": summary_by_det,
            "iso_ppl_matching": {
                "n_iso": int(iso_esl_global_idx.size),
                "max_delta_ppl": float(iso_match.get("max_delta_ppl", 0.0)),
                "mean_delta_ppl": float(iso_match.get("mean_delta_ppl", 0.0)),
                "method": iso_match.get("method", "none"),
                "esl_indices": iso_esl_global_idx,
                "ai_indices": iso_ai_global_idx,
            },
        },
        csv_rows,
    )


# ---------------------------------------------------------------------------
# Split classification & mode auto-detection
# ---------------------------------------------------------------------------


def assign_eval_buckets(df: pd.DataFrame) -> pd.Series:
    """Map rows onto canonical splits: dev_fit, calib, eval_raid, detectrl_x, eval_slice3, mage, eval_esl."""
    split_s = df["split"].astype(str).str.lower() if "split" in df.columns else pd.Series("", index=df.index)
    src_s = df["source"].astype(str).str.lower() if "source" in df.columns else pd.Series("", index=df.index)
    slice_s = df["slice"].astype(str).str.lower() if "slice" in df.columns else pd.Series("", index=df.index)

    buckets: list[str] = []
    for sp, sr, sl in zip(split_s.tolist(), src_s.tolist(), slice_s.tolist(), strict=True):
        if sp in ("dev_fit", "calib", "eval_raid", "detectrl_x", "eval_slice3", "mage", "eval_esl"):
            buckets.append(sp)
        elif sp == "eval_ood" or sp == "ood":
            if "detectrl" in sr:
                buckets.append("detectrl_x")
            elif "mage" in sr:
                buckets.append("mage")
            else:
                buckets.append("eval_slice3")
        elif "detectrl" in sr:
            buckets.append("detectrl_x")
        elif "mage" in sr:
            buckets.append("mage")
        elif "slice3" in sl or "fresh" in sl or "slice3" in sr or "fresh" in sr:
            buckets.append("eval_slice3")
        elif sr in ("wi_locness", "ellipse", "persuade"):
            buckets.append("eval_esl")
        else:
            buckets.append(sp or "eval_raid")
    return pd.Series(buckets, index=df.index)


def detect_mode(
    requested_mode: str,
    *,
    data_dir: Path,
    results_dir: Path,
) -> tuple[str, dict[str, Any]]:
    """Auto-detect ``full`` vs ``honest_negative`` from Stage-0 kill-gate & available artifacts."""
    kill_path = results_dir / "stage0_kill_gate_report.json"
    stage0_report: dict[str, Any] | None = None
    if kill_path.is_file():
        stage0_report = json.loads(kill_path.read_text(encoding="utf-8"))

    has_full_stage2 = (
        (data_dir / "spine_manifest.parquet").is_file()
        and (results_dir / "stage2" / "modernbert-large_mask.parquet").is_file()
    )
    has_pilot = (
        (results_dir / "stage0_pilot_manifest.parquet").is_file()
        and (results_dir / "b0_4_modernbert_pilot.parquet").is_file()
    )

    info: dict[str, Any] = {
        "requested_mode": requested_mode,
        "stage0_report_present": stage0_report is not None,
        "stage0_decision": stage0_report.get("decision") if stage0_report else None,
        "stage0_overall_pass": stage0_report.get("overall_pass") if stage0_report else None,
        "has_full_stage2": has_full_stage2,
        "has_pilot": has_pilot,
    }

    if requested_mode in ("full", "honest_negative"):
        info["resolved_mode"] = requested_mode
        return requested_mode, info

    if stage0_report is not None:
        overall = stage0_report.get("overall_pass")
        decision = str(stage0_report.get("decision", "")).upper()
        if overall is False or "NO_GO" in decision or "HONEST_NEGATIVE" in decision:
            info["resolved_mode"] = "honest_negative"
            return "honest_negative", info
    if has_full_stage2:
        info["resolved_mode"] = "full"
        return "full", info
    if has_pilot:
        info["resolved_mode"] = "honest_negative"
        return "honest_negative", info

    raise FileNotFoundError(
        f"Cannot auto-detect Stage-5 mode: neither full Stage-2 outputs nor Stage-0 pilot "
        f"artifacts were found under {results_dir} / {data_dir}."
    )


# ---------------------------------------------------------------------------
# FULL MODE PIPELINE (Stages 1.5 + 2 + 3 + 4 -> Holm M=12 & Complete Tables)
# ---------------------------------------------------------------------------


def _merge_if_exists(base: pd.DataFrame, path: Path, *, suffix: str = "") -> pd.DataFrame:
    if not path.is_file():
        return base
    other = pd.read_parquet(path)
    if "doc_id" not in other.columns:
        return base
    other = other.copy()
    other["doc_id"] = other["doc_id"].astype(str)
    other = other.drop_duplicates(subset=["doc_id"], keep="last")
    if suffix:
        rename_map = {c: f"{suffix}{c}" for c in other.columns if c != "doc_id"}
        other = other.rename(columns=rename_map)
    dup_cols = [c for c in other.columns if c != "doc_id" and c in base.columns]
    if dup_cols:
        other = other.drop(columns=dup_cols)
    return base.merge(other, on="doc_id", how="left")


def run_full_analysis(
    *,
    repo_root: Path,
    data_dir: Path,
    results_dir: Path,
    manifests_dir: Path,
    bootstrap_b: int,
    n_permutations: int,
    seed: int,
    mode_info: Mapping[str, Any],
) -> dict[str, Any]:
    spine_path = data_dir / "spine_manifest.parquet"
    mb_mask_path = results_dir / "stage2" / "modernbert-large_mask.parquet"
    if not spine_path.is_file():
        raise FileNotFoundError(f"Missing full spine manifest: {spine_path}")
    if not mb_mask_path.is_file():
        raise FileNotFoundError(f"Missing primary Stage-2 ModernBERT-large parquet: {mb_mask_path}")

    kill_path = results_dir / "stage0_kill_gate_report.json"
    stage0_report = json.loads(kill_path.read_text(encoding="utf-8")) if kill_path.is_file() else None

    df = pd.read_parquet(spine_path).copy()
    df["doc_id"] = df["doc_id"].astype(str)
    df = df.drop_duplicates(subset=["doc_id"], keep="last").sort_values("doc_id").reset_index(drop=True)

    # Merge Stage 1.5, Stage 2 primary, Stage 3 baselines
    df = _merge_if_exists(df, results_dir / "stage1_5" / "qwen25_1p5b_scores.parquet")
    df = _merge_if_exists(df, results_dir / "stage1_5" / "qwen25_1p5b_cpd_k1.parquet")
    df = _merge_if_exists(df, mb_mask_path)
    df = _merge_if_exists(df, results_dir / "stage2" / "modernbert-large_gibbs.parquet", suffix="infill_")
    df = _merge_if_exists(df, results_dir / "stage3" / "falcon7b_scores.parquet")
    df = _merge_if_exists(df, results_dir / "stage3" / "sup_modernbert-large_3seed.parquet")
    df = _merge_if_exists(df, results_dir / "stage3" / "sup_deberta-v3-large_3seed.parquet")
    df = _merge_if_exists(df, results_dir / "stage3" / "geometric_phd_study1.parquet")
    df = _merge_if_exists(df, results_dir / "stage3" / "desklib_v101_scores.parquet")
    df = _normalize_null_b_columns(df)

    df["eval_bucket"] = assign_eval_buckets(df)
    y_all = df["is_ai"].astype(int).to_numpy()
    comps_all = df["component_id"].astype(str).to_numpy()

    dev_mask = (df["eval_bucket"] == "dev_fit").to_numpy()
    calib_mask = (df["eval_bucket"] == "calib").to_numpy()
    calib_native_mask = calib_mask & (y_all == 0)

    eval_raid_mask = (df["eval_bucket"] == "eval_raid").to_numpy()
    detectrl_mask = (df["eval_bucket"] == "detectrl_x").to_numpy()
    slice3_mask = (df["eval_bucket"] == "eval_slice3").to_numpy()
    mage_mask = (df["eval_bucket"] == "mage").to_numpy()
    eval_esl_mask = (df["eval_bucket"] == "eval_esl").to_numpy()
    eval_ood_mask = detectrl_mask | slice3_mask | mage_mask
    eval_all_mask = eval_raid_mask | eval_ood_mask

    schema_cols, schema_name = _detect_schema_columns(df, stage0_report)
    if not schema_cols:
        raise ValueError("No TOPOSHEAR schema columns found in modernbert-large_mask.parquet")

    # 1. Fit primary TOPOSHEAR-LR on dev_fit + Platt calibrate on calib + freeze native tau_1pct/tau_5pct
    primary_fit = fit_dev_lr_and_platt_calib(
        df[schema_cols].to_numpy(dtype=np.float64),
        y_all,
        comps_all,
        dev_mask,
        calib_mask,
        calib_native_mask,
        seed=seed,
    )

    detector_fits: dict[str, dict[str, Any]] = {"TOPOSHEAR-LR": primary_fit}

    # Core-36 ablation
    if all(c in df.columns for c in CORE_36_COLUMNS):
        detector_fits["TOPOSHEAR-LR-Core36"] = fit_dev_lr_and_platt_calib(
            df[list(CORE_36_COLUMNS)].to_numpy(dtype=np.float64),
            y_all,
            comps_all,
            dev_mask,
            calib_mask,
            calib_native_mask,
            seed=seed,
        )

    # Zero-shot modes (TOPOSHEAR-ZS-0 & TOPOSHEAR-ZS-Sign)
    if all(f"w2_{d}_nts" in df.columns and f"w3_{d}_nts" in df.columns for d in CANONICAL_DEPTH_KEYS):
        zs0_scores = compute_toposhear_zs0(df, calib_native_mask)
        detector_fits["TOPOSHEAR-ZS-0"] = calibrate_scalar_detector(
            zs0_scores, y_all, calib_mask, calib_native_mask, expected_sign=1, seed=seed
        )
        zs_sign_res = fit_toposhear_zs_sign(df, dev_mask, y_all, calib_native_mask)
        detector_fits["TOPOSHEAR-ZS-Sign"] = calibrate_scalar_detector(
            zs_sign_res["scores"], y_all, calib_mask, calib_native_mask, expected_sign=1, seed=seed
        )
        detector_fits["TOPOSHEAR-ZS-Sign"]["signs"] = zs_sign_res["signs"]

    # Gibbs MLM-Infill on ModernBERT-large
    infill_cols = [f"infill_{c}" for c in schema_cols if f"infill_{c}" in df.columns]
    if len(infill_cols) == len(schema_cols):
        detector_fits["TOPOSHEAR-LR-MLM-Infill"] = fit_dev_lr_and_platt_calib(
            df[infill_cols].to_numpy(dtype=np.float64),
            y_all,
            comps_all,
            dev_mask,
            calib_mask,
            calib_native_mask,
            seed=seed,
        )

    # Mechanistic controls (Metric-Shear-Only, Study-4 POS-Centroid CPI-E, Study-1 Static PH, Shallow POS LR)
    met_cols = _get_metric_shear_cols(df)
    if met_cols:
        detector_fits["Metric-Shear-Only"] = fit_dev_lr_and_platt_calib(
            df[met_cols].to_numpy(dtype=np.float64),
            y_all,
            comps_all,
            dev_mask,
            calib_mask,
            calib_native_mask,
            seed=seed,
        )

    cpie_cols = _get_cpie_cols(df)
    if cpie_cols:
        detector_fits["Study4-POS-Centroid-CPI-E"] = fit_dev_lr_and_platt_calib(
            df[cpie_cols].to_numpy(dtype=np.float64),
            y_all,
            comps_all,
            dev_mask,
            calib_mask,
            calib_native_mask,
            seed=seed,
        )

    s1_cols = _get_study1_cols(df)
    if s1_cols:
        detector_fits["Study1-Static-PH"] = fit_dev_lr_and_platt_calib(
            df[s1_cols].to_numpy(dtype=np.float64),
            y_all,
            comps_all,
            dev_mask,
            calib_mask,
            calib_native_mask,
            seed=seed,
        )

    z_shallow, shallow_names = _extract_matrix_by_aliases(df, SHALLOW_COVARIATE_ALIASES)
    if shallow_names != ["constant_fallback"]:
        detector_fits["Shallow-POS-Stylometric-LR"] = fit_dev_lr_and_platt_calib(
            z_shallow, y_all, comps_all, dev_mask, calib_mask, calib_native_mask, seed=seed
        )

    # Secondary backbones (ModernBERT-base, RoBERTa-large [MASK] & [MLM-Infill], DeBERTa-v3-large, roberta-base)
    secondary_backbone_files: tuple[tuple[str, Path], ...] = (
        ("TOPOSHEAR-LR-ModernBERT-base", results_dir / "stage2" / "modernbert-base_mask.parquet"),
        ("TOPOSHEAR-LR-RoBERTa-large", results_dir / "stage2" / "roberta-large_mask.parquet"),
        ("TOPOSHEAR-LR-RoBERTa-large-Infill", results_dir / "stage2" / "roberta-large_gibbs.parquet"),
        ("TOPOSHEAR-LR-DeBERTa-v3-large", results_dir / "stage2" / "deberta-v3-large_mask.parquet"),
        ("TOPOSHEAR-LR-roberta-base", results_dir / "stage2" / "ablations" / "roberta_base_l4_8_11.parquet"),
    )
    secondary_pvalues: dict[str, float] = {}
    for sec_name, sec_path in secondary_backbone_files:
        if not sec_path.is_file():
            continue
        sec_df = pd.read_parquet(sec_path)
        sec_df["doc_id"] = sec_df["doc_id"].astype(str)
        merged_sec = df[["doc_id"]].merge(sec_df.drop_duplicates("doc_id"), on="doc_id", how="left")
        sec_cols, _ = _detect_schema_columns(merged_sec, stage0_report)
        if not sec_cols:
            continue
        valid_rows = merged_sec[sec_cols].notna().all(axis=1).to_numpy()
        if int((dev_mask & valid_rows).sum()) < 20 or int((calib_native_mask & valid_rows).sum()) < 10:
            continue
        fit_sec = fit_dev_lr_and_platt_calib(
            merged_sec[sec_cols].to_numpy(dtype=np.float64),
            y_all,
            comps_all,
            dev_mask & valid_rows,
            calib_mask & valid_rows,
            calib_native_mask & valid_rows,
            seed=seed,
        )
        fit_sec["valid_mask"] = valid_rows
        detector_fits[sec_name] = fit_sec

    # Single-Subword-Only ablation (from B2.10 if present)
    single_subword_summary: dict[str, Any] = {"available": False}
    ss_path = results_dir / "stage2" / "ablations" / "single_subword_only.parquet"
    if ss_path.is_file():
        ss_df = pd.read_parquet(ss_path)
        ss_df["doc_id"] = ss_df["doc_id"].astype(str)
        merged_ss = df[["doc_id"]].merge(ss_df.drop_duplicates("doc_id"), on="doc_id", how="left")
        ss_cols, _ = _detect_schema_columns(merged_ss, stage0_report)
        ss_valid = merged_ss[ss_cols].notna().all(axis=1).to_numpy() if ss_cols else np.zeros(len(df), dtype=bool)
        if ss_cols and int((dev_mask & ss_valid).sum()) >= 20 and int((eval_all_mask & ss_valid).sum()) >= 20:
            ss_fit = fit_dev_lr_and_platt_calib(
                merged_ss[ss_cols].to_numpy(dtype=np.float64),
                y_all,
                comps_all,
                dev_mask & ss_valid,
                calib_mask & ss_valid,
                calib_native_mask & ss_valid,
                seed=seed,
            )
            ev_ss = eval_all_mask & ss_valid
            single_subword_summary = {
                "available": True,
                "n_total": int(np.sum(ss_valid)),
                "eval_metrics": evaluate_detector_on_subset(
                    y_all[ev_ss],
                    ss_fit["scores"][ev_ss],
                    ss_fit["probs"][ev_ss],
                    comps_all[ev_ss],
                    ss_fit["thresholds"],
                    bootstrap_b=bootstrap_b,
                    seed=seed,
                ),
            }

    # Scalar 1D, geometric, 7B, supervised, and frozen OOD baselines
    scalar_specs: tuple[tuple[str, tuple[str, ...], int | None, bool], ...] = (
        ("LAPD", ("lapd_std_qwen1p5", "lapd_score", "lapd_raw_qwen1p5"), None, False),
        ("CPD-k1", ("cpd_k1_base", "cpd_k1_score"), None, False),
        ("RelPPR", ("relppr_ratio_qwen1p5", "relppr_ratio", "relppr_base_qwen1p5"), None, False),
        ("Binoculars", ("binoculars_score", "binoculars_qwen1p5"), None, False),
        ("Fast-DetectGPT", ("fast_detectgpt_qwen1p5", "fast_detectgpt_score"), None, False),
        ("DivEye-XGB", ("diveye_xgb_prob",), 1, False),
        ("Falcon-7B-CPD-k1", ("falcon7b_cpd_k1",), None, False),
        ("Falcon-7B-Binoculars", ("falcon7b_binoculars",), None, False),
        ("Falcon-7B-Fast-DetectGPT", ("falcon7b_fast_detectgpt",), None, False),
        ("Falcon-7B-LAPD", ("falcon7b_lapd_std", "falcon7b_lapd_raw"), None, False),
        ("PHD-roberta-base", ("phd_roberta_base",), -1, False),
        ("PHD-ModernBERT-large", ("phd_modernbert_large",), -1, False),
        ("Short-PHD", ("short_phd_roberta_base",), -1, False),
        ("Sup-ModernBERT-large-3seed", ("sup_modernbert-large_mean_logit",), 1, False),
        ("Sup-DeBERTa-v3-large-3seed", ("sup_deberta-v3-large_mean_logit",), 1, False),
        ("Desklib-v1.01", ("desklib_v101_logit",), 1, True),
    )
    scalar_non_finite_diagnostics: dict[str, dict[str, Any]] = {}
    for det_name, cand_cols, exp_sign, raid_barred in scalar_specs:
        col = _first_present_col(df, cand_cols)
        if col is None:
            continue
        raw_vals_orig = df[col].to_numpy(dtype=np.float64)
        if not np.any(np.isfinite(raw_vals_orig)):
            continue
        finite_mask = np.isfinite(raw_vals_orig)
        n_non_finite = int(np.sum(~finite_mask))
        if det_name == "PHD-ModernBERT-large":
            fallback_val = 1024.0
            raw_vals = _clean_float_array(raw_vals_orig, fill=fallback_val)
        elif det_name in ("PHD-roberta-base", "Short-PHD"):
            fallback_val = 768.0
            raw_vals = _clean_float_array(raw_vals_orig, fill=fallback_val)
        else:
            fallback_val = None
            raw_vals = raw_vals_orig
        if fallback_val is not None and n_non_finite > 0:
            scalar_non_finite_diagnostics[det_name] = {
                "column": col,
                "fallback_value": float(fallback_val),
                "n_total": int(len(raw_vals_orig)),
                "n_non_finite_total": n_non_finite,
                "non_finite_rate_total": float(n_non_finite / max(len(raw_vals_orig), 1)),
            }
        # For binoculars_qwen1p5 / falcon7b_binoculars raw ratio (lower = AI), dev_mask orientation handles it cleanly
        cal = calibrate_scalar_detector(
            raw_vals,
            y_all,
            calib_mask,
            calib_native_mask,
            expected_sign=exp_sign,
            dev_mask=dev_mask,
            seed=seed,
        )
        cal["raid_barred"] = raid_barred
        if det_name == "Desklib-v1.01" and "desklib_v101_prob" in df.columns:
            cal["probs"] = np.clip(_clean_float_array(df["desklib_v101_prob"].to_numpy(), fill=0.5), 0.0, 1.0)
        elif det_name == "Sup-ModernBERT-large-3seed" and "sup_modernbert-large_mean_prob" in df.columns:
            cal["probs"] = np.clip(_clean_float_array(df["sup_modernbert-large_mean_prob"].to_numpy(), fill=0.5), 0.0, 1.0)
        elif det_name == "Sup-DeBERTa-v3-large-3seed" and "sup_deberta-v3-large_mean_prob" in df.columns:
            cal["probs"] = np.clip(_clean_float_array(df["sup_deberta-v3-large_mean_prob"].to_numpy(), fill=0.5), 0.0, 1.0)
        detector_fits[det_name] = cal

    # 2. Evaluate all detectors across all splits
    split_masks: dict[str, np.ndarray] = {
        "eval_raid": eval_raid_mask,
        "detectrl_x": detectrl_mask,
        "eval_slice3": slice3_mask,
        "mage": mage_mask,
        "eval_ood": eval_ood_mask,
        "eval_all": eval_all_mask,
    }
    detector_metrics: dict[str, dict[str, Any]] = {}
    detector_csv_rows: list[dict[str, Any]] = []

    for det_name, fit in detector_fits.items():
        det_out: dict[str, Any] = {
            "calib_thresholds": fit["thresholds"],
            "raid_barred": bool(fit.get("raid_barred", False)),
            "splits": {},
        }
        v_mask = fit.get("valid_mask", np.ones(len(df), dtype=bool))
        for sp_name, sp_mask in split_masks.items():
            # Strictly enforce Desklib OOD-only outside RAID!
            if fit.get("raid_barred", False) and sp_name in ("eval_raid", "eval_all"):
                det_out["splits"][sp_name] = {"barred": True, "reason": "desklib_barred_on_raid"}
                continue
            m = sp_mask & v_mask
            if int(np.sum(m)) == 0:
                continue
            m_res = evaluate_detector_on_subset(
                y_all[m],
                fit["scores"][m],
                fit.get("probs")[m] if fit.get("probs") is not None else None,
                comps_all[m],
                fit["thresholds"],
                bootstrap_b=bootstrap_b,
                seed=seed,
                compute_cis=(sp_name in ("eval_raid", "eval_ood", "eval_all")),
            )
            det_out["splits"][sp_name] = m_res
            detector_csv_rows.append(
                {
                    "detector": det_name,
                    "split": sp_name,
                    "n": m_res["n"],
                    "auroc": round(m_res["auroc"], 6) if m_res["auroc"] is not None else None,
                    "auroc_ci_lo": round(m_res["auroc_ci95"][0], 6) if m_res.get("auroc_ci95") and m_res["auroc_ci95"][0] is not None else None,
                    "auroc_ci_hi": round(m_res["auroc_ci95"][1], 6) if m_res.get("auroc_ci95") and m_res["auroc_ci95"][1] is not None else None,
                    "auprc": round(m_res["auprc"], 6) if m_res["auprc"] is not None else None,
                    "sauc_1pct": round(m_res["sauc_1pct"], 6) if m_res["sauc_1pct"] is not None else None,
                    "sauc_ci_lo": round(m_res["sauc_1pct_ci95"][0], 6) if m_res.get("sauc_1pct_ci95") and m_res["sauc_1pct_ci95"][0] is not None else None,
                    "sauc_ci_hi": round(m_res["sauc_1pct_ci95"][1], 6) if m_res.get("sauc_1pct_ci95") and m_res["sauc_1pct_ci95"][1] is not None else None,
                    "tpr_1pct": round(m_res["tpr_1pct"], 6) if m_res["tpr_1pct"] is not None else None,
                    "fpr_1pct": round(m_res["fpr_1pct"], 6) if m_res["fpr_1pct"] is not None else None,
                    "tpr_5pct": round(m_res["tpr_5pct"], 6) if m_res["tpr_5pct"] is not None else None,
                    "debiased_ece": round(m_res["debiased_ece"], 6) if m_res.get("debiased_ece") is not None else None,
                    "brier": round(m_res["brier"], 6) if m_res.get("brier") is not None else None,
                }
            )
        detector_metrics[det_name] = det_out

    # 3. ESL Fairness & Iso-PPL
    esl_res, esl_csv_rows = evaluate_esl_fairness(
        df,
        {k: v["scores"] for k, v in detector_fits.items()},
        {k: v["thresholds"] for k, v in detector_fits.items()},
        native_eval_mask=eval_all_mask & (y_all == 0),
        ai_eval_mask=eval_all_mask & (y_all == 1),
    )

    # 4. ALL 12 Pre-Registered Confirmatory Contrasts (C1-C12, Holm-Bonferroni M=12)
    s_primary = primary_fit["scores"]
    tau1_primary = float(primary_fit["thresholds"]["tau_1pct"])

    # --- C1 (H1a): Tier-A Confound Residualization ---
    z_tier_a, tier_a_names = _extract_matrix_by_aliases(df, TIER_A_COVARIATE_ALIASES)
    strata_all = df["eval_bucket"].astype(str).to_numpy()
    tier_a_pooled = tier_a_residualized_test(
        comps_all[eval_all_mask],
        y_all[eval_all_mask],
        s_primary[eval_all_mask],
        z_tier_a[eval_all_mask],
        strata=strata_all[eval_all_mask],
        n_splits=5,
        n_permutations=n_permutations,
        seed=seed,
    )
    tier_a_raid = (
        tier_a_residualized_test(
            comps_all[eval_raid_mask],
            y_all[eval_raid_mask],
            s_primary[eval_raid_mask],
            z_tier_a[eval_raid_mask],
            n_splits=5,
            n_permutations=n_permutations,
            seed=seed + 1,
        )
        if int(np.sum(eval_raid_mask)) >= 20
        else None
    )
    tier_a_ood = (
        tier_a_residualized_test(
            comps_all[eval_ood_mask],
            y_all[eval_ood_mask],
            s_primary[eval_ood_mask],
            z_tier_a[eval_ood_mask],
            strata=strata_all[eval_ood_mask],
            n_splits=5,
            n_permutations=n_permutations,
            seed=seed + 2,
        )
        if int(np.sum(eval_ood_mask)) >= 20
        else None
    )
    p_c1 = float(tier_a_pooled["p_iut"])

    # --- C2 (H1b): Tier-B SOTA Complementarity (Freedman-Lane) + Null-B 18-dim Attribution ---
    tier_b_cols: list[np.ndarray] = [z_tier_a]
    tier_b_names: list[str] = list(tier_a_names)
    for b_name, cands in (
        ("lapd", ("lapd_std_qwen1p5", "lapd_score")),
        ("cpd_k1", ("cpd_k1_base", "cpd_k1_score")),
        ("relppr", ("relppr_ratio_qwen1p5", "relppr_ratio")),
        ("binoculars", ("binoculars_score", "binoculars_qwen1p5")),
        ("fast_detectgpt", ("fast_detectgpt_qwen1p5", "fast_detectgpt_score")),
    ):
        col = _first_present_col(df, cands)
        if col is not None:
            tier_b_cols.append(_clean_float_array(df[col].to_numpy()).reshape(-1, 1))
            tier_b_names.append(b_name)
    for di in range(1, 10):
        dcol = _first_present_col(df, (f"diveye_{di}", f"diveye_f{di}"))
        if dcol is not None:
            tier_b_cols.append(_clean_float_array(df[dcol].to_numpy()).reshape(-1, 1))
            tier_b_names.append(f"diveye_{di}")
    z_tier_b = np.hstack(tier_b_cols)

    tier_b_pooled = tier_b_complementarity_test(
        comps_all[eval_all_mask],
        y_all[eval_all_mask],
        s_primary[eval_all_mask],
        z_tier_b[eval_all_mask],
        strata=strata_all[eval_all_mask],
        n_splits=5,
        n_permutations=n_permutations,
        seed=seed,
    )
    tier_b_raid = (
        tier_b_complementarity_test(
            comps_all[eval_raid_mask],
            y_all[eval_raid_mask],
            s_primary[eval_raid_mask],
            z_tier_b[eval_raid_mask],
            n_splits=5,
            n_permutations=n_permutations,
            seed=seed + 3,
        )
        if int(np.sum(eval_raid_mask)) >= 20
        else None
    )
    tier_b_ood = (
        tier_b_complementarity_test(
            comps_all[eval_ood_mask],
            y_all[eval_ood_mask],
            s_primary[eval_ood_mask],
            z_tier_b[eval_ood_mask],
            strata=strata_all[eval_ood_mask],
            n_splits=5,
            n_permutations=n_permutations,
            seed=seed + 4,
        )
        if int(np.sum(eval_ood_mask)) >= 20
        else None
    )

    nb_present = [c for c in NULL_B_18_COLUMNS if c in df.columns]
    null_b_all: dict[str, Any] = {"available": False, "r2_null_b_oof": None, "auroc_res_null_b": None}
    null_b_ge38: dict[str, Any] = {"available": False, "r2_null_b_oof": None, "auroc_res_null_b": None}
    if nb_present:
        nb_mat = _clean_float_array(df[nb_present].to_numpy(dtype=np.float64))
        null_b_all = {
            "available": True,
            **{
                k: v
                for k, v in null_b_attribution_test(
                    comps_all[eval_all_mask],
                    y_all[eval_all_mask],
                    s_primary[eval_all_mask],
                    nb_mat[eval_all_mask],
                    n_splits=5,
                    seed=seed,
                ).items()
                if k not in ("s_hat_oof", "s_res")
            },
        }
        if "content_count" in df.columns:
            m38 = eval_all_mask & (df["content_count"].to_numpy() >= NULL_B_FULL_BUDGET_FLOOR)
            if int(np.sum(m38)) >= 25 and len(np.unique(y_all[m38])) == 2:
                null_b_ge38 = {
                    "available": True,
                    "n": int(np.sum(m38)),
                    **{
                        k: v
                        for k, v in null_b_attribution_test(
                            comps_all[m38],
                            y_all[m38],
                            s_primary[m38],
                            nb_mat[m38],
                            n_splits=5,
                            seed=seed,
                        ).items()
                        if k not in ("s_hat_oof", "s_res")
                    },
                }
    p_c2 = float(tier_b_pooled["p_iut"])

    # --- C3 (H1c): Random-POS Bipartition Null + Genre Cohen's d vs backbone-matched PHD ---
    rp_summary: dict[str, Any] = {"available": False, "auroc": 0.5, "delta_auroc": 0.0, "p_one_sided_gt": 1.0}
    rp_path = results_dir / "stage4" / "random_pos_null_28layers.parquet"
    rp_cols = [f"randpos_{c}" for c in schema_cols if f"randpos_{c}" in df.columns]
    if rp_cols:
        rp_fit = fit_dev_lr_and_platt_calib(
            df[rp_cols].to_numpy(dtype=np.float64), y_all, comps_all, dev_mask, calib_mask, calib_native_mask, seed=seed
        )
        dl_rp = _safe_delong(comps_all[eval_all_mask], y_all[eval_all_mask], s_primary[eval_all_mask], rp_fit["scores"][eval_all_mask])
        rp_summary = {
            "available": True,
            "auroc": compute_auroc(y_all[eval_all_mask], rp_fit["scores"][eval_all_mask]),
            "sauc_1pct": compute_sauc_at_fpr(y_all[eval_all_mask], rp_fit["scores"][eval_all_mask], max_fpr=0.01),
            "delta_auroc": dl_rp["delta"],
            "p_one_sided_gt": dl_rp["p_one_sided_gt"],
        }
    elif rp_path.is_file():
        rp_df = pd.read_parquet(rp_path)
        if "doc_id" in rp_df.columns and "sigma_cross_nts" in rp_df.columns:
            rp_agg = rp_df.groupby("doc_id", as_index=False)["sigma_cross_nts"].mean()
            rp_m = df[["doc_id", "is_ai", "component_id", "eval_bucket"]].merge(rp_agg, on="doc_id", how="inner")
            ev_rp = rp_m["eval_bucket"].isin(["eval_raid", "detectrl_x", "eval_slice3", "mage"]).to_numpy()
            if int(np.sum(ev_rp)) >= 20 and len(np.unique(rp_m.loc[ev_rp, "is_ai"])) == 2:
                idx_map = {d: i for i, d in enumerate(df["doc_id"].tolist())}
                p_scores = np.array([s_primary[idx_map[d]] for d in rp_m.loc[ev_rp, "doc_id"]], dtype=np.float64)
                r_scores = -_clean_float_array(rp_m.loc[ev_rp, "sigma_cross_nts"].to_numpy())
                y_rp = rp_m.loc[ev_rp, "is_ai"].astype(int).to_numpy()
                c_rp = rp_m.loc[ev_rp, "component_id"].astype(str).to_numpy()
                dl_rp = _safe_delong(c_rp, y_rp, p_scores, r_scores)
                rp_summary = {
                    "available": True,
                    "n": int(np.sum(ev_rp)),
                    "auroc": compute_auroc(y_rp, r_scores),
                    "sauc_1pct": compute_sauc_at_fpr(y_rp, r_scores, max_fpr=0.01),
                    "delta_auroc": dl_rp["delta"],
                    "p_one_sided_gt": dl_rp["p_one_sided_gt"],
                }

    genre_topo = compute_genre_cohens_d(df.loc[eval_all_mask], s_primary[eval_all_mask])
    genre_phd_mb = (
        compute_genre_cohens_d(df.loc[eval_all_mask], detector_fits["PHD-ModernBERT-large"]["scores"][eval_all_mask])
        if "PHD-ModernBERT-large" in detector_fits
        else {"available": False, "abs_d_sci_vs_creative": None}
    )
    genre_phd_rb = (
        compute_genre_cohens_d(df.loc[eval_all_mask], detector_fits["PHD-roberta-base"]["scores"][eval_all_mask])
        if "PHD-roberta-base" in detector_fits
        else {"available": False, "abs_d_sci_vs_creative": None}
    )
    genre_reduction_vs_mb = None
    if genre_topo.get("abs_d_sci_vs_creative") is not None and genre_phd_mb.get("abs_d_sci_vs_creative"):
        genre_reduction_vs_mb = float(
            1.0 - genre_topo["abs_d_sci_vs_creative"] / max(genre_phd_mb["abs_d_sci_vs_creative"], 1e-12)
        )
    p_c3 = float(rp_summary["p_one_sided_gt"])

    # --- C4 (H2a): TOPOSHEAR-LR vs Study-1 Static PH & PHD (ModernBERT-large & roberta-base) ---
    c4_comps: dict[str, Any] = {}
    c4_pvals: list[float] = []
    for comp_key in ("Study1-Static-PH", "PHD-ModernBERT-large", "PHD-roberta-base"):
        if comp_key not in detector_fits:
            continue
        sc_b = detector_fits[comp_key]["scores"]
        tau_b = float(detector_fits[comp_key]["thresholds"]["tau_1pct"])
        b_sauc = _safe_bootstrap_diff(
            comps_all[eval_all_mask], y_all[eval_all_mask], s_primary[eval_all_mask], sc_b[eval_all_mask],
            lambda yt, sc: compute_sauc_at_fpr(yt, sc, max_fpr=0.01), bootstrap_b=bootstrap_b, seed=seed + 10,
        )
        # Paired TPR@1%FPR difference at each detector's own frozen native tau_1pct
        b_tpr = _safe_bootstrap_diff(
            comps_all[eval_all_mask], y_all[eval_all_mask],
            (s_primary[eval_all_mask] >= tau1_primary).astype(np.float64),
            (sc_b[eval_all_mask] >= tau_b).astype(np.float64),
            lambda yt, ind: float(np.mean(ind[yt == 1])),
            bootstrap_b=bootstrap_b, seed=seed + 11,
        )
        dl = _safe_delong(comps_all[eval_all_mask], y_all[eval_all_mask], s_primary[eval_all_mask], sc_b[eval_all_mask])
        p_pair = iut_pvalue([float(b_sauc["p_one_sided_gt"] or 1.0), float(b_tpr["p_one_sided_gt"] or 1.0)])
        c4_pvals.append(p_pair)
        c4_comps[comp_key] = {"sauc_boot": b_sauc, "tpr1_boot": b_tpr, "delong": dl, "p_iut": p_pair}
    p_c4 = iut_pvalue(c4_pvals) if c4_pvals else 1.0

    # --- C5 (H2b): TOPOSHEAR-LR vs Study-4 POS-Centroid CPI-E ---
    c5_res: dict[str, Any] = {"available": False}
    p_c5 = 1.0
    if "Study4-POS-Centroid-CPI-E" in detector_fits:
        sc_b = detector_fits["Study4-POS-Centroid-CPI-E"]["scores"]
        tau_b = float(detector_fits["Study4-POS-Centroid-CPI-E"]["thresholds"]["tau_1pct"])
        b_sauc = _safe_bootstrap_diff(
            comps_all[eval_all_mask], y_all[eval_all_mask], s_primary[eval_all_mask], sc_b[eval_all_mask],
            lambda yt, sc: compute_sauc_at_fpr(yt, sc, max_fpr=0.01), bootstrap_b=bootstrap_b, seed=seed + 20,
        )
        b_tpr = _safe_bootstrap_diff(
            comps_all[eval_all_mask], y_all[eval_all_mask],
            (s_primary[eval_all_mask] >= tau1_primary).astype(np.float64),
            (sc_b[eval_all_mask] >= tau_b).astype(np.float64),
            lambda yt, ind: float(np.mean(ind[yt == 1])),
            bootstrap_b=bootstrap_b, seed=seed + 21,
        )
        dl = _safe_delong(comps_all[eval_all_mask], y_all[eval_all_mask], s_primary[eval_all_mask], sc_b[eval_all_mask])
        p_c5 = iut_pvalue([float(b_sauc["p_one_sided_gt"] or 1.0), float(b_tpr["p_one_sided_gt"] or 1.0)])
        c5_res = {"available": True, "sauc_boot": b_sauc, "tpr1_boot": b_tpr, "delong": dl}

    # --- C6 (H2c): TOPOSHEAR-LR vs Metric-Shear-Only + Gibbs MLM-Infill retention ---
    c6_res: dict[str, Any] = {"available": False}
    p_c6 = 1.0
    if "Metric-Shear-Only" in detector_fits:
        sc_b = detector_fits["Metric-Shear-Only"]["scores"]
        tau_b = float(detector_fits["Metric-Shear-Only"]["thresholds"]["tau_1pct"])
        b_sauc = _safe_bootstrap_diff(
            comps_all[eval_all_mask], y_all[eval_all_mask], s_primary[eval_all_mask], sc_b[eval_all_mask],
            lambda yt, sc: compute_sauc_at_fpr(yt, sc, max_fpr=0.01), bootstrap_b=bootstrap_b, seed=seed + 30,
        )
        b_tpr = _safe_bootstrap_diff(
            comps_all[eval_all_mask], y_all[eval_all_mask],
            (s_primary[eval_all_mask] >= tau1_primary).astype(np.float64),
            (sc_b[eval_all_mask] >= tau_b).astype(np.float64),
            lambda yt, ind: float(np.mean(ind[yt == 1])),
            bootstrap_b=bootstrap_b, seed=seed + 31,
        )
        dl = _safe_delong(comps_all[eval_all_mask], y_all[eval_all_mask], s_primary[eval_all_mask], sc_b[eval_all_mask])
        p_c6 = float(b_tpr["p_one_sided_gt"] or 1.0)
        c6_res = {"available": True, "sauc_boot": b_sauc, "tpr1_boot": b_tpr, "delong": dl}
    if "TOPOSHEAR-LR-MLM-Infill" in detector_fits:
        auc_mask = compute_auroc(y_all[eval_all_mask], s_primary[eval_all_mask])
        auc_inf = compute_auroc(y_all[eval_all_mask], detector_fits["TOPOSHEAR-LR-MLM-Infill"]["scores"][eval_all_mask])
        retention = float((auc_inf - 0.5) / max(auc_mask - 0.5, 1e-9)) if auc_mask > 0.5 else 0.0
        c6_res["mlm_infill_auroc"] = auc_inf
        c6_res["mask_auroc"] = auc_mask
        c6_res["mlm_infill_lift_retention"] = retention

    # --- C7 (H3a): OOD Generator Transfer + Beats Shallow POS/Stylometric LR ---
    raid_m = detector_metrics["TOPOSHEAR-LR"]["splits"].get("eval_raid", {})
    ood_m = detector_metrics["TOPOSHEAR-LR"]["splits"].get("eval_ood", {})
    auroc_drop_ood = (
        float(raid_m["auroc"] - ood_m["auroc"])
        if raid_m.get("auroc") is not None and ood_m.get("auroc") is not None
        else None
    )
    tpr1_drop_ood = (
        float(raid_m["tpr_1pct"] - ood_m["tpr_1pct"])
        if raid_m.get("tpr_1pct") is not None and ood_m.get("tpr_1pct") is not None
        else None
    )
    dl_shallow = (
        _safe_delong(
            comps_all[eval_ood_mask], y_all[eval_ood_mask],
            s_primary[eval_ood_mask], detector_fits["Shallow-POS-Stylometric-LR"]["scores"][eval_ood_mask],
        )
        if "Shallow-POS-Stylometric-LR" in detector_fits and int(np.sum(eval_ood_mask)) >= 10
        else {"p_one_sided_gt": 1.0, "delta": 0.0}
    )
    p_c7 = float(dl_shallow["p_one_sided_gt"])
    c7_res = {
        "eval_raid_auroc": raid_m.get("auroc"),
        "eval_ood_auroc": ood_m.get("auroc"),
        "auroc_drop_ood": auroc_drop_ood,
        "tpr1_drop_ood": tpr1_drop_ood,
        "vs_shallow_ood_delong": dl_shallow,
    }

    # --- C8 (H3b): Worst-Family OOD TPR@1%FPR vs Supervised (C8a) OR >= +3.0 pp over LAPD/CPD (C8b) ---
    # Within-slot Bonferroni-2: c8_bonferroni2_pvalue(p_c8a, p_c8b)
    p_c8a = 1.0
    p_c8b = 1.0
    c8_detail: dict[str, Any] = {}
    if int(np.sum(eval_ood_mask)) >= 10 and "model" in df.columns:
        ai_ood = eval_ood_mask & (y_all == 1)
        fams = sorted(
            f for f, cnt in df.loc[ai_ood, "model"].astype(str).value_counts().items() if int(cnt) >= 10
        )
        if fams:
            def _worst_fam_tpr(det_key: str) -> tuple[float, str, np.ndarray]:
                sc = detector_fits[det_key]["scores"]
                tau = float(detector_fits[det_key]["thresholds"]["tau_1pct"])
                best_low = 2.0
                worst_f = fams[0]
                for f in fams:
                    fm = ai_ood & (df["model"].astype(str) == f).to_numpy()
                    t_val = float(np.mean(sc[fm] >= tau))
                    if t_val < best_low:
                        best_low = t_val
                        worst_f = f
                return best_low, worst_f, (sc >= tau).astype(np.float64)

            wf_topo, wf_topo_name, ind_topo = _worst_fam_tpr("TOPOSHEAR-LR")
            c8_detail["toposhear_worst_family"] = {"family": wf_topo_name, "tpr_1pct": wf_topo}
            sup_pvals: list[float] = []
            for sk in ("Sup-ModernBERT-large-3seed", "Sup-DeBERTa-v3-large-3seed"):
                if sk in detector_fits:
                    wf_s, wf_s_name, ind_s = _worst_fam_tpr(sk)
                    c8_detail[sk] = {"family": wf_s_name, "tpr_1pct": wf_s}
                    # Compare on worst supervised family subset
                    fm_s = (eval_ood_mask & (y_all == 0)) | (ai_ood & (df["model"].astype(str) == wf_s_name).to_numpy())
                    b_wf = _safe_bootstrap_diff(
                        comps_all[fm_s], y_all[fm_s], ind_topo[fm_s], ind_s[fm_s],
                        lambda yt, ind: float(np.mean(ind[yt == 1])),
                        bootstrap_b=bootstrap_b, seed=seed + 40,
                    )
                    sup_pvals.append(float(b_wf["p_one_sided_gt"] or 1.0))
            if sup_pvals:
                p_c8a = iut_pvalue(sup_pvals)

    # C8b: locked 2-feature fusion [TOPOSHEAR, best 1D (LAPD/CPD)] vs 1D alone on eval_ood
    one_d_cands = [k for k in ("LAPD", "CPD-k1") if k in detector_fits]
    best_1d_key = None
    if one_d_cands and int(np.sum(eval_ood_mask)) >= 10:
        best_1d_key = max(
            one_d_cands,
            key=lambda k: compute_auroc(y_all[eval_ood_mask], detector_fits[k]["scores"][eval_ood_mask]),
        )
        fus_ood = fit_locked_2feat_fusion(
            s_primary[calib_mask],
            detector_fits[best_1d_key]["scores"][calib_mask],
            y_all[calib_mask],
            s_primary[eval_ood_mask],
            detector_fits[best_1d_key]["scores"][eval_ood_mask],
            y_all[eval_ood_mask],
            seed=seed,
        )
        tau_1d = float(detector_fits[best_1d_key]["thresholds"]["tau_1pct"])
        ind_fus = (fus_ood["eval_logits"] >= fus_ood["calib_tau_1pct"]).astype(np.float64)
        ind_1d = (detector_fits[best_1d_key]["scores"][eval_ood_mask] >= tau_1d).astype(np.float64)
        b_c8b = _safe_bootstrap_diff(
            comps_all[eval_ood_mask], y_all[eval_ood_mask], ind_fus, ind_1d,
            lambda yt, ind: float(np.mean(ind[yt == 1])),
            bootstrap_b=bootstrap_b, seed=seed + 41,
        )
        p_c8b = float(b_c8b["p_one_sided_gt"] or 1.0)
        c8_detail["c8b_best_1d"] = best_1d_key
        c8_detail["c8b_delta_tpr_1pct"] = float(b_c8b["point_delta"])
        c8_detail["c8b_p_one_sided_gt"] = p_c8b
    p_c8 = c8_bonferroni2_pvalue(p_c8a, p_c8b)
    c8_detail["p_c8a"] = p_c8a
    c8_detail["p_c8b"] = p_c8b
    c8_detail["p_bonferroni2"] = p_c8

    # --- C9 (H4a): Locked 2-Feature Fusion under EASE + Paraphrase vs Matched-Capacity Fusion ---
    atk_s = df["attack"].astype(str).str.lower() if "attack" in df.columns else pd.Series("clean", index=df.index)
    ease_para_mask = (eval_all_mask & (y_all == 0)) | (eval_all_mask & (y_all == 1) & atk_s.isin(["ease", "paraphrase"]).to_numpy())
    clean_eval_mask = (eval_all_mask & (y_all == 0)) | (eval_all_mask & (y_all == 1) & atk_s.isin(["clean", "none"]).to_numpy())
    c9_res: dict[str, Any] = {"available": False}
    p_c9 = 1.0
    if best_1d_key is not None and int(np.sum(ease_para_mask & (y_all == 1))) >= 10:
        fus_topo_ep = fit_locked_2feat_fusion(
            s_primary[calib_mask],
            detector_fits[best_1d_key]["scores"][calib_mask],
            y_all[calib_mask],
            s_primary[ease_para_mask],
            detector_fits[best_1d_key]["scores"][ease_para_mask],
            y_all[ease_para_mask],
            seed=seed,
        )
        tau_1d = float(detector_fits[best_1d_key]["thresholds"]["tau_1pct"])
        ind_ft = (fus_topo_ep["eval_logits"] >= fus_topo_ep["calib_tau_1pct"]).astype(np.float64)
        ind_1d = (detector_fits[best_1d_key]["scores"][ease_para_mask] >= tau_1d).astype(np.float64)
        b_vs_1d = _safe_bootstrap_diff(
            comps_all[ease_para_mask], y_all[ease_para_mask], ind_ft, ind_1d,
            lambda yt, ind: float(np.mean(ind[yt == 1])),
            bootstrap_b=bootstrap_b, seed=seed + 50,
        )
        c9_pvals = [float(b_vs_1d["p_one_sided_gt"] or 1.0)]
        matched_ctrl_res: dict[str, Any] = {}
        for ctrl_k in ("Study4-POS-Centroid-CPI-E", "Metric-Shear-Only"):
            if ctrl_k not in detector_fits:
                continue
            fus_ctrl = fit_locked_2feat_fusion(
                detector_fits[ctrl_k]["scores"][calib_mask],
                detector_fits[best_1d_key]["scores"][calib_mask],
                y_all[calib_mask],
                detector_fits[ctrl_k]["scores"][ease_para_mask],
                detector_fits[best_1d_key]["scores"][ease_para_mask],
                y_all[ease_para_mask],
                seed=seed,
            )
            ind_fc = (fus_ctrl["eval_logits"] >= fus_ctrl["calib_tau_1pct"]).astype(np.float64)
            b_vs_ctrl = _safe_bootstrap_diff(
                comps_all[ease_para_mask], y_all[ease_para_mask], ind_ft, ind_fc,
                lambda yt, ind: float(np.mean(ind[yt == 1])),
                bootstrap_b=bootstrap_b, seed=seed + 51,
            )
            c9_pvals.append(float(b_vs_ctrl["p_one_sided_gt"] or 1.0))
            matched_ctrl_res[ctrl_k] = {
                "ctrl_fusion_tpr_1pct": fus_ctrl["eval_tpr_1pct"],
                "delta_tpr_1pct": b_vs_ctrl["point_delta"],
                "p_one_sided_gt": b_vs_ctrl["p_one_sided_gt"],
            }
        p_c9 = iut_pvalue(c9_pvals)
        tpr_clean_standalone = (
            compute_tpr_at_threshold(y_all[clean_eval_mask], s_primary[clean_eval_mask], tau1_primary)
            if int(np.sum(clean_eval_mask & (y_all == 1))) >= 5
            else None
        )
        tpr_ep_standalone = compute_tpr_at_threshold(y_all[ease_para_mask], s_primary[ease_para_mask], tau1_primary)
        c9_res = {
            "available": True,
            "best_1d": best_1d_key,
            "fusion_topo_tpr_1pct": fus_topo_ep["eval_tpr_1pct"],
            "fusion_topo_auroc": fus_topo_ep["eval_auroc"],
            "alone_1d_tpr_1pct": float(np.mean(ind_1d[y_all[ease_para_mask] == 1])),
            "delta_tpr_1pct_vs_1d": float(b_vs_1d["point_delta"]),
            "p_vs_1d": float(b_vs_1d["p_one_sided_gt"] or 1.0),
            "matched_capacity_controls": matched_ctrl_res,
            "standalone_clean_tpr_1pct": tpr_clean_standalone,
            "standalone_ease_para_tpr_1pct": tpr_ep_standalone,
            "standalone_retention": (
                float(tpr_ep_standalone / max(tpr_clean_standalone, 1e-9))
                if tpr_clean_standalone is not None and tpr_clean_standalone > 0
                else None
            ),
        }

    # --- C10 (H4b): 2D AI-Editing Separation + article_deletion U_F/M_F selective shift ---
    c10_res: dict[str, Any] = {"available": False}
    p_c10 = 1.0
    is_ai_ed = (
        (df["is_ai_edited"].astype(int) == 1).to_numpy()
        if "is_ai_edited" in df.columns
        else (df["esl_group"].astype(str) == "ai_edited").to_numpy()
        if "esl_group" in df.columns
        else np.zeros(len(df), dtype=bool)
    )
    c10_pvals: list[float] = []
    if int(np.sum(is_ai_ed)) >= 10:
        pure_ai_m = eval_all_mask & (y_all == 1) & (~is_ai_ed) & atk_s.isin(["clean", "none"]).to_numpy()
        if int(np.sum(pure_ai_m)) >= 10:
            sub_m = is_ai_ed | pure_ai_m
            y_2d = pure_ai_m[sub_m].astype(int)  # 1 = pure AI, 0 = AI-edited human
            s_2d = s_primary[sub_m]
            auc_2d = compute_auroc(y_2d, s_2d)
            auc_2d_oriented = max(auc_2d, 1.0 - auc_2d)
            b_2d = _safe_bootstrap_diff(
                comps_all[sub_m], y_2d, s_2d if auc_2d >= 0.5 else -s_2d, np.zeros_like(s_2d),
                lambda yt, sc: compute_auroc(yt, sc) if np.std(sc) > 0 else 0.5,
                bootstrap_b=bootstrap_b, seed=seed + 60,
            )
            c10_res["available"] = True
            c10_res["auroc_2d_edit_vs_pure_ai"] = auc_2d_oriented
            c10_res["p_2d_vs_chance"] = float(b_2d["p_one_sided_gt"] or 1.0)
            c10_pvals.append(float(b_2d["p_one_sided_gt"] or 1.0))

    art_del_m = (atk_s == "article_deletion").to_numpy()
    clean_raid_ai = eval_raid_mask & (y_all == 1) & atk_s.isin(["clean", "none"]).to_numpy()
    if int(np.sum(art_del_m)) >= 10 and int(np.sum(clean_raid_ai)) >= 10:
        # Selective shift in U_F / M_F entries (a_FF + a_FC + a_CF) vs a_CC at middle depth l70
        req_l70 = [f"w{k}_l70_nts" for k in (1, 2, 3, 4)]
        if all(c in df.columns for c in req_l70):
            w1, w2, w3, w4 = [_clean_float_array(df[c].to_numpy()) for c in req_l70]
            a_cc = w1 + 0.5 * (w2 + w3 + w4)
            a_cf = w1 + 0.5 * (w2 - w3 - w4)
            a_fc = w1 + 0.5 * (-w2 + w3 - w4)
            a_ff = w1 + 0.5 * (-w2 - w3 + w4)
            fn_chan = (a_cf + a_fc + a_ff) / 3.0
            shift_fn = float(abs(np.mean(fn_chan[art_del_m]) - np.mean(fn_chan[clean_raid_ai])))
            shift_cc = float(abs(np.mean(a_cc[art_del_m]) - np.mean(a_cc[clean_raid_ai])))
            sub_ad = art_del_m | clean_raid_ai
            y_ad = art_del_m[sub_ad].astype(int)
            dl_ad = _safe_delong(
                comps_all[sub_ad], y_ad,
                np.abs(fn_chan[sub_ad] - float(np.mean(fn_chan[clean_raid_ai]))),
                np.abs(a_cc[sub_ad] - float(np.mean(a_cc[clean_raid_ai]))),
            )
            c10_res["available"] = True
            c10_res["article_deletion_fn_shift"] = shift_fn
            c10_res["article_deletion_cc_shift"] = shift_cc
            c10_res["article_deletion_p_fn_gt_cc"] = float(dl_ad["p_one_sided_gt"])
            c10_pvals.append(float(dl_ad["p_one_sided_gt"]))
    p_c10 = iut_pvalue(c10_pvals) if c10_pvals else 1.0

    # --- C11 (H5a): Pooled Raw ESL FPR <= 3.5% (1-sided 95% CP upper <= 5.0%) + Relative Bias Reduction ---
    esl_topo = esl_res["detectors"].get("TOPOSHEAR-LR", {})
    n_esl_raw = int(esl_topo.get("n_esl_raw_pooled", 0))
    k_esl_raw = int(esl_topo.get("esl_raw_fp_1pct", 0))
    # Exact 1-sided binomial test H0: FPR >= 0.05 vs H1: FPR < 0.05
    from scipy.stats import binomtest

    p_c11_cap = float(binomtest(k_esl_raw, n_esl_raw, p=0.05, alternative="less").pvalue) if n_esl_raw > 0 else 1.0
    c11_comp_pvals = [p_c11_cap]
    c11_reductions: dict[str, Any] = {}
    topo_gap = esl_topo.get("delta_fpr_esl_vs_native")
    for comp_k in ("Binoculars", "LAPD", "Sup-ModernBERT-large-3seed"):
        if comp_k not in esl_res["detectors"] or topo_gap is None:
            continue
        comp_gap = esl_res["detectors"][comp_k].get("delta_fpr_esl_vs_native")
        if comp_gap is None:
            continue
        if comp_gap > 0.02:
            rel_red = float(1.0 - topo_gap / max(comp_gap, 1e-12))
            c11_reductions[comp_k] = {"mode": "relative_reduction_gt_2pp", "comparator_gap": comp_gap, "rel_reduction": rel_red}
        else:
            c11_reductions[comp_k] = {"mode": "non_inferiority_within_1pp", "comparator_gap": comp_gap, "diff_vs_comp": float(topo_gap - comp_gap)}
    p_c11 = iut_pvalue(c11_comp_pvals)

    # --- C12 (H5b): Iso-PPL ESL-vs-AI Discrimination (Obuchowski DeLong IUT vs Binoculars & LAPD) ---
    iso_info = esl_res["iso_ppl_matching"]
    iso_esl_idx = iso_info["esl_indices"]
    iso_ai_idx = iso_info["ai_indices"]
    c12_res: dict[str, Any] = {"n_iso": int(iso_esl_idx.size), "auroc_toposhear": esl_topo.get("iso_ppl_auroc")}
    c12_pvals: list[float] = []
    if iso_esl_idx.size >= 5:
        y_iso = np.concatenate([np.zeros(iso_esl_idx.size, dtype=int), np.ones(iso_ai_idx.size, dtype=int)])
        c_iso = np.concatenate([comps_all[iso_esl_idx], comps_all[iso_ai_idx]])
        s_iso_t = np.concatenate([s_primary[iso_esl_idx], s_primary[iso_ai_idx]])
        for comp_k in ("Binoculars", "LAPD"):
            if comp_k not in detector_fits:
                continue
            sc_c = detector_fits[comp_k]["scores"]
            s_iso_c = np.concatenate([sc_c[iso_esl_idx], sc_c[iso_ai_idx]])
            dl_iso = _safe_delong(c_iso, y_iso, s_iso_t, s_iso_c)
            c12_res[f"vs_{comp_k}"] = dl_iso
            c12_pvals.append(float(dl_iso["p_one_sided_gt"]))
    p_c12 = iut_pvalue(c12_pvals) if c12_pvals else 1.0

    # Holm-Bonferroni step-down over ALL M = 12 contrasts!
    raw_p_map = {
        "C1": p_c1,
        "C2": p_c2,
        "C3": p_c3,
        "C4": p_c4,
        "C5": p_c5,
        "C6": p_c6,
        "C7": p_c7,
        "C8": p_c8,
        "C9": p_c9,
        "C10": p_c10,
        "C11": p_c11,
        "C12": p_c12,
    }
    holm_res = holm_bonferroni(raw_p_map, alpha=0.05)

    # Secondary BH FDR across secondary backbones/modes vs chance on eval_all
    for sec_k in ("TOPOSHEAR-LR-ModernBERT-base", "TOPOSHEAR-LR-RoBERTa-large", "TOPOSHEAR-LR-DeBERTa-v3-large", "TOPOSHEAR-ZS-0", "TOPOSHEAR-ZS-Sign"):
        if sec_k in detector_fits:
            v_m = detector_fits[sec_k].get("valid_mask", np.ones(len(df), dtype=bool)) & eval_all_mask
            if int(np.sum(v_m)) >= 10:
                dl_s = _safe_delong(comps_all[v_m], y_all[v_m], detector_fits[sec_k]["scores"][v_m], np.zeros(int(np.sum(v_m))))
                secondary_pvalues[sec_k] = float(dl_s["p_one_sided_gt"])
    bh_secondary = benjamini_hochberg(secondary_pvalues, alpha=0.05) if secondary_pvalues else {}

    # Assemble Holm M=12 table with explicit pass/kill evaluations
    def _contrast_row(
        cid: str, hyp: str, desc: str, primary_est: float | None, threshold_ok: bool, kill_triggered: bool
    ) -> dict[str, Any]:
        h = holm_res[cid]
        passed = bool(threshold_ok and not kill_triggered)
        return {
            "contrast_id": cid,
            "hypothesis": hyp,
            "description": desc,
            "primary_estimate": round(primary_est, 6) if primary_est is not None else None,
            "p_raw": float(h["p_raw"]),
            "p_holm": float(h["p_adjusted"]),
            "holm_rank": int(h["rank"]),
            "holm_reject_005": bool(h["reject"]),
            "threshold_met": bool(threshold_ok),
            "kill_triggered": bool(kill_triggered),
            "status": "PASS" if passed else ("KILL" if kill_triggered else "FAIL"),
        }

    c1_est = float(tier_a_pooled["auroc_res_tier_a"])
    c2_est = float(tier_b_pooled["delta_tpr_1pct"])
    c3_est = float(rp_summary["delta_auroc"])
    c4_sauc_deltas = [v["sauc_boot"]["point_delta"] for v in c4_comps.values()]
    c4_tpr_deltas = [v["tpr1_boot"]["point_delta"] for v in c4_comps.values()]
    c4_est = float(min(c4_sauc_deltas)) if c4_sauc_deltas else None
    c5_est = float(c5_res["sauc_boot"]["point_delta"]) if c5_res.get("available") else None
    c6_est = float(c6_res["tpr1_boot"]["point_delta"]) if c6_res.get("available") else None

    holm_rows = [
        _contrast_row(
            "C1", "H1a", "Tier-A Confound Residualized AUROC + 3-param Wald/Perm",
            c1_est,
            c1_est >= 0.62 and holm_res["C1"]["p_adjusted"] < 1e-3,
            c1_est < 0.55 or holm_res["C1"]["p_adjusted"] >= 1e-3,
        ),
        _contrast_row(
            "C2", "H1b", "Tier-B SOTA Complementarity (Freedman-Lane) + Null-B R^2",
            c2_est,
            holm_res["C2"]["p_adjusted"] < 1e-3 and c2_est >= 0.015 and (null_b_all.get("r2_null_b_oof") or 0.0) < 0.85,
            holm_res["C2"]["p_adjusted"] >= 1e-3 or (null_b_all.get("r2_null_b_oof") or 0.0) >= 0.85 or (null_b_all.get("auroc_res_null_b") or 1.0) < 0.55,
        ),
        _contrast_row(
            "C3", "H1c", "Random-POS Bipartition Null + Genre Cohen's d vs ModernBERT-L PHD",
            c3_est,
            c3_est >= 0.15 and (genre_reduction_vs_mb or 0.0) >= 0.50 and holm_res["C3"]["reject"],
            (genre_reduction_vs_mb is not None and genre_reduction_vs_mb < 0.25) or c3_est < 0.08,
        ),
        _contrast_row(
            "C4", "H2a", "TOPOSHEAR-LR vs Study-1 Static PH & PHD (ModernBERT-L & roberta-base)",
            c4_est,
            (c4_est is not None and c4_est >= 0.025 and min(c4_tpr_deltas) >= 0.03 and holm_res["C4"]["reject"]),
            (c4_est is not None and c4_est < 0.01),
        ),
        _contrast_row(
            "C5", "H2b", "TOPOSHEAR-LR vs Study-4 POS-Centroid CPI-E",
            c5_est,
            (c5_est is not None and c5_est >= 0.025 and float(c5_res["tpr1_boot"]["point_delta"]) >= 0.03 and holm_res["C5"]["reject"]),
            (c5_est is not None and c5_est < 0.01),
        ),
        _contrast_row(
            "C6", "H2c", "TOPOSHEAR-LR vs Metric-Shear-Only + Gibbs MLM-Infill retention",
            c6_est,
            (c6_est is not None and c6_est >= 0.02 and (c6_res.get("mlm_infill_lift_retention") or 1.0) >= 0.75 and holm_res["C6"]["reject"]),
            (c6_res.get("available") and float(c6_res["sauc_boot"]["point_delta"]) < 0.01) or (c6_res.get("mlm_infill_lift_retention") is not None and c6_res["mlm_infill_lift_retention"] < 0.60),
        ),
        _contrast_row(
            "C7", "H3a", "OOD Generator Transfer + Beats Shallow POS/Stylometric LR",
            auroc_drop_ood,
            (auroc_drop_ood is not None and auroc_drop_ood <= 0.06 and (tpr1_drop_ood or 0.0) <= 0.10 and holm_res["C7"]["reject"]),
            (tpr1_drop_ood is not None and tpr1_drop_ood > 0.20) or float(dl_shallow["delta"]) < 0.0,
        ),
        _contrast_row(
            "C8", "H3b", "Worst-Family OOD TPR@1%FPR vs Supervised OR +3pp over LAPD/CPD (Bonf-2)",
            c8_detail.get("c8b_delta_tpr_1pct"),
            holm_res["C8"]["reject"],
            not holm_res["C8"]["reject"],
        ),
        _contrast_row(
            "C9", "H4a", "Locked 2-Feat Fusion under EASE + Paraphrase vs Matched-Capacity Fusion",
            c9_res.get("delta_tpr_1pct_vs_1d"),
            bool(c9_res.get("available") and (c9_res.get("delta_tpr_1pct_vs_1d") or 0.0) >= 0.05 and (c9_res.get("standalone_retention") or 0.0) >= 0.65 and holm_res["C9"]["reject"]),
            bool(c9_res.get("available") and (c9_res.get("standalone_ease_para_tpr_1pct") or 0.0) < 0.15),
        ),
        _contrast_row(
            "C10", "H4b", "2D AI-Editing Separation + article_deletion U_F/M_F Channel Shift",
            c10_res.get("auroc_2d_edit_vs_pure_ai"),
            bool(c10_res.get("available") and (c10_res.get("auroc_2d_edit_vs_pure_ai") or 0.0) >= 0.72 and holm_res["C10"]["reject"]),
            bool(c10_res.get("available") and (c10_res.get("auroc_2d_edit_vs_pure_ai") or 1.0) < 0.62),
        ),
        _contrast_row(
            "C11", "H5a", "Pooled Raw ESL FPR <= 3.5% (CP 1-sided <= 5.0%) & Edit Drift <= 2.5pp",
            esl_topo.get("esl_raw_fpr_1pct"),
            bool(
                esl_topo.get("esl_raw_fpr_1pct") is not None
                and esl_topo["esl_raw_fpr_1pct"] <= 0.035
                and (esl_topo.get("esl_raw_cp_one_sided_95_upper") or 1.0) <= 0.05
                and (esl_topo.get("paired_edit_drift") or 0.0) <= 0.025
                and holm_res["C11"]["reject"]
            ),
            bool(
                (esl_topo.get("esl_raw_fpr_1pct") is not None and esl_topo["esl_raw_fpr_1pct"] > 0.08)
                or (esl_topo.get("paired_edit_drift") is not None and esl_topo["paired_edit_drift"] > 0.05)
            ),
        ),
        _contrast_row(
            "C12", "H5b", "Iso-PPL ESL-vs-AI AUROC >= 0.72 (Obuchowski DeLong IUT vs Binoculars & LAPD)",
            c12_res.get("auroc_toposhear"),
            bool(c12_res.get("auroc_toposhear") is not None and c12_res["auroc_toposhear"] >= 0.72 and holm_res["C12"]["reject"]),
            bool(c12_res.get("auroc_toposhear") is not None and c12_res["auroc_toposhear"] < 0.62),
        ),
    ]

    # 5. Disjoint Null-A Sensitivity Subsets (|C|,|F| >= 31 AND strict ov_C == ov_F == 0)
    disjoint_sens = _compute_r3a1_subsets(df, eval_all_mask, y_all, s_primary, comps_all, primary_fit["thresholds"], bootstrap_b, seed)

    # 6. Attack breakdown (for Fig 3) + 2x2 coupling matrices + optional Stage-4 depth sweep (for Fig 5)
    attack_breakdown = _compute_attack_breakdown(
        df, eval_all_mask, y_all, comps_all, detector_fits, bootstrap_b=min(bootstrap_b, 500), seed=seed
    )
    coupling_2x2 = reconstruct_2x2_coupling_matrices(df.loc[eval_all_mask], operator="nts")
    depth_sweep = _load_depth_sweep_summary(results_dir / "stage4" / "depth_sweep_28layers.parquet")

    # 7. Mechanistic decomposition table (shared format for Fig 1)
    mech_rows = _build_mechanistic_rows(
        detector_metrics,
        rp_summary=rp_summary,
        split_key="eval_all",
    )

    # Write CSV outputs
    holm_csv = results_dir / "holm_m12_table.csv"
    det_csv = results_dir / "detector_comparison_table.csv"
    esl_csv = results_dir / "esl_fairness_table.csv"
    mech_csv = results_dir / "mechanistic_decomposition_table.csv"

    _atomic_write_csv(holm_csv, pd.DataFrame(holm_rows))
    _atomic_write_csv(det_csv, pd.DataFrame(detector_csv_rows))
    _atomic_write_csv(esl_csv, pd.DataFrame(esl_csv_rows))
    _atomic_write_csv(mech_csv, pd.DataFrame(mech_rows))

    for det_k, diag_val in scalar_non_finite_diagnostics.items():
        if det_k in detector_metrics:
            detector_metrics[det_k]["non_finite_diagnostics"] = diag_val

    summary: dict[str, Any] = {
        "mode": "full",
        "mode_detection": dict(mode_info),
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "seed": seed,
        "bootstrap_b": bootstrap_b,
        "n_permutations": n_permutations,
        "locked_schema_name": schema_name,
        "locked_schema_dims": len(schema_cols),
        "n_total_docs": int(len(df)),
        "split_counts": {k: int(np.sum(v)) for k, v in {
            "dev_fit": dev_mask, "calib": calib_mask, "calib_native": calib_native_mask,
            "eval_raid": eval_raid_mask, "detectrl_x": detectrl_mask,
            "eval_slice3": slice3_mask, "mage": mage_mask, "eval_esl": eval_esl_mask,
        }.items()},
        "primary_calibration": {
            "best_c": primary_fit["best_c"],
            "platt_a": primary_fit["platt_a"],
            "platt_b": primary_fit["platt_b"],
            "thresholds": primary_fit["thresholds"],
        },
        "detectors": detector_metrics,
        "mechanistic_decomposition": mech_rows,
        "holm_m12": holm_rows,
        "secondary_bh_fdr": bh_secondary,
        "confounds_and_nulls": {
            "tier_a_pooled": {k: v for k, v in tier_a_pooled.items() if k not in ("s_perp", "eta_0_oof")},
            "tier_a_raid": {k: v for k, v in tier_a_raid.items() if k not in ("s_perp", "eta_0_oof")} if tier_a_raid else None,
            "tier_a_ood": {k: v for k, v in tier_a_ood.items() if k not in ("s_perp", "eta_0_oof")} if tier_a_ood else None,
            "tier_b_pooled": {k: v for k, v in tier_b_pooled.items() if k not in ("s_perp", "eta_0_oof", "eta_full_oof")},
            "tier_b_raid": {k: v for k, v in tier_b_raid.items() if k not in ("s_perp", "eta_0_oof", "eta_full_oof")} if tier_b_raid else None,
            "tier_b_ood": {k: v for k, v in tier_b_ood.items() if k not in ("s_perp", "eta_0_oof", "eta_full_oof")} if tier_b_ood else None,
            "tier_b_covariates": tier_b_names,
            "null_b_all": null_b_all,
            "null_b_ge38": null_b_ge38,
            "random_pos_null": rp_summary,
            "single_subword_only": single_subword_summary,
            "disjoint_null_a_sensitivity": disjoint_sens,
            "genre_cohens_d": {
                "toposhear": genre_topo,
                "phd_modernbert_large": genre_phd_mb,
                "phd_roberta_base": genre_phd_rb,
                "reduction_vs_modernbert_phd": genre_reduction_vs_mb,
            },
        },
        "contrast_details": {
            "C4": c4_comps,
            "C5": c5_res,
            "C6": c6_res,
            "C7": c7_res,
            "C8": c8_detail,
            "C9": c9_res,
            "C10": c10_res,
            "C11": {"cap_p": p_c11_cap, "reductions": c11_reductions},
            "C12": c12_res,
        },
        "esl_fairness": {
            "detectors": esl_res["detectors"],
            "iso_ppl_matching": {
                k: v for k, v in esl_res["iso_ppl_matching"].items() if k not in ("esl_indices", "ai_indices")
            },
        },
        "attack_breakdown": attack_breakdown,
        "coupling_2x2_nts": coupling_2x2,
        "depth_sweep_28layers": depth_sweep,
    }

    summary_path = results_dir / "stage5_summary.json"
    _atomic_write_json(summary_path, summary)
    _write_stage5_manifest(
        repo_root=repo_root,
        manifests_dir=manifests_dir,
        mode="full",
        emitted_files=[summary_path, holm_csv, det_csv, esl_csv, mech_csv],
        seed=seed,
        schema_name=schema_name,
    )
    return summary


# ---------------------------------------------------------------------------
# HONEST NEGATIVE MODE PIPELINE (Stage-0 Pilot + Diagnostics Deconstruction)
# ---------------------------------------------------------------------------


def run_honest_negative_analysis(
    *,
    repo_root: Path,
    results_dir: Path,
    manifests_dir: Path,
    bootstrap_b: int,
    n_permutations: int,
    seed: int,
    mode_info: Mapping[str, Any],
) -> dict[str, Any]:
    man_path = results_dir / "stage0_pilot_manifest.parquet"
    lm_path = results_dir / "b0_3_pilot_lm.parquet"
    mb_path = results_dir / "b0_4_modernbert_pilot.parquet"
    rob_path = results_dir / "b0_5_roberta_pilot.parquet"
    kill_path = results_dir / "stage0_kill_gate_report.json"
    b04_man_path = manifests_dir / "b0_4_modernbert_pilot.json"

    for label, p in (("stage0_pilot_manifest", man_path), ("b0_4_modernbert_pilot", mb_path)):
        if not p.is_file():
            raise FileNotFoundError(f"Missing required Stage-0 artifact ({label}): {p}")

    stage0_report = json.loads(kill_path.read_text(encoding="utf-8")) if kill_path.is_file() else None
    b04_diag = (
        json.loads(b04_man_path.read_text(encoding="utf-8")).get("diagnostics", {})
        if b04_man_path.is_file()
        else {}
    )

    df = pd.read_parquet(man_path).copy()
    df["doc_id"] = df["doc_id"].astype(str)
    df = df.drop_duplicates(subset=["doc_id"], keep="last").sort_values("doc_id").reset_index(drop=True)
    if lm_path.is_file():
        df = _merge_if_exists(df, lm_path)
    df = _merge_if_exists(df, mb_path)
    df = _normalize_null_b_columns(df)

    # Strictly isolate RAID pilot subset for 5-fold component-GroupKFold OOF training (exclude ESL docs!)
    raid_mask = (df["source"].astype(str).str.lower() == "raid").to_numpy()
    esl_mask = ~raid_mask
    if int(np.sum(raid_mask)) < 20:
        raise ValueError("Honest-negative pilot requires >= 20 RAID pilot docs for 5-fold OOF evaluation")

    df_raid = df.loc[raid_mask].reset_index(drop=True)
    df_esl = df.loc[esl_mask].reset_index(drop=True)

    y_raid = df_raid["is_ai"].astype(int).to_numpy()
    comps_raid = df_raid["component_id"].astype(str).to_numpy()
    folds = make_component_group_kfold(comps_raid, y_raid, n_splits=5, seed=seed)

    schema_cols, schema_name = _detect_schema_columns(df_raid, stage0_report)
    if not schema_cols:
        raise ValueError("No TOPOSHEAR schema columns found in b0_4_modernbert_pilot.parquet")

    # Helper to train 5-fold OOF on RAID pilot and score both RAID (OOF) and ESL (full-pilot fit)
    detector_raid_scores: dict[str, np.ndarray] = {}
    detector_raid_probs: dict[str, np.ndarray] = {}
    detector_all_scores: dict[str, np.ndarray] = {}
    detector_thresholds: dict[str, dict[str, Any]] = {}

    def _register_lr_detector(name: str, cols: list[str], source_df: pd.DataFrame = df) -> None:
        if not cols or not all(c in source_df.columns for c in cols):
            return
        x_r = source_df.loc[raid_mask, cols].to_numpy(dtype=np.float64)
        x_e = source_df.loc[esl_mask, cols].to_numpy(dtype=np.float64) if int(np.sum(esl_mask)) > 0 else None
        oof_l, oof_p, esl_l, _ = fit_oof_lr(x_r, y_raid, comps_raid, folds, X_extra=x_e, seed=seed)
        detector_raid_scores[name] = oof_l
        detector_raid_probs[name] = oof_p
        full_s = np.zeros(len(source_df), dtype=np.float64)
        full_s[raid_mask] = oof_l
        if esl_l is not None:
            full_s[esl_mask] = esl_l
        detector_all_scores[name] = full_s
        detector_thresholds[name] = calibrate_native_thresholds(oof_l[y_raid == 0])

    _register_lr_detector("TOPOSHEAR-LR", schema_cols)
    if all(c in df.columns for c in CORE_36_COLUMNS):
        _register_lr_detector("TOPOSHEAR-LR-Core36", list(CORE_36_COLUMNS))

    # Zero-shot TOPOSHEAR-ZS-0 (calibrated strictly on RAID native human OOF docs)
    native_raid_full = raid_mask & (df["is_ai"].astype(int).to_numpy() == 0)
    if all(f"w2_{d}_nts" in df.columns and f"w3_{d}_nts" in df.columns for d in CANONICAL_DEPTH_KEYS):
        zs0_all = compute_toposhear_zs0(df, native_raid_full)
        detector_raid_scores["TOPOSHEAR-ZS-0"] = zs0_all[raid_mask]
        detector_raid_probs["TOPOSHEAR-ZS-0"] = expit(np.clip(zs0_all[raid_mask], -35.0, 35.0))
        detector_all_scores["TOPOSHEAR-ZS-0"] = zs0_all
        detector_thresholds["TOPOSHEAR-ZS-0"] = calibrate_native_thresholds(zs0_all[native_raid_full])

    # Gibbs MLM-Infill on ModernBERT-large
    infill_cols = [f"infill_{c}" for c in schema_cols if f"infill_{c}" in df.columns]
    if len(infill_cols) == len(schema_cols):
        _register_lr_detector("TOPOSHEAR-LR-MLM-Infill", infill_cols)

    # Random-POS Bipartition Null
    rp_cols = [f"randpos_{c}" for c in schema_cols if f"randpos_{c}" in df.columns]
    if len(rp_cols) == len(schema_cols):
        _register_lr_detector("Random-POS-Null", rp_cols)

    # Mechanistic controls
    _register_lr_detector("Study1-Static-PH", _get_study1_cols(df))
    _register_lr_detector("Study4-POS-Centroid-CPI-E", _get_cpie_cols(df))
    _register_lr_detector("Metric-Shear-Only", _get_metric_shear_cols(df))

    # DivEye (9 raw surprisal features -> OOF LR/GBT surrogate on pilot)
    diveye_cols = [c for c in df.columns if c.startswith("diveye_") and c != "diveye_xgb_prob"]
    if diveye_cols:
        _register_lr_detector("DivEye", sorted(diveye_cols))

    # 1D & PHD scalar baselines (align PHD non-finite fallback with toposhear.baselines ambient_dim)
    pilot_scalars: tuple[tuple[str, tuple[str, ...], int | None, float], ...] = (
        ("LAPD", ("lapd_score", "lapd_std_qwen1p5", "lapd_std"), None, 0.0),
        ("CPD-k1", ("cpd_k1_score", "cpd_k1_base"), None, 0.0),
        ("RelPPR", ("relppr_ratio", "relppr_ratio_qwen1p5", "relppr_base"), None, 0.0),
        ("Binoculars", ("binoculars_score", "binoculars_ratio"), None, 0.0),
        ("Fast-DetectGPT", ("fast_detectgpt_score", "fast_detectgpt_qwen1p5"), None, 0.0),
        ("PHD-roberta-base", ("phd_roberta_base",), -1, 768.0),
        ("PHD-ModernBERT-large", ("phd_modernbert_large",), -1, 1024.0),
    )
    scalar_non_finite_diagnostics: dict[str, dict[str, Any]] = {}
    phd_mb_finite_raid_mask: np.ndarray | None = None
    for det_name, cands, exp_sign, nan_fill in pilot_scalars:
        col = _first_present_col(df, cands)
        if col is None:
            continue
        raw_all = df[col].to_numpy(dtype=np.float64)
        fin_all = np.isfinite(raw_all)
        n_nan_total = int(np.sum(~fin_all))
        vals_all = _clean_float_array(raw_all, fill=nan_fill)
        vals_r = vals_all[raid_mask]
        if float(np.std(vals_r)) <= 1e-12:
            continue
        sign = 1
        if exp_sign is not None:
            sign = 1 if exp_sign >= 0 else -1
        elif compute_auroc(y_raid, vals_r) < 0.5:
            sign = -1
        oriented_all = sign * vals_all
        oriented_r = oriented_all[raid_mask]
        detector_raid_scores[det_name] = oriented_r
        mu_r, sd_r = float(np.mean(oriented_r)), max(float(np.std(oriented_r)), 1e-8)
        detector_raid_probs[det_name] = expit(np.clip((oriented_r - mu_r) / sd_r, -35.0, 35.0))
        detector_all_scores[det_name] = oriented_all
        detector_thresholds[det_name] = calibrate_native_thresholds(oriented_r[y_raid == 0])

        if det_name == "PHD-ModernBERT-large":
            fin_r = fin_all[raid_mask]
            fin_e = fin_all[esl_mask]
            phd_mb_finite_raid_mask = fin_r
            diag: dict[str, Any] = {
                "column": col,
                "fallback_value": float(nan_fill),
                "n_total": int(len(raw_all)),
                "n_nan_total": n_nan_total,
                "nan_rate_total": round(float(n_nan_total / max(1, len(raw_all))), 6),
                "n_raid": int(len(fin_r)),
                "n_nan_raid": int(np.sum(~fin_r)),
                "nan_rate_raid": round(float(np.sum(~fin_r) / max(1, len(fin_r))), 6),
                "n_nan_raid_human": int(np.sum((~fin_r) & (y_raid == 0))),
                "n_nan_raid_ai": int(np.sum((~fin_r) & (y_raid == 1))),
                "n_esl": int(len(fin_e)),
                "n_nan_esl": int(np.sum(~fin_e)),
                "nan_rate_esl": round(float(np.sum(~fin_e) / max(1, len(fin_e))), 6),
            }
            if int(np.sum(fin_r)) >= 20 and len(np.unique(y_raid[fin_r])) == 2:
                fin_scores = (sign * raw_all[raid_mask])[fin_r]
                fin_y = y_raid[fin_r]
                fin_thr = calibrate_native_thresholds(fin_scores[fin_y == 0])
                diag["finite_only_raid"] = {
                    "n_finite": int(np.sum(fin_r)),
                    "n_finite_human": int(np.sum(fin_y == 0)),
                    "n_finite_ai": int(np.sum(fin_y == 1)),
                    "auroc": round(float(compute_auroc(fin_y, fin_scores)), 6),
                    "sauc_1pct": round(float(compute_sauc_at_fpr(fin_y, fin_scores, max_fpr=0.01)), 6),
                    "tpr_1pct": round(float(np.mean(fin_scores[fin_y == 1] >= fin_thr["tau_1pct"])), 6),
                    "tpr_5pct": round(float(np.mean(fin_scores[fin_y == 1] >= fin_thr["tau_5pct"])), 6),
                    "fpr_1pct_native": round(float(np.mean(fin_scores[fin_y == 0] >= fin_thr["tau_1pct"])), 6),
                    "fpr_5pct_native": round(float(np.mean(fin_scores[fin_y == 0] >= fin_thr["tau_5pct"])), 6),
                    "tau_1pct": round(float(fin_thr["tau_1pct"]), 6),
                    "tau_5pct": round(float(fin_thr["tau_5pct"]), 6),
                }
            scalar_non_finite_diagnostics[det_name] = diag

    # Cross-backbone RoBERTa-large consistency (if b0_5_roberta_pilot.parquet exists)
    roberta_consistency: dict[str, Any] = {"present": False}
    if rob_path.is_file():
        df_rob = pd.read_parquet(rob_path)
        df_rob["doc_id"] = df_rob["doc_id"].astype(str)
        merged_rob = df[["doc_id"]].merge(df_rob.drop_duplicates("doc_id"), on="doc_id", how="left")
        rob_cols, _ = _detect_schema_columns(merged_rob, stage0_report)
        if len(rob_cols) == len(schema_cols) and merged_rob.loc[raid_mask, rob_cols].notna().all().all():
            x_rr = merged_rob.loc[raid_mask, rob_cols].to_numpy(dtype=np.float64)
            x_re = merged_rob.loc[esl_mask, rob_cols].to_numpy(dtype=np.float64) if int(np.sum(esl_mask)) > 0 else None
            oof_rl, oof_rp, esl_rl, _ = fit_oof_lr(x_rr, y_raid, comps_raid, folds, X_extra=x_re, seed=seed)
            detector_raid_scores["TOPOSHEAR-LR-RoBERTa-large"] = oof_rl
            detector_raid_probs["TOPOSHEAR-LR-RoBERTa-large"] = oof_rp
            full_rl = np.zeros(len(df), dtype=np.float64)
            full_rl[raid_mask] = oof_rl
            if esl_rl is not None:
                full_rl[esl_mask] = esl_rl
            detector_all_scores["TOPOSHEAR-LR-RoBERTa-large"] = full_rl
            detector_thresholds["TOPOSHEAR-LR-RoBERTa-large"] = calibrate_native_thresholds(oof_rl[y_raid == 0])

            s_mb = detector_raid_scores["TOPOSHEAR-LR"]
            dl_mb_rob = _safe_delong(comps_raid, y_raid, s_mb, oof_rl)
            corr = float(np.corrcoef(s_mb, oof_rl)[0, 1]) if float(np.std(s_mb)) > 0 and float(np.std(oof_rl)) > 0 else 0.0
            roberta_consistency = {
                "present": True,
                "modernbert_auroc": compute_auroc(y_raid, s_mb),
                "roberta_auroc": compute_auroc(y_raid, oof_rl),
                "roberta_sauc_1pct": compute_sauc_at_fpr(y_raid, oof_rl, max_fpr=0.01),
                "score_pearson_r": corr,
                "delong_modernbert_vs_roberta": dl_mb_rob,
            }
            rob_inf_cols = [f"infill_{c}" for c in rob_cols if f"infill_{c}" in merged_rob.columns]
            if len(rob_inf_cols) == len(rob_cols) and merged_rob.loc[raid_mask, rob_inf_cols].notna().all().all():
                _register_lr_detector("TOPOSHEAR-LR-RoBERTa-large-Infill", rob_inf_cols, source_df=merged_rob)
                roberta_consistency["roberta_infill_auroc"] = compute_auroc(
                    y_raid, detector_raid_scores["TOPOSHEAR-LR-RoBERTa-large-Infill"]
                )
            rob_cpie_cols = _get_cpie_cols(merged_rob)
            if rob_cpie_cols and merged_rob.loc[raid_mask, rob_cpie_cols].notna().all().all():
                _register_lr_detector("Study4-POS-Centroid-CPI-E-RoBERTa-large", rob_cpie_cols, source_df=merged_rob)
                roberta_consistency["roberta_cpie_auroc"] = compute_auroc(
                    y_raid, detector_raid_scores["Study4-POS-Centroid-CPI-E-RoBERTa-large"]
                )
                roberta_consistency["roberta_cpie_sauc_1pct"] = compute_sauc_at_fpr(
                    y_raid, detector_raid_scores["Study4-POS-Centroid-CPI-E-RoBERTa-large"], max_fpr=0.01
                )
            rob_met_cols = _get_metric_shear_cols(merged_rob)
            if rob_met_cols and merged_rob.loc[raid_mask, rob_met_cols].notna().all().all():
                _register_lr_detector("Metric-Shear-Only-RoBERTa-large", rob_met_cols, source_df=merged_rob)
                roberta_consistency["roberta_metric_shear_auroc"] = compute_auroc(
                    y_raid, detector_raid_scores["Metric-Shear-Only-RoBERTa-large"]
                )
                roberta_consistency["roberta_metric_shear_sauc_1pct"] = compute_sauc_at_fpr(
                    y_raid, detector_raid_scores["Metric-Shear-Only-RoBERTa-large"], max_fpr=0.01
                )

    # Evaluate every pilot detector + paired comparisons vs TOPOSHEAR-LR
    s_topo = detector_raid_scores["TOPOSHEAR-LR"]
    detector_metrics: dict[str, Any] = {}
    detector_csv_rows: list[dict[str, Any]] = []
    paired_vs_topo: dict[str, Any] = {}

    for det_name, s_vec in detector_raid_scores.items():
        m_res = evaluate_detector_on_subset(
            y_raid,
            s_vec,
            detector_raid_probs.get(det_name),
            comps_raid,
            detector_thresholds[det_name],
            bootstrap_b=bootstrap_b,
            seed=seed,
            compute_cis=True,
        )
        detector_metrics[det_name] = {
            "calib_thresholds": detector_thresholds[det_name],
            "splits": {"pilot_raid_oof": m_res},
        }
        if det_name != "TOPOSHEAR-LR":
            dl = _safe_delong(comps_raid, y_raid, s_topo, s_vec)
            b_sauc = _safe_bootstrap_diff(
                comps_raid, y_raid, s_topo, s_vec,
                lambda yt, sc: compute_sauc_at_fpr(yt, sc, max_fpr=0.01),
                bootstrap_b=bootstrap_b, seed=seed + 70,
            )
            paired_vs_topo[det_name] = {"delong": dl, "sauc_1pct_boot": b_sauc}
        detector_csv_rows.append(
            {
                "detector": det_name,
                "split": "pilot_raid_oof",
                "n": m_res["n"],
                "auroc": round(m_res["auroc"], 6) if m_res["auroc"] is not None else None,
                "auroc_ci_lo": round(m_res["auroc_ci95"][0], 6) if m_res.get("auroc_ci95") and m_res["auroc_ci95"][0] is not None else None,
                "auroc_ci_hi": round(m_res["auroc_ci95"][1], 6) if m_res.get("auroc_ci95") and m_res["auroc_ci95"][1] is not None else None,
                "auprc": round(m_res["auprc"], 6) if m_res["auprc"] is not None else None,
                "sauc_1pct": round(m_res["sauc_1pct"], 6) if m_res["sauc_1pct"] is not None else None,
                "sauc_ci_lo": round(m_res["sauc_1pct_ci95"][0], 6) if m_res.get("sauc_1pct_ci95") and m_res["sauc_1pct_ci95"][0] is not None else None,
                "sauc_ci_hi": round(m_res["sauc_1pct_ci95"][1], 6) if m_res.get("sauc_1pct_ci95") and m_res["sauc_1pct_ci95"][1] is not None else None,
                "tpr_1pct": round(m_res["tpr_1pct"], 6) if m_res["tpr_1pct"] is not None else None,
                "fpr_1pct": round(m_res["fpr_1pct"], 6) if m_res["fpr_1pct"] is not None else None,
                "tpr_5pct": round(m_res["tpr_5pct"], 6) if m_res["tpr_5pct"] is not None else None,
                "delta_auroc_vs_toposhear": (
                    round(float(-paired_vs_topo[det_name]["delong"]["delta"]), 6)
                    if det_name in paired_vs_topo
                    else 0.0
                ),
                "p_delong_vs_toposhear": (
                    float(paired_vs_topo[det_name]["delong"]["p_two_sided"])
                    if det_name in paired_vs_topo
                    else None
                ),
            }
        )

    # Tier-A residualization & 18-dim Null-B attribution on RAID pilot
    z_tier_a, tier_a_names = _extract_matrix_by_aliases(df_raid, TIER_A_COVARIATE_ALIASES)
    tier_a_res = tier_a_residualized_test(
        comps_raid, y_raid, s_topo, z_tier_a, n_splits=5, n_permutations=n_permutations, seed=seed
    )

    nb_present = [c for c in NULL_B_18_COLUMNS if c in df_raid.columns]
    null_b_all: dict[str, Any] = {"available": False, "r2_null_b_oof": None, "auroc_res_null_b": None}
    null_b_ge38: dict[str, Any] = {"available": False, "r2_null_b_oof": None, "auroc_res_null_b": None}
    if nb_present:
        nb_mat = _clean_float_array(df_raid[nb_present].to_numpy(dtype=np.float64))
        null_b_all = {
            "available": True,
            **{
                k: v
                for k, v in null_b_attribution_test(comps_raid, y_raid, s_topo, nb_mat, n_splits=5, seed=seed).items()
                if k not in ("s_hat_oof", "s_res")
            },
        }
        if "content_count" in df_raid.columns:
            m38 = (df_raid["content_count"].to_numpy() >= NULL_B_FULL_BUDGET_FLOOR)
            if int(np.sum(m38)) >= 25 and len(np.unique(y_raid[m38])) == 2:
                null_b_ge38 = {
                    "available": True,
                    "n": int(np.sum(m38)),
                    **{
                        k: v
                        for k, v in null_b_attribution_test(
                            comps_raid[m38], y_raid[m38], s_topo[m38], nb_mat[m38], n_splits=5, seed=seed
                        ).items()
                        if k not in ("s_hat_oof", "s_res")
                    },
                }

    # Random-POS Bipartition Null collapse summary
    rp_summary: dict[str, Any] = {"available": False, "auroc": 0.5, "sauc_1pct": 0.0, "delta_auroc": 0.0}
    if "Random-POS-Null" in detector_raid_scores:
        s_rp = detector_raid_scores["Random-POS-Null"]
        dl_rp = paired_vs_topo["Random-POS-Null"]["delong"]
        rp_summary = {
            "available": True,
            "auroc": compute_auroc(y_raid, s_rp),
            "sauc_1pct": compute_sauc_at_fpr(y_raid, s_rp, max_fpr=0.01),
            "delta_auroc": dl_rp["delta"],
            "p_one_sided_gt": dl_rp["p_one_sided_gt"],
        }

    # [MASK] vs Gibbs MLM-Infill retention & PPL parity
    infill_summary: dict[str, Any] = {
        "available": "TOPOSHEAR-LR-MLM-Infill" in detector_raid_scores,
        "ppl_parity": b04_diag.get("mlm_infill_ppl_parity")
        or (stage0_report.get("gates", {}).get("gate0_integrity_attrition", {}).get("mlm_infill_ppl_parity") if stage0_report else {}),
    }
    if "TOPOSHEAR-LR-MLM-Infill" in detector_raid_scores:
        auc_m = compute_auroc(y_raid, s_topo)
        auc_i = compute_auroc(y_raid, detector_raid_scores["TOPOSHEAR-LR-MLM-Infill"])
        infill_summary["mask_auroc"] = auc_m
        infill_summary["infill_auroc"] = auc_i
        infill_summary["lift_retention"] = float((auc_i - 0.5) / max(auc_m - 0.5, 1e-9)) if auc_m > 0.5 else 0.0

    # Single-Subword-Only sensitivity
    ss_summary: dict[str, Any] = {"available": False, "n": 0}
    ss_cols = [f"ss_{c}" for c in schema_cols if f"ss_{c}" in df_raid.columns]
    if ss_cols and "ss_m_budget" in df_raid.columns:
        ss_m = (df_raid["ss_m_budget"].to_numpy() > 0) & df_raid[ss_cols].notna().all(axis=1).to_numpy()
        if int(np.sum(ss_m)) >= 25 and len(np.unique(y_raid[ss_m])) == 2:
            ss_folds = make_component_group_kfold(comps_raid[ss_m], y_raid[ss_m], n_splits=5, seed=seed)
            s_ss, p_ss, _, _ = fit_oof_lr(df_raid.loc[ss_m, ss_cols].to_numpy(dtype=np.float64), y_raid[ss_m], comps_raid[ss_m], ss_folds, seed=seed)
            ss_summary = {
                "available": True,
                "n": int(np.sum(ss_m)),
                "coverage_pct": round(100.0 * float(np.mean(ss_m)), 2),
                "auroc": compute_auroc(y_raid[ss_m], s_ss),
                "sauc_1pct": compute_sauc_at_fpr(y_raid[ss_m], s_ss, max_fpr=0.01),
            }

    # Disjoint Null-A sensitivity subsets (|C|,|F|>=31 AND ov_C==ov_F==0)
    disjoint_sens = _compute_r3a1_subsets(
        df_raid, np.ones(len(df_raid), dtype=bool), y_raid, s_topo, comps_raid, detector_thresholds["TOPOSHEAR-LR"], bootstrap_b, seed
    )

    # Genre Cohen's d (evaluate PHD-ModernBERT-large on finite observations so ambient-dim fallback does not distort SD)
    genre_topo = compute_genre_cohens_d(df_raid, s_topo)
    if "PHD-ModernBERT-large" in detector_raid_scores:
        if phd_mb_finite_raid_mask is not None and int(np.sum(phd_mb_finite_raid_mask)) >= 10:
            genre_phd_mb = compute_genre_cohens_d(
                df_raid.loc[phd_mb_finite_raid_mask].reset_index(drop=True),
                detector_raid_scores["PHD-ModernBERT-large"][phd_mb_finite_raid_mask],
            )
            genre_phd_mb["n_nan_excluded"] = int(np.sum(~phd_mb_finite_raid_mask))
        else:
            genre_phd_mb = compute_genre_cohens_d(df_raid, detector_raid_scores["PHD-ModernBERT-large"])
    else:
        genre_phd_mb = {"available": False, "abs_d_sci_vs_creative": None}
    genre_phd_rb = (
        compute_genre_cohens_d(df_raid, detector_raid_scores["PHD-roberta-base"])
        if "PHD-roberta-base" in detector_raid_scores
        else {"available": False, "abs_d_sci_vs_creative": None}
    )
    genre_red_mb = (
        float(1.0 - genre_topo["abs_d_sci_vs_creative"] / max(genre_phd_mb["abs_d_sci_vs_creative"], 1e-12))
        if genre_topo.get("abs_d_sci_vs_creative") is not None and genre_phd_mb.get("abs_d_sci_vs_creative")
        else None
    )

    # ESL pilot FPR at native thresholds + Iso-PPL
    esl_res, esl_csv_rows = evaluate_esl_fairness(
        df,
        detector_all_scores,
        detector_thresholds,
        native_eval_mask=native_raid_full,
        ai_eval_mask=raid_mask & (df["is_ai"].astype(int).to_numpy() == 1),
    )

    # Mechanistic centroid-rigidity vs. translation-invariant shear diagnostics
    # (Exploratory post-kill-gate diagnosis explaining why CPI-E succeeds while centered TOPOSHEAR collapses)
    def _summarize_univariate_family(frame: pd.DataFrame, cols: Sequence[str], y_vec: np.ndarray) -> dict[str, Any]:
        items: list[dict[str, Any]] = []
        for col in cols:
            if col not in frame.columns:
                continue
            vals = _clean_float_array(frame[col].to_numpy(dtype=np.float64))
            if float(np.std(vals)) <= 1e-12:
                continue
            raw_auc = compute_auroc(y_vec, vals)
            dir_auc = max(raw_auc, 1.0 - raw_auc)
            direction = "ai_higher" if raw_auc >= 0.5 else "ai_lower"
            h_v = vals[y_vec == 0]
            a_v = vals[y_vec == 1]
            items.append(
                {
                    "feature": col,
                    "raw_auroc": round(float(raw_auc), 4),
                    "dir_auroc": round(float(dir_auc), 4),
                    "direction": direction,
                    "human_mean": round(float(np.mean(h_v)), 5),
                    "human_std": round(float(np.std(h_v, ddof=1)), 5) if h_v.size > 1 else 0.0,
                    "ai_mean": round(float(np.mean(a_v)), 5),
                    "ai_std": round(float(np.std(a_v, ddof=1)), 5) if a_v.size > 1 else 0.0,
                    "cohens_d_ai_minus_human": round(float(cohens_d(a_v, h_v)), 4),
                }
            )
        items.sort(key=lambda r: r["dir_auroc"], reverse=True)
        by_subfamily: dict[str, Any] = {}
        for fam in ("cpie_cos_", "cpie_ratio_", "cpie_res_"):
            sub = [r for r in items if r["feature"].startswith(fam)]
            if sub:
                by_subfamily[fam.rstrip("_")] = {
                    "n_features": len(sub),
                    "mean_dir_auroc": round(float(np.mean([r["dir_auroc"] for r in sub])), 4),
                    "max_dir_auroc": round(float(max(r["dir_auroc"] for r in sub)), 4),
                    "top_feature": sub[0]["feature"],
                    "mean_cohens_d": round(float(np.mean([r["cohens_d_ai_minus_human"] for r in sub])), 4),
                }
        by_mask_part: dict[str, Any] = {}
        for label_p, token_p in (("content_mask", "_c_"), ("function_mask", "_f_")):
            sub = [r for r in items if token_p in r["feature"]]
            if sub:
                by_mask_part[label_p] = {
                    "n_features": len(sub),
                    "mean_dir_auroc": round(float(np.mean([r["dir_auroc"] for r in sub])), 4),
                    "max_dir_auroc": round(float(max(r["dir_auroc"] for r in sub)), 4),
                }
        return {
            "n_features": len(items),
            "mean_dir_auroc": round(float(np.mean([r["dir_auroc"] for r in items])), 4) if items else None,
            "max_dir_auroc": round(float(items[0]["dir_auroc"]), 4) if items else None,
            "by_subfamily": by_subfamily,
            "by_mask_partition": by_mask_part,
            "top_5": items[:5],
        }

    centroid_rigidity_diagnostics: dict[str, Any] = {
        "modernbert_large": {
            "cpie_univariate": _summarize_univariate_family(df_raid, _get_cpie_cols(df_raid), y_raid),
            "toposhear_univariate": _summarize_univariate_family(df_raid, schema_cols, y_raid),
            "metric_shear_univariate": _summarize_univariate_family(df_raid, _get_metric_shear_cols(df_raid), y_raid),
        },
        "mechanistic_tier_a_survival": {},
    }
    if rob_path.is_file():
        df_rob_diag = pd.read_parquet(rob_path)
        df_rob_diag["doc_id"] = df_rob_diag["doc_id"].astype(str)
        merged_rob_raid = df_raid[["doc_id"]].merge(df_rob_diag.drop_duplicates("doc_id"), on="doc_id", how="left")
        rob_schema_cols, _ = _detect_schema_columns(merged_rob_raid, stage0_report)
        centroid_rigidity_diagnostics["roberta_large"] = {
            "cpie_univariate": _summarize_univariate_family(merged_rob_raid, _get_cpie_cols(merged_rob_raid), y_raid),
            "toposhear_univariate": _summarize_univariate_family(merged_rob_raid, rob_schema_cols, y_raid),
            "metric_shear_univariate": _summarize_univariate_family(merged_rob_raid, _get_metric_shear_cols(merged_rob_raid), y_raid),
        }
        rob_nb_cols = [c for c in NULL_B_18_COLUMNS if c in merged_rob_raid.columns]
        if "TOPOSHEAR-LR-RoBERTa-large" in detector_raid_scores and rob_nb_cols:
            s_rob_lr = detector_raid_scores["TOPOSHEAR-LR-RoBERTa-large"]
            rob_ta = tier_a_residualized_test(
                comps_raid, y_raid, s_rob_lr, z_tier_a, n_splits=5, n_permutations=min(n_permutations, 1000), seed=seed + 11
            )
            rob_nb = null_b_attribution_test(
                comps_raid, y_raid, s_rob_lr, _clean_float_array(merged_rob_raid[rob_nb_cols].to_numpy(dtype=np.float64)),
                n_splits=5, seed=seed + 11
            )
            roberta_consistency["roberta_tier_a"] = {
                k: v for k, v in rob_ta.items() if k not in ("s_perp", "eta_0_oof")
            }
            roberta_consistency["roberta_null_b"] = {
                k: v for k, v in rob_nb.items() if k not in ("s_hat_oof", "s_res")
            }

    for det_key in (
        "TOPOSHEAR-LR",
        "TOPOSHEAR-LR-RoBERTa-large",
        "Study4-POS-Centroid-CPI-E",
        "Study4-POS-Centroid-CPI-E-RoBERTa-large",
        "Study1-Static-PH",
        "Metric-Shear-Only",
        "Metric-Shear-Only-RoBERTa-large",
    ):
        if det_key not in detector_raid_scores:
            continue
        ta_d = tier_a_residualized_test(
            comps_raid, y_raid, detector_raid_scores[det_key], z_tier_a,
            n_splits=5, n_permutations=min(n_permutations, 1000), seed=seed + 23
        )
        centroid_rigidity_diagnostics["mechanistic_tier_a_survival"][det_key] = {
            k: v for k, v in ta_d.items() if k not in ("s_perp", "eta_0_oof")
        }

    # Attack / domain breakdown on pilot + 2x2 coupling matrices
    pilot_fits_wrap = {
        k: {"scores": v, "thresholds": detector_thresholds[k]} for k, v in detector_raid_scores.items()
    }
    attack_breakdown = _compute_attack_breakdown(
        df_raid, np.ones(len(df_raid), dtype=bool), y_raid, comps_raid, pilot_fits_wrap, bootstrap_b=min(bootstrap_b, 500), seed=seed
    )
    coupling_2x2 = reconstruct_2x2_coupling_matrices(df_raid, operator="nts")
    mech_rows = _build_mechanistic_rows(
        detector_metrics,
        rp_summary=rp_summary,
        split_key="pilot_raid_oof",
    )

    det_csv = results_dir / "detector_comparison_table.csv"
    mech_csv = results_dir / "mechanistic_decomposition_table.csv"
    esl_csv = results_dir / "esl_fairness_table.csv"
    _atomic_write_csv(det_csv, pd.DataFrame(detector_csv_rows))
    _atomic_write_csv(mech_csv, pd.DataFrame(mech_rows))
    _atomic_write_csv(esl_csv, pd.DataFrame(esl_csv_rows))

    for det_k, diag_val in scalar_non_finite_diagnostics.items():
        if det_k in detector_metrics:
            detector_metrics[det_k]["non_finite_diagnostics"] = diag_val

    summary: dict[str, Any] = {
        "mode": "honest_negative",
        "mode_detection": dict(mode_info),
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "seed": seed,
        "bootstrap_b": bootstrap_b,
        "n_permutations": n_permutations,
        "locked_schema_name": schema_name,
        "locked_schema_dims": len(schema_cols),
        "n_total_docs": int(len(df)),
        "n_pilot_raid_docs": int(len(df_raid)),
        "n_pilot_esl_docs": int(len(df_esl)),
        "stage0_kill_gate_report": stage0_report,
        "detectors": detector_metrics,
        "paired_vs_toposhear": paired_vs_topo,
        "mechanistic_decomposition": mech_rows,
        "centroid_rigidity_diagnostics": centroid_rigidity_diagnostics,
        "confounds_and_nulls": {
            "tier_a_pooled": {k: v for k, v in tier_a_res.items() if k not in ("s_perp", "eta_0_oof")},
            "tier_a_covariates": tier_a_names,
            "null_b_all": null_b_all,
            "null_b_ge38": null_b_ge38,
            "random_pos_null": rp_summary,
            "mlm_infill": infill_summary,
            "single_subword_only": ss_summary,
            "disjoint_null_a_sensitivity": disjoint_sens,
            "phd_modernbert_large_non_finite": scalar_non_finite_diagnostics.get("PHD-ModernBERT-large", {}),
            "genre_cohens_d": {
                "toposhear": genre_topo,
                "phd_modernbert_large": genre_phd_mb,
                "phd_roberta_base": genre_phd_rb,
                "reduction_vs_modernbert_phd": genre_red_mb,
            },
        },
        "cross_backbone_consistency": roberta_consistency,
        "esl_fairness": {
            "detectors": esl_res["detectors"],
            "iso_ppl_matching": {
                k: v for k, v in esl_res["iso_ppl_matching"].items() if k not in ("esl_indices", "ai_indices")
            },
        },
        "attack_breakdown": attack_breakdown,
        "coupling_2x2_nts": coupling_2x2,
    }

    summary_path = results_dir / "stage5_summary.json"
    _atomic_write_json(summary_path, summary)
    _write_stage5_manifest(
        repo_root=repo_root,
        manifests_dir=manifests_dir,
        mode="honest_negative",
        emitted_files=[summary_path, det_csv, mech_csv, esl_csv],
        seed=seed,
        schema_name=schema_name,
    )
    return summary


# ---------------------------------------------------------------------------
# Shared Sub-Analyses (Disjoint Null-A, Mechanistic Table, Attack Breakdown, Manifest)
# ---------------------------------------------------------------------------


def _compute_r3a1_subsets(
    df: pd.DataFrame,
    eval_mask: np.ndarray,
    y_all: np.ndarray,
    scores: np.ndarray,
    comps: np.ndarray,
    thresholds: Mapping[str, Any],
    bootstrap_b: int,
    seed: int,
) -> dict[str, Any]:
    out: dict[str, Any] = {
        "all_eligible": evaluate_detector_on_subset(
            y_all[eval_mask], scores[eval_mask], None, comps[eval_mask], thresholds,
            bootstrap_b=min(bootstrap_b, 500), seed=seed, compute_cis=True,
        )
    }
    if "content_count" in df.columns and "function_count" in df.columns:
        ge31 = eval_mask & (
            (df["content_count"].to_numpy() >= DISJOINT_SENSITIVITY_FLOOR)
            & (df["function_count"].to_numpy() >= DISJOINT_SENSITIVITY_FLOOR)
        )
        out["ge_31_subset"] = evaluate_detector_on_subset(
            y_all[ge31], scores[ge31], None, comps[ge31], thresholds,
            bootstrap_b=min(bootstrap_b, 500), seed=seed + 1, compute_cis=True,
        )
    else:
        out["ge_31_subset"] = {"n": 0, "auroc": None, "sauc_1pct": None}

    if "strict_disjoint_ov0" in df.columns:
        ov0 = eval_mask & df["strict_disjoint_ov0"].astype(bool).to_numpy()
    elif "null_a_ov_c" in df.columns and "null_a_ov_f" in df.columns:
        ov0 = eval_mask & (df["null_a_ov_c"].to_numpy() == 0.0) & (df["null_a_ov_f"].to_numpy() == 0.0)
    else:
        ov0 = np.zeros(len(df), dtype=bool)
    out["ov_c_eq_ov_f_eq_0_subset"] = evaluate_detector_on_subset(
        y_all[ov0], scores[ov0], None, comps[ov0], thresholds,
        bootstrap_b=min(bootstrap_b, 500), seed=seed + 2, compute_cis=True,
    )
    return out


def _build_mechanistic_rows(
    detector_metrics: Mapping[str, Any],
    *,
    rp_summary: Mapping[str, Any],
    split_key: str,
) -> list[dict[str, Any]]:
    ordered = (
        ("TOPOSHEAR-LR", "TOPOSHEAR-LR (MB-L [MASK])"),
        ("TOPOSHEAR-LR-MLM-Infill", "TOPOSHEAR-LR (MB-L Infill)"),
        ("Study4-POS-Centroid-CPI-E", "Study-4 CPI-E (MB-L)"),
        ("Metric-Shear-Only", "Metric-Shear-Only (MB-L)"),
        ("TOPOSHEAR-LR-RoBERTa-large", "TOPOSHEAR-LR (RoB-L [MASK])"),
        ("TOPOSHEAR-LR-RoBERTa-large-Infill", "TOPOSHEAR-LR (RoB-L Infill)"),
        ("Study4-POS-Centroid-CPI-E-RoBERTa-large", "Study-4 CPI-E (RoB-L)"),
        ("Metric-Shear-Only-RoBERTa-large", "Metric-Shear-Only (RoB-L)"),
        ("Study1-Static-PH", "Study-1 Static PH (RoB-base)"),
        ("PHD-ModernBERT-large", "PHD (ModernBERT-L)"),
        ("PHD-roberta-base", "PHD (roberta-base)"),
        ("Random-POS-Null", "Random-POS Bipartition Null"),
    )
    rows: list[dict[str, Any]] = []
    for key, label in ordered:
        if key in detector_metrics:
            sp = detector_metrics[key]["splits"].get(split_key, {})
            if sp.get("auroc") is not None:
                ci_a = sp.get("auroc_ci95") or [None, None]
                ci_s = sp.get("sauc_1pct_ci95") or [None, None]
                rows.append(
                    {
                        "key": key,
                        "label": label,
                        "n": sp.get("n"),
                        "auroc": round(float(sp["auroc"]), 6),
                        "auroc_ci_lo": round(float(ci_a[0]), 6) if ci_a[0] is not None else None,
                        "auroc_ci_hi": round(float(ci_a[1]), 6) if ci_a[1] is not None else None,
                        "sauc_1pct": round(float(sp["sauc_1pct"]), 6) if sp.get("sauc_1pct") is not None else None,
                        "sauc_ci_lo": round(float(ci_s[0]), 6) if ci_s[0] is not None else None,
                        "sauc_ci_hi": round(float(ci_s[1]), 6) if ci_s[1] is not None else None,
                        "tpr_1pct": round(float(sp["tpr_1pct"]), 6) if sp.get("tpr_1pct") is not None else None,
                    }
                )
        elif key == "Random-POS-Null" and rp_summary.get("available"):
            rows.append(
                {
                    "key": key,
                    "label": label,
                    "n": rp_summary.get("n"),
                    "auroc": round(float(rp_summary["auroc"]), 6),
                    "auroc_ci_lo": None,
                    "auroc_ci_hi": None,
                    "sauc_1pct": round(float(rp_summary.get("sauc_1pct", 0.0)), 6),
                    "sauc_ci_lo": None,
                    "sauc_ci_hi": None,
                    "tpr_1pct": None,
                }
            )
    return rows


def _compute_attack_breakdown(
    df: pd.DataFrame,
    eval_mask: np.ndarray,
    y_all: np.ndarray,
    comps: np.ndarray,
    detector_fits: Mapping[str, Mapping[str, Any]],
    *,
    bootstrap_b: int,
    seed: int,
) -> dict[str, dict[str, Any]]:
    if "attack" not in df.columns:
        return {}
    atk_s = df["attack"].astype(str).str.lower()
    human_eval = eval_mask & (y_all == 0)
    if int(np.sum(human_eval)) < 5:
        return {}

    attack_groups = {
        "clean": eval_mask & (y_all == 1) & atk_s.isin(["clean", "none"]).to_numpy(),
        "ease": eval_mask & (y_all == 1) & (atk_s == "ease").to_numpy(),
        "paraphrase": eval_mask & (y_all == 1) & (atk_s == "paraphrase").to_numpy(),
        "synonym": eval_mask & (y_all == 1) & (atk_s == "synonym").to_numpy(),
        "article_deletion": eval_mask & (y_all == 1) & (atk_s == "article_deletion").to_numpy(),
    }
    focus_dets = [
        d for d in ("TOPOSHEAR-LR", "LAPD", "CPD-k1", "Binoculars", "Fast-DetectGPT", "Sup-ModernBERT-large-3seed")
        if d in detector_fits
    ]
    out: dict[str, dict[str, Any]] = {}
    for atk_name, pos_m in attack_groups.items():
        if int(np.sum(pos_m)) < 5:
            continue
        sub = human_eval | pos_m
        per_det: dict[str, Any] = {}
        for d in focus_dets:
            fit = detector_fits[d]
            if fit.get("raid_barred", False) and atk_name in ("clean", "synonym", "article_deletion"):
                continue
            per_det[d] = evaluate_detector_on_subset(
                y_all[sub],
                fit["scores"][sub],
                None,
                comps[sub],
                fit["thresholds"],
                bootstrap_b=bootstrap_b,
                seed=seed,
                compute_cis=False,
            )
        out[atk_name] = per_det
    return out


def _load_depth_sweep_summary(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {"available": False}
    df_d = pd.read_parquet(path)
    if "layer" not in df_d.columns or "sigma_cross_nts" not in df_d.columns:
        return {"available": False}
    layers_out: list[dict[str, Any]] = []
    for layer_id, grp in df_d.groupby("layer", sort=True):
        y = grp["is_ai"].astype(int).to_numpy()
        sig = _clean_float_array(grp["sigma_cross_nts"].to_numpy())
        auroc = compute_auroc(y, -sig) if len(np.unique(y)) == 2 else None
        layers_out.append(
            {
                "layer": int(layer_id),
                "n": int(len(grp)),
                "sigma_cross_human": float(np.mean(sig[y == 0])) if np.any(y == 0) else None,
                "sigma_cross_ai": float(np.mean(sig[y == 1])) if np.any(y == 1) else None,
                "auroc_neg_sigma_cross": auroc,
            }
        )
    return {"available": True, "layers": layers_out}


def _write_stage5_manifest(
    *,
    repo_root: Path,
    manifests_dir: Path,
    mode: str,
    emitted_files: Sequence[Path],
    seed: int,
    schema_name: str,
) -> Path:
    manifests_dir.mkdir(parents=True, exist_ok=True)
    artifacts: dict[str, dict[str, Any]] = {}
    for fp in emitted_files:
        if not fp.is_file():
            continue
        try:
            key = fp.resolve().relative_to(repo_root.resolve()).as_posix()
        except ValueError:
            key = fp.name
        artifacts[key] = {
            "bytes": int(fp.stat().st_size),
            "sha256": file_sha256(fp),
        }

    manifest = {
        "stage": "stage5_analysis",
        "mode": mode,
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "seed": seed,
        "locked_schema_name": schema_name,
        "code_hash": feature_code_hash(),
        "script_sha256": file_sha256(Path(__file__).resolve()),
        "artifacts": artifacts,
    }
    out_path = manifests_dir / "stage5_analysis.json"
    _atomic_write_json(out_path, manifest)
    return out_path


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="TOPOSHEAR Stage-5 Offline Statistical Synthesis (full | honest_negative | auto)."
    )
    parser.add_argument("--repo-root", type=Path, default=_REPO_ROOT_DEFAULT)
    parser.add_argument("--data-dir", type=Path, default=None)
    parser.add_argument("--results-dir", type=Path, default=None)
    parser.add_argument("--manifests-dir", type=Path, default=None)
    parser.add_argument("--mode", choices=("auto", "full", "honest_negative"), default="auto")
    parser.add_argument("--bootstrap-b", type=int, default=2000)
    parser.add_argument("--n-permutations", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=GLOBAL_SEED)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    repo_root = args.repo_root.resolve()
    data_dir = (args.data_dir or (repo_root / "data")).resolve()
    results_dir = (args.results_dir or (repo_root / "results")).resolve()
    manifests_dir = (args.manifests_dir or (repo_root / "manifests")).resolve()

    resolved_mode, mode_info = detect_mode(args.mode, data_dir=data_dir, results_dir=results_dir)
    if resolved_mode == "full":
        summary = run_full_analysis(
            repo_root=repo_root,
            data_dir=data_dir,
            results_dir=results_dir,
            manifests_dir=manifests_dir,
            bootstrap_b=int(args.bootstrap_b),
            n_permutations=int(args.n_permutations),
            seed=int(args.seed),
            mode_info=mode_info,
        )
    else:
        summary = run_honest_negative_analysis(
            repo_root=repo_root,
            results_dir=results_dir,
            manifests_dir=manifests_dir,
            bootstrap_b=int(args.bootstrap_b),
            n_permutations=int(args.n_permutations),
            seed=int(args.seed),
            mode_info=mode_info,
        )

    print(
        json.dumps(
            {
                "status": "OK",
                "mode": summary["mode"],
                "locked_schema_name": summary["locked_schema_name"],
                "n_total_docs": summary["n_total_docs"],
                "summary_path": str(results_dir / "stage5_summary.json"),
                "manifest_path": str(manifests_dir / "stage5_analysis.json"),
            },
            indent=2,
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
