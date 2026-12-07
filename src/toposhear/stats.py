"""Cluster-valid statistical evaluation and inference engine for TOPOSHEAR.

Implements:
- Tie-aware ROC, AUROC, AUPRC, standardized partial AUROC (sAUC@alpha), TPR/FPR
- Empirical 99th/95th percentile native calibration thresholds & Clopper-Pearson CIs
- Calibration & saturation diagnostics (debiased ECE, Brier, ceiling saturation)
- Paired component-cluster bootstrap (blocking inference if invalid replicates > 1%)
- Exact Obuchowski (1997) clustered DeLong test (exact i.i.d. DeLong when cluster size = 1)
- Stratified component GroupKFold + Two-Tier Cross-Fitted Residualization & Inference
  with cluster-robust CR1 sandwich Wald and Freedman-Lane s_perp cluster permutation
- Cross-fitted Null-B ridge attribution test
- Holm-Bonferroni (M=12), Intersection-Union Test (IUT), C8 Bonferroni-2, and BH FDR
- Exact Hungarian (with O(N log N) two-pointer greedy fallback) 1-to-1 Iso-PPL matching
- Cohen's d and locked 2-feature calib-fit logistic fusion
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
import inspect
import math
from typing import Any

import numpy as np
from scipy.optimize import linear_sum_assignment, minimize
from scipy.special import expit
from scipy.stats import beta as scipy_beta
from scipy.stats import norm as scipy_norm
from scipy.stats import rankdata
from sklearn.linear_model import LogisticRegression, LogisticRegressionCV, RidgeCV
from sklearn.metrics import average_precision_score
from sklearn.preprocessing import SplineTransformer, StandardScaler

GLOBAL_SEED: int = 20261206
TAU0_NTS: float = 0.02
TAU0_SRTD: float = 0.05
TAU0_LANDSCAPE: float = 0.05

_LOGREG_CV_PARAMS = frozenset(inspect.signature(LogisticRegressionCV.__init__).parameters)


def _as_binary_labels(y_true: Any, *, name: str = "y_true", require_both: bool = True) -> np.ndarray:
    arr = np.asarray(y_true)
    if arr.ndim != 1:
        raise ValueError(f"{name} must be 1D, got shape {arr.shape}")
    if arr.size == 0:
        raise ValueError(f"{name} must be non-empty")
    if arr.dtype == bool:
        out = arr.astype(np.int64)
    else:
        arr_f = np.asarray(arr, dtype=np.float64)
        if not np.all(np.isfinite(arr_f)) or not np.all((arr_f == 0.0) | (arr_f == 1.0)):
            raise ValueError(f"{name} must contain only binary values 0 and 1")
        out = arr_f.astype(np.int64)
    if require_both:
        n_pos = int(np.sum(out == 1))
        if n_pos == 0 or n_pos == out.size:
            raise ValueError(f"{name} must contain both classes 0 and 1")
    return out


def _as_finite_1d(values: Any, *, name: str, min_len: int = 1) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float64)
    if arr.ndim != 1:
        raise ValueError(f"{name} must be 1D, got shape {arr.shape}")
    if arr.size < min_len:
        raise ValueError(f"{name} must have length >= {min_len}, got {arr.size}")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} must contain only finite values")
    return arr


def _as_finite_2d(values: Any, *, name: str) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr.reshape(-1, 1)
    if arr.ndim != 2 or arr.shape[0] == 0 or arr.shape[1] == 0:
        raise ValueError(f"{name} must be a non-empty 2D array, got shape {arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} must contain only finite values")
    return arr


def _encode_components(component_ids: Sequence[Any] | np.ndarray, expected_len: int) -> tuple[np.ndarray, list[Any]]:
    comp_list = list(component_ids)
    if len(comp_list) != expected_len:
        raise ValueError(
            f"component_ids length ({len(comp_list)}) does not match data length ({expected_len})"
        )
    # Deterministic sorted canonical order over unique component identifiers.
    unique_sorted = sorted(set(comp_list), key=lambda x: (type(x).__qualname__, str(x)))
    lookup = {cid: idx for idx, cid in enumerate(unique_sorted)}
    codes = np.asarray([lookup[cid] for cid in comp_list], dtype=np.int64)
    return codes, unique_sorted


def _make_l2_logreg_cv(
    *,
    cv: Any,
    seed: int,
    cs: np.ndarray | None = None,
) -> LogisticRegressionCV:
    """Build an L2-regularized LogisticRegressionCV compatible across sklearn 1.5–1.10+."""
    c_grid = np.logspace(-3, 2, 10) if cs is None else cs
    kwargs: dict[str, Any] = {
        "Cs": c_grid,
        "cv": cv,
        "scoring": "neg_log_loss",
        "solver": "lbfgs",
        "max_iter": 1000,
        "random_state": seed,
    }
    if "l1_ratios" in _LOGREG_CV_PARAMS:
        kwargs["l1_ratios"] = (0.0,)
    if "use_legacy_attributes" in _LOGREG_CV_PARAMS:
        kwargs["use_legacy_attributes"] = False
    return LogisticRegressionCV(**kwargs)


# ---------------------------------------------------------------------------
# 1. Core Tie-Aware Ranking & Threshold Metrics
# ---------------------------------------------------------------------------


def compute_roc_curve(
    y_true: Sequence[int] | np.ndarray,
    scores: Sequence[float] | np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute tie-aware ROC points ``(fpr, tpr, thresholds)``, including ``(0, 0)`` and ``(1, 1)``.

    Matches Study-4 ``evaluation.py`` tie-grouping semantics: identical scores are
    grouped before emitting each ROC point so trapezoidal integration yields
    exact mid-rank Mann-Whitney AUROC and partial AUROC.
    """
    y = _as_binary_labels(y_true, name="y_true", require_both=True)
    s = _as_finite_1d(scores, name="scores")
    if y.size != s.size:
        raise ValueError(f"y_true ({y.size}) and scores ({s.size}) must have equal length")

    n_pos = int(np.sum(y == 1))
    n_neg = int(y.size - n_pos)
    order = np.argsort(-s, kind="mergesort")
    s_sorted = s[order]
    y_sorted = y[order]

    # Identify end index of each tied-score group.
    change_idx = np.flatnonzero(np.diff(s_sorted) != 0.0)
    group_ends = np.append(change_idx, s_sorted.size - 1)

    tps = np.cumsum(y_sorted)[group_ends]
    fps = (group_ends + 1) - tps

    fpr = np.concatenate(([0.0], fps.astype(np.float64) / float(n_neg)))
    tpr = np.concatenate(([0.0], tps.astype(np.float64) / float(n_pos)))
    thresholds = np.concatenate(([np.inf], s_sorted[group_ends]))
    return fpr, tpr, thresholds


def compute_auroc(
    y_true: Sequence[int] | np.ndarray,
    scores: Sequence[float] | np.ndarray,
) -> float:
    """Compute exact tie-aware AUROC in ``[0, 1]``."""
    fpr, tpr, _ = compute_roc_curve(y_true, scores)
    area = float(np.sum(np.diff(fpr) * (tpr[:-1] + tpr[1:]) * 0.5))
    return float(min(1.0, max(0.0, area)))


def compute_auprc(
    y_true: Sequence[int] | np.ndarray,
    scores: Sequence[float] | np.ndarray,
) -> float:
    """Compute tie-aware Area Under the Precision-Recall Curve (average precision)."""
    y = _as_binary_labels(y_true, name="y_true", require_both=True)
    s = _as_finite_1d(scores, name="scores")
    if y.size != s.size:
        raise ValueError(f"y_true ({y.size}) and scores ({s.size}) must have equal length")
    return float(average_precision_score(y, s))


def compute_sauc_at_fpr(
    y_true: Sequence[int] | np.ndarray,
    scores: Sequence[float] | np.ndarray,
    max_fpr: float = 0.01,
) -> float:
    """Compute standardized partial AUROC ``integral_0^{max_fpr} TPR(u) du / max_fpr`` in ``[0, 1]``.

    Matches Study-4 ``evaluation.py::standardized_partial_auroc`` exactly:
    ties are grouped before ROC points are formed, vertical segments contribute
    zero area, and segments straddling ``max_fpr`` are linearly interpolated.
    """
    if isinstance(max_fpr, bool) or not isinstance(max_fpr, (int, float, np.floating)):
        raise TypeError("max_fpr must be numeric")
    target = float(max_fpr)
    if not math.isfinite(target) or not (0.0 < target <= 1.0):
        raise ValueError("max_fpr must be finite and in (0, 1]")

    fpr, tpr, _ = compute_roc_curve(y_true, scores)
    area = 0.0
    for i in range(fpr.size - 1):
        x0 = float(fpr[i])
        y0 = float(tpr[i])
        x1 = float(fpr[i + 1])
        y1 = float(tpr[i + 1])
        if x1 <= target:
            area += (x1 - x0) * (y0 + y1) * 0.5
            continue
        if x0 >= target:
            break
        if x1 == x0:
            continue
        frac = (target - x0) / (x1 - x0)
        y_target = y0 + frac * (y1 - y0)
        area += (target - x0) * (y0 + y_target) * 0.5
        break

    return float(min(1.0, max(0.0, area / target)))


def compute_tpr_at_threshold(
    y_true: Sequence[int] | np.ndarray,
    scores: Sequence[float] | np.ndarray,
    threshold: float,
) -> float:
    """Compute True Positive Rate under rule ``score >= threshold``."""
    y = _as_binary_labels(y_true, name="y_true", require_both=False)
    s = _as_finite_1d(scores, name="scores")
    if y.size != s.size:
        raise ValueError("y_true and scores must have equal length")
    if isinstance(threshold, bool) or not isinstance(threshold, (int, float, np.floating)):
        raise TypeError("threshold must be numeric")
    tau = float(threshold)
    if math.isnan(tau):
        raise ValueError("threshold must not be NaN")
    pos_mask = y == 1
    if not np.any(pos_mask):
        raise ValueError("y_true must contain at least one positive for TPR")
    return float(np.mean(s[pos_mask] >= tau))


def compute_fpr_at_threshold(
    y_true: Sequence[int] | np.ndarray,
    scores: Sequence[float] | np.ndarray,
    threshold: float,
) -> float:
    """Compute False Positive Rate under rule ``score >= threshold``."""
    y = _as_binary_labels(y_true, name="y_true", require_both=False)
    s = _as_finite_1d(scores, name="scores")
    if y.size != s.size:
        raise ValueError("y_true and scores must have equal length")
    if isinstance(threshold, bool) or not isinstance(threshold, (int, float, np.floating)):
        raise TypeError("threshold must be numeric")
    tau = float(threshold)
    if math.isnan(tau):
        raise ValueError("threshold must not be NaN")
    neg_mask = y == 0
    if not np.any(neg_mask):
        raise ValueError("y_true must contain at least one negative for FPR")
    return float(np.mean(s[neg_mask] >= tau))


# ---------------------------------------------------------------------------
# 2. Empirical Native Calibration Thresholds & Clopper-Pearson CI
# ---------------------------------------------------------------------------


def clopper_pearson_ci(
    k: int,
    n: int,
    alpha: float = 0.05,
    one_sided_upper: bool = False,
) -> tuple[float, float]:
    """Exact Clopper-Pearson binomial confidence interval ``(lower, upper)``.

    - When ``one_sided_upper=False``: two-sided ``(1 - alpha)`` exact interval.
    - When ``one_sided_upper=True``: one-sided ``(1 - alpha)`` upper bound ``(0.0, upper)``.
    """
    if isinstance(k, bool) or not isinstance(k, (int, np.integer)):
        raise TypeError("k must be an integer")
    if isinstance(n, bool) or not isinstance(n, (int, np.integer)):
        raise TypeError("n must be an integer")
    k_i, n_i = int(k), int(n)
    if n_i <= 0:
        raise ValueError("n must be positive")
    if k_i < 0 or k_i > n_i:
        raise ValueError(f"k ({k_i}) must lie in [0, n] ([0, {n_i}])")
    if isinstance(alpha, bool) or not isinstance(alpha, (int, float, np.floating)):
        raise TypeError("alpha must be numeric")
    a = float(alpha)
    if not math.isfinite(a) or not (0.0 < a < 1.0):
        raise ValueError("alpha must be finite and in (0, 1)")

    if one_sided_upper:
        upper = 1.0 if k_i == n_i else float(scipy_beta.ppf(1.0 - a, k_i + 1, n_i - k_i))
        return (0.0, upper)

    lower = 0.0 if k_i == 0 else float(scipy_beta.ppf(a / 2.0, k_i, n_i - k_i + 1))
    upper = 1.0 if k_i == n_i else float(scipy_beta.ppf(1.0 - a / 2.0, k_i + 1, n_i - k_i))
    return (lower, upper)


def _empirical_upper_order_threshold(
    sorted_asc: np.ndarray,
    target_fpr: float,
    *,
    tie_safe: bool,
) -> tuple[float, int, int]:
    """Return ``(threshold, k_target, realized_fp_count)`` for rule ``score >= threshold``.

    On ``n = 800`` with ``target_fpr = 0.01``, ``k = ceil(0.01 * 800) = 8`` selects
    ``X_{(792)}`` (8th largest, 0-indexed ``sorted_asc[800 - 8]``), yielding exact
    ``8 / 800 = 1.00%`` calibration false positives when distinct at the boundary.
    """
    n = int(sorted_asc.size)
    k = int(math.ceil(target_fpr * n - 1e-12))
    k = max(1, min(n, k))
    tau = float(sorted_asc[n - k])
    fp_count = int(np.sum(sorted_asc >= tau))
    if tie_safe and fp_count > k:
        tau = math.nextafter(tau, math.inf)
        fp_count = int(np.sum(sorted_asc >= tau))
    return tau, k, fp_count


def calibrate_native_thresholds(
    calib_native_scores: Sequence[float] | np.ndarray,
    *,
    alpha_1: float = 0.01,
    alpha_5: float = 0.05,
    tie_safe: bool = True,
) -> dict[str, Any]:
    """Calibrate frozen native thresholds at exact empirical 99th and 95th percentiles.

    On ``n = 800`` native calibration components:
    - ``tau_1pct`` = 8th largest order statistic ``X_{(792)}`` (``8/800 = 1.00%``,
      exact 2-sided 95% CP CI ``[0.43%, 1.96%]``).
    - ``tau_5pct`` = 40th largest order statistic ``X_{(760)}`` (``40/800 = 5.00%``).
    """
    scores = _as_finite_1d(calib_native_scores, name="calib_native_scores", min_len=1)
    for name, val in (("alpha_1", alpha_1), ("alpha_5", alpha_5)):
        if not math.isfinite(float(val)) or not (0.0 < float(val) < 1.0):
            raise ValueError(f"{name} must be finite and in (0, 1)")

    sorted_asc = np.sort(scores)
    n = int(sorted_asc.size)
    tau_1, k_1, fp_1 = _empirical_upper_order_threshold(
        sorted_asc, float(alpha_1), tie_safe=tie_safe
    )
    tau_5, k_5, fp_5 = _empirical_upper_order_threshold(
        sorted_asc, float(alpha_5), tie_safe=tie_safe
    )

    return {
        "n_calib": n,
        "tau_1pct": tau_1,
        "tau_5pct": tau_5,
        "k_1pct": k_1,
        "k_5pct": k_5,
        "fp_1pct": fp_1,
        "fp_5pct": fp_5,
        "realized_calib_fpr_1pct": float(fp_1 / n),
        "realized_calib_fpr_5pct": float(fp_5 / n),
        "cp_ci_1pct_95": clopper_pearson_ci(fp_1, n, alpha=0.05, one_sided_upper=False),
        "cp_ci_5pct_95": clopper_pearson_ci(fp_5, n, alpha=0.05, one_sided_upper=False),
    }


# ---------------------------------------------------------------------------
# 3. Calibration & Saturation Diagnostics
# ---------------------------------------------------------------------------


def debiased_ece(
    y_true: Sequence[int] | np.ndarray,
    probs: Sequence[float] | np.ndarray,
    n_bins: int = 15,
) -> float:
    """Compute Kumar-Liang-Ma (NeurIPS 2019) debiased L2 Expected Calibration Error."""
    y = _as_binary_labels(y_true, name="y_true", require_both=False).astype(np.float64)
    p = _as_finite_1d(probs, name="probs")
    if y.size != p.size:
        raise ValueError("y_true and probs must have equal length")
    if np.any((p < 0.0) | (p > 1.0)):
        raise ValueError("probs must lie in [0, 1]")
    if isinstance(n_bins, bool) or not isinstance(n_bins, int) or n_bins < 1:
        raise ValueError("n_bins must be an integer >= 1")

    edges = np.linspace(0.0, 1.0, n_bins + 1)
    # Place p == 1.0 inside the final bin [edges[-2], 1.0].
    bin_ids = np.clip(np.searchsorted(edges[1:-1], p, side="right"), 0, n_bins - 1)
    n_total = float(y.size)
    ece_sq = 0.0
    for b in range(n_bins):
        mask = bin_ids == b
        nb = int(np.sum(mask))
        if nb == 0:
            continue
        y_bar = float(np.mean(y[mask]))
        p_bar = float(np.mean(p[mask]))
        sq_err = (p_bar - y_bar) ** 2
        bias = (y_bar * (1.0 - y_bar) / float(nb - 1)) if nb >= 2 else 0.0
        ece_sq += (float(nb) / n_total) * (sq_err - bias)
    return float(math.sqrt(max(0.0, ece_sq)))


def brier_score(
    y_true: Sequence[int] | np.ndarray,
    probs: Sequence[float] | np.ndarray,
) -> float:
    """Compute Brier score ``mean((probs - y_true)^2)``."""
    y = _as_binary_labels(y_true, name="y_true", require_both=False).astype(np.float64)
    p = _as_finite_1d(probs, name="probs")
    if y.size != p.size:
        raise ValueError("y_true and probs must have equal length")
    if np.any((p < 0.0) | (p > 1.0)):
        raise ValueError("probs must lie in [0, 1]")
    return float(np.mean((p - y) ** 2))


def ceiling_saturation(
    probs: Sequence[float] | np.ndarray,
    high: float = 0.999,
    low: float = 0.001,
) -> dict[str, float | int]:
    """Measure extreme probability saturation (``> high`` and ``< low``)."""
    p = _as_finite_1d(probs, name="probs")
    if np.any((p < 0.0) | (p > 1.0)):
        raise ValueError("probs must lie in [0, 1]")
    if not (0.0 <= float(low) < float(high) <= 1.0):
        raise ValueError("Require 0 <= low < high <= 1")
    n_high = int(np.sum(p > float(high)))
    n_low = int(np.sum(p < float(low)))
    n_total = int(p.size)
    return {
        "frac_high": float(n_high / n_total),
        "frac_low": float(n_low / n_total),
        "frac_saturated": float((n_high + n_low) / n_total),
        "n_high": n_high,
        "n_low": n_low,
        "n_total": n_total,
    }


# ---------------------------------------------------------------------------
# 4. Paired Component-Cluster Bootstrap
# ---------------------------------------------------------------------------


def paired_component_bootstrap(
    component_ids: Sequence[Any] | np.ndarray,
    y_true: Sequence[int] | np.ndarray,
    scores_a: Sequence[float] | np.ndarray,
    scores_b: Sequence[float] | np.ndarray,
    metric_fn: Callable[[np.ndarray, np.ndarray], float],
    B: int = 2000,
    seed: int = GLOBAL_SEED,
    *,
    confidence_level: float = 0.95,
    max_invalid_fraction: float = 0.01,
) -> dict[str, Any]:
    """Paired component-cluster bootstrap for ``metric_fn(y, scores_a) - metric_fn(y, scores_b)``.

    Resamples complete connected components with replacement. Blocks inference
    (``inference_blocked=True``, ``ci_lower=ci_upper=None``) whenever invalid
    single-class or undefined replicates exceed ``max_invalid_fraction`` (default ``1%``).
    """
    y = _as_binary_labels(y_true, name="y_true", require_both=True)
    sa = _as_finite_1d(scores_a, name="scores_a")
    sb = _as_finite_1d(scores_b, name="scores_b")
    if not (y.size == sa.size == sb.size):
        raise ValueError("y_true, scores_a, and scores_b must have equal length")
    if not callable(metric_fn):
        raise TypeError("metric_fn must be callable")
    if isinstance(B, bool) or not isinstance(B, int) or B < 1:
        raise ValueError("B must be a positive integer")
    if not (0.0 < float(confidence_level) < 1.0):
        raise ValueError("confidence_level must lie in (0, 1)")
    if not (0.0 <= float(max_invalid_fraction) <= 1.0):
        raise ValueError("max_invalid_fraction must lie in [0, 1]")

    codes, unique_comps = _encode_components(component_ids, y.size)
    n_comp = len(unique_comps)
    if n_comp < 2:
        raise ValueError("At least 2 distinct components are required for cluster bootstrap")

    comp_indices = [np.flatnonzero(codes == c) for c in range(n_comp)]
    comp_y = [y[idx] for idx in comp_indices]
    comp_sa = [sa[idx] for idx in comp_indices]
    comp_sb = [sb[idx] for idx in comp_indices]

    metric_a = float(metric_fn(y, sa))
    metric_b = float(metric_fn(y, sb))
    point_delta = float(metric_a - metric_b)

    rng = np.random.default_rng(seed)
    valid_deltas: list[float] = []
    invalid_replicates = 0

    for _ in range(B):
        chosen = rng.integers(0, n_comp, size=n_comp)
        yb = np.concatenate([comp_y[c] for c in chosen])
        if yb.min() == yb.max():
            invalid_replicates += 1
            continue
        sab = np.concatenate([comp_sa[c] for c in chosen])
        sbb = np.concatenate([comp_sb[c] for c in chosen])
        try:
            d_val = float(metric_fn(yb, sab)) - float(metric_fn(yb, sbb))
        except (ValueError, ZeroDivisionError, FloatingPointError):
            invalid_replicates += 1
            continue
        if math.isfinite(d_val):
            valid_deltas.append(d_val)
        else:
            invalid_replicates += 1

    valid_replicates = len(valid_deltas)
    invalid_fraction = float(invalid_replicates / B)
    inference_blocked = bool(
        valid_replicates == 0 or invalid_fraction > float(max_invalid_fraction)
    )

    if inference_blocked:
        ci_lower = ci_upper = se = p_two_sided = p_one_sided_gt = None
    else:
        deltas_arr = np.asarray(valid_deltas, dtype=np.float64)
        tail = (1.0 - float(confidence_level)) / 2.0
        ci_lower = float(np.quantile(deltas_arr, tail))
        ci_upper = float(np.quantile(deltas_arr, 1.0 - tail))
        se = float(np.std(deltas_arr, ddof=1)) if valid_replicates > 1 else 0.0
        p_le = float((np.sum(deltas_arr <= 0.0) + 1) / (valid_replicates + 1))
        p_ge = float((np.sum(deltas_arr >= 0.0) + 1) / (valid_replicates + 1))
        p_one_sided_gt = p_le
        p_two_sided = float(min(1.0, 2.0 * min(p_le, p_ge)))

    return {
        "metric_a": metric_a,
        "metric_b": metric_b,
        "point_delta": point_delta,
        "ci_lower": ci_lower,
        "ci_upper": ci_upper,
        "se": se,
        "p_two_sided": p_two_sided,
        "p_one_sided_gt": p_one_sided_gt,
        "n_components": n_comp,
        "replicates": B,
        "valid_replicates": valid_replicates,
        "invalid_replicates": invalid_replicates,
        "invalid_fraction": invalid_fraction,
        "inference_blocked": inference_blocked,
    }


# ---------------------------------------------------------------------------
# 5. Obuchowski (1997) Clustered DeLong Test
# ---------------------------------------------------------------------------


def _delong_structural_components(y: np.ndarray, scores: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
    """Compute exact AUROC and O(N log N) placement values ``(V10, V01)`` with mid-ranks."""
    pos_scores = scores[y == 1]
    neg_scores = scores[y == 0]
    n1 = int(pos_scores.size)
    n0 = int(neg_scores.size)

    combined = np.concatenate([pos_scores, neg_scores])
    ranks_all = rankdata(combined, method="average")
    ranks_pos = rankdata(pos_scores, method="average")
    ranks_neg = rankdata(neg_scores, method="average")

    v10 = (ranks_all[:n1] - ranks_pos) / float(n0)
    v01 = 1.0 - (ranks_all[n1:] - ranks_neg) / float(n1)
    auc = float(np.mean(v10))
    return auc, v10, v01


def obuchowski_clustered_delong(
    component_ids: Sequence[Any] | np.ndarray,
    y_true: Sequence[int] | np.ndarray,
    scores_a: Sequence[float] | np.ndarray,
    scores_b: Sequence[float] | np.ndarray,
) -> dict[str, Any]:
    """Obuchowski (1997) clustered DeLong test for paired correlated AUROCs.

    Uses cluster-aggregated DeLong structural components ``S10_c`` and ``S01_c``:
    - ``Cov(theta_r, theta_s) = (I10/(I10-1)) * (1/N1^2) sum_c S10_c^(r) S10_c^(s)
      + (I01/(I01-1)) * (1/N0^2) sum_c S01_c^(r) S01_c^(s)
      + (I/(I-1)) * (1/(N1*N0)) sum_c (S10_c^(r) S01_c^(s) + S01_c^(r) S10_c^(s))``

    Properties:
    - Guaranteed positive semi-definite for every cluster partition because
      ``I/(I-1) <= sqrt((I10/(I10-1)) * (I01/(I01-1)))`` since ``I >= max(I10, I01)``.
    - Reduces algebraically identically to classical i.i.d. DeLong (1988) when every
      cluster has size 1 (disjoint positive/negative singletons, cross-term = 0).
    """
    y = _as_binary_labels(y_true, name="y_true", require_both=True)
    sa = _as_finite_1d(scores_a, name="scores_a")
    sb = _as_finite_1d(scores_b, name="scores_b")
    if not (y.size == sa.size == sb.size):
        raise ValueError("y_true, scores_a, and scores_b must have equal length")

    codes, unique_comps = _encode_components(component_ids, y.size)
    n_clusters = len(unique_comps)

    pos_mask = y == 1
    neg_mask = ~pos_mask
    n1 = int(np.sum(pos_mask))
    n0 = int(np.sum(neg_mask))
    pos_codes = codes[pos_mask]
    neg_codes = codes[neg_mask]

    n_pos_clusters = int(np.unique(pos_codes).size)
    n_neg_clusters = int(np.unique(neg_codes).size)
    if n_pos_clusters < 2 or n_neg_clusters < 2:
        raise ValueError(
            "Obuchowski clustered DeLong requires >= 2 clusters with positives and "
            ">= 2 clusters with negatives"
        )

    auc_a, v10_a, v01_a = _delong_structural_components(y, sa)
    auc_b, v10_b, v01_b = _delong_structural_components(y, sb)

    s10_a = np.bincount(pos_codes, weights=v10_a - auc_a, minlength=n_clusters)
    s10_b = np.bincount(pos_codes, weights=v10_b - auc_b, minlength=n_clusters)
    s01_a = np.bincount(neg_codes, weights=v01_a - auc_a, minlength=n_clusters)
    s01_b = np.bincount(neg_codes, weights=v01_b - auc_b, minlength=n_clusters)

    f10 = float(n_pos_clusters) / float(n_pos_clusters - 1)
    f01 = float(n_neg_clusters) / float(n_neg_clusters - 1)
    f_all = float(n_clusters) / float(n_clusters - 1)

    s10_mat = np.vstack([s10_a, s10_b]) / float(n1)
    s01_mat = np.vstack([s01_a, s01_b]) / float(n0)

    cov = (
        f10 * (s10_mat @ s10_mat.T)
        + f01 * (s01_mat @ s01_mat.T)
        + f_all * (s10_mat @ s01_mat.T + s01_mat @ s10_mat.T)
    )

    var_a = float(max(0.0, cov[0, 0]))
    var_b = float(max(0.0, cov[1, 1]))
    cov_ab = float(cov[0, 1])
    var_delta = float(max(0.0, cov[0, 0] + cov[1, 1] - 2.0 * cov[0, 1]))
    se = float(math.sqrt(var_delta))
    delta = float(auc_a - auc_b)

    if se <= 0.0:
        if delta == 0.0:
            z = 0.0
            p_two = 1.0
            p_one = 0.5
        elif delta > 0.0:
            z = float("inf")
            p_two = 0.0
            p_one = 0.0
        else:
            z = float("-inf")
            p_two = 0.0
            p_one = 1.0
    else:
        z = float(delta / se)
        p_two = float(2.0 * scipy_norm.sf(abs(z)))
        p_one = float(scipy_norm.sf(z))

    return {
        "auc_a": auc_a,
        "auc_b": auc_b,
        "delta": delta,
        "var_a": var_a,
        "var_b": var_b,
        "cov_ab": cov_ab,
        "var_delta": var_delta,
        "se": se,
        "z": z,
        "p_two_sided": p_two,
        "p_one_sided_gt": p_one,
        "n_clusters": n_clusters,
        "n_pos_clusters": n_pos_clusters,
        "n_neg_clusters": n_neg_clusters,
    }


# ---------------------------------------------------------------------------
# 6. Stratified Component GroupKFold & Cluster-Valid Logistic / Freedman-Lane
# ---------------------------------------------------------------------------


def make_component_group_kfold(
    component_ids: Sequence[Any] | np.ndarray,
    y_true: Sequence[int] | np.ndarray,
    n_splits: int = 5,
    seed: int = GLOBAL_SEED,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Construct stratified-by-label component GroupKFold splits.

    Guarantees:
    - Zero shared ``component_ids`` between train and test in every fold.
    - Every sample belongs to exactly one test fold.
    - Every fold contains both classes ``{0, 1}`` in both train and test.
    """
    if isinstance(n_splits, bool) or not isinstance(n_splits, int) or n_splits < 2:
        raise ValueError("n_splits must be an integer >= 2")
    y = _as_binary_labels(y_true, name="y_true", require_both=True)
    codes, unique_comps = _encode_components(component_ids, y.size)
    n_comp = len(unique_comps)
    if n_comp < n_splits:
        raise ValueError(f"Need at least n_splits={n_splits} unique components, got {n_comp}")

    mixed: list[tuple[int, int, int]] = []
    pos_only: list[tuple[int, int, int]] = []
    neg_only: list[tuple[int, int, int]] = []
    comp_rows: list[np.ndarray] = []

    for c in range(n_comp):
        rows = np.flatnonzero(codes == c)
        comp_rows.append(rows)
        n_pos = int(np.sum(y[rows] == 1))
        n_neg = int(rows.size - n_pos)
        entry = (c, n_pos, n_neg)
        if n_pos > 0 and n_neg > 0:
            mixed.append(entry)
        elif n_pos > 0:
            pos_only.append(entry)
        else:
            neg_only.append(entry)

    n_with_pos = len(mixed) + len(pos_only)
    n_with_neg = len(mixed) + len(neg_only)
    if n_with_pos < n_splits or n_with_neg < n_splits:
        raise ValueError(
            f"Cannot form {n_splits} stratified component folds: only {n_with_pos} components "
            f"have positives and {n_with_neg} have negatives"
        )

    rng = np.random.default_rng(seed)

    def _shuffle_desc(items: list[tuple[int, int, int]]) -> list[tuple[int, int, int]]:
        if not items:
            return []
        perm = rng.permutation(len(items))
        shuffled = [items[int(i)] for i in perm]
        # Stable sort by total cluster size descending to balance fold counts.
        shuffled.sort(key=lambda t: -(t[1] + t[2]))
        return shuffled

    fold_comps: list[list[int]] = [[] for _ in range(n_splits)]
    fold_pos = np.zeros(n_splits, dtype=np.int64)
    fold_neg = np.zeros(n_splits, dtype=np.int64)

    for c, n_pos, n_neg in _shuffle_desc(mixed):
        best = int(
            min(
                range(n_splits),
                key=lambda f: (fold_pos[f] + fold_neg[f], fold_pos[f], fold_neg[f], f),
            )
        )
        fold_comps[best].append(c)
        fold_pos[best] += n_pos
        fold_neg[best] += n_neg

    for c, n_pos, n_neg in _shuffle_desc(pos_only):
        best = int(
            min(
                range(n_splits),
                key=lambda f: (fold_pos[f], fold_pos[f] + fold_neg[f], f),
            )
        )
        fold_comps[best].append(c)
        fold_pos[best] += n_pos
        fold_neg[best] += n_neg

    for c, n_pos, n_neg in _shuffle_desc(neg_only):
        best = int(
            min(
                range(n_splits),
                key=lambda f: (fold_neg[f], fold_pos[f] + fold_neg[f], f),
            )
        )
        fold_comps[best].append(c)
        fold_pos[best] += n_pos
        fold_neg[best] += n_neg

    if np.any(fold_pos == 0) or np.any(fold_neg == 0):
        raise ValueError("Failed to place both label classes into every component fold")

    all_idx = np.arange(y.size, dtype=np.int64)
    folds: list[tuple[np.ndarray, np.ndarray]] = []
    for f in range(n_splits):
        test_idx = np.sort(np.concatenate([comp_rows[c] for c in fold_comps[f]]))
        mask = np.ones(y.size, dtype=bool)
        mask[test_idx] = False
        train_idx = all_idx[mask]
        folds.append((train_idx, test_idx))
    return folds


def _fit_logistic_mle(
    X: np.ndarray,
    y: np.ndarray,
    *,
    ridge_fallback: float = 1e-5,
) -> tuple[np.ndarray, np.ndarray, bool]:
    """Fit logistic regression MLE via damped Newton/L-BFGS with tiny ridge fallback on separation."""
    n, p = X.shape
    y_f = y.astype(np.float64)

    def _neg_loglik_and_grad(theta: np.ndarray, l2: float) -> tuple[float, np.ndarray]:
        eta = np.clip(X @ theta, -35.0, 35.0)
        # Stable log(1 + exp(eta)) - y * eta
        loss = float(np.sum(np.logaddexp(0.0, eta) - y_f * eta))
        mu = expit(eta)
        grad = X.T @ (mu - y_f)
        if l2 > 0.0 and p > 1:
            pen = theta.copy()
            pen[0] = 0.0
            loss += 0.5 * l2 * float(np.dot(pen, pen))
            grad = grad + l2 * pen
        return loss, grad

    theta0 = np.zeros(p, dtype=np.float64)
    p_bar = float(np.clip(np.mean(y_f), 1e-6, 1.0 - 1e-6))
    theta0[0] = math.log(p_bar / (1.0 - p_bar))

    res = minimize(
        _neg_loglik_and_grad,
        theta0,
        args=(0.0,),
        method="BFGS",
        jac=True,
        options={"gtol": 1e-9, "maxiter": 200},
    )
    theta = res.x
    mu = expit(np.clip(X @ theta, -35.0, 35.0))
    w = mu * (1.0 - mu)
    hess = X.T @ (X * w[:, None])

    needs_reg = (
        not res.success
        or not np.all(np.isfinite(theta))
        or float(np.max(np.abs(theta))) > 25.0
        or float(np.linalg.cond(hess)) > 1e10
    )
    if needs_reg:
        res_reg = minimize(
            _neg_loglik_and_grad,
            theta0,
            args=(ridge_fallback,),
            method="BFGS",
            jac=True,
            options={"gtol": 1e-9, "maxiter": 200},
        )
        theta = res_reg.x
        mu = expit(np.clip(X @ theta, -35.0, 35.0))
        w = mu * (1.0 - mu)
        pen_diag = np.full(p, ridge_fallback, dtype=np.float64)
        pen_diag[0] = 0.0
        hess = X.T @ (X * w[:, None]) + np.diag(pen_diag)
        return theta, hess, True

    return theta, hess, False


def cluster_robust_logistic_wald(
    component_ids: Sequence[Any] | np.ndarray,
    y_true: Sequence[int] | np.ndarray,
    eta_0_oof: Sequence[float] | np.ndarray,
    scores: Sequence[float] | np.ndarray,
) -> dict[str, Any]:
    """Fit 3-param model ``logit P(Y=1) = alpha_0 + alpha_1 * eta_0_oof + beta * scores``
    and compute CR1 cluster-robust sandwich Wald test for ``H0: beta = 0``.

    CR1 covariance matches ``statsmodels.Logit.fit(cov_type="cluster")``:
    ``V_CR1 = (K / (K - 1)) * ((N - 1) / (N - p)) * H^{-1} (sum_c G_c G_c^T) H^{-1}``.
    """
    y = _as_binary_labels(y_true, name="y_true", require_both=True)
    eta0 = _as_finite_1d(eta_0_oof, name="eta_0_oof")
    s = _as_finite_1d(scores, name="scores")
    if not (y.size == eta0.size == s.size):
        raise ValueError("y_true, eta_0_oof, and scores must have equal length")

    codes, unique_comps = _encode_components(component_ids, y.size)
    k_clusters = len(unique_comps)
    if k_clusters < 2:
        raise ValueError("Cluster-robust sandwich Wald requires at least 2 clusters")

    n = y.size
    eta_sd = float(np.std(eta0, ddof=0))
    s_sd = float(np.std(s, ddof=0))
    if s_sd <= 1e-15:
        return {
            "alpha_0": 0.0,
            "alpha_1": 0.0,
            "beta": 0.0,
            "se_wald": float("inf"),
            "z_wald": 0.0,
            "p_wald": 1.0,
            "p_wald_one_sided_gt": 0.5,
            "n_clusters": k_clusters,
            "regularized_fallback": True,
        }

    eta_std = (eta0 - float(np.mean(eta0))) / (eta_sd if eta_sd > 1e-15 else 1.0)
    s_std = (s - float(np.mean(s))) / s_sd
    X = np.column_stack([np.ones(n, dtype=np.float64), eta_std, s_std])
    p_dim = X.shape[1]

    theta, hess, reg_used = _fit_logistic_mle(X, y)
    mu = expit(np.clip(X @ theta, -35.0, 35.0))
    resid = y.astype(np.float64) - mu
    score_mat = X * resid[:, None]

    cluster_scores = np.zeros((k_clusters, p_dim), dtype=np.float64)
    for col in range(p_dim):
        cluster_scores[:, col] = np.bincount(codes, weights=score_mat[:, col], minlength=k_clusters)
    meat = cluster_scores.T @ cluster_scores

    bread = np.linalg.pinv(hess)
    cr1_scale = (float(k_clusters) / float(k_clusters - 1)) * (
        float(n - 1) / float(max(n - p_dim, 1))
    )
    cov_cr1 = cr1_scale * (bread @ meat @ bread)

    beta_std = float(theta[2])
    se_std = float(math.sqrt(max(0.0, float(cov_cr1[2, 2]))))
    beta_raw = float(beta_std / s_sd)
    se_raw = float(se_std / s_sd)

    if se_std <= 0.0:
        z_wald = 0.0 if beta_std == 0.0 else math.copysign(float("inf"), beta_std)
        p_wald = 1.0 if beta_std == 0.0 else 0.0
        p_one = 0.5 if beta_std == 0.0 else (0.0 if beta_std > 0.0 else 1.0)
    else:
        z_wald = float(beta_std / se_std)
        p_wald = float(2.0 * scipy_norm.sf(abs(z_wald)))
        p_one = float(scipy_norm.sf(z_wald))

    return {
        "alpha_0": float(theta[0]),
        "alpha_1": float(theta[1] / (eta_sd if eta_sd > 1e-15 else 1.0)),
        "beta": beta_raw,
        "se_wald": se_raw,
        "z_wald": z_wald,
        "p_wald": p_wald,
        "p_wald_one_sided_gt": p_one,
        "n_clusters": k_clusters,
        "regularized_fallback": reg_used,
    }


def freedman_lane_cluster_permutation(
    component_ids: Sequence[Any] | np.ndarray,
    y_true: Sequence[int] | np.ndarray,
    eta_0_oof: Sequence[float] | np.ndarray,
    s_perp: Sequence[float] | np.ndarray,
    *,
    strata: Sequence[Any] | np.ndarray | None = None,
    n_permutations: int = 2000,
    seed: int = GLOBAL_SEED,
) -> dict[str, Any]:
    """Freedman-Lane within-stratum component-cluster permutation test.

    Keeps ``(Z, eta_0_oof, Y)`` strictly intact, fits the null logistic model
    ``logit P(Y=1) = alpha_0 + alpha_1 * eta_0_oof``, and permutes the
    covariate-residualized score ``s_perp`` across component clusters within each
    stratum (with random within-cluster order to remain invariant to arbitrary
    in-cluster label sorting while preserving intra-cluster correlation).

    Evaluates the Fisher-metric-projected, cluster-robust studentized Rao score
    statistic for every permutation.
    """
    y = _as_binary_labels(y_true, name="y_true", require_both=True)
    eta0 = _as_finite_1d(eta_0_oof, name="eta_0_oof")
    sp = _as_finite_1d(s_perp, name="s_perp")
    if not (y.size == eta0.size == sp.size):
        raise ValueError("y_true, eta_0_oof, and s_perp must have equal length")
    if isinstance(n_permutations, bool) or not isinstance(n_permutations, int) or n_permutations < 1:
        raise ValueError("n_permutations must be a positive integer")

    n = y.size
    codes, unique_comps = _encode_components(component_ids, n)
    k_clusters = len(unique_comps)
    if k_clusters < 2:
        raise ValueError("Freedman-Lane cluster permutation requires at least 2 clusters")

    if strata is None:
        strata_arr = np.zeros(n, dtype=np.int64)
    else:
        strata_list = list(strata)
        if len(strata_list) != n:
            raise ValueError("strata length must match data length")
        uniq_strata = sorted(set(strata_list), key=lambda x: (type(x).__qualname__, str(x)))
        s_map = {st: i for i, st in enumerate(uniq_strata)}
        strata_arr = np.asarray([s_map[st] for st in strata_list], dtype=np.int64)

    # Fit null logistic model on (1, eta_0_oof) ONLY.
    eta_sd = float(np.std(eta0, ddof=0))
    eta_std = (eta0 - float(np.mean(eta0))) / (eta_sd if eta_sd > 1e-15 else 1.0)
    A = np.column_stack([np.ones(n, dtype=np.float64), eta_std])
    theta0, _, _ = _fit_logistic_mle(A, y)
    mu0 = expit(np.clip(A @ theta0, -35.0, 35.0))
    w0 = np.maximum(mu0 * (1.0 - mu0), 1e-12)
    resid0 = y.astype(np.float64) - mu0

    # Precompute weighted projection matrix P_A = (A^T W0 A)^{-1} A^T W0.
    aw = A * w0[:, None]
    proj_a = np.linalg.pinv(A.T @ aw) @ aw.T

    def _studentized_cluster_score(s_vec: np.ndarray) -> float:
        s_tilde = s_vec - A @ (proj_a @ s_vec)
        u_c = np.bincount(codes, weights=resid0 * s_tilde, minlength=k_clusters)
        denom = math.sqrt(float(np.dot(u_c, u_c)))
        if denom <= 1e-15:
            return 0.0
        return float(np.sum(u_c) / denom)

    # Group clusters by their primary stratum (clusters within a single stratum stay intact).
    stratum_blocks: list[tuple[np.ndarray, list[np.ndarray]]] = []
    clusters_by_stratum: dict[int, list[np.ndarray]] = {}
    for c in range(k_clusters):
        c_rows = np.flatnonzero(codes == c)
        c_stratum = int(strata_arr[c_rows[0]])
        clusters_by_stratum.setdefault(c_stratum, []).append(c_rows)

    for st_id in sorted(clusters_by_stratum):
        c_row_list = clusters_by_stratum[st_id]
        dest_idx = np.concatenate(c_row_list)
        src_vals = [sp[rows] for rows in c_row_list]
        stratum_blocks.append((dest_idx, src_vals))

    t_obs = _studentized_cluster_score(sp)
    rng = np.random.default_rng(seed)
    t_perm = np.empty(n_permutations, dtype=np.float64)
    s_buf = np.empty(n, dtype=np.float64)

    for b in range(n_permutations):
        for dest_idx, src_vals in stratum_blocks:
            order = rng.permutation(len(src_vals))
            cursor = 0
            for idx_k in order:
                block = src_vals[int(idx_k)]
                m = block.size
                if m > 1:
                    s_buf[dest_idx[cursor : cursor + m]] = block[rng.permutation(m)]
                else:
                    s_buf[dest_idx[cursor]] = block[0]
                cursor += m
        t_perm[b] = _studentized_cluster_score(s_buf)

    p_two = float((np.sum(np.abs(t_perm) >= abs(t_obs) - 1e-12) + 1) / (n_permutations + 1))
    p_one_gt = float((np.sum(t_perm >= t_obs - 1e-12) + 1) / (n_permutations + 1))

    return {
        "t_perm_obs": t_obs,
        "p_perm": p_two,
        "p_perm_one_sided_gt": p_one_gt,
        "n_permutations": n_permutations,
        "n_clusters": k_clusters,
        "n_strata": len(stratum_blocks),
    }


def _cross_fit_gam_nuisance_and_residual(
    component_ids: Sequence[Any] | np.ndarray,
    y: np.ndarray,
    scores: np.ndarray,
    z_mat: np.ndarray,
    *,
    folds: list[tuple[np.ndarray, np.ndarray]],
    n_knots: int,
    spline_degree: int,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Cross-fit (1) label-free ridge-GAM E[s | Z] and (2) L2 spline/GAM logistic eta_0(Z)."""
    n = y.size
    codes, _ = _encode_components(component_ids, n)
    s_hat_oof = np.empty(n, dtype=np.float64)
    eta_0_oof = np.empty(n, dtype=np.float64)
    ridge_alphas = np.logspace(-3, 4, 15)

    for fold_idx, (tr, te) in enumerate(folds):
        scaler = StandardScaler()
        z_tr_scaled = scaler.fit_transform(z_mat[tr])
        z_te_scaled = scaler.transform(z_mat[te])

        spline = SplineTransformer(
            n_knots=n_knots,
            degree=spline_degree,
            include_bias=False,
            extrapolation="linear",
        )
        phi_tr = spline.fit_transform(z_tr_scaled)
        phi_te = spline.transform(z_te_scaled)

        # (1) Strictly label-free ridge-GAM predicting s from Z.
        ridge = RidgeCV(alphas=ridge_alphas)
        ridge.fit(phi_tr, scores[tr])
        s_hat_oof[te] = ridge.predict(phi_te)

        # (2) L2-regularized spline/GAM logistic nuisance predicting Y from Z.
        tr_codes = codes[tr]
        tr_y = y[tr]
        pos_comps = int(np.unique(tr_codes[tr_y == 1]).size)
        neg_comps = int(np.unique(tr_codes[tr_y == 0]).size)
        inner_splits = min(3, pos_comps, neg_comps)
        if inner_splits >= 2:
            inner_cv: Any = make_component_group_kfold(
                tr_codes, tr_y, n_splits=inner_splits, seed=seed + 101 + fold_idx
            )
            clf = _make_l2_logreg_cv(cv=inner_cv, seed=seed + fold_idx)
            clf.fit(phi_tr, tr_y)
            eta_0_oof[te] = clf.decision_function(phi_te)
        else:
            clf_fb = LogisticRegression(C=1.0, solver="lbfgs", max_iter=1000, random_state=seed)
            clf_fb.fit(phi_tr, tr_y)
            eta_0_oof[te] = clf_fb.decision_function(phi_te)

    return s_hat_oof, eta_0_oof


def tier_a_residualized_test(
    component_ids: Sequence[Any] | np.ndarray,
    y_true: Sequence[int] | np.ndarray,
    scores: Sequence[float] | np.ndarray,
    z_tier_a: np.ndarray,
    *,
    strata: Sequence[Any] | np.ndarray | None = None,
    n_splits: int = 5,
    n_permutations: int = 2000,
    seed: int = GLOBAL_SEED,
    n_knots: int = 4,
    spline_degree: int = 2,
) -> dict[str, Any]:
    """Tier-A Confound Survival test (covariate-residualized).

    1. Fits strictly label-free 5-fold component-GroupKFold ridge-GAM predicting
       ``s(x)`` from ``Z_tier_a`` -> ``s_perp = s - s_hat_oof`` -> ``auroc_res_tier_a``.
    2. Fits cross-fitted L2 spline/GAM logistic nuisance ``eta_0_oof(Z_tier_a)``.
    3. Tests 3-param model ``logit P(Y=1) = alpha_0 + alpha_1 * eta_0_oof + beta * s``
       via CR1 cluster-robust sandwich Wald AND Freedman-Lane ``s_perp``
       within-stratum component-cluster permutation, returning ``p_iut = max(p_wald, p_perm)``.
    """
    y = _as_binary_labels(y_true, name="y_true", require_both=True)
    s = _as_finite_1d(scores, name="scores")
    z_mat = _as_finite_2d(z_tier_a, name="z_tier_a")
    if not (y.size == s.size == z_mat.shape[0]):
        raise ValueError("y_true, scores, and z_tier_a must have equal row counts")

    folds = make_component_group_kfold(component_ids, y, n_splits=n_splits, seed=seed)
    s_hat_oof, eta_0_oof = _cross_fit_gam_nuisance_and_residual(
        component_ids,
        y,
        s,
        z_mat,
        folds=folds,
        n_knots=n_knots,
        spline_degree=spline_degree,
        seed=seed,
    )

    s_perp = s - s_hat_oof
    auroc_raw = compute_auroc(y, s)
    auroc_res = compute_auroc(y, s_perp)
    denom_var = float(np.sum((s - np.mean(s)) ** 2))
    r2_oof = float(1.0 - float(np.sum(s_perp**2)) / max(denom_var, 1e-30))

    wald = cluster_robust_logistic_wald(component_ids, y, eta_0_oof, s)
    perm = freedman_lane_cluster_permutation(
        component_ids,
        y,
        eta_0_oof,
        s_perp,
        strata=strata,
        n_permutations=n_permutations,
        seed=seed,
    )

    p_iut = iut_pvalue([wald["p_wald"], perm["p_perm"]])
    p_iut_one = iut_pvalue([wald["p_wald_one_sided_gt"], perm["p_perm_one_sided_gt"]])

    return {
        "auroc_raw": auroc_raw,
        "auroc_res_tier_a": auroc_res,
        "r2_tier_a_oof": r2_oof,
        "beta": wald["beta"],
        "se_wald": wald["se_wald"],
        "z_wald": wald["z_wald"],
        "p_wald": wald["p_wald"],
        "p_wald_one_sided_gt": wald["p_wald_one_sided_gt"],
        "t_perm_obs": perm["t_perm_obs"],
        "p_perm": perm["p_perm"],
        "p_perm_one_sided_gt": perm["p_perm_one_sided_gt"],
        "p_iut": p_iut,
        "p_iut_one_sided_gt": p_iut_one,
        "s_perp": s_perp,
        "eta_0_oof": eta_0_oof,
        "n_splits": n_splits,
        "n_permutations": n_permutations,
        "n_clusters": wald["n_clusters"],
        "regularized_fallback": wald["regularized_fallback"],
    }


def tier_b_complementarity_test(
    component_ids: Sequence[Any] | np.ndarray,
    y_true: Sequence[int] | np.ndarray,
    scores: Sequence[float] | np.ndarray,
    z_tier_b: np.ndarray,
    *,
    strata: Sequence[Any] | np.ndarray | None = None,
    n_splits: int = 5,
    n_permutations: int = 2000,
    seed: int = GLOBAL_SEED,
    n_knots: int = 4,
    spline_degree: int = 2,
    calib_fpr: float = 0.01,
) -> dict[str, Any]:
    """Tier-B SOTA Complementarity test (covariate-residualized).

    Fits 5-fold component-GroupKFold L2 spline/GAM logistic regression on
    ``Z_tier_b`` (up to 21 covariates) to produce 1-df OOF nuisance ``eta_0_oof``,
    then evaluates the 3-parameter model ``logit P(Y=1) = alpha_0 + alpha_1 * eta_0_oof + beta * s``
    via CR1 sandwich Wald AND Freedman-Lane ``s_perp`` cluster permutation,
    returning ``p_iut = max(p_wald, p_perm)`` and OOF ``delta_tpr_1pct``.
    """
    y = _as_binary_labels(y_true, name="y_true", require_both=True)
    s = _as_finite_1d(scores, name="scores")
    z_mat = _as_finite_2d(z_tier_b, name="z_tier_b")
    if not (y.size == s.size == z_mat.shape[0]):
        raise ValueError("y_true, scores, and z_tier_b must have equal row counts")

    folds = make_component_group_kfold(component_ids, y, n_splits=n_splits, seed=seed)
    s_hat_oof, eta_0_oof = _cross_fit_gam_nuisance_and_residual(
        component_ids,
        y,
        s,
        z_mat,
        folds=folds,
        n_knots=n_knots,
        spline_degree=spline_degree,
        seed=seed,
    )
    s_perp = s - s_hat_oof

    wald = cluster_robust_logistic_wald(component_ids, y, eta_0_oof, s)
    perm = freedman_lane_cluster_permutation(
        component_ids,
        y,
        eta_0_oof,
        s_perp,
        strata=strata,
        n_permutations=n_permutations,
        seed=seed,
    )
    p_iut = iut_pvalue([wald["p_wald"], perm["p_perm"]])
    p_iut_one = iut_pvalue([wald["p_wald_one_sided_gt"], perm["p_perm_one_sided_gt"]])

    # Out-of-fold 3-parameter linear predictor for leak-free delta_tpr_1pct evaluation.
    eta_full_oof = np.empty(y.size, dtype=np.float64)
    for tr, te in folds:
        x_tr = np.column_stack([eta_0_oof[tr], s[tr]])
        x_te = np.column_stack([eta_0_oof[te], s[te]])
        sc = StandardScaler()
        clf_3p = LogisticRegression(C=10.0, solver="lbfgs", max_iter=1000, random_state=seed)
        clf_3p.fit(sc.fit_transform(x_tr), y[tr])
        eta_full_oof[te] = clf_3p.decision_function(sc.transform(x_te))

    neg_mask = y == 0
    tau_nuis = calibrate_native_thresholds(
        eta_0_oof[neg_mask], alpha_1=calib_fpr, alpha_5=max(0.05, calib_fpr)
    )["tau_1pct"]
    tau_full = calibrate_native_thresholds(
        eta_full_oof[neg_mask], alpha_1=calib_fpr, alpha_5=max(0.05, calib_fpr)
    )["tau_1pct"]

    tpr_nuis = compute_tpr_at_threshold(y, eta_0_oof, tau_nuis)
    tpr_full = compute_tpr_at_threshold(y, eta_full_oof, tau_full)
    sauc_nuis = compute_sauc_at_fpr(y, eta_0_oof, max_fpr=calib_fpr)
    sauc_full = compute_sauc_at_fpr(y, eta_full_oof, max_fpr=calib_fpr)
    auroc_nuis = compute_auroc(y, eta_0_oof)
    auroc_full = compute_auroc(y, eta_full_oof)

    return {
        "beta": wald["beta"],
        "se_wald": wald["se_wald"],
        "z_wald": wald["z_wald"],
        "p_wald": wald["p_wald"],
        "p_wald_one_sided_gt": wald["p_wald_one_sided_gt"],
        "t_perm_obs": perm["t_perm_obs"],
        "p_perm": perm["p_perm"],
        "p_perm_one_sided_gt": perm["p_perm_one_sided_gt"],
        "p_iut": p_iut,
        "p_iut_one_sided_gt": p_iut_one,
        "tpr_1pct_nuisance": tpr_nuis,
        "tpr_1pct_full": tpr_full,
        "delta_tpr_1pct": float(tpr_full - tpr_nuis),
        "sauc_1pct_nuisance": sauc_nuis,
        "sauc_1pct_full": sauc_full,
        "delta_sauc_1pct": float(sauc_full - sauc_nuis),
        "auroc_nuisance": auroc_nuis,
        "auroc_full": auroc_full,
        "delta_auroc": float(auroc_full - auroc_nuis),
        "auroc_res_tier_b": compute_auroc(y, s_perp),
        "s_perp": s_perp,
        "eta_0_oof": eta_0_oof,
        "eta_full_oof": eta_full_oof,
        "n_splits": n_splits,
        "n_permutations": n_permutations,
        "n_clusters": wald["n_clusters"],
        "regularized_fallback": wald["regularized_fallback"],
    }


def null_b_attribution_test(
    component_ids: Sequence[Any] | np.ndarray,
    y_true: Sequence[int] | np.ndarray,
    scores: Sequence[float] | np.ndarray,
    null_b_features: np.ndarray,
    *,
    n_splits: int = 5,
    seed: int = GLOBAL_SEED,
) -> dict[str, Any]:
    """Cross-fitted 5-fold component-GroupKFold RidgeCV attribution on 18-dim Null-B matrix.

    Predicts ``scores`` strictly label-free from ``null_b_features`` and returns
    out-of-fold ``r2_null_b_oof`` and ``auroc_res_null_b = AUROC(s - s_hat_oof, y)``.
    """
    y = _as_binary_labels(y_true, name="y_true", require_both=True)
    s = _as_finite_1d(scores, name="scores")
    nb_mat = _as_finite_2d(null_b_features, name="null_b_features")
    if not (y.size == s.size == nb_mat.shape[0]):
        raise ValueError("y_true, scores, and null_b_features must have equal row counts")

    folds = make_component_group_kfold(component_ids, y, n_splits=n_splits, seed=seed)
    s_hat_oof = np.empty(y.size, dtype=np.float64)
    alphas = np.logspace(-3, 4, 15)

    for tr, te in folds:
        scaler = StandardScaler()
        x_tr = scaler.fit_transform(nb_mat[tr])
        x_te = scaler.transform(nb_mat[te])
        model = RidgeCV(alphas=alphas)
        model.fit(x_tr, s[tr])
        s_hat_oof[te] = model.predict(x_te)

    s_res = s - s_hat_oof
    ss_tot = float(np.sum((s - np.mean(s)) ** 2))
    r2_oof = float(1.0 - float(np.sum(s_res**2)) / max(ss_tot, 1e-30))
    return {
        "r2_null_b_oof": r2_oof,
        "auroc_res_null_b": compute_auroc(y, s_res),
        "auroc_raw": compute_auroc(y, s),
        "s_hat_oof": s_hat_oof,
        "s_res": s_res,
        "n_splits": n_splits,
        "n_features": int(nb_mat.shape[1]),
    }


# ---------------------------------------------------------------------------
# 7. Multiple Testing (Holm M=12 + IUT + C8 Bonferroni-2 + BH FDR)
# ---------------------------------------------------------------------------


def _validate_pvalue(value: Any, *, name: str = "p_value") -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float, np.floating)):
        raise TypeError(f"{name} must be numeric")
    fval = float(value)
    if not math.isfinite(fval) or not (0.0 <= fval <= 1.0):
        raise ValueError(f"{name} must be finite and in [0, 1], got {fval!r}")
    return fval


def iut_pvalue(p_values: Sequence[float]) -> float:
    """Conservative Intersection-Union Test (IUT) p-value ``max(p_values)``."""
    vals = [_validate_pvalue(p, name=f"p_values[{i}]") for i, p in enumerate(p_values)]
    if not vals:
        raise ValueError("p_values must be non-empty")
    return float(max(vals))


def c8_bonferroni2_pvalue(p_c8a: float, p_c8b: float) -> float:
    """Within-slot Bonferroni-2 p-value for disjunctive contrast C8: ``min(1, 2 * min(p_a, p_b))``."""
    pa = _validate_pvalue(p_c8a, name="p_c8a")
    pb = _validate_pvalue(p_c8b, name="p_c8b")
    return float(min(1.0, 2.0 * min(pa, pb)))


def holm_bonferroni(
    p_values: Mapping[str, float],
    alpha: float = 0.05,
) -> dict[str, dict[str, Any]]:
    """Exact Holm-Bonferroni step-down adjusted p-values and rejection flags."""
    if not isinstance(p_values, Mapping) or len(p_values) == 0:
        raise ValueError("p_values must be a non-empty mapping")
    a = _validate_pvalue(alpha, name="alpha")
    if a <= 0.0 or a >= 1.0:
        raise ValueError("alpha must lie in (0, 1)")

    items = [(str(k), _validate_pvalue(v, name=f"p_values[{k!r}]")) for k, v in p_values.items()]
    items.sort(key=lambda pair: (pair[1], pair[0]))
    m = len(items)

    results: dict[str, dict[str, Any]] = {}
    running_max = 0.0
    for rank0, (key, p_raw) in enumerate(items):
        scaled = float(m - rank0) * p_raw
        p_adj = min(1.0, max(running_max, scaled))
        running_max = p_adj
        results[key] = {
            "p_raw": p_raw,
            "p_adjusted": p_adj,
            "reject": bool(p_adj < a),
            "rank": rank0 + 1,
        }
    return {str(k): results[str(k)] for k in p_values}


def benjamini_hochberg(
    p_values: Mapping[str, float],
    alpha: float = 0.05,
) -> dict[str, dict[str, Any]]:
    """Exact Benjamini-Hochberg step-up FDR q-values and rejection flags."""
    if not isinstance(p_values, Mapping) or len(p_values) == 0:
        raise ValueError("p_values must be a non-empty mapping")
    a = _validate_pvalue(alpha, name="alpha")
    if a <= 0.0 or a >= 1.0:
        raise ValueError("alpha must lie in (0, 1)")

    items = [(str(k), _validate_pvalue(v, name=f"p_values[{k!r}]")) for k, v in p_values.items()]
    items.sort(key=lambda pair: (pair[1], pair[0]))
    m = len(items)

    adj_vals = [0.0] * m
    running_min = 1.0
    for rank0 in range(m - 1, -1, -1):
        _, p_raw = items[rank0]
        scaled = (float(m) / float(rank0 + 1)) * p_raw
        q_val = min(1.0, min(running_min, scaled))
        running_min = q_val
        adj_vals[rank0] = q_val

    results: dict[str, dict[str, Any]] = {}
    for rank0, ((key, p_raw), q_val) in enumerate(zip(items, adj_vals, strict=True)):
        results[key] = {
            "p_raw": p_raw,
            "p_adjusted": q_val,
            "reject": bool(q_val <= a),
            "rank": rank0 + 1,
        }
    return {str(k): results[str(k)] for k in p_values}


# ---------------------------------------------------------------------------
# 8. Exact 1-to-1 Iso-PPL Matching (C12 / H5b)
# ---------------------------------------------------------------------------


def match_iso_ppl_pairs(
    esl_ppls: Sequence[float] | np.ndarray,
    ai_ppls: Sequence[float] | np.ndarray,
    max_delta_ppl: float = 0.5,
    max_hungarian_n: int = 2000,
) -> dict[str, Any]:
    """Exact 1-to-1 Iso-PPL matching with hard ``|Delta PPL| <= max_delta_ppl`` cap.

    - Uses ``scipy.optimize.linear_sum_assignment`` (Hungarian) when
      ``max(len(esl), len(ai)) <= max_hungarian_n``, guaranteeing exact maximum
      cardinality AND minimum total ``|Delta PPL|`` among maximum-cardinality matchings.
    - Falls back to ``O(N log N)`` sorted two-pointer matching when larger (still exact
      maximum cardinality for 1D interval tolerance).
    """
    if isinstance(max_delta_ppl, bool) or not isinstance(max_delta_ppl, (int, float, np.floating)):
        raise TypeError("max_delta_ppl must be numeric")
    cap = float(max_delta_ppl)
    if not math.isfinite(cap) or cap < 0.0:
        raise ValueError("max_delta_ppl must be finite and non-negative")

    esl = np.asarray(esl_ppls, dtype=np.float64)
    ai = np.asarray(ai_ppls, dtype=np.float64)
    if esl.ndim != 1 or ai.ndim != 1:
        raise ValueError("esl_ppls and ai_ppls must be 1D arrays")
    if not (np.all(np.isfinite(esl)) and np.all(np.isfinite(ai))):
        raise ValueError("esl_ppls and ai_ppls must contain only finite values")

    n_esl = int(esl.size)
    n_ai = int(ai.size)
    if n_esl == 0 or n_ai == 0:
        return {
            "pairs": [],
            "esl_indices": np.empty(0, dtype=np.int64),
            "ai_indices": np.empty(0, dtype=np.int64),
            "n_iso": 0,
            "deltas": np.empty(0, dtype=np.float64),
            "max_delta_ppl": 0.0,
            "mean_delta_ppl": 0.0,
            "method": "hungarian" if max(n_esl, n_ai) <= max_hungarian_n else "greedy",
        }

    pairs: list[tuple[int, int]] = []
    if max(n_esl, n_ai) <= int(max_hungarian_n):
        method = "hungarian"
        diffs = np.abs(esl[:, None] - ai[None, :])
        big_m = float(min(n_esl, n_ai) + 1) * (cap + 1.0) + 1e6
        cost = np.where(diffs <= cap + 1e-12, diffs, big_m)
        row_ind, col_ind = linear_sum_assignment(cost)
        for r, c in zip(row_ind.tolist(), col_ind.tolist(), strict=True):
            if float(diffs[r, c]) <= cap + 1e-12:
                pairs.append((r, c))
    else:
        method = "greedy"
        esl_order = np.argsort(esl, kind="mergesort")
        ai_order = np.argsort(ai, kind="mergesort")
        p = 0
        q = 0
        while p < n_esl and q < n_ai:
            i = int(esl_order[p])
            j = int(ai_order[q])
            diff = float(esl[i] - ai[j])
            if abs(diff) <= cap + 1e-12:
                pairs.append((i, j))
                p += 1
                q += 1
            elif diff < -cap:
                p += 1
            else:
                q += 1

    pairs.sort()
    esl_idx = np.asarray([p[0] for p in pairs], dtype=np.int64)
    ai_idx = np.asarray([p[1] for p in pairs], dtype=np.int64)
    deltas = (
        np.abs(esl[esl_idx] - ai[ai_idx])
        if pairs
        else np.empty(0, dtype=np.float64)
    )
    return {
        "pairs": pairs,
        "esl_indices": esl_idx,
        "ai_indices": ai_idx,
        "n_iso": len(pairs),
        "deltas": deltas,
        "max_delta_ppl": float(np.max(deltas)) if pairs else 0.0,
        "mean_delta_ppl": float(np.mean(deltas)) if pairs else 0.0,
        "method": method,
    }


# ---------------------------------------------------------------------------
# 9. Cohen's d & Locked 2-Feature Calib-Fit Fusion
# ---------------------------------------------------------------------------


def cohens_d(
    group_a: Sequence[float] | np.ndarray,
    group_b: Sequence[float] | np.ndarray,
) -> float:
    """Compute pooled-SD Cohen's ``d = (mean(a) - mean(b)) / s_pooled``."""
    a = _as_finite_1d(group_a, name="group_a", min_len=2)
    b = _as_finite_1d(group_b, name="group_b", min_len=2)
    na, nb = int(a.size), int(b.size)
    var_a = float(np.var(a, ddof=1))
    var_b = float(np.var(b, ddof=1))
    pooled_var = ((na - 1) * var_a + (nb - 1) * var_b) / float(na + nb - 2)
    mean_diff = float(np.mean(a) - np.mean(b))
    if pooled_var <= 0.0:
        if mean_diff == 0.0:
            return 0.0
        return math.copysign(float("inf"), mean_diff)
    return float(mean_diff / math.sqrt(pooled_var))


def fit_locked_2feat_fusion(
    calib_feat_a: Sequence[float] | np.ndarray,
    calib_feat_b: Sequence[float] | np.ndarray,
    calib_y: Sequence[int] | np.ndarray,
    eval_feat_a: Sequence[float] | np.ndarray,
    eval_feat_b: Sequence[float] | np.ndarray,
    eval_y: Sequence[int] | np.ndarray,
    *,
    c_reg: float = 1.0,
    seed: int = GLOBAL_SEED,
) -> dict[str, Any]:
    """Fit locked 2-feature L2 logistic fusion strictly on ``calib`` and evaluate on ``eval``.

    Thresholds ``tau_1pct`` and ``tau_5pct`` are frozen strictly from ``calib``
    negative (human) logits; ``eval_y`` is never touched during fitting or calibration.
    """
    cy = _as_binary_labels(calib_y, name="calib_y", require_both=True)
    ca = _as_finite_1d(calib_feat_a, name="calib_feat_a")
    cb = _as_finite_1d(calib_feat_b, name="calib_feat_b")
    if not (cy.size == ca.size == cb.size):
        raise ValueError("calib arrays must have equal length")

    ey = _as_binary_labels(eval_y, name="eval_y", require_both=True)
    ea = _as_finite_1d(eval_feat_a, name="eval_feat_a")
    eb = _as_finite_1d(eval_feat_b, name="eval_feat_b")
    if not (ey.size == ea.size == eb.size):
        raise ValueError("eval arrays must have equal length")

    if isinstance(c_reg, bool) or not isinstance(c_reg, (int, float, np.floating)) or float(c_reg) <= 0.0:
        raise ValueError("c_reg must be strictly positive")

    x_calib = np.column_stack([ca, cb])
    x_eval = np.column_stack([ea, eb])

    scaler = StandardScaler()
    x_calib_s = scaler.fit_transform(x_calib)
    x_eval_s = scaler.transform(x_eval)

    clf = LogisticRegression(
        C=float(c_reg),
        solver="lbfgs",
        max_iter=1000,
        random_state=seed,
    )
    clf.fit(x_calib_s, cy)

    calib_logits = clf.decision_function(x_calib_s)
    eval_logits = clf.decision_function(x_eval_s)
    eval_probs = clf.predict_proba(x_eval_s)[:, 1]

    thresholds = calibrate_native_thresholds(calib_logits[cy == 0])
    tau_1 = thresholds["tau_1pct"]
    tau_5 = thresholds["tau_5pct"]

    return {
        "coef": clf.coef_[0].astype(np.float64).copy(),
        "intercept": float(clf.intercept_[0]),
        "calib_tau_1pct": tau_1,
        "calib_tau_5pct": tau_5,
        "eval_auroc": compute_auroc(ey, eval_logits),
        "eval_auprc": compute_auprc(ey, eval_logits),
        "eval_sauc_1pct": compute_sauc_at_fpr(ey, eval_logits, max_fpr=0.01),
        "eval_tpr_1pct": compute_tpr_at_threshold(ey, eval_logits, tau_1),
        "eval_fpr_1pct": compute_fpr_at_threshold(ey, eval_logits, tau_1),
        "eval_tpr_5pct": compute_tpr_at_threshold(ey, eval_logits, tau_5),
        "eval_fpr_5pct": compute_fpr_at_threshold(ey, eval_logits, tau_5),
        "eval_debiased_ece": debiased_ece(ey, eval_probs, n_bins=15),
        "eval_brier": brier_score(ey, eval_probs),
        "eval_saturation": ceiling_saturation(eval_probs),
        "eval_logits": eval_logits,
        "eval_probs": eval_probs,
    }


__all__ = [
    "GLOBAL_SEED",
    "TAU0_LANDSCAPE",
    "TAU0_NTS",
    "TAU0_SRTD",
    "benjamini_hochberg",
    "brier_score",
    "c8_bonferroni2_pvalue",
    "calibrate_native_thresholds",
    "ceiling_saturation",
    "clopper_pearson_ci",
    "cluster_robust_logistic_wald",
    "cohens_d",
    "compute_auprc",
    "compute_auroc",
    "compute_fpr_at_threshold",
    "compute_roc_curve",
    "compute_sauc_at_fpr",
    "compute_tpr_at_threshold",
    "debiased_ece",
    "fit_locked_2feat_fusion",
    "freedman_lane_cluster_permutation",
    "holm_bonferroni",
    "iut_pvalue",
    "make_component_group_kfold",
    "match_iso_ppl_pairs",
    "null_b_attribution_test",
    "obuchowski_clustered_delong",
    "paired_component_bootstrap",
    "tier_a_residualized_test",
    "tier_b_complementarity_test",
]
