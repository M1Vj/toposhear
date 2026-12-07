"""Unit tests for src/toposhear/stats.py (Lane B)."""

from __future__ import annotations

import importlib.util
import math
from pathlib import Path
import sys

import numpy as np
import pytest
from sklearn.metrics import average_precision_score, roc_auc_score
import statsmodels.api as sm

_SRC_DIR = str(Path(__file__).resolve().parents[1] / "src")
if importlib.util.find_spec("toposhear") is None and _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

from toposhear.stats import (  # noqa: E402
    benjamini_hochberg,
    brier_score,
    c8_bonferroni2_pvalue,
    calibrate_native_thresholds,
    ceiling_saturation,
    clopper_pearson_ci,
    cluster_robust_logistic_wald,
    cohens_d,
    compute_auprc,
    compute_auroc,
    compute_fpr_at_threshold,
    compute_roc_curve,
    compute_sauc_at_fpr,
    compute_tpr_at_threshold,
    debiased_ece,
    fit_locked_2feat_fusion,
    freedman_lane_cluster_permutation,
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


# ---------------------------------------------------------------------------
# 1. ROC, AUROC, AUPRC, sAUC@1%, TPR/FPR
# ---------------------------------------------------------------------------


def test_roc_and_auroc_tie_aware_matches_sklearn() -> None:
    y = np.array([1, 1, 0, 1, 0, 0, 1, 0, 1, 0])
    s = np.array([0.9, 0.7, 0.7, 0.5, 0.5, 0.5, 0.4, 0.2, 0.2, 0.1])

    fpr, tpr, thresholds = compute_roc_curve(y, s)
    assert fpr[0] == 0.0 and tpr[0] == 0.0 and thresholds[0] == np.inf
    assert fpr[-1] == 1.0 and tpr[-1] == 1.0
    assert np.all(np.diff(fpr) >= 0.0)
    assert np.all(np.diff(tpr) >= 0.0)

    auroc = compute_auroc(y, s)
    assert math.isclose(auroc, float(roc_auc_score(y, s)), rel_tol=0.0, abs_tol=1e-12)


def test_sauc_at_fpr_exact_interpolation_and_endpoints() -> None:
    # Perfect separation -> sAUC@1% == 1.0
    y_perf = np.array([0] * 100 + [1] * 100)
    s_perf = np.concatenate([np.linspace(0.0, 0.4, 100), np.linspace(0.6, 1.0, 100)])
    assert math.isclose(compute_sauc_at_fpr(y_perf, s_perf, max_fpr=0.01), 1.0, abs_tol=1e-12)

    # All-tied scores: ROC is straight line (0,0) -> (1,1), integral_0^a u du / a = 0.5 * a.
    s_tied = np.ones_like(s_perf)
    assert math.isclose(compute_sauc_at_fpr(y_perf, s_tied, max_fpr=0.01), 0.005, abs_tol=1e-12)
    assert math.isclose(compute_sauc_at_fpr(y_perf, s_tied, max_fpr=1.0), 0.5, abs_tol=1e-12)

    # Partial interpolation straddling max_fpr on arbitrary scores matches full AUROC at max_fpr=1.0.
    rng = np.random.default_rng(11)
    y_rand = rng.integers(0, 2, size=200)
    s_rand = np.round(rng.normal(size=200), 1)  # deliberate ties
    assert math.isclose(
        compute_sauc_at_fpr(y_rand, s_rand, max_fpr=1.0),
        compute_auroc(y_rand, s_rand),
        abs_tol=1e-12,
    )
    val_1pct = compute_sauc_at_fpr(y_rand, s_rand, max_fpr=0.01)
    assert 0.0 <= val_1pct <= 1.0


def test_auprc_and_threshold_tpr_fpr_exact() -> None:
    y = np.array([0, 0, 0, 1, 1, 1])
    s = np.array([0.1, 0.4, 0.5, 0.5, 0.8, 0.9])
    assert math.isclose(compute_auprc(y, s), float(average_precision_score(y, s)), abs_tol=1e-12)
    # Rule is score >= threshold.
    assert math.isclose(compute_tpr_at_threshold(y, s, 0.5), 1.0, abs_tol=1e-12)
    assert math.isclose(compute_fpr_at_threshold(y, s, 0.5), 1.0 / 3.0, abs_tol=1e-12)


# ---------------------------------------------------------------------------
# 2. Native Calibration Thresholds & Clopper-Pearson CI
# ---------------------------------------------------------------------------


def test_calibrate_native_thresholds_800_exact_order_stats() -> None:
    scores = np.arange(800, dtype=np.float64)
    cal = calibrate_native_thresholds(scores)

    assert cal["n_calib"] == 800
    assert cal["k_1pct"] == 8
    assert cal["k_5pct"] == 40
    # 8th largest = 792.0 (indices 792..799 -> 8 items); 40th largest = 760.0.
    assert cal["tau_1pct"] == 792.0
    assert cal["tau_5pct"] == 760.0
    assert cal["fp_1pct"] == 8
    assert cal["fp_5pct"] == 40
    assert math.isclose(cal["realized_calib_fpr_1pct"], 0.01, abs_tol=1e-12)
    assert math.isclose(cal["realized_calib_fpr_5pct"], 0.05, abs_tol=1e-12)

    lo, hi = cal["cp_ci_1pct_95"]
    assert math.isclose(lo, 0.004327, abs_tol=1e-5)
    assert math.isclose(hi, 0.019609, abs_tol=1e-5)


def test_calibrate_native_thresholds_tie_safe_guard() -> None:
    # 20 items tied at the top of 800 scores -> tie_safe bumps above boundary so FPR <= 1%.
    scores = np.arange(800, dtype=np.float64)
    scores[780:] = 999.0
    cal = calibrate_native_thresholds(scores, tie_safe=True)
    assert cal["fp_1pct"] == 0
    assert cal["tau_1pct"] > 999.0
    assert cal["realized_calib_fpr_1pct"] <= 0.01


def test_clopper_pearson_ci_exact_r3a_reference_values() -> None:
    # 8/800 2-sided 95% CI: [0.43%, 1.96%]
    lo_8, hi_8 = clopper_pearson_ci(8, 800, alpha=0.05, one_sided_upper=False)
    assert abs(lo_8 - 0.004327) < 1e-5
    assert abs(hi_8 - 0.019609) < 1e-5

    # 22/650 1-sided 95% upper: 4.80% <= 5.0%
    lo_22, hi_22 = clopper_pearson_ci(22, 650, alpha=0.05, one_sided_upper=True)
    assert lo_22 == 0.0
    assert abs(hi_22 - 0.04799) < 5e-5
    assert hi_22 <= 0.050

    # 23/650 1-sided 95% upper: 4.98% <= 5.0%; 24/650 exceeds 5.0%
    _, hi_23 = clopper_pearson_ci(23, 650, alpha=0.05, one_sided_upper=True)
    _, hi_24 = clopper_pearson_ci(24, 650, alpha=0.05, one_sided_upper=True)
    assert abs(hi_23 - 0.04978) < 5e-5
    assert hi_23 <= 0.050
    assert hi_24 > 0.050

    # Boundary k = 0 and k = n
    assert clopper_pearson_ci(0, 100)[0] == 0.0
    assert clopper_pearson_ci(100, 100)[1] == 1.0


# ---------------------------------------------------------------------------
# 3. Calibration & Saturation Diagnostics
# ---------------------------------------------------------------------------


def test_debiased_ece_calibrated_vs_miscalibrated() -> None:
    rng = np.random.default_rng(2026)
    probs = rng.uniform(0.05, 0.95, size=4000)
    y_cal = (rng.uniform(size=4000) < probs).astype(int)

    ece_good = debiased_ece(y_cal, probs, n_bins=15)
    ece_bad = debiased_ece(y_cal, np.clip(probs + 0.35, 0.0, 1.0), n_bins=15)
    assert 0.0 <= ece_good < 0.03
    assert ece_bad > 0.25


def test_brier_score_and_ceiling_saturation() -> None:
    y = np.array([0, 0, 1, 1])
    p = np.array([0.0005, 0.2, 0.8, 0.9995])
    expected_brier = float(np.mean((p - y) ** 2))
    assert math.isclose(brier_score(y, p), expected_brier, abs_tol=1e-12)

    sat = ceiling_saturation(p, high=0.999, low=0.001)
    assert sat["n_high"] == 1
    assert sat["n_low"] == 1
    assert math.isclose(sat["frac_high"], 0.25, abs_tol=1e-12)
    assert math.isclose(sat["frac_low"], 0.25, abs_tol=1e-12)
    assert math.isclose(sat["frac_saturated"], 0.50, abs_tol=1e-12)


# ---------------------------------------------------------------------------
# 4. Paired Component-Cluster Bootstrap
# ---------------------------------------------------------------------------


def test_paired_component_bootstrap_detects_superior_model() -> None:
    rng = np.random.default_rng(101)
    n_comp = 80
    comp_ids = np.repeat([f"c{i:03d}" for i in range(n_comp)], 2)
    y = np.tile([0, 1], n_comp)
    scores_a = y * 2.2 + rng.normal(scale=0.8, size=y.size)
    scores_b = y * 0.6 + rng.normal(scale=1.0, size=y.size)

    res = paired_component_bootstrap(
        comp_ids, y, scores_a, scores_b, compute_auroc, B=400, seed=20261206
    )
    res_repeat = paired_component_bootstrap(
        comp_ids, y, scores_a, scores_b, compute_auroc, B=400, seed=20261206
    )

    assert res == res_repeat
    assert res["inference_blocked"] is False
    assert res["invalid_fraction"] == 0.0
    assert res["point_delta"] > 0.15
    assert res["ci_lower"] is not None and res["ci_lower"] > 0.0
    assert res["p_one_sided_gt"] is not None and res["p_one_sided_gt"] < 0.01


def test_paired_component_bootstrap_blocks_when_invalid_exceeds_1pct() -> None:
    # 4 pure-class components (2 pos, 2 neg) -> single-class probability = 2*(0.5^4) = 12.5% >> 1%.
    comp_ids = ["p1", "p1", "p2", "p2", "n1", "n1", "n2", "n2"]
    y = np.array([1, 1, 1, 1, 0, 0, 0, 0])
    sa = np.array([0.9, 0.8, 0.85, 0.75, 0.2, 0.1, 0.3, 0.15])
    sb = np.array([0.6, 0.7, 0.55, 0.65, 0.4, 0.3, 0.5, 0.25])

    res = paired_component_bootstrap(
        comp_ids, y, sa, sb, compute_auroc, B=500, seed=20261206, max_invalid_fraction=0.01
    )
    assert res["invalid_fraction"] > 0.01
    assert res["inference_blocked"] is True
    assert res["ci_lower"] is None
    assert res["ci_upper"] is None
    assert res["p_two_sided"] is None


# ---------------------------------------------------------------------------
# 5. Obuchowski (1997) Clustered DeLong Test
# ---------------------------------------------------------------------------


def _manual_iid_delong(y: np.ndarray, sa: np.ndarray, sb: np.ndarray) -> tuple[float, float, float]:
    """Reference classical i.i.d. DeLong (1988) variance of (AUC_A - AUC_B)."""
    pos_a, neg_a = sa[y == 1], sa[y == 0]
    pos_b, neg_b = sb[y == 1], sb[y == 0]
    n1, n0 = pos_a.size, neg_a.size

    def _psi_mats(pos: np.ndarray, neg: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
        gt = (pos[:, None] > neg[None, :]).astype(np.float64)
        eq = 0.5 * (pos[:, None] == neg[None, :]).astype(np.float64)
        psi = gt + eq
        v10 = psi.mean(axis=1)
        v01 = psi.mean(axis=0)
        return v10, v01, float(v10.mean())

    v10_a, v01_a, auc_a = _psi_mats(pos_a, neg_a)
    v10_b, v01_b, auc_b = _psi_mats(pos_b, neg_b)

    d10 = (v10_a - auc_a) - (v10_b - auc_b)
    d01 = (v01_a - auc_a) - (v01_b - auc_b)
    var_delta = float(np.dot(d10, d10) / (n1 * (n1 - 1)) + np.dot(d01, d01) / (n0 * (n0 - 1)))
    return auc_a, auc_b, math.sqrt(var_delta)


def test_obuchowski_recovers_exact_iid_delong_when_cluster_size_1() -> None:
    rng = np.random.default_rng(2026)
    n = 120
    y = np.array([0] * 60 + [1] * 60)
    sa = np.round(y * 1.1 + rng.normal(size=n), 1)  # include ties
    sb = np.round(y * 0.5 + rng.normal(size=n), 1)
    singletons = [f"item_{i}" for i in range(n)]

    res = obuchowski_clustered_delong(singletons, y, sa, sb)
    ref_auc_a, ref_auc_b, ref_se = _manual_iid_delong(y, sa, sb)

    assert math.isclose(res["auc_a"], ref_auc_a, abs_tol=1e-12)
    assert math.isclose(res["auc_b"], ref_auc_b, abs_tol=1e-12)
    assert math.isclose(res["se"], ref_se, abs_tol=1e-12)
    assert res["n_clusters"] == n


def test_obuchowski_wider_se_when_clustered() -> None:
    rng = np.random.default_rng(314)
    n_clusters = 40
    m = 5  # 5 correlated items per cluster
    comp_ids = np.repeat(np.arange(n_clusters), m)
    cluster_y = np.array([0] * 20 + [1] * 20)
    y = np.repeat(cluster_y, m)

    # Strong cluster-level random effect induces high intra-cluster correlation.
    u_a = np.repeat(rng.normal(scale=1.2, size=n_clusters), m)
    u_b = np.repeat(rng.normal(scale=1.2, size=n_clusters), m)
    sa = y * 1.5 + u_a + rng.normal(scale=0.1, size=y.size)
    sb = y * 0.8 + u_b + rng.normal(scale=0.1, size=y.size)

    res_clustered = obuchowski_clustered_delong(comp_ids, y, sa, sb)
    res_naive_iid = obuchowski_clustered_delong(np.arange(y.size), y, sa, sb)

    assert math.isclose(res_clustered["delta"], res_naive_iid["delta"], abs_tol=1e-12)
    assert res_clustered["se"] > 1.8 * res_naive_iid["se"]


def test_obuchowski_mixed_clusters_psd_and_identical_scores() -> None:
    rng = np.random.default_rng(88)
    # Mix of paired (pos+neg) clusters and pure-class clusters.
    comp_ids = (
        [f"pair_{i}" for i in range(15) for _ in range(2)]
        + [f"pos_{i}" for i in range(5)]
        + [f"neg_{i}" for i in range(5)]
    )
    y = np.array([0, 1] * 15 + [1] * 5 + [0] * 5)
    sa = y * 1.4 + rng.normal(size=y.size)
    sb = y * 0.7 + rng.normal(size=y.size)

    res = obuchowski_clustered_delong(comp_ids, y, sa, sb)
    assert res["var_a"] >= 0.0 and res["var_b"] >= 0.0 and res["var_delta"] >= 0.0
    assert 0.0 <= res["p_two_sided"] <= 1.0

    # Identical scores give delta=0, se=0, p=1.0
    res_eq = obuchowski_clustered_delong(comp_ids, y, sa, sa)
    assert res_eq["delta"] == 0.0
    assert res_eq["se"] == 0.0
    assert res_eq["p_two_sided"] == 1.0


# ---------------------------------------------------------------------------
# 6. Stratified Component GroupKFold
# ---------------------------------------------------------------------------


def test_make_component_group_kfold_zero_leakage_and_stratified() -> None:
    # Mixed paired clusters + pure-class clusters of varying sizes.
    comp_ids = (
        [f"m_{i}" for i in range(10) for _ in range(2)]
        + [f"p_{i}" for i in range(10) for _ in range(3)]
        + [f"n_{i}" for i in range(10) for _ in range(2)]
    )
    y = np.array([0, 1] * 10 + [1] * 30 + [0] * 20)
    folds = make_component_group_kfold(comp_ids, y, n_splits=5, seed=20261206)

    assert len(folds) == 5
    seen_test: list[int] = []
    comp_arr = np.asarray(comp_ids)
    for tr, te in folds:
        assert set(comp_arr[tr]).isdisjoint(set(comp_arr[te]))
        assert set(y[tr].tolist()) == {0, 1}
        assert set(y[te].tolist()) == {0, 1}
        seen_test.extend(te.tolist())
    assert sorted(seen_test) == list(range(y.size))


# ---------------------------------------------------------------------------
# 7. Cluster-Robust Sandwich Wald, Freedman-Lane Perm, Tier-A/B & Null-B
# ---------------------------------------------------------------------------


def test_cluster_robust_logistic_wald_matches_statsmodels() -> None:
    rng = np.random.default_rng(2026)
    n_clusters = 40
    m = 4
    comp_ids = np.repeat(np.arange(n_clusters), m)
    n = n_clusters * m
    eta0 = rng.normal(size=n)
    score = rng.normal(size=n)
    lin = -0.2 + 0.9 * eta0 + 0.7 * score
    y = (rng.uniform(size=n) < 1.0 / (1.0 + np.exp(-lin))).astype(int)

    ours = cluster_robust_logistic_wald(comp_ids, y, eta0, score)

    X_sm = sm.add_constant(np.column_stack([eta0, score]))
    sm_res = sm.Logit(y, X_sm).fit(disp=False, cov_type="cluster", cov_kwds={"groups": comp_ids})

    assert math.isclose(ours["beta"], float(sm_res.params[2]), rel_tol=1e-4, abs_tol=1e-5)
    assert math.isclose(ours["se_wald"], float(sm_res.bse[2]), rel_tol=1e-4, abs_tol=1e-5)
    assert math.isclose(ours["z_wald"], float(sm_res.tvalues[2]), rel_tol=1e-4, abs_tol=1e-5)
    assert math.isclose(ours["p_wald"], float(sm_res.pvalues[2]), rel_tol=1e-4, abs_tol=1e-5)


def test_freedman_lane_null_calibration_and_paired_cluster_power() -> None:
    rng = np.random.default_rng(20261206)

    # (a) Null Type-I error control across 80 extreme-ICC clustered confounded draws
    # (ICC(Y)=1.0, ICC(s_perp)~0.99 — naive i.i.d. permutation would explode to ~35% FPR).
    p_nulls: list[float] = []
    for rep in range(80):
        n_cl = 40
        m = 4
        comp_ids = np.repeat(np.arange(n_cl), m)
        strata = np.repeat(np.arange(2), (n_cl // 2) * m)
        eta_cl = rng.normal(size=n_cl)
        y_cl = (rng.uniform(size=n_cl) < 1.0 / (1.0 + np.exp(-1.0 * eta_cl))).astype(int)
        eta0 = np.repeat(eta_cl, m) + rng.normal(scale=0.1, size=n_cl * m)
        y = np.repeat(y_cl, m)
        s_perp = np.repeat(rng.normal(scale=1.0, size=n_cl), m) + rng.normal(
            scale=0.1, size=n_cl * m
        )
        res = freedman_lane_cluster_permutation(
            comp_ids, y, eta0, s_perp, strata=strata, n_permutations=150, seed=5000 + rep
        )
        p_nulls.append(res["p_perm"])
    p_arr = np.asarray(p_nulls, dtype=np.float64)
    assert float(np.mean(p_arr < 0.05)) <= 0.11
    assert 0.35 <= float(np.mean(p_arr)) <= 0.65

    # (b) Strong power on paired [H, AI] mixed clusters ALWAYS sorted [0, 1] inside each cluster!
    n_pairs = 60
    pair_ids = np.repeat(np.arange(n_pairs), 2)
    y_paired = np.tile([0, 1], n_pairs)
    eta0_paired = rng.normal(scale=0.5, size=2 * n_pairs)
    s_perp_sig = np.repeat(rng.normal(scale=0.5, size=n_pairs), 2) + 1.4 * (y_paired - 0.5) + rng.normal(
        scale=0.4, size=2 * n_pairs
    )
    res_sig = freedman_lane_cluster_permutation(
        pair_ids, y_paired, eta0_paired, s_perp_sig, n_permutations=500, seed=20261206
    )
    assert res_sig["p_perm"] < 0.005
    assert res_sig["p_perm_one_sided_gt"] < 0.005


def test_tier_a_residualized_test_confounded_null_vs_true_signal() -> None:
    rng = np.random.default_rng(20261206)
    n_clusters = 80
    m = 3
    comp_ids = np.repeat(np.arange(n_clusters), m)
    n = n_clusters * m
    z = rng.normal(size=(n, 7))
    # Strong nonlinear confound driving BOTH Y and s.
    confound = 1.3 * z[:, 0] - 0.8 * (z[:, 1] ** 2 - 1.0) + 0.7 * z[:, 2]
    y = (rng.uniform(size=n) < 1.0 / (1.0 + np.exp(-confound))).astype(int)

    # Purely confounded score (zero true signal beyond Z_tier_a).
    s_null = 1.2 * confound + rng.normal(scale=0.6, size=n)
    res_null = tier_a_residualized_test(
        comp_ids, y, s_null, z, n_splits=5, n_permutations=400, seed=20261206
    )
    assert res_null["auroc_raw"] > 0.75
    assert res_null["auroc_res_tier_a"] < 0.60
    assert res_null["p_iut"] == max(res_null["p_wald"], res_null["p_perm"])
    assert res_null["p_iut"] > 0.05

    # Genuine signal orthogonal to Z_tier_a.
    s_sig = 0.8 * confound + 1.6 * y + rng.normal(scale=0.6, size=n)
    res_sig = tier_a_residualized_test(
        comp_ids, y, s_sig, z, n_splits=5, n_permutations=400, seed=20261206
    )
    assert res_sig["auroc_res_tier_a"] > 0.75
    assert res_sig["p_iut"] == max(res_sig["p_wald"], res_sig["p_perm"])
    assert res_sig["p_iut"] < 0.005


def test_tier_b_complementarity_test_null_vs_complementary_signal() -> None:
    rng = np.random.default_rng(404)
    n_clusters = 100
    m = 3
    comp_ids = np.repeat(np.arange(n_clusters), m)
    strata = np.repeat(["raid", "ood"], (n_clusters // 2) * m)
    n = n_clusters * m
    # 12 covariates (mirrors multi-baseline Tier-B matrix)
    z = rng.normal(size=(n, 12))
    latent_base = 1.0 * z[:, 0] + 0.8 * z[:, 1] - 0.6 * z[:, 2]
    latent_topo = rng.normal(size=n)
    y = (rng.uniform(size=n) < 1.0 / (1.0 + np.exp(-(latent_base + 1.5 * latent_topo)))).astype(int)

    # Redundant score (pure function of Z + noise).
    s_redundant = 0.9 * latent_base + rng.normal(scale=0.5, size=n)
    res_red = tier_b_complementarity_test(
        comp_ids, y, s_redundant, z, strata=strata, n_splits=5, n_permutations=400, seed=20261206
    )
    assert res_red["p_iut"] == max(res_red["p_wald"], res_red["p_perm"])
    assert res_red["p_iut"] > 0.05

    # Complementary score capturing the orthogonal latent_topo channel.
    s_comp = latent_topo + rng.normal(scale=0.35, size=n)
    res_comp = tier_b_complementarity_test(
        comp_ids, y, s_comp, z, strata=strata, n_splits=5, n_permutations=400, seed=20261206
    )
    assert res_comp["p_iut"] == max(res_comp["p_wald"], res_comp["p_perm"])
    assert res_comp["p_iut"] < 0.005
    assert res_comp["delta_auroc"] > 0.08
    assert res_comp["delta_tpr_1pct"] > 0.05


def test_null_b_attribution_test_explained_vs_unexplained() -> None:
    rng = np.random.default_rng(505)
    n = 250
    comp_ids = np.repeat(np.arange(50), 5)
    null_b = rng.normal(size=(n, 18))
    w_true = rng.normal(scale=0.5, size=18)
    y = (null_b @ w_true + rng.normal(scale=0.5, size=n) > 0).astype(int)

    # Score completely explained by 18-dim Null-B -> R^2 >= 0.85, residual AUROC collapses.
    s_explained = null_b @ w_true + rng.normal(scale=0.15, size=n)
    res_exp = null_b_attribution_test(comp_ids, y, s_explained, null_b, n_splits=5, seed=20261206)
    assert res_exp["r2_null_b_oof"] > 0.85
    assert res_exp["auroc_res_null_b"] < 0.62

    # Score orthogonal to Null-B -> low R^2, high residual AUROC.
    y_orth = rng.integers(0, 2, size=n)
    s_orth = 2.0 * y_orth + rng.normal(scale=0.5, size=n)
    res_orth = null_b_attribution_test(comp_ids, y_orth, s_orth, null_b, n_splits=5, seed=20261206)
    assert res_orth["r2_null_b_oof"] < 0.15
    assert res_orth["auroc_res_null_b"] > 0.90


# ---------------------------------------------------------------------------
# 8. Multiple Testing (Holm M=12, IUT, C8 Bonferroni-2, BH FDR)
# ---------------------------------------------------------------------------


def test_iut_and_c8_bonferroni2_exact() -> None:
    assert iut_pvalue([0.0002, 0.015, 0.004]) == 0.015
    assert math.isclose(c8_bonferroni2_pvalue(0.012, 0.40), 0.024, abs_tol=1e-12)
    assert c8_bonferroni2_pvalue(0.7, 0.8) == 1.0
    with pytest.raises(ValueError):
        iut_pvalue([])
    with pytest.raises(ValueError):
        iut_pvalue([0.5, 1.2])


def test_holm_bonferroni_m12_stepdown_exact() -> None:
    pvals = {
        "C1": 1e-5,
        "C2": 2e-4,
        "C3": 0.001,
        "C4": 0.003,
        "C5": 0.0045,
        "C6": 0.008,   # rank 6 -> * 7 = 0.056 -> first non-rejection!
        "C7": 0.007,   # rank 6 actually is C7 (0.007 * 7 = 0.049 < 0.05 -> reject!), C6 rank 7 (* 6 = 0.048 -> step-down max(0.049, 0.048)=0.049 < 0.05 -> reject!)
        "C8": c8_bonferroni2_pvalue(0.006, 0.25),  # 0.012 -> rank 8 (* 5 = 0.060 >= 0.05 -> fail)
        "C9": 0.020,
        "C10": 0.040,
        "C11": 0.120,
        "C12": 0.500,
    }
    res = holm_bonferroni(pvals, alpha=0.05)
    assert len(res) == 12
    assert math.isclose(res["C1"]["p_adjusted"], 12 * 1e-5, abs_tol=1e-12)
    assert res["C7"]["rank"] == 6
    assert math.isclose(res["C7"]["p_adjusted"], 7 * 0.007, abs_tol=1e-12)
    assert res["C7"]["reject"] is True
    # Step-down monotonicity enforcement: C6 (0.008 * 6 = 0.048) clamped up to max(0.049, 0.048) = 0.049.
    assert res["C6"]["rank"] == 7
    assert math.isclose(res["C6"]["p_adjusted"], 0.049, abs_tol=1e-12)
    assert res["C6"]["reject"] is True
    # C8 = 0.012 * 5 = 0.060 -> not rejected; C9..C12 also not rejected.
    assert math.isclose(res["C8"]["p_adjusted"], 0.060, abs_tol=1e-12)
    assert res["C8"]["reject"] is False
    for key in ("C9", "C10", "C11", "C12"):
        assert res[key]["reject"] is False


def test_benjamini_hochberg_fdr_exact() -> None:
    pvals = {"h1": 0.005, "h2": 0.015, "h3": 0.020, "h4": 0.040, "h5": 0.250}
    bh = benjamini_hochberg(pvals, alpha=0.05)
    holm = holm_bonferroni(pvals, alpha=0.05)

    # Hand-checked: raw M/i * p = [0.025, 0.0375, 0.03333, 0.05, 0.25]
    # Step-up min from right: [0.025, 0.03333, 0.03333, 0.05, 0.25]
    assert math.isclose(bh["h1"]["p_adjusted"], 0.025, abs_tol=1e-12)
    assert math.isclose(bh["h2"]["p_adjusted"], 5.0 * 0.020 / 3.0, abs_tol=1e-12)
    assert math.isclose(bh["h3"]["p_adjusted"], 5.0 * 0.020 / 3.0, abs_tol=1e-12)
    assert math.isclose(bh["h4"]["p_adjusted"], 0.05, abs_tol=1e-12)
    assert bh["h4"]["reject"] is True
    assert bh["h5"]["reject"] is False
    for k in pvals:
        assert bh[k]["p_adjusted"] <= holm[k]["p_adjusted"] + 1e-12


# ---------------------------------------------------------------------------
# 9. Exact 1-to-1 Iso-PPL Matching (C12 / H5b)
# ---------------------------------------------------------------------------


def test_match_iso_ppl_hungarian_cap_uniqueness_and_optimality() -> None:
    # Unsorted order traps naive index-order greedy; Hungarian achieves N_iso=3 and min sum.
    esl = np.array([10.4, 10.0, 20.0, 50.0])
    ai = np.array([10.3, 10.7, 20.4, 30.0])

    res = match_iso_ppl_pairs(esl, ai, max_delta_ppl=0.5)
    assert res["method"] == "hungarian"
    assert res["n_iso"] == 3
    assert res["max_delta_ppl"] <= 0.5 + 1e-12
    # Strict 1-to-1 uniqueness.
    assert len(set(res["esl_indices"].tolist())) == res["n_iso"]
    assert len(set(res["ai_indices"].tolist())) == res["n_iso"]
    # Optimal pairing: (1->0: 0.3), (0->1: 0.3), (2->2: 0.4) -> sum = 1.0, mean = 1/3.
    assert math.isclose(float(np.sum(res["deltas"])), 1.0, abs_tol=1e-12)


def test_match_iso_ppl_greedy_fallback_and_disjoint_ranges() -> None:
    rng = np.random.default_rng(12)
    esl = rng.uniform(10.0, 30.0, size=60)
    ai = rng.uniform(10.0, 30.0, size=80)

    res_h = match_iso_ppl_pairs(esl, ai, max_delta_ppl=0.5, max_hungarian_n=200)
    res_g = match_iso_ppl_pairs(esl, ai, max_delta_ppl=0.5, max_hungarian_n=10)

    assert res_h["method"] == "hungarian"
    assert res_g["method"] == "greedy"
    # Sorted two-pointer is exact maximum cardinality on 1D tolerance intervals.
    assert res_g["n_iso"] == res_h["n_iso"]
    assert res_g["max_delta_ppl"] <= 0.5 + 1e-12
    assert len(set(res_g["esl_indices"].tolist())) == res_g["n_iso"]
    assert len(set(res_g["ai_indices"].tolist())) == res_g["n_iso"]
    # Hungarian total delta <= greedy total delta.
    assert float(np.sum(res_h["deltas"])) <= float(np.sum(res_g["deltas"])) + 1e-10

    # Disjoint PPL ranges yield 0 pairs cleanly.
    res_none = match_iso_ppl_pairs(np.array([5.0, 6.0]), np.array([20.0, 21.0]), max_delta_ppl=0.5)
    assert res_none["n_iso"] == 0
    assert res_none["pairs"] == []
    assert res_none["max_delta_ppl"] == 0.0


# ---------------------------------------------------------------------------
# 10. Cohen's d & Locked 2-Feature Calib-Fit Fusion
# ---------------------------------------------------------------------------


def test_cohens_d_exact_and_antisymmetry() -> None:
    a = np.array([2.0, 4.0, 6.0, 8.0])
    b = np.array([0.0, 2.0, 4.0, 6.0])
    # mean diff = 2.0, sample var = 20/3 for both -> s_pooled = sqrt(20/3)
    expected = 2.0 / math.sqrt(20.0 / 3.0)
    assert math.isclose(cohens_d(a, b), expected, abs_tol=1e-12)
    assert math.isclose(cohens_d(b, a), -expected, abs_tol=1e-12)
    assert cohens_d(a, a) == 0.0


def test_fit_locked_2feat_fusion_zero_eval_leakage() -> None:
    rng = np.random.default_rng(2026)
    cy = np.array([0] * 200 + [1] * 200)
    ca = cy * 1.4 + rng.normal(size=400)
    cb = cy * 1.2 + rng.normal(size=400)

    ey = np.array([0] * 150 + [1] * 150)
    ea = ey * 1.9 + rng.normal(size=300)
    eb = ey * 1.6 + rng.normal(size=300)

    res1 = fit_locked_2feat_fusion(ca, cb, cy, ea, eb, ey, c_reg=1.0, seed=20261206)
    # Flip eval labels: fitted weights, calib thresholds, and eval predictions MUST stay identical!
    res2 = fit_locked_2feat_fusion(ca, cb, cy, ea, eb, 1 - ey, c_reg=1.0, seed=20261206)

    assert res1["eval_auroc"] > 0.90
    assert res1["eval_sauc_1pct"] > 0.30
    assert res1["eval_tpr_1pct"] > 0.30
    np.testing.assert_array_equal(res1["coef"], res2["coef"])
    assert res1["intercept"] == res2["intercept"]
    assert res1["calib_tau_1pct"] == res2["calib_tau_1pct"]
    assert res1["calib_tau_5pct"] == res2["calib_tau_5pct"]
    np.testing.assert_array_equal(res1["eval_logits"], res2["eval_logits"])
    np.testing.assert_array_equal(res1["eval_probs"], res2["eval_probs"])
    assert math.isclose(res1["eval_auroc"] + res2["eval_auroc"], 1.0, abs_tol=1e-12)
