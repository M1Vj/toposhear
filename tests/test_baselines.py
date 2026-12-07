"""Unit tests for src/toposhear/baselines.py (Lane B)."""

from __future__ import annotations

import hashlib
import importlib.util
import math
from pathlib import Path
import sys

import numpy as np
import pytest
from scipy.signal import peak_prominences
from scipy.special import log_softmax

_SRC_DIR = str(Path(__file__).resolve().parents[1] / "src")
if importlib.util.find_spec("toposhear") is None and _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

from toposhear.baselines import (  # noqa: E402
    DIVEYE_FEATURE_NAMES,
    EASE_GENERATE_KWARGS,
    SHORT_PHD_PREFIX_SHA256,
    SHORT_PHD_PREFIX_TEXT,
    SHORT_PHD_ROUNDS,
    assemble_cpd_k1_sequence_logprobs,
    build_cpd_k1_unique_inputs,
    compute_binoculars_from_logits,
    compute_binoculars_score,
    compute_cpd_k1_score,
    compute_diveye_9_features,
    compute_fast_detectgpt_from_logits,
    compute_fast_detectgpt_score,
    compute_lapd_from_logits,
    compute_lapd_score,
    compute_ppr,
    compute_relppr,
    compute_token_entropy_from_logits,
    ease_shape_logits_np,
    estimate_phd_from_embeddings,
    group_targets_by_prev_token,
    make_torch_ease_logits_processor,
    prepend_short_phd_prefix,
    sparse_gather_cpd_k1_batch,
)


# ---------------------------------------------------------------------------
# EASE (arXiv:2610.09976v2)
# ---------------------------------------------------------------------------


def test_ease_top_k_mask_and_exact_formula() -> None:
    rng = np.random.default_rng(20261206)
    logits = rng.normal(loc=0.0, scale=2.5, size=100)
    prev_token = 42
    step_t = 7

    shaped, gamma_t, adapt_temp = ease_shape_logits_np(
        logits,
        prev_token_id=prev_token,
        step_t=step_t,
        top_k=20,
        temperature=1.0,
        delta=2.0,
        beta=0.5,
        w1=137.0,
        w2=19.0,
    )

    assert shaped.shape == logits.shape
    assert 0.0 <= gamma_t <= 1.0
    assert math.isclose(adapt_temp, 1.0 + 0.5 * gamma_t, rel_tol=0.0, abs_tol=1e-12)

    finite_mask = np.isfinite(shaped)
    assert int(np.sum(finite_mask)) == 20
    assert np.all(shaped[~finite_mask] == -np.inf)

    # Independent manual check on exact top-20 indices.
    top_idx = np.argsort(-logits, kind="stable")[:20]
    assert set(np.flatnonzero(finite_mask).tolist()) == set(top_idx.tolist())

    top_vals = logits[top_idx]
    probs = np.exp(top_vals - np.max(top_vals))
    probs /= np.sum(probs)
    entropy = float(-np.sum(probs * np.log(probs)))
    expected_gamma = float(np.clip(1.0 - entropy / math.log(20.0), 0.0, 1.0))
    expected_temp = 1.0 + 0.5 * expected_gamma
    expected_phase = 137.0 * prev_token + 19.0 * top_idx.astype(np.float64) + step_t
    expected_top = (top_vals + 2.0 * expected_gamma * np.sin(expected_phase)) / expected_temp

    assert math.isclose(gamma_t, expected_gamma, rel_tol=0.0, abs_tol=1e-12)
    assert math.isclose(adapt_temp, expected_temp, rel_tol=0.0, abs_tol=1e-12)
    np.testing.assert_allclose(shaped[top_idx], expected_top, rtol=0.0, atol=1e-12)


def test_ease_uniform_top_k_yields_zero_gamma_and_no_perturbation() -> None:
    logits = np.full(50, -10.0)
    logits[:20] = 3.5

    shaped, gamma_t, adapt_temp = ease_shape_logits_np(
        logits, prev_token_id=11, step_t=3, top_k=20, temperature=1.2, delta=2.0, beta=0.5
    )

    assert math.isclose(gamma_t, 0.0, abs_tol=1e-12)
    assert math.isclose(adapt_temp, 1.2, abs_tol=1e-12)
    np.testing.assert_allclose(shaped[:20], 3.5 / 1.2, rtol=0.0, atol=1e-12)
    assert np.all(shaped[20:] == -np.inf)


def test_ease_peaked_distribution_drives_gamma_to_one() -> None:
    logits = np.zeros(40)
    logits[5] = 100.0

    shaped, gamma_t, adapt_temp = ease_shape_logits_np(
        logits, prev_token_id=9, step_t=2, top_k=20, temperature=1.0, delta=2.0, beta=0.5
    )

    assert math.isclose(gamma_t, 1.0, abs_tol=1e-12)
    assert math.isclose(adapt_temp, 1.5, abs_tol=1e-12)
    expected_5 = (100.0 + 2.0 * math.sin(137.0 * 9 + 19.0 * 5 + 2)) / 1.5
    assert math.isclose(shaped[5], expected_5, rel_tol=0.0, abs_tol=1e-12)


def test_ease_deterministic_and_sensitive_to_prev_and_step() -> None:
    rng = np.random.default_rng(7)
    logits = rng.normal(size=64)
    out1, g1, t1 = ease_shape_logits_np(logits, prev_token_id=5, step_t=1)
    out2, g2, t2 = ease_shape_logits_np(logits, prev_token_id=5, step_t=1)
    out_prev, _, _ = ease_shape_logits_np(logits, prev_token_id=6, step_t=1)
    out_step, _, _ = ease_shape_logits_np(logits, prev_token_id=5, step_t=2)

    np.testing.assert_array_equal(out1, out2)
    assert (g1, t1) == (g2, t2)
    finite = np.isfinite(out1)
    assert not np.allclose(out1[finite], out_prev[finite])
    assert not np.allclose(out1[finite], out_step[finite])


def test_ease_generate_kwargs_enforce_double_temperature_guard() -> None:
    assert EASE_GENERATE_KWARGS == {
        "do_sample": True,
        "temperature": 1.0,
        "top_k": 0,
        "top_p": 1.0,
        "min_new_tokens": 200,
        "max_new_tokens": 320,
    }


def test_ease_validation_and_lazy_torch_factory() -> None:
    logits = np.arange(30, dtype=np.float64)
    with pytest.raises(ValueError, match="top_k"):
        ease_shape_logits_np(logits, prev_token_id=1, step_t=0, top_k=1)
    with pytest.raises(ValueError, match="temperature"):
        ease_shape_logits_np(logits, prev_token_id=1, step_t=0, temperature=0.0)
    with pytest.raises(ValueError, match="NaN"):
        bad = logits.copy()
        bad[0] = np.nan
        ease_shape_logits_np(bad, prev_token_id=1, step_t=0)
    with pytest.raises(ValueError, match="top_k"):
        make_torch_ease_logits_processor(top_k=1)

    if importlib.util.find_spec("torch") is None:
        with pytest.raises(ImportError):
            make_torch_ease_logits_processor()
    else:
        import torch

        proc = make_torch_ease_logits_processor(prompt_length=3)
        input_ids = torch.tensor([[10, 20, 42]], dtype=torch.long)
        scores = torch.tensor(logits[None, :], dtype=torch.float64)
        torch_out = proc(input_ids, scores)[0].numpy()
        np_out, _, _ = ease_shape_logits_np(logits, prev_token_id=42, step_t=0)
        np.testing.assert_allclose(torch_out, np_out, rtol=0.0, atol=1e-12)


# ---------------------------------------------------------------------------
# CPD (k=1) (arXiv:2611.32778v1)
# ---------------------------------------------------------------------------


def test_cpd_k1_unique_inputs_shape_zero_bos_and_target_alignment() -> None:
    seqs = [
        [101, 202, 303, 202, 404],
        [303, 505],
        [999],  # len < 2 yields zero pairs
        [],
    ]
    unique_inputs, observed_pairs = build_cpd_k1_unique_inputs(seqs)

    assert unique_inputs.ndim == 2
    assert unique_inputs.shape == (3, 1)
    assert unique_inputs.dtype == np.int64
    assert unique_inputs[:, 0].tolist() == [101, 202, 303]
    # Zero BOS injected and final-only tokens (404, 505, 999) are not in unique_inputs.
    assert 0 not in unique_inputs[:, 0].tolist()
    assert 404 not in unique_inputs[:, 0].tolist()
    assert observed_pairs == [
        (101, 202),
        (202, 303),
        (303, 202),
        (202, 404),
        (303, 505),
    ]

    empty_inputs, empty_pairs = build_cpd_k1_unique_inputs([[7], []])
    assert empty_inputs.shape == (0, 1)
    assert empty_pairs == []


def test_cpd_k1_sparse_gather_and_sequence_assembly() -> None:
    vocab_size = 16
    seqs = [[2, 5, 8, 5, 11], [8, 3, 2]]
    unique_inputs, observed_pairs = build_cpd_k1_unique_inputs(seqs)
    targets_by_prev = group_targets_by_prev_token(observed_pairs)

    rng = np.random.default_rng(123)
    raw_logits = rng.normal(size=(unique_inputs.shape[0], vocab_size))
    dense_logprobs = log_softmax(raw_logits, axis=-1)

    # Split into two mini-batches to verify batch-wise sparse gather.
    mid = 2
    gathered: dict[tuple[int, int], float] = {}
    gathered.update(
        sparse_gather_cpd_k1_batch(unique_inputs[:mid, 0], raw_logits[:mid], targets_by_prev)
    )
    gathered.update(
        sparse_gather_cpd_k1_batch(unique_inputs[mid:, 0], raw_logits[mid:], targets_by_prev)
    )

    assert set(gathered.keys()) == set(observed_pairs)
    prev_to_row = {int(tok): i for i, tok in enumerate(unique_inputs[:, 0])}
    for prev_tok, tgt_tok in observed_pairs:
        assert math.isclose(
            gathered[(prev_tok, tgt_tok)],
            float(dense_logprobs[prev_to_row[prev_tok], tgt_tok]),
            rel_tol=0.0,
            abs_tol=1e-12,
        )

    seq0_k1 = assemble_cpd_k1_sequence_logprobs(seqs[0], gathered)
    assert seq0_k1.shape == (len(seqs[0]) - 1,)
    expected_seq0 = np.array(
        [
            dense_logprobs[prev_to_row[2], 5],
            dense_logprobs[prev_to_row[5], 8],
            dense_logprobs[prev_to_row[8], 5],
            dense_logprobs[prev_to_row[5], 11],
        ]
    )
    np.testing.assert_allclose(seq0_k1, expected_seq0, rtol=0.0, atol=1e-12)


def test_cpd_k1_score_exact_and_normalized() -> None:
    full_lp = np.array([-0.5, -0.4, -0.3, -0.2])
    k1_lp = np.array([-2.0, -1.6, -1.1, -0.8])
    diff = full_lp - k1_lp

    raw = compute_cpd_k1_score(full_lp, k1_lp)
    normed = compute_cpd_k1_score(full_lp, k1_lp, normalize=True, eps=1e-8)

    assert math.isclose(raw, float(np.mean(diff)), rel_tol=0.0, abs_tol=1e-12)
    assert math.isclose(
        normed, float(np.mean(diff) / (np.std(diff) + 1e-8)), rel_tol=0.0, abs_tol=1e-12
    )
    with pytest.raises(ValueError, match="equal length"):
        compute_cpd_k1_score(full_lp[:3], k1_lp)


# ---------------------------------------------------------------------------
# LAPD (arXiv:2604.16923v2)
# ---------------------------------------------------------------------------


def test_lapd_from_logits_exact_kl_and_variance() -> None:
    rng = np.random.default_rng(42)
    logits_base = rng.normal(size=(8, 12))
    logits_inst = logits_base + rng.normal(scale=0.7, size=(8, 12))
    targets = rng.integers(0, 12, size=8)

    res_inst = compute_lapd_from_logits(logits_base, logits_inst, targets, sampling_dist="instruct")
    res_base = compute_lapd_from_logits(logits_base, logits_inst, targets, sampling_dist="base")

    # Under q = p_inst, E[log(p_inst/p_base)] = sum_t KL(p_inst || p_base) >= 0.
    assert res_inst["mu_discrepancy"] > 0.0
    # Under q = p_base, E[log(p_inst/p_base)] = -sum_t KL(p_base || p_inst) <= 0.
    assert res_base["mu_discrepancy"] < 0.0
    assert res_inst["sigma_discrepancy"] > 0.0
    assert math.isclose(res_inst["lapd_raw"], res_base["lapd_raw"], abs_tol=1e-12)

    # Exact manual check.
    lpb = log_softmax(logits_base, axis=-1)
    lpi = log_softmax(logits_inst, axis=-1)
    d = lpi - lpb
    p_i = np.exp(lpi)
    mu_t = np.sum(p_i * d, axis=-1)
    var_t = np.sum(p_i * (d - mu_t[:, None]) ** 2, axis=-1)
    obs = d[np.arange(8), targets]
    expected_std = (np.sum(obs) - np.sum(mu_t)) / (math.sqrt(float(np.sum(var_t))) + 1e-8)
    assert math.isclose(res_inst["lapd_std"], float(expected_std), abs_tol=1e-12)


def test_lapd_identical_models_give_zero_score() -> None:
    rng = np.random.default_rng(1)
    logits = rng.normal(size=(6, 10))
    targets = np.array([0, 1, 2, 3, 4, 5])
    res = compute_lapd_from_logits(logits, logits, targets)
    assert math.isclose(res["lapd_raw"], 0.0, abs_tol=1e-15)
    assert math.isclose(res["mu_discrepancy"], 0.0, abs_tol=1e-15)
    assert math.isclose(res["sigma_discrepancy"], 0.0, abs_tol=1e-15)
    assert math.isclose(res["lapd_std"], 0.0, abs_tol=1e-15)


def test_lapd_score_token_modes_match_logits_helper() -> None:
    rng = np.random.default_rng(99)
    lb = rng.normal(size=(5, 7))
    li = rng.normal(size=(5, 7))
    targets = np.array([0, 3, 6, 2, 1])

    ref = compute_lapd_from_logits(lb, li, targets, sampling_dist="instruct")
    lpb = log_softmax(lb, axis=-1)
    lpi = log_softmax(li, axis=-1)
    obs_base = lpb[np.arange(5), targets]
    obs_inst = lpi[np.arange(5), targets]
    pb = np.exp(lpb)
    pi = np.exp(lpi)

    # Mode 1: 2D probability matrices
    res_2d = compute_lapd_score(obs_base, obs_inst, pb, pi)
    assert math.isclose(res_2d["lapd_raw"], ref["lapd_raw"], abs_tol=1e-12)
    assert res_2d["lapd_std"] is not None
    assert math.isclose(res_2d["lapd_std"], ref["lapd_std"], abs_tol=1e-12)

    # Mode 2: 1D precomputed (expected_diff, var_diff)
    d = lpi - lpb
    mu_t = np.sum(pi * d, axis=-1)
    var_t = np.sum(pi * (d - mu_t[:, None]) ** 2, axis=-1)
    res_1d = compute_lapd_score(obs_base, obs_inst, expected_diff=mu_t, var_diff=var_t)
    assert res_1d["lapd_std"] is not None
    assert math.isclose(res_1d["lapd_std"], ref["lapd_std"], abs_tol=1e-12)

    # Mode 3: logprobs only
    res_raw = compute_lapd_score(obs_base, obs_inst)
    assert math.isclose(res_raw["lapd_raw"], ref["lapd_raw"], abs_tol=1e-12)
    assert res_raw["lapd_std"] is None


def test_lapd_score_rejects_negative_variance() -> None:
    with pytest.raises(ValueError, match="non-negative"):
        compute_lapd_score(
            np.array([-1.0, -2.0]),
            np.array([-0.5, -1.5]),
            expected_diff=np.array([0.1, 0.2]),
            var_diff=np.array([0.5, -0.1]),
        )


# ---------------------------------------------------------------------------
# RelPPR (arXiv:2610.33767v3)
# ---------------------------------------------------------------------------


def test_ppr_hand_checked_and_matches_scipy_prominences() -> None:
    # Hand-checked: peaks at t=1 (h=5.0, Prom=4.0) and t=3 (h=4.0, Prom=2.0), L=5 -> 6/5 = 1.2
    h = np.array([1.0, 5.0, 2.0, 4.0, 1.0])
    assert math.isclose(compute_ppr(h), 1.2, rel_tol=0.0, abs_tol=1e-12)

    # Cross-check against scipy.signal.peak_prominences on random continuous sequence.
    rng = np.random.default_rng(2026)
    seq = rng.uniform(0.1, 5.0, size=60)
    peaks = [t for t in range(1, seq.size - 1) if seq[t] > seq[t - 1] and seq[t] > seq[t + 1]]
    scipy_proms, _, _ = peak_prominences(seq, peaks)
    expected_ppr = float(np.sum(scipy_proms) / seq.size)
    assert math.isclose(compute_ppr(seq), expected_ppr, rel_tol=0.0, abs_tol=1e-12)


def test_ppr_boundary_monotonic_short_and_plateau_edge_cases() -> None:
    assert compute_ppr(np.array([1.0, 2.0])) == 0.0
    assert compute_ppr(np.array([1.0, 2.0, 3.0, 4.0])) == 0.0
    assert compute_ppr(np.array([10.0, 2.0, 1.0, 9.0])) == 0.0  # boundary maxima excluded
    assert compute_ppr(np.array([1.0, 4.0, 4.0, 1.0])) == 0.0  # flat plateau not strict peak


def test_relppr_exact_keys_and_zero_inst_peak_safety() -> None:
    h_base = np.array([1.0, 5.0, 2.0, 4.0, 1.0])  # mean=2.6, PPR=1.2
    h_inst = np.array([1.0, 3.0, 2.0, 2.5, 1.0])  # mean=1.9, peaks at t=1 (Prom=2.0), t=3 (Prom=0.5) -> PPR=0.5
    out = compute_relppr(h_base, h_inst, eps=1e-8)

    exp_norm_b = 1.2 / (2.6 + 1e-8)
    exp_norm_i = 0.5 / (1.9 + 1e-8)
    assert math.isclose(out["ppr_base"], 1.2, abs_tol=1e-12)
    assert math.isclose(out["ppr_inst"], 0.5, abs_tol=1e-12)
    assert math.isclose(out["norm_ppr_base"], exp_norm_b, abs_tol=1e-12)
    assert math.isclose(out["norm_ppr_inst"], exp_norm_i, abs_tol=1e-12)
    assert math.isclose(out["rel_ppr"], exp_norm_b / (exp_norm_i + 1e-8), abs_tol=1e-10)
    assert math.isclose(out["rel_ppr_diff"], exp_norm_b - exp_norm_i, abs_tol=1e-12)

    # Monotonic instruct entropy (zero peaks) stays finite.
    out_flat = compute_relppr(h_base, np.array([1.0, 2.0, 3.0, 4.0, 5.0]))
    assert all(math.isfinite(v) for v in out_flat.values())


def test_token_entropy_from_logits_bounds() -> None:
    logits = np.array([[0.0, 0.0, 0.0, 0.0], [50.0, 0.0, 0.0, 0.0]])
    ent = compute_token_entropy_from_logits(logits)
    assert math.isclose(ent[0], math.log(4.0), abs_tol=1e-12)
    assert math.isclose(ent[1], 0.0, abs_tol=1e-12)


# ---------------------------------------------------------------------------
# Binoculars & Fast-DetectGPT
# ---------------------------------------------------------------------------


def test_binoculars_polarity_higher_means_ai_and_logits_parity() -> None:
    # AI-like text has lower observer NLL relative to cross-entropy -> less negative -> higher ai_score.
    ai_score = compute_binoculars_score(np.array([0.8, 0.9, 1.0]), np.array([1.5, 1.6, 1.7]))
    human_score = compute_binoculars_score(np.array([2.5, 2.8, 3.0]), np.array([1.5, 1.6, 1.7]))
    assert ai_score > human_score
    assert ai_score < 0.0 and human_score < 0.0

    rng = np.random.default_rng(55)
    lo = rng.normal(size=(10, 15))
    lp = rng.normal(size=(10, 15))
    targets = rng.integers(0, 15, size=10)
    res = compute_binoculars_from_logits(lo, lp, targets)
    assert math.isclose(res["ai_score"], -res["bino_ratio"], abs_tol=1e-12)
    assert math.isclose(
        res["ai_score"],
        compute_binoculars_score(res["observer_nll"], res["cross_entropy"]),
        abs_tol=1e-12,
    )


def test_fast_detectgpt_curvature_and_logits_parity() -> None:
    lp = np.array([-0.2, -0.3, -0.1, -0.25])
    mu = np.array([-1.5, -1.4, -1.6, -1.3])
    var = np.array([0.4, 0.5, 0.3, 0.8])
    score = compute_fast_detectgpt_score(lp, mu, var, eps=1e-8)
    expected = float(np.sum(lp - mu) / (math.sqrt(float(np.sum(var))) + 1e-8))
    assert math.isclose(score, expected, abs_tol=1e-12)
    assert score > 0.0

    rng = np.random.default_rng(77)
    logits = rng.normal(scale=2.0, size=(12, 20))
    argmax_targets = np.argmax(logits, axis=-1)
    argmin_targets = np.argmin(logits, axis=-1)
    hi = compute_fast_detectgpt_from_logits(logits, argmax_targets)
    lo = compute_fast_detectgpt_from_logits(logits, argmin_targets)
    assert hi["score"] > 0.0
    assert lo["score"] < 0.0


# ---------------------------------------------------------------------------
# DivEye (arXiv:2509.18880v3)
# ---------------------------------------------------------------------------


def test_diveye_9_features_exact_keys_and_finite() -> None:
    s = np.array([1.0, 2.5, 0.5, 3.0, 1.5, 4.0])
    feats = compute_diveye_9_features(s)
    assert tuple(feats.keys()) == DIVEYE_FEATURE_NAMES
    assert len(feats) == 9
    assert all(math.isfinite(v) for v in feats.values())
    assert math.isclose(feats["diveye_f1"], float(np.mean(s)), abs_tol=1e-12)
    assert math.isclose(feats["diveye_f2"], float(np.var(s, ddof=0)), abs_tol=1e-12)
    d1 = np.diff(s)
    d2 = np.diff(s, n=2)
    assert math.isclose(feats["diveye_f5"], float(np.mean(d1)), abs_tol=1e-12)
    assert math.isclose(feats["diveye_f6"], float(np.var(d1, ddof=0)), abs_tol=1e-12)
    assert math.isclose(feats["diveye_f7"], float(np.mean(np.abs(d1))), abs_tol=1e-12)
    assert math.isclose(feats["diveye_f8"], float(np.mean(np.abs(d2))), abs_tol=1e-12)
    assert feats["diveye_f9"] > 0.0


def test_diveye_constant_and_minimum_length_handling() -> None:
    const_feats = compute_diveye_9_features(np.array([2.5, 2.5, 2.5, 2.5]))
    assert math.isclose(const_feats["diveye_f1"], 2.5, abs_tol=1e-12)
    for key in DIVEYE_FEATURE_NAMES[1:]:
        assert const_feats[key] == 0.0

    with pytest.raises(ValueError, match="length >= 4"):
        compute_diveye_9_features(np.array([1.0, 2.0, 3.0]))


# ---------------------------------------------------------------------------
# PHD (arXiv:2306.04723v2) & Short-PHD (arXiv:2504.02873v1)
# ---------------------------------------------------------------------------


def test_phd_separates_synthetic_low_vs_high_dimensional_manifolds() -> None:
    rng = np.random.default_rng(20261206)
    n_pts = 200
    ambient = 32

    # 2D manifold embedded via random orthonormal frame in R^32.
    q_mat, _ = np.linalg.qr(rng.normal(size=(ambient, ambient)))
    coords_2d = rng.uniform(-1.0, 1.0, size=(n_pts, 2))
    x_low = coords_2d @ q_mat[:2, :]

    # 12D isotropic manifold embedded in R^32.
    coords_12d = rng.normal(size=(n_pts, 12))
    x_high = coords_12d @ q_mat[:12, :]

    phd_low = estimate_phd_from_embeddings(x_low, min_points=20, point_jump=10, n_reruns=5, seed=20261206)
    phd_low_repeat = estimate_phd_from_embeddings(x_low, min_points=20, point_jump=10, n_reruns=5, seed=20261206)
    phd_high = estimate_phd_from_embeddings(x_high, min_points=20, point_jump=10, n_reruns=5, seed=20261206)

    assert phd_low == phd_low_repeat
    assert 1.3 < phd_low < 3.0
    assert phd_high > 6.5
    assert phd_high > 2.5 * phd_low


def test_phd_degenerate_safe_fallbacks() -> None:
    # Collapsed identical points -> 0.0
    collapsed = np.ones((24, 8), dtype=np.float64)
    assert estimate_phd_from_embeddings(collapsed) == 0.0

    # Too few points (< 4) -> 0.0
    tiny = np.array([[0.0, 1.0], [1.0, 0.0], [2.0, 2.0]])
    assert estimate_phd_from_embeddings(tiny) == 0.0


def test_short_phd_constants_and_prefix_sha256() -> None:
    assert SHORT_PHD_ROUNDS == 12
    assert len(SHORT_PHD_PREFIX_TEXT.split()) >= 80
    expected_sha = hashlib.sha256(SHORT_PHD_PREFIX_TEXT.encode("utf-8")).hexdigest()
    assert SHORT_PHD_PREFIX_SHA256 == expected_sha
    joined = prepend_short_phd_prefix("Short sample essay.")
    assert joined.startswith(SHORT_PHD_PREFIX_TEXT)
    assert joined.endswith("Short sample essay.")
