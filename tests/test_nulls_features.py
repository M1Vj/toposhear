"""Unit tests for coupled Null-A, adaptive Null-B, Single-Subword-Only, Walsh-Hadamard, and 48/45 schemas."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from toposhear import config, features, nulls


def _make_synthetic_pools(
    rng: np.random.Generator,
    n_c_total: int,
    n_f_total: int,
    c_fert_probs: tuple[float, float, float, float],
    f_fert_probs: tuple[float, float, float, float] = (0.95, 0.04, 0.01, 0.0),
) -> tuple[list[int], list[int], dict[int, int], dict[int, float]]:
    # Pool sizes after removing 16 observer words per POS.
    n_ic = n_c_total - 16
    n_if = n_f_total - 16
    i_c = [2 * k for k in range(n_ic)]
    i_f = [2 * k + 1 for k in range(n_if)]
    fert: dict[int, int] = {}
    surp: dict[int, float] = {}
    c_ferts = rng.choice([1, 2, 3, 4], size=n_ic, p=c_fert_probs)
    f_ferts = rng.choice([1, 2, 3, 4], size=n_if, p=f_fert_probs)
    for idx, f in zip(i_c, c_ferts):
        fert[idx] = int(f)
        surp[idx] = float(rng.uniform(0.5, 12.0))
    for idx, f in zip(i_f, f_ferts):
        fert[idx] = int(f)
        surp[idx] = float(rng.uniform(0.1, 4.0))
    return i_c, i_f, fert, surp


def test_pick_subword_budget_exact_avoids_preferred_and_hits_tol0() -> None:
    pool = list(range(20))
    fert = {i: (2 if i % 3 == 0 else 1) for i in pool}
    avoid = set(range(10))
    chosen = nulls.pick_subword_budget_exact(
        pool, fert, target_sub=10, doc_id="d1", salt="s1", tol=0, preferred_avoid=avoid
    )
    assert sum(fert[i] for i in chosen) == 10
    assert set(chosen).isdisjoint(avoid)

    # Determinism across input orderings.
    chosen2 = nulls.pick_subword_budget_exact(
        list(reversed(pool)), fert, target_sub=10, doc_id="d1", salt="s1", tol=0, preferred_avoid=avoid
    )
    assert chosen == chosen2


@pytest.mark.parametrize(
    "regime_name,c_range,f_range,c_probs,expect_disjoint",
    [
        ("std_bpe_wide", (28, 120), (28, 120), (0.55, 0.30, 0.12, 0.03), False),
        ("std_bpe_floor28", (28, 28), (28, 28), (0.55, 0.30, 0.12, 0.03), False),
        ("disjoint_ge32", (32, 90), (32, 90), (0.55, 0.30, 0.12, 0.03), True),
        ("disjoint_ge31_boundary", (31, 90), (31, 90), (0.55, 0.30, 0.12, 0.03), False),
        ("sci_abstracts_wide", (28, 120), (28, 120), (0.35, 0.35, 0.20, 0.10), False),
        ("sci_abstracts_floor28", (28, 28), (28, 28), (0.35, 0.35, 0.20, 0.10), False),
    ],
)
def test_coupled_null_a_exact_10_across_all_bpe_and_sci_regimes(
    regime_name: str,
    c_range: tuple[int, int],
    f_range: tuple[int, int],
    c_probs: tuple[float, float, float, float],
    expect_disjoint: bool,
) -> None:
    rng = np.random.default_rng(20261206)
    exact_10_hits = 0
    total_draws = 0
    strict_disjoint_docs = 0
    n_trials = 150

    for t in range(n_trials):
        n_c = int(rng.integers(c_range[0], c_range[1] + 1))
        n_f = int(rng.integers(f_range[0], f_range[1] + 1))
        i_c, i_f, fert, _ = _make_synthetic_pools(rng, n_c, n_f, c_probs)
        out = nulls.draw_interventions_and_null_a(
            f"{regime_name}_{t}", i_c, i_f, fert, budget=10, repeats=6
        )

        assert 9 <= out["m_sub_C"] <= 11
        assert 9 <= out["m_sub_F"] <= 11
        assert len(out["null_a"]) == 6
        assert 0.0 <= out["ov_C"] <= 1.0
        assert 0.0 <= out["ov_F"] <= 1.0
        assert 0.0 <= out["jacc_union"] <= 1.0
        assert 0.0 <= out["inter_draw_jacc"] <= 1.0
        assert out["strict_disjoint_ov0"] == (out["ov_C"] == 0.0 and out["ov_F"] == 0.0)

        for sub in out["null_a_subs"]:
            total_draws += 1
            if sub == 10:
                exact_10_hits += 1
        if out["strict_disjoint_ov0"]:
            strict_disjoint_docs += 1

    # 100.00% exact-10 across all regimes!
    assert exact_10_hits == total_draws
    if expect_disjoint:
        assert strict_disjoint_docs == n_trials
    if regime_name == "disjoint_ge31_boundary":
        # At >= 31, almost all docs (>= 95%) achieve strict ov_C == ov_F == 0.
        assert strict_disjoint_docs >= int(0.95 * n_trials)


def test_adaptive_null_b_crash_free_and_surprisal_ordering() -> None:
    rng = np.random.default_rng(4242)
    full_budget_ge38 = 0
    count_ge38 = 0
    for t in range(250):
        n_c = int(rng.integers(28, 70))
        i_c, _, fert, surp = _make_synthetic_pools(rng, n_c, 32, (0.55, 0.30, 0.12, 0.03))
        res = nulls.draw_adaptive_null_b(f"nb_{t}", i_c, fert, surp, budget=10)

        hi = res["M_C_hi"]
        lo = res["M_C_lo"]
        assert set(hi).isdisjoint(lo)
        assert res["null_b_m"] <= 10
        assert abs(res["m_sub_hi"] - res["null_b_m"]) <= 2
        assert abs(res["m_sub_lo"] - res["null_b_m"]) <= 2
        assert min(surp[w] for w in hi) >= max(surp[w] for w in lo)
        if n_c >= 38:
            count_ge38 += 1
            if res["full_budget"]:
                full_budget_ge38 += 1

    assert count_ge38 > 0
    assert full_budget_ge38 == count_ge38


def test_single_subword_only_thresholds_and_fallback() -> None:
    fert_all1 = {i: 1 for i in range(60)}
    # >= 10 each -> m = 10 (5C + 5F).
    res10 = nulls.draw_single_subword_only("d10", list(range(0, 15)), list(range(20, 35)), fert_all1)
    assert res10 is not None
    assert res10["budget"] == 10
    assert res10["m_sub_C"] == 10 and res10["m_sub_F"] == 10
    assert all(len(c) == 5 and len(f) == 5 for c, f in zip(res10["null_a_c"], res10["null_a_f"]))
    assert res10["strict_disjoint_ov0"] is True

    # 8..9 each -> m = 8 (4C + 4F) fallback.
    res8 = nulls.draw_single_subword_only("d8", list(range(0, 9)), list(range(20, 28)), fert_all1)
    assert res8 is not None
    assert res8["budget"] == 8
    assert res8["m_sub_C"] == 8 and res8["m_sub_F"] == 8
    assert all(len(c) == 4 and len(f) == 4 for c, f in zip(res8["null_a_c"], res8["null_a_f"]))

    # < 8 in either pool -> None.
    assert nulls.draw_single_subword_only("d7", list(range(0, 7)), list(range(20, 35)), fert_all1) is None


def test_random_pos_bipartition_preserves_counts_and_disjointness() -> None:
    c_idx = [0, 2, 5, 7, 9, 12]
    f_idx = [1, 3, 4, 6, 8]
    pc, pf = nulls.draw_random_pos_bipartition("doc_rp", c_idx, f_idx)
    assert len(pc) == len(c_idx)
    assert len(pf) == len(f_idx)
    assert set(pc).isdisjoint(pf)
    assert set(pc) | set(pf) == set(c_idx) | set(f_idx)
    assert (pc, pf) == nulls.draw_random_pos_bipartition("doc_rp", c_idx, f_idx)


def test_walsh_hadamard_2x2_orthogonality_and_determinant() -> None:
    basis = np.eye(4, dtype=np.float64)
    W = np.zeros((4, 4), dtype=np.float64)
    for col in range(4):
        out = features.walsh_hadamard_2x2(*basis[col])
        W[:, col] = [out["w1"], out["w2"], out["w3"], out["w4"]]

    gram = W @ W.T
    off_diag = gram - np.diag(np.diag(gram))
    assert np.max(np.abs(off_diag)) == 0.0
    assert np.linalg.det(W) == pytest.approx(-0.5, abs=1e-15)

    sample = features.walsh_hadamard_2x2(1.2, -0.4, 0.9, 0.3)
    assert sample["sigma_cross"] == pytest.approx(0.9 - (-0.4), abs=1e-15)
    assert sample["sigma_cross"] == pytest.approx(sample["w3"] - sample["w2"], abs=1e-15)
    assert sample["gamma_couple"] == pytest.approx(-sample["w4"], abs=1e-15)


def test_schema_48_and_45_full_rank_design_matrix() -> None:
    rng = np.random.default_rng(20261206)
    rows_48 = []
    rows_45 = []
    for _ in range(120):
        layer_metrics = {}
        for depth in config.CANONICAL_DEPTH_KEYS:
            layer_metrics[depth] = {
                "nts": {k: float(rng.normal()) for k in ("CC", "CF", "FC", "FF")},
                "srtd": {k: float(rng.normal()) for k in ("CC", "CF", "FC", "FF")},
                "lam0": {k: float(rng.normal()) for k in ("CC", "CF", "FC", "FF")},
                "eta0": {
                    "UC": {"mc": float(rng.uniform(0, 1)), "mf": float(rng.uniform(0, 1))},
                    "UF": {"mc": float(rng.uniform(0, 1)), "mf": float(rng.uniform(0, 1))},
                    "U": {"mc": float(rng.uniform(0, 1)), "mf": float(rng.uniform(0, 1))},
                },
                "lam1": {"mc": float(rng.normal()), "mf": float(rng.normal())},
            }
        r48 = features.extract_document_toposhear_row(
            layer_metrics, include_h1=True, include_diagnostics=False
        )
        r45 = features.extract_document_toposhear_row(
            layer_metrics, include_h1=False, include_diagnostics=False
        )
        assert tuple(r48.keys()) == config.SCHEMA_48_COLUMNS
        assert tuple(r45.keys()) == config.SCHEMA_45_COLUMNS
        rows_48.append([r48[c] for c in config.SCHEMA_48_COLUMNS])
        rows_45.append([r45[c] for c in config.SCHEMA_45_COLUMNS])

    X48 = np.asarray(rows_48, dtype=np.float64)
    X45 = np.asarray(rows_45, dtype=np.float64)
    assert X48.shape == (120, 48)
    assert X45.shape == (120, 45)
    assert np.linalg.matrix_rank(X48) == 48
    assert np.linalg.matrix_rank(X45) == 45
    assert np.linalg.matrix_rank(X48[:, :36]) == 36


def test_end_to_end_clouds_noop_yields_exact_zero_and_perturbed_yields_finite_48() -> None:
    rng = np.random.default_rng(31415)
    uc = rng.normal(size=(16, 12))
    uf = rng.normal(size=(16, 12))
    u = np.vstack([uc, uf])
    base = {"UC": uc, "UF": uf, "U": u}
    nulls_noop = {"UC": [uc] * 6, "UF": [uf] * 6, "U": [u] * 6}

    # No-op intervention (M = empty) -> exact 0 across all 48 features!
    lm_noop = features.compute_layer_metrics_from_clouds(base, base, base, nulls_noop, include_h1=True)
    row_noop = features.extract_document_toposhear_row(
        {"l35": lm_noop, "l70": lm_noop, "l90": lm_noop}, include_h1=True, include_diagnostics=True
    )
    assert all(abs(row_noop[c]) <= 1e-12 for c in config.SCHEMA_48_COLUMNS)

    # Perturbed clouds -> all 48 + 18 diagnostic features finite!
    mc = {"UC": uc + rng.normal(scale=0.3, size=uc.shape), "UF": uf + rng.normal(scale=0.2, size=uf.shape), "U": u + rng.normal(scale=0.25, size=u.shape)}
    mf = {"UC": uc + rng.normal(scale=0.4, size=uc.shape), "UF": uf + rng.normal(scale=0.3, size=uf.shape), "U": u + rng.normal(scale=0.35, size=u.shape)}
    null_p = {
        k: [base[k] + rng.normal(scale=0.25, size=base[k].shape) for _ in range(6)]
        for k in ("UC", "UF", "U")
    }
    lm_p = features.compute_layer_metrics_from_clouds(base, mc, mf, null_p, include_h1=True)
    row_p = features.extract_document_toposhear_row(
        {"l35": lm_p, "l70": lm_p, "l90": lm_p}, include_h1=True, include_diagnostics=True
    )
    assert all(math.isfinite(v) for v in row_p.values())
    assert set(config.SCHEMA_48_COLUMNS).issubset(row_p.keys())
    assert set(config.DIAGNOSTIC_18_COLUMNS).issubset(row_p.keys())


def test_compute_null_b_18_vector_exact_tau0_per_operator() -> None:
    raw = {
        depth: {
            "nts": {"UC": (0.10, 0.05), "UF": {"hi": 0.08, "lo": 0.08}},
            "srtd": {"UC": (0.30, 0.15), "UF": (0.20, 0.10)},
            "lam0": {"UC": (0.25, 0.05), "UF": (0.10, 0.20)},
        }
        for depth in config.CANONICAL_DEPTH_KEYS
    }
    vec = features.compute_null_b_18_vector(raw)
    assert tuple(vec.keys()) == config.NULL_B_18_COLUMNS
    assert vec["nullb_l35_nts_UC"] == pytest.approx(math.log((0.10 + 0.02) / (0.05 + 0.02)))
    assert vec["nullb_l35_nts_UF"] == pytest.approx(0.0)
    assert vec["nullb_l70_srtd_UC"] == pytest.approx(math.log((0.30 + 0.05) / (0.15 + 0.05)))
    assert vec["nullb_l90_lam0_UF"] == pytest.approx(math.log((0.10 + 0.05) / (0.20 + 0.05)))


def test_toposhear_zs0_and_zs_sign_anti_leakage_and_separation() -> None:
    rng = np.random.default_rng(1234)
    n_calib = 40
    n_dev = 60
    n_eval = 40
    n_total = n_calib + n_dev + n_eval

    # Synthetic labels: calib is all native human (0); dev & eval are half human, half AI.
    y = np.concatenate(
        [
            np.zeros(n_calib, dtype=int),
            np.array([0] * 30 + [1] * 30, dtype=int),
            np.array([0] * 20 + [1] * 20, dtype=int),
        ]
    )
    calib_mask = np.arange(n_total) < n_calib
    dev_mask = (np.arange(n_total) >= n_calib) & (np.arange(n_total) < n_calib + n_dev)
    eval_mask = np.arange(n_total) >= n_calib + n_dev

    data = {col: rng.normal(size=n_total) for col in config.SCHEMA_48_COLUMNS}
    # Inject a-priori ZS-0 signal: AI has lower sigma_cross = w3 - w2 -> higher -sigma_cross!
    for d in config.CANONICAL_DEPTH_KEYS:
        data[f"w3_{d}_nts"] -= 2.5 * y
        data[f"w1_{d}_nts"] += 1.5 * y
    df = pd.DataFrame(data)

    # ZS-0 works directly from SCHEMA_48_COLUMNS without explicit sigma_cross columns.
    zs0 = features.compute_toposhear_zs0(df, calib_mask)
    assert zs0.shape == (n_total,)
    assert float(np.mean(zs0[calib_mask])) == pytest.approx(0.0, abs=1e-12)
    assert float(np.std(zs0[calib_mask], ddof=1)) == pytest.approx(1.0, abs=1e-12)
    assert float(np.mean(zs0[eval_mask & (y == 1)])) > float(np.mean(zs0[eval_mask & (y == 0)])) + 1.5

    # ZS-Sign locks 1-bit signs on dev_fit and separates eval AI vs human.
    fitted = features.fit_toposhear_zs_sign(df, dev_mask, y[dev_mask], calib_mask)
    assert set(fitted["signs"].values()).issubset({-1, 1})
    assert fitted["signs"]["rho_nts"] == 1
    assert fitted["signs"]["sigma_cross"] == -1
    zs_sign = features.compute_toposhear_zs_sign(df, dev_mask, y[dev_mask], calib_mask)
    assert np.allclose(zs_sign, fitted["scores"])
    assert float(np.mean(zs_sign[eval_mask & (y == 1)])) > float(np.mean(zs_sign[eval_mask & (y == 0)]))

    # Overlapping dev_fit and calib fails closed!
    bad_dev = dev_mask.copy()
    bad_dev[0] = True
    with pytest.raises(ValueError, match="disjoint"):
        features.compute_toposhear_zs_sign(df, bad_dev, y, calib_mask)


def test_extract_row_raw_dict_parity_with_precomputed_log_ratios() -> None:
    raw_layer = {
        "nts": {
            "UC": {"mc": 0.12, "mf": 0.04, "null": [0.06, 0.08]},
            "UF": {"mc": 0.03, "mf": 0.15, "null": [0.05, 0.07]},
        },
        "srtd": {
            "UC": {"mc": 0.40, "mf": 0.20, "null": [0.25, 0.35]},
            "UF": {"mc": 0.18, "mf": 0.50, "null": [0.20, 0.30]},
        },
        "lam0": {
            "UC": {"mc": 0.22, "mf": 0.11, "null": [0.14, 0.16]},
            "UF": {"mc": 0.09, "mf": 0.26, "null": [0.12, 0.18]},
        },
        "eta0": {"UC": {"mc": 0.7, "mf": 0.5}, "UF": {"mc": 0.4, "mf": 0.6}, "U": {"mc": 0.65, "mf": 0.55}},
        "lam1": {"mc": 0.08, "mf": 0.02, "null": [0.04, 0.06]},
    }
    row_raw = features.extract_document_toposhear_row(
        {"l35": raw_layer, "l70": raw_layer, "l90": raw_layer}, include_h1=True
    )

    from toposhear.tda import laplace_log_ratio

    pre_layer = {
        op: {
            "CC": laplace_log_ratio(raw_layer[op]["UC"]["mc"], raw_layer[op]["UC"]["null"], config.TAU0_BY_OPERATOR[op]),
            "CF": laplace_log_ratio(raw_layer[op]["UF"]["mc"], raw_layer[op]["UF"]["null"], config.TAU0_BY_OPERATOR[op]),
            "FC": laplace_log_ratio(raw_layer[op]["UC"]["mf"], raw_layer[op]["UC"]["null"], config.TAU0_BY_OPERATOR[op]),
            "FF": laplace_log_ratio(raw_layer[op]["UF"]["mf"], raw_layer[op]["UF"]["null"], config.TAU0_BY_OPERATOR[op]),
        }
        for op in ("nts", "srtd", "lam0")
    }
    pre_layer["eta0"] = {"UC": 0.2, "UF": -0.2, "U": 0.1}
    pre_layer["lam1"] = laplace_log_ratio(0.08, [0.04, 0.06], 0.05) - laplace_log_ratio(
        0.02, [0.04, 0.06], 0.05
    )
    row_pre = features.extract_document_toposhear_row(
        {"l35": pre_layer, "l70": pre_layer, "l90": pre_layer}, include_h1=True
    )
    for col in config.SCHEMA_48_COLUMNS:
        assert row_raw[col] == pytest.approx(row_pre[col], abs=1e-14)


def test_nulls_and_null_b_validation_guards() -> None:
    with pytest.raises(ValueError):
        nulls.pick_subword_budget_exact([0, 1], {0: 1, 1: 1}, target_sub=10, doc_id="d", salt="s", tol=0)
    with pytest.raises(ValueError):
        nulls.draw_interventions_and_null_a("d", [0, 1], [1, 2], {0: 1, 1: 1, 2: 1})
    with pytest.raises(ValueError):
        nulls.draw_adaptive_null_b("d", [0], {0: 1}, {0: 2.0})
    with pytest.raises(ValueError):
        features.compute_null_b_18_vector(
            {
                d: {
                    op: {"UC": (-0.1, 0.1), "UF": (0.1, 0.1)}
                    for op in ("nts", "srtd", "lam0")
                }
                for d in config.CANONICAL_DEPTH_KEYS
            }
        )
