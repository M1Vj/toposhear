"""End-to-end synthetic tests for TOPOSHEAR Stage-5 analysis, figures, and paper verifier.

Uses ``tmp_path`` exclusively — zero writes to real ``results/``, ``figures/``, or ``manifests/``.
"""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys
from typing import Any

import numpy as np
import pandas as pd
import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))

from toposhear.config import (  # noqa: E402
    CANONICAL_DEPTH_KEYS,
    CORE_OPERATORS,
    NULL_B_18_COLUMNS,
    NULL_B_CLOUD_KEYS,
    SCHEMA_48_COLUMNS,
)
from toposhear.manifest_guard import scan_file  # noqa: E402

import generate_figures  # noqa: E402
import run_stage5_analysis  # noqa: E402
import verify_paper_numbers  # noqa: E402


# ---------------------------------------------------------------------------
# Synthetic Data Builders (Full Spine + Stage-0 Honest Negative Pilot)
# ---------------------------------------------------------------------------


def _make_toposhear_feature_matrix(
    rng: np.random.Generator,
    y: np.ndarray,
    *,
    signal_strength: float = 1.15,
    prefix: str = "",
) -> dict[str, np.ndarray]:
    n = len(y)
    signal = (y.astype(np.float64) - 0.5) * 2.0
    cols: dict[str, np.ndarray] = {}
    for idx, col in enumerate(SCHEMA_48_COLUMNS):
        w = signal_strength if idx < 12 else (0.35 * signal_strength if idx < 36 else 0.2 * signal_strength)
        # Keep negative sign on sigma_cross (= w3 - w2) for AI so ZS-0 has positive orientation
        if col.startswith("w2_"):
            eff = +0.6 * w
        elif col.startswith("w3_"):
            eff = -0.6 * w
        else:
            eff = w * (1.0 if idx % 2 == 0 else -0.7)
        cols[f"{prefix}{col}"] = eff * signal + rng.normal(0.0, 0.85, size=n)
    return cols


def _build_synthetic_full_workspace(tmp_path: Path) -> Path:
    rng = np.random.default_rng(20261206)
    repo = tmp_path / "full_repo"
    for sub in ("data", "results/stage1_5", "results/stage2/ablations", "results/stage3", "results/stage4", "manifests", "figures", "paper"):
        (repo / sub).mkdir(parents=True, exist_ok=True)

    # Construct balanced synthetic spine covering ALL splits, attacks, domains, and ESL corpora
    rows: list[dict[str, Any]] = []
    doc_counter = 0

    def _add_rows(
        n: int,
        split: str,
        source: str,
        is_ai: int,
        *,
        attack: str = "clean",
        model: str = "gpt4",
        esl_group: str | None = None,
        is_ai_edited: int = 0,
        pair_prefix: str | None = None,
    ) -> None:
        nonlocal doc_counter
        domains = ("abstracts", "wiki", "books", "reviews")
        for i in range(n):
            doc_counter += 1
            dom = domains[i % len(domains)]
            c_cnt = int(rng.integers(29, 65))
            f_cnt = int(rng.integers(29, 60))
            ov_zero = bool(c_cnt >= 32 and f_cnt >= 32)
            rows.append(
                {
                    "doc_id": f"doc_{doc_counter:05d}",
                    "split": split,
                    "source": source,
                    "domain": dom,
                    "model": model if is_ai else "human",
                    "attack": attack,
                    "is_ai": int(is_ai),
                    "is_ai_edited": int(is_ai_edited),
                    "esl_group": esl_group or ("ai" if is_ai else "native"),
                    "pair_id": f"{pair_prefix}_{i}" if pair_prefix else f"pair_{doc_counter}",
                    "component_id": f"{split}_comp_{i // 2}",
                    "word_count": int(c_cnt + f_cnt + 20),
                    "roberta_subwords": int((c_cnt + f_cnt + 20) * 1.25),
                    "content_count": c_cnt,
                    "function_count": f_cnt,
                    "pos_ratio": float(c_cnt / (c_cnt + f_cnt)),
                    "mean_fertility_rob": float(rng.uniform(1.05, 1.45)),
                    "quartile_imbalance": float(rng.uniform(0.0, 0.08)),
                    "ttr": float(rng.uniform(0.45, 0.78)),
                    "punct_rate": float(rng.uniform(0.05, 0.14)),
                    "null_a_ov_c": 0.0 if ov_zero else 0.08,
                    "null_a_ov_f": 0.0 if ov_zero else 0.10,
                    "strict_disjoint_ov0": ov_zero,
                }
            )

    # dev_fit (80 H, 80 AI) & calib (100 native H, 60 AI)
    _add_rows(80, "dev_fit", "raid", 0)
    _add_rows(80, "dev_fit", "raid", 1, model="gpt3")
    _add_rows(100, "calib", "raid", 0)
    _add_rows(60, "calib", "raid", 1, model="mistral")
    # eval_raid (60 H, 30 clean AI, 20 paraphrase, 20 synonym, 20 article_deletion)
    _add_rows(60, "eval_raid", "raid", 0)
    _add_rows(30, "eval_raid", "raid", 1, attack="clean", model="gpt4")
    _add_rows(20, "eval_raid", "raid", 1, attack="paraphrase", model="gpt4")
    _add_rows(20, "eval_raid", "raid", 1, attack="synonym", model="mistral")
    _add_rows(20, "eval_raid", "raid", 1, attack="article_deletion", model="gpt4")
    # OOD splits: detectrl_x, eval_slice3 (with ease + 2D AI-edit), mage
    _add_rows(40, "detectrl_x", "detectrl_x", 0)
    _add_rows(20, "detectrl_x", "detectrl_x", 1, model="deepseek-v3")
    _add_rows(20, "detectrl_x", "detectrl_x", 1, model="gpt-4o")
    _add_rows(30, "eval_slice3", "slice3_fresh_2026", 0)
    _add_rows(20, "eval_slice3", "slice3_fresh_2026", 1, attack="clean", model="qwen3-8b")
    _add_rows(20, "eval_slice3", "slice3_fresh_2026", 1, attack="ease", model="qwen3-8b")
    _add_rows(20, "eval_slice3", "slice3_fresh_2026", 1, attack="ai_edit_2d", model="mistral-7b", esl_group="ai_edited", is_ai_edited=1)
    _add_rows(30, "mage", "mage", 0)
    _add_rows(30, "mage", "mage", 1, model="olmo3-7b")
    # ESL splits (W&I raw+edited pairs, ELLIPSE, PERSUADE)
    _add_rows(30, "eval_esl", "wi_locness", 0, esl_group="esl_raw", pair_prefix="wi")
    _add_rows(30, "eval_esl", "wi_locness", 0, esl_group="esl_edited", pair_prefix="wi")
    _add_rows(30, "eval_esl", "ellipse", 0, esl_group="esl_raw")
    _add_rows(20, "eval_esl", "persuade", 0, esl_group="esl_raw")

    spine_df = pd.DataFrame(rows)
    spine_df.to_parquet(repo / "data" / "spine_manifest.parquet", index=False)

    n = len(spine_df)
    y = spine_df["is_ai"].to_numpy(dtype=int)
    doc_ids = spine_df["doc_id"].tolist()
    is_ease = (spine_df["attack"] == "ease").to_numpy()
    is_esl = spine_df["esl_group"].str.startswith("esl_").to_numpy()
    is_ai_ed = (spine_df["is_ai_edited"] == 1).to_numpy()

    # Stage 0 kill-gate PASS report
    (repo / "results" / "stage0_kill_gate_report.json").write_text(
        json.dumps(
            {
                "decision": "GO_STAGE_1_TO_4",
                "overall_pass": True,
                "locked_schema_name": "SCHEMA_48",
                "locked_schema_dims": 48,
                "gates": {"gate2_joint_h1": {"keep_h1_columns": True}},
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    # Stage 1.5 Qwen2.5-1.5B scores + CPD(k=1) (EASE degrades 1D; ESL overlaps AI PPL)
    doc_ppl = np.where(y == 1, rng.uniform(12.0, 22.0, n), np.where(is_esl, rng.uniform(13.0, 23.0, n), rng.uniform(22.0, 40.0, n)))
    qwen_1d_sig = np.where(is_ease, 0.25, 0.95) * (2.0 * y - 1.0)
    qwen_df = pd.DataFrame(
        {
            "doc_id": doc_ids,
            "doc_ppl": doc_ppl,
            "masked_surprisal": np.log(doc_ppl) + rng.normal(0.0, 0.2, n),
            "binoculars_qwen1p5": 0.95 - 0.12 * qwen_1d_sig + rng.normal(0.0, 0.14, n) - 0.08 * is_esl,
            "fast_detectgpt_qwen1p5": 1.1 * qwen_1d_sig + rng.normal(0.0, 0.9, n),
            "lapd_std_qwen1p5": 1.2 * qwen_1d_sig + rng.normal(0.0, 0.85, n),
            "relppr_ratio_qwen1p5": 0.7 * qwen_1d_sig + rng.normal(0.0, 0.9, n),
            "diveye_xgb_prob": np.clip(0.5 + 0.25 * qwen_1d_sig + rng.normal(0.0, 0.15, n), 0.01, 0.99),
            **{f"diveye_{i}": 0.2 * qwen_1d_sig + rng.normal(0.0, 1.0, n) for i in range(1, 10)},
        }
    )
    qwen_df.to_parquet(repo / "results" / "stage1_5" / "qwen25_1p5b_scores.parquet", index=False)
    pd.DataFrame({"doc_id": doc_ids, "cpd_k1_base": 1.15 * qwen_1d_sig + rng.normal(0.0, 0.9, n)}).to_parquet(
        repo / "results" / "stage1_5" / "qwen25_1p5b_cpd_k1.parquet", index=False
    )

    # Stage 2 ModernBERT-large [MASK] & [MLM-Infill] + secondary backbones + ablations
    mb_feats = _make_toposhear_feature_matrix(rng, y, signal_strength=1.25)
    # Give 2D AI-edited docs a distinct mid-level shift so C10 separates them from pure AI
    for k in SCHEMA_48_COLUMNS[:6]:
        mb_feats[k] = np.where(is_ai_ed, mb_feats[k] * 0.2, mb_feats[k])
    # Add Stage-2 Null-B (`rho_{op}_nullb_l{L}_{cloud}`), Metric-Shear (`delta_met_l*`), Centroid (`r_cent_l*`)
    for depth in CANONICAL_DEPTH_KEYS:
        for op in CORE_OPERATORS:
            for cloud in NULL_B_CLOUD_KEYS:
                mb_feats[f"rho_{op}_nullb_{depth}_{cloud}"] = rng.normal(0.0, 1.0, n)
        for cn in ("UC", "UF", "U"):
            mb_feats[f"delta_met_{depth}_{cn}_MC"] = 0.45 * (2.0 * y - 1.0) + rng.normal(0.0, 1.1, n)
            mb_feats[f"delta_met_{depth}_{cn}_MF"] = -0.35 * (2.0 * y - 1.0) + rng.normal(0.0, 1.1, n)
            mb_feats[f"r_cent_{depth}_{cn}_MC"] = 0.40 * (2.0 * y - 1.0) + rng.normal(0.0, 1.1, n)
            mb_feats[f"r_cent_{depth}_{cn}_MF"] = -0.30 * (2.0 * y - 1.0) + rng.normal(0.0, 1.1, n)
    pd.DataFrame({"doc_id": doc_ids, **mb_feats}).to_parquet(
        repo / "results" / "stage2" / "modernbert-large_mask.parquet", index=False
    )
    pd.DataFrame({"doc_id": doc_ids, **_make_toposhear_feature_matrix(rng, y, signal_strength=1.10)}).to_parquet(
        repo / "results" / "stage2" / "modernbert-large_gibbs.parquet", index=False
    )
    for enc_file, strength in (
        ("modernbert-base_mask.parquet", 0.95),
        ("roberta-large_mask.parquet", 1.05),
        ("deberta-v3-large_mask.parquet", 0.90),
    ):
        pd.DataFrame({"doc_id": doc_ids, **_make_toposhear_feature_matrix(rng, y, signal_strength=strength)}).to_parquet(
            repo / "results" / "stage2" / enc_file, index=False
        )
    pd.DataFrame({"doc_id": doc_ids, **_make_toposhear_feature_matrix(rng, y, signal_strength=1.0)}).to_parquet(
        repo / "results" / "stage2" / "ablations" / "single_subword_only.parquet", index=False
    )

    # Stage 3 baselines: Falcon-7B, 3-seed Supervised, PHD/Short-PHD/Study-1, Desklib (OOD only)
    pd.DataFrame(
        {
            "doc_id": doc_ids,
            "falcon7b_cpd_k1": 1.0 * qwen_1d_sig + rng.normal(0.0, 0.9, n),
            "falcon7b_binoculars": 0.95 - 0.1 * qwen_1d_sig + rng.normal(0.0, 0.15, n),
            "falcon7b_fast_detectgpt": 1.0 * qwen_1d_sig + rng.normal(0.0, 0.95, n),
            "falcon7b_lapd_std": 1.05 * qwen_1d_sig + rng.normal(0.0, 0.9, n),
        }
    ).to_parquet(repo / "results" / "stage3" / "falcon7b_scores.parquet", index=False)

    for sup_name in ("sup_modernbert-large_3seed", "sup_deberta-v3-large_3seed"):
        base_name = sup_name.replace("_3seed", "")
        sup_logit = 1.4 * (2.0 * y - 1.0) - 0.8 * (spine_df["split"] == "detectrl_x").to_numpy() * y + rng.normal(0.0, 1.0, n)
        sup_prob = 1.0 / (1.0 + np.exp(-np.clip(sup_logit, -20.0, 20.0)))
        pd.DataFrame({"doc_id": doc_ids, f"{base_name}_mean_logit": sup_logit, f"{base_name}_mean_prob": sup_prob}).to_parquet(
            repo / "results" / "stage3" / f"{sup_name}.parquet", index=False
        )

    # PHD has strong genre shift (scientific vs creative)
    is_sci = (spine_df["domain"] == "abstracts").to_numpy().astype(np.float64)
    is_cre = spine_df["domain"].isin(["books", "reviews"]).to_numpy().astype(np.float64)
    pd.DataFrame(
        {
            "doc_id": doc_ids,
            "phd_roberta_base": 9.5 - 0.6 * y - 1.8 * is_sci + 1.5 * is_cre + rng.normal(0.0, 0.8, n),
            "phd_modernbert_large": 10.0 - 0.7 * y - 2.0 * is_sci + 1.6 * is_cre + rng.normal(0.0, 0.8, n),
            "short_phd_roberta_base": 9.3 - 0.5 * y + rng.normal(0.0, 0.9, n),
            "study1_all_h0_total_pers": 0.4 * (2.0 * y - 1.0) + rng.normal(0.0, 1.1, n),
            "study1_all_h0_mean_pers": 0.3 * (2.0 * y - 1.0) + rng.normal(0.0, 1.1, n),
            "study1_all_h1_total_pers": rng.normal(0.0, 1.0, n),
        }
    ).to_parquet(repo / "results" / "stage3" / "geometric_phd_study1.parquet", index=False)

    d_logit = 1.6 * (2.0 * y - 1.0) + rng.normal(0.0, 0.9, n)
    pd.DataFrame(
        {
            "doc_id": doc_ids,
            "desklib_v101_logit": d_logit,
            "desklib_v101_prob": 1.0 / (1.0 + np.exp(-np.clip(d_logit, -20.0, 20.0))),
            "desklib_ood_eligible": (~spine_df["source"].str.contains("raid")).tolist(),
        }
    ).to_parquet(repo / "results" / "stage3" / "desklib_v101_scores.parquet", index=False)

    # Stage 4 depth sweep + random-POS null
    depth_rows = []
    rand_rows = []
    for idx_d in range(min(60, n)):
        did = doc_ids[idx_d]
        yi = int(y[idx_d])
        for layer in (1, 10, 15, 20, 26, 28):
            depth_rows.append(
                {
                    "doc_id": did,
                    "is_ai": yi,
                    "layer": layer,
                    "sigma_cross_nts": float((-0.4 if yi == 1 else 0.4) * np.sin(layer / 18.0) + rng.normal(0.0, 0.25)),
                }
            )
            rand_rows.append({"doc_id": did, "is_ai": yi, "layer": layer, "sigma_cross_nts": float(rng.normal(0.0, 0.35))})
    pd.DataFrame(depth_rows).to_parquet(repo / "results" / "stage4" / "depth_sweep_28layers.parquet", index=False)
    pd.DataFrame(rand_rows).to_parquet(repo / "results" / "stage4" / "random_pos_null_28layers.parquet", index=False)

    return repo


def _build_synthetic_pilot_workspace(tmp_path: Path) -> Path:
    rng = np.random.default_rng(20261207)
    repo = tmp_path / "pilot_repo"
    for sub in ("results", "manifests", "figures", "paper"):
        (repo / sub).mkdir(parents=True, exist_ok=True)

    rows: list[dict[str, Any]] = []
    domains = ("abstracts", "wiki", "books", "reviews")
    attacks = ("clean", "paraphrase", "synonym", "article_deletion")
    # 120 RAID pilot docs (60 H, 60 AI) + 50 ESL pilot docs (25 W&I raw, 25 W&I edited)
    for i in range(120):
        is_ai = int(i >= 60)
        c_cnt = int(rng.integers(28, 60))
        f_cnt = int(rng.integers(28, 56))
        ov0 = bool(c_cnt >= 32 and f_cnt >= 32)
        rows.append(
            {
                "doc_id": f"pilot_raid_{i:04d}",
                "source": "raid",
                "domain": domains[i % len(domains)],
                "model": "gpt4" if is_ai else "human",
                "attack": attacks[i % len(attacks)] if is_ai else "none",
                "is_ai": is_ai,
                "esl_group": "ai" if is_ai else "native",
                "pair_id": f"rpair_{i}",
                "component_id": f"raid_comp_{i // 2}",
                "word_count": c_cnt + f_cnt + 25,
                "roberta_subwords": int((c_cnt + f_cnt + 25) * 1.2),
                "content_count": c_cnt,
                "function_count": f_cnt,
                "pos_ratio": float(c_cnt / (c_cnt + f_cnt)),
                "mean_fertility_rob": float(rng.uniform(1.05, 1.4)),
                "quartile_imbalance": float(rng.uniform(0.0, 0.07)),
                "null_a_ov_c": 0.0 if ov0 else 0.06,
                "null_a_ov_f": 0.0 if ov0 else 0.09,
                "strict_disjoint_ov0": ov0,
            }
        )
    for i in range(25):
        for grp in ("esl_raw", "esl_edited"):
            rows.append(
                {
                    "doc_id": f"pilot_wi_{i:03d}_{grp}",
                    "source": "wi_locness",
                    "domain": "essays",
                    "model": "human",
                    "attack": "none",
                    "is_ai": 0,
                    "esl_group": grp,
                    "pair_id": f"wi_pair_{i:03d}",
                    "component_id": f"wi_comp_{i:03d}",
                    "word_count": 110,
                    "roberta_subwords": 135,
                    "content_count": 42,
                    "function_count": 40,
                    "pos_ratio": 0.51,
                    "mean_fertility_rob": 1.15,
                    "quartile_imbalance": 0.02,
                    "null_a_ov_c": 0.0,
                    "null_a_ov_f": 0.0,
                    "strict_disjoint_ov0": True,
                }
            )

    man_df = pd.DataFrame(rows)
    man_df.to_parquet(repo / "results" / "stage0_pilot_manifest.parquet", index=False)

    n = len(man_df)
    y = man_df["is_ai"].to_numpy(dtype=int)
    dids = man_df["doc_id"].tolist()
    is_esl = man_df["esl_group"].str.startswith("esl_").to_numpy()
    is_sci = (man_df["domain"] == "abstracts").to_numpy().astype(np.float64)
    is_cre = man_df["domain"].isin(["books", "reviews"]).to_numpy().astype(np.float64)

    # Stage-0 kill-gate FAIL report triggering Honest Negative pivot & SCHEMA_45
    (repo / "results" / "stage0_kill_gate_report.json").write_text(
        json.dumps(
            {
                "decision": "NO_GO_HONEST_NEGATIVE_PIVOT",
                "overall_pass": False,
                "locked_schema_name": "SCHEMA_45",
                "locked_schema_dims": 45,
                "gates": {
                    "gate0_integrity_attrition": {"passed": True, "mlm_infill_ppl_parity": {"n_docs": 50, "median_ratio_mc_to_orig": 1.04}},
                    "gate2_joint_h1": {"keep_h1_columns": False, "h1_empty_rate": 0.42},
                    "gate4_mechanistic_lift_and": {"passed": False},
                },
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    doc_ppl = np.where(y == 1, rng.uniform(13.0, 21.0, n), np.where(is_esl, rng.uniform(14.0, 22.0, n), rng.uniform(22.0, 38.0, n)))
    lm_df = pd.DataFrame(
        {
            "doc_id": dids,
            "doc_ppl": doc_ppl,
            "masked_surprisal": np.log(doc_ppl) + rng.normal(0.0, 0.2, n),
            "binoculars_score": 0.9 * (2.0 * y - 1.0) + rng.normal(0.0, 0.8, n),
            "fast_detectgpt_score": 1.0 * (2.0 * y - 1.0) + rng.normal(0.0, 0.85, n),
            "lapd_score": 1.1 * (2.0 * y - 1.0) + rng.normal(0.0, 0.8, n),
            "cpd_k1_score": 0.95 * (2.0 * y - 1.0) + rng.normal(0.0, 0.85, n),
            "relppr_ratio": 0.6 * (2.0 * y - 1.0) + rng.normal(0.0, 0.9, n),
            "phd_roberta_base": 9.2 - 0.5 * y - 1.7 * is_sci + 1.4 * is_cre + rng.normal(0.0, 0.8, n),
            "phd_modernbert_large": 9.8 - 0.6 * y - 1.9 * is_sci + 1.5 * is_cre + rng.normal(0.0, 0.8, n),
            "s1_static_all_h0_sum": 0.65 * (2.0 * y - 1.0) + rng.normal(0.0, 0.9, n),
            "s1_static_c_h0_mean": 0.55 * (2.0 * y - 1.0) + rng.normal(0.0, 0.95, n),
            **{f"diveye_f{i}": 0.25 * (2.0 * y - 1.0) + rng.normal(0.0, 1.0, n) for i in range(1, 10)},
        }
    )
    lm_df.to_parquet(repo / "results" / "b0_3_pilot_lm.parquet", index=False)

    # b0_4 ModernBERT-large pilot: CPI-E matches/beats TOPOSHEAR (Honest Negative scenario!)
    mb_cols = _make_toposhear_feature_matrix(rng, y, signal_strength=0.75)
    mb_cols.update(_make_toposhear_feature_matrix(rng, y, signal_strength=0.68, prefix="infill_"))
    mb_cols.update(_make_toposhear_feature_matrix(rng, y, signal_strength=0.02, prefix="randpos_"))
    mb_cols.update(_make_toposhear_feature_matrix(rng, y, signal_strength=0.70, prefix="ss_"))
    mb_cols["ss_m_budget"] = np.full(n, 10, dtype=int)
    for col in NULL_B_18_COLUMNS:
        mb_cols[col] = rng.normal(0.0, 1.0, n)
    for depth in CANONICAL_DEPTH_KEYS:
        mb_cols[f"met_w1_{depth}"] = 0.85 * (2.0 * y - 1.0) + rng.normal(0.0, 0.8, n)
        mb_cols[f"cpie_res_c_{depth}_UC"] = 0.95 * (2.0 * y - 1.0) + rng.normal(0.0, 0.75, n)
        mb_cols[f"cpie_res_f_{depth}_UF"] = -0.80 * (2.0 * y - 1.0) + rng.normal(0.0, 0.8, n)
    pd.DataFrame({"doc_id": dids, **mb_cols}).to_parquet(
        repo / "results" / "b0_4_modernbert_pilot.parquet", index=False
    )

    rob_cols = _make_toposhear_feature_matrix(rng, y, signal_strength=0.72)
    rob_cols.update(_make_toposhear_feature_matrix(rng, y, signal_strength=0.66, prefix="infill_"))
    pd.DataFrame({"doc_id": dids, **rob_cols}).to_parquet(
        repo / "results" / "b0_5_roberta_pilot.parquet", index=False
    )
    return repo


# ---------------------------------------------------------------------------
# 1. Full Mode End-to-End Test (Stage-5 Analysis + Publication Figures)
# ---------------------------------------------------------------------------


def test_full_mode_stage5_and_figures(tmp_path: Path) -> None:
    repo = _build_synthetic_full_workspace(tmp_path)

    rc = run_stage5_analysis.main(
        [
            "--repo-root", str(repo),
            "--mode", "auto",
            "--bootstrap-b", "60",
            "--n-permutations", "60",
        ]
    )
    assert rc == 0

    summary_path = repo / "results" / "stage5_summary.json"
    assert summary_path.is_file()
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    assert summary["mode"] == "full"
    assert summary["locked_schema_name"] == "SCHEMA_48"

    # All 12 Holm-Bonferroni contrasts C1..C12 present
    holm_df = pd.read_csv(repo / "results" / "holm_m12_table.csv")
    assert list(holm_df["contrast_id"]) == [f"C{i}" for i in range(1, 13)]
    assert holm_df["p_holm"].between(0.0, 1.0).all()

    # Desklib strictly barred on eval_raid, evaluated on OOD
    desk = summary["detectors"]["Desklib-v1.01"]
    assert desk["raid_barred"] is True
    assert desk["splits"]["eval_raid"]["barred"] is True
    assert desk["splits"]["detectrl_x"]["auroc"] is not None

    # Disjoint Null-A sensitivity reports BOTH |C|,|F|>=31 AND ov_C==ov_F==0
    disj = summary["confounds_and_nulls"]["disjoint_null_a_sensitivity"]
    assert disj["ge_31_subset"]["n"] > 0
    assert disj["ov_c_eq_ov_f_eq_0_subset"]["n"] > 0

    # All required tables & SHA-256 manifest exist
    for fname in (
        "results/holm_m12_table.csv",
        "results/detector_comparison_table.csv",
        "results/esl_fairness_table.csv",
        "results/mechanistic_decomposition_table.csv",
        "manifests/stage5_analysis.json",
    ):
        assert (repo / fname).is_file(), f"Missing expected Stage-5 output: {fname}"

    # Generate all 5 publication figures (PNG + SVG)
    rc_fig = generate_figures.main(["--repo-root", str(repo)])
    assert rc_fig == 0
    expected_stems = (
        "fig1_mechanistic_decomposition",
        "fig2_confound_and_nulls",
        "fig3_ood_and_ease_robustness",
        "fig4_esl_fairness_and_isoppl",
        "fig5_cross_partition_coupling",
    )
    for stem in expected_stems:
        png = repo / "figures" / f"{stem}.png"
        svg = repo / "figures" / f"{stem}.svg"
        assert png.is_file() and png.stat().st_size > 2000
        assert png.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
        assert svg.is_file() and svg.stat().st_size > 1000
        assert "<svg" in svg.read_text(encoding="utf-8")[:500]
    assert (repo / "manifests" / "stage5_figures.json").is_file()


# ---------------------------------------------------------------------------
# 2. Honest Negative Mode End-to-End Test (Auto-Detect + Pilot Analysis + Figures)
# ---------------------------------------------------------------------------


def test_honest_negative_mode_stage5_and_figures(tmp_path: Path) -> None:
    repo = _build_synthetic_pilot_workspace(tmp_path)

    rc = run_stage5_analysis.main(
        [
            "--repo-root", str(repo),
            "--mode", "auto",
            "--bootstrap-b", "60",
            "--n-permutations", "60",
        ]
    )
    assert rc == 0

    summary = json.loads((repo / "results" / "stage5_summary.json").read_text(encoding="utf-8"))
    assert summary["mode"] == "honest_negative"
    assert summary["locked_schema_name"] == "SCHEMA_45"
    assert summary["cross_backbone_consistency"]["present"] is True
    assert summary["confounds_and_nulls"]["disjoint_null_a_sensitivity"]["ge_31_subset"]["n"] > 0
    assert summary["confounds_and_nulls"]["disjoint_null_a_sensitivity"]["ov_c_eq_ov_f_eq_0_subset"]["n"] > 0
    assert summary["esl_fairness"]["detectors"]["TOPOSHEAR-LR"]["n_esl_raw_pooled"] == 25

    for fname in (
        "results/stage5_summary.json",
        "results/detector_comparison_table.csv",
        "results/mechanistic_decomposition_table.csv",
        "results/esl_fairness_table.csv",
        "manifests/stage5_analysis.json",
    ):
        assert (repo / fname).is_file()

    # Figures must also render cleanly in honest_negative mode
    rc_fig = generate_figures.main(["--repo-root", str(repo)])
    assert rc_fig == 0
    for stem in (
        "fig1_mechanistic_decomposition",
        "fig2_confound_and_nulls",
        "fig3_ood_and_ease_robustness",
        "fig4_esl_fairness_and_isoppl",
        "fig5_cross_partition_coupling",
    ):
        assert (repo / "figures" / f"{stem}.png").stat().st_size > 2000
        assert (repo / "figures" / f"{stem}.svg").stat().st_size > 1000


# ---------------------------------------------------------------------------
# 3. Paper Number & Hygiene Verifier (Pass + Fail-Closed Checks)
# ---------------------------------------------------------------------------


def _write_valid_paper_docs(repo: Path, summary: dict[str, Any]) -> None:
    auroc = float(summary["detectors"]["TOPOSHEAR-LR"]["splits"]["eval_all"]["auroc"])
    sauc = float(summary["detectors"]["TOPOSHEAR-LR"]["splits"]["eval_all"]["sauc_1pct"])
    tier_a = float(summary["confounds_and_nulls"]["tier_a_pooled"]["auroc_res_tier_a"])
    p_c1 = float(summary["holm_m12"][0]["p_holm"])

    paper_md = f"""# TOPOSHEAR: Synthetic Verification Manuscript

## Abstract

Primary TOPOSHEAR-LR achieves AUROC <!-- claim:detectors.TOPOSHEAR-LR.splits.eval_all.auroc -->{auroc:.3f}<!-- /claim -->
and Tier-A residualized AUROC <!-- claim:confounds_and_nulls.tier_a_pooled.auroc_res_tier_a -->{tier_a:.3f}<!-- /claim -->.
Inline math with escaped percent works cleanly: $\\text{{TPR@1\\%FPR}} = 0.80$ and display math:

```math
\\rho_{{\\mathrm{{NTS}}}} = \\log\\!\\left(\\frac{{\\tau + 0.02}}{{\\bar{{\\tau}}_{{\\mathrm{{null}}}} + 0.02}}\\right)
```

## Summary Table

| Detector | AUROC | sAUC@1% |
|---|---:|---:|
| TOPOSHEAR-LR | {auroc:.3f} | {sauc:.3f} |

| Contrast | p_holm |
|---|---:|
| C1 | {p_c1:.4f} |

## AI Involvement & Transparency Disclosure

AI coding and research agents assisted extensively across implementation, auditing, and drafting under human author direction and verification.
"""
    readme_md = f"""# TOPOSHEAR

Primary AUROC is <!-- claim:detectors.TOPOSHEAR-LR.splits.eval_all.auroc -->{auroc:.3f}<!-- /claim -->.

## AI Involvement & Transparency Disclosure

AI research and engineering agents assisted extensively under human researcher direction and verification.
"""
    citation_cff = """cff-version: 1.2.0
title: "TOPOSHEAR"
authors:
  - family-names: "Mabansag"
    given-names: "Vj Formaran"
    orcid: "https://orcid.org/0009-0003-3716-3129"
"""
    (repo / "paper" / "toposhear.md").write_text(paper_md, encoding="utf-8")
    (repo / "README.md").write_text(readme_md, encoding="utf-8")
    (repo / "CITATION.cff").write_text(citation_cff, encoding="utf-8")


def test_verify_paper_numbers_pass_and_fail_closed(tmp_path: Path) -> None:
    repo = _build_synthetic_full_workspace(tmp_path)
    assert run_stage5_analysis.main(
        ["--repo-root", str(repo), "--mode", "full", "--bootstrap-b", "40", "--n-permutations", "40"]
    ) == 0
    assert generate_figures.main(["--repo-root", str(repo)]) == 0
    summary = json.loads((repo / "results" / "stage5_summary.json").read_text(encoding="utf-8"))
    _write_valid_paper_docs(repo, summary)

    # 1) Valid workspace passes with exit code 0
    res_ok = verify_paper_numbers.verify_all(
        repo_root=repo,
        summary_path=repo / "results" / "stage5_summary.json",
        manifests_dir=repo / "manifests",
        paper_path=repo / "paper" / "toposhear.md",
        readme_path=repo / "README.md",
        citation_path=repo / "CITATION.cff",
    )
    assert res_ok["passed"] is True, f"Unexpected violations: {res_ok['violations']}"
    assert res_ok["hashes_verified"] >= 10
    assert res_ok["claims_checked"] >= 5
    assert verify_paper_numbers.main(["--repo-root", str(repo)]) == 0

    paper_p = repo / "paper" / "toposhear.md"
    orig_paper = paper_p.read_text(encoding="utf-8")

    # 2) Fabricated inline claim number -> fails closed
    paper_p.write_text(
        orig_paper.replace("<!-- claim:detectors.TOPOSHEAR-LR.splits.eval_all.auroc -->", "<!-- claim:detectors.TOPOSHEAR-LR.splits.eval_all.auroc -->0.999 / ")
        .replace(f"{summary['detectors']['TOPOSHEAR-LR']['splits']['eval_all']['auroc']:.3f}<!-- /claim -->", "<!-- /claim -->"),
        encoding="utf-8",
    )
    r_fab = verify_paper_numbers.verify_all(
        repo_root=repo, summary_path=repo / "results" / "stage5_summary.json",
        manifests_dir=repo / "manifests", paper_path=paper_p, readme_path=repo / "README.md",
        citation_path=repo / "CITATION.cff",
    )
    assert not r_fab["passed"]
    assert any(v["code"] == "E_CLAIM_NUMBER_MISMATCH" for v in r_fab["violations"])
    paper_p.write_text(orig_paper, encoding="utf-8")

    # 3) Broken GFM table -> fails closed
    paper_p.write_text(orig_paper + "\n| Col1 | Col2 |\n|---|---|\n| OnlyOneCell |\n", encoding="utf-8")
    r_tbl = verify_paper_numbers.verify_all(
        repo_root=repo, summary_path=repo / "results" / "stage5_summary.json",
        manifests_dir=repo / "manifests", paper_path=paper_p, readme_path=repo / "README.md",
        citation_path=repo / "CITATION.cff",
    )
    assert not r_tbl["passed"]
    assert any(v["code"] == "E_BROKEN_GFM_TABLE" for v in r_tbl["violations"])
    paper_p.write_text(orig_paper, encoding="utf-8")

    # 4) Bare unescaped % inside inline math and ```math blocks -> fails closed
    for bad_math in (
        "\nBad inline math: $\\text{TPR@1%FPR}$\n",
        "\n```math\n\\text{sAUC@1%} = 0.5\n```\n",
    ):
        paper_p.write_text(orig_paper + bad_math, encoding="utf-8")
        r_pct = verify_paper_numbers.verify_all(
            repo_root=repo, summary_path=repo / "results" / "stage5_summary.json",
            manifests_dir=repo / "manifests", paper_path=paper_p, readme_path=repo / "README.md",
            citation_path=repo / "CITATION.cff",
        )
        assert not r_pct["passed"]
        assert any(v["code"] == "E_BARE_PERCENT_IN_MATH" for v in r_pct["violations"])
    paper_p.write_text(orig_paper, encoding="utf-8")

    # 4a) GitHub Chromium MathJax P0 gates: $$ display math, \operatorname, and >600 math-renderers -> fail closed
    paper_p.write_text(orig_paper + "\n$$\nx = 1\n$$\n", encoding="utf-8")
    r_disp = verify_paper_numbers.verify_all(
        repo_root=repo, summary_path=repo / "results" / "stage5_summary.json",
        manifests_dir=repo / "manifests", paper_path=paper_p, readme_path=repo / "README.md",
        citation_path=repo / "CITATION.cff",
    )
    assert not r_disp["passed"]
    assert any(v["code"] == "E_FORBIDDEN_DOLLAR_DISPLAY_MATH" for v in r_disp["violations"])

    paper_p.write_text(orig_paper + "\n```math\n\\operatorname{atan2}(y, x)\n```\n", encoding="utf-8")
    r_op = verify_paper_numbers.verify_all(
        repo_root=repo, summary_path=repo / "results" / "stage5_summary.json",
        manifests_dir=repo / "manifests", paper_path=paper_p, readme_path=repo / "README.md",
        citation_path=repo / "CITATION.cff",
    )
    assert not r_op["passed"]
    assert any(v["code"] == "E_FORBIDDEN_OPERATORNAME" for v in r_op["violations"])

    many_math = " ".join(f"$x_{{{k}}}$" for k in range(605))
    paper_p.write_text(orig_paper + f"\n{many_math}\n", encoding="utf-8")
    r_budget = verify_paper_numbers.verify_all(
        repo_root=repo, summary_path=repo / "results" / "stage5_summary.json",
        manifests_dir=repo / "manifests", paper_path=paper_p, readme_path=repo / "README.md",
        citation_path=repo / "CITATION.cff",
    )
    assert not r_budget["passed"]
    assert any(v["code"] == "E_MATH_RENDERER_BUDGET_EXCEEDED" for v in r_budget["violations"])
    paper_p.write_text(orig_paper, encoding="utf-8")

    # 4b) Fabricated GFM table cell number -> fails closed
    auroc_str = f"{summary['detectors']['TOPOSHEAR-LR']['splits']['eval_all']['auroc']:.3f}"
    paper_p.write_text(orig_paper.replace(f"| TOPOSHEAR-LR | {auroc_str} |", "| TOPOSHEAR-LR | 0.998 |"), encoding="utf-8")
    r_tfab = verify_paper_numbers.verify_all(
        repo_root=repo, summary_path=repo / "results" / "stage5_summary.json",
        manifests_dir=repo / "manifests", paper_path=paper_p, readme_path=repo / "README.md",
        citation_path=repo / "CITATION.cff",
    )
    assert not r_tfab["passed"]
    assert any(v["code"] == "E_TABLE_NUMBER_MISMATCH" for v in r_tfab["violations"])
    paper_p.write_text(orig_paper, encoding="utf-8")

    # 5) Unbalanced $ math delimiter -> fails closed
    paper_p.write_text(orig_paper + "\nBroken delimiter: $x + y\n", encoding="utf-8")
    r_dlm = verify_paper_numbers.verify_all(
        repo_root=repo, summary_path=repo / "results" / "stage5_summary.json",
        manifests_dir=repo / "manifests", paper_path=paper_p, readme_path=repo / "README.md",
        citation_path=repo / "CITATION.cff",
    )
    assert not r_dlm["passed"]
    assert any(v["code"] == "E_UNBALANCED_MATH_DELIMITER" for v in r_dlm["violations"])
    paper_p.write_text(orig_paper, encoding="utf-8")

    # 6) Missing AI Involvement & Transparency Disclosure heading -> fails closed
    paper_p.write_text(orig_paper.replace("## AI Involvement & Transparency Disclosure", "## Acknowledgements"), encoding="utf-8")
    r_ai = verify_paper_numbers.verify_all(
        repo_root=repo, summary_path=repo / "results" / "stage5_summary.json",
        manifests_dir=repo / "manifests", paper_path=paper_p, readme_path=repo / "README.md",
        citation_path=repo / "CITATION.cff",
    )
    assert not r_ai["passed"]
    assert any(v["code"] == "E_MISSING_AI_DISCLOSURE_HEADING" for v in r_ai["violations"])
    paper_p.write_text(orig_paper, encoding="utf-8")

    # 7) Missing canonical ORCID -> fails closed
    cit_p = repo / "CITATION.cff"
    orig_cit = cit_p.read_text(encoding="utf-8")
    cit_p.write_text(orig_cit.replace("0009-0003-3716-3129", "0000-0000-0000-0000"), encoding="utf-8")
    r_orc = verify_paper_numbers.verify_all(
        repo_root=repo, summary_path=repo / "results" / "stage5_summary.json",
        manifests_dir=repo / "manifests", paper_path=paper_p, readme_path=repo / "README.md",
        citation_path=cit_p,
    )
    assert not r_orc["passed"]
    assert any(v["code"] == "E_MISSING_CANONICAL_ORCID" for v in r_orc["violations"])
    cit_p.write_text(orig_cit, encoding="utf-8")

    # 8) Local machine absolute path leak -> fails closed
    leaked_path = "/" + "Users/alice/private/toposhear"
    paper_p.write_text(orig_paper + f"\nLeaked path: {leaked_path}\n", encoding="utf-8")
    r_leak = verify_paper_numbers.verify_all(
        repo_root=repo, summary_path=repo / "results" / "stage5_summary.json",
        manifests_dir=repo / "manifests", paper_path=paper_p, readme_path=repo / "README.md",
        citation_path=cit_p,
    )
    assert not r_leak["passed"]
    assert any(v["code"] == "E_LOCAL_ABSOLUTE_PATH" for v in r_leak["violations"])
    paper_p.write_text(orig_paper, encoding="utf-8")

    # 9) Tampered artifact breaks SHA-256 manifest check -> fails closed
    holm_csv = repo / "results" / "holm_m12_table.csv"
    holm_csv.write_text(holm_csv.read_text(encoding="utf-8") + "# tampered\n", encoding="utf-8")
    r_sha = verify_paper_numbers.verify_all(
        repo_root=repo, summary_path=repo / "results" / "stage5_summary.json",
        manifests_dir=repo / "manifests", paper_path=paper_p, readme_path=repo / "README.md",
        citation_path=cit_p,
    )
    assert not r_sha["passed"]
    assert any(v["code"] == "E_SHA256_MISMATCH" for v in r_sha["violations"])
    assert verify_paper_numbers.main(["--repo-root", str(repo)]) == 1


def test_gfm_table_pipe_inside_backticks_and_fragile_math_fail_closed() -> None:
    """GFM §4.10 splits pipes inside backticks/math; single-dollar backslash escapes are caught."""
    broken_tbl = (
        "| Check | Observed | Target | Status |\n"
        "|---|---|---|---|\n"
        "| Adaptive Null-B | `100%` for `|C| >= 38` | `100%` | **PASS** |\n"
    )
    tbl_viols = verify_paper_numbers.check_gfm_tables("paper/toposhear.md", broken_tbl)
    assert any(v["code"] == "E_BROKEN_GFM_TABLE" for v in tbl_viols)

    escaped_tbl = (
        "| Check | Observed | Target | Status |\n"
        "|---|---|---|---|\n"
        "| Adaptive Null-B | `100%` for `\\|C\\| >= 38` | `100%` | **PASS** |\n"
    )
    assert verify_paper_numbers.check_gfm_tables("paper/toposhear.md", escaped_tbl) == []

    fragile_math = r"Cloud $V \in \{U_C, U_F, U\}$ with norm $\|v_i\|_2$."
    m_viols, _ = verify_paper_numbers.check_math_hygiene("paper/toposhear.md", fragile_math)
    assert any(v["code"] == "E_GFM_FRAGILE_INLINE_MATH" for v in m_viols)

    safe_backtick_math = r"Cloud $`V \in \{U_C, U_F, U\}`$ with norm $`\|v_i\|_2`$."
    safe_viols, safe_stats = verify_paper_numbers.check_math_hygiene("paper/toposhear.md", safe_backtick_math)
    assert safe_viols == []
    assert safe_stats["math_renderer_count"] == 2


# ---------------------------------------------------------------------------
# 4. Stage-5 Scripts Self-Hygiene Contract Check
# ---------------------------------------------------------------------------


def test_lane_e_scripts_pass_repo_hygiene() -> None:
    lane_e_files = (
        REPO_ROOT / "scripts" / "run_stage5_analysis.py",
        REPO_ROOT / "scripts" / "generate_figures.py",
        REPO_ROOT / "scripts" / "verify_paper_numbers.py",
        REPO_ROOT / "tests" / "test_stage5_pipeline.py",
    )
    for fp in lane_e_files:
        violations = scan_file(fp, repo_root=REPO_ROOT)
        assert violations == [], f"Hygiene violations in {fp.name}: {violations}"
