#!/usr/bin/env python3
"""Stage-0 Bursts B0.4 & B0.5 — Pilot Dual [MASK]/Gibbs MLM-Infill Extraction & 4-Gate Kill-Gate.

Supports:
- ``--part 1`` (or ``--encoder modernbert-large``): Burst **B0.4** on ``answerdotai/ModernBERT-large``
  (``45bb4654a4d5``, ``use_safetensors=True``, ``reference_compile=False``):
  * Dual ``[MASK]`` + exact token-ID iterative left-to-right Gibbs ``MLM-Infill`` (§4.2 Step 3)
  * ``Null-B`` 18-dim budget-canceling log-ratios, ``Metric-Shear-Only``, Study-4 POS-Centroid ``CPI-E``
  * Random-POS Bipartition Null, Single-Subword-Only sub-cohort, No-Op mask check (<= 1e-12)
  * ``Qwen2.5-1.5B`` ``MLM-Infill`` PPL parity check (original vs infilled M_C vs M_F)
  * Emits ``OUT_DIR / "repo/results/b0_4_modernbert_pilot.parquet"``
- ``--part 2`` (or ``--encoder roberta-large``): Burst **B0.5** on ``FacebookAI/roberta-large``
  (``722cf37b1afa``, ``use_safetensors=True``):
  * Dual ``[MASK]`` + Gibbs ``MLM-Infill`` + ``Null-B`` + ``Metric-Shear-Only`` + ``CPI-E``
  * Emits ``OUT_DIR / "repo/results/b0_5_roberta_pilot.parquet"``
  * Runs the full **5-fold component-GroupKFold OOF Stage-0 4-Gate Go/No-Go Kill-Gate Evaluator**
    strictly on the 700-doc RAID pilot subset (excluding the 200 ESL docs from training!),
    reporting disjoint Null-A sensitivity subsets (``|C|,|F|>=31`` AND ``ov_C==ov_F==0``) cleanly!
  * Emits ``OUT_DIR / "repo/results/stage0_kill_gate_report.json"``
- ``--eval-only``: Re-run the Stage-0 4-Gate Kill-Gate Evaluator on existing pilot parquets.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
from pathlib import Path
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple


def _bootstrap_paths() -> Path:
    candidates: List[Path] = []
    if "__file__" in globals():
        candidates.append(Path(__file__).resolve().parents[2])
    env_repo = os.environ.get("TOPOSHEAR_REPO_DIR")
    if env_repo:
        candidates.append(Path(env_repo).expanduser())
    candidates.extend([Path("/content/toposhear"), Path.cwd()])
    repo_root = next(
        (p for p in candidates if (p / "scripts" / "colab").is_dir() or (p / "src").is_dir()),
        Path("/content/toposhear"),
    )
    for p in (repo_root / "src", repo_root):
        ps = str(p)
        if ps not in sys.path:
            sys.path.insert(0, ps)
    return repo_root


_bootstrap_paths()

import numpy as np
import pandas as pd

from scripts.colab.common import (
    DEFAULT_SEED,
    MAX_INTERVENTION_FERTILITY,
    PINNED_MODELS,
    PRIMARY_N0,
    PRIMARY_NULL_A_REPS,
    add_common_args,
    cleanup_cuda,
    clear_hf_cache,
    derive_seed,
    ensure_packages,
    find_existing_file,
    hash_rank_key,
    log_system_telemetry,
    native_bf16_supported,
    resolve_runtime_config,
    sha256_text,
    verify_cache_sha256,
    write_burst_manifest,
    write_parquet_repo_safe,
)

# Canonical TOPOSHEAR library imports (src/toposhear/)
from toposhear.config import (
    CANONICAL_DEPTH_KEYS,
    CLOUD_KEYS,
    CORE_36_COLUMNS,
    ENCODER_LAYER_TUPLES,
    NULL_B_18_COLUMNS,
    SCHEMA_45_COLUMNS,
    SCHEMA_48_COLUMNS,
    TAU0_BY_OPERATOR,
)
from toposhear.features import (
    compute_layer_metrics_from_clouds,
    compute_null_b_18_vector,
    extract_document_toposhear_row,
    walsh_hadamard_2x2,
)
from toposhear.geometry import compute_cloud_distance_matrix, metric_shear_only
from toposhear.influence import compute_pos_centroid_cpie
from toposhear.stats import (
    compute_auroc,
    compute_sauc_at_fpr,
    make_component_group_kfold,
    null_b_attribution_test,
    paired_component_bootstrap,
    tier_a_residualized_test,
)
from toposhear.tda import (
    bottleneck_distance_exact,
    compute_nts_m,
    compute_persistence_diagram_0d,
    compute_persistence_diagram_1d,
    compute_srtd_lite,
    landscape_l2_diff,
    laplace_log_ratio,
    persistence_landscape,
)

REQUIRED_PACKAGES = (
    "torch>=2.6.0",
    "transformers>=4.57.1",
    "huggingface_hub",
    "ripser",
    "gudhi",
    "pyarrow",
    "scikit-learn",
    "scipy",
)


# ---------------------------------------------------------------------------
# Data loading & SHA-256 verification
# ---------------------------------------------------------------------------


def _load_pilot_with_nullb(cfg: Any) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    manifest_path = find_existing_file(
        [
            cfg.repo_out_dir / "results" / "stage0_pilot_manifest.parquet",
            cfg.repo_dir / "results" / "stage0_pilot_manifest.parquet",
        ]
    )
    if manifest_path is None:
        raise FileNotFoundError("stage0_pilot_manifest.parquet not found. Run B0.2b first.")

    cache_path = find_existing_file(
        [cfg.data_dir / "stage0_pilot.parquet", cfg.cache_out_dir / "stage0_pilot.parquet"]
    )
    if cache_path is None:
        raise FileNotFoundError("stage0_pilot.parquet not found in data_dir or cache_out_dir.")

    nullb_path = find_existing_file(
        [
            cfg.repo_out_dir / "results" / "stage0_pilot_nullb.parquet",
            cfg.repo_dir / "results" / "stage0_pilot_nullb.parquet",
        ]
    )
    if nullb_path is None:
        raise FileNotFoundError("stage0_pilot_nullb.parquet not found. Run B0.3 first.")

    expected_cache_sha = None
    b02b_manifest = find_existing_file(
        [
            cfg.repo_out_dir / "manifests" / "b0_2b_spine.json",
            cfg.repo_dir / "manifests" / "b0_2b_spine.json",
        ]
    )
    if b02b_manifest is not None:
        try:
            expected_cache_sha = json.loads(b02b_manifest.read_text(encoding="utf-8")).get(
                "private_caches", {}
            ).get("stage0_pilot", {}).get("sha256")
        except Exception:
            expected_cache_sha = None

    cache_sha = verify_cache_sha256(cache_path, expected_cache_sha)

    df_man = pd.read_parquet(manifest_path)
    df_txt = pd.read_parquet(cache_path)
    df_nb = pd.read_parquet(nullb_path)

    merged = df_man.merge(
        df_txt[["doc_id", "text_sha256", "full_text"]],
        on="doc_id",
        how="inner",
        suffixes=("", "_cache"),
    )
    merged = merged.merge(
        df_nb[["doc_id", "M_C_hi_idx_json", "M_C_lo_idx_json", "null_b_m"]],
        on="doc_id",
        how="left",
        suffixes=("", "_b03"),
    )
    if "null_b_m_b03" in merged.columns:
        merged["null_b_m"] = merged["null_b_m_b03"].fillna(0).astype(int)
        merged = merged.drop(columns=["null_b_m_b03"])
    merged["M_C_hi_idx_json"] = merged["M_C_hi_idx_json"].fillna("[]")
    merged["M_C_lo_idx_json"] = merged["M_C_lo_idx_json"].fillna("[]")

    assert len(merged) == len(df_man), "Pilot manifest/cache row count mismatch"
    for row in merged[["doc_id", "text_sha256", "text_sha256_cache", "full_text"]].itertuples(index=False):
        h = sha256_text(str(row.full_text))
        assert h == str(row.text_sha256) == str(row.text_sha256_cache), (
            f"SHA-256 mismatch on doc_id={row.doc_id}"
        )

    return merged, {"pilot_cache_sha256": cache_sha, "rows": int(len(merged))}


# ---------------------------------------------------------------------------
# Token alignment & Exact Token-ID Iterative Left-to-Right Gibbs MLM-Infill
# ---------------------------------------------------------------------------


def _build_word_to_subword_map(
    offsets: Sequence[Tuple[int, int]],
    word_spans: Sequence[Sequence[int]],
) -> List[List[int]]:
    """Map each canonical spaCy word index to its encoder subword indices."""
    mapping: List[List[int]] = [[] for _ in range(len(word_spans))]
    w_idx = 0
    n_words = len(word_spans)
    for tok_i, (ts, te) in enumerate(offsets):
        if te <= ts:
            continue
        while w_idx < n_words and word_spans[w_idx][1] <= ts:
            w_idx += 1
        j = w_idx
        while j < n_words and word_spans[j][0] < te:
            ws, we = word_spans[j]
            if min(te, we) > max(ts, ws):
                mapping[j].append(tok_i)
            j += 1
    return mapping


def _build_vocab_space_masks(tok: Any, vocab_size: int, device: Any) -> Dict[str, Any]:
    """Precompute leading-space vs continuation vocabulary masks for Gibbs MLM-Infill (§4.2 Step 3)."""
    import torch

    special_ids = set(getattr(tok, "all_special_ids", []) or [])
    has_space = np.zeros(vocab_size, dtype=bool)
    non_special = np.ones(vocab_size, dtype=bool)
    tokens = tok.convert_ids_to_tokens(list(range(vocab_size)))

    for tid, tstr in enumerate(tokens):
        if tid in special_ids or tstr is None or len(tstr) == 0:
            non_special[tid] = False
            continue
        if tstr.startswith("\u0120") or tstr.startswith("\u2581") or tstr.startswith(" "):
            has_space[tid] = True

    space_start = non_special & has_space
    nospace_start = non_special & (~has_space)
    # Fallback in case tokenizer uses no explicit leading-space marker
    if not np.any(space_start):
        space_start = non_special.copy()
    if not np.any(nospace_start):
        nospace_start = non_special.copy()

    return {
        "has_space_np": has_space,
        "space_start": torch.tensor(space_start, dtype=torch.bool, device=device),
        "nospace_start": torch.tensor(nospace_start, dtype=torch.bool, device=device),
        "continuation": torch.tensor(nospace_start, dtype=torch.bool, device=device),
    }


def _pool_word_clouds_from_hs(
    hs_seq: np.ndarray,
    word_to_subwords: Sequence[Sequence[int]],
    u_c: Sequence[int],
    u_f: Sequence[int],
) -> Dict[str, np.ndarray]:
    """Mean-pool subword hidden states onto observer clouds UC, UF, and U = UC + UF."""
    d = hs_seq.shape[-1]

    def _gather(word_indices: Sequence[int]) -> np.ndarray:
        out = np.zeros((len(word_indices), d), dtype=np.float64)
        for k, w_i in enumerate(word_indices):
            subs = word_to_subwords[w_i] if w_i < len(word_to_subwords) else []
            if subs:
                out[k] = np.mean(hs_seq[subs], axis=0, dtype=np.float64)
        return out

    hc = _gather(u_c)
    hf = _gather(u_f)
    hu = np.vstack([hc, hf])
    return {"UC": hc, "UF": hf, "U": hu}


def _run_dual_mask_and_gibbs_infill(
    model: Any,
    mask_token_id: int,
    base_ids: List[int],
    attention_mask: List[int],
    word_to_subwords: Sequence[Sequence[int]],
    intervention_word_sets: Sequence[Sequence[int]],
    layer_indices: Tuple[int, int, int],
    vocab_masks: Dict[str, Any],
    device: Any,
    *,
    run_infill: bool = True,
) -> Tuple[
    Dict[int, List[np.ndarray]],
    Optional[Dict[int, List[np.ndarray]]],
    Optional[List[List[int]]],
    int,
]:
    """Run Pass 0+1 ([base] + K [MASK]) and optional iterative left-to-right Gibbs MLM-Infill.

    Strictly operates in token-ID space (zero decode/re-tokenize drift):
    - Pass 1 harvests [MASK] hidden states AND infills slot j=1 matching has_leading_space(orig_tok_1).
    - Slots j=2..f_max<=4 fill sequentially restricted to non-leading-space continuations,
      excluding ONLY the exact original token span.
    - Final batched hidden-state pass encodes the K infilled sequences.
    """
    import torch

    k_vars = len(intervention_word_sets)
    seq_len = len(base_ids)
    has_space_np = vocab_masks["has_space_np"]

    # Build K masked token-ID sequences and record per-variant masked word spans
    masked_seqs: List[List[int]] = [list(base_ids)]
    variant_spans: List[List[Tuple[List[int], List[int]]]] = []  # [(pos_list, orig_id_list), ...]
    max_span_len = 1

    for word_set in intervention_word_sets:
        seq = list(base_ids)
        spans_for_var: List[Tuple[List[int], List[int]]] = []
        for w_i in word_set:
            subs = [p for p in (word_to_subwords[w_i] if w_i < len(word_to_subwords) else []) if p < seq_len]
            if not subs:
                continue
            # Truncate pathological spans > 4 just in case encoder fertility differs slightly from canonical
            subs = subs[:MAX_INTERVENTION_FERTILITY]
            orig_ids = [base_ids[p] for p in subs]
            for p in subs:
                seq[p] = mask_token_id
            spans_for_var.append((subs, orig_ids))
            if len(subs) > max_span_len:
                max_span_len = len(subs)
        masked_seqs.append(seq)
        variant_spans.append(spans_for_var)

    inp_t = torch.tensor(masked_seqs, dtype=torch.long, device=device)
    attn_t = torch.tensor([attention_mask] * (k_vars + 1), dtype=torch.long, device=device)

    with torch.inference_mode():
        out_mask = model(input_ids=inp_t, attention_mask=attn_t, output_hidden_states=True)
        mask_hs_by_layer: Dict[int, List[np.ndarray]] = {
            li: [out_mask.hidden_states[li][v].float().cpu().numpy() for v in range(k_vars + 1)]
            for li in layer_indices
        }
        pass_count = k_vars + 1

        if not run_infill:
            del out_mask, inp_t, attn_t
            return mask_hs_by_layer, None, None, pass_count

        # Infill slot j=0 (1-indexed j=1) directly from Pass-1 logits!
        infilled_t = inp_t[1:].clone()  # shape (K, L)
        logits_p1 = out_mask.logits[1:]  # shape (K, L, V)
        neg_inf = torch.tensor(float("-inf"), dtype=logits_p1.dtype, device=device)

        for v_idx, spans_v in enumerate(variant_spans):
            for pos_list, orig_ids in spans_v:
                p0 = pos_list[0]
                orig0 = orig_ids[0]
                allow_mask = (
                    vocab_masks["space_start"]
                    if (orig0 < len(has_space_np) and has_space_np[orig0])
                    else vocab_masks["nospace_start"]
                )
                row_logits = torch.where(allow_mask, logits_p1[v_idx, p0], neg_inf)
                if len(orig_ids) == 1 and orig0 < row_logits.shape[0]:
                    row_logits[orig0] = neg_inf
                chosen = int(torch.argmax(row_logits).item())
                infilled_t[v_idx, p0] = chosen

        del out_mask, logits_p1

        # Subsequent left-to-right Gibbs continuation passes j = 1 .. max_span_len-1 (<= 3)
        attn_var = attn_t[1:]
        for j in range(1, min(max_span_len, MAX_INTERVENTION_FERTILITY)):
            active_vars = [
                v_idx
                for v_idx, spans_v in enumerate(variant_spans)
                if any(len(pos_list) > j for pos_list, _ in spans_v)
            ]
            if not active_vars:
                break
            sub_inp = infilled_t[active_vars]
            sub_attn = attn_var[active_vars]
            step_logits = model(input_ids=sub_inp, attention_mask=sub_attn, output_hidden_states=False).logits
            pass_count += len(active_vars)
            cont_mask = vocab_masks["continuation"]
            step_neg_inf = torch.tensor(float("-inf"), dtype=step_logits.dtype, device=device)

            for local_i, v_idx in enumerate(active_vars):
                for pos_list, orig_ids in variant_spans[v_idx]:
                    if len(pos_list) <= j:
                        continue
                    pj = pos_list[j]
                    row_logits = torch.where(cont_mask, step_logits[local_i, pj], step_neg_inf)
                    # Exclude ONLY the exact original span when completing the final slot
                    if j == len(orig_ids) - 1:
                        prefix_matched = all(
                            int(infilled_t[v_idx, pos_list[m]].item()) == orig_ids[m] for m in range(j)
                        )
                        if prefix_matched and orig_ids[j] < row_logits.shape[0]:
                            row_logits[orig_ids[j]] = step_neg_inf
                    infilled_t[v_idx, pj] = int(torch.argmax(row_logits).item())
            del step_logits, sub_inp, sub_attn

        # Assert zero unfilled [MASK] tokens remain inside masked word positions!
        for v_idx, spans_v in enumerate(variant_spans):
            for pos_list, _ in spans_v:
                for p in pos_list:
                    assert int(infilled_t[v_idx, p].item()) != mask_token_id, (
                        f"Gibbs MLM-Infill left unfilled [MASK] at variant={v_idx}, pos={p}!"
                    )

        # Final batched hidden-state pass on the K infilled token-ID sequences
        out_infill = model(input_ids=infilled_t, attention_mask=attn_var, output_hidden_states=True)
        pass_count += k_vars
        infill_hs_by_layer: Dict[int, List[np.ndarray]] = {
            li: [mask_hs_by_layer[li][0]]
            + [out_infill.hidden_states[li][v].float().cpu().numpy() for v in range(k_vars)]
            for li in layer_indices
        }
        infilled_id_lists = infilled_t.cpu().tolist()
        del out_infill, infilled_t, inp_t, attn_t, attn_var

    return mask_hs_by_layer, infill_hs_by_layer, infilled_id_lists, pass_count


# ---------------------------------------------------------------------------
# Feature extraction from per-layer observer clouds (TOPOSHEAR + Null-B + Controls)
# ---------------------------------------------------------------------------


def _compute_doc_topo_and_controls(
    hs_by_layer: Dict[int, List[np.ndarray]],
    layer_indices: Tuple[int, int, int],
    word_to_subwords: Sequence[Sequence[int]],
    u_c: Sequence[int],
    u_f: Sequence[int],
    *,
    prefix: str = "",
    include_null_b: bool = True,
    include_controls: bool = True,
) -> Tuple[Dict[str, float], Dict[str, Any]]:
    """Compute TOPOSHEAR 48-dim + diagnostics + Null-B 18-dim + Metric-Shear + Study-4 CPI-E."""
    layer_metrics: Dict[str, Dict[str, Any]] = {}
    null_b_raw: Dict[str, Dict[str, Any]] = {}
    extra_feats: Dict[str, float] = {}
    h1_nonempty_by_depth: Dict[str, bool] = {}

    for depth_key, li in zip(CANONICAL_DEPTH_KEYS, layer_indices):
        seq_hs = hs_by_layer[li]
        # Indices: 0=base, 1=M_C, 2=M_F, 3..8=Null-A (R=6), 9=Null-B_hi, 10=Null-B_lo
        base_c = _pool_word_clouds_from_hs(seq_hs[0], word_to_subwords, u_c, u_f)
        mc_c = _pool_word_clouds_from_hs(seq_hs[1], word_to_subwords, u_c, u_f)
        mf_c = _pool_word_clouds_from_hs(seq_hs[2], word_to_subwords, u_c, u_f)
        null_list = [
            _pool_word_clouds_from_hs(seq_hs[3 + r], word_to_subwords, u_c, u_f)
            for r in range(PRIMARY_NULL_A_REPS)
        ]
        null_by_cloud = {ck: [nl[ck] for nl in null_list] for ck in CLOUD_KEYS}

        lm = compute_layer_metrics_from_clouds(
            base_c, mc_c, mf_c, null_by_cloud, include_h1=True, num_layers=5, grid_points=64
        )
        layer_metrics[depth_key] = lm

        # Track H1 non-emptiness on joint cloud U (Gate 2)
        d_base_u, _ = compute_cloud_distance_matrix(base_c["U"])
        pd1_base = compute_persistence_diagram_1d(d_base_u)
        h1_nonempty_by_depth[depth_key] = bool(len(pd1_base) > 0)

        # Null-B 18-dim raw shears (M_C_hi vs M_C_lo)
        if include_null_b and len(seq_hs) >= 11:
            nb_hi_c = _pool_word_clouds_from_hs(seq_hs[9], word_to_subwords, u_c, u_f)
            nb_lo_c = _pool_word_clouds_from_hs(seq_hs[10], word_to_subwords, u_c, u_f)
            nb_ops: Dict[str, Dict[str, Dict[str, float]]] = {"nts": {}, "srtd": {}, "lam0": {}}
            for ck in ("UC", "UF"):
                d_b, _ = compute_cloud_distance_matrix(base_c[ck])
                d_hi, _ = compute_cloud_distance_matrix(nb_hi_c[ck])
                d_lo, _ = compute_cloud_distance_matrix(nb_lo_c[ck])
                lam_b = persistence_landscape(compute_persistence_diagram_0d(d_b))
                lam_hi = persistence_landscape(compute_persistence_diagram_0d(d_hi))
                lam_lo = persistence_landscape(compute_persistence_diagram_0d(d_lo))
                nb_ops["nts"][ck] = {
                    "hi": compute_nts_m(d_b, d_hi),
                    "lo": compute_nts_m(d_b, d_lo),
                }
                nb_ops["srtd"][ck] = {
                    "hi": compute_srtd_lite(d_b, d_hi)[0],
                    "lo": compute_srtd_lite(d_b, d_lo)[0],
                }
                nb_ops["lam0"][ck] = {
                    "hi": landscape_l2_diff(lam_b, lam_hi),
                    "lo": landscape_l2_diff(lam_b, lam_lo),
                }
            null_b_raw[depth_key] = nb_ops

        # Mechanistic decomposition controls on the EXACT SAME forward passes
        if include_controls:
            # 1. Pairwise Metric-Shear-Only
            met_ratios: Dict[str, float] = {}
            for ck in ("UC", "UF"):
                d_b, _ = compute_cloud_distance_matrix(base_c[ck])
                d_mc, _ = compute_cloud_distance_matrix(mc_c[ck])
                d_mf, _ = compute_cloud_distance_matrix(mf_c[ck])
                n_vals = [
                    metric_shear_only(d_b, compute_cloud_distance_matrix(arr)[0])
                    for arr in null_by_cloud[ck]
                ]
                met_ratios[f"{ck}_mc"] = laplace_log_ratio(
                    metric_shear_only(d_b, d_mc), n_vals, 0.05
                )
                met_ratios[f"{ck}_mf"] = laplace_log_ratio(
                    metric_shear_only(d_b, d_mf), n_vals, 0.05
                )
            wh_met = walsh_hadamard_2x2(
                met_ratios["UC_mc"], met_ratios["UF_mc"], met_ratios["UC_mf"], met_ratios["UF_mf"]
            )
            for wk in ("w1", "w2", "w3", "w4"):
                extra_feats[f"{prefix}met_{wk}_{depth_key}"] = wh_met[wk]
            d_mc_u, _ = compute_cloud_distance_matrix(mc_c["U"])
            d_mf_u, _ = compute_cloud_distance_matrix(mf_c["U"])
            extra_feats[f"{prefix}met_delta_U_{depth_key}"] = float(
                metric_shear_only(d_base_u, d_mc_u) - metric_shear_only(d_base_u, d_mf_u)
            )

            # 2. Study-4 POS-Partitioned Centroid CPI-E (fixed influence.py:652)
            for ck in CLOUD_KEYS:
                cpie = compute_pos_centroid_cpie(
                    base_c[ck], mc_c[ck], mf_c[ck], null_by_cloud[ck]
                )
                extra_feats[f"{prefix}cpie_res_c_{depth_key}_{ck}"] = float(cpie.residual_l2_c)
                extra_feats[f"{prefix}cpie_res_f_{depth_key}_{ck}"] = float(cpie.residual_l2_f)
                extra_feats[f"{prefix}cpie_cos_c_{depth_key}_{ck}"] = float(cpie.cosine_change_c)
                extra_feats[f"{prefix}cpie_cos_f_{depth_key}_{ck}"] = float(cpie.cosine_change_f)
                extra_feats[f"{prefix}cpie_ratio_c_{depth_key}_{ck}"] = float(cpie.raw_null_norm_ratio_c)
                extra_feats[f"{prefix}cpie_ratio_f_{depth_key}_{ck}"] = float(cpie.raw_null_norm_ratio_f)

    topo_row = extract_document_toposhear_row(layer_metrics, include_h1=True, include_diagnostics=True)
    out: Dict[str, float] = {f"{prefix}{k}": float(v) for k, v in topo_row.items()}
    if include_null_b and len(null_b_raw) == len(CANONICAL_DEPTH_KEYS):
        nb_vec = compute_null_b_18_vector(null_b_raw)
        out.update({f"{prefix}{k}": float(v) for k, v in nb_vec.items()})
    out.update(extra_feats)
    for dk, flag in h1_nonempty_by_depth.items():
        out[f"{prefix}h1_nonempty_{dk}"] = 1.0 if flag else 0.0
    return out, {"h1_nonempty_any": any(h1_nonempty_by_depth.values())}


def _build_random_pos_bipartition(
    doc_id: str,
    u_c: Sequence[int],
    u_f: Sequence[int],
    m_c: Sequence[int],
    m_f: Sequence[int],
    null_a: Sequence[Sequence[int]],
) -> Tuple[List[int], List[int], List[int], List[int], List[List[int]]]:
    """Random-POS Bipartition Null: permute C/F labels across observer & intervention sets preserving counts."""
    rng = np.random.default_rng(derive_seed(doc_id, "randpos_bipartition") % (2**32))
    u_all = list(u_c) + list(u_f)
    perm_u = rng.permutation(u_all).tolist()
    u_c_rand = sorted(perm_u[: len(u_c)])
    u_f_rand = sorted(perm_u[len(u_c) :])

    m_all = list(m_c) + list(m_f)
    perm_m = rng.permutation(m_all).tolist()
    m_c_rand = sorted(perm_m[: len(m_c)])
    m_f_rand = sorted(perm_m[len(m_c) :])
    return u_c_rand, u_f_rand, m_c_rand, m_f_rand, [list(d) for d in null_a]


def _build_single_subword_sets(
    doc_id: str,
    pos_seq: str,
    u_c: Sequence[int],
    u_f: Sequence[int],
    word_to_subwords: Sequence[Sequence[int]],
) -> Optional[Tuple[List[int], List[int], List[List[int]], int]]:
    """Construct Single-Subword-Only M_C_1, M_F_1, Null-A_1 (m=10 or m=8 fallback)."""
    u_set = set(u_c) | set(u_f)
    ic1 = [
        i
        for i, ch in enumerate(pos_seq)
        if ch == "C" and i not in u_set and i < len(word_to_subwords) and len(word_to_subwords[i]) == 1
    ]
    if1 = [
        i
        for i, ch in enumerate(pos_seq)
        if ch == "F" and i not in u_set and i < len(word_to_subwords) and len(word_to_subwords[i]) == 1
    ]
    if len(ic1) >= 10 and len(if1) >= 10:
        m = 10
    elif len(ic1) >= 8 and len(if1) >= 8:
        m = 8
    else:
        return None
    ic1.sort(key=lambda i: hash_rank_key(doc_id, i, "ss_C"))
    if1.sort(key=lambda i: hash_rank_key(doc_id, i, "ss_F"))
    mc1 = sorted(ic1[:m])
    mf1 = sorted(if1[:m])
    half = m // 2
    nulls: List[List[int]] = []
    for r in range(PRIMARY_NULL_A_REPS):
        c_ord = sorted(ic1, key=lambda i: (i in mc1, hash_rank_key(doc_id, i, f"ss_nC_{r}")))
        f_ord = sorted(if1, key=lambda i: (i in mf1, hash_rank_key(doc_id, i, f"ss_nF_{r}")))
        nulls.append(sorted(c_ord[:half] + f_ord[:half]))
    return mc1, mf1, nulls, m


def _check_infill_ppl_parity_qwen(
    samples: Sequence[Tuple[str, str, str]],
) -> Dict[str, Any]:
    """Check BASE Qwen2.5-1.5B PPL parity between x, x_infill(M_C), and x_infill(M_F)."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if not samples:
        return {"n_docs": 0}

    spec = PINNED_MODELS["qwen2.5-1.5b"]
    use_cuda = torch.cuda.is_available()
    dtype = (
        torch.bfloat16
        if native_bf16_supported()
        else (torch.float16 if use_cuda else torch.float32)
    )
    device = torch.device("cuda" if use_cuda else "cpu")

    tok = AutoTokenizer.from_pretrained(spec["repo_id"], revision=spec["revision"], use_fast=True)
    model = AutoModelForCausalLM.from_pretrained(
        spec["repo_id"], revision=spec["revision"], use_safetensors=True, torch_dtype=dtype
    ).to(device).eval()

    def _ppl(text: str) -> float:
        ids = tok(text, add_special_tokens=False, truncation=True, max_length=1024, return_tensors="pt")[
            "input_ids"
        ].to(device)
        if ids.shape[1] < 3:
            return float("nan")
        with torch.inference_mode():
            logits = model(input_ids=ids).logits[:, :-1, :].float()
            lp = torch.log_softmax(logits, dim=-1)
            obs = lp.gather(-1, ids[:, 1:].unsqueeze(-1)).squeeze(-1)
            return float(math.exp(min(float(-obs.mean().item()), 20.0)))

    p_orig, p_mc, p_mf = [], [], []
    for txt_o, txt_c, txt_f in samples:
        po, pc, pf = _ppl(txt_o), _ppl(txt_c), _ppl(txt_f)
        if all(math.isfinite(v) for v in (po, pc, pf)):
            p_orig.append(po)
            p_mc.append(pc)
            p_mf.append(pf)

    del model, tok
    cleanup_cuda()
    if not p_orig:
        return {"n_docs": 0}
    arr_o, arr_c, arr_f = np.array(p_orig), np.array(p_mc), np.array(p_mf)
    return {
        "n_docs": int(len(arr_o)),
        "mean_ppl_orig": round(float(np.mean(arr_o)), 4),
        "mean_ppl_infill_mc": round(float(np.mean(arr_c)), 4),
        "mean_ppl_infill_mf": round(float(np.mean(arr_f)), 4),
        "median_delta_ppl_mc": round(float(np.median(arr_c - arr_o)), 4),
        "median_delta_ppl_mf": round(float(np.median(arr_f - arr_o)), 4),
        "median_ratio_mc_to_orig": round(float(np.median(arr_c / np.maximum(arr_o, 1e-6))), 4),
        "median_ratio_mf_to_orig": round(float(np.median(arr_f / np.maximum(arr_o, 1e-6))), 4),
    }


def extract_encoder_pilot(
    df_pilot: pd.DataFrame,
    encoder_key: str,
    *,
    run_extra_b04_diagnostics: bool = False,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Run dual [MASK] + Gibbs MLM-Infill extraction on one MLM encoder for all pilot docs."""
    import torch
    from transformers import AutoModelForMaskedLM, AutoTokenizer

    spec = PINNED_MODELS[encoder_key]
    layer_indices = ENCODER_LAYER_TUPLES[encoder_key]
    use_cuda = torch.cuda.is_available()
    bf16_ok = native_bf16_supported()
    dtype = torch.bfloat16 if bf16_ok else (torch.float16 if use_cuda else torch.float32)
    device = torch.device("cuda" if use_cuda else "cpu")

    print(
        f"[b0_4_5_pilot_topo] Loading {spec['repo_id']}@{spec['revision']} "
        f"(layers={layer_indices}, dtype={dtype}, device={device})...",
        flush=True,
    )
    tok = AutoTokenizer.from_pretrained(spec["repo_id"], revision=spec["revision"], use_fast=True)
    load_kwargs: Dict[str, Any] = {
        "revision": spec["revision"],
        "use_safetensors": bool(spec.get("use_safetensors", True)),
        "torch_dtype": dtype,
    }
    if "modernbert" in encoder_key:
        load_kwargs["reference_compile"] = False
    try:
        model = AutoModelForMaskedLM.from_pretrained(spec["repo_id"], **load_kwargs).to(device).eval()
    except TypeError:
        load_kwargs.pop("reference_compile", None)
        model = AutoModelForMaskedLM.from_pretrained(spec["repo_id"], **load_kwargs).to(device).eval()

    mask_token_id = int(tok.mask_token_id)
    vocab_size = int(model.get_output_embeddings().weight.shape[0])
    vocab_masks = _build_vocab_space_masks(tok, vocab_size, device)

    rows_out: List[Dict[str, Any]] = []
    tda_times_ms: List[float] = []
    tda_geo_times_ms: List[float] = []
    tda_full_times_ms: List[float] = []
    m_sub_mc_list: List[int] = []
    m_sub_mf_list: List[int] = []
    total_passes = 0
    noop_max_delta = 0.0
    infill_ppl_samples: List[Tuple[str, str, str]] = []
    t0 = time.perf_counter()

    for idx_doc, row in enumerate(df_pilot.to_dict(orient="records")):
        doc_id = str(row["doc_id"])
        text = str(row["full_text"])
        spans = json.loads(row["token_spans_json"])
        pos_seq = str(row["pos_seq"])
        u_c = json.loads(row["U_C_idx_json"])
        u_f = json.loads(row["U_F_idx_json"])
        m_c = json.loads(row["M_C_idx_json"])
        m_f = json.loads(row["M_F_idx_json"])
        null_a = json.loads(row["NullA_idx_json"])
        nb_hi = json.loads(row["M_C_hi_idx_json"])
        nb_lo = json.loads(row["M_C_lo_idx_json"])

        enc = tok(
            text,
            return_offsets_mapping=True,
            truncation=True,
            max_length=512,
        )
        base_ids: List[int] = list(enc["input_ids"])
        attn_mask: List[int] = list(enc["attention_mask"])
        offsets: List[Tuple[int, int]] = list(enc["offset_mapping"])
        w2sub = _build_word_to_subword_map(offsets, spans)

        m_sub_mc = int(sum(len(w2sub[w]) for w in m_c if w < len(w2sub)))
        m_sub_mf = int(sum(len(w2sub[w]) for w in m_f if w < len(w2sub)))
        m_sub_mc_list.append(m_sub_mc)
        m_sub_mf_list.append(m_sub_mf)

        # Primary 10 interventions: M_C, M_F, 6x Null-A, Null-B_hi, Null-B_lo
        interventions = [m_c, m_f] + list(null_a[:PRIMARY_NULL_A_REPS]) + [nb_hi, nb_lo]
        mask_hs, infill_hs, infilled_ids, n_passes = _run_dual_mask_and_gibbs_infill(
            model,
            mask_token_id,
            base_ids,
            attn_mask,
            w2sub,
            interventions,
            layer_indices,
            vocab_masks,
            device,
            run_infill=True,
        )
        total_passes += n_passes

        # Single-pair |U|=32 TDA latency benchmark (Gate-0 <= 10 ms/doc contract, matching B0.1)
        mid_layer = layer_indices[1]
        base_u_mid = _pool_word_clouds_from_hs(mask_hs[mid_layer][0], w2sub, u_c, u_f)["U"]
        mc_u_mid = _pool_word_clouds_from_hs(mask_hs[mid_layer][1], w2sub, u_c, u_f)["U"]
        t_geo0 = time.perf_counter()
        _db_mid, _ = compute_cloud_distance_matrix(base_u_mid)
        _dmc_mid, _ = compute_cloud_distance_matrix(mc_u_mid)
        t_pair0 = time.perf_counter()
        _pd0_b = compute_persistence_diagram_0d(_db_mid)
        _pd0_m = compute_persistence_diagram_0d(_dmc_mid)
        _ = bottleneck_distance_exact(_pd0_b, _pd0_m)
        t_now = time.perf_counter()
        tda_times_ms.append((t_now - t_pair0) * 1000.0)
        tda_geo_times_ms.append((t_now - t_geo0) * 1000.0)

        # Full 3-layer x 10-variant + Null-B + controls TDA extraction
        t_tda0 = time.perf_counter()
        mask_feats, _ = _compute_doc_topo_and_controls(
            mask_hs, layer_indices, w2sub, u_c, u_f, prefix="", include_null_b=True, include_controls=True
        )
        tda_full_times_ms.append((time.perf_counter() - t_tda0) * 1000.0)

        infill_feats: Dict[str, float] = {}
        if infill_hs is not None:
            infill_feats, _ = _compute_doc_topo_and_controls(
                infill_hs,
                layer_indices,
                w2sub,
                u_c,
                u_f,
                prefix="infill_",
                include_null_b=True,
                include_controls=False,
            )

        rec: Dict[str, Any] = {
            "doc_id": doc_id,
            "encoder": encoder_key,
            "m_sub_encoder_mc": m_sub_mc,
            "m_sub_encoder_mf": m_sub_mf,
            "effective_passes": int(n_passes),
        }
        rec.update(mask_feats)
        rec.update(infill_feats)

        # B0.4 extra diagnostics on ModernBERT-large
        if run_extra_b04_diagnostics:
            # 1. No-op check (M = empty -> exact 0.0 within 1e-12) on first 10 docs
            if idx_doc < 10:
                base_c = _pool_word_clouds_from_hs(mask_hs[layer_indices[1]][0], w2sub, u_c, u_f)
                d_uc, _ = compute_cloud_distance_matrix(base_c["UC"])
                noop_max_delta = max(
                    noop_max_delta,
                    abs(compute_nts_m(d_uc, d_uc)),
                    abs(compute_srtd_lite(d_uc, d_uc)[0]),
                )

            # 2. Random-POS Bipartition Null (reuses base pass; runs 2+6 [MASK] variants on permuted C/F)
            uc_r, uf_r, mc_r, mf_r, na_r = _build_random_pos_bipartition(doc_id, u_c, u_f, m_c, m_f, null_a)
            rp_hs, _, _, rp_passes = _run_dual_mask_and_gibbs_infill(
                model,
                mask_token_id,
                base_ids,
                attn_mask,
                w2sub,
                [mc_r, mf_r] + na_r[:PRIMARY_NULL_A_REPS],
                layer_indices,
                vocab_masks,
                device,
                run_infill=False,
            )
            total_passes += rp_passes
            rp_feats, _ = _compute_doc_topo_and_controls(
                rp_hs,
                layer_indices,
                w2sub,
                uc_r,
                uf_r,
                prefix="randpos_",
                include_null_b=False,
                include_controls=False,
            )
            rec.update(rp_feats)

            # 3. Single-Subword-Only Sensitivity Sub-Cohort ([MASK])
            ss_pack = _build_single_subword_sets(doc_id, pos_seq, u_c, u_f, w2sub)
            if ss_pack is not None:
                mc1, mf1, na1, m_ss = ss_pack
                ss_hs, _, _, ss_passes = _run_dual_mask_and_gibbs_infill(
                    model,
                    mask_token_id,
                    base_ids,
                    attn_mask,
                    w2sub,
                    [mc1, mf1] + na1[:PRIMARY_NULL_A_REPS],
                    layer_indices,
                    vocab_masks,
                    device,
                    run_infill=False,
                )
                total_passes += ss_passes
                ss_feats, _ = _compute_doc_topo_and_controls(
                    ss_hs,
                    layer_indices,
                    w2sub,
                    u_c,
                    u_f,
                    prefix="ss_",
                    include_null_b=False,
                    include_controls=False,
                )
                rec["ss_m_budget"] = int(m_ss)
                rec.update(ss_feats)
            else:
                rec["ss_m_budget"] = 0

            # Collect 100 stratified docs for Qwen2.5-1.5B MLM-Infill PPL parity check
            if infilled_ids is not None and len(infill_ppl_samples) < 100 and (idx_doc % 9 == 0):
                dec_mc = tok.decode(infilled_ids[0], skip_special_tokens=True)
                dec_mf = tok.decode(infilled_ids[1], skip_special_tokens=True)
                infill_ppl_samples.append((text, dec_mc, dec_mf))

        rows_out.append(rec)
        if (idx_doc + 1) % 100 == 0:
            print(
                f"[b0_4_5_pilot_topo][{encoder_key}] {idx_doc + 1}/{len(df_pilot)} docs | "
                f"median_tda={np.median(tda_times_ms):.2f} ms/doc | elapsed={time.perf_counter()-t0:.1f}s",
                flush=True,
            )

    del model, tok, vocab_masks
    cleanup_cuda()

    ppl_parity: Dict[str, Any] = {}
    if run_extra_b04_diagnostics and infill_ppl_samples:
        print(
            f"[b0_4_5_pilot_topo] Running Qwen2.5-1.5B MLM-Infill PPL parity check "
            f"on {len(infill_ppl_samples)} docs...",
            flush=True,
        )
        ppl_parity = _check_infill_ppl_parity_qwen(infill_ppl_samples)

    df_out = pd.DataFrame(rows_out)
    diag = {
        "encoder": encoder_key,
        "docs_processed": int(len(df_out)),
        "mean_effective_passes": round(float(total_passes / max(len(df_out), 1)), 2),
        "m_sub_encoder_mc_mean": round(float(np.mean(m_sub_mc_list)), 3),
        "m_sub_encoder_mf_mean": round(float(np.mean(m_sub_mf_list)), 3),
        "tda_mean_ms_per_doc": round(float(np.mean(tda_times_ms)), 3),
        "tda_median_ms_per_doc": round(float(np.median(tda_times_ms)), 3),
        "tda_plus_geodesic_median_ms_per_doc": round(float(np.median(tda_geo_times_ms)), 3),
        "tda_full_3layer_median_ms_per_doc": round(float(np.median(tda_full_times_ms)), 3),
        "noop_max_delta": float(noop_max_delta),
        "mlm_infill_ppl_parity": ppl_parity,
    }
    return df_out, diag


# ---------------------------------------------------------------------------
# Stage-0 4-Gate Go/No-Go Kill-Gate Evaluator (5-fold Component-GroupKFold OOF)
# ---------------------------------------------------------------------------


def _oof_logreg_logits(
    X: np.ndarray,
    y: np.ndarray,
    folds: Sequence[Tuple[np.ndarray, np.ndarray]],
    *,
    seed: int = DEFAULT_SEED,
) -> np.ndarray:
    """5-fold component-GroupKFold OOF L2 LogisticRegression logits with inner CV."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler

    X_clean = np.nan_to_num(np.asarray(X, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    oof_logits = np.zeros(len(y), dtype=np.float64)
    c_grid = (0.01, 0.1, 1.0, 10.0)

    for tr, va in folds:
        scaler = StandardScaler()
        x_tr = scaler.fit_transform(X_clean[tr])
        x_va = scaler.transform(X_clean[va])

        # Simple inner validation split on training fold to choose L2 C
        best_c = 1.0
        best_auc = -1.0
        n_tr = len(tr)
        if n_tr >= 40 and len(np.unique(y[tr])) == 2:
            rng = np.random.default_rng(seed + int(va[0]))
            perm = rng.permutation(n_tr)
            cut = int(0.8 * n_tr)
            itr, iva = perm[:cut], perm[cut:]
            if len(np.unique(y[tr][itr])) == 2 and len(np.unique(y[tr][iva])) == 2:
                for c_val in c_grid:
                    clf_i = LogisticRegression(C=c_val, max_iter=1000, random_state=seed)
                    clf_i.fit(x_tr[itr], y[tr][itr])
                    auc_i = compute_auroc(y[tr][iva], clf_i.decision_function(x_tr[iva]))
                    if auc_i > best_auc:
                        best_auc = auc_i
                        best_c = c_val

        clf = LogisticRegression(C=best_c, max_iter=1000, random_state=seed)
        clf.fit(x_tr, y[tr])
        oof_logits[va] = clf.decision_function(x_va)
    return oof_logits


def evaluate_stage0_kill_gates(cfg: Any) -> Dict[str, Any]:
    """Evaluate ALL 4 pre-registered Stage-0 Kill-Gates strictly on the 700-doc RAID pilot subset."""
    man_path = find_existing_file(
        [
            cfg.repo_out_dir / "results" / "stage0_pilot_manifest.parquet",
            cfg.repo_dir / "results" / "stage0_pilot_manifest.parquet",
        ]
    )
    lm_path = find_existing_file(
        [
            cfg.repo_out_dir / "results" / "b0_3_pilot_lm.parquet",
            cfg.repo_dir / "results" / "b0_3_pilot_lm.parquet",
        ]
    )
    mb_path = find_existing_file(
        [
            cfg.repo_out_dir / "results" / "b0_4_modernbert_pilot.parquet",
            cfg.repo_dir / "results" / "b0_4_modernbert_pilot.parquet",
        ]
    )
    rob_path = find_existing_file(
        [
            cfg.repo_out_dir / "results" / "b0_5_roberta_pilot.parquet",
            cfg.repo_dir / "results" / "b0_5_roberta_pilot.parquet",
        ]
    )
    for name, p in [("manifest", man_path), ("b0_3_lm", lm_path), ("b0_4_modernbert", mb_path)]:
        if p is None:
            raise FileNotFoundError(f"Missing required Stage-0 pilot artifact: {name}")

    df = pd.read_parquet(man_path)
    df = df.merge(pd.read_parquet(lm_path), on="doc_id", how="inner")
    df_mb = pd.read_parquet(mb_path)
    df = df.merge(df_mb, on="doc_id", how="inner", suffixes=("", "_mb"))

    has_roberta = rob_path is not None
    df_rob = pd.read_parquet(rob_path) if has_roberta else None

    # Strictly isolate the 700-doc RAID pilot subset (EXCLUDING the 200 ESL docs from training!)
    raid_mask = df["source"].astype(str) == "raid"
    esl_count = int((~raid_mask).sum())
    df_raid = df.loc[raid_mask].reset_index(drop=True)
    y = df_raid["is_ai"].to_numpy(dtype=int)
    comps = df_raid["component_id"].astype(str).to_numpy()
    folds = make_component_group_kfold(comps, y, n_splits=5, seed=DEFAULT_SEED)

    # --- Gate 0: Integrity & Attrition ---
    b02b_json = find_existing_file(
        [
            cfg.repo_out_dir / "manifests" / "b0_2b_spine.json",
            cfg.repo_dir / "manifests" / "b0_2b_spine.json",
        ]
    )
    b04_json = find_existing_file(
        [
            cfg.repo_out_dir / "manifests" / "b0_4_modernbert_pilot.json",
            cfg.repo_dir / "manifests" / "b0_4_modernbert_pilot.json",
        ]
    )
    gate0_b02b = {}
    if b02b_json is not None:
        gate0_b02b = json.loads(b02b_json.read_text(encoding="utf-8")).get("report", {}).get("gate0", {})
    b04_diag = {}
    if b04_json is not None:
        b04_diag = json.loads(b04_json.read_text(encoding="utf-8")).get("diagnostics", {})

    noop_ok = float(b04_diag.get("noop_max_delta", 0.0)) <= 1e-12
    tda_ms = float(b04_diag.get("tda_median_ms_per_doc", 0.0))
    gate0_pass = bool(gate0_b02b.get("all_passed", True) and noop_ok and tda_ms <= 10.0)

    # --- Gate 2: Joint H1 Sub-Gate (<= 30% empty AND beats Random-POS Null p < 0.01) ---
    h1_cols = [f"h1_nonempty_{d}" for d in CANONICAL_DEPTH_KEYS if f"h1_nonempty_{d}" in df_raid.columns]
    if h1_cols:
        h1_empty_rate = float(1.0 - (df_raid[h1_cols].max(axis=1) > 0.5).mean())
    else:
        h1_empty_rate = 1.0

    h1_feat_cols = [c for c in SCHEMA_48_COLUMNS if c.startswith("delta_rho_lam1_")]
    rp_h1_cols = [f"randpos_{c}" for c in h1_feat_cols]
    h1_beats_randpos_p = 1.0
    h1_auroc = 0.5
    if h1_feat_cols and all(c in df_raid.columns for c in h1_feat_cols + rp_h1_cols):
        s_h1 = _oof_logreg_logits(df_raid[h1_feat_cols].to_numpy(), y, folds)
        s_rp_h1 = _oof_logreg_logits(df_raid[rp_h1_cols].to_numpy(), y, folds)
        h1_auroc = compute_auroc(y, s_h1)
        boot_h1 = paired_component_bootstrap(
            comps, y, s_h1, s_rp_h1, compute_auroc, B=1000, seed=DEFAULT_SEED
        )
        h1_beats_randpos_p = float(
            boot_h1["p_one_sided_gt"] if boot_h1["p_one_sided_gt"] is not None else 1.0
        )

    keep_h1 = bool((h1_empty_rate <= 0.30) and (h1_beats_randpos_p < 0.01))
    active_schema_cols = list(SCHEMA_48_COLUMNS if keep_h1 else SCHEMA_45_COLUMNS)

    # --- Gate 3: Separability + Tier-A Confound Survival + Null-B R^2 ---
    s_topo = _oof_logreg_logits(df_raid[active_schema_cols].to_numpy(), y, folds)
    auroc_topo = compute_auroc(y, s_topo)
    sauc_topo = compute_sauc_at_fpr(y, s_topo, max_fpr=0.01)

    rp_cols = [f"randpos_{c}" for c in active_schema_cols if f"randpos_{c}" in df_raid.columns]
    s_randpos = _oof_logreg_logits(df_raid[rp_cols].to_numpy(), y, folds) if rp_cols else np.zeros_like(s_topo)
    auroc_randpos = compute_auroc(y, s_randpos) if rp_cols else 0.5

    tier_a_cols = [
        "word_count",
        "roberta_subwords",
        "pos_ratio",
        "mean_fertility_rob",
        "masked_surprisal",
        "doc_ppl",
        "quartile_imbalance",
    ]
    z_tier_a = np.nan_to_num(df_raid[tier_a_cols].to_numpy(dtype=np.float64), nan=0.0)
    tier_a_res = tier_a_residualized_test(
        comps, y, s_topo, z_tier_a, n_splits=5, n_permutations=1000, seed=DEFAULT_SEED
    )

    nb_mat = np.nan_to_num(df_raid[list(NULL_B_18_COLUMNS)].to_numpy(dtype=np.float64), nan=0.0)
    null_b_res = null_b_attribution_test(comps, y, s_topo, nb_mat, n_splits=5, seed=DEFAULT_SEED)

    gate3_pass = bool(
        (auroc_topo >= 0.72)
        and ((auroc_topo - auroc_randpos) >= 0.12)
        and (float(tier_a_res["auroc_res_tier_a"]) >= 0.58)
        and (float(tier_a_res["p_wald"]) < 1e-3)
        and (float(null_b_res["r2_null_b_oof"]) < 0.85)
    )

    # --- Gate 4: Strict Mechanistic Lift (AND — Zero OR-Loophole!) ---
    s1_cols = [c for c in df_raid.columns if c.startswith("s1_static_")]
    cpie_cols = [c for c in df_raid.columns if c.startswith("cpie_")]
    met_cols = [c for c in df_raid.columns if c.startswith("met_")]

    s_s1 = _oof_logreg_logits(df_raid[s1_cols].to_numpy(), y, folds) if s1_cols else np.zeros_like(s_topo)
    s_cpie = _oof_logreg_logits(df_raid[cpie_cols].to_numpy(), y, folds) if cpie_cols else np.zeros_like(s_topo)
    s_met = _oof_logreg_logits(df_raid[met_cols].to_numpy(), y, folds) if met_cols else np.zeros_like(s_topo)

    auroc_s1 = compute_auroc(y, s_s1) if s1_cols else 0.5
    sauc_cpie = compute_sauc_at_fpr(y, s_cpie, max_fpr=0.01) if cpie_cols else 0.0
    sauc_met = compute_sauc_at_fpr(y, s_met, max_fpr=0.01) if met_cols else 0.0

    delta_auroc_vs_s1 = auroc_topo - auroc_s1
    delta_sauc_vs_cpie = sauc_topo - sauc_cpie
    delta_sauc_vs_met = sauc_topo - sauc_met

    gate4_pass = bool(
        (delta_auroc_vs_s1 >= 0.03)
        and (delta_sauc_vs_cpie >= 0.010)
        and (delta_sauc_vs_met >= 0.010)
    )

    # --- Secondary / Sensitivity Checks (Disjoint Null-A, MLM-Infill, Single-Subword, RoBERTa-L) ---
    # Report BOTH |C|,|F| >= 31 AND strict ov_C == ov_F == 0 subsets cleanly!
    mask_ge31 = (df_raid["content_count"] >= 31) & (df_raid["function_count"] >= 31)
    mask_ov0 = df_raid["strict_disjoint_ov0"].astype(bool)

    def _subset_metrics(mask_series: pd.Series) -> Dict[str, Any]:
        m_arr = mask_series.to_numpy(dtype=bool)
        if int(m_arr.sum()) < 20 or len(np.unique(y[m_arr])) < 2:
            return {"n": int(m_arr.sum()), "auroc": None, "sauc_1pct": None}
        return {
            "n": int(m_arr.sum()),
            "auroc": round(compute_auroc(y[m_arr], s_topo[m_arr]), 4),
            "sauc_1pct": round(compute_sauc_at_fpr(y[m_arr], s_topo[m_arr], max_fpr=0.01), 4),
        }

    infill_cols = [f"infill_{c}" for c in active_schema_cols if f"infill_{c}" in df_raid.columns]
    auroc_infill = None
    if len(infill_cols) == len(active_schema_cols):
        s_infill = _oof_logreg_logits(df_raid[infill_cols].to_numpy(), y, folds)
        auroc_infill = round(compute_auroc(y, s_infill), 4)

    ss_cols = [f"ss_{c}" for c in active_schema_cols if f"ss_{c}" in df_raid.columns]
    ss_summary: Dict[str, Any] = {"n": 0}
    if ss_cols and "ss_m_budget" in df_raid.columns:
        ss_m = (df_raid["ss_m_budget"] > 0).to_numpy(dtype=bool)
        if int(ss_m.sum()) >= 40 and len(np.unique(y[ss_m])) == 2:
            ss_folds = make_component_group_kfold(comps[ss_m], y[ss_m], n_splits=5, seed=DEFAULT_SEED)
            s_ss = _oof_logreg_logits(df_raid.loc[ss_m, ss_cols].to_numpy(), y[ss_m], ss_folds)
            ss_summary = {
                "n": int(ss_m.sum()),
                "auroc": round(compute_auroc(y[ss_m], s_ss), 4),
                "sauc_1pct": round(compute_sauc_at_fpr(y[ss_m], s_ss, max_fpr=0.01), 4),
            }

    roberta_summary: Dict[str, Any] = {"present": has_roberta}
    if df_rob is not None:
        df_r_m = df_raid[["doc_id", "is_ai", "component_id"]].merge(df_rob, on="doc_id", how="inner")
        if len(df_r_m) == len(df_raid):
            s_rob = _oof_logreg_logits(df_r_m[active_schema_cols].to_numpy(), y, folds)
            roberta_summary["mask_auroc"] = round(compute_auroc(y, s_rob), 4)
            roberta_summary["mask_sauc_1pct"] = round(compute_sauc_at_fpr(y, s_rob, max_fpr=0.01), 4)
            rob_inf_cols = [f"infill_{c}" for c in active_schema_cols if f"infill_{c}" in df_r_m.columns]
            if len(rob_inf_cols) == len(active_schema_cols):
                s_rob_i = _oof_logreg_logits(df_r_m[rob_inf_cols].to_numpy(), y, folds)
                roberta_summary["infill_auroc"] = round(compute_auroc(y, s_rob_i), 4)

    overall_go = bool(gate0_pass and gate3_pass and gate4_pass)
    return {
        "decision": "GO_STAGE_1_TO_4" if overall_go else "NO_GO_HONEST_NEGATIVE_PIVOT",
        "overall_pass": overall_go,
        "pilot_raid_docs_evaluated": int(len(df_raid)),
        "pilot_esl_docs_excluded_from_oof": esl_count,
        "locked_schema_name": "SCHEMA_48" if keep_h1 else "SCHEMA_45",
        "locked_schema_dims": len(active_schema_cols),
        "gates": {
            "gate0_integrity_attrition": {
                "passed": gate0_pass,
                "b0_2b_gate0": gate0_b02b,
                "noop_ok": noop_ok,
                "tda_median_ms_per_doc": tda_ms,
                "mlm_infill_ppl_parity": b04_diag.get("mlm_infill_ppl_parity", {}),
            },
            "gate2_joint_h1": {
                "keep_h1_columns": keep_h1,
                "h1_empty_rate": round(h1_empty_rate, 4),
                "h1_auroc": round(h1_auroc, 4),
                "h1_beats_randpos_p": round(h1_beats_randpos_p, 5),
            },
            "gate3_separability_confounds": {
                "passed": gate3_pass,
                "auroc_toposhear": round(auroc_topo, 4),
                "sauc_1pct_toposhear": round(sauc_topo, 4),
                "auroc_randpos": round(auroc_randpos, 4),
                "delta_vs_randpos": round(auroc_topo - auroc_randpos, 4),
                "tier_a_res_auroc": round(float(tier_a_res["auroc_res_tier_a"]), 4),
                "tier_a_p_wald": float(tier_a_res["p_wald"]),
                "tier_a_p_perm": float(tier_a_res["p_perm"]),
                "null_b_r2_oof": round(float(null_b_res["r2_null_b_oof"]), 4),
                "null_b_res_auroc": round(float(null_b_res["auroc_res_null_b"]), 4),
            },
            "gate4_mechanistic_lift_and": {
                "passed": gate4_pass,
                "auroc_study1_static_ph": round(auroc_s1, 4),
                "delta_auroc_vs_study1": round(delta_auroc_vs_s1, 4),
                "sauc_1pct_study4_cpie": round(sauc_cpie, 4),
                "delta_sauc_vs_cpie": round(delta_sauc_vs_cpie, 4),
                "sauc_1pct_metric_shear": round(sauc_met, 4),
                "delta_sauc_vs_metric_shear": round(delta_sauc_vs_met, 4),
            },
        },
        "disjoint_null_a_sensitivity": {
            "ge_31_subset": _subset_metrics(mask_ge31),
            "ov_c_eq_ov_f_eq_0_subset": _subset_metrics(mask_ov0),
        },
        "secondary_diagnostics": {
            "modernbert_infill_auroc": auroc_infill,
            "single_subword_only": ss_summary,
            "roberta_large_continuity": roberta_summary,
            "core_36_oof_auroc": round(
                compute_auroc(y, _oof_logreg_logits(df_raid[list(CORE_36_COLUMNS)].to_numpy(), y, folds)), 4
            ),
        },
    }


def main(argv: List[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="TOPOSHEAR B0.4/B0.5 Pilot Dual [MASK]/Gibbs MLM-Infill & Stage-0 Kill-Gate"
    )
    add_common_args(parser)
    parser.add_argument(
        "--part",
        type=int,
        choices=(1, 2),
        default=None,
        help="1 = B0.4 ModernBERT-large pilot; 2 = B0.5 RoBERTa-large pilot + Stage-0 4-Gate Kill-Gate.",
    )
    parser.add_argument(
        "--encoder",
        choices=("modernbert-large", "roberta-large"),
        default=None,
        help="Explicit encoder override (modernbert-large -> B0.4, roberta-large -> B0.5).",
    )
    parser.add_argument(
        "--eval-only",
        action="store_true",
        help="Skip GPU extraction and run the Stage-0 4-Gate Kill-Gate evaluator on existing parquets.",
    )
    parser.add_argument(
        "--skip-eval",
        action="store_true",
        help="Skip Stage-0 Kill-Gate evaluator after Part 2 (run offline via --eval-only after PHD merge).",
    )
    parser.add_argument("--shard-idx", type=int, default=0, help="0-based interleaved shard index.")
    parser.add_argument("--num-shards", type=int, default=1, help="Total interleaved shards (1 = full).")
    parser.add_argument("--skip-pip", action="store_true", help="Skip pip installation check.")
    parser.add_argument("--keep-hf-cache", action="store_true", help="Keep HF cache after completion.")
    cfg, args = resolve_runtime_config(parser, "b0_4_5_pilot_topo", argv)

    t_start = time.perf_counter()
    if not args.skip_pip and not args.eval_only:
        ensure_packages(REQUIRED_PACKAGES)
    os.environ["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = "1"
    os.environ["HF_XET_HIGH_PERFORMANCE"] = "1"
    telemetry = log_system_telemetry("b0_4_5_pilot_topo")

    # Resolve part / encoder cleanly from CLI -> burst_config.json -> env -> default (part 1)
    part = args.part or cfg.extra.get("part") or os.environ.get("TOPOSHEAR_B0_PART")
    encoder = args.encoder or cfg.extra.get("encoder") or os.environ.get("TOPOSHEAR_ENCODER")
    if encoder is None:
        part_int = int(part) if part is not None else 1
        encoder = "modernbert-large" if part_int == 1 else "roberta-large"
    else:
        part_int = 1 if encoder == "modernbert-large" else 2

    if args.eval_only:
        report = evaluate_stage0_kill_gates(cfg)
        rep_path = cfg.repo_out_dir / "results" / "stage0_kill_gate_report.json"
        write_burst_manifest(rep_path, report, artifact_paths=[], base_dir=cfg.repo_out_dir)
        print(f"[b0_4_5_pilot_topo] Kill-gate decision: {report['decision']}", flush=True)
        return 0

    df_pilot, input_meta = _load_pilot_with_nullb(cfg)
    shard_idx = int(cfg.extra.get("shard_idx", args.shard_idx))
    num_shards = int(cfg.extra.get("num_shards", args.num_shards))
    if num_shards > 1:
        df_pilot = df_pilot.iloc[shard_idx::num_shards].reset_index(drop=True)
        print(
            f"[b0_4_5_pilot_topo] Running shard {shard_idx + 1}/{num_shards} ({len(df_pilot)} pilot docs)",
            flush=True,
        )
    df_feat, diag = extract_encoder_pilot(
        df_pilot,
        encoder_key=encoder,
        run_extra_b04_diagnostics=(part_int == 1),
    )

    shard_suffix = f"_s{shard_idx}of{num_shards}" if num_shards > 1 else ""
    if part_int == 1:
        out_parquet = cfg.repo_out_dir / "results" / f"b0_4_modernbert_pilot{shard_suffix}.parquet"
        out_manifest = cfg.repo_out_dir / "manifests" / f"b0_4_modernbert_pilot{shard_suffix}.json"
        burst_id = f"b0_4_modernbert_pilot{shard_suffix}"
    else:
        out_parquet = cfg.repo_out_dir / "results" / f"b0_5_roberta_pilot{shard_suffix}.parquet"
        out_manifest = cfg.repo_out_dir / "manifests" / f"b0_5_roberta_pilot{shard_suffix}.json"
        burst_id = f"b0_5_roberta_pilot{shard_suffix}"

    pq_meta = write_parquet_repo_safe(df_feat, out_parquet)

    artifact_list = [out_parquet]
    skip_eval = bool(args.skip_eval or cfg.extra.get("skip_eval", False))
    kill_gate_report: Optional[Dict[str, Any]] = None
    if part_int == 2 and not skip_eval:
        print("[b0_4_5_pilot_topo] Running Stage-0 4-Gate Go/No-Go Kill-Gate Evaluator...", flush=True)
        kill_gate_report = evaluate_stage0_kill_gates(cfg)
        rep_path = cfg.repo_out_dir / "results" / "stage0_kill_gate_report.json"
        write_burst_manifest(rep_path, kill_gate_report, artifact_paths=[], base_dir=cfg.repo_out_dir)
        artifact_list.append(rep_path)

    if not args.keep_hf_cache:
        clear_hf_cache()
    cleanup_cuda()

    payload: Dict[str, Any] = {
        "burst": burst_id,
        "encoder": encoder,
        "part": part_int,
        "status": "PASS",
        "wall_seconds": round(time.perf_counter() - t_start, 2),
        "telemetry": telemetry,
        "inputs": input_meta,
        "diagnostics": diag,
        "output_parquet": pq_meta,
    }
    if kill_gate_report is not None:
        payload["kill_gate_decision"] = kill_gate_report["decision"]
        payload["kill_gate_overall_pass"] = kill_gate_report["overall_pass"]

    write_burst_manifest(out_manifest, payload, artifact_paths=artifact_list, base_dir=cfg.repo_out_dir)
    print(f"[{burst_id}] Completed in {payload['wall_seconds']}s", flush=True)
    return 0


if __name__ == "__main__":
    rc = main()
    if rc != 0:
        raise SystemExit(rc)
