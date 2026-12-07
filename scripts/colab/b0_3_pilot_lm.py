#!/usr/bin/env python3
"""Stage-0 Burst B0.3 — Pilot 1.5B Surprisal/Zero-Shot Stack + CPD(k=1) + Dual-Backbone PHD (<= 30 min).

Runs on the component-disjoint 900-doc Stage-0 pilot (SHA-256 verified against
``stage0_pilot_manifest.parquet``):
1. BASE ``Qwen/Qwen2.5-1.5B`` (``8faed761d45a``) + ``Qwen/Qwen2.5-1.5B-Instruct`` (``989aa7980e4c``)
   in ``bf16`` on L4/A100 or ``fp16`` on T4:
   - Token surprisals -> word-level surprisals -> populates ``NullB_idx`` (``M_C_hi``, ``M_C_lo``, ``null_b_m``).
   - ``CPD (k=1)`` strictly on BASE ``Qwen2.5-1.5B`` ONLY via length-1 unique token sequences
     ``[w_{t-1}]`` (``add_special_tokens=False``, ``position_id=0``, sparse ``(w_{t-1}, w_t)`` gather
     < 1 GB RAM).
   - ``LAPD``, ``RelPPR``, ``Binoculars``, ``Fast-DetectGPT``, ``DivEye`` (9 raw surprisal features),
     ``doc_ppl``, and masked surprisal covariates.
2. Unloads Qwen cleanly, then computes:
   - ``PHD`` on ``FacebookAI/roberta-base`` (``e2da8e2f811d``) + Study-1 static PH baseline features.
   - ``PHD`` on ``answerdotai/ModernBERT-large`` (``45bb4654a4d5``, ``use_safetensors=True``,
     ``reference_compile=False``).

Emits (all strictly text-free & <= 10 MiB):
  OUT_DIR / "repo/results/b0_3_pilot_lm.parquet"
  OUT_DIR / "repo/results/stage0_pilot_nullb.parquet"
  OUT_DIR / "repo/manifests/b0_3_pilot_lm.json"
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import gc
import json
import math
import os
from pathlib import Path
import sys
import time
from typing import Any, Dict, List, Sequence, Tuple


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
    PRIMARY_B_SUB,
    add_common_args,
    build_null_b_split,
    cleanup_cuda,
    clear_hf_cache,
    cloud_local_kahan_geodesic,
    compute_diveye_features,
    compute_lapd_score,
    compute_phd_dimension,
    compute_relppr_from_entropies,
    compute_vr_diagrams,
    derive_seed,
    ensure_packages,
    find_existing_file,
    log_system_telemetry,
    native_bf16_supported,
    resolve_runtime_config,
    sha256_text,
    verify_cache_sha256,
    write_burst_manifest,
    write_parquet_repo_safe,
)

REQUIRED_PACKAGES = (
    "torch>=2.6.0",
    "transformers>=4.57.1",
    "huggingface_hub",
    "ripser",
    "pyarrow",
    "scikit-learn",
)


def _load_pilot_inputs(cfg: Any) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, Any]]:
    manifest_path = find_existing_file(
        [
            cfg.repo_out_dir / "results" / "stage0_pilot_manifest.parquet",
            cfg.repo_dir / "results" / "stage0_pilot_manifest.parquet",
        ]
    )
    if manifest_path is None:
        raise FileNotFoundError("stage0_pilot_manifest.parquet not found. Run B0.2b first.")

    cache_path = find_existing_file(
        [
            cfg.data_dir / "stage0_pilot.parquet",
            cfg.cache_out_dir / "stage0_pilot.parquet",
        ]
    )
    if cache_path is None:
        raise FileNotFoundError("stage0_pilot.parquet not found in data_dir or cache_out_dir.")

    expected_cache_sha = None
    b02b_manifest = find_existing_file(
        [
            cfg.repo_out_dir / "manifests" / "b0_2b_spine.json",
            cfg.repo_dir / "manifests" / "b0_2b_spine.json",
        ]
    )
    if b02b_manifest is not None:
        try:
            m_data = json.loads(b02b_manifest.read_text(encoding="utf-8"))
            expected_cache_sha = m_data.get("private_caches", {}).get("stage0_pilot", {}).get("sha256")
        except Exception:
            expected_cache_sha = None

    actual_cache_sha = verify_cache_sha256(cache_path, expected_cache_sha)

    df_man = pd.read_parquet(manifest_path)
    df_txt = pd.read_parquet(cache_path)
    merged = df_man.merge(
        df_txt[["doc_id", "text_sha256", "full_text"]],
        on="doc_id",
        how="inner",
        suffixes=("", "_cache"),
    )
    assert len(merged) == len(df_man), (
        f"Pilot manifest/cache row mismatch: manifest={len(df_man)}, merged={len(merged)}"
    )
    for row in merged[["doc_id", "text_sha256", "full_text"]].itertuples(index=False):
        computed = sha256_text(str(row.full_text))
        assert computed == str(row.text_sha256), (
            f"Row SHA-256 mismatch on doc_id={row.doc_id}: expected {row.text_sha256}, got {computed}"
        )

    return df_man, merged, {
        "pilot_cache_sha256": actual_cache_sha,
        "pilot_rows_verified": int(len(merged)),
    }


def _map_token_surprisals_to_words(
    token_surprisals: np.ndarray,
    offsets: Sequence[Tuple[int, int]],
    word_spans: Sequence[Sequence[int]],
) -> Dict[int, float]:
    """Map Qwen subword surprisals (for targets t=1..T-1) onto canonical spaCy word spans."""
    word_surp: Dict[int, float] = {i: 0.0 for i in range(len(word_spans))}
    w_idx = 0
    n_words = len(word_spans)
    # token_surprisals[k] corresponds to token position k+1 (offset offsets[k+1])
    for k, val in enumerate(token_surprisals):
        tok_pos = k + 1
        if tok_pos >= len(offsets):
            break
        ts, te = offsets[tok_pos]
        if te <= ts:
            continue
        while w_idx < n_words and word_spans[w_idx][1] <= ts:
            w_idx += 1
        j = w_idx
        while j < n_words and word_spans[j][0] < te:
            ws, we = word_spans[j]
            if min(te, we) > max(ts, ws):
                word_surp[j] += float(val)
                break
            j += 1
    return word_surp


def run_qwen_stack_and_cpd(
    df: pd.DataFrame,
    *,
    cpd_batch_size: int = 256,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Run Qwen2.5-1.5B BASE + Instruct paired scoring, Null-B split, and BASE CPD(k=1)."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    use_cuda = torch.cuda.is_available()
    dtype = (
        torch.bfloat16
        if native_bf16_supported()
        else (torch.float16 if use_cuda else torch.float32)
    )
    device = torch.device("cuda" if use_cuda else "cpu")

    base_spec = PINNED_MODELS["qwen2.5-1.5b"]
    inst_spec = PINNED_MODELS["qwen2.5-1.5b-instruct"]
    rob_spec = PINNED_MODELS["roberta-large"]
    mod_spec = PINNED_MODELS["modernbert-large"]

    q_tok = AutoTokenizer.from_pretrained(base_spec["repo_id"], revision=base_spec["revision"], use_fast=True)
    rob_tok = AutoTokenizer.from_pretrained(rob_spec["repo_id"], revision=rob_spec["revision"], use_fast=True)
    mod_tok = AutoTokenizer.from_pretrained(mod_spec["repo_id"], revision=mod_spec["revision"], use_fast=True)

    print(f"[b0_3_pilot_lm] Loading Qwen2.5-1.5B BASE & Instruct in {dtype} on {device}...", flush=True)
    base_model = AutoModelForCausalLM.from_pretrained(
        base_spec["repo_id"],
        revision=base_spec["revision"],
        use_safetensors=True,
        torch_dtype=dtype,
    ).to(device).eval()

    inst_model = AutoModelForCausalLM.from_pretrained(
        inst_spec["repo_id"],
        revision=inst_spec["revision"],
        use_safetensors=True,
        torch_dtype=dtype,
    ).to(device).eval()

    lm_rows: List[Dict[str, Any]] = []
    nullb_rows: List[Dict[str, Any]] = []
    doc_bigrams: List[Tuple[List[int], List[int], np.ndarray]] = []
    needed_targets: Dict[int, set[int]] = defaultdict(set)

    rob_f_cache: Dict[str, int] = {}
    mod_f_cache: Dict[str, int] = {}

    def _fert(word: str, tok: Any, cache: Dict[str, int]) -> int:
        v = cache.get(word)
        if v is None:
            v = max(1, len(tok.encode(" " + word, add_special_tokens=False)))
            cache[word] = v
        return v

    t0 = time.perf_counter()
    for idx_row, row in enumerate(df.to_dict(orient="records")):
        doc_id = str(row["doc_id"])
        text = str(row["full_text"])
        spans = json.loads(row["token_spans_json"])
        pos_seq = str(row["pos_seq"])
        u_c_set = set(json.loads(row["U_C_idx_json"]))
        m_c = json.loads(row["M_C_idx_json"])
        m_f = json.loads(row["M_F_idx_json"])

        enc = q_tok(
            text,
            add_special_tokens=False,
            return_offsets_mapping=True,
            truncation=True,
            max_length=1024,
        )
        seq_ids: List[int] = enc["input_ids"]
        offsets: List[Tuple[int, int]] = enc["offset_mapping"]

        if len(seq_ids) < 4:
            lm_rows.append({"doc_id": doc_id, "qwen_tokens": len(seq_ids)})
            nullb_rows.append(
                {"doc_id": doc_id, "M_C_hi_idx_json": "[]", "M_C_lo_idx_json": "[]", "null_b_m": 0}
            )
            doc_bigrams.append(([], [], np.zeros(0, dtype=np.float64)))
            continue

        inp = torch.tensor([seq_ids], dtype=torch.long, device=device)
        targets = inp[:, 1:]  # shape (1, L-1)

        with torch.inference_mode():
            logits_b = base_model(input_ids=inp).logits[:, :-1, :].float()
            logits_i = inst_model(input_ids=inp).logits[:, :-1, :].float()

            logp_b = torch.log_softmax(logits_b, dim=-1)
            logp_i = torch.log_softmax(logits_i, dim=-1)
            p_b = torch.exp(logp_b)
            p_i = torch.exp(logp_i)

            obs_b = logp_b.gather(-1, targets.unsqueeze(-1)).squeeze(-1).squeeze(0)
            obs_i = logp_i.gather(-1, targets.unsqueeze(-1)).squeeze(-1).squeeze(0)

            # Entropies & moments
            mu_b = (p_b * logp_b).sum(dim=-1).squeeze(0)  # = -H(p_b)
            e2_b = (p_b * (logp_b * logp_b)).sum(dim=-1).squeeze(0)
            var_b = (e2_b - mu_b * mu_b).clamp_min(0.0)
            ent_b = (-mu_b).clamp_min(0.0)

            mu_i = (p_i * logp_i).sum(dim=-1).squeeze(0)  # = -H(p_i)
            e2_i = (p_i * (logp_i * logp_i)).sum(dim=-1).squeeze(0)
            var_i = (e2_i - mu_i * mu_i).clamp_min(0.0)
            ent_i = (-mu_i).clamp_min(0.0)

            # Cross-entropy (Binoculars: observer=BASE, performer=INSTRUCT)
            # and Fast-DetectGPT moments (under p_b sampling, p_i scoring)
            bino_xppl_tok = -(p_i * logp_b).sum(dim=-1).squeeze(0)
            mean_i_under_b = (p_b * logp_i).sum(dim=-1).squeeze(0)
            e2_i_under_b = (p_b * (logp_i * logp_i)).sum(dim=-1).squeeze(0)
            var_i_under_b = (e2_i_under_b - mean_i_under_b * mean_i_under_b).clamp_min(0.0)

            # Exact LAPD moments under p_i: E_{p_i}[log p_i - log p_b] & Var_{p_i}[log p_i - log p_b]
            diff_lp = logp_i - logp_b
            lapd_mu = (p_i * diff_lp).sum(dim=-1).squeeze(0)
            lapd_var = (
                (p_i * (diff_lp - lapd_mu.unsqueeze(-1)).pow(2))
                .sum(dim=-1)
                .squeeze(0)
                .clamp_min(0.0)
            )

            obs_b_np = obs_b.cpu().numpy().astype(np.float64)
            obs_i_np = obs_i.cpu().numpy().astype(np.float64)
            ent_b_np = ent_b.cpu().numpy().astype(np.float64)
            ent_i_np = ent_i.cpu().numpy().astype(np.float64)
            bino_xppl_np = bino_xppl_tok.cpu().numpy().astype(np.float64)
            mean_i_b_np = mean_i_under_b.cpu().numpy().astype(np.float64)
            var_i_b_np = var_i_under_b.cpu().numpy().astype(np.float64)
            lapd_mu_np = lapd_mu.cpu().numpy().astype(np.float64)
            lapd_var_np = lapd_var.cpu().numpy().astype(np.float64)

        del logits_b, logits_i, logp_b, logp_i, p_b, p_i, diff_lp

        surp_b = -obs_b_np
        mean_surp_b = float(np.mean(surp_b))
        doc_ppl = float(math.exp(min(mean_surp_b, 20.0)))

        # Binoculars (Hans et al. 2024): observer_nll / H(p_perf, p_obs), obs=BASE, perf=INSTRUCT
        bino_ratio = float(mean_surp_b / (float(np.mean(bino_xppl_np)) + 1e-8))
        bino_score = float(-bino_ratio)

        # Fast-DetectGPT analytical curvature
        fdgpt_score = float(
            np.sum(obs_i_np - mean_i_b_np) / math.sqrt(float(np.sum(var_i_b_np)) + 1e-8)
        )

        # Exact LAPD (matching src/toposhear/baselines.py)
        lapd_obs = obs_i_np - obs_b_np
        lapd_denom = math.sqrt(float(np.sum(lapd_var_np)) + 1e-8)
        lapd_std = float(np.sum(lapd_obs - lapd_mu_np) / lapd_denom) if lapd_denom > 0.0 else 0.0
        lapd = {
            "lapd_score": lapd_std,
            "lapd_align_ratio": float(np.mean(lapd_obs)) if len(lapd_obs) else 0.0,
        }

        # RelPPR (BASE & Instruct)
        relppr_base = compute_relppr_from_entropies(ent_b_np)
        relppr_inst = compute_relppr_from_entropies(ent_i_np)
        relppr_ratio = float(relppr_inst / (relppr_base + 1e-8))

        # DivEye 9 raw surprisal-diversity features
        diveye = compute_diveye_features(surp_b)

        # Word-level surprisals & Null-B split on eligible I_C pool
        word_surp = _map_token_surprisals_to_words(surp_b, offsets, spans)
        pool_c: List[int] = []
        sub_lens_rob: Dict[int, int] = {}
        for w_i, (sp, p_ch) in enumerate(zip(spans, pos_seq)):
            if p_ch != "C" or w_i in u_c_set:
                continue
            w_str = text[sp[0] : sp[1]]
            fr = _fert(w_str, rob_tok, rob_f_cache)
            fm = _fert(w_str, mod_tok, mod_f_cache)
            if fr <= MAX_INTERVENTION_FERTILITY and fm <= MAX_INTERVENTION_FERTILITY:
                pool_c.append(w_i)
                sub_lens_rob[w_i] = fr

        m_hi, m_lo, null_b_m = build_null_b_split(
            doc_id, pool_c, word_surp, sub_lens_rob, len(spans), b_sub=PRIMARY_B_SUB
        )
        nullb_rows.append(
            {
                "doc_id": doc_id,
                "M_C_hi_idx_json": json.dumps(m_hi, separators=(",", ":")),
                "M_C_lo_idx_json": json.dumps(m_lo, separators=(",", ":")),
                "NullB_idx_json": json.dumps({"hi": m_hi, "lo": m_lo}, separators=(",", ":")),
                "null_b_m": int(null_b_m),
            }
        )

        ms_mc = float(np.mean([word_surp.get(i, 0.0) for i in m_c])) if m_c else 0.0
        ms_mf = float(np.mean([word_surp.get(i, 0.0) for i in m_f])) if m_f else 0.0
        ms_all = float(np.mean([word_surp.get(i, 0.0) for i in (m_c + m_f)])) if (m_c or m_f) else 0.0

        # Track bigrams for BASE CPD(k=1)
        prev_ids = seq_ids[:-1]
        next_ids = seq_ids[1:]
        for p_id, n_id in zip(prev_ids, next_ids):
            needed_targets[p_id].add(n_id)
        doc_bigrams.append((prev_ids, next_ids, obs_b_np))

        rec = {
            "doc_id": doc_id,
            "qwen_tokens": int(len(seq_ids)),
            "doc_mean_surprisal": mean_surp_b,
            "doc_ppl": doc_ppl,
            "masked_surprisal_mc": ms_mc,
            "masked_surprisal_mf": ms_mf,
            "masked_surprisal": ms_all,
            "binoculars_ratio": bino_ratio,
            "binoculars_score": bino_score,
            "fast_detectgpt_score": fdgpt_score,
            "relppr_base": relppr_base,
            "relppr_inst": relppr_inst,
            "relppr_ratio": relppr_ratio,
            **lapd,
            **diveye,
        }
        lm_rows.append(rec)

        if (idx_row + 1) % 150 == 0:
            print(
                f"[b0_3_pilot_lm] Scored {idx_row + 1}/{len(df)} pilot docs "
                f"in {time.perf_counter() - t0:.1f}s",
                flush=True,
            )

    # Unload Instruct BEFORE CPD(k=1) so BASE has full VRAM headroom
    del inst_model
    cleanup_cuda()

    # CPD (k=1) strictly on BASE Qwen2.5-1.5B ONLY via length-1 [w_{t-1}] (add_special_tokens=False)
    unique_prev = sorted(needed_targets.keys())
    print(
        f"[b0_3_pilot_lm] Computing BASE CPD(k=1) over {len(unique_prev):,} unique length-1 tokens...",
        flush=True,
    )
    sparse_k1_logp: Dict[Tuple[int, int], float] = {}
    with torch.inference_mode():
        for start in range(0, len(unique_prev), cpd_batch_size):
            batch_prev = unique_prev[start : start + cpd_batch_size]
            batch_ids = torch.tensor([[tid] for tid in batch_prev], dtype=torch.long, device=device)
            assert batch_ids.shape[1] == 1, "CPD (k=1) length-1 assertion failed!"
            pos_ids = torch.zeros_like(batch_ids)
            logits = base_model(input_ids=batch_ids, position_ids=pos_ids).logits[:, 0, :].float()
            log_probs = torch.log_softmax(logits, dim=-1)
            for r_i, p_id in enumerate(batch_prev):
                t_list = list(needed_targets[p_id])
                t_tensor = torch.tensor(t_list, dtype=torch.long, device=device)
                vals = log_probs[r_i, t_tensor].cpu().tolist()
                for n_id, lp in zip(t_list, vals):
                    sparse_k1_logp[(p_id, n_id)] = float(lp)
            del batch_ids, pos_ids, logits, log_probs

    for rec, (prev_ids, next_ids, obs_b_np) in zip(lm_rows, doc_bigrams):
        if not prev_ids:
            rec["cpd_k1_score"] = 0.0
            rec["cpd_k1_mean_logp"] = 0.0
            continue
        k1_lp = np.array([sparse_k1_logp[(p, n)] for p, n in zip(prev_ids, next_ids)], dtype=np.float64)
        rec["cpd_k1_mean_logp"] = float(np.mean(k1_lp))
        rec["cpd_k1_score"] = float(np.mean(obs_b_np - k1_lp))

    del base_model, sparse_k1_logp, doc_bigrams
    cleanup_cuda()
    return lm_rows, nullb_rows


def _extract_word_embeddings(
    model: Any,
    tok: Any,
    text: str,
    word_spans: Sequence[Sequence[int]],
    layer_idx: int,
    device: Any,
    max_length: int = 512,
) -> np.ndarray:
    """Mean-pool subword hidden states at ``layer_idx`` onto canonical spaCy word spans."""
    import torch

    enc = tok(
        text,
        return_offsets_mapping=True,
        truncation=True,
        max_length=max_length,
        return_tensors="pt",
    )
    offsets = enc.pop("offset_mapping")[0].tolist()
    enc = {k: v.to(device) for k, v in enc.items()}
    with torch.inference_mode():
        out = model(**enc, output_hidden_states=True)
        hs = out.hidden_states[layer_idx][0].float().cpu().numpy()

    d = hs.shape[-1]
    n_words = len(word_spans)
    sums = np.zeros((n_words, d), dtype=np.float64)
    counts = np.zeros(n_words, dtype=np.int32)

    w_idx = 0
    for tok_i, (ts, te) in enumerate(offsets):
        if te <= ts:
            continue
        while w_idx < n_words and word_spans[w_idx][1] <= ts:
            w_idx += 1
        j = w_idx
        while j < n_words and word_spans[j][0] < te:
            ws, we = word_spans[j]
            if min(te, we) > max(ts, ws):
                sums[j] += hs[tok_i]
                counts[j] += 1
            j += 1

    valid = counts > 0
    emb = np.zeros((n_words, d), dtype=np.float64)
    emb[valid] = sums[valid] / counts[valid, None]
    return emb


def _study1_static_ph_features(
    word_embs: np.ndarray,
    pos_seq: str,
) -> Dict[str, float]:
    """Compact Study-1 static Vietoris-Rips persistence summaries (H0/H1) on content, function & all clouds."""
    c_idx = [i for i, ch in enumerate(pos_seq) if ch == "C"]
    f_idx = [i for i, ch in enumerate(pos_seq) if ch == "F"]
    all_idx = c_idx + f_idx

    def _cloud_stats(indices: Sequence[int], prefix: str) -> Dict[str, float]:
        if len(indices) < 8:
            return {
                f"{prefix}_h0_sum": 0.0,
                f"{prefix}_h0_mean": 0.0,
                f"{prefix}_h0_std": 0.0,
                f"{prefix}_h1_sum": 0.0,
                f"{prefix}_h1_count": 0.0,
            }
        # Cap at 64 evenly spaced vertices so ripser stays fast on long clouds
        if len(indices) > 64:
            sel = [indices[int(k)] for k in np.linspace(0, len(indices) - 1, 64)]
        else:
            sel = list(indices)
        D, _ = cloud_local_kahan_geodesic(word_embs[sel])
        dgms = compute_vr_diagrams(D, maxdim=1)
        l0 = dgms[0][:, 1] - dgms[0][:, 0] if len(dgms[0]) > 0 else np.zeros(1)
        l1 = dgms[1][:, 1] - dgms[1][:, 0] if len(dgms[1]) > 0 else np.zeros(0)
        return {
            f"{prefix}_h0_sum": float(np.sum(l0)),
            f"{prefix}_h0_mean": float(np.mean(l0)),
            f"{prefix}_h0_std": float(np.std(l0)),
            f"{prefix}_h1_sum": float(np.sum(l1)) if len(l1) > 0 else 0.0,
            f"{prefix}_h1_count": float(len(l1)),
        }

    out: Dict[str, float] = {}
    out.update(_cloud_stats(c_idx, "s1_static_c"))
    out.update(_cloud_stats(f_idx, "s1_static_f"))
    out.update(_cloud_stats(all_idx, "s1_static_all"))
    return out


def run_phd_and_study1_static(df: pd.DataFrame) -> Dict[str, Dict[str, float]]:
    """Compute PHD on roberta-base (+ Study-1 static PH) and PHD on ModernBERT-large."""
    import torch
    from transformers import AutoModel, AutoTokenizer

    use_cuda = torch.cuda.is_available()
    bf16_ok = native_bf16_supported()
    dtype = torch.bfloat16 if bf16_ok else (torch.float16 if use_cuda else torch.float32)
    device = torch.device("cuda" if use_cuda else "cpu")

    per_doc: Dict[str, Dict[str, float]] = {str(d): {} for d in df["doc_id"]}

    # 1. RoBERTa-base PHD + Study-1 Static PH (Ruling A7)
    rob_spec = PINNED_MODELS["roberta-base"]
    print("[b0_3_pilot_lm] Loading FacebookAI/roberta-base for PHD + Study-1 static PH...", flush=True)
    tok_r = AutoTokenizer.from_pretrained(rob_spec["repo_id"], revision=rob_spec["revision"], use_fast=True)
    mod_r = AutoModel.from_pretrained(
        rob_spec["repo_id"],
        revision=rob_spec["revision"],
        use_safetensors=True,
        torch_dtype=dtype,
    ).to(device).eval()

    for row in df.to_dict(orient="records"):
        doc_id = str(row["doc_id"])
        text = str(row["full_text"])
        spans = json.loads(row["token_spans_json"])
        pos_seq = str(row["pos_seq"])
        embs = _extract_word_embeddings(mod_r, tok_r, text, spans, layer_idx=9, device=device, max_length=512)
        phd_r = compute_phd_dimension(embs, seed=derive_seed(doc_id, "phd_rob") % (2**32))
        s1 = _study1_static_ph_features(embs, pos_seq)
        per_doc[doc_id]["phd_roberta_base"] = float(phd_r)
        per_doc[doc_id].update(s1)

    del mod_r, tok_r
    cleanup_cuda()

    # 2. ModernBERT-large PHD (backbone parity for H1/C4)
    mb_spec = PINNED_MODELS["modernbert-large"]
    print("[b0_3_pilot_lm] Loading answerdotai/ModernBERT-large for PHD backbone parity...", flush=True)
    tok_m = AutoTokenizer.from_pretrained(mb_spec["repo_id"], revision=mb_spec["revision"], use_fast=True)
    load_mb_kw: Dict[str, Any] = {
        "revision": mb_spec["revision"],
        "use_safetensors": True,
        "reference_compile": False,
        "torch_dtype": dtype,
    }
    try:
        mod_m = AutoModel.from_pretrained(mb_spec["repo_id"], **load_mb_kw).to(device).eval()
    except TypeError:
        load_mb_kw.pop("reference_compile", None)
        mod_m = AutoModel.from_pretrained(mb_spec["repo_id"], **load_mb_kw).to(device).eval()

    for row in df.to_dict(orient="records"):
        doc_id = str(row["doc_id"])
        text = str(row["full_text"])
        spans = json.loads(row["token_spans_json"])
        embs = _extract_word_embeddings(mod_m, tok_m, text, spans, layer_idx=20, device=device, max_length=512)
        phd_m = compute_phd_dimension(embs, seed=derive_seed(doc_id, "phd_mod") % (2**32))
        per_doc[doc_id]["phd_modernbert_large"] = float(phd_m)

    del mod_m, tok_m
    cleanup_cuda()
    return per_doc


def main(argv: List[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="TOPOSHEAR B0.3 Pilot LM Stack + CPD(k=1) + PHD")
    add_common_args(parser)
    parser.add_argument("--cpd-batch-size", type=int, default=256, help="Batch size for BASE CPD(k=1).")
    parser.add_argument(
        "--only",
        choices=("all", "lm", "phd"),
        default="all",
        help="Run full B0.3 ('all'), Qwen+CPD+NullB only ('lm'), or dual-backbone PHD+Study-1 only ('phd').",
    )
    parser.add_argument("--skip-pip", action="store_true", help="Skip pip installation check.")
    parser.add_argument("--keep-hf-cache", action="store_true", help="Keep HF cache after completion.")
    cfg, args = resolve_runtime_config(parser, "b0_3_pilot_lm", argv)
    only_mode = str(cfg.extra.get("only", args.only)).strip().lower()

    t_start = time.perf_counter()
    if not args.skip_pip:
        ensure_packages(REQUIRED_PACKAGES)
    os.environ["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = "1"
    os.environ["HF_XET_HIGH_PERFORMANCE"] = "1"
    telemetry = log_system_telemetry("b0_3_pilot_lm")

    _, df_pilot, input_meta = _load_pilot_inputs(cfg)

    if only_mode == "phd":
        phd_map = run_phd_and_study1_static(df_pilot)
        phd_rows = [{"doc_id": str(d), **vals} for d, vals in phd_map.items()]
        df_phd = pd.DataFrame(phd_rows)
        phd_out_path = cfg.repo_out_dir / "results" / "b0_3_pilot_phd.parquet"
        phd_meta = write_parquet_repo_safe(df_phd, phd_out_path)
        if not args.keep_hf_cache:
            clear_hf_cache()
        cleanup_cuda()
        manifest_path = cfg.repo_out_dir / "manifests" / "b0_3_pilot_phd.json"
        payload = {
            "burst": "b0_3_pilot_phd",
            "status": "PASS",
            "wall_seconds": round(time.perf_counter() - t_start, 2),
            "telemetry": telemetry,
            "inputs": input_meta,
            "summary": {
                "rows": int(len(df_phd)),
                "mean_phd_roberta_base": round(float(np.nanmean(df_phd["phd_roberta_base"])), 4),
                "mean_phd_modernbert_large": round(float(np.nanmean(df_phd["phd_modernbert_large"])), 4),
            },
            "outputs": {"b0_3_pilot_phd": phd_meta},
        }
        write_burst_manifest(
            manifest_path,
            payload,
            artifact_paths=[phd_out_path],
            base_dir=cfg.repo_out_dir,
        )
        print(f"[b0_3_pilot_phd] Finished {len(df_phd)} pilot docs in {payload['wall_seconds']}s", flush=True)
        return 0

    lm_rows, nullb_rows = run_qwen_stack_and_cpd(df_pilot, cpd_batch_size=int(args.cpd_batch_size))

    if not args.keep_hf_cache:
        clear_hf_cache()

    if only_mode == "lm":
        df_lm = pd.DataFrame(lm_rows)
        df_nullb = pd.DataFrame(nullb_rows)
        lm_out_path = cfg.repo_out_dir / "results" / "b0_3_pilot_lm_core.parquet"
        nullb_out_path = cfg.repo_out_dir / "results" / "stage0_pilot_nullb.parquet"
        lm_meta = write_parquet_repo_safe(df_lm, lm_out_path)
        nullb_meta = write_parquet_repo_safe(df_nullb, nullb_out_path)
        cleanup_cuda()
        manifest_path = cfg.repo_out_dir / "manifests" / "b0_3_pilot_lm_core.json"
        payload = {
            "burst": "b0_3_pilot_lm_core",
            "status": "PASS",
            "wall_seconds": round(time.perf_counter() - t_start, 2),
            "telemetry": telemetry,
            "inputs": input_meta,
            "summary": {
                "rows": int(len(df_lm)),
                "null_b_full_budget_pct": round(float((df_nullb["null_b_m"] >= PRIMARY_B_SUB).mean()) * 100.0, 2),
                "null_b_nonzero_pct": round(float((df_nullb["null_b_m"] > 0).mean()) * 100.0, 2),
                "mean_cpd_k1": round(float(df_lm["cpd_k1_score"].mean()), 4),
                "mean_lapd": round(float(df_lm["lapd_score"].mean()), 4),
            },
            "outputs": {
                "b0_3_pilot_lm_core": lm_meta,
                "stage0_pilot_nullb": nullb_meta,
            },
        }
        write_burst_manifest(
            manifest_path,
            payload,
            artifact_paths=[lm_out_path, nullb_out_path],
            base_dir=cfg.repo_out_dir,
        )
        print(f"[b0_3_pilot_lm_core] Finished {len(df_lm)} pilot docs in {payload['wall_seconds']}s", flush=True)
        return 0

    existing_phd = find_existing_file(
        [
            cfg.repo_out_dir / "results" / "b0_3_pilot_phd.parquet",
            cfg.repo_dir / "results" / "b0_3_pilot_phd.parquet",
        ]
    )
    if existing_phd is not None:
        print(f"[b0_3_pilot_lm] Reusing existing {existing_phd}", flush=True)
        df_phd_in = pd.read_parquet(existing_phd)
        phd_map = {
            str(r["doc_id"]): {k: v for k, v in r.items() if k != "doc_id"}
            for r in df_phd_in.to_dict(orient="records")
        }
    else:
        phd_map = run_phd_and_study1_static(df_pilot)
    for rec in lm_rows:
        rec.update(phd_map.get(rec["doc_id"], {}))

    df_lm = pd.DataFrame(lm_rows)
    df_nullb = pd.DataFrame(nullb_rows)

    lm_out_path = cfg.repo_out_dir / "results" / "b0_3_pilot_lm.parquet"
    nullb_out_path = cfg.repo_out_dir / "results" / "stage0_pilot_nullb.parquet"
    lm_meta = write_parquet_repo_safe(df_lm, lm_out_path)
    nullb_meta = write_parquet_repo_safe(df_nullb, nullb_out_path)

    if not args.keep_hf_cache:
        clear_hf_cache()
    cleanup_cuda()

    manifest_path = cfg.repo_out_dir / "manifests" / "b0_3_pilot_lm.json"
    payload = {
        "burst": "b0_3_pilot_lm",
        "status": "PASS",
        "wall_seconds": round(time.perf_counter() - t_start, 2),
        "telemetry": telemetry,
        "inputs": input_meta,
        "summary": {
            "rows": int(len(df_lm)),
            "null_b_full_budget_pct": round(float((df_nullb["null_b_m"] >= PRIMARY_B_SUB).mean()) * 100.0, 2),
            "null_b_nonzero_pct": round(float((df_nullb["null_b_m"] > 0).mean()) * 100.0, 2),
            "mean_cpd_k1": round(float(df_lm["cpd_k1_score"].mean()), 4),
            "mean_lapd": round(float(df_lm["lapd_score"].mean()), 4),
            "mean_phd_roberta_base": round(float(np.nanmean(df_lm["phd_roberta_base"])), 4),
            "mean_phd_modernbert_large": round(float(np.nanmean(df_lm["phd_modernbert_large"])), 4),
        },
        "outputs": {
            "b0_3_pilot_lm": lm_meta,
            "stage0_pilot_nullb": nullb_meta,
        },
    }
    write_burst_manifest(
        manifest_path,
        payload,
        artifact_paths=[lm_out_path, nullb_out_path],
        base_dir=cfg.repo_out_dir,
    )
    print(f"[b0_3_pilot_lm] Finished {len(df_lm)} pilot docs in {payload['wall_seconds']}s", flush=True)
    return 0


if __name__ == "__main__":
    rc = main()
    if rc != 0:
        raise SystemExit(rc)
