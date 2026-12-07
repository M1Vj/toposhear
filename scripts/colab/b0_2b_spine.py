#!/usr/bin/env python3
"""Stage-0 Burst B0.2b — Pre-Gen Canonical Spine (6,400) + Disjoint Stage-0 Pilot (900).

Bounded-RAM (< 3.5 GB peak) loader and canonical preprocessing pipeline:
- Pinned ``spacy==3.8.18`` + ``en_core_web_sm`` (``parser/ner/lemmatizer`` disabled;
  ``n_process=1`` when RAM < 20 GiB, else ``min(4, os.cpu_count())``).
- Loads lightweight fast tokenizer JSONs (0 weights) for ``RoBERTa-large``,
  ``DeBERTa-v3-large``, and ``ModernBERT-large`` to enforce ``480``/``508`` word-boundary
  clipping and ``f_rob(w) <= 4 and f_mod(w) <= 4`` intervention pool filtering.
- Guards every §6.1 dataset loader trap:
  * RAID candidates from B0.2a (joint clean+attacked eligibility + retention gap <= 10 pp)
  * DetectRL-X streamed via ijson (yajl2_c), strictly ``lang=="english" & split=="test"``,
    shared component for (human, AI), widened iterative preamble regex + courtesy diagnostics
  * W&I+LOCNESS JSONL edits skipping ``replacement=null``, joint pair eligibility,
    CEFR A/B/C/N survival funnel (>= 70% CEFR A gate)
  * ELLIPSE train.csv + test.zip (pwd=b"ellipse_test")
  * PERSUADE 2.0 ``ell_status.strip()`` in {"Yes", "No"}
  * MAGE ``encoding="utf-8-sig"``, assert ``src.endswith("_human") == (label == 1)``,
    inverted ``is_ai = int(label == 0)``
- Builds deterministic observer clouds (|U_C|=|U_F|=16, |U|=32), coupled 50/50 Null-A (R=6),
  Single-Subword-Only flags, union-find connected components, and enforces all Gate-0 checks
  including ``comp(Stage0_pilot) ∩ (comp(calib) ∪ comp(final_eval)) = empty``.

Emits:
  OUT_DIR / "repo/data/spine_manifest.parquet"          (text-free Phase-1 manifest, < 10 MiB)
  OUT_DIR / "repo/results/stage0_pilot_manifest.parquet" (text-free 900-doc pilot manifest)
  OUT_DIR / "repo/manifests/b0_2b_spine.json"           (Gate-0 report + cache SHA-256s)
  OUT_DIR / "cache/spine_pregen.parquet"                (private Zstd text cache)
  OUT_DIR / "cache/stage0_pilot.parquet"                (private Zstd text cache)
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
import gc
import io
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tarfile
import tempfile
import time
import urllib.request
import zipfile
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple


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
    CONTENT_POS,
    DEBERTA_MAX_SUBWORDS,
    FUNCTION_POS,
    MAX_INTERVENTION_FERTILITY,
    MIN_POOL_COUNT,
    MIN_POS_COUNT,
    PINNED_DATASETS,
    PINNED_MODELS,
    PRIMARY_B_SUB,
    PRIMARY_N0,
    PRIMARY_NULL_A_REPS,
    ROBERTA_MAX_SUBWORDS,
    add_common_args,
    adaptive_quartile_sample,
    build_connected_components,
    build_coupled_null_a,
    cleanup_cuda,
    clear_hf_cache,
    ensure_packages,
    find_existing_file,
    get_ram_gib,
    hash_rank_key,
    load_deberta_tokenizer,
    log_system_telemetry,
    normalize_text,
    pick_subword_budget_exact,
    resolve_runtime_config,
    sha256_text,
    verify_cache_sha256,
    write_burst_manifest,
    write_parquet_private_cache,
    write_parquet_repo_safe,
)

REQUIRED_PACKAGES = (
    "spacy==3.8.18",
    "ijson",
    "transformers>=4.57.1",
    "sentencepiece",
    "protobuf>=7.36.1",
    "pyarrow",
    "scikit-learn",
    "huggingface_hub",
)

MANIFEST_COLUMNS = [
    "doc_id",
    "source",
    "split",
    "sub_slice",
    "domain",
    "model",
    "attack",
    "is_ai",
    "esl_group",
    "cefr_level",
    "pair_id",
    "source_id",
    "prompt_id",
    "component_id",
    "text_sha256",
    "word_count",
    "roberta_subwords",
    "deberta_subwords",
    "content_count",
    "function_count",
    "pool_c_count",
    "pool_f_count",
    "pos_ratio",
    "mean_fertility_rob",
    "mean_fertility_mod",
    "ttr",
    "punct_rate",
    "quartile_imbalance",
    "null_a_exact_10_rate",
    "null_a_ov_c",
    "null_a_ov_f",
    "null_a_jacc_union",
    "null_a_inter_draw_jacc",
    "strict_disjoint_ov0",
    "single_subword_m10_eligible",
    "single_subword_m8_eligible",
    "pos_seq",
    "token_spans_json",
    "U_C_idx_json",
    "U_F_idx_json",
    "M_C_idx_json",
    "M_F_idx_json",
    "NullA_idx_json",
    "NullB_idx_json",
    "null_b_m",
]


def ensure_spacy_model() -> Any:
    import spacy

    try:
        return spacy.load("en_core_web_sm", disable=["parser", "ner", "lemmatizer"])
    except OSError:
        print("[b0_2b_spine] Downloading spaCy en_core_web_sm...", flush=True)
        subprocess.check_call([sys.executable, "-m", "spacy", "download", "en_core_web_sm", "-q"])
        return spacy.load("en_core_web_sm", disable=["parser", "ner", "lemmatizer"])


def apply_wi_edits(raw_text: str, edits: List[List[Any]]) -> str:
    """Apply BEA-19 W&I+LOCNESS character-span edits, skipping replacement=null."""
    valid: List[Tuple[int, int, str]] = []
    for ed in edits:
        if not isinstance(ed, (list, tuple)) or len(ed) < 3:
            continue
        start, end, repl = ed[0], ed[1], ed[2]
        if repl is None:
            continue
        valid.append((int(start), int(end), str(repl)))
    valid.sort(key=lambda t: (t[0], t[1]))
    parts: List[str] = []
    cur = 0
    for start, end, repl in valid:
        if start < cur:
            continue
        parts.append(raw_text[cur:start])
        parts.append(repl)
        cur = end
    parts.append(raw_text[cur:])
    return "".join(parts)


def clip_to_common_window(
    text: str,
    rob_tok: Any,
    deb_tok: Any,
    *,
    max_rob: int = ROBERTA_MAX_SUBWORDS,
    max_deb: int = DEBERTA_MAX_SUBWORDS,
) -> Tuple[str, int, int]:
    """Clip text at the last complete word boundary satisfying <=480 RoBERTa and <=508 DeBERTa."""
    words = text.split()
    if not words:
        return "", 0, 0

    def _lens(k: int) -> Tuple[int, int]:
        cand = " ".join(words[:k])
        return (
            len(rob_tok.encode(cand, add_special_tokens=False)),
            len(deb_tok.encode(cand, add_special_tokens=False)),
        )

    r_all, d_all = _lens(len(words))
    if r_all <= max_rob and d_all <= max_deb:
        return " ".join(words), r_all, d_all

    lo, hi, best = 1, len(words), 1
    while lo <= hi:
        mid = (lo + hi) // 2
        r_len, d_len = _lens(mid)
        if r_len <= max_rob and d_len <= max_deb:
            best = mid
            lo = mid + 1
        else:
            hi = mid - 1

    r_fin, d_fin = _lens(best)
    while best > 1 and (r_fin > max_rob or d_fin > max_deb):
        best -= 1
        r_fin, d_fin = _lens(best)
    return " ".join(words[:best]), r_fin, d_fin


def process_documents_batch(
    records: List[Dict[str, Any]],
    nlp: Any,
    rob_tok: Any,
    mod_tok: Any,
    deb_tok: Any,
    *,
    n_process: int = 1,
) -> List[Dict[str, Any]]:
    """Run clipping, spaCy POS tagging, fertility filtering, observer cloud & coupled Null-A."""
    if not records:
        return []

    clipped_texts: List[str] = []
    rob_lens: List[int] = []
    deb_lens: List[int] = []
    for rec in records:
        c_txt, r_l, d_l = clip_to_common_window(rec["full_text"], rob_tok, deb_tok)
        clipped_texts.append(c_txt)
        rob_lens.append(r_l)
        deb_lens.append(d_l)

    # Cache per-word fertilities across the batch for speed
    rob_f_cache: Dict[str, int] = {}
    mod_f_cache: Dict[str, int] = {}

    def _fert(word: str, tok: Any, cache: Dict[str, int]) -> int:
        val = cache.get(word)
        if val is None:
            val = max(1, len(tok.encode(" " + word, add_special_tokens=False)))
            cache[word] = val
        return val

    processed: List[Dict[str, Any]] = []
    for rec, c_txt, r_l, d_l, doc in zip(
        records,
        clipped_texts,
        rob_lens,
        deb_lens,
        nlp.pipe(clipped_texts, batch_size=128, n_process=n_process),
    ):
        tokens = [t for t in doc if not t.is_space]
        word_count = len(tokens)
        if word_count < (MIN_POS_COUNT * 2):
            out = dict(rec)
            out["eligible"] = False
            out["ineligible_reason"] = "short_words"
            processed.append(out)
            continue

        spans: List[List[int]] = []
        pos_chars: List[str] = []
        c_indices: List[int] = []
        f_indices: List[int] = []
        f_rob_map: Dict[int, int] = {}
        f_mod_map: Dict[int, int] = {}
        punct_count = 0
        lower_words: List[str] = []

        for idx, tok in enumerate(tokens):
            spans.append([int(tok.idx), int(tok.idx + len(tok.text))])
            pos = tok.pos_
            if tok.is_punct or pos in {"PUNCT", "SYM"}:
                punct_count += 1
            if pos in CONTENT_POS:
                pos_chars.append("C")
                c_indices.append(idx)
                f_rob_map[idx] = _fert(tok.text, rob_tok, rob_f_cache)
                f_mod_map[idx] = _fert(tok.text, mod_tok, mod_f_cache)
                lower_words.append(tok.text.lower())
            elif pos in FUNCTION_POS:
                pos_chars.append("F")
                f_indices.append(idx)
                f_rob_map[idx] = _fert(tok.text, rob_tok, rob_f_cache)
                f_mod_map[idx] = _fert(tok.text, mod_tok, mod_f_cache)
                lower_words.append(tok.text.lower())
            else:
                pos_chars.append("O")
                if tok.is_alpha:
                    lower_words.append(tok.text.lower())

        if len(c_indices) < MIN_POS_COUNT or len(f_indices) < MIN_POS_COUNT:
            out = dict(rec)
            out["eligible"] = False
            out["ineligible_reason"] = "pos_floor"
            processed.append(out)
            continue

        doc_id = str(rec["doc_id"])
        u_c, imb_c = adaptive_quartile_sample(doc_id, c_indices, word_count, PRIMARY_N0, salt="U_C")
        u_f, imb_f = adaptive_quartile_sample(doc_id, f_indices, word_count, PRIMARY_N0, salt="U_F")
        u_c_set = set(u_c)
        u_f_set = set(u_f)

        pool_c = [
            i
            for i in c_indices
            if i not in u_c_set
            and f_rob_map[i] <= MAX_INTERVENTION_FERTILITY
            and f_mod_map[i] <= MAX_INTERVENTION_FERTILITY
        ]
        pool_f = [
            i
            for i in f_indices
            if i not in u_f_set
            and f_rob_map[i] <= MAX_INTERVENTION_FERTILITY
            and f_mod_map[i] <= MAX_INTERVENTION_FERTILITY
        ]

        if len(pool_c) < MIN_POOL_COUNT or len(pool_f) < MIN_POOL_COUNT:
            out = dict(rec)
            out["eligible"] = False
            out["ineligible_reason"] = "pool_fertility_floor"
            processed.append(out)
            continue

        m_c, s_mc = pick_subword_budget_exact(
            doc_id, pool_c, f_rob_map, word_count, PRIMARY_B_SUB, tol=1, salt="M_C"
        )
        m_f, s_mf = pick_subword_budget_exact(
            doc_id, pool_f, f_rob_map, word_count, PRIMARY_B_SUB, tol=1, salt="M_F"
        )
        if not (PRIMARY_B_SUB - 1 <= s_mc <= PRIMARY_B_SUB + 1) or not (
            PRIMARY_B_SUB - 1 <= s_mf <= PRIMARY_B_SUB + 1
        ):
            out = dict(rec)
            out["eligible"] = False
            out["ineligible_reason"] = "budget_infeasible"
            processed.append(out)
            continue

        null_a_draws, null_stats = build_coupled_null_a(
            doc_id,
            pool_c,
            pool_f,
            m_c,
            m_f,
            f_rob_map,
            word_count,
            b_sub=PRIMARY_B_SUB,
            num_reps=PRIMARY_NULL_A_REPS,
        )

        # Single-subword-only sub-cohort flags (single-subword control)
        ic_1 = [i for i in pool_c if f_rob_map[i] == 1 and f_mod_map[i] == 1]
        if_1 = [i for i in pool_f if f_rob_map[i] == 1 and f_mod_map[i] == 1]
        ss_m10 = len(ic_1) >= 10 and len(if_1) >= 10
        ss_m8 = len(ic_1) >= 8 and len(if_1) >= 8

        cf_total = len(c_indices) + len(f_indices)
        all_cf = c_indices + f_indices
        mean_f_rob = float(np.mean([f_rob_map[i] for i in all_cf]))
        mean_f_mod = float(np.mean([f_mod_map[i] for i in all_cf]))
        ttr = float(len(set(lower_words)) / max(len(lower_words), 1))
        punct_rate = float(punct_count / max(word_count, 1))

        out = dict(rec)
        out.update(
            {
                "eligible": True,
                "ineligible_reason": "",
                "full_text": c_txt,
                "text_sha256": sha256_text(c_txt),
                "word_count": int(word_count),
                "roberta_subwords": int(r_l),
                "deberta_subwords": int(d_l),
                "content_count": int(len(c_indices)),
                "function_count": int(len(f_indices)),
                "pool_c_count": int(len(pool_c)),
                "pool_f_count": int(len(pool_f)),
                "pos_ratio": float(len(c_indices) / max(cf_total, 1)),
                "mean_fertility_rob": mean_f_rob,
                "mean_fertility_mod": mean_f_mod,
                "ttr": ttr,
                "punct_rate": punct_rate,
                "quartile_imbalance": float(0.5 * (imb_c + imb_f)),
                "null_a_exact_10_rate": float(null_stats["exact_10_rate"]),
                "null_a_ov_c": float(null_stats["ov_C"]),
                "null_a_ov_f": float(null_stats["ov_F"]),
                "null_a_jacc_union": float(null_stats["jacc_union"]),
                "null_a_inter_draw_jacc": float(null_stats["inter_draw_jacc"]),
                "strict_disjoint_ov0": bool(null_stats["strict_disjoint_ov0"]),
                "single_subword_m10_eligible": bool(ss_m10),
                "single_subword_m8_eligible": bool(ss_m8),
                "pos_seq": "".join(pos_chars),
                "token_spans_json": json.dumps(spans, separators=(",", ":")),
                "U_C_idx_json": json.dumps(u_c, separators=(",", ":")),
                "U_F_idx_json": json.dumps(u_f, separators=(",", ":")),
                "M_C_idx_json": json.dumps(m_c, separators=(",", ":")),
                "M_F_idx_json": json.dumps(m_f, separators=(",", ":")),
                "NullA_idx_json": json.dumps(null_a_draws, separators=(",", ":")),
                "NullB_idx_json": "",
                "null_b_m": 0,
            }
        )
        processed.append(out)
    return processed


# ---------------------------------------------------------------------------
# Per-corpus bounded-RAM loaders (§6.1)
# ---------------------------------------------------------------------------


def load_raid_candidates(data_dir: Path, cache_out_dir: Path) -> List[Dict[str, Any]]:
    raid_path = find_existing_file(
        [data_dir / "raid_candidates.parquet", cache_out_dir / "raid_candidates.parquet"]
    )
    if raid_path is None:
        raise FileNotFoundError(
            f"raid_candidates.parquet not found in {data_dir} or {cache_out_dir}. Run B0.2a first."
        )
    df = pd.read_parquet(raid_path)
    records: List[Dict[str, Any]] = []
    for row in df.to_dict(orient="records"):
        norm_text, _ = normalize_text(str(row["full_text"]), strip_preambles=False)
        records.append(
            {
                "doc_id": str(row["doc_id"]),
                "raid_id": str(row.get("raid_id", "")),
                "adv_source_id": str(row.get("adv_source_id", "")),
                "source": "raid",
                "target_slice": str(row["target_slice"]),
                "domain": str(row.get("domain", "unknown")),
                "model": str(row.get("model", "unknown")),
                "attack": str(row.get("attack", "none")),
                "is_ai": int(row["is_ai"]),
                "esl_group": "native" if int(row["is_ai"]) == 0 else "ai",
                "cefr_level": "N" if int(row["is_ai"]) == 0 else "",
                "pair_id": str(row.get("adv_source_id", "")),
                "source_id": str(row["source_id"]),
                "prompt_id": str(row.get("prompt_id", row["source_id"])),
                "full_text": norm_text,
            }
        )
    del df
    gc.collect()
    return records


def load_detectrl_x_candidates(max_pairs_buffer: int = 1600) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Stream DetectRL-X JSONs via ijson (yajl2_c), strictly lang=='english' & split=='test'."""
    from huggingface_hub import HfApi, hf_hub_download
    import ijson

    spec = PINNED_DATASETS["detectrl_x"]
    # Restrict strictly to primary Binary general file (878 MB) instead of all 31 Binary+Ternary files (32 GB)!
    json_files = ["Binary/binary_general_open.json"]
    preferred_models = ("deepseek-v3", "gemini-2.5-flash", "gpt-4o", "qwen-max")

    pairs_by_model: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    strip_stats = {
        "human_total": 0,
        "human_stripped": 0,
        "ai_total": 0,
        "ai_stripped": 0,
        "human_courtesy_post_strip": 0,
        "ai_courtesy_post_strip": 0,
        "pattern_hits_human": Counter(),
        "pattern_hits_ai": Counter(),
    }
    courtesy_sample_count = 0
    seen_item_idx = 0

    for jf in json_files:
        local_fp = hf_hub_download(
            repo_id=spec["repo_id"],
            filename=jf,
            repo_type="dataset",
            revision=spec["revision"],
        )
        with open(local_fp, "rb") as fh:
            for item in ijson.items(fh, "item"):
                if str(item.get("lang", "")).strip().lower() != "english":
                    continue
                if str(item.get("split", "")).strip().lower() != "test":
                    continue
                h_raw = str(item.get("human_written_text") or "").strip()
                a_raw = str(item.get("llm_generated_text") or "").strip()
                if len(h_raw) < 40 or len(a_raw) < 40:
                    continue

                seen_item_idx += 1
                model_name = str(item.get("llm_model") or item.get("model") or Path(jf).stem).strip().lower()
                domain = str(item.get("domain") or item.get("dataset") or "detectrl_x").strip().lower()

                h_clean, h_meta = normalize_text(h_raw, strip_preambles=True)
                a_clean, a_meta = normalize_text(a_raw, strip_preambles=True)

                strip_stats["human_total"] += 1
                strip_stats["ai_total"] += 1
                if h_meta["preamble_stripped"]:
                    strip_stats["human_stripped"] += 1
                    for pid in h_meta["matched_pattern_ids"]:
                        strip_stats["pattern_hits_human"][str(pid)] += 1
                if a_meta["preamble_stripped"]:
                    strip_stats["ai_stripped"] += 1
                    for pid in a_meta["matched_pattern_ids"]:
                        strip_stats["pattern_hits_ai"][str(pid)] += 1
                if h_meta["post_strip_courtesy_flag"]:
                    strip_stats["human_courtesy_post_strip"] += 1
                if a_meta["post_strip_courtesy_flag"]:
                    strip_stats["ai_courtesy_post_strip"] += 1
                    if courtesy_sample_count < 5:
                        courtesy_sample_count += 1
                        # Print diagnostic snippet to stdout only (never persisted to repo JSON!)
                        print(
                            f"[b0_2b_spine][courtesy] DetectRL-X post-strip courtesy head ({model_name}): "
                            f"{a_meta['post_strip_head'][:80]!r}",
                            flush=True,
                        )

                # Deterministic cap per model bucket to stay bounded-RAM
                if len(pairs_by_model[model_name]) < max_pairs_buffer // 2:
                    pairs_by_model[model_name].append(
                        {
                            "idx": seen_item_idx,
                            "model": model_name,
                            "domain": domain,
                            "human_text": h_clean,
                            "ai_text": a_clean,
                        }
                    )
        gc.collect()

    # Prioritize frontier models present in DetectRL-X, gracefully adapting to exact names
    avail_models = sorted(
        pairs_by_model.keys(),
        key=lambda m: (0 if any(pm in m for pm in preferred_models) else 1, -len(pairs_by_model[m]), m),
    )
    chosen_models = avail_models[:4] if len(avail_models) >= 4 else avail_models
    per_model_cap = max(1, max_pairs_buffer // max(len(chosen_models), 1))

    records: List[Dict[str, Any]] = []
    model_selected_counts: Dict[str, int] = {}
    for m_name in chosen_models:
        items = sorted(pairs_by_model[m_name], key=lambda d: hash_rank_key(m_name, d["idx"], "detx"))
        picked = items[:per_model_cap]
        model_selected_counts[m_name] = len(picked)
        for p in picked:
            comp_key = f"detx_pair_{p['idx']}"
            records.append(
                {
                    "doc_id": f"detx_{p['idx']}_h",
                    "source": "detectrl_x",
                    "target_slice": "eval_ood",
                    "domain": p["domain"],
                    "model": "human",
                    "attack": "none",
                    "is_ai": 0,
                    "esl_group": "native",
                    "cefr_level": "N",
                    "pair_id": comp_key,
                    "source_id": comp_key,
                    "prompt_id": comp_key,
                    "full_text": p["human_text"],
                }
            )
            records.append(
                {
                    "doc_id": f"detx_{p['idx']}_ai",
                    "source": "detectrl_x",
                    "target_slice": "eval_ood",
                    "domain": p["domain"],
                    "model": p["model"],
                    "attack": "none",
                    "is_ai": 1,
                    "esl_group": "ai",
                    "cefr_level": "",
                    "pair_id": comp_key,
                    "source_id": comp_key,
                    "prompt_id": comp_key,
                    "full_text": p["ai_text"],
                }
            )

    diag = {
        "json_files_scanned": len(json_files),
        "available_models": {m: len(v) for m, v in pairs_by_model.items()},
        "chosen_models_buffer_pairs": model_selected_counts,
        "human_total": strip_stats["human_total"],
        "ai_total": strip_stats["ai_total"],
        "human_strip_rate": round(
            strip_stats["human_stripped"] / max(strip_stats["human_total"], 1), 5
        ),
        "ai_strip_rate": round(
            strip_stats["ai_stripped"] / max(strip_stats["ai_total"], 1), 5
        ),
        "human_courtesy_post_strip_count": strip_stats["human_courtesy_post_strip"],
        "ai_courtesy_post_strip_count": strip_stats["ai_courtesy_post_strip"],
        "pattern_hits_human": dict(strip_stats["pattern_hits_human"]),
        "pattern_hits_ai": dict(strip_stats["pattern_hits_ai"]),
    }
    return records, diag


def load_wi_locness_candidates() -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Download and parse W&I+LOCNESS JSONL ({A,B,C}.{train,dev}.json + N.dev.json)."""
    url = PINNED_DATASETS["wi_locness"]["url"]
    pairs: List[Dict[str, Any]] = []
    natives: List[Dict[str, Any]] = []
    target_names = {
        "A.train.json",
        "A.dev.json",
        "B.train.json",
        "B.dev.json",
        "C.train.json",
        "C.dev.json",
        "N.dev.json",
    }

    with tempfile.TemporaryDirectory() as tmpdir:
        tar_path = Path(tmpdir) / "wi_locness.tar.gz"
        urllib.request.urlretrieve(url, tar_path)
        with tarfile.open(tar_path, "r:gz") as tf:
            for member in tf.getmembers():
                bname = Path(member.name).name
                if bname not in target_names:
                    continue
                cefr = bname.split(".")[0].upper()
                fobj = tf.extractfile(member)
                if fobj is None:
                    continue
                for line_i, raw_line in enumerate(fobj):
                    line = raw_line.decode("utf-8", errors="ignore").strip()
                    if not line:
                        continue
                    obj = json.loads(line)
                    eid = str(obj.get("id", f"{bname}_{line_i}"))
                    raw_text = str(obj.get("text", ""))
                    if not raw_text.strip():
                        continue
                    raw_norm, _ = normalize_text(raw_text, strip_preambles=False)
                    if cefr == "N":
                        natives.append(
                            {
                                "doc_id": f"wi_N_{eid}",
                                "source": "wi_locness",
                                "target_slice": "eval_esl",
                                "domain": "essay",
                                "model": "human",
                                "attack": "none",
                                "is_ai": 0,
                                "esl_group": "native_locness",
                                "cefr_level": "N",
                                "pair_id": f"wi_N_{eid}",
                                "source_id": f"wi_src_{eid}",
                                "prompt_id": f"wi_src_{eid}",
                                "full_text": raw_norm,
                            }
                        )
                    else:
                        edits_lists = obj.get("edits") or []
                        first_annotator_edits = (
                            edits_lists[0][1]
                            if edits_lists and isinstance(edits_lists[0], list) and len(edits_lists[0]) == 2 and isinstance(edits_lists[0][1], list)
                            else (edits_lists[0] if edits_lists and isinstance(edits_lists[0], list) else [])
                        )
                        edited_text = apply_wi_edits(raw_text, first_annotator_edits)
                        ed_norm, _ = normalize_text(edited_text, strip_preambles=False)
                        pid = f"wi_{cefr}_{eid}"
                        pairs.append(
                            {
                                "pair_id": pid,
                                "cefr": cefr,
                                "raw": {
                                    "doc_id": f"{pid}_raw",
                                    "source": "wi_locness",
                                    "target_slice": "eval_esl",
                                    "domain": "essay",
                                    "model": "human",
                                    "attack": "none",
                                    "is_ai": 0,
                                    "esl_group": "esl_raw",
                                    "cefr_level": cefr,
                                    "pair_id": pid,
                                    "source_id": f"wi_src_{eid}",
                                    "prompt_id": f"wi_src_{eid}",
                                    "full_text": raw_norm,
                                },
                                "edited": {
                                    "doc_id": f"{pid}_edited",
                                    "source": "wi_locness",
                                    "target_slice": "eval_esl",
                                    "domain": "essay",
                                    "model": "human",
                                    "attack": "native_edit",
                                    "is_ai": 0,
                                    "esl_group": "esl_edited",
                                    "cefr_level": cefr,
                                    "pair_id": pid,
                                    "source_id": f"wi_src_{eid}",
                                    "prompt_id": f"wi_src_{eid}",
                                    "full_text": ed_norm,
                                },
                            }
                        )
    return pairs, natives


def load_ellipse_candidates() -> List[Dict[str, Any]]:
    """Load ELLIPSE train.csv + password-protected test.zip (pwd=b'ellipse_test')."""
    api_url = "https://api.github.com/repos/scrosseye/ELLIPSE-Corpus/contents"
    req = urllib.request.Request(api_url, headers={"User-Agent": "toposhear-spine-builder"})
    with urllib.request.urlopen(req, timeout=20) as resp:
        entries = json.loads(resp.read().decode("utf-8"))

    rows_out: List[Dict[str, Any]] = []
    seen_ids: Set[str] = set()

    def _ingest_csv_bytes(data: bytes, tag: str) -> None:
        text_stream = io.StringIO(data.decode("utf-8-sig", errors="replace"))
        reader = csv.DictReader(text_stream)
        for idx, r in enumerate(reader):
            txt = str(r.get("full_text") or r.get("text") or r.get("essay") or "").strip()
            if len(txt) < 40:
                continue
            eid = str(r.get("text_id_kaggle") or r.get("text_id") or r.get("id") or f"{tag}_{idx}")
            if eid in seen_ids:
                continue
            seen_ids.add(eid)
            norm_txt, _ = normalize_text(txt, strip_preambles=False)
            # Proficiency composite for stratification across Cohesion/Syntax/Grammar/Vocab
            score_vals: List[float] = []
            for k in ("Cohesion", "Syntax", "Vocabulary", "Grammar", "cohesion", "syntax", "vocabulary", "grammar"):
                v = r.get(k)
                if v is not None and str(v).strip():
                    try:
                        score_vals.append(float(v))
                    except ValueError:
                        pass
            prof_bin = f"prof_{int(round(np.mean(score_vals)))}" if score_vals else "prof_unk"
            rows_out.append(
                {
                    "doc_id": f"ellipse_{eid}",
                    "source": "ellipse",
                    "target_slice": "eval_esl",
                    "domain": prof_bin,
                    "model": "human",
                    "attack": "none",
                    "is_ai": 0,
                    "esl_group": "esl_raw",
                    "cefr_level": prof_bin,
                    "pair_id": f"ellipse_{eid}",
                    "source_id": f"ellipse_src_{eid}",
                    "prompt_id": f"ellipse_src_{eid}",
                    "full_text": norm_txt,
                }
            )

    for entry in entries:
        name = str(entry.get("name", ""))
        dl = entry.get("download_url")
        if not dl:
            continue
        low = name.lower()
        if low.endswith(".csv") and ("train" in low or "ellipse" in low):
            with urllib.request.urlopen(dl, timeout=30) as resp:
                _ingest_csv_bytes(resp.read(), tag=Path(name).stem)
        elif low.endswith(".zip") and "test" in low:
            with urllib.request.urlopen(dl, timeout=30) as resp:
                zbytes = resp.read()
            with zipfile.ZipFile(io.BytesIO(zbytes)) as zf:
                for member in zf.namelist():
                    if member.lower().endswith(".csv"):
                        pwd = str(PINNED_DATASETS["ellipse"]["test_zip_password"]).encode("utf-8")
                        raw_csv = zf.read(member, pwd=pwd)
                        _ingest_csv_bytes(raw_csv, tag="test")
    return rows_out


def load_persuade_candidates(max_per_group: int = 800) -> List[Dict[str, Any]]:
    """Load PERSUADE 2.0 CSV with ell_status.strip() strictly in {'Yes', 'No'}."""
    from huggingface_hub import HfApi, hf_hub_download

    spec = PINNED_DATASETS["persuade"]
    api = HfApi()
    files = api.list_repo_files(repo_id=spec["repo_id"], repo_type="dataset", revision=spec["revision"])
    csv_files = sorted(
        (f for f in files if f.lower().endswith(".csv")),
        key=lambda fn: (0 if "train" in fn.lower() else (1 if "val" in fn.lower() else 2), fn),
    )
    if not csv_files:
        raise FileNotFoundError(f"No CSV found in {spec['repo_id']}@{spec['revision']}")

    yes_rows: List[Dict[str, Any]] = []
    no_rows: List[Dict[str, Any]] = []
    seen_eids: Set[str] = set()
    for csv_fn in csv_files:
        if len(yes_rows) >= max_per_group * 2 and len(no_rows) >= max_per_group * 2:
            break
        local_csv = hf_hub_download(
            repo_id=spec["repo_id"],
            filename=csv_fn,
            repo_type="dataset",
            revision=spec["revision"],
        )
        with open(local_csv, "r", encoding="utf-8-sig", newline="") as fh:
            reader = csv.DictReader(fh)
            for idx, r in enumerate(reader):
                ell = str(r.get("ell_status") or "").strip()
                if ell not in {"Yes", "No"}:
                    continue
                txt = str(r.get("full_text") or r.get("essay") or r.get("text") or "").strip()
                if len(txt) < 40:
                    continue
                eid = str(r.get("essay_id_comp") or r.get("essay_id") or r.get("id") or f"{csv_fn}_{idx}")
                if eid in seen_eids:
                    continue
                seen_eids.add(eid)
                norm_txt, _ = normalize_text(txt, strip_preambles=False)
                rec = {
                    "doc_id": f"persuade_{eid}",
                    "source": "persuade",
                    "target_slice": "eval_esl",
                    "domain": str(r.get("prompt_name") or "essay").strip().lower(),
                    "model": "human",
                    "attack": "none",
                    "is_ai": 0,
                    "esl_group": "esl_raw" if ell == "Yes" else "native_persuade",
                    "cefr_level": "ELL" if ell == "Yes" else "N",
                    "pair_id": f"persuade_{eid}",
                    "source_id": f"persuade_src_{eid}",
                    "prompt_id": f"persuade_src_{eid}",
                    "full_text": norm_txt,
                }
                if ell == "Yes":
                    yes_rows.append(rec)
                else:
                    no_rows.append(rec)

    yes_rows.sort(key=lambda d: hash_rank_key(d["doc_id"], "persuade_yes"))
    no_rows.sort(key=lambda d: hash_rank_key(d["doc_id"], "persuade_no"))
    return yes_rows[:max_per_group] + no_rows[:max_per_group]


def load_mage_candidates(max_per_class: int = 600) -> List[Dict[str, Any]]:
    """Load MAGE test.csv with utf-8-sig, verifying src.endswith('_human')==(label==1) & inverting is_ai."""
    from huggingface_hub import hf_hub_download

    spec = PINNED_DATASETS["mage"]
    local_csv = hf_hub_download(
        repo_id=spec["repo_id"],
        filename=spec["filename"],
        repo_type="dataset",
        revision=spec["revision"],
    )
    h_rows: List[Dict[str, Any]] = []
    a_rows: List[Dict[str, Any]] = []
    with open(local_csv, "r", encoding="utf-8-sig", newline="") as fh:
        reader = csv.DictReader(fh)
        for idx, r in enumerate(reader):
            lbl = int(r["label"])
            src = str(r.get("src", ""))
            assert src.endswith("_human") == (lbl == 1), (
                f"MAGE polarity check failed at row {idx}: src={src}, label={lbl}"
            )
            is_ai = int(lbl == 0)
            txt = str(r.get("text") or "").strip()
            if len(txt) < 40:
                continue
            norm_txt, _ = normalize_text(txt, strip_preambles=False)
            rec = {
                "doc_id": f"mage_{idx}",
                "source": "mage",
                "target_slice": "eval_ood",
                "domain": src.split("_")[0].lower() if "_" in src else "mage",
                "model": "human" if is_ai == 0 else src.lower(),
                "attack": "none",
                "is_ai": is_ai,
                "esl_group": "native" if is_ai == 0 else "ai",
                "cefr_level": "N" if is_ai == 0 else "",
                "pair_id": f"mage_{idx}",
                "source_id": f"mage_src_{idx}",
                "prompt_id": f"mage_src_{idx}",
                "full_text": norm_txt,
            }
            if is_ai == 0:
                h_rows.append(rec)
            else:
                a_rows.append(rec)

    h_rows.sort(key=lambda d: hash_rank_key(d["doc_id"], "mage_h"))
    a_rows.sort(key=lambda d: hash_rank_key(d["doc_id"], "mage_a"))
    return h_rows[:max_per_class] + a_rows[:max_per_class]


# ---------------------------------------------------------------------------
# Stratified selection & Gate-0 audit
# ---------------------------------------------------------------------------


def _stratified_take(
    items: Sequence[Dict[str, Any]],
    n_target: int,
    key_fn: Any,
    salt: str,
) -> List[Dict[str, Any]]:
    groups: Dict[Any, List[Dict[str, Any]]] = defaultdict(list)
    for it in items:
        groups[key_fn(it)].append(it)
    for k in groups:
        groups[k].sort(key=lambda d: hash_rank_key(str(d["doc_id"]), salt))
    keys = sorted(groups.keys(), key=str)
    out: List[Dict[str, Any]] = []
    pos = 0
    while len(out) < n_target:
        added = False
        for k in keys:
            if pos < len(groups[k]):
                out.append(groups[k][pos])
                added = True
                if len(out) >= n_target:
                    break
        if not added:
            break
        pos += 1
    return out


def run_shallow_auroc_probe(df: pd.DataFrame) -> float:
    """Gate-0 shallow feature 5-fold component-GroupKFold LR AUROC (< 0.99 required)."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import GroupKFold
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    y = df["is_ai"].to_numpy(dtype=int)
    if len(np.unique(y)) < 2 or len(df) < 20:
        return float("nan")
    X = df[["word_count", "roberta_subwords", "pos_ratio", "ttr", "punct_rate"]].to_numpy(dtype=np.float64)
    groups = df["component_id"].astype(str).to_numpy()
    n_splits = min(5, len(np.unique(groups)))
    if n_splits < 2:
        return float("nan")
    gkf = GroupKFold(n_splits=n_splits)
    oof = np.zeros(len(df), dtype=np.float64)
    for tr, va in gkf.split(X, y, groups):
        if len(np.unique(y[tr])) < 2:
            oof[va] = 0.5
            continue
        pipe = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, C=1.0))
        pipe.fit(X[tr], y[tr])
        oof[va] = pipe.predict_proba(X[va])[:, 1]
    return float(roc_auc_score(y, oof))


def build_spine_and_pilot(
    cfg: Any,
    n_process: int,
) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, Any]]:
    from transformers import AutoTokenizer

    nlp = ensure_spacy_model()
    rob_tok = AutoTokenizer.from_pretrained(
        PINNED_MODELS["roberta-large"]["repo_id"],
        revision=PINNED_MODELS["roberta-large"]["revision"],
        use_fast=True,
    )
    mod_tok = AutoTokenizer.from_pretrained(
        PINNED_MODELS["modernbert-large"]["repo_id"],
        revision=PINNED_MODELS["modernbert-large"]["revision"],
        use_fast=True,
    )
    deb_tok = load_deberta_tokenizer(
        PINNED_MODELS["deberta-v3-large"]["repo_id"],
        PINNED_MODELS["deberta-v3-large"]["revision"],
    )

    attrition: Dict[str, Any] = {}

    # 1. RAID candidates
    print("[b0_2b_spine] Processing RAID candidates...", flush=True)
    raid_raw = load_raid_candidates(cfg.data_dir, cfg.cache_out_dir)
    raid_proc = process_documents_batch(raid_raw, nlp, rob_tok, mod_tok, deb_tok, n_process=n_process)
    del raid_raw
    gc.collect()

    # Measure clean vs article_deletion eligibility retention gap on eval_raid AI
    eval_raid_ai = [r for r in raid_proc if r["target_slice"] == "eval_raid" and r["is_ai"] == 1]
    clean_ai = [r for r in eval_raid_ai if r["attack"] == "none"]
    art_del_ai = [r for r in eval_raid_ai if r["attack"] == "article_deletion"]
    clean_ret = sum(1 for r in clean_ai if r["eligible"]) / max(len(clean_ai), 1)
    art_del_ret = sum(1 for r in art_del_ai if r["eligible"]) / max(len(art_del_ai), 1)
    art_del_gap = abs(clean_ret - art_del_ret)
    attrition["raid_eval_clean_retention"] = round(clean_ret, 4)
    attrition["raid_eval_article_deletion_retention"] = round(art_del_ret, 4)
    attrition["raid_eval_clean_vs_article_deletion_gap"] = round(art_del_gap, 4)

    raid_elig = [r for r in raid_proc if r["eligible"]]
    del raid_proc
    gc.collect()

    # Select RAID spine slices
    dev_h = _stratified_take(
        [r for r in raid_elig if r["target_slice"] == "dev_fit" and r["is_ai"] == 0],
        500,
        lambda d: d["domain"],
        "dev_h",
    )
    dev_ai = _stratified_take(
        [r for r in raid_elig if r["target_slice"] == "dev_fit" and r["is_ai"] == 1],
        500,
        lambda d: (d["domain"], d["model"]),
        "dev_ai",
    )
    for r in dev_h + dev_ai:
        r["split"] = "dev_fit"
        r["sub_slice"] = "raid_dev_fit"

    # calib: 800 unique native human components + 600 AI
    calib_h_unique: Dict[str, Dict[str, Any]] = {}
    for r in sorted(
        (x for x in raid_elig if x["target_slice"] == "calib" and x["is_ai"] == 0),
        key=lambda d: hash_rank_key(d["doc_id"], "calib_h"),
    ):
        calib_h_unique.setdefault(r["source_id"], r)
    calib_h = _stratified_take(list(calib_h_unique.values()), 800, lambda d: d["domain"], "calib_h_s")
    calib_ai = _stratified_take(
        [r for r in raid_elig if r["target_slice"] == "calib" and r["is_ai"] == 1],
        600,
        lambda d: (d["domain"], d["model"]),
        "calib_ai",
    )
    for r in calib_h + calib_ai:
        r["split"] = "calib"
        r["sub_slice"] = "raid_calib"

    # eval_raid (1,200): 400 human + 800 OOD AI (200 clean + 200 paraphrase + 200 synonym + 200 article_deletion)
    # Enforcing joint clean+attacked pair eligibility!
    eval_h = _stratified_take(
        [r for r in raid_elig if r["target_slice"] == "eval_raid" and r["is_ai"] == 0],
        400,
        lambda d: d["domain"],
        "eval_h",
    )
    ev_ai_elig = [r for r in raid_elig if r["target_slice"] == "eval_raid" and r["is_ai"] == 1]
    ev_clean_map = {r["raid_id"]: r for r in ev_ai_elig if r["attack"] == "none"}
    ev_atk_map: Dict[str, Dict[str, Dict[str, Any]]] = defaultdict(dict)
    for r in ev_ai_elig:
        if r["attack"] != "none" and r["adv_source_id"] in ev_clean_map:
            ev_atk_map[r["adv_source_id"]][r["attack"]] = r

    # Prefer parents with all 3 eligible attacks, then fill remaining per attack from jointly-eligible pairs
    full_parents = [pid for pid, m in ev_atk_map.items() if len(m) == 3]
    full_parents.sort(key=lambda pid: hash_rank_key(pid, "eval_raid_pair"))
    picked_parents = full_parents[:200]
    eval_ai_selected: List[Dict[str, Any]] = []
    for pid in picked_parents:
        eval_ai_selected.append(ev_clean_map[pid])
        for atk in ("paraphrase", "synonym", "article_deletion"):
            eval_ai_selected.append(ev_atk_map[pid][atk])
    if len(eval_ai_selected) < 800:
        used_ids = {r["doc_id"] for r in eval_ai_selected}
        for atk, need_n in (("none", 200), ("paraphrase", 200), ("synonym", 200), ("article_deletion", 200)):
            have = sum(1 for r in eval_ai_selected if r["attack"] == atk)
            if have < need_n:
                cands = [
                    r
                    for r in ev_ai_elig
                    if r["attack"] == atk
                    and r["doc_id"] not in used_ids
                    and (atk == "none" or r["adv_source_id"] in ev_clean_map)
                ]
                extra = _stratified_take(cands, need_n - have, lambda d: (d["domain"], d["model"]), f"ev_{atk}")
                for r in extra:
                    eval_ai_selected.append(r)
                    used_ids.add(r["doc_id"])

    for r in eval_h + eval_ai_selected:
        r["split"] = "eval_raid"
        r["sub_slice"] = f"raid_eval_{r['attack']}"

    # Stage-0 pilot RAID (700: 300 native H + 200 clean AI + 200 attacked AI)
    pilot_raid_h = _stratified_take(
        [r for r in raid_elig if r["target_slice"] == "stage0_pilot" and r["is_ai"] == 0],
        300,
        lambda d: d["domain"],
        "pilot_h",
    )
    pilot_raid_clean = _stratified_take(
        [r for r in raid_elig if r["target_slice"] == "stage0_pilot" and r["is_ai"] == 1 and r["attack"] == "none"],
        200,
        lambda d: (d["domain"], d["model"]),
        "pilot_clean",
    )
    pilot_raid_atk = _stratified_take(
        [r for r in raid_elig if r["target_slice"] == "stage0_pilot" and r["is_ai"] == 1 and r["attack"] != "none"],
        200,
        lambda d: (d["attack"], d["domain"]),
        "pilot_atk",
    )
    for r in pilot_raid_h + pilot_raid_clean + pilot_raid_atk:
        r["split"] = "stage0_pilot"
        r["sub_slice"] = "pilot_raid_h" if r["is_ai"] == 0 else f"pilot_raid_{r['attack']}"

    # Slice 3 RAID held-out originals (up to 150 RAID wiki/abstracts + 50 PERSUADE native = 200)
    slice3_raid = _stratified_take(
        [r for r in raid_elig if r["target_slice"] == "slice3_originals"],
        150,
        lambda d: d["domain"],
        "slice3_raid",
    )
    for r in slice3_raid:
        r["split"] = "eval_slice3"
        r["sub_slice"] = "slice3_orig_raid"

    # Check for verified pre-processed non-RAID cache from parallel burst B0.2b_nonraid
    nonraid_cache_path = find_existing_file(
        [cfg.data_dir / "nonraid_processed.parquet", cfg.cache_out_dir / "nonraid_processed.parquet"]
    )
    nonraid_man_path = find_existing_file(
        [cfg.repo_dir / "manifests" / "b0_2b_nonraid.json", cfg.repo_out_dir / "manifests" / "b0_2b_nonraid.json"]
    )
    df_nonraid: Optional[pd.DataFrame] = None
    nonraid_stats: Dict[str, Any] = {}
    if nonraid_cache_path is not None and nonraid_man_path is not None:
        nonraid_man = json.loads(nonraid_man_path.read_text(encoding="utf-8"))
        expected_nr_sha = (nonraid_man.get("private_cache") or {}).get("sha256")
        if expected_nr_sha:
            verify_cache_sha256(nonraid_cache_path, str(expected_nr_sha))
        df_nonraid = pd.read_parquet(nonraid_cache_path)
        nonraid_stats = dict(nonraid_man.get("stats") or {})
        attrition["nonraid_reused_from_cache"] = True
        attrition["nonraid_cache_sha256"] = str(expected_nr_sha or "")
        print(
            f"[b0_2b_spine] Reusing SHA-256-verified nonraid_processed.parquet ({len(df_nonraid)} rows)",
            flush=True,
        )

    # 2. DetectRL-X (1,200 OOD eval: 600 H + 600 AI)
    if df_nonraid is not None and "detectrl_x" in nonraid_stats:
        print("[b0_2b_spine] Loading DetectRL-X from verified B0.2b_nonraid cache...", flush=True)
        detx_proc = df_nonraid.loc[df_nonraid["source"] == "detectrl_x"].to_dict(orient="records")
        detx_diag = dict(nonraid_stats["detectrl_x"])
    else:
        print("[b0_2b_spine] Streaming DetectRL-X...", flush=True)
        detx_raw, detx_diag = load_detectrl_x_candidates(max_pairs_buffer=1600)
        detx_proc = process_documents_batch(detx_raw, nlp, rob_tok, mod_tok, deb_tok, n_process=n_process)
        del detx_raw
        gc.collect()
    detx_by_pair: Dict[str, Dict[int, Dict[str, Any]]] = defaultdict(dict)
    for r in detx_proc:
        if r["eligible"]:
            detx_by_pair[r["pair_id"]][int(r["is_ai"])] = r
    joint_detx_pairs = [
        (m[0], m[1])
        for pid, m in sorted(detx_by_pair.items(), key=lambda kv: hash_rank_key(kv[0], "detx_sel"))
        if 0 in m and 1 in m
    ]
    # Stratify pairs across frontier AI models
    picked_detx_pairs = _stratified_take(
        [{"doc_id": h["doc_id"], "model": a["model"], "h": h, "a": a} for h, a in joint_detx_pairs],
        600,
        lambda d: d["model"],
        "detx_strat",
    )
    detx_selected: List[Dict[str, Any]] = []
    for item in picked_detx_pairs:
        for doc_r in (item["h"], item["a"]):
            doc_r["split"] = "eval_ood"
            doc_r["sub_slice"] = "detectrl_x"
            detx_selected.append(doc_r)
    detx_diag["selected_docs"] = len(detx_selected)
    detx_diag["selected_by_model"] = dict(
        Counter(r["model"] for r in detx_selected if r["is_ai"] == 1)
    )
    del detx_proc
    gc.collect()

    # 3. W&I+LOCNESS (up to 450 eval + unused for Stage-0 pilot ESL)
    if df_nonraid is not None and "wi_locness_cefr_funnel" in nonraid_stats:
        print("[b0_2b_spine] Loading W&I+LOCNESS from verified B0.2b_nonraid cache...", flush=True)
        wi_sub = df_nonraid.loc[df_nonraid["source"] == "wi_locness"]
        wi_flat_proc = wi_sub.loc[wi_sub["esl_group"] != "native_locness"].to_dict(orient="records")
        wi_nat_proc = wi_sub.loc[wi_sub["esl_group"] == "native_locness"].to_dict(orient="records")
    else:
        print("[b0_2b_spine] Loading W&I+LOCNESS...", flush=True)
        wi_pairs_raw, wi_natives_raw = load_wi_locness_candidates()
        wi_flat_raw: List[Dict[str, Any]] = []
        for p in wi_pairs_raw:
            wi_flat_raw.append(p["raw"])
            wi_flat_raw.append(p["edited"])
        wi_flat_proc = process_documents_batch(wi_flat_raw, nlp, rob_tok, mod_tok, deb_tok, n_process=n_process)
        wi_nat_proc = process_documents_batch(wi_natives_raw, nlp, rob_tok, mod_tok, deb_tok, n_process=n_process)
        del wi_flat_raw, wi_natives_raw
        gc.collect()

    wi_pair_map: Dict[str, Dict[str, Dict[str, Any]]] = defaultdict(dict)
    for r in wi_flat_proc:
        role = "edited" if r["esl_group"] == "esl_edited" else "raw"
        wi_pair_map[r["pair_id"]][role] = r

    cefr_funnel: Dict[str, Dict[str, Any]] = {}
    joint_wi_pairs: List[Dict[str, Any]] = []
    cached_cefr_funnel = nonraid_stats.get("wi_locness_cefr_funnel") if df_nonraid is not None else None
    for level in ("A", "B", "C"):
        lvl_pids = [pid for pid, m in wi_pair_map.items() if m.get("raw", {}).get("cefr_level") == level]
        elig_pids = [
            pid
            for pid in lvl_pids
            if wi_pair_map[pid].get("raw", {}).get("eligible")
            and wi_pair_map[pid].get("edited", {}).get("eligible")
        ]
        if cached_cefr_funnel and level in cached_cefr_funnel:
            cefr_funnel[level] = dict(cached_cefr_funnel[level])
            assert int(cefr_funnel[level]["joint_eligible_pairs"]) == len(elig_pids), (
                f"W&I cache mismatch on CEFR {level}: {cefr_funnel[level]['joint_eligible_pairs']} != {len(elig_pids)}"
            )
        else:
            ret = len(elig_pids) / max(len(lvl_pids), 1)
            cefr_funnel[level] = {
                "total_pairs": len(lvl_pids),
                "joint_eligible_pairs": len(elig_pids),
                "retention_rate": round(ret, 4),
            }
        for pid in elig_pids:
            joint_wi_pairs.append(
                {
                    "doc_id": pid,
                    "cefr": level,
                    "raw": wi_pair_map[pid]["raw"],
                    "edited": wi_pair_map[pid]["edited"],
                }
            )
    wi_nat_elig = [r for r in wi_nat_proc if r["eligible"]]
    if cached_cefr_funnel and "N" in cached_cefr_funnel:
        cefr_funnel["N"] = dict(cached_cefr_funnel["N"])
    else:
        cefr_funnel["N"] = {
            "total_docs": len(wi_nat_proc),
            "eligible_docs": len(wi_nat_elig),
            "retention_rate": round(len(wi_nat_elig) / max(len(wi_nat_proc), 1), 4),
        }
    attrition["wi_locness_cefr_funnel"] = cefr_funnel

    eval_wi_pairs = _stratified_take(joint_wi_pairs, 200, lambda d: d["cefr"], "wi_eval_pairs")
    eval_wi_pids = {p["doc_id"] for p in eval_wi_pairs}
    eval_wi_docs: List[Dict[str, Any]] = []
    for p in eval_wi_pairs:
        for role_r in (p["raw"], p["edited"]):
            role_r["split"] = "eval_esl"
            role_r["sub_slice"] = f"wi_{role_r['esl_group']}"
            eval_wi_docs.append(role_r)
    eval_wi_nat = sorted(wi_nat_elig, key=lambda d: hash_rank_key(d["doc_id"], "wi_nat"))[:50]
    for r in eval_wi_nat:
        r["split"] = "eval_esl"
        r["sub_slice"] = "wi_native_locness"
        eval_wi_docs.append(r)

    # Unused W&I pairs for Stage-0 pilot ESL (100 docs: 50 raw + 50 edited)
    unused_wi_pairs = [p for p in joint_wi_pairs if p["doc_id"] not in eval_wi_pids]
    pilot_wi_pairs = _stratified_take(unused_wi_pairs, 50, lambda d: d["cefr"], "wi_pilot_pairs")
    pilot_esl_docs: List[Dict[str, Any]] = []
    for p in pilot_wi_pairs:
        for role_r in (p["raw"], p["edited"]):
            role_r["split"] = "stage0_pilot"
            role_r["sub_slice"] = f"pilot_wi_{role_r['esl_group']}"
            pilot_esl_docs.append(role_r)

    # 4. ELLIPSE (350 eval + 100 unused for Stage-0 pilot ESL)
    if df_nonraid is not None and "ellipse" in nonraid_stats:
        print("[b0_2b_spine] Loading ELLIPSE from verified B0.2b_nonraid cache...", flush=True)
        ell_elig = df_nonraid.loc[df_nonraid["source"] == "ellipse"].to_dict(orient="records")
        attrition["ellipse_retention"] = float(nonraid_stats["ellipse"]["retention"])
    else:
        print("[b0_2b_spine] Loading ELLIPSE...", flush=True)
        ell_raw = load_ellipse_candidates()
        ell_proc = process_documents_batch(ell_raw, nlp, rob_tok, mod_tok, deb_tok, n_process=n_process)
        del ell_raw
        gc.collect()
        ell_elig = [r for r in ell_proc if r["eligible"]]
        attrition["ellipse_retention"] = round(len(ell_elig) / max(len(ell_proc), 1), 4)
    eval_ell = _stratified_take(ell_elig, 350, lambda d: d["domain"], "ell_eval")
    eval_ell_ids = {r["doc_id"] for r in eval_ell}
    for r in eval_ell:
        r["split"] = "eval_esl"
        r["sub_slice"] = "ellipse_esl"
    unused_ell = [r for r in ell_elig if r["doc_id"] not in eval_ell_ids]
    need_pilot_ell = max(0, 200 - len(pilot_esl_docs))
    pilot_ell = _stratified_take(unused_ell, need_pilot_ell, lambda d: d["domain"], "ell_pilot")
    for r in pilot_ell:
        r["split"] = "stage0_pilot"
        r["sub_slice"] = "pilot_ellipse_esl"
        pilot_esl_docs.append(r)

    # 5. PERSUADE 2.0 (200 eval: 100 native + 100 ELL; plus up to 50 held-out native for Slice 3)
    if df_nonraid is not None and "persuade" in nonraid_stats:
        print("[b0_2b_spine] Loading PERSUADE 2.0 from verified B0.2b_nonraid cache...", flush=True)
        pers_elig = df_nonraid.loc[df_nonraid["source"] == "persuade"].to_dict(orient="records")
        attrition["persuade_retention"] = float(nonraid_stats["persuade"]["retention"])
    else:
        print("[b0_2b_spine] Loading PERSUADE 2.0...", flush=True)
        pers_raw = load_persuade_candidates(max_per_group=800)
        pers_proc = process_documents_batch(pers_raw, nlp, rob_tok, mod_tok, deb_tok, n_process=n_process)
        del pers_raw
        gc.collect()
        pers_elig = [r for r in pers_proc if r["eligible"]]
        attrition["persuade_retention"] = round(len(pers_elig) / max(len(pers_proc), 1), 4)
    pers_nat = _stratified_take(
        [r for r in pers_elig if r["esl_group"] == "native_persuade"], 150, lambda d: d["domain"], "pers_nat"
    )
    pers_ell = _stratified_take(
        [r for r in pers_elig if r["esl_group"] == "esl_raw"], 100, lambda d: d["domain"], "pers_ell"
    )
    eval_pers_nat = pers_nat[:100]
    slice3_pers = pers_nat[100 : 100 + max(0, 200 - len(slice3_raid))]
    for r in eval_pers_nat + pers_ell:
        r["split"] = "eval_esl"
        r["sub_slice"] = f"persuade_{r['esl_group']}"
    for r in slice3_pers:
        r["split"] = "eval_slice3"
        r["sub_slice"] = "slice3_orig_persuade"

    # 6. MAGE (400 OOD eval: 200 H + 200 AI)
    if df_nonraid is not None and "mage" in nonraid_stats:
        print("[b0_2b_spine] Loading MAGE from verified B0.2b_nonraid cache...", flush=True)
        mage_elig = df_nonraid.loc[df_nonraid["source"] == "mage"].to_dict(orient="records")
        attrition["mage_retention"] = float(nonraid_stats["mage"]["retention"])
    else:
        print("[b0_2b_spine] Loading MAGE...", flush=True)
        mage_raw = load_mage_candidates(max_per_class=600)
        mage_proc = process_documents_batch(mage_raw, nlp, rob_tok, mod_tok, deb_tok, n_process=n_process)
        del mage_raw
        gc.collect()
        mage_elig = [r for r in mage_proc if r["eligible"]]
        attrition["mage_retention"] = round(len(mage_elig) / max(len(mage_proc), 1), 4)
    if df_nonraid is not None:
        del df_nonraid
        gc.collect()
    mage_h = _stratified_take([r for r in mage_elig if r["is_ai"] == 0], 200, lambda d: d["domain"], "mage_h_s")
    mage_a = _stratified_take([r for r in mage_elig if r["is_ai"] == 1], 200, lambda d: d["domain"], "mage_a_s")
    for r in mage_h + mage_a:
        r["split"] = "eval_ood"
        r["sub_slice"] = "mage"

    spine_rows = (
        dev_h
        + dev_ai
        + calib_h
        + calib_ai
        + eval_h
        + eval_ai_selected
        + detx_selected
        + slice3_raid
        + slice3_pers
        + eval_wi_docs
        + eval_ell
        + eval_pers_nat
        + pers_ell
        + mage_h
        + mage_a
    )
    pilot_rows = pilot_raid_h + pilot_raid_clean + pilot_raid_atk + pilot_esl_docs

    # Global union-find connected components across BOTH spine and pilot (Gate-0 leak detection!)
    combined = spine_rows + pilot_rows
    comp_ids = build_connected_components(
        [str(r["doc_id"]) for r in combined],
        [r.get("source_id") for r in combined],
        [r.get("prompt_id") for r in combined],
        [str(r["text_sha256"]) for r in combined],
        [str(r["full_text"]) for r in combined],
        minhash_threshold=0.85,
    )
    for rec, cid in zip(combined, comp_ids):
        rec["component_id"] = cid

    n_spine = len(spine_rows)
    df_spine = pd.DataFrame(combined[:n_spine])
    df_pilot = pd.DataFrame(combined[n_spine:])

    # Remove any rare MinHash bridge rows that cross split boundaries (Gate-0 hygiene)
    def _split_group(sp: str) -> str:
        if sp in {"dev_fit", "calib", "stage0_pilot"}:
            return sp
        return "final_eval"

    comp_to_groups: Dict[str, Set[str]] = defaultdict(set)
    for rec in combined:
        comp_to_groups[rec["component_id"]].add(_split_group(rec["split"]))
    bridge_comps = {c for c, gs in comp_to_groups.items() if len(gs) > 1}
    bridge_removed = 0
    if bridge_comps:
        before_total = len(df_spine) + len(df_pilot)
        df_spine = df_spine.loc[~df_spine["component_id"].isin(bridge_comps)].reset_index(drop=True)
        df_pilot = df_pilot.loc[~df_pilot["component_id"].isin(bridge_comps)].reset_index(drop=True)
        bridge_removed = before_total - (len(df_spine) + len(df_pilot))

    # Hard Gate-0 component disjointness assertions!
    c_dev = set(df_spine.loc[df_spine["split"] == "dev_fit", "component_id"])
    c_calib = set(df_spine.loc[df_spine["split"] == "calib", "component_id"])
    c_eval = set(df_spine.loc[~df_spine["split"].isin(["dev_fit", "calib"]), "component_id"])
    c_pilot = set(df_pilot["component_id"])

    assert not (c_dev & c_calib), "Gate-0 FAIL: dev_fit and calib share components!"
    assert not (c_dev & c_eval), "Gate-0 FAIL: dev_fit and eval share components!"
    assert not (c_calib & c_eval), "Gate-0 FAIL: calib and eval share components!"
    assert not (c_pilot & (c_calib | c_eval)), (
        "Gate-0 FAIL: comp(Stage0_pilot) ∩ (comp(calib) ∪ comp(final_eval)) != empty!"
    )

    # Gate-0 shallow AUROC & source-label determinism checks
    shallow_aurocs: Dict[str, float] = {}
    for label_name, sub_df in [
        ("dev_fit", df_spine.loc[df_spine["split"] == "dev_fit"]),
        ("calib", df_spine.loc[df_spine["split"] == "calib"]),
        ("eval_raid", df_spine.loc[df_spine["split"] == "eval_raid"]),
        ("detectrl_x", df_spine.loc[df_spine["source"] == "detectrl_x"]),
        ("mage", df_spine.loc[df_spine["source"] == "mage"]),
        ("stage0_pilot_raid", df_pilot.loc[df_pilot["source"] == "raid"]),
    ]:
        auc = run_shallow_auroc_probe(sub_df)
        shallow_aurocs[label_name] = round(auc, 4) if not np.isnan(auc) else -1.0

    max_shallow_auroc = max((v for v in shallow_aurocs.values() if v >= 0.0), default=0.0)
    assert max_shallow_auroc < 0.99, f"Gate-0 FAIL: shallow AUROC >= 0.99 ({shallow_aurocs})"

    # Zero source-label determinism check inside binary training/eval splits
    determinism_violations: List[str] = []
    for sp in ("dev_fit", "calib", "eval_raid"):
        sub = df_spine.loc[df_spine["split"] == sp]
        for src_val, grp in sub.groupby("source"):
            if grp["is_ai"].nunique() < 2:
                determinism_violations.append(f"{sp}:{src_val}")
    assert not determinism_violations, f"Gate-0 FAIL: source-label determinism in {determinism_violations}"

    cefr_a_ret = float(cefr_funnel["A"]["retention_rate"])
    cefr_a_gate_ok = cefr_a_ret >= 0.70
    art_del_gap_gate_ok = art_del_gap <= 0.10

    # Single-subword-only coverage stats by sub_slice
    ss_coverage = {}
    for sl, grp in df_spine.groupby("sub_slice"):
        ss_coverage[str(sl)] = {
            "n": int(len(grp)),
            "m10_pct": round(float(grp["single_subword_m10_eligible"].mean()) * 100.0, 2),
            "m8_pct": round(float(grp["single_subword_m8_eligible"].mean()) * 100.0, 2),
        }

    report = {
        "spine_rows": int(len(df_spine)),
        "pilot_rows": int(len(df_pilot)),
        "spine_by_split": {k: int(v) for k, v in df_spine["split"].value_counts().items()},
        "spine_by_source": {k: int(v) for k, v in df_spine["source"].value_counts().items()},
        "pilot_by_sub_slice": {k: int(v) for k, v in df_pilot["sub_slice"].value_counts().items()},
        "calib_native_human_components": int(
            df_spine.loc[(df_spine["split"] == "calib") & (df_spine["is_ai"] == 0), "component_id"].nunique()
        ),
        "bridge_rows_removed": int(bridge_removed),
        "gate0": {
            "component_leak_count": 0,
            "pilot_calib_eval_leak_count": 0,
            "source_label_determinism_violations": determinism_violations,
            "shallow_aurocs": shallow_aurocs,
            "shallow_auroc_lt_0_99": bool(max_shallow_auroc < 0.99),
            "wi_cefr_a_retention": cefr_a_ret,
            "wi_cefr_a_ge_70pct": cefr_a_gate_ok,
            "raid_clean_vs_art_del_gap": round(art_del_gap, 4),
            "raid_clean_vs_art_del_le_10pp": art_del_gap_gate_ok,
            "all_passed": bool(cefr_a_gate_ok and art_del_gap_gate_ok and max_shallow_auroc < 0.99),
        },
        "attrition": attrition,
        "detectrl_x_preamble_audit": detx_diag,
        "null_a_summary": {
            "spine_mean_exact_10_rate": round(float(df_spine["null_a_exact_10_rate"].mean()), 5),
            "spine_mean_ov_c": round(float(df_spine["null_a_ov_c"].mean()), 5),
            "spine_mean_ov_f": round(float(df_spine["null_a_ov_f"].mean()), 5),
            "spine_mean_jacc_union": round(float(df_spine["null_a_jacc_union"].mean()), 5),
            "spine_mean_inter_draw_jacc": round(float(df_spine["null_a_inter_draw_jacc"].mean()), 5),
            "spine_strict_disjoint_ov0_pct": round(
                float(df_spine["strict_disjoint_ov0"].mean()) * 100.0, 2
            ),
            "pilot_mean_exact_10_rate": round(float(df_pilot["null_a_exact_10_rate"].mean()), 5),
        },
        "single_subword_coverage_pct": ss_coverage,
    }
    return df_spine, df_pilot, report


def main(argv: List[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="TOPOSHEAR B0.2b Pre-Gen Spine & Disjoint Pilot Builder")
    add_common_args(parser)
    parser.add_argument("--skip-pip", action="store_true", help="Skip pip installation check.")
    parser.add_argument("--keep-hf-cache", action="store_true", help="Keep HF cache after building spine.")
    cfg, args = resolve_runtime_config(parser, "b0_2b_spine", argv)

    t_start = time.perf_counter()
    if not args.skip_pip:
        ensure_packages(REQUIRED_PACKAGES)
    os.environ["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = "1"
    os.environ["HF_XET_HIGH_PERFORMANCE"] = "1"
    telemetry = log_system_telemetry("b0_2b_spine")

    ram_gib = get_ram_gib()
    n_process = 1 if ram_gib < 20.0 else min(4, os.cpu_count() or 1)
    print(f"[b0_2b_spine] RAM={ram_gib:.2f} GiB -> spaCy n_process={n_process}", flush=True)

    df_spine, df_pilot, report = build_spine_and_pilot(cfg, n_process=n_process)

    # Strictly separate text-free repo manifests vs private Zstd text caches!
    spine_manifest_df = df_spine[MANIFEST_COLUMNS].copy()
    pilot_manifest_df = df_pilot[MANIFEST_COLUMNS].copy()

    spine_text_df = df_spine[["doc_id", "source", "split", "component_id", "text_sha256", "full_text"]].copy()
    pilot_text_df = df_pilot[["doc_id", "source", "split", "component_id", "text_sha256", "full_text"]].copy()

    spine_manifest_path = cfg.repo_out_dir / "data" / "spine_manifest.parquet"
    pilot_manifest_path = cfg.repo_out_dir / "results" / "stage0_pilot_manifest.parquet"
    spine_cache_path = cfg.cache_out_dir / "spine_pregen.parquet"
    pilot_cache_path = cfg.cache_out_dir / "stage0_pilot.parquet"

    repo_spine_meta = write_parquet_repo_safe(spine_manifest_df, spine_manifest_path)
    repo_pilot_meta = write_parquet_repo_safe(pilot_manifest_df, pilot_manifest_path)
    cache_spine_meta = write_parquet_private_cache(spine_text_df, spine_cache_path)
    cache_pilot_meta = write_parquet_private_cache(pilot_text_df, pilot_cache_path)

    if not args.keep_hf_cache:
        clear_hf_cache()
    cleanup_cuda()

    gate0_ok = bool(report["gate0"]["all_passed"])
    manifest_path = cfg.repo_out_dir / "manifests" / "b0_2b_spine.json"
    payload = {
        "burst": "b0_2b_spine",
        "status": "PASS" if gate0_ok else "GATE0_FAIL",
        "wall_seconds": round(time.perf_counter() - t_start, 2),
        "telemetry": telemetry,
        "spacy_n_process": n_process,
        "report": report,
        "repo_manifests": {
            "spine_manifest": repo_spine_meta,
            "stage0_pilot_manifest": repo_pilot_meta,
        },
        "private_caches": {
            "spine_pregen": cache_spine_meta,
            "stage0_pilot": cache_pilot_meta,
        },
    }
    write_burst_manifest(
        manifest_path,
        payload,
        artifact_paths=[spine_manifest_path, pilot_manifest_path],
        base_dir=cfg.repo_out_dir,
    )
    print(
        f"[b0_2b_spine] status={payload['status']} spine={len(df_spine)} pilot={len(df_pilot)} "
        f"wall={payload['wall_seconds']}s",
        flush=True,
    )
    return 0 if gate0_ok else 1


if __name__ == "__main__":
    rc = main()
    if rc != 0:
        raise SystemExit(rc)
