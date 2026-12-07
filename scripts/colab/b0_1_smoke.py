#!/usr/bin/env python3
"""Stage-0 Burst B0.1 — T4-Safe Smoke & Contract Verification (<= 15 min).

Validates every critical runtime, model loader, precision, dataset parser, and TDA
invariant before committing GPU budget to spine extraction or pilot runs:
- Packages: torch >= 2.6, transformers >= 4.57.1, ijson (yajl2_c), hf_transfer,
  sentencepiece, protobuf, ripser, gudhi, pyarrow, scikit-learn.
- Lightweight tokenizer-only load for ModernBERT-large, RoBERTa-large, and
  DeBERTa-v3-large + f_rob/f_mod fertility and 480/508 word-boundary clipping.
- DeBERTa-v3-large precision branch strictly on torch.cuda.is_bf16_supported()
  (bf16 on L4/A100, fp32 on T4 — NEVER fp16!), use_safetensors=False, eager attn.
- Falcon-7B trust_remote_code=False + ignore_patterns=["*.bin", "coreml/*"] via
  AutoConfig + meta-device init (0 GB VRAM, < 5s).
- CPD (k=1) length-1 [w_{t-1}] (add_special_tokens=False, input_ids.shape[1]==1)
  on BASE Qwen/Qwen2.5-1.5B + sparse (w_{t-1}, w_t) gather (< 1 GB RAM).
- Dataset & algorithm parity: MAGE utf-8-sig + inverted label, DetectRL-X filter +
  widened preamble regex + multi-sentence courtesy check, W&I+LOCNESS JSONL
  parser skipping replacement=null, EASE LogitsProcessor + double-temp guard, LAPD
  formula parity, SRTD-lite Alg. 4 copy(SubTree)+break 0.0 diff, and ripser +
  gudhi.hera.bottleneck_distance(..., e=0.0) benchmark (<= 10 ms/doc on |U|=32).

Emits:
  OUT_DIR / "repo/manifests/b0_1_smoke.json"
"""

from __future__ import annotations

import argparse
import csv
import fnmatch
import json
import math
import os
from pathlib import Path
import sys
import time
import urllib.request
from typing import Any, Dict, List, Tuple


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

from scripts.colab.common import (
    DEBERTA_MAX_SUBWORDS,
    DEFAULT_SEED,
    PINNED_DATASETS,
    PINNED_MODELS,
    ROBERTA_MAX_SUBWORDS,
    add_common_args,
    assert_ease_generate_kwargs,
    build_coupled_null_a,
    build_ease_logits_processor,
    cleanup_cuda,
    clear_hf_cache,
    cloud_local_kahan_geodesic,
    compute_lapd_score,
    compute_nts_m,
    compute_relppr_from_entropies,
    compute_srtd_lite,
    compute_srtd_lite_union_find_reference,
    compute_vr_diagrams,
    compute_vr_efficiency,
    ensure_packages,
    exact_bottleneck_distance,
    load_deberta_tokenizer,
    log_system_telemetry,
    native_bf16_supported,
    normalize_text,
    resolve_runtime_config,
    write_burst_manifest,
)

REQUIRED_PACKAGES = (
    "torch>=2.6.0",
    "transformers>=4.57.1",
    "ijson",
    "huggingface_hub",
    "sentencepiece",
    "protobuf>=7.36.1",
    "ripser",
    "gudhi",
    "pyarrow",
    "scikit-learn",
)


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

    def _lens(n_words: int) -> Tuple[int, int]:
        cand = " ".join(words[:n_words])
        r_len = len(rob_tok.encode(cand, add_special_tokens=False))
        d_len = len(deb_tok.encode(cand, add_special_tokens=False))
        return r_len, d_len

    r_all, d_all = _lens(len(words))
    if r_all <= max_rob and d_all <= max_deb:
        return " ".join(words), r_all, d_all

    lo, hi = 1, len(words)
    best = 1
    while lo <= hi:
        mid = (lo + hi) // 2
        r_len, d_len = _lens(mid)
        if r_len <= max_rob and d_len <= max_deb:
            best = mid
            lo = mid + 1
        else:
            hi = mid - 1

    clipped = " ".join(words[:best])
    r_fin, d_fin = _lens(best)
    while best > 1 and (r_fin > max_rob or d_fin > max_deb):
        best -= 1
        clipped = " ".join(words[:best])
        r_fin, d_fin = _lens(best)
    return clipped, r_fin, d_fin


def check_versions_and_ijson() -> Dict[str, Any]:
    from packaging.version import Version
    import torch
    import transformers
    import ijson

    assert Version(torch.__version__.split("+")[0]) >= Version("2.6.0"), (
        f"torch >= 2.6 required (CVE-2025-32434), got {torch.__version__}"
    )
    assert Version(transformers.__version__) >= Version("4.57.1"), (
        f"transformers >= 4.57.1 required, got {transformers.__version__}"
    )
    backend = getattr(ijson, "backend", "unknown")
    return {
        "ok": True,
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "ijson_backend": str(backend),
        "hf_xet_high_performance": os.environ.get("HF_XET_HIGH_PERFORMANCE") == "1",
    }


def check_tokenizers_and_clipping() -> Dict[str, Any]:
    """Load lightweight tokenizer JSONs (0 weights) for ModernBERT-L, RoBERTa-L, DeBERTa-v3-L."""
    from transformers import AutoTokenizer

    rob = AutoTokenizer.from_pretrained(
        PINNED_MODELS["roberta-large"]["repo_id"],
        revision=PINNED_MODELS["roberta-large"]["revision"],
        use_fast=True,
    )
    mod = AutoTokenizer.from_pretrained(
        PINNED_MODELS["modernbert-large"]["repo_id"],
        revision=PINNED_MODELS["modernbert-large"]["revision"],
        use_fast=True,
    )
    deb = load_deberta_tokenizer(
        PINNED_MODELS["deberta-v3-large"]["repo_id"],
        PINNED_MODELS["deberta-v3-large"]["revision"],
    )

    sample_words = ["the", "counterfactual", "electroencephalography", "immunohistochemistry", "quickly"]
    fertilities: Dict[str, Dict[str, int]] = {}
    for w in sample_words:
        f_rob = len(rob.encode(" " + w, add_special_tokens=False))
        f_mod = len(mod.encode(" " + w, add_special_tokens=False))
        fertilities[w] = {
            "f_rob": int(f_rob),
            "f_mod": int(f_mod),
            "eligible_f_le_4": bool(f_rob <= 4 and f_mod <= 4),
        }

    long_text = " ".join(
        [
            "Scientific analysis of counterfactual topological shear across content and function words "
            "requires careful tokenization boundaries without truncating observer clouds."
        ]
        * 40
    )
    clipped, r_len, d_len = clip_to_common_window(long_text, rob, deb)
    assert 0 < r_len <= ROBERTA_MAX_SUBWORDS, f"RoBERTa clip failed: {r_len}"
    assert 0 < d_len <= DEBERTA_MAX_SUBWORDS, f"DeBERTa clip failed: {d_len}"
    assert len(clipped.split()) < len(long_text.split()), "Expected clipping on >480-subword sample"
    return {
        "ok": True,
        "fertilities": fertilities,
        "clipped_words": len(clipped.split()),
        "clipped_roberta_subwords": int(r_len),
        "clipped_deberta_subwords": int(d_len),
    }


def check_deberta_precision_branch() -> Dict[str, Any]:
    """Validate DeBERTa-v3-large: bf16 on L4/A100, fp32 on T4 (NEVER fp16), eager attn, safetensors=False."""
    import torch
    from transformers import AutoModel, AutoTokenizer

    spec = PINNED_MODELS["deberta-v3-large"]
    use_cuda = torch.cuda.is_available()
    bf16_ok = native_bf16_supported()
    dtype = torch.bfloat16 if bf16_ok else torch.float32
    assert dtype != torch.float16, "DeBERTa-v3-large must NEVER run in fp16"

    tok = load_deberta_tokenizer(spec["repo_id"], spec["revision"])
    model = AutoModel.from_pretrained(
        spec["repo_id"],
        revision=spec["revision"],
        use_safetensors=False,
        attn_implementation="eager",
        torch_dtype=dtype,
    )
    device = torch.device("cuda" if use_cuda else "cpu")
    model.to(device).eval()

    inputs = tok(
        "The quick brown fox jumps over the lazy dog while topological features stay finite.",
        return_tensors="pt",
    ).to(device)
    with torch.inference_mode():
        out = model(**inputs, output_hidden_states=True)
    hs = out.last_hidden_state.float()
    finite = bool(torch.isfinite(hs).all().item())
    shape = list(hs.shape)

    del out, hs, inputs, model
    cleanup_cuda()
    assert finite, "DeBERTa-v3-large forward pass emitted non-finite hidden states!"
    return {
        "ok": True,
        "device": str(device),
        "bf16_supported": bf16_ok,
        "selected_dtype": str(dtype),
        "attn_implementation": "eager",
        "use_safetensors": False,
        "hidden_shape": shape,
        "all_finite": finite,
    }


def check_falcon7b_meta_config() -> Dict[str, Any]:
    """Validate falcon-7b trust_remote_code=False + ignore_patterns via meta-device init (0 GB VRAM, <5s)."""
    from huggingface_hub import HfApi
    import torch
    from transformers import AutoConfig, AutoModelForCausalLM

    t0 = time.perf_counter()
    spec = PINNED_MODELS["falcon-7b"]
    cfg = AutoConfig.from_pretrained(
        spec["repo_id"],
        revision=spec["revision"],
        trust_remote_code=False,
    )
    with torch.device("meta"):
        meta_model = AutoModelForCausalLM.from_config(cfg)
    model_cls = type(meta_model).__name__
    param_count = sum(p.numel() for p in meta_model.parameters())
    del meta_model

    # Verify ignore_patterns excludes *.bin and coreml/* while retaining *.safetensors
    api = HfApi()
    repo_files = api.list_repo_files(repo_id=spec["repo_id"], revision=spec["revision"])
    ignore_pats = spec["ignore_patterns"]
    kept = [
        f
        for f in repo_files
        if not any(fnmatch.fnmatch(f, pat) for pat in ignore_pats)
    ]
    excluded = [f for f in repo_files if f not in kept]
    assert not any(f.endswith(".bin") or f.startswith("coreml/") for f in kept), (
        "falcon-7b ignore_patterns failed to exclude .bin or coreml/*"
    )
    assert any(f.endswith(".safetensors") for f in kept), "falcon-7b safetensors weights missing!"
    elapsed = round(time.perf_counter() - t0, 3)
    return {
        "ok": True,
        "model_class": model_cls,
        "param_count": int(param_count),
        "trust_remote_code": False,
        "ignore_patterns": ignore_pats,
        "safetensors_shards": sum(1 for f in kept if f.endswith(".safetensors")),
        "excluded_files_count": len(excluded),
        "elapsed_sec": elapsed,
    }


def check_cpd_k1_qwen() -> Dict[str, Any]:
    """Assert CPD (k=1) length-1 [w_{t-1}] (add_special_tokens=False, shape[1]==1) + sparse gather."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    spec = PINNED_MODELS["qwen2.5-1.5b"]
    tok = AutoTokenizer.from_pretrained(spec["repo_id"], revision=spec["revision"])
    sample = "Counterfactual topological shear measures structural rewiring across partitions."
    enc = tok(sample, add_special_tokens=False, return_tensors="pt")
    seq_ids = enc["input_ids"][0].tolist()
    assert len(seq_ids) >= 6, "Expected >= 6 tokens in CPD smoke text"

    # Build length-1 unique preceding token batch [w_{t-1}] for targets t = 1..T-1 (1-indexed t=2..T)
    prev_tokens = seq_ids[:-1]
    next_tokens = seq_ids[1:]
    unique_prev = sorted(set(prev_tokens))
    batch_ids = torch.tensor([[tid] for tid in unique_prev], dtype=torch.long)
    assert batch_ids.ndim == 2 and batch_ids.shape[1] == 1, (
        f"CPD (k=1) requires input_ids.shape[1] == 1, got {tuple(batch_ids.shape)}"
    )

    use_cuda = torch.cuda.is_available()
    dtype = (
        torch.bfloat16
        if native_bf16_supported()
        else (torch.float16 if use_cuda else torch.float32)
    )
    device = torch.device("cuda" if use_cuda else "cpu")
    model = AutoModelForCausalLM.from_pretrained(
        spec["repo_id"],
        revision=spec["revision"],
        use_safetensors=True,
        torch_dtype=dtype,
    ).to(device)
    model.eval()

    # Sparse (w_{t-1}, w_t) log-prob gather: never materialize dense V x V matrix!
    needed_targets: Dict[int, List[int]] = {}
    for p_id, n_id in zip(prev_tokens, next_tokens):
        needed_targets.setdefault(p_id, []).append(n_id)

    sparse_logp: Dict[Tuple[int, int], float] = {}
    with torch.inference_mode():
        logits = model(
            input_ids=batch_ids.to(device),
            position_ids=torch.zeros_like(batch_ids, device=device),
        ).logits[:, 0, :].float()
        log_probs = torch.log_softmax(logits, dim=-1)
        for row_i, p_id in enumerate(unique_prev):
            for n_id in set(needed_targets[p_id]):
                sparse_logp[(p_id, n_id)] = float(log_probs[row_i, n_id].item())

    gathered = [sparse_logp[(p, n)] for p, n in zip(prev_tokens, next_tokens)]
    assert all(math.isfinite(v) and v <= 0.0 for v in gathered), "Non-finite CPD sparse log-probs!"

    del logits, log_probs, model
    cleanup_cuda()
    return {
        "ok": True,
        "bos_token": tok.bos_token,
        "input_ids_shape": list(batch_ids.shape),
        "unique_prev_tokens": len(unique_prev),
        "gathered_bigrams": len(gathered),
        "mean_k1_logp": round(float(np.mean(gathered)), 4),
    }


def check_mage_and_detectrl_and_wi() -> Dict[str, Any]:
    """Verify MAGE utf-8-sig + inverted label, DetectRL-X filter/regex/courtesy-check, and W&I JSONL parser."""
    from huggingface_hub import HfApi, hf_hub_download
    import ijson

    # 1. MAGE check (utf-8-sig BOM + inverted label polarity)
    mage_spec = PINNED_DATASETS["mage"]
    mage_path = hf_hub_download(
        repo_id=mage_spec["repo_id"],
        filename=mage_spec["filename"],
        repo_type="dataset",
        revision=mage_spec["revision"],
    )
    checked_mage = 0
    human_seen = 0
    ai_seen = 0
    with open(mage_path, "r", encoding="utf-8-sig", newline="") as fh:
        reader = csv.DictReader(fh)
        assert "text" in (reader.fieldnames or []) and "label" in (reader.fieldnames or []), (
            f"Unexpected MAGE header (BOM stripped?): {reader.fieldnames}"
        )
        for row in reader:
            lbl = int(row["label"])
            src = str(row.get("src", ""))
            assert src.endswith("_human") == (lbl == 1), (
                f"MAGE polarity invariant violated: src={src}, label={lbl}"
            )
            is_ai = int(lbl == 0)
            if is_ai == 0:
                human_seen += 1
            else:
                ai_seen += 1
            checked_mage += 1
            if checked_mage >= 200 and human_seen > 0 and ai_seen > 0:
                break

    # 2. DetectRL-X regex + multi-sentence courtesy check + live schema sniff
    regex_cases = [
        ("Sure, here is the article: Actual body starts here.", "Actual body starts here."),
        ("Certainly! Here's a summary: Second body here.", "Second body here."),
        ("Of course, here are the points: Third body here.", "Third body here."),
        ("Title: My Essay\nResponse: Fourth body here.", "My Essay\nResponse: Fourth body here."),
    ]
    for raw_s, expected_prefix in regex_cases:
        cleaned, meta = normalize_text(raw_s, strip_preambles=True)
        assert meta["preamble_stripped"], f"Failed to strip preamble from: {raw_s!r}"
        assert cleaned.startswith(expected_prefix[:12]), f"Unexpected strip result: {cleaned!r}"

    r3b4_sample = "Sure, I can help with that! Here is the requested paragraph: Climate models predict..."
    r3b4_cleaned, r3b4_meta = normalize_text(r3b4_sample, strip_preambles=True)

    det_spec = PINNED_DATASETS["detectrl_x"]
    api = HfApi()
    det_files = [
        f
        for f in api.list_repo_files(
            repo_id=det_spec["repo_id"], repo_type="dataset", revision=det_spec["revision"]
        )
        if f.endswith(".json")
    ]
    det_sample_count = 0
    det_en_test_count = 0
    det_courtesy_hits = 0
    if det_files:
        # Inspect smallest JSON file via streaming ijson without loading whole file
        det_local = hf_hub_download(
            repo_id=det_spec["repo_id"],
            filename=det_files[0],
            repo_type="dataset",
            revision=det_spec["revision"],
        )
        with open(det_local, "rb") as fh:
            for item in ijson.items(fh, "item"):
                det_sample_count += 1
                if str(item.get("lang", "")).lower() == "english" and str(item.get("split", "")).lower() == "test":
                    det_en_test_count += 1
                    _, m_ai = normalize_text(str(item.get("llm_generated_text", "")), strip_preambles=True)
                    if m_ai["post_strip_courtesy_flag"]:
                        det_courtesy_hits += 1
                if det_sample_count >= 500 or det_en_test_count >= 50:
                    break

    # 3. W&I+LOCNESS JSONL edit reconstruction + replacement=null skip unit check
    sample_wi = {
        "text": "I goes to the school yesterday and I seen a bird.",
        "edits": [
            [
                [2, 6, "went"],
                [10, 14, None],  # replacement=null MUST be skipped!
                [37, 41, "saw"],
            ]
        ],
    }
    edited = apply_wi_edits(sample_wi["text"], sample_wi["edits"][0])
    assert edited == "I went to the school yesterday and I saw a bird.", f"W&I edit bug: {edited!r}"

    # Lightweight HTTP HEAD check on W&I+LOCNESS archive URL
    wi_http_status = None
    try:
        req = urllib.request.Request(PINNED_DATASETS["wi_locness"]["url"], method="HEAD")
        with urllib.request.urlopen(req, timeout=10) as resp:
            wi_http_status = int(resp.status)
    except Exception as exc:
        wi_http_status = f"head_error:{exc}"

    return {
        "ok": True,
        "mage_checked": checked_mage,
        "mage_human": human_seen,
        "mage_ai": ai_seen,
        "detectrl_x_json_files": len(det_files),
        "detectrl_x_streamed": det_sample_count,
        "detectrl_x_en_test_hits": det_en_test_count,
        "detectrl_x_courtesy_hits": det_courtesy_hits,
        "r3b4_synthetic_courtesy_flag": bool(r3b4_meta["post_strip_courtesy_flag"]),
        "r3b4_synthetic_head": r3b4_cleaned[:80],
        "wi_edit_null_skip_ok": True,
        "wi_http_head": wi_http_status,
    }


def apply_wi_edits(raw_text: str, edits: List[List[Any]]) -> str:
    """Apply BEA-2019 W&I+LOCNESS character-span edits, skipping replacement=null."""
    valid: List[Tuple[int, int, str]] = []
    for ed in edits:
        if not isinstance(ed, (list, tuple)) or len(ed) < 3:
            continue
        start, end, repl = ed[0], ed[1], ed[2]
        if repl is None:
            continue
        valid.append((int(start), int(end), str(repl)))
    valid.sort(key=lambda t: (t[0], t[1]))
    out_parts: List[str] = []
    cursor = 0
    for start, end, repl in valid:
        if start < cursor:
            continue
        out_parts.append(raw_text[cursor:start])
        out_parts.append(repl)
        cursor = end
    out_parts.append(raw_text[cursor:])
    return "".join(out_parts)


def check_ease_and_lapd() -> Dict[str, Any]:
    """Verify EASE LogitsProcessor + double-temp guard + LAPD formula parity."""
    import torch

    # EASE check
    proc = build_ease_logits_processor(top_k=20, temperature=1.0, delta=2.0, beta=0.5, w1=137.0, w2=19.0)
    assert_ease_generate_kwargs({"do_sample": True, "temperature": 1.0, "top_k": 0, "top_p": 1.0})
    guard_caught = False
    try:
        assert_ease_generate_kwargs({"do_sample": True, "temperature": 0.8, "top_k": 0, "top_p": 1.0})
    except ValueError:
        guard_caught = True
    assert guard_caught, "EASE double-temperature guard failed to reject temperature != 1.0"

    torch.manual_seed(DEFAULT_SEED)
    inp = torch.tensor([[10, 42, 7]], dtype=torch.long)
    scores = torch.randn(1, 100, dtype=torch.float32)
    shaped = proc(inp, scores)
    finite_count = int(torch.isfinite(shaped).sum().item())
    assert finite_count == 20, f"EASE expected 20 finite top-k logits, got {finite_count}"

    # LAPD formula parity check (analytical identity + optional GitHub reference reachability)
    rng = np.random.default_rng(DEFAULT_SEED)
    lp_b = rng.normal(-2.5, 0.8, size=64)
    lp_i = lp_b + 0.35
    mu_b = np.full(64, -2.5)
    mu_i = np.full(64, -2.4)
    var_b = np.full(64, 0.64)
    var_i = np.full(64, 0.64)
    res_lapd = compute_lapd_score(lp_b, lp_i, mu_b, var_b, mu_i, var_i)
    expected_std = float(np.sum((lp_i - lp_b) - (mu_i - mu_b)) / math.sqrt(float(np.sum(var_i + var_b)) + 1e-8))
    assert abs(res_lapd["lapd_score"] - expected_std) < 1e-12, "LAPD formula parity mismatch!"
    zero_lapd = compute_lapd_score(lp_b, lp_b, mu_b, var_b, mu_b, var_b)
    assert abs(zero_lapd["lapd_score"]) < 1e-12, "LAPD identical-model score must be 0.0"

    # RelPPR sanity
    relppr_val = compute_relppr_from_entropies(np.array([0.5, 1.8, 0.6, 2.2, 0.4, 1.5, 0.7]))
    assert relppr_val > 0.0 and math.isfinite(relppr_val)

    lapd_upstream_reachable = False
    try:
        req = urllib.request.Request("https://api.github.com/repos/creator-xi/LAPD", method="HEAD")
        with urllib.request.urlopen(req, timeout=8) as resp:
            lapd_upstream_reachable = resp.status == 200
    except Exception:
        lapd_upstream_reachable = False

    return {
        "ok": True,
        "ease_finite_topk": finite_count,
        "ease_double_temp_guard_ok": guard_caught,
        "lapd_parity_diff": abs(res_lapd["lapd_score"] - expected_std),
        "lapd_upstream_head_200": lapd_upstream_reachable,
        "relppr_smoke": round(relppr_val, 5),
    }


def check_tda_and_srtd_benchmark() -> Dict[str, Any]:
    """Verify SRTD-lite Alg. 4 copy(SubTree)+break 0.0 diff, Kahan invariances, Null-A, and TDA <=10 ms/doc."""
    rng = np.random.default_rng(DEFAULT_SEED)

    # 1. SRTD-lite Alg. 4 copy(SubTree)+break parity against independent all-edge reference
    max_srtd_diff = 0.0
    max_asym = 0.0
    for _ in range(20):
        h1 = rng.normal(size=(16, 64))
        h2 = h1 + 0.15 * rng.normal(size=(16, 64))
        d1, _ = cloud_local_kahan_geodesic(h1)
        d2, _ = cloud_local_kahan_geodesic(h2)
        assert float(np.max(np.abs(np.diag(d1)))) == 0.0
        s_alg4, bars_alg4 = compute_srtd_lite(d1, d2)
        s_ref, bars_ref = compute_srtd_lite_union_find_reference(d1, d2)
        s_rev, _ = compute_srtd_lite(d2, d1)
        s_self, _ = compute_srtd_lite(d1, d1)
        assert len(bars_alg4) == 15, f"Expected 15 SRTD bars on n=16, got {len(bars_alg4)}"
        assert all(d >= b - 1e-12 for b, d in bars_alg4), "Negative SRTD bar detected!"
        assert s_self == 0.0, f"SRTD self-distance must be 0.0, got {s_self}"
        max_srtd_diff = max(max_srtd_diff, abs(s_alg4 - s_ref))
        max_asym = max(max_asym, abs(s_alg4 - s_rev))
        assert compute_nts_m(d1, d1) == 0.0

    assert max_srtd_diff <= 1e-12, f"SRTD-lite Alg. 4 mismatch vs reference: {max_srtd_diff}"
    assert max_asym <= 1e-12, f"SRTD-lite asymmetry: {max_asym}"

    # 2. Coupled Null-A sanity at floor |C|=|F|=28 (|I_C|=|I_F|=12)
    pool_c = list(range(0, 12))
    pool_f = list(range(12, 24))
    sub_lens = {i: (1 if i % 2 == 0 else 2) for i in range(24)}
    _, null_stats = build_coupled_null_a("smoke_doc", pool_c, pool_f, pool_c[:5], pool_f[:6], sub_lens, 60)
    assert null_stats["exact_10_rate"] == 1.0, f"Coupled Null-A failed exact-10: {null_stats}"

    # 3. ripser + gudhi.hera.bottleneck_distance(..., e=0.0) benchmark on |U|=32 (<= 10 ms/doc)
    n_bench = 50
    mats_a = [cloud_local_kahan_geodesic(rng.normal(size=(32, 64)))[0] for _ in range(n_bench)]
    mats_b = [cloud_local_kahan_geodesic(rng.normal(size=(32, 64)))[0] for _ in range(n_bench)]

    # Warmup
    d0_w = compute_vr_diagrams(mats_a[0], maxdim=1)
    d1_w = compute_vr_diagrams(mats_b[0], maxdim=1)
    _ = exact_bottleneck_distance(d0_w[0], d1_w[0])

    max_eta0 = 0.0
    t0 = time.perf_counter()
    for da, db in zip(mats_a, mats_b):
        dg_a = compute_vr_diagrams(da, maxdim=1)
        dg_b = compute_vr_diagrams(db, maxdim=1)
        eta0 = compute_vr_efficiency(dg_a[0], dg_b[0], da, db)
        max_eta0 = max(max_eta0, eta0)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    ms_per_doc = elapsed_ms / float(n_bench)
    assert max_eta0 <= 1.0 + 1e-12, f"VR stability efficiency exceeded 1.0: {max_eta0}"

    return {
        "ok": True,
        "srtd_max_diff": max_srtd_diff,
        "srtd_max_asym": max_asym,
        "coupled_null_a_exact_10_rate": null_stats["exact_10_rate"],
        "tda_u32_ms_per_doc": round(ms_per_doc, 3),
        "tda_within_10ms_gate": bool(ms_per_doc <= 10.0),
        "max_eta0": round(max_eta0, 6),
    }


def main(argv: List[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="TOPOSHEAR B0.1 T4-Safe Smoke & Contract Check")
    add_common_args(parser)
    parser.add_argument("--skip-pip", action="store_true", help="Skip pip package installation check.")
    cfg, args = resolve_runtime_config(parser, "b0_1_smoke", argv)

    t_start = time.perf_counter()
    installed: List[str] = []
    if not args.skip_pip:
        installed = ensure_packages(REQUIRED_PACKAGES)
    os.environ["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = "1"
    os.environ["HF_XET_HIGH_PERFORMANCE"] = "1"

    telemetry = log_system_telemetry("b0_1_smoke")
    checks: Dict[str, Any] = {}

    checks["versions_and_ijson"] = check_versions_and_ijson()
    checks["tokenizers_and_clipping"] = check_tokenizers_and_clipping()
    checks["deberta_v3_precision"] = check_deberta_precision_branch()
    checks["falcon7b_meta_config"] = check_falcon7b_meta_config()
    checks["cpd_k1_qwen"] = check_cpd_k1_qwen()
    checks["datasets_and_parsers"] = check_mage_and_detectrl_and_wi()
    checks["ease_and_lapd"] = check_ease_and_lapd()
    checks["tda_and_srtd"] = check_tda_and_srtd_benchmark()

    clear_hf_cache()
    cleanup_cuda()

    all_ok = all(bool(v.get("ok")) for v in checks.values())
    manifest_path = cfg.repo_out_dir / "manifests" / "b0_1_smoke.json"
    payload = {
        "burst": "b0_1_smoke",
        "status": "PASS" if all_ok else "FAIL",
        "wall_seconds": round(time.perf_counter() - t_start, 2),
        "installed_packages": installed,
        "telemetry": telemetry,
        "checks": checks,
    }
    write_burst_manifest(manifest_path, payload, artifact_paths=[], base_dir=cfg.repo_out_dir)
    print(f"[b0_1_smoke] Completed with status={payload['status']} in {payload['wall_seconds']}s", flush=True)
    return 0 if all_ok else 1


if __name__ == "__main__":
    rc = main()
    if rc != 0:
        raise SystemExit(rc)
