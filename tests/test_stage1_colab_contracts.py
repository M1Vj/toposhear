"""Pure-CPU contract tests for Stage-1 & Stage-1.5 Colab scripts (b1_generate, b1_5_surprisal).

Zero HF downloads, zero model weights, zero GPU requirements.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import pandas as pd
import pytest


REPO_ROOT = Path(__file__).resolve().parents[1]
COLAB_DIR = REPO_ROOT / "scripts" / "colab"


def _import_stage1_modules():
    for p in (REPO_ROOT / "src", REPO_ROOT):
        ps = str(p)
        if ps not in sys.path:
            sys.path.insert(0, ps)
    from scripts.colab import b1_5_surprisal, b1_generate

    return b1_generate, b1_5_surprisal


# ---------------------------------------------------------------------------
# sys.path bootstrap & HF env defaults from /tmp with script dir only
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("module_name", ["b1_generate", "b1_5_surprisal"])
def test_p0_3_colab_scripts_import_from_tmp_with_script_dir_only(module_name: str) -> None:
    """Both scripts import cleanly from /tmp when only scripts/colab is on sys.path."""
    probe = f"""
import json, os, sys
_blocked = {{{str(REPO_ROOT)!r}, {str(REPO_ROOT / "src")!r}, "", "."}}
sys.path = [p for p in sys.path if p not in _blocked]
sys.path.insert(0, {str(COLAB_DIR)!r})
mod = __import__({module_name!r})
from scripts.colab.common import native_bf16_supported
print(json.dumps({{
    "repo_in_path": {str(REPO_ROOT)!r} in sys.path,
    "src_in_path": {str(REPO_ROOT / "src")!r} in sys.path,
    "callable_common": callable(native_bf16_supported),
    "disable_implicit_token": os.environ.get("HF_HUB_DISABLE_IMPLICIT_TOKEN"),
    "xet_high_perf": os.environ.get("HF_XET_HIGH_PERFORMANCE"),
    "hf_transfer": os.environ.get("HF_HUB_ENABLE_HF_TRANSFER"),
}}))
"""
    env = {
        k: v
        for k, v in os.environ.items()
        if k not in ("PYTHONPATH", "TOPOSHEAR_REPO_DIR", "HF_HUB_ENABLE_HF_TRANSFER")
    }
    proc = subprocess.run(
        [sys.executable, "-c", probe],
        cwd="/tmp",
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    payload = json.loads(proc.stdout.strip().splitlines()[-1])
    assert payload["repo_in_path"] is True
    assert payload["src_in_path"] is True
    assert payload["callable_common"] is True
    assert payload["disable_implicit_token"] == "1"
    assert payload["xet_high_perf"] == "1"
    assert payload["hf_transfer"] != "1"


# ---------------------------------------------------------------------------
# is_ai_edited NaN normalization after Phase-1 + Stage-1 concat
# ---------------------------------------------------------------------------
def test_p0_7_phase2_manifest_is_ai_edited_zero_nans() -> None:
    b1_generate, _ = _import_stage1_modules()

    p1 = pd.DataFrame(
        {
            "doc_id": ["p1_0", "p1_1", "p1_2"],
            "split": ["dev_fit", "calib", "eval_slice3"],
            "is_ai": [0, 1, 0],
        }
    )
    s1 = pd.DataFrame(
        {
            "doc_id": ["s1_0", "s1_1"],
            "split": ["eval_ood", "eval_ood"],
            "is_ai": [1, 0],
            "is_ai_edited": [0, 1],
        }
    )

    merged = b1_generate.merge_phase2_manifests(p1, s1)
    assert "is_ai_edited" in merged.columns
    assert int(merged["is_ai_edited"].isna().sum()) == 0
    casted = merged["is_ai_edited"].astype(int)
    assert casted.tolist() == [0, 0, 0, 0, 1]


# ---------------------------------------------------------------------------
# Binoculars canonical Hans et al. (2024) parity with toposhear.baselines
# ---------------------------------------------------------------------------
def test_p1_3_binoculars_parity_with_toposhear_baselines() -> None:
    _, b1_5_surprisal = _import_stage1_modules()
    from toposhear.baselines import compute_binoculars_from_logits

    rng = np.random.default_rng(20261206)
    t_steps, vocab = 37, 64
    logits_base = rng.normal(loc=0.0, scale=1.8, size=(t_steps, vocab)).astype(np.float64)
    logits_inst = rng.normal(loc=0.2, scale=1.5, size=(t_steps, vocab)).astype(np.float64)
    target_ids = rng.integers(0, vocab, size=(t_steps,), dtype=np.int64)

    ref = compute_binoculars_from_logits(
        logits_observer=logits_base,
        logits_performer=logits_inst,
        target_ids=target_ids,
        eps=1e-8,
    )

    # Compute token-level quantities exactly as b1_5_surprisal.py does
    def _log_softmax(x: np.ndarray) -> np.ndarray:
        m = np.max(x, axis=-1, keepdims=True)
        z = x - m
        return z - np.log(np.sum(np.exp(z), axis=-1, keepdims=True))

    logp_base = _log_softmax(logits_base)
    logp_inst = _log_softmax(logits_inst)
    p_inst = np.exp(logp_inst)
    nll_base = -logp_base[np.arange(t_steps), target_ids]
    nll_inst = -logp_inst[np.arange(t_steps), target_ids]
    xent_inst_base = -np.sum(p_inst * logp_base, axis=-1)

    bino_ratio, bino_score = b1_5_surprisal.compute_binoculars_metrics(nll_base, xent_inst_base, eps=1e-8)

    assert abs(bino_ratio - ref["bino_ratio"]) <= 1e-7
    assert abs(bino_score - ref["ai_score"]) <= 1e-7
    assert bino_score == pytest.approx(-bino_ratio, abs=1e-12)

    # Confirm the buggy old numerator (mean_nll_inst) would have disagreed materially
    buggy_ratio = float(np.mean(nll_inst) / max(float(np.mean(xent_inst_base)), 1e-8))
    assert abs(bino_ratio - buggy_ratio) > 1e-3


# ---------------------------------------------------------------------------
# Slice-3 deficit fallback preserves existing rows & excludes eval_esl
# ---------------------------------------------------------------------------
def test_p1_9b_slice3_deficit_fallback_preserves_existing_and_excludes_esl() -> None:
    b1_generate, _ = _import_stage1_modules()

    rows: List[Dict[str, Any]] = []
    # 199 genuine Slice-3 originals (simulating 1 MinHash bridge removal)
    for i in range(199):
        rows.append(
            {
                "doc_id": f"z_s3_{i:04d}",
                "split": "eval_slice3",
                "sub_slice": "slice3_orig_raid",
                "is_ai": 0,
                "is_ai_edited": 0,
                "esl_group": "native",
                "_src_text": f"Slice three original passage number {i}.",
            }
        )
    # 20 eval_esl human rows with lexicographically EARLIER doc_ids (must NEVER be selected)
    for i in range(20):
        rows.append(
            {
                "doc_id": f"000_esl_{i:04d}",
                "split": "eval_esl",
                "sub_slice": "wi_esl_raw",
                "is_ai": 0,
                "is_ai_edited": 0,
                "esl_group": "esl_raw",
                "_src_text": f"ESL essay {i}.",
            }
        )
    # AI-edited row in eval_ood (is_ai=0, is_ai_edited=1 -> must NEVER be selected)
    rows.append(
        {
            "doc_id": "001_ai_edited_0000",
            "split": "eval_ood",
            "sub_slice": "slice3_fresh_2026",
            "is_ai": 0,
            "is_ai_edited": 1,
            "esl_group": "ai_edited",
            "_src_text": "Edited human passage.",
        }
    )
    # AI row in eval_ood (is_ai=1 -> must NEVER be selected)
    rows.append(
        {
            "doc_id": "002_ood_ai_0000",
            "split": "eval_ood",
            "sub_slice": "detectrl_x",
            "is_ai": 1,
            "is_ai_edited": 0,
            "esl_group": "ai",
            "_src_text": "AI passage.",
        }
    )
    # dev_fit / calib / eval_raid human rows (must NEVER be selected)
    for sp in ("dev_fit", "calib", "eval_raid"):
        rows.append(
            {
                "doc_id": f"003_{sp}_0000",
                "split": sp,
                "sub_slice": sp,
                "is_ai": 0,
                "is_ai_edited": 0,
                "esl_group": "native",
                "_src_text": f"Protected {sp} passage.",
            }
        )
    # 5 eligible fallback unedited native human rows in eval_ood
    for i in range(5):
        rows.append(
            {
                "doc_id": f"050_ood_human_{i:04d}",
                "split": "eval_ood",
                "sub_slice": "detectrl_x",
                "is_ai": 0,
                "is_ai_edited": 0,
                "esl_group": "native",
                "_src_text": f"Eligible OOD native human passage {i}.",
            }
        )

    merged = pd.DataFrame(rows)
    selected = b1_generate.select_slice3_originals(merged, target_n=200)

    assert len(selected) == 200
    selected_ids = set(selected["doc_id"])
    expected_s3_ids = {f"z_s3_{i:04d}" for i in range(199)}
    assert expected_s3_ids.issubset(selected_ids)
    assert selected_ids - expected_s3_ids == {"050_ood_human_0000"}
    assert not (selected["split"] == "eval_esl").any()
    assert not selected["split"].isin(["dev_fit", "calib", "eval_raid"]).any()
    assert (selected["is_ai"] == 0).all()
    assert (selected["is_ai_edited"] == 0).all()


# ---------------------------------------------------------------------------
# b1_generate contracts
# ---------------------------------------------------------------------------
def test_p1_9a_b1_generate_batch_size_and_vram_guard() -> None:
    b1_generate, _ = _import_stage1_modules()

    cfg = b1_generate.parse_runtime_config(["--repo-dir", str(REPO_ROOT)])
    assert cfg["batch_size"] == 4
    assert cfg["out_dir"] == (REPO_ROOT / "outputs").resolve()
    assert cfg["data_dir"] == (REPO_ROOT / "cache").resolve()

    # 7B/8B fails fast below 18 GiB (T4 = 14.75 GiB), passes on L4 (22.5 GiB)
    for model_key in ("qwen3-8b", "olmo3-7b", "granite-3.3-8b", "mistral-7b-v0.3"):
        with pytest.raises(RuntimeError, match="Insufficient CUDA VRAM"):
            b1_generate.assert_sufficient_vram(model_key, b1_generate.MODEL_SPECS[model_key], vram_gib_override=14.75)
        b1_generate.assert_sufficient_vram(model_key, b1_generate.MODEL_SPECS[model_key], vram_gib_override=22.5)

    # 3B model has no 18 GiB requirement
    b1_generate.assert_sufficient_vram("smollm3-3b", b1_generate.MODEL_SPECS["smollm3-3b"], vram_gib_override=14.75)


def test_p1_9c_targeted_ai_edit_retries() -> None:
    b1_generate, _ = _import_stage1_modules()

    parent_jobs = [
        (
            "mistral-7b-v0.3",
            [
                {"parent_doc_id": "p0", "component_id": "c0", "domain": "news", "source_text": "src0"},
                {"parent_doc_id": "p1", "component_id": "c1", "domain": "news", "source_text": "src1"},
            ],
        ),
        (
            "smollm3-3b",
            [
                {"parent_doc_id": "p2", "component_id": "c2", "domain": "news", "source_text": "src2"},
            ],
        ),
    ]
    # p0 passes initially; p1 fails BGE (<0.80); p2 passes BGE but fails spaCy eligibility
    initial_records = [
        {"doc_id": "init_p0", "parent_doc_id": "p0", "attack_type": "ai_edit_2d", "source_text": "src0", "candidate_text": "good_p0", "bge_cosine": 0.91},
        {"doc_id": "init_p1", "parent_doc_id": "p1", "attack_type": "ai_edit_2d", "source_text": "src1", "candidate_text": "low_bge_p1", "bge_cosine": 0.72},
        {"doc_id": "init_p2", "parent_doc_id": "p2", "attack_type": "ai_edit_2d", "source_text": "src2", "candidate_text": "bad_spacy_p2", "bge_cosine": 0.89},
    ]

    regen_calls: List[tuple[str, List[str], int]] = []

    def _gen(model_key: str, srows: Sequence[Dict[str, Any]], retry_round: int) -> List[Dict[str, Any]]:
        pids = [str(r["parent_doc_id"]) for r in srows]
        regen_calls.append((model_key, pids, retry_round))
        out = []
        for srow in srows:
            pid = str(srow["parent_doc_id"])
            # p1 recovers on round 1; p2 recovers on round 2
            txt = f"recovered_{pid}_r{retry_round}"
            out.append(
                {
                    "doc_id": f"retry_{pid}_r{retry_round}",
                    "parent_doc_id": pid,
                    "attack_type": "ai_edit_2d",
                    "source_text": srow["source_text"],
                    "candidate_text": txt,
                }
            )
        return out

    def _score_bge(_srcs: Sequence[str], rews: Sequence[str]) -> List[float]:
        return [0.88 if ("p1_r1" in txt or "p2_r2" in txt) else 0.75 for txt in rews]

    def _partition(_doc_id: str, txt: str) -> Optional[Dict[str, Any]]:
        if "bad_spacy" in txt:
            return None
        return {"clipped_text": txt, "text_sha256": "abc"}

    records, part_cache, stats = b1_generate.run_targeted_ai_edit_retries(
        parent_jobs=parent_jobs,
        rewrite_records=initial_records,
        min_bge_cosine=0.80,
        max_retries=2,
        generate_fn=_gen,
        score_bge_fn=_score_bge,
        partition_fn=_partition,
    )

    assert stats["rounds_executed"] == 2
    assert stats["remaining_failed_parents"] == 0
    # Round 1 only retried p1 (mistral) & p2 (smol), never p0; Round 2 only retried p2 (smol)
    assert regen_calls == [
        ("mistral-7b-v0.3", ["p1"], 1),
        ("smollm3-3b", ["p2"], 1),
        ("smollm3-3b", ["p2"], 2),
    ]
    assert "retry_p1_r1" in part_cache and part_cache["retry_p1_r1"] is not None
    assert "retry_p2_r2" in part_cache and part_cache["retry_p2_r2"] is not None
    assert len(records) == 6


def test_p2_7_format_chat_prompt_catches_template_error_and_merges_system() -> None:
    b1_generate, _ = _import_stage1_modules()

    class _NoSystemTemplateTokenizer:
        chat_template = "dummy"

        def apply_chat_template(self, messages: List[Dict[str, str]], **_kwargs: Any) -> str:
            if any(m["role"] == "system" for m in messages):
                raise ValueError("TemplateError: System role not supported")
            return f"[INST] {messages[0]['content']} [/INST]"

    rendered = b1_generate.format_chat_prompt(
        _NoSystemTemplateTokenizer(),
        "Write about rivers.",
        b1_generate.MODEL_SPECS["mistral-7b-v0.3"],
    )
    assert rendered.startswith("[INST] ")
    assert b1_generate.PROSE_SYSTEM_PROMPT in rendered
    assert "Write about rivers." in rendered


# ---------------------------------------------------------------------------
# b1_5_surprisal contracts
# ---------------------------------------------------------------------------
def test_p0_6_p2_2_p2_3_stage15_vram_batch_size_defaults_size_guard_and_r6(tmp_path: Path) -> None:
    b1_generate, b1_5_surprisal = _import_stage1_modules()

    # VRAM-aware batch sizing and capping
    assert b1_5_surprisal.resolve_safe_batch_size(None, 15.0, mode="surprisal") == 1
    assert b1_5_surprisal.resolve_safe_batch_size(8, 15.0, mode="surprisal") == 1
    assert b1_5_surprisal.resolve_safe_batch_size(None, 22.5, mode="surprisal") == 2
    assert b1_5_surprisal.resolve_safe_batch_size(8, 22.5, mode="surprisal") == 2
    assert b1_5_surprisal.resolve_safe_batch_size(None, 40.0, mode="surprisal") == 4
    assert b1_5_surprisal.resolve_safe_batch_size(8, 40.0, mode="surprisal") == 4
    assert b1_5_surprisal.resolve_safe_batch_size(8, 15.0, mode="cpd") == 4

    # aligned defaults and <=10 MiB guard in both scripts
    cfg = b1_5_surprisal.parse_runtime_config(["--repo-dir", str(REPO_ROOT)])
    assert cfg["out_dir"] == (REPO_ROOT / "outputs").resolve()
    assert cfg["data_dir"] == (REPO_ROOT / "cache").resolve()

    tiny_df = pd.DataFrame({"doc_id": [f"d{i}" for i in range(50)], "val": list(range(50))})
    for mod, fname in ((b1_generate, "g.parquet"), (b1_5_surprisal, "s.parquet")):
        out_p = tmp_path / fname
        with pytest.raises(ValueError, match="SIZE GUARD VIOLATION"):
            mod.atomic_write_parquet(tiny_df, out_p, repo_safe=True, max_repo_bytes=16)
        assert not out_p.exists()

    # eval_h includes eval_slice3 unedited humans and excludes is_ai_edited == 1
    joined = pd.DataFrame(
        {
            "doc_id": ["c_h", "r_h", "o_h", "s3_h", "o_ed", "o_ai"],
            "split": ["calib", "eval_raid", "eval_ood", "eval_slice3", "eval_ood", "eval_ood"],
            "is_ai": [0, 0, 0, 0, 0, 1],
            "is_ai_edited": [0, 0, 0, 0, 1, 0],
        }
    )
    calib_h, eval_h = b1_5_surprisal.select_r6_human_cohorts(joined)
    assert calib_h["doc_id"].tolist() == ["c_h"]
    assert set(eval_h["doc_id"]) == {"r_h", "o_h", "s3_h"}


def test_p1_4_exact_fertility_filter_for_null_b_no_unit_fallback() -> None:
    _, b1_5_surprisal = _import_stage1_modules()

    class _DummyTok:
        def __init__(self, fert_by_word: Dict[str, int]) -> None:
            self._map = fert_by_word

        def encode(self, text: str, add_special_tokens: bool = False) -> List[int]:
            w = text.strip()
            return list(range(self._map.get(w, 1)))

    words = ["alpha", "beta", "superlongrob", "superlongmod", "gamma", "delta"]
    text = " ".join(words)
    spans: List[List[int]] = []
    pos = 0
    for w in words:
        spans.append([pos, pos + len(w)])
        pos += len(w) + 1

    rob_tok = _DummyTok({"alpha": 2, "beta": 3, "superlongrob": 5, "superlongmod": 2, "gamma": 1, "delta": 4})
    mod_tok = _DummyTok({"alpha": 2, "beta": 2, "superlongrob": 2, "superlongmod": 6, "gamma": 1, "delta": 3})

    # Missing tokenizers when f_rob is absent MUST fail fast, never fall back to [1]*n
    with pytest.raises(RuntimeError, match="refusing unit-fertility fallback"):
        b1_5_surprisal.resolve_nullb_pool_and_fertility(
            text=text,
            word_spans=spans,
            pos_seq="CCCCCC",
            u_c_idx=[0],
            i_c_idx_pre=[],
            f_rob_pre=[],
            rob_tok=None,
            mod_tok=None,
            rob_f_cache={},
            mod_f_cache={},
        )

    pool_c, fert_map = b1_5_surprisal.resolve_nullb_pool_and_fertility(
        text=text,
        word_spans=spans,
        pos_seq="CCCCCC",
        u_c_idx=[0],  # alpha excluded as observer
        i_c_idx_pre=[],
        f_rob_pre=[],
        rob_tok=rob_tok,
        mod_tok=mod_tok,
        rob_f_cache={},
        mod_f_cache={},
    )
    # index 0 is in U_C; index 2 has f_rob=5 > 4; index 3 has f_mod=6 > 4
    assert pool_c == [1, 4, 5]
    assert fert_map == {1: 3, 4: 1, 5: 4}
