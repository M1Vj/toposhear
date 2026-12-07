"""Pure-CPU contract tests for Stage-2, Stage-3, and Stage-4 Colab burst scripts.

Covers pre-flight audit fixes:
  - Importing b2_extract.py, b3_baselines.py, b4_probes.py cleanly from /tmp
  - ModernBERT padded vocab masks (vocab_size > len(tokenizer), padded tail False)
  - Canonical l35/l70/l90 column schema matching SCHEMA_48_COLUMNS, SCHEMA_45_COLUMNS,
          NULL_B_18_COLUMNS, DIAGNOSTIC_18_COLUMNS, and Stage-5 controls
  - Supervised fine-tuning fp32 master weights, GradScaler, and T4 DeBERTa-v3 batch/accum cap
  - Falcon-7B Binoculars numerator uses observer (BASE) NLL matching toposhear.baselines
  - Exact f_rob computation via fast tokenizer when f_rob_json is absent
  - landscape_l2_diff trapezoidal dt scaling matching toposhear.tda.landscape_l2_diff (<= 1e-12)
  - b4_probes._select_depth_subset prevents human-doc starvation (>=25% human AND >=25% AI)
  - B4.4 searches both repo_out/results and repo_dir/results
  - B2.10 single-subword Null-A disjointness + coupled 50/50 budget packing (s_f = b_val - s_c)
  - Desklib eager attention, classifier head missing-key guard, fp32 batch_size <= 16
  - Aligned outputs/ and cache/ defaults, <=10 MiB repo_safe guard, HF env vars
  - Gibbs infill truncates t_pos[:4] and asserts zero residual mask_token_id
"""

from __future__ import annotations

from contextlib import nullcontext
import importlib.util
import inspect
import json
import os
from pathlib import Path
import subprocess
import sys
from types import ModuleType, SimpleNamespace
from typing import Any

import numpy as np
import pandas as pd
import pytest
from scipy.special import log_softmax as scipy_log_softmax

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from toposhear.baselines import compute_binoculars_from_logits
from toposhear.config import (
    CANONICAL_DEPTH_KEYS,
    DIAGNOSTIC_18_COLUMNS,
    ENCODER_LAYER_TUPLES,
    NULL_B_18_COLUMNS,
    OPTIONAL_H1_3_COLUMNS,
    SCHEMA_45_COLUMNS,
    SCHEMA_48_COLUMNS,
)
from toposhear.tda import (
    compute_persistence_diagram_0d,
    landscape_l2_diff,
    persistence_landscape,
)


def _load_script_module(rel_path: str, name: str) -> Any:
    path = REPO_ROOT / rel_path
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


b2 = _load_script_module("scripts/colab/b2_extract.py", "b2_extract_contract_test")
b3 = _load_script_module("scripts/colab/b3_baselines.py", "b3_baselines_contract_test")
b4 = _load_script_module("scripts/colab/b4_probes.py", "b4_probes_contract_test")


class _StubTensor:
    """Minimal NumPy-backed tensor shim so torch-dependent Colab helpers run on pure-CPU venvs."""

    def __init__(self, data: Any, dtype: Any = None) -> None:
        np_dt = {
            "bool": np.bool_,
            "long": np.int64,
            "float32": np.float32,
            "float16": np.float16,
            "bfloat16": np.float32,
        }.get(dtype, None)
        self._arr = np.array(data, dtype=np_dt, copy=True)
        self.dtype = dtype if dtype is not None else str(self._arr.dtype)

    @property
    def shape(self) -> tuple[int, ...]:
        return self._arr.shape

    def clone(self) -> "_StubTensor":
        return _StubTensor(self._arr.copy(), dtype=self.dtype)

    def float(self) -> "_StubTensor":
        return _StubTensor(self._arr.astype(np.float32), dtype="float32")

    def cpu(self) -> "_StubTensor":
        return self

    def numpy(self) -> np.ndarray:
        return self._arr

    def item(self) -> Any:
        return self._arr.item()

    def any(self) -> "_StubTensor":
        return _StubTensor(bool(np.any(self._arr)), dtype="bool")

    def __invert__(self) -> "_StubTensor":
        return _StubTensor(~self._arr, dtype="bool")

    def __eq__(self, other: Any) -> "_StubTensor":  # type: ignore[override]
        rhs = other._arr if isinstance(other, _StubTensor) else other
        return _StubTensor(self._arr == rhs, dtype="bool")

    def __getitem__(self, key: Any) -> Any:
        if isinstance(key, _StubTensor):
            key = key._arr
        elif isinstance(key, tuple):
            key = tuple(k._arr if isinstance(k, _StubTensor) else k for k in key)
        val = self._arr[key]
        if isinstance(val, np.ndarray):
            return _StubTensor(val, dtype=self.dtype)
        return _StubTensor(np.asarray(val), dtype=self.dtype)

    def __setitem__(self, key: Any, value: Any) -> None:
        if isinstance(key, _StubTensor):
            key = key._arr
        elif isinstance(key, tuple):
            key = tuple(k._arr if isinstance(k, _StubTensor) else k for k in key)
        rhs = value._arr if isinstance(value, _StubTensor) else value
        self._arr[key] = rhs


def _make_stub_torch() -> ModuleType:
    mod = ModuleType("torch")
    mod.bool = "bool"  # type: ignore[attr-defined]
    mod.long = "long"  # type: ignore[attr-defined]
    mod.float32 = "float32"  # type: ignore[attr-defined]
    mod.float16 = "float16"  # type: ignore[attr-defined]
    mod.bfloat16 = "bfloat16"  # type: ignore[attr-defined]
    mod.device = lambda name: str(name)  # type: ignore[attr-defined]
    mod.tensor = lambda data, dtype=None, device=None: _StubTensor(data, dtype=dtype)  # type: ignore[attr-defined]
    mod.ones_like = lambda t: _StubTensor(np.ones_like(t._arr), dtype=t.dtype)  # type: ignore[attr-defined]
    mod.argmax = lambda t: _StubTensor(int(np.argmax(t._arr)), dtype="long")  # type: ignore[attr-defined]
    mod.inference_mode = lambda: nullcontext()  # type: ignore[attr-defined]
    return mod


@pytest.fixture
def torch_or_stub(monkeypatch: pytest.MonkeyPatch) -> Any:
    try:
        import torch  # type: ignore[import-not-found]

        return torch
    except ModuleNotFoundError:
        stub = _make_stub_torch()
        monkeypatch.setitem(sys.modules, "torch", stub)
        return stub


# ---------------------------------------------------------------------------
# Clean import from /tmp, aligned outputs/cache defaults, 10 MiB guard
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "script_rel",
    [
        "scripts/colab/b2_extract.py",
        "scripts/colab/b3_baselines.py",
        "scripts/colab/b4_probes.py",
    ],
)
def test_colab_scripts_import_cleanly_from_tmp(script_rel: str) -> None:
    script_abs = str((REPO_ROOT / script_rel).resolve())
    code = (
        "import importlib.util, json, os, sys; "
        f"p = {script_abs!r}; "
        "spec = importlib.util.spec_from_file_location('tmp_mod', p); "
        "mod = importlib.util.module_from_spec(spec); "
        "spec.loader.exec_module(mod); "
        "import scripts.colab.common, toposhear.config; "
        "cfg = mod.parse_runtime_config([]); "
        "print(json.dumps({"
        "'out_name': cfg['out_dir'].name, "
        "'data_name': cfg['data_dir'].name, "
        "'has_repo': str(cfg['repo_dir']) in sys.path, "
        "'has_src': str(cfg['repo_dir'] / 'src') in sys.path, "
        "'hf_implicit': os.environ.get('HF_HUB_DISABLE_IMPLICIT_TOKEN'), "
        "'hf_xet': os.environ.get('HF_XET_HIGH_PERFORMANCE')"
        "}))"
    )
    clean_env = {
        k: v
        for k, v in os.environ.items()
        if k not in ("PYTHONPATH", "TOPOSHEAR_REPO_DIR", "TOPOSHEAR_OUT_DIR", "TOPOSHEAR_DATA_DIR")
    }
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd="/tmp",
        env=clean_env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Import from /tmp failed for {script_rel}:\nSTDOUT: {proc.stdout}\nSTDERR: {proc.stderr}"
    payload = json.loads(proc.stdout.strip().splitlines()[-1])
    assert payload["has_repo"] is True
    assert payload["has_src"] is True
    assert payload["out_name"] == "outputs"
    assert payload["data_name"] == "cache"
    assert payload["hf_implicit"] == "1"
    assert payload["hf_xet"] == "1"


@pytest.mark.parametrize("mod", [b2, b3, b4])
def test_atomic_write_parquet_enforces_size_guard(mod: Any, tmp_path: Path) -> None:
    df = pd.DataFrame({"doc_id": [f"d{i}" for i in range(64)], "val": np.linspace(0.0, 1.0, 64)})
    target = tmp_path / "too_big.parquet"
    with pytest.raises(ValueError, match="SIZE GUARD VIOLATION"):
        mod.atomic_write_parquet(df, target, repo_safe=True, max_bytes=32)
    assert not target.exists()

    ok_target = tmp_path / "ok.parquet"
    mod.atomic_write_parquet(df, ok_target, repo_safe=True)
    assert ok_target.exists()


# ---------------------------------------------------------------------------
# Canonical l35/l70/l90 column schema in b2_extract.py
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("encoder_key", ["modernbert-large", "roberta-large", "deberta-v3-large"])
def test_b2_extract_emits_exact_canonical_schema_columns(encoder_key: str) -> None:
    rng = np.random.default_rng(20261206)
    layers = ENCODER_LAYER_TUPLES[encoder_key]
    seq_len = 40
    dim = 16
    n_null_a = 6
    # K_total = 1 (base) + 1 (MC) + 1 (MF) + 6 (NullA) + 2 (NullB hi/lo) = 11
    hs_by_layer = {
        L: rng.normal(0.0, 1.0, size=(11, seq_len, dim)).astype(np.float64)
        for L in layers
    }
    word_to_toks = [[i] for i in range(seq_len)]
    u_c = list(range(0, 16))
    u_f = list(range(16, 32))
    u_all = u_c + u_f
    m_sub_diag = {"m_sub_encoder_MC": 10, "m_sub_encoder_MF": 10}

    row_48 = b2._assemble_operator_features(
        hs_by_layer,
        word_to_toks,
        u_c,
        u_f,
        u_all,
        layers,
        n_null_a=n_null_a,
        has_null_b=True,
        drop_h1=False,
        m_sub_diag=m_sub_diag,
    )
    missing_48 = [c for c in SCHEMA_48_COLUMNS if c not in row_48]
    missing_nb = [c for c in NULL_B_18_COLUMNS if c not in row_48]
    missing_diag = [c for c in DIAGNOSTIC_18_COLUMNS if c not in row_48]
    assert not missing_48, f"Missing SCHEMA_48 columns: {missing_48}"
    assert not missing_nb, f"Missing NULL_B_18 columns: {missing_nb}"
    assert not missing_diag, f"Missing DIAGNOSTIC_18 columns: {missing_diag}"

    for c in SCHEMA_48_COLUMNS + NULL_B_18_COLUMNS + DIAGNOSTIC_18_COLUMNS:
        assert np.isfinite(row_48[c]), f"Non-finite feature {c}={row_48[c]}"

    # Stage-5 metric-shear & CPI-E controls on canonical depth keys
    for dkey in CANONICAL_DEPTH_KEYS:
        for cn in ("UC", "UF", "U"):
            for mtag in ("MC", "MF"):
                assert f"delta_met_{dkey}_{cn}_{mtag}" in row_48
                assert f"r_cent_{dkey}_{cn}_{mtag}" in row_48

    # Ensure ZERO raw layer-integer keys leak into emitted schema
    for L in layers:
        assert f"w1_l{L}_nts" not in row_48
        assert f"delta_eta0_l{L}_UC" not in row_48
        assert f"rho_nts_nullb_l{L}_UC" not in row_48

    # Verify drop_h1=True produces SCHEMA_45 without H1 columns
    row_45 = b2._assemble_operator_features(
        hs_by_layer,
        word_to_toks,
        u_c,
        u_f,
        u_all,
        layers,
        n_null_a=n_null_a,
        has_null_b=True,
        drop_h1=True,
        m_sub_diag=m_sub_diag,
    )
    assert all(c in row_45 for c in SCHEMA_45_COLUMNS)
    assert all(c not in row_45 for c in OPTIONAL_H1_3_COLUMNS)


# ---------------------------------------------------------------------------
# ModernBERT padded vocab masks (vocab_size > len(tokenizer))
# ---------------------------------------------------------------------------
class _MockTokenizer:
    def __init__(self, tok_len: int = 50280, *, with_space_markers: bool = True) -> None:
        self._len = tok_len
        self.all_special_ids = [0, 1, 2, 3, 4]
        self.mask_token_id = 4
        self._vocab: dict[str, int] = {
            "<pad>": 0,
            "<s>": 1,
            "</s>": 2,
            "<unk>": 3,
            "<mask>": 4,
        }
        for i in range(5, tok_len):
            if with_space_markers and i % 2 == 0:
                self._vocab[f"\u0120w{i}"] = i
            else:
                self._vocab[f"sub{i}"] = i

    def __len__(self) -> int:
        return self._len

    def get_vocab(self) -> dict[str, int]:
        return self._vocab


@pytest.mark.parametrize("with_space_markers", [True, False])
def test_build_vocab_space_masks_handles_padded_decoder_vocab(
    with_space_markers: bool,
    torch_or_stub: Any,
) -> None:
    tok_len = 50280
    padded_vocab_size = 50368
    tok = _MockTokenizer(tok_len=tok_len, with_space_markers=with_space_markers)

    allowed_c, allowed_f = b2.build_vocab_space_masks(tok, padded_vocab_size, torch_or_stub.device("cpu"))
    assert allowed_c.shape == (padded_vocab_size,)
    assert allowed_f.shape == (padded_vocab_size,)
    assert allowed_c.dtype == torch_or_stub.bool
    assert allowed_f.dtype == torch_or_stub.bool

    # Padded tail >= len(tokenizer) must stay strictly False in BOTH masks
    assert not bool(allowed_c[tok_len:].any().item())
    assert not bool(allowed_f[tok_len:].any().item())

    # Special tokens must stay strictly False in BOTH masks
    for sid in tok.all_special_ids:
        assert not bool(allowed_c[sid].item())
        assert not bool(allowed_f[sid].item())

    # Non-special tokens within tokenizer range are populated
    assert bool(allowed_c[:tok_len].any().item())
    assert bool(allowed_f[:tok_len].any().item())


# ---------------------------------------------------------------------------
# landscape_l2_diff trapezoidal dt scaling (<= 1e-12 in b2 & b4)
# ---------------------------------------------------------------------------
def test_b2_and_b4_landscape_l2_diff_matches_toposhear_tda() -> None:
    rng = np.random.default_rng(42)
    h_base = rng.normal(0.0, 1.0, size=(16, 24))
    h_pert = h_base + rng.normal(0.0, 0.25, size=(16, 24))

    d_base, _ = b2.kahan_geodesic_cloud(h_base)
    d_pert, _ = b2.kahan_geodesic_cloud(h_pert)

    lam_base = persistence_landscape(compute_persistence_diagram_0d(d_base), num_layers=5, grid_points=64)
    lam_pert = persistence_landscape(compute_persistence_diagram_0d(d_pert), num_layers=5, grid_points=64)
    ref_l2 = landscape_l2_diff(lam_base, lam_pert)
    raw_norm = float(np.linalg.norm(lam_base - lam_pert))

    b2_metrics = b2.compute_cloud_pair_metrics(h_base, h_pert, compute_h1=False)
    b4_val = b4.compute_dlam0(d_base, d_pert)

    assert abs(b2_metrics["d_lam0"] - ref_l2) <= 1e-12
    assert abs(b4_val - ref_l2) <= 1e-12
    assert raw_norm > ref_l2 * 2.0  # confirms dt = 1/63 scaling is active (not raw Euclidean norm)


# ---------------------------------------------------------------------------
# b4_probes._select_depth_subset balanced human + AI sampling
# ---------------------------------------------------------------------------
def test_b4_select_depth_subset_is_class_balanced_under_article_deletion_pressure() -> None:
    rows = []
    doc_counter = 0

    # Heavy article_deletion cluster in eval_raid (300 components x 4 AI attacks each = 1200 AI rows)
    for c_i in range(300):
        cid = f"comp_raid_{c_i}"
        for atk in ("article_deletion", "none", "paraphrase", "synonym"):
            rows.append(
                {
                    "doc_id": f"doc_{doc_counter:05d}",
                    "component_id": cid,
                    "split": "eval_raid",
                    "source": "raid",
                    "attack": atk,
                    "is_ai": 1,
                }
            )
            doc_counter += 1

    # Human rows in eval_raid (200) and eval_ood (200), plus AI rows in eval_ood (200)
    for h_i in range(200):
        rows.append(
            {
                "doc_id": f"doc_{doc_counter:05d}",
                "component_id": f"comp_human_raid_{h_i}",
                "split": "eval_raid",
                "source": "raid",
                "attack": "none",
                "is_ai": 0,
            }
        )
        doc_counter += 1
    for o_i in range(200):
        rows.append(
            {
                "doc_id": f"doc_{doc_counter:05d}",
                "component_id": f"comp_ood_h_{o_i}",
                "split": "eval_ood",
                "source": "detectrl_x",
                "attack": "none",
                "is_ai": 0,
            }
        )
        doc_counter += 1
        rows.append(
            {
                "doc_id": f"doc_{doc_counter:05d}",
                "component_id": f"comp_ood_a_{o_i}",
                "split": "eval_ood",
                "source": "detectrl_x",
                "attack": "none",
                "is_ai": 1,
            }
        )
        doc_counter += 1

    manifest_df = pd.DataFrame(rows)
    n_target = 200
    sub = b4._select_depth_subset(manifest_df, n_target=n_target, seed=20261206)

    assert len(sub) == n_target
    human_frac = float((sub["is_ai"] == 0).mean())
    ai_frac = float((sub["is_ai"] == 1).mean())
    assert human_frac >= 0.25, f"Human starvation detected: human_frac={human_frac:.3f}"
    assert ai_frac >= 0.25, f"AI starvation detected: ai_frac={ai_frac:.3f}"
    # Verify article_deletion docs are still represented in the subset
    assert int((sub["attack"] == "article_deletion").sum()) > 0
    art_cids = set(sub.loc[sub["attack"] == "article_deletion", "component_id"])
    assert len(art_cids) <= n_target // 2


# ---------------------------------------------------------------------------
# B2.10 ablations (disjoint na_1, coupled na_b) & Gibbs safety
# ---------------------------------------------------------------------------
def test_b2_ablation_null_a_disjointness_and_coupled_budget_packing() -> None:
    i_c = list(range(0, 30))
    i_f = list(range(30, 60))
    fert = [1 if (i % 3 != 0) else 2 for i in range(60)]

    # Single-subword disjoint Null-A
    i_c1 = [w for w in i_c if fert[w] == 1]
    i_f1 = [w for w in i_f if fert[w] == 1]
    mc_1 = sorted(b2._hash_sorted("doc_1", "ss_MC", i_c1)[:10])
    mf_1 = sorted(b2._hash_sorted("doc_1", "ss_MF", i_f1)[:10])
    na_1 = b2._draw_single_subword_null_a("doc_1", i_c1, i_f1, mc_1, mf_1, half=5, n_draws=6)
    assert len(na_1) == 6
    for draw in na_1:
        assert len(draw) == 10
        assert set(draw).isdisjoint(mc_1)
        assert set(draw).isdisjoint(mf_1)

    # Coupled 50/50 exact budget packing for B_sub in {6, 10, 14}
    for b_val in (6, 10, 14):
        mc_b = b2._pack_budget_simple("doc_1", f"b{b_val}_MC", i_c, fert, target=b_val, tol=1)
        mf_b = b2._pack_budget_simple("doc_1", f"b{b_val}_MF", i_f, fert, target=b_val, tol=1)
        na_b = b2._draw_coupled_null_a_budget("doc_1", f"b{b_val}", i_c, i_f, mc_b, mf_b, fert, b_val, n_draws=6)
        assert len(na_b) == 6
        for draw in na_b:
            total_sub = sum(fert[w] for w in draw)
            assert total_sub == b_val, f"Expected exact coupled budget {b_val}, got {total_sub}"


def test_b2_gibbs_truncates_t_pos_to_4_and_leaves_zero_masks(torch_or_stub: Any) -> None:
    tok_len = 64
    padded_vocab = 80
    rng = np.random.default_rng(123)
    emb_table = rng.normal(0.0, 1.0, size=(padded_vocab, 8)).astype(np.float32)

    # 38 synthetic words; word 32 spans 6 subwords to stress t_pos[:4] truncation
    words = [f"w{i}" for i in range(38)]
    text = " ".join(words)
    spans = []
    pos = 0
    for w in words:
        spans.append((pos, pos + len(w)))
        pos += len(w) + 1

    class _AlignMockTokenizer(_MockTokenizer):
        def __call__(self, _text: str, **_kwargs: Any) -> dict[str, Any]:
            ids = [1]
            offsets = [(0, 0)]
            for idx, (s, e) in enumerate(spans):
                if idx == 32:
                    for k in range(6):
                        ids.append(10 + k)
                        offsets.append((s, e))
                else:
                    ids.append(6 + (idx % 40))
                    offsets.append((s, e))
            ids.append(2)
            offsets.append((0, 0))
            return {"input_ids": ids, "offset_mapping": offsets}

    class _DummyMLM:
        def __init__(self) -> None:
            self.seen_infill_inputs: list[np.ndarray] = []

        def parameters(self) -> Any:
            yield SimpleNamespace(device=torch_or_stub.device("cpu"))

        def __call__(
            self,
            input_ids: Any,
            attention_mask: Any,
            output_hidden_states: bool = False,
        ) -> Any:
            ids_np = input_ids.cpu().numpy()
            bsz, seqlen = ids_np.shape
            if output_hidden_states and bsz == 3:
                self.seen_infill_inputs.append(ids_np.copy())
            hs_np = emb_table[ids_np] + np.arange(seqlen, dtype=np.float32)[None, :, None] * 0.05
            logits_np = np.zeros((bsz, seqlen, padded_vocab), dtype=np.float32)
            logits_np[:, :, 20] = 5.0
            logits_np[:, :, 21] = 4.0
            logits_np[:, :, 22] = 3.0
            logits_np[:, :, 23] = 2.0
            hidden_states = (
                tuple(torch_or_stub.tensor(hs_np * (1.0 + 0.1 * i), dtype=torch_or_stub.float32) for i in range(12))
                if output_hidden_states
                else None
            )
            return SimpleNamespace(
                logits=torch_or_stub.tensor(logits_np, dtype=torch_or_stub.float32),
                hidden_states=hidden_states,
            )

    tok = _AlignMockTokenizer(tok_len=tok_len, with_space_markers=True)
    model = _DummyMLM()
    lead_mask, non_mask = b2.build_vocab_space_masks(tok, padded_vocab, torch_or_stub.device("cpu"))

    mask_f, gibbs_f, _ = b2.extract_document_dual_operators(
        model,
        tok,
        text,
        spans,
        u_c=list(range(0, 16)),
        u_f=list(range(16, 32)),
        m_c=[32, 33],
        m_f=[34, 35],
        null_a_draws=[[36, 37]],
        m_c_hi=[],
        m_c_lo=[],
        layers=(4, 8, 11),
        max_length=512,
        run_gibbs=True,
        lead_space_mask=lead_mask,
        non_space_mask=non_mask,
        drop_h1=True,
    )
    assert gibbs_f is not None
    assert gibbs_f["gibbs_max_fert"] <= 4
    assert all(c in mask_f for c in SCHEMA_45_COLUMNS)
    assert all(c in gibbs_f for c in SCHEMA_45_COLUMNS)
    # Confirm zero residual mask_token_id anywhere in final Gibbs infill pass
    assert len(model.seen_infill_inputs) == 1
    assert not bool(np.any(model.seen_infill_inputs[0] == tok.mask_token_id))


# ---------------------------------------------------------------------------
# Stage-3 & Stage-4 contract checks
# ---------------------------------------------------------------------------
def test_b3_supervised_train_plan_t4_and_l4_contracts(torch_or_stub: Any) -> None:
    # T4 (15 GiB, no bf16) + DeBERTa-v3-large -> fp32 master weights, no autocast, no GradScaler, bs=4, grad_accum=2
    plan_deb_t4 = b3._resolve_supervised_train_plan(
        "deberta-v3-large", 16, has_cuda=True, bf16_ok=False, vram_gib=15.0
    )
    assert plan_deb_t4["weight_dtype"] == torch_or_stub.float32
    assert plan_deb_t4["amp_dtype"] == torch_or_stub.float32
    assert plan_deb_t4["use_autocast"] is False
    assert plan_deb_t4["use_grad_scaler"] is False
    assert plan_deb_t4["train_batch_size"] == 4
    assert plan_deb_t4["grad_accum"] == 2

    # T4 + ModernBERT-large -> fp32 master weights, fp16 autocast, GradScaler enabled
    plan_mb_t4 = b3._resolve_supervised_train_plan(
        "modernbert-large", 16, has_cuda=True, bf16_ok=False, vram_gib=15.0
    )
    assert plan_mb_t4["weight_dtype"] == torch_or_stub.float32
    assert plan_mb_t4["amp_dtype"] == torch_or_stub.float16
    assert plan_mb_t4["use_autocast"] is True
    assert plan_mb_t4["use_grad_scaler"] is True

    # L4/A100 (22.5 GiB, bf16) -> fp32 master weights, bf16 autocast, GradScaler disabled
    plan_deb_l4 = b3._resolve_supervised_train_plan(
        "deberta-v3-large", 16, has_cuda=True, bf16_ok=True, vram_gib=22.5
    )
    assert plan_deb_l4["weight_dtype"] == torch_or_stub.float32
    assert plan_deb_l4["amp_dtype"] == torch_or_stub.bfloat16
    assert plan_deb_l4["use_autocast"] is True
    assert plan_deb_l4["use_grad_scaler"] is False
    assert plan_deb_l4["train_batch_size"] == 8
    assert plan_deb_l4["grad_accum"] == 1


def test_b3_falcon_binoculars_formula_and_desklib_guards() -> None:
    # Verify Falcon Binoculars numerator uses observer (BASE) -lb matching toposhear.baselines
    src_falcon = inspect.getsource(b3.run_falcon7b_shard)
    assert "bino_val = float(np.mean(-lb) / max(float(np.mean(xe)), 1e-8))" in src_falcon
    assert "np.mean(-li)" not in src_falcon

    # Cross-check algebra against toposhear.baselines.compute_binoculars_from_logits
    rng = np.random.default_rng(7)
    lo = rng.normal(size=(12, 50))
    li = rng.normal(size=(12, 50))
    tgt = rng.integers(0, 50, size=12)
    ref = compute_binoculars_from_logits(lo, li, tgt)
    lp_b = scipy_log_softmax(lo, axis=-1)
    p_i = np.exp(scipy_log_softmax(li, axis=-1))
    lb = lp_b[np.arange(12), tgt]
    xe = -np.sum(p_i * lp_b, axis=-1)
    bino_val = float(np.mean(-lb) / max(float(np.mean(xe)), 1e-8))
    assert abs(bino_val - ref["bino_ratio"]) <= 1e-6

    # Verify Desklib eager attention, classifier head missing-key check, and fp32 batch_size <= 16 cap
    src_desk_load = inspect.getsource(b3._load_desklib_detector)
    assert 'attn_implementation="eager"' in src_desk_load
    assert '"classifier.weight"' in src_desk_load
    assert '"classifier.bias"' in src_desk_load
    assert "len(missing) > 2" in src_desk_load

    src_desk_run = inspect.getsource(b3.run_b3_8_desklib)
    assert "dtype == torch.float32" in src_desk_run
    assert "min(16," in src_desk_run


def test_b2_and_b4_exact_f_rob_and_b4_4_result_path_search(tmp_path: Path) -> None:
    class _FastRobStub:
        def encode(self, s: str, add_special_tokens: bool = False) -> list[int]:
            w = s.strip()
            return [1, 2, 3] if len(w) > 8 else [1]

    text = "alpha extraordinary beta"
    spans = [(0, 5), (6, 19), (20, 24)]
    stub = _FastRobStub()
    assert b2.compute_word_f_rob(text, spans, stub) == [1, 3, 1]
    assert b4.compute_word_f_rob(text, spans, stub) == [1, 3, 1]

    # B4.4 finds prior stage outputs in repo_dir/results when repo_out/results is empty
    repo_dir = tmp_path / "repo"
    repo_out = tmp_path / "outputs" / "repo"
    target = repo_dir / "results" / "stage2" / "modernbert-large_mask.parquet"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(b"PAR1")
    cfg = {"repo_dir": repo_dir, "repo_out": repo_out}
    found = b4._resolve_result_path(cfg, "stage2/modernbert-large_mask.parquet")
    assert found == target
