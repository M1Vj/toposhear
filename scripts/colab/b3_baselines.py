#!/usr/bin/env python3
"""Stage 3 Colab Burst Runner (B3.1-B3.8) for TOPOSHEAR.

ZERO spaCy installs!
Bursts:
  - B3.1-B3.2 (A100,G4, 2 shards of 3,800 docs):
      tiiuae/falcon-7b (ec89142b67d7) + tiiuae/falcon-7b-instruct (8782b5c5d8c9),
      use_safetensors=True, trust_remote_code=False,
      ignore_patterns=["*.bin", "coreml/*"], HF_HUB_ENABLE_HF_TRANSFER=1,
      batch_size <= 4 + torch.inference_mode() (<= 32 GiB VRAM), computing BASE
      CPD (k=1) via length-1 [w_{t-1}] (add_special_tokens=False, position_id=0,
      input_ids.shape[1]==1 asserted, sparse (w_{t-1}, w_t) gather < 1 GB RAM)
      + Binoculars + Fast-DetectGPT + LAPD.
  - B3.3-B3.4: 3-seed (20261206, 20261207, 20261208) supervised
      answerdotai/ModernBERT-large fine-tuned strictly on 1,000-doc dev_fit
      (bf16 + gradient checkpointing), Platt-calibrated on calib, scoring all
      7,600 docs — ZERO model checkpoint sync-down!
  - B3.5-B3.6: 3-seed (20261206, 20261207, 20261208) supervised
      microsoft/deberta-v3-large (torch>=2.6, use_safetensors=False, eager,
      strictly bf16 on L4/A100 or fp32 on T4 — NEVER fp16!, grad-ckpt) strictly
      on dev_fit, scoring all 7,600 docs — ZERO checkpoint sync-down!
  - B3.7: PHD on BOTH roberta-base AND ModernBERT-large (backbone parity!) +
      Short-PHD (locked neutral-encyclopedia prefix 12 rounds on [64-150]-subword
      bin, SHA-256 logged) + Study-1 static PH across 7,600 docs.
  - B3.8: Frozen desklib/ai-text-detector-v1.01 (5fdea974cd42, custom mean-pool
      classifier head loader, use_safetensors=True) scoring all 7,600 docs
      (tagged OOD-eligible ONLY on DetectRL-X, Fresh 2026, ESL, MAGE; barred
      from RAID OOD!).

Dual-mode execution: Colab IPython stream_exec AND standalone CLI.
Zero raw text and zero model weights ever enter OUT_DIR / "repo".
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import os
import platform
import re
import shutil
import sys
import tempfile
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

os.environ.setdefault("HF_HUB_DISABLE_IMPLICIT_TOKEN", "1")
os.environ.setdefault("HF_XET_HIGH_PERFORMANCE", "1")


def _bootstrap_paths(extra_repo_dir: Optional[Path] = None) -> Path:
    candidates: List[Path] = []
    if extra_repo_dir is not None:
        candidates.append(Path(extra_repo_dir).expanduser())
    if "__file__" in globals():
        candidates.append(Path(__file__).resolve().parents[2])
    env_repo = os.environ.get("TOPOSHEAR_REPO_DIR")
    if env_repo:
        candidates.append(Path(env_repo).expanduser())
    candidates.extend([Path("/content/toposhear"), Path.cwd()])
    repo_root = next(
        (p.resolve() for p in candidates if (p / "scripts" / "colab").is_dir() or (p / "src").is_dir()),
        (candidates[0].resolve() if candidates else Path("/content/toposhear")),
    )
    for base in (extra_repo_dir, repo_root):
        if base is None:
            continue
        b = Path(base).expanduser().resolve()
        for p in (b / "src", b):
            if p.exists() and str(p) not in sys.path:
                sys.path.insert(0, str(p))
    return repo_root


_REPO_ROOT = _bootstrap_paths()

VALID_BURST_IDS = ("B3.1", "B3.2", "B3.3", "B3.4", "B3.5", "B3.6", "B3.7", "B3.8")
DEFAULT_SEEDS = (20261206, 20261207, 20261208)

FALCON_BASE_REPO = "tiiuae/falcon-7b"
FALCON_BASE_REV = "ec89142b67d7"
FALCON_INST_REPO = "tiiuae/falcon-7b-instruct"
FALCON_INST_REV = "8782b5c5d8c9"

MODERNBERT_L_REPO = "answerdotai/ModernBERT-large"
MODERNBERT_L_REV = "45bb4654a4d5"
DEBERTA_L_REPO = "microsoft/deberta-v3-large"
DEBERTA_L_REV = "64a8c8eab3e3"
ROBERTA_B_REPO = "FacebookAI/roberta-base"
ROBERTA_B_REV = "e2da8e2f811d"
DESKLIB_REPO = "desklib/ai-text-detector-v1.01"
DESKLIB_REV = "5fdea974cd42"

# Locked neutral-encyclopedia off-topic prefixes for Short-PHD (arXiv:2504.02873v1 §3.2, 12 rounds)
_DEFAULT_SHORT_PHD_PREFIXES: Tuple[str, ...] = (
    "Continental shelves form the submerged perimeter of major landmasses where marine sediments accumulate gradually over geologic intervals.",
    "Standard atmospheric pressure at sea level is defined as 1013.25 hectopascals and serves as a reference baseline in meteorological tables.",
    "Botanical classification groups vascular plants according to reproductive structures, leaf venation, and woody or herbaceous stem anatomy.",
    "Lunar tides arise primarily from gravitational gradients exerted by the Moon across terrestrial ocean basins during Earth rotation.",
    "Quartz consists of a continuous framework of silicon-oxygen tetrahedra and occurs widely across igneous, metamorphic, and sedimentary rocks.",
    "Cartographic projections map curved planetary surfaces onto planar sheets while introducing predictable trade-offs in area, shape, or distance.",
    "River deltas develop where sediment-laden freshwater currents decelerate upon entering standing coastal waters or inland lakes.",
    "Acoustic waves propagate through elastic media via alternating compressions and rarefactions whose speed depends on bulk modulus and density.",
    "Temperate deciduous forests experience distinct seasonal temperature cycles that regulate leaf senescence, dormancy, and spring budbreak.",
    "Mineral hardness scales compare scratch resistance among reference solids ranging from talc at the lower bound to diamond at the upper bound.",
    "Thermal convection transports energy through fluids when density gradients generated by uneven heating drive upward and downward circulation.",
    "Archival library cataloging assigns standardized subject headings and alphanumeric call numbers to organize printed volumes by discipline.",
)
try:
    from toposhear.baselines import SHORT_PHD_PREFIX_TEXT as _PKG_SHORT_PHD_TEXT
    from toposhear.baselines import SHORT_PHD_ROUNDS as _PKG_SHORT_PHD_ROUNDS

    SHORT_PHD_PREFIXES: Tuple[str, ...] = tuple(
        f"{_PKG_SHORT_PHD_TEXT} {_DEFAULT_SHORT_PHD_PREFIXES[i % len(_DEFAULT_SHORT_PHD_PREFIXES)]}"
        for i in range(int(_PKG_SHORT_PHD_ROUNDS))
    )
except Exception:
    SHORT_PHD_PREFIXES = _DEFAULT_SHORT_PHD_PREFIXES

FORBIDDEN_REPO_TEXT_COLS = frozenset(
    {
        "full_text",
        "generation",
        "human_written_text",
        "edited_text",
        "text",
        "raw_text",
        "llm_generated_text",
        "prompt_text",
        "original_text",
        "rewritten_text",
    }
)


# ---------------------------------------------------------------------------
# Dual-Mode Config, Privacy Guard, Atomic IO, Cache & GPU Hygiene
# ---------------------------------------------------------------------------
def _load_json_if_exists(path: Path) -> Dict[str, Any]:
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return {}


def parse_runtime_config(argv: Optional[Sequence[str]] = None) -> Dict[str, Any]:
    parser = argparse.ArgumentParser(description="TOPOSHEAR Stage-3 Baselines Runner (B3.1-B3.8)")
    parser.add_argument("--burst-id", type=str, default=None, choices=VALID_BURST_IDS)
    parser.add_argument("--repo-dir", type=str, default=None)
    parser.add_argument("--data-dir", type=str, default=None)
    parser.add_argument("--out-dir", type=str, default=None)
    parser.add_argument("--shard-idx", type=int, default=None)
    parser.add_argument("--num-shards", type=int, default=None)
    parser.add_argument("--config", type=str, default=None)
    parser.add_argument("--seed", type=int, default=20261206)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--min-free-gib", type=float, default=25.0)
    parser.add_argument("--force", action="store_true")
    args, _unknown = parser.parse_known_args(argv)

    cfg_path = Path(args.config) if args.config else Path("/content/toposhear/burst_config.json")
    file_cfg = _load_json_if_exists(cfg_path)

    def _resolve(cli_val: Any, env_key: str, cfg_key: str, default: Any) -> Any:
        if cli_val is not None:
            return cli_val
        env_val = os.environ.get(env_key)
        if env_val not in (None, ""):
            return env_val
        if cfg_key in file_cfg and file_cfg[cfg_key] not in (None, ""):
            return file_cfg[cfg_key]
        return default

    inferred_repo = (
        Path("/content/toposhear")
        if Path("/content/toposhear").exists()
        else (Path(__file__).resolve().parents[2] if "__file__" in globals() else Path.cwd())
    )
    repo_dir = Path(str(_resolve(args.repo_dir, "TOPOSHEAR_REPO_DIR", "repo_dir", inferred_repo))).resolve()
    _bootstrap_paths(repo_dir)
    data_dir = Path(
        str(_resolve(args.data_dir, "TOPOSHEAR_DATA_DIR", "data_dir", repo_dir / "cache"))
    ).expanduser().resolve()
    out_dir = Path(
        str(_resolve(args.out_dir, "TOPOSHEAR_OUT_DIR", "out_dir", repo_dir / "outputs"))
    ).expanduser().resolve()
    burst_id = str(_resolve(args.burst_id, "TOPOSHEAR_BURST_ID", "burst_id", "B3.1"))
    if burst_id not in VALID_BURST_IDS:
        raise ValueError(f"Unsupported burst_id={burst_id!r}; expected {VALID_BURST_IDS}")

    def_shards = {"B3.1": (0, 2), "B3.2": (1, 2)}.get(burst_id, (0, 1))
    shard_idx = int(_resolve(args.shard_idx, "TOPOSHEAR_SHARD_IDX", "shard_idx", def_shards[0]))
    num_shards = int(_resolve(args.num_shards, "TOPOSHEAR_NUM_SHARDS", "num_shards", def_shards[1]))
    if not (0 <= shard_idx < num_shards):
        raise ValueError(f"Invalid shard bounds: shard_idx={shard_idx}, num_shards={num_shards}")

    default_bs = 4 if burst_id in ("B3.1", "B3.2") else (16 if burst_id in ("B3.3", "B3.4", "B3.5", "B3.6") else 32)
    batch_size = int(args.batch_size) if args.batch_size is not None else default_bs
    if burst_id in ("B3.1", "B3.2"):
        # Hard A100-40GB VRAM guard: never exceed batch_size=4
        batch_size = min(4, max(1, batch_size))

    return {
        "burst_id": burst_id,
        "repo_dir": repo_dir,
        "data_dir": data_dir,
        "out_dir": out_dir,
        "repo_out": out_dir / "repo",
        "cache_out": out_dir / "cache",
        "shard_idx": shard_idx,
        "num_shards": num_shards,
        "seed": int(args.seed),
        "batch_size": batch_size,
        "epochs": int(args.epochs),
        "lr": float(args.lr),
        "min_free_gib": float(args.min_free_gib),
        "force": bool(args.force),
    }


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def assert_repo_safe_df(df: Any, path: Path) -> None:
    bad = sorted(set(str(c) for c in df.columns) & FORBIDDEN_REPO_TEXT_COLS)
    if bad:
        raise RuntimeError(f"PRIVACY VIOLATION: refusing to write raw text columns {bad} to {path}")


MAX_REPO_ARTIFACT_BYTES = 10 * 1024 * 1024  # 10 MiB hard ceiling


def atomic_write_parquet(
    df: Any,
    path: Path,
    *,
    repo_safe: bool,
    compression: str = "zstd",
    max_bytes: int = MAX_REPO_ARTIFACT_BYTES,
) -> Path:
    if repo_safe:
        assert_repo_safe_df(df, path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    df.to_parquet(tmp, index=False, compression=compression)
    if repo_safe:
        size = tmp.stat().st_size
        if size > max_bytes:
            tmp.unlink(missing_ok=True)
            raise ValueError(
                f"SIZE GUARD VIOLATION: repo artifact '{path.name}' exceeds {max_bytes} bytes ({size} bytes)"
            )
    os.replace(tmp, path)
    return path


def atomic_write_json(obj: Dict[str, Any], path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    tmp.write_text(json.dumps(obj, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(tmp, path)
    return path


def unload_cuda_objects(*objs: Any) -> None:
    for obj in objs:
        del obj
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            if hasattr(torch.cuda, "ipc_collect"):
                torch.cuda.ipc_collect()
    except Exception:
        pass


def clean_hf_cache(min_free_gib: float = 25.0, force: bool = False) -> Dict[str, Any]:
    hub_dir = (
        Path(os.environ["HUGGINGFACE_HUB_CACHE"]).expanduser()
        if os.environ.get("HUGGINGFACE_HUB_CACHE")
        else (
            Path(os.environ["HF_HOME"]).expanduser() / "hub"
            if os.environ.get("HF_HOME")
            else Path.home() / ".cache" / "huggingface" / "hub"
        )
    )
    probe = hub_dir if hub_dir.exists() else Path.home()
    free_before = shutil.disk_usage(probe).free / float(1024**3)
    removed: List[str] = []
    if hub_dir.exists() and (force or free_before < min_free_gib):
        for entry in sorted(hub_dir.glob("models--*")):
            if entry.is_dir():
                shutil.rmtree(entry, ignore_errors=True)
                removed.append(entry.name)
    free_after = shutil.disk_usage(probe).free / float(1024**3)
    return {
        "free_gib_before": round(free_before, 3),
        "free_gib_after": round(free_after, 3),
        "removed_entries": removed,
    }


def write_burst_manifest(
    repo_out: Path,
    burst_id: str,
    started_at: float,
    metadata: Dict[str, Any],
    artifacts: List[Tuple[str, Path, str]],
) -> Path:
    records = []
    for name, path, scope in artifacts:
        if path.exists():
            records.append(
                {
                    "name": name,
                    "filename": path.name,
                    "scope": scope,
                    "bytes": path.stat().st_size,
                    "sha256": sha256_file(path),
                }
            )
    gpu_name = "cpu"
    torch_ver = None
    try:
        import torch

        torch_ver = torch.__version__
        if torch.cuda.is_available():
            gpu_name = torch.cuda.get_device_name(0)
    except Exception:
        pass
    manifest = {
        "burst_id": burst_id,
        "stage": "stage3_baselines",
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "elapsed_sec": round(time.time() - started_at, 3),
        "python": platform.python_version(),
        "torch": torch_ver,
        "gpu": gpu_name,
        "artifacts": records,
        **metadata,
    }
    return atomic_write_json(manifest, repo_out / "manifests" / f"{burst_id}.json")


def _parse_ver(v: str) -> Tuple[int, int, int]:
    nums = [int(x) for x in re.findall(r"\d+", v)[:3]]
    while len(nums) < 3:
        nums.append(0)
    return (nums[0], nums[1], nums[2])


def load_spine(cfg: Dict[str, Any]) -> Tuple[Any, Dict[str, str]]:
    import pandas as pd

    m_cands = [
        cfg["repo_out"] / "data" / "spine_manifest.parquet",
        cfg["repo_dir"] / "data" / "spine_manifest.parquet",
        cfg["data_dir"] / "spine_manifest.parquet",
    ]
    t_cands = [
        cfg["cache_out"] / "spine_v1.parquet",
        cfg["data_dir"] / "spine_v1.parquet",
    ]
    m_path = next((p for p in m_cands if p.exists()), None)
    t_path = next((p for p in t_cands if p.exists()), None)
    if m_path is None:
        raise FileNotFoundError(f"spine_manifest.parquet not found in {[str(p) for p in m_cands]}")
    if t_path is None:
        raise FileNotFoundError(f"spine_v1.parquet not found in {[str(p) for p in t_cands]}")

    manifest = pd.read_parquet(m_path).sort_values("doc_id").reset_index(drop=True)
    texts = pd.read_parquet(t_path)
    t_col = next((c for c in ("text", "clipped_text", "full_text", "raw_text") if c in texts.columns), "text")
    text_map = dict(zip(texts["doc_id"].astype(str), texts[t_col].astype(str)))
    return manifest, text_map


# ---------------------------------------------------------------------------
# B3.1-B3.2: Falcon-7B + Falcon-7B-Instruct (CPD k=1 + Binoculars + Fast-DetectGPT + LAPD)
# ---------------------------------------------------------------------------
def run_falcon7b_shard(cfg: Dict[str, Any], started_at: float) -> Path:
    import pandas as pd
    import torch
    from huggingface_hub import snapshot_download
    from transformers import AutoModelForCausalLM, AutoTokenizer

    burst_id = cfg["burst_id"]
    shard_idx = cfg["shard_idx"]
    num_shards = cfg["num_shards"]
    stage_dir = cfg["repo_out"] / "results" / "stage3"
    shard_path = stage_dir / f"falcon7b_shard_{shard_idx}.parquet"
    manifest_path = cfg["repo_out"] / "manifests" / f"{burst_id}.json"

    if shard_path.exists() and manifest_path.exists() and not cfg["force"]:
        print(f"[{burst_id}] Falcon shard already completed; skipping.")
        return manifest_path

    os.environ["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = "1"
    os.environ["HF_XET_HIGH_PERFORMANCE"] = "1"
    clean_hf_cache(min_free_gib=cfg["min_free_gib"], force=False)

    manifest_df, text_map = load_spine(cfg)
    n = len(manifest_df)
    start_i = (n * shard_idx) // num_shards
    end_i = (n * (shard_idx + 1)) // num_shards
    shard_df = manifest_df.iloc[start_i:end_i].reset_index(drop=True)
    doc_ids = shard_df["doc_id"].astype(str).tolist()
    texts = [text_map[d] for d in doc_ids]

    # Download safetensors ONLY, skipping 27.69 GB coreml/* and 14.43 GB *.bin
    base_dir = snapshot_download(
        repo_id=FALCON_BASE_REPO,
        revision=FALCON_BASE_REV,
        ignore_patterns=["*.bin", "coreml/*"],
    )
    inst_dir = snapshot_download(
        repo_id=FALCON_INST_REPO,
        revision=FALCON_INST_REV,
        ignore_patterns=["*.bin", "coreml/*"],
    )

    from scripts.colab.common import native_bf16_supported

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if native_bf16_supported() else torch.float32

    tok = AutoTokenizer.from_pretrained(base_dir, use_fast=True, trust_remote_code=False)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token

    # Step 1: Load BASE falcon-7b ONLY for CPD (k=1) length-1 sparse gather (< 1 GB RAM)
    base_model = AutoModelForCausalLM.from_pretrained(
        base_dir,
        use_safetensors=True,
        trust_remote_code=False,
        torch_dtype=dtype,
        low_cpu_mem_usage=True,
    ).to(device)
    base_model.eval()

    encoded_docs: List[List[int]] = []
    succ_by_prev: Dict[int, set[int]] = defaultdict(set)
    for txt in texts:
        ids = tok.encode(txt, add_special_tokens=False, truncation=True, max_length=512)
        encoded_docs.append(ids)
        for t in range(1, len(ids)):
            succ_by_prev[int(ids[t - 1])].add(int(ids[t]))

    unique_prev = sorted(succ_by_prev.keys())
    bigram_logp: Dict[Tuple[int, int], float] = {}
    cpd_bs = 256
    for s in range(0, len(unique_prev), cpd_bs):
        u_chunk = unique_prev[s : s + cpd_bs]
        inp = torch.tensor([[u] for u in u_chunk], dtype=torch.long, device=device)
        assert inp.shape[1] == 1, f"Falcon CPD(k=1) invariant violated: shape={tuple(inp.shape)}"
        pos = torch.zeros_like(inp)
        with torch.inference_mode():
            logits = base_model(input_ids=inp, position_ids=pos).logits[:, 0, :].float()
            lps = torch.log_softmax(logits, dim=-1)
        for ri, u in enumerate(u_chunk):
            vs = sorted(succ_by_prev[u])
            v_idx = torch.tensor(vs, dtype=torch.long, device=device)
            vals = lps[ri].index_select(0, v_idx).cpu().tolist()
            for v, lp in zip(vs, vals):
                bigram_logp[(u, v)] = float(lp)

    # Step 2: Load falcon-7b-instruct alongside BASE (<= 32 GiB on A100-40GB / G4 with bs <= 4 + inference_mode)
    inst_model = AutoModelForCausalLM.from_pretrained(
        inst_dir,
        use_safetensors=True,
        trust_remote_code=False,
        torch_dtype=dtype,
        low_cpu_mem_usage=True,
    ).to(device)
    inst_model.eval()

    bs = min(4, cfg["batch_size"])
    records: List[Dict[str, Any]] = []
    for s in range(0, len(doc_ids), bs):
        c_ids = encoded_docs[s : s + bs]
        c_dids = doc_ids[s : s + bs]
        max_len = max(2, max((len(x) for x in c_ids), default=2))
        pad_id = int(tok.pad_token_id)
        input_ids = torch.full((len(c_ids), max_len), pad_id, dtype=torch.long, device=device)
        attn_mask = torch.zeros_like(input_ids)
        for bi, seq in enumerate(c_ids):
            if seq:
                input_ids[bi, : len(seq)] = torch.tensor(seq, dtype=torch.long, device=device)
                attn_mask[bi, : len(seq)] = 1

        with torch.inference_mode():
            b_logits = base_model(input_ids=input_ids, attention_mask=attn_mask).logits[:, :-1, :].float()
            i_logits = inst_model(input_ids=input_ids, attention_mask=attn_mask).logits[:, :-1, :].float()
            targets = input_ids[:, 1:]
            valid = attn_mask[:, 1:].bool()

            lp_b = torch.log_softmax(b_logits, dim=-1)
            lp_i = torch.log_softmax(i_logits, dim=-1)
            p_i = torch.exp(lp_i)

            tok_lp_b = lp_b.gather(-1, targets.unsqueeze(-1)).squeeze(-1)
            tok_lp_i = lp_i.gather(-1, targets.unsqueeze(-1)).squeeze(-1)
            xent_ib = -(p_i * lp_b).sum(dim=-1)

            mu_sc = (p_i * lp_b).sum(dim=-1)
            var_sc = (p_i * (lp_b ** 2)).sum(dim=-1) - (mu_sc ** 2)

            diff_lp = lp_i - lp_b
            tok_lapd = tok_lp_i - tok_lp_b
            mu_lapd = (p_i * diff_lp).sum(dim=-1)
            var_lapd = (p_i * (diff_lp ** 2)).sum(dim=-1) - (mu_lapd ** 2)

        for bi, (did, seq) in enumerate(zip(c_dids, c_ids)):
            vm = valid[bi]
            n_t = int(vm.sum().item())
            if n_t < 2 or len(seq) < 2:
                records.append(
                    {
                        "doc_id": did,
                        "falcon7b_cpd_k1": 0.0,
                        "falcon7b_binoculars": 1.0,
                        "falcon7b_fast_detectgpt": 0.0,
                        "falcon7b_lapd_raw": 0.0,
                        "falcon7b_lapd_std": 0.0,
                        "falcon7b_mean_nll_base": 0.0,
                    }
                )
                continue
            lb = tok_lp_b[bi, vm].cpu().numpy().astype(np.float64)
            li = tok_lp_i[bi, vm].cpu().numpy().astype(np.float64)
            xe = xent_ib[bi, vm].cpu().numpy().astype(np.float64)
            mb = mu_sc[bi, vm].cpu().numpy().astype(np.float64)
            vb = np.clip(var_sc[bi, vm].cpu().numpy().astype(np.float64), 1e-8, None)
            dl = tok_lapd[bi, vm].cpu().numpy().astype(np.float64)
            ml = mu_lapd[bi, vm].cpu().numpy().astype(np.float64)
            vl = np.clip(var_lapd[bi, vm].cpu().numpy().astype(np.float64), 1e-8, None)

            n_use = min(len(lb), len(seq) - 1)
            lp_k1 = np.array([bigram_logp[(int(seq[t - 1]), int(seq[t]))] for t in range(1, n_use + 1)], dtype=np.float64)
            cpd_val = float(np.mean(lb[:n_use] - lp_k1))
            bino_val = float(np.mean(-lb) / max(float(np.mean(xe)), 1e-8))
            fdgpt_val = float(np.sum(lb - mb) / math.sqrt(float(np.sum(vb))))
            lapd_raw = float(np.mean(dl))
            lapd_std = float(np.sum(dl - ml) / math.sqrt(float(np.sum(vl))))

            records.append(
                {
                    "doc_id": did,
                    "falcon7b_cpd_k1": cpd_val,
                    "falcon7b_binoculars": bino_val,
                    "falcon7b_fast_detectgpt": fdgpt_val,
                    "falcon7b_lapd_raw": lapd_raw,
                    "falcon7b_lapd_std": lapd_std,
                    "falcon7b_mean_nll_base": float(np.mean(-lb)),
                }
            )

    unload_cuda_objects(base_model, inst_model, tok)
    cache_stats = clean_hf_cache(min_free_gib=cfg["min_free_gib"], force=True)

    out_df = pd.DataFrame(records).sort_values("doc_id").reset_index(drop=True)
    atomic_write_parquet(out_df, shard_path, repo_safe=True, compression="zstd")
    artifacts: List[Tuple[str, Path, str]] = [(f"falcon7b_shard_{shard_idx}", shard_path, "repo")]

    shards = [stage_dir / f"falcon7b_shard_{i}.parquet" for i in range(num_shards)]
    merged = False
    if all(p.exists() for p in shards):
        full_df = pd.concat([pd.read_parquet(p) for p in shards], ignore_index=True)
        full_df = full_df.drop_duplicates(subset=["doc_id"], keep="last").sort_values("doc_id").reset_index(drop=True)
        m_path = stage_dir / "falcon7b_scores.parquet"
        atomic_write_parquet(full_df, m_path, repo_safe=True, compression="zstd")
        artifacts.append(("falcon7b_scores_merged", m_path, "repo"))
        merged = True

    return write_burst_manifest(
        cfg["repo_out"],
        burst_id,
        started_at,
        metadata={
            "base_model": {"repo_id": FALCON_BASE_REPO, "revision": FALCON_BASE_REV},
            "instruct_model": {"repo_id": FALCON_INST_REPO, "revision": FALCON_INST_REV},
            "trust_remote_code": False,
            "ignore_patterns": ["*.bin", "coreml/*"],
            "batch_size": bs,
            "shard_idx": shard_idx,
            "num_shards": num_shards,
            "rows": len(out_df),
            "unique_prev_tokens": len(unique_prev),
            "unique_observed_bigrams": len(bigram_logp),
            "merged": merged,
            "cache_cleanup": cache_stats,
        },
        artifacts=artifacts,
    )


# ---------------------------------------------------------------------------
# B3.3-B3.6: 3-Seed Supervised ModernBERT-large & DeBERTa-v3-large (Zero Weight Sync!)
# ---------------------------------------------------------------------------
def fit_platt_and_thresholds(logits: np.ndarray, y_true: np.ndarray, is_native_human: np.ndarray) -> Dict[str, float]:
    """Fit Platt sigmoid calibration on calib and empirical 99th/95th pct native human thresholds."""
    from sklearn.linear_model import LogisticRegression

    x = logits.reshape(-1, 1)
    y = y_true.astype(int)
    if len(np.unique(y)) >= 2:
        lr = LogisticRegression(C=1e4, solver="lbfgs", max_iter=1000)
        lr.fit(x, y)
        platt_a = float(lr.coef_[0, 0])
        platt_b = float(lr.intercept_[0])
    else:
        platt_a, platt_b = 1.0, 0.0

    cal_probs = 1.0 / (1.0 + np.exp(-np.clip(platt_a * logits + platt_b, -50.0, 50.0)))
    nat_probs = cal_probs[is_native_human]
    tau_1 = float(np.quantile(nat_probs, 0.99)) if len(nat_probs) else 0.99
    tau_5 = float(np.quantile(nat_probs, 0.95)) if len(nat_probs) else 0.95
    return {
        "platt_a": platt_a,
        "platt_b": platt_b,
        "tau_1pct": tau_1,
        "tau_5pct": tau_5,
        "n_calib_native_human": int(np.sum(is_native_human)),
    }


def _resolve_supervised_train_plan(
    backbone_key: str,
    batch_size: int,
    *,
    has_cuda: bool,
    bf16_ok: bool,
    vram_gib: float,
) -> Dict[str, Any]:
    """Select safe fp32 master weights + autocast/GradScaler + T4 DeBERTa-v3 batch/accum plan."""
    import torch

    is_deberta = backbone_key == "deberta-v3-large"
    if is_deberta:
        amp_dtype = torch.bfloat16 if bf16_ok else torch.float32
    else:
        amp_dtype = torch.bfloat16 if bf16_ok else (torch.float16 if has_cuda else torch.float32)

    use_autocast = bool(has_cuda and amp_dtype in (torch.bfloat16, torch.float16))
    use_grad_scaler = bool(has_cuda and amp_dtype == torch.float16)

    train_bs = min(8, max(1, int(batch_size)))
    grad_accum = 1
    if is_deberta and amp_dtype == torch.float32 and has_cuda and 0.0 < vram_gib <= 16.0:
        if train_bs > 4:
            grad_accum = max(2, int(math.ceil(train_bs / 4.0)))
            train_bs = 4
        else:
            grad_accum = 2

    eval_bs = (
        min(16, max(1, int(batch_size)))
        if (is_deberta and amp_dtype == torch.float32)
        else max(16, int(batch_size))
    )
    return {
        "weight_dtype": torch.float32,
        "amp_dtype": amp_dtype,
        "use_autocast": use_autocast,
        "use_grad_scaler": use_grad_scaler,
        "train_batch_size": train_bs,
        "grad_accum": grad_accum,
        "eval_batch_size": eval_bs,
    }


def run_supervised_finetune_burst(
    cfg: Dict[str, Any],
    *,
    backbone_key: str,
    seeds: Sequence[int],
    started_at: float,
) -> Path:
    import pandas as pd
    import torch
    from torch.utils.data import DataLoader, Dataset
    from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_cosine_schedule_with_warmup

    burst_id = cfg["burst_id"]
    stage_dir = cfg["repo_out"] / "results" / "stage3"
    manifest_path = cfg["repo_out"] / "manifests" / f"{burst_id}.json"

    from scripts.colab.common import load_deberta_tokenizer, native_bf16_supported

    is_deberta = backbone_key == "deberta-v3-large"
    if is_deberta:
        if _parse_ver(torch.__version__) < (2, 6, 0):
            raise RuntimeError(f"DeBERTa-v3 requires torch>=2.6; found {torch.__version__}")
        repo_id, revision, use_safe, attn_impl = DEBERTA_L_REPO, DEBERTA_L_REV, False, "eager"
    else:
        repo_id, revision, use_safe, attn_impl = MODERNBERT_L_REPO, MODERNBERT_L_REV, True, "sdpa"

    has_cuda = bool(torch.cuda.is_available())
    vram_gib = 0.0
    if has_cuda:
        try:
            vram_gib = float(torch.cuda.get_device_properties(0).total_memory) / float(1024**3)
        except Exception:
            vram_gib = 0.0
    plan = _resolve_supervised_train_plan(
        backbone_key,
        cfg["batch_size"],
        has_cuda=has_cuda,
        bf16_ok=native_bf16_supported(),
        vram_gib=vram_gib,
    )
    weight_dtype = plan["weight_dtype"]
    amp_dtype = plan["amp_dtype"]
    use_autocast = plan["use_autocast"]
    use_grad_scaler = plan["use_grad_scaler"]
    train_bs = plan["train_batch_size"]
    grad_accum = plan["grad_accum"]
    eval_bs = plan["eval_batch_size"]

    manifest_df, text_map = load_spine(cfg)
    all_doc_ids = manifest_df["doc_id"].astype(str).tolist()
    all_texts = [text_map[d] for d in all_doc_ids]

    dev_mask = manifest_df["split"].astype(str) == "dev_fit"
    calib_mask = manifest_df["split"].astype(str) == "calib"
    dev_df = manifest_df[dev_mask].reset_index(drop=True)
    dev_texts = [text_map[str(d)] for d in dev_df["doc_id"].astype(str)]
    dev_labels = dev_df["is_ai"].astype(int).tolist()

    class _TextDS(Dataset):
        def __init__(self, txts: Sequence[str], labels: Optional[Sequence[int]] = None) -> None:
            self.txts = list(txts)
            self.labels = list(labels) if labels is not None else None

        def __len__(self) -> int:
            return len(self.txts)

        def __getitem__(self, idx: int) -> Dict[str, Any]:
            item: Dict[str, Any] = {"text": self.txts[idx]}
            if self.labels is not None:
                item["label"] = int(self.labels[idx])
            return item

    if is_deberta:
        tok = load_deberta_tokenizer(repo_id, revision)
    else:
        tok = AutoTokenizer.from_pretrained(repo_id, revision=revision, use_fast=True)

    def _collate(batch: List[Dict[str, Any]]) -> Dict[str, Any]:
        enc = tok(
            [b["text"] for b in batch],
            padding=True,
            truncation=True,
            max_length=512,
            return_tensors="pt",
        )
        if "label" in batch[0]:
            enc["labels"] = torch.tensor([b["label"] for b in batch], dtype=torch.long)
        return enc

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    artifacts: List[Tuple[str, Path, str]] = []
    calib_records: Dict[str, Any] = {}

    for seed in seeds:
        seed_out_path = stage_dir / f"sup_{backbone_key}_seed{seed}.parquet"
        seed_cal_path = stage_dir / f"sup_{backbone_key}_seed{seed}_calib.json"
        if seed_out_path.exists() and seed_cal_path.exists() and not cfg["force"]:
            artifacts.append((f"sup_{backbone_key}_seed{seed}", seed_out_path, "repo"))
            calib_records[str(seed)] = json.loads(seed_cal_path.read_text(encoding="utf-8"))
            continue

        torch.manual_seed(seed)
        np.random.seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)

        load_kw: Dict[str, Any] = {
            "revision": revision,
            "num_labels": 2,
            "use_safetensors": use_safe,
            "attn_implementation": attn_impl,
            "torch_dtype": weight_dtype,
        }
        if not is_deberta:
            load_kw["reference_compile"] = False
        try:
            model = AutoModelForSequenceClassification.from_pretrained(repo_id, **load_kw).to(device)
        except TypeError:
            load_kw.pop("reference_compile", None)
            model = AutoModelForSequenceClassification.from_pretrained(repo_id, **load_kw).to(device)

        if hasattr(model, "gradient_checkpointing_enable"):
            model.gradient_checkpointing_enable()

        train_loader = DataLoader(
            _TextDS(dev_texts, dev_labels),
            batch_size=train_bs,
            shuffle=True,
            collate_fn=_collate,
        )
        opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=0.01)
        scaler = torch.amp.GradScaler("cuda", enabled=use_grad_scaler)
        steps_per_epoch = max(1, int(math.ceil(len(train_loader) / float(grad_accum))))
        total_steps = max(1, steps_per_epoch * cfg["epochs"])
        sched = get_cosine_schedule_with_warmup(opt, num_warmup_steps=max(1, total_steps // 10), num_training_steps=total_steps)

        # Ephemeral temp dir for any scratch work — immediately wiped (ZERO weight sync-down!)
        ephemeral_dir = Path(tempfile.mkdtemp(prefix=f"toposhear_ephem_{backbone_key}_{seed}_"))
        try:
            model.train()
            for _epoch in range(cfg["epochs"]):
                opt.zero_grad(set_to_none=True)
                for step_i, batch in enumerate(train_loader):
                    batch = {k: v.to(device) for k, v in batch.items()}
                    with torch.autocast("cuda", dtype=amp_dtype, enabled=use_autocast):
                        loss = model(**batch).loss / float(grad_accum)
                    if use_grad_scaler:
                        scaler.scale(loss).backward()
                    else:
                        loss.backward()
                    is_update = ((step_i + 1) % grad_accum == 0) or ((step_i + 1) == len(train_loader))
                    if is_update:
                        if use_grad_scaler:
                            scaler.unscale_(opt)
                            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                            scaler.step(opt)
                            scaler.update()
                        else:
                            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                            opt.step()
                        opt.zero_grad(set_to_none=True)
                        sched.step()

            # Score all 7,600 docs
            model.eval()
            eval_loader = DataLoader(
                _TextDS(all_texts),
                batch_size=eval_bs,
                shuffle=False,
                collate_fn=_collate,
            )
            all_logits: List[float] = []
            with torch.inference_mode():
                for batch in eval_loader:
                    batch = {k: v.to(device) for k, v in batch.items()}
                    with torch.autocast("cuda", dtype=amp_dtype, enabled=use_autocast):
                        logits = model(**batch).logits.float()
                    # Margin logit: class1 - class0
                    margin = (logits[:, 1] - logits[:, 0]).cpu().tolist()
                    all_logits.extend(float(v) for v in margin)
        finally:
            shutil.rmtree(ephemeral_dir, ignore_errors=True)
            unload_cuda_objects(model, opt, sched, scaler)

        logits_np = np.asarray(all_logits, dtype=np.float64)
        calib_idx = calib_mask.to_numpy()
        calib_y = manifest_df.loc[calib_mask, "is_ai"].astype(int).to_numpy()
        calib_native_h = calib_y == 0
        cal = fit_platt_and_thresholds(logits_np[calib_idx], calib_y, calib_native_h)
        cal_probs = 1.0 / (1.0 + np.exp(-np.clip(cal["platt_a"] * logits_np + cal["platt_b"], -50.0, 50.0)))

        pred_df = pd.DataFrame(
            {
                "doc_id": all_doc_ids,
                f"sup_{backbone_key}_seed{seed}_logit": logits_np,
                f"sup_{backbone_key}_seed{seed}_prob": cal_probs,
            }
        )
        atomic_write_parquet(pred_df, seed_out_path, repo_safe=True, compression="zstd")
        atomic_write_json(cal, seed_cal_path)
        artifacts.append((f"sup_{backbone_key}_seed{seed}", seed_out_path, "repo"))
        artifacts.append((f"sup_{backbone_key}_seed{seed}_calib", seed_cal_path, "repo"))
        calib_records[str(seed)] = cal

    unload_cuda_objects(tok)
    cache_stats = clean_hf_cache(min_free_gib=cfg["min_free_gib"], force=False)

    # Auto-merge 3-seed ensemble when all 3 seeds exist
    all_seed_paths = [stage_dir / f"sup_{backbone_key}_seed{s}.parquet" for s in DEFAULT_SEEDS]
    merged_3seed = False
    if all(p.exists() for p in all_seed_paths):
        dfs = [pd.read_parquet(p) for p in all_seed_paths]
        ens = dfs[0]
        for nxt in dfs[1:]:
            ens = ens.merge(nxt, on="doc_id", how="inner")
        logit_cols = [f"sup_{backbone_key}_seed{s}_logit" for s in DEFAULT_SEEDS]
        prob_cols = [f"sup_{backbone_key}_seed{s}_prob" for s in DEFAULT_SEEDS]
        ens[f"sup_{backbone_key}_mean_logit"] = ens[logit_cols].mean(axis=1)
        ens[f"sup_{backbone_key}_mean_prob"] = ens[prob_cols].mean(axis=1)
        ens_path = stage_dir / f"sup_{backbone_key}_3seed.parquet"
        atomic_write_parquet(ens, ens_path, repo_safe=True, compression="zstd")
        artifacts.append((f"sup_{backbone_key}_3seed_merged", ens_path, "repo"))
        merged_3seed = True

    return write_burst_manifest(
        cfg["repo_out"],
        burst_id,
        started_at,
        metadata={
            "backbone_key": backbone_key,
            "repo_id": repo_id,
            "revision": revision,
            "weight_dtype": str(weight_dtype),
            "amp_dtype": str(amp_dtype),
            "use_autocast": bool(use_autocast),
            "use_grad_scaler": bool(use_grad_scaler),
            "train_batch_size": int(train_bs),
            "grad_accum": int(grad_accum),
            "attn_implementation": attn_impl,
            "gradient_checkpointing": True,
            "checkpoint_sync_down": False,
            "train_split": "dev_fit",
            "train_rows": int(len(dev_df)),
            "seeds_run": list(seeds),
            "calibration": calib_records,
            "merged_3seed": merged_3seed,
            "cache_cleanup": cache_stats,
        },
        artifacts=artifacts,
    )


# ---------------------------------------------------------------------------
# B3.7: PHD (roberta-base + ModernBERT-large) + Short-PHD + Study-1 Static PH
# ---------------------------------------------------------------------------
def compute_phd_estimate(points: np.ndarray, *, seed: int = 20261206, n_repeats: int = 7, alpha: float = 1.0) -> float:
    """0D Persistent Homology Dimension (Tulchinskii et al., NeurIPS 2023) via MST alpha-sum slope."""
    X = np.asarray(points, dtype=np.float64)
    n = X.shape[0]
    if n < 12:
        return float("nan")
    rng = np.random.default_rng(seed)
    # Pairwise Euclidean distance matrix on normalized embeddings
    norms = np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-12)
    Xn = X / norms
    diff = Xn[:, None, :] - Xn[None, :, :]
    D_full = np.linalg.norm(diff, axis=-1)

    grid_sizes = sorted(set(max(8, int(round(n * f))) for f in (0.25, 0.40, 0.55, 0.70, 0.85, 1.0)))
    if len(grid_sizes) < 3:
        return float("nan")

    def _mst_alpha_sum(sub_idx: np.ndarray) -> float:
        m = len(sub_idx)
        sub_d = D_full[np.ix_(sub_idx, sub_idx)]
        # Prim's algorithm O(m^2)
        in_tree = np.zeros(m, dtype=bool)
        min_edge = np.full(m, np.inf, dtype=np.float64)
        in_tree[0] = True
        min_edge = sub_d[0].copy()
        total = 0.0
        for _ in range(m - 1):
            min_edge[in_tree] = np.inf
            nxt = int(np.argmin(min_edge))
            w = float(min_edge[nxt])
            if np.isfinite(w) and w > 0.0:
                total += w ** alpha
            in_tree[nxt] = True
            min_edge = np.minimum(min_edge, sub_d[nxt])
        return total

    xs, ys = [], []
    for k in grid_sizes:
        vals = []
        reps = 1 if k == n else n_repeats
        for _ in range(reps):
            idx = np.arange(n) if k == n else rng.choice(n, size=k, replace=False)
            vals.append(_mst_alpha_sum(idx))
        mean_val = float(np.mean(vals))
        if mean_val > 1e-12:
            xs.append(math.log(float(k)))
            ys.append(math.log(mean_val))
    if len(xs) < 3:
        return float("nan")
    slope = float(np.polyfit(np.asarray(xs), np.asarray(ys), 1)[0])
    denom = max(1e-6, 1.0 - slope)
    return float(alpha / denom)


def compute_study1_static_ph_summary(points: np.ndarray) -> Dict[str, float]:
    """Static VR H0/H1 persistence summary (Study-1 comparator)."""
    X = np.asarray(points, dtype=np.float64)
    n = X.shape[0]
    if n < 4:
        return {"h0_total_pers": 0.0, "h0_mean_pers": 0.0, "h1_total_pers": 0.0, "h1_count": 0.0}
    # Cap cloud size at 128 deterministically for fast O(n^2) VR computation
    if n > 128:
        idx = np.linspace(0, n - 1, 128, dtype=int)
        X = X[idx]
    norms = np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-12)
    U = X / norms
    D = np.clip(1.0 - U @ U.T, 0.0, 2.0)
    np.fill_diagonal(D, 0.0)
    try:
        from ripser import ripser

        dgms = ripser(D, maxdim=1, distance_matrix=True)["dgms"]
        d0 = dgms[0]
        d0_fin = d0[np.isfinite(d0[:, 1])]
        p0 = d0_fin[:, 1] - d0_fin[:, 0] if d0_fin.size else np.zeros(0)
        d1 = dgms[1] if len(dgms) > 1 else np.empty((0, 2))
        d1_fin = d1[np.isfinite(d1[:, 1])] if d1.size else np.empty((0, 2))
        p1 = d1_fin[:, 1] - d1_fin[:, 0] if d1_fin.size else np.zeros(0)
        return {
            "h0_total_pers": float(np.sum(p0)),
            "h0_mean_pers": float(np.mean(p0)) if len(p0) else 0.0,
            "h1_total_pers": float(np.sum(p1)),
            "h1_count": float(len(p1)),
        }
    except Exception:
        return {"h0_total_pers": 0.0, "h0_mean_pers": 0.0, "h1_total_pers": 0.0, "h1_count": 0.0}


def run_b3_7_geometric_baselines(cfg: Dict[str, Any], started_at: float) -> Path:
    import pandas as pd
    import torch
    from transformers import AutoModel, AutoTokenizer

    burst_id = "B3.7"
    stage_dir = cfg["repo_out"] / "results" / "stage3"
    out_path = stage_dir / "geometric_phd_study1.parquet"
    manifest_path = cfg["repo_out"] / "manifests" / f"{burst_id}.json"

    if out_path.exists() and manifest_path.exists() and not cfg["force"]:
        print(f"[{burst_id}] Geometric baselines already completed; skipping.")
        return manifest_path

    manifest_df, text_map = load_spine(cfg)
    doc_ids = manifest_df["doc_id"].astype(str).tolist()
    texts = [text_map[d] for d in doc_ids]
    from scripts.colab.common import native_bf16_supported

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if native_bf16_supported() else torch.float32

    prefix_sha = sha256_text("\n".join(SHORT_PHD_PREFIXES))
    rows: Dict[str, Dict[str, Any]] = {d: {"doc_id": d} for d in doc_ids}

    # Part A: roberta-base (PHD + Short-PHD on [64-150] bin + Study-1 static PH)
    tok_rb = AutoTokenizer.from_pretrained(ROBERTA_B_REPO, revision=ROBERTA_B_REV, use_fast=True)
    mod_rb = AutoModel.from_pretrained(
        ROBERTA_B_REPO, revision=ROBERTA_B_REV, use_safetensors=True, torch_dtype=dtype
    ).to(device)
    mod_rb.eval()

    for idx_i, (_, mrow) in enumerate(manifest_df.iterrows()):
        did = str(mrow["doc_id"])
        txt = text_map[did]
        enc = tok_rb(txt, truncation=True, max_length=512, return_tensors="pt")
        n_sub = int(enc["input_ids"].shape[1])
        with torch.inference_mode():
            hs = mod_rb(**{k: v.to(device) for k, v in enc.items()}).last_hidden_state[0].float().cpu().numpy()
        # Strip CLS/SEP special tokens
        inner = hs[1:-1] if hs.shape[0] > 4 else hs
        rows[did]["phd_roberta_base"] = compute_phd_estimate(inner, seed=cfg["seed"] + idx_i)

        # Study-1 static PH (whole cloud)
        s1_all = compute_study1_static_ph_summary(inner)
        for k, v in s1_all.items():
            rows[did][f"study1_all_{k}"] = v

        # Short-PHD (12 neutral-encyclopedia prefix rounds) on [64-150]-subword bin
        is_short_bin = 64 <= n_sub <= 150
        rows[did]["is_short_bin_64_150"] = bool(is_short_bin)
        if is_short_bin:
            round_vals = []
            for r_i, pref in enumerate(SHORT_PHD_PREFIXES):
                enc_p = tok_rb(f"{pref} {txt}", truncation=True, max_length=512, return_tensors="pt")
                with torch.inference_mode():
                    hsp = mod_rb(**{k: v.to(device) for k, v in enc_p.items()}).last_hidden_state[0].float().cpu().numpy()
                round_vals.append(compute_phd_estimate(hsp[1:-1], seed=cfg["seed"] + idx_i * 13 + r_i))
            valid_r = [v for v in round_vals if np.isfinite(v)]
            rows[did]["short_phd_roberta_base"] = float(np.mean(valid_r)) if valid_r else float("nan")
        else:
            rows[did]["short_phd_roberta_base"] = rows[did]["phd_roberta_base"]

    unload_cuda_objects(mod_rb, tok_rb)

    # Part B: ModernBERT-large PHD (backbone parity for H1/C4!)
    tok_ml = AutoTokenizer.from_pretrained(MODERNBERT_L_REPO, revision=MODERNBERT_L_REV, use_fast=True)
    try:
        mod_ml = AutoModel.from_pretrained(
            MODERNBERT_L_REPO,
            revision=MODERNBERT_L_REV,
            use_safetensors=True,
            reference_compile=False,
            attn_implementation="sdpa",
            torch_dtype=dtype,
        ).to(device)
    except TypeError:
        mod_ml = AutoModel.from_pretrained(
            MODERNBERT_L_REPO,
            revision=MODERNBERT_L_REV,
            use_safetensors=True,
            torch_dtype=dtype,
        ).to(device)
    mod_ml.eval()

    for idx_i, did in enumerate(doc_ids):
        txt = text_map[did]
        enc = tok_ml(txt, truncation=True, max_length=512, return_tensors="pt")
        with torch.inference_mode():
            hs = mod_ml(**{k: v.to(device) for k, v in enc.items()}).last_hidden_state[0].float().cpu().numpy()
        inner = hs[1:-1] if hs.shape[0] > 4 else hs
        rows[did]["phd_modernbert_large"] = compute_phd_estimate(inner, seed=cfg["seed"] + idx_i)

    unload_cuda_objects(mod_ml, tok_ml)
    cache_stats = clean_hf_cache(min_free_gib=cfg["min_free_gib"], force=False)

    out_df = pd.DataFrame([rows[d] for d in doc_ids])
    atomic_write_parquet(out_df, out_path, repo_safe=True, compression="zstd")

    return write_burst_manifest(
        cfg["repo_out"],
        burst_id,
        started_at,
        metadata={
            "rows": len(out_df),
            "phd_backbones": [
                {"repo_id": ROBERTA_B_REPO, "revision": ROBERTA_B_REV},
                {"repo_id": MODERNBERT_L_REPO, "revision": MODERNBERT_L_REV},
            ],
            "short_phd_rounds": len(SHORT_PHD_PREFIXES),
            "short_phd_prefix_sha256": prefix_sha,
            "short_bin_doc_count": int(out_df["is_short_bin_64_150"].sum()),
            "cache_cleanup": cache_stats,
        },
        artifacts=[("geometric_phd_study1", out_path, "repo")],
    )


# ---------------------------------------------------------------------------
# B3.8: Frozen desklib/ai-text-detector-v1.01 (Custom Mean-Pool Head, OOD Tag)
# ---------------------------------------------------------------------------
def _load_desklib_detector(device: Any, dtype: Any) -> Tuple[Any, Any]:
    import torch
    import torch.nn as nn
    from huggingface_hub import hf_hub_download
    from safetensors.torch import load_file
    from transformers import AutoConfig, AutoModel, AutoTokenizer

    from scripts.colab.common import load_deberta_tokenizer, native_bf16_supported

    config = AutoConfig.from_pretrained(DESKLIB_REPO, revision=DESKLIB_REV)
    config._attn_implementation = "eager"
    tok = load_deberta_tokenizer(DESKLIB_REPO, DESKLIB_REV)

    class _DesklibMeanPoolDetector(nn.Module):
        def __init__(self, cfg_obj: Any) -> None:
            super().__init__()
            cfg_obj._attn_implementation = "eager"
            try:
                self.model = AutoModel.from_config(cfg_obj, attn_implementation="eager")
            except TypeError:
                self.model = AutoModel.from_config(cfg_obj)
            self.classifier = nn.Linear(cfg_obj.hidden_size, 1)

        def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
            out = self.model(input_ids=input_ids, attention_mask=attention_mask)
            hs = out.last_hidden_state
            mask_exp = attention_mask.unsqueeze(-1).expand(hs.size()).float()
            sum_emb = torch.sum(hs.float() * mask_exp, dim=1)
            sum_mask = torch.clamp(mask_exp.sum(dim=1), min=1e-9)
            pooled = sum_emb / sum_mask
            return self.classifier(pooled.to(self.classifier.weight.dtype)).squeeze(-1)

    det = _DesklibMeanPoolDetector(config)
    st_path = hf_hub_download(repo_id=DESKLIB_REPO, revision=DESKLIB_REV, filename="model.safetensors")
    state = load_file(st_path, device="cpu")
    missing, unexpected = det.load_state_dict(state, strict=False)
    if missing:
        # Handle checkpoints where encoder keys lack leading "model." prefix
        remapped = {}
        for k, v in state.items():
            if k.startswith(("classifier.", "model.")):
                remapped[k] = v
            else:
                remapped[f"model.{k}"] = v
        missing, unexpected = det.load_state_dict(remapped, strict=False)
    missing_set = set(missing)
    if "classifier.weight" in missing_set or "classifier.bias" in missing_set or len(missing) > 2:
        raise RuntimeError(
            f"Desklib checkpoint load integrity failed: missing={sorted(missing)}, unexpected={sorted(unexpected)}"
        )
    det = det.to(device=device, dtype=dtype)
    det.eval()
    return det, tok


def run_b3_8_desklib(cfg: Dict[str, Any], started_at: float) -> Path:
    import pandas as pd
    import torch

    burst_id = "B3.8"
    stage_dir = cfg["repo_out"] / "results" / "stage3"
    out_path = stage_dir / "desklib_v101_scores.parquet"
    manifest_path = cfg["repo_out"] / "manifests" / f"{burst_id}.json"

    if out_path.exists() and manifest_path.exists() and not cfg["force"]:
        print(f"[{burst_id}] Desklib scoring already completed; skipping.")
        return manifest_path

    manifest_df, text_map = load_spine(cfg)
    doc_ids = manifest_df["doc_id"].astype(str).tolist()
    texts = [text_map[d] for d in doc_ids]

    from scripts.colab.common import native_bf16_supported

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    # Desklib is DeBERTa-v3-based: strictly bf16 on L4/A100 or fp32 on T4 — NEVER fp16!
    dtype = torch.bfloat16 if native_bf16_supported() else torch.float32
    det, tok = _load_desklib_detector(device, dtype)

    bs = cfg["batch_size"]
    if dtype == torch.float32:
        bs = min(16, max(1, bs))
    logits_all: List[float] = []
    probs_all: List[float] = []
    for s in range(0, len(texts), bs):
        batch = texts[s : s + bs]
        enc = tok(batch, padding=True, truncation=True, max_length=512, return_tensors="pt")
        with torch.inference_mode():
            logits = det(enc["input_ids"].to(device), enc["attention_mask"].to(device)).float()
            probs = torch.sigmoid(logits)
        logits_all.extend(logits.cpu().tolist())
        probs_all.extend(probs.cpu().tolist())

    unload_cuda_objects(det, tok)
    cache_stats = clean_hf_cache(min_free_gib=cfg["min_free_gib"], force=False)

    # Strictly bar Desklib from RAID OOD claims (eligible ONLY on DetectRL-X, Fresh 2026, ESL, MAGE)
    sources = manifest_df["source"].astype(str).str.lower()
    splits = manifest_df["split"].astype(str).str.lower()
    is_raid = sources.str.contains("raid", na=False) | splits.isin(["dev_fit", "calib", "eval_raid"])
    ood_eligible = (~is_raid).tolist()

    probs_np = np.asarray(probs_all, dtype=np.float64)
    sat_high = float((probs_np > 0.999).mean())
    sat_low = float((probs_np < 0.001).mean())

    out_df = pd.DataFrame(
        {
            "doc_id": doc_ids,
            "desklib_v101_logit": logits_all,
            "desklib_v101_prob": probs_all,
            "desklib_ood_eligible": ood_eligible,
        }
    )
    atomic_write_parquet(out_df, out_path, repo_safe=True, compression="zstd")

    return write_burst_manifest(
        cfg["repo_out"],
        burst_id,
        started_at,
        metadata={
            "repo_id": DESKLIB_REPO,
            "revision": DESKLIB_REV,
            "use_safetensors": True,
            "attn_implementation": "eager",
            "batch_size": int(bs),
            "dtype": str(dtype),
            "rows": len(out_df),
            "ood_eligible_count": int(sum(ood_eligible)),
            "raid_barred_count": int(len(ood_eligible) - sum(ood_eligible)),
            "ceiling_saturation_gt_0_999": round(sat_high, 4),
            "floor_saturation_lt_0_001": round(sat_low, 4),
            "cache_cleanup": cache_stats,
        },
        artifacts=[("desklib_v101_scores", out_path, "repo")],
    )


def main(argv: Optional[Sequence[str]] = None) -> int:
    started_at = time.time()
    cfg = parse_runtime_config(argv)
    b = cfg["burst_id"]
    if b in ("B3.1", "B3.2"):
        manifest = run_falcon7b_shard(cfg, started_at)
    elif b == "B3.3":
        manifest = run_supervised_finetune_burst(cfg, backbone_key="modernbert-large", seeds=(20261206, 20261207), started_at=started_at)
    elif b == "B3.4":
        manifest = run_supervised_finetune_burst(cfg, backbone_key="modernbert-large", seeds=(20261208,), started_at=started_at)
    elif b == "B3.5":
        manifest = run_supervised_finetune_burst(cfg, backbone_key="deberta-v3-large", seeds=(20261206, 20261207), started_at=started_at)
    elif b == "B3.6":
        manifest = run_supervised_finetune_burst(cfg, backbone_key="deberta-v3-large", seeds=(20261208,), started_at=started_at)
    elif b == "B3.7":
        manifest = run_b3_7_geometric_baselines(cfg, started_at)
    elif b == "B3.8":
        manifest = run_b3_8_desklib(cfg, started_at)
    else:
        raise ValueError(f"Unhandled burst_id={b}")
    print(f"[{b}] Completed -> {manifest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
