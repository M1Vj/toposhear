#!/usr/bin/env python3
"""Stage 1.5 Colab Burst Runner (B1.5a-B1.5d) for TOPOSHEAR.

ZERO spaCy installs! Operates purely on Phase-2 spine_manifest.parquet +
out-of-repo cache/spine_v1.parquet:
  - B1.5a-c (3 shards covering all 7,600 docs):
      BASE Qwen/Qwen2.5-1.5B (8faed761d45a) + Qwen/Qwen2.5-1.5B-Instruct
      (989aa7980e4c) -> word-level BASE surprisals, LAPD, RelPPR, Binoculars,
      Fast-DetectGPT, 9 raw DivEye features, doc_ppl, masked_surprisal, and
      adaptive within-POS Null-B (M_C_hi, M_C_lo, null_b_m).
      Upon completing shard B1.5c (or when all 3 shards are present): merges
      shards, populates NullB_idx into Phase-3 repo/data/spine_manifest.parquet,
      fits DivEye-XGB strictly on dev_fit, and evaluates Risk R6 EASE Efficacy
      Gate (mean TPR@1%FPR drop >= 15 pp OR >= 10 pp AUROC drop on
      Fast-DetectGPT/Likelihood with BGE cosine >= 0.80).
  - B1.5d:
      BASE Qwen/Qwen2.5-1.5B CPD (k=1) across all 7,600 docs using length-1
      unique preceding token sequences [w_{t-1}] (add_special_tokens=False,
      position_id=0, input_ids.shape[1]==1 asserted, sparse (w_{t-1}, w_t)
      log-prob gather keeping peak RAM < 1 GB).

Dual-mode execution: Colab IPython stream_exec AND standalone CLI.
Zero raw text ever enters OUT_DIR / "repo".
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import os
import platform
import shutil
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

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
        (p for p in candidates if (p / "scripts" / "colab").is_dir() or (p / "src").is_dir()),
        Path("/content/toposhear"),
    )
    for p in (repo_root / "src", repo_root):
        ps = str(p)
        if ps not in sys.path:
            sys.path.insert(0, ps)
    return repo_root


_bootstrap_paths()

VALID_BURST_IDS = ("B1.5a", "B1.5b", "B1.5c", "B1.5d")
DEFAULT_BURST_SHARDS: Dict[str, Tuple[int, int]] = {
    "B1.5a": (0, 3),
    "B1.5b": (1, 3),
    "B1.5c": (2, 3),
    "B1.5d": (0, 1),
}

QWEN_BASE_REPO = "Qwen/Qwen2.5-1.5B"
QWEN_BASE_REV = "8faed761d45a"
QWEN_INST_REPO = "Qwen/Qwen2.5-1.5B-Instruct"
QWEN_INST_REV = "989aa7980e4c"
ROBERTA_LARGE_REPO = "FacebookAI/roberta-large"
ROBERTA_LARGE_REV = "722cf37b1afa"
MODERNBERT_LARGE_REPO = "answerdotai/ModernBERT-large"
MODERNBERT_LARGE_REV = "45bb4654a4d5"

MAX_INTERVENTION_FERTILITY = 4
PRIMARY_B_SUB = 10
MAX_REPO_ARTIFACT_BYTES = 10 * 1024 * 1024  # 10 MiB hard ceiling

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


def get_cuda_vram_gib() -> Optional[float]:
    """Return total CUDA device 0 VRAM in GiB, or None when running on CPU."""
    try:
        import torch

        if not torch.cuda.is_available():
            return None
        props = torch.cuda.get_device_properties(0)
        return float(props.total_memory) / float(1024**3)
    except Exception:
        return None


def resolve_safe_batch_size(
    requested_bs: Optional[int],
    vram_gib: Optional[float],
    *,
    mode: str = "surprisal",
) -> int:
    """Resolve and auto-cap batch size by GPU VRAM to prevent OOM on T4/L4."""
    if mode == "cpd":
        default_bs = 4
        bs = default_bs if requested_bs is None else max(1, int(requested_bs))
        if vram_gib is not None and float(vram_gib) <= 16.0:
            return min(bs, 4)
        return bs

    if vram_gib is None:
        return 2 if requested_bs is None else max(1, int(requested_bs))
    v = float(vram_gib)
    if v <= 16.0:
        cap = 1
    elif v <= 28.0:
        cap = 2
    else:
        cap = 4
    if requested_bs is None:
        return cap
    return max(1, min(int(requested_bs), cap))


def parse_runtime_config(argv: Optional[Sequence[str]] = None) -> Dict[str, Any]:
    parser = argparse.ArgumentParser(
        description="TOPOSHEAR Stage-1.5 Surprisals, Baselines, Null-B & CPD(k=1) (B1.5a-d)"
    )
    parser.add_argument("--burst-id", type=str, default=None, choices=VALID_BURST_IDS)
    parser.add_argument("--repo-dir", type=str, default=None)
    parser.add_argument("--data-dir", type=str, default=None)
    parser.add_argument("--out-dir", type=str, default=None)
    parser.add_argument("--shard-idx", type=int, default=None)
    parser.add_argument("--num-shards", type=int, default=None)
    parser.add_argument("--config", type=str, default=None)
    parser.add_argument("--seed", type=int, default=20261206)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--cpd-batch-size", type=int, default=256)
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
    for _p in (repo_dir / "src", repo_dir):
        _ps = str(_p)
        if _ps not in sys.path:
            sys.path.insert(0, _ps)
    data_dir = Path(
        str(_resolve(args.data_dir, "TOPOSHEAR_DATA_DIR", "data_dir", repo_dir / "cache"))
    ).expanduser().resolve()
    out_dir = Path(
        str(_resolve(args.out_dir, "TOPOSHEAR_OUT_DIR", "out_dir", repo_dir / "outputs"))
    ).expanduser().resolve()
    burst_id = str(_resolve(args.burst_id, "TOPOSHEAR_BURST_ID", "burst_id", "B1.5a"))
    if burst_id not in VALID_BURST_IDS:
        raise ValueError(f"Unsupported burst_id={burst_id!r}; expected {VALID_BURST_IDS}")

    def_idx, def_num = DEFAULT_BURST_SHARDS[burst_id]
    shard_idx = int(_resolve(args.shard_idx, "TOPOSHEAR_SHARD_IDX", "shard_idx", def_idx))
    num_shards = int(_resolve(args.num_shards, "TOPOSHEAR_NUM_SHARDS", "num_shards", def_num))
    if not (0 <= shard_idx < num_shards):
        raise ValueError(f"Invalid shard bounds: shard_idx={shard_idx}, num_shards={num_shards}")

    vram_gib = get_cuda_vram_gib()
    resolved_bs = resolve_safe_batch_size(args.batch_size, vram_gib, mode="surprisal")
    resolved_cpd_full_bs = resolve_safe_batch_size(args.batch_size, vram_gib, mode="cpd")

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
        "batch_size": resolved_bs,
        "cpd_full_batch_size": resolved_cpd_full_bs,
        "cpd_batch_size": max(16, int(args.cpd_batch_size)),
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


def atomic_write_parquet(
    df: Any,
    path: Path,
    *,
    repo_safe: bool,
    compression: str = "zstd",
    max_repo_bytes: int = MAX_REPO_ARTIFACT_BYTES,
) -> Path:
    if repo_safe:
        assert_repo_safe_df(df, path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    df.to_parquet(tmp, index=False, compression=compression)
    if repo_safe:
        size_bytes = tmp.stat().st_size
        if size_bytes > max_repo_bytes:
            tmp.unlink(missing_ok=True)
            raise ValueError(
                f"SIZE GUARD VIOLATION: repo artifact {path.name} is {size_bytes} bytes "
                f"(exceeds {max_repo_bytes} byte / 10 MiB limit)"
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
        "stage": "stage1_5_surprisal",
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "elapsed_sec": round(time.time() - started_at, 3),
        "python": platform.python_version(),
        "torch": torch_ver,
        "gpu": gpu_name,
        "artifacts": records,
        **metadata,
    }
    return atomic_write_json(manifest, repo_out / "manifests" / f"{burst_id}.json")


# ---------------------------------------------------------------------------
# Spine & Manifest Loading
# ---------------------------------------------------------------------------
def load_spine_and_manifest(cfg: Dict[str, Any]) -> Tuple[Any, Any, Path]:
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
        raise FileNotFoundError(f"Phase-2 spine_manifest.parquet not found in {[str(p) for p in m_cands]}")
    if t_path is None:
        raise FileNotFoundError(f"spine_v1.parquet text cache not found in {[str(p) for p in t_cands]}")

    manifest = pd.read_parquet(m_path).sort_values("doc_id").reset_index(drop=True)
    texts = pd.read_parquet(t_path)
    t_col = next((c for c in ("text", "clipped_text", "full_text", "raw_text") if c in texts.columns), None)
    if t_col is None:
        raise KeyError(f"No text column in {t_path}; found {list(texts.columns)}")
    text_map = dict(zip(texts["doc_id"].astype(str), texts[t_col].astype(str)))

    # SHA-256 verification on first 64 docs
    if "text_sha256" in manifest.columns:
        bad = 0
        for doc_id, expected in zip(manifest["doc_id"].astype(str).head(64), manifest["text_sha256"].astype(str).head(64)):
            txt = text_map.get(doc_id, "")
            if sha256_text(txt) != expected:
                bad += 1
        if bad:
            raise RuntimeError(f"SHA-256 mismatch on {bad}/64 docs between {m_path} and {t_path}")

    return manifest, text_map, m_path


def slice_shard(df: Any, shard_idx: int, num_shards: int) -> Any:
    n = len(df)
    start = (n * shard_idx) // num_shards
    end = (n * (shard_idx + 1)) // num_shards
    return df.iloc[start:end].reset_index(drop=True)


# ---------------------------------------------------------------------------
# Scalar Signal Equations (LAPD, RelPPR, DivEye-9, Null-B Packing)
# ---------------------------------------------------------------------------
def compute_relppr(entropies: Sequence[float]) -> Tuple[float, float]:
    """Exact RelPPR (arXiv:2610.33767v3): 1D topological prominence on interior maxima."""
    import numpy as np

    h = np.asarray(entropies, dtype=np.float64)
    L = len(h)
    if L < 3:
        return 0.0, 0.0
    mean_h = float(np.mean(h))
    prom_sum = 0.0
    for t in range(1, L - 1):
        if h[t] > h[t - 1] and h[t] > h[t + 1]:
            # Left saddle: walk left until strictly higher peak or boundary
            l_idx = t - 1
            while l_idx > 0 and h[l_idx] <= h[t]:
                l_idx -= 1
            left_min = float(np.min(h[l_idx : t + 1]))
            # Right saddle: walk right until strictly higher peak or boundary
            r_idx = t + 1
            while r_idx < L - 1 and h[r_idx] <= h[t]:
                r_idx += 1
            right_min = float(np.min(h[t : r_idx + 1]))
            prom = float(h[t] - max(left_min, right_min))
            if prom > 0.0:
                prom_sum += prom
    ppr = prom_sum / float(L)
    rel_ppr = ppr / max(mean_h, 1e-8)
    return ppr, rel_ppr


def compute_diveye_9_features(token_nll: Sequence[float]) -> Dict[str, float]:
    """9 raw DivEye (arXiv:2509.18880v3) surprisal-diversity statistics."""
    import numpy as np

    s = np.asarray(token_nll, dtype=np.float64)
    if len(s) < 3:
        return {f"diveye_{i}": 0.0 for i in range(1, 10)}
    mean = float(np.mean(s))
    std = float(np.std(s))
    centered = s - mean
    denom = max(std, 1e-8)
    skew = float(np.mean((centered / denom) ** 3))
    kurt = float(np.mean((centered / denom) ** 4) - 3.0)
    q25, q75 = np.percentile(s, [25.0, 75.0])
    iqr = float(q75 - q25)
    diffs = np.diff(s)
    diff_std = float(np.std(diffs))
    diff_abs_mean = float(np.mean(np.abs(diffs)))
    s0, s1 = s[:-1] - np.mean(s[:-1]), s[1:] - np.mean(s[1:])
    ac_denom = float(np.sqrt(np.sum(s0 * s0) * np.sum(s1 * s1)))
    lag1_ac = float(np.sum(s0 * s1) / ac_denom) if ac_denom > 1e-12 else 0.0
    p90_p10 = float(np.percentile(s, 90.0) - np.percentile(s, 10.0))
    return {
        "diveye_1": mean,
        "diveye_2": std,
        "diveye_3": skew,
        "diveye_4": kurt,
        "diveye_5": iqr,
        "diveye_6": diff_std,
        "diveye_7": diff_abs_mean,
        "diveye_8": lag1_ac,
        "diveye_9": p90_p10,
    }


def _pack_half_nullb(
    doc_id: str,
    salt: str,
    indices: Sequence[int],
    fert_map: Dict[int, int],
    target_sub: int,
    tol: int = 1,
) -> List[int]:
    ordered = sorted(
        indices,
        key=lambda i: hashlib.sha256(f"{doc_id}|{salt}|{i}".encode("utf-8")).hexdigest(),
    )
    chosen: List[int] = []
    cur = 0
    for idx in ordered:
        f = fert_map.get(idx, 1)
        if cur + f <= target_sub + tol:
            chosen.append(idx)
            cur += f
            if cur >= target_sub:
                break
    if abs(cur - target_sub) > tol:
        dp: Dict[int, List[int]] = {0: []}
        for idx in ordered[:48]:
            f = fert_map.get(idx, 1)
            nxt = {}
            for s, seq in dp.items():
                ns = s + f
                if ns <= target_sub + tol and ns not in dp and ns not in nxt:
                    nxt[ns] = seq + [idx]
            dp.update(nxt)
            if target_sub in dp:
                chosen = dp[target_sub]
                break
        else:
            best_s = min(dp.keys(), key=lambda s: (abs(s - target_sub), s))
            chosen = dp[best_s]
    return sorted(chosen)


def compute_binoculars_metrics(
    nll_base: Sequence[float],
    xent_inst_base: Sequence[float],
    eps: float = 1e-8,
) -> Tuple[float, float]:
    """Canonical Hans et al. (2024) Binoculars matching toposhear.baselines.compute_binoculars_from_logits.

    Observer = BASE (nll_base = -logp_base[target]), Performer = INSTRUCT (p_inst),
    xent = -(p_inst * logp_base).sum(-1),
    bino_ratio = mean(nll_base) / (max(mean(xent), 0.0) + eps),
    bino_score = -bino_ratio (higher = more AI).
    """
    import numpy as np

    mean_nll_base = float(np.mean(np.asarray(nll_base, dtype=np.float64)))
    mean_xent = float(np.mean(np.asarray(xent_inst_base, dtype=np.float64)))
    bino_ratio = float(mean_nll_base / (max(mean_xent, 0.0) + float(eps)))
    bino_score = float(-bino_ratio)
    return bino_ratio, bino_score


def load_fertility_tokenizers() -> Tuple[Any, Any]:
    """Load lightweight fast tokenizers (0 weights) for exact RoBERTa-large & ModernBERT-large fertility."""
    from transformers import AutoTokenizer

    os.environ.setdefault("HF_HUB_DISABLE_IMPLICIT_TOKEN", "1")
    os.environ.setdefault("HF_XET_HIGH_PERFORMANCE", "1")
    rob_tok = AutoTokenizer.from_pretrained(ROBERTA_LARGE_REPO, revision=ROBERTA_LARGE_REV, use_fast=True)
    mod_tok = AutoTokenizer.from_pretrained(MODERNBERT_LARGE_REPO, revision=MODERNBERT_LARGE_REV, use_fast=True)
    return rob_tok, mod_tok


def _word_fertility(word: str, tokenizer: Any, cache: Dict[str, int]) -> int:
    val = cache.get(word)
    if val is None:
        val = max(1, len(tokenizer.encode(" " + word, add_special_tokens=False)))
        cache[word] = val
    return val


def resolve_nullb_pool_and_fertility(
    text: str,
    word_spans: Sequence[Sequence[int]],
    pos_seq: str,
    u_c_idx: Sequence[int],
    i_c_idx_pre: Sequence[int],
    f_rob_pre: Sequence[int],
    rob_tok: Any,
    mod_tok: Any,
    rob_f_cache: Dict[str, int],
    mod_f_cache: Dict[str, int],
) -> Tuple[List[int], Dict[int, int]]:
    """Resolve exact I_C pool (f_rob<=4 & f_mod<=4) and per-word RoBERTa fertilities for Null-B.

    Never silently falls back to f_rob = [1] * n.
    """
    if i_c_idx_pre and f_rob_pre and len(f_rob_pre) >= len(word_spans):
        pool: List[int] = []
        fert_map: Dict[int, int] = {}
        for idx in i_c_idx_pre:
            w_i = int(idx)
            if 0 <= w_i < len(f_rob_pre):
                fr = int(f_rob_pre[w_i])
                if fr <= MAX_INTERVENTION_FERTILITY:
                    pool.append(w_i)
                    fert_map[w_i] = fr
        return pool, fert_map

    if rob_tok is None or mod_tok is None:
        raise RuntimeError(
            "Missing I_C_idx_json / f_rob_json in manifest and lightweight fertility tokenizers "
            "(roberta-large + modernbert-large) were not loaded; refusing unit-fertility fallback."
        )

    u_c_set = {int(x) for x in u_c_idx}
    if i_c_idx_pre:
        candidate_indices = [int(i) for i in i_c_idx_pre if 0 <= int(i) < len(word_spans)]
    else:
        candidate_indices = [
            w_i
            for w_i, p_ch in enumerate(pos_seq)
            if p_ch == "C" and w_i not in u_c_set and w_i < len(word_spans)
        ]

    pool_c: List[int] = []
    fert_map_out: Dict[int, int] = {}
    for w_i in candidate_indices:
        sp = word_spans[w_i]
        w_str = text[int(sp[0]) : int(sp[1])]
        fr = _word_fertility(w_str, rob_tok, rob_f_cache)
        fm = _word_fertility(w_str, mod_tok, mod_f_cache)
        if fr <= MAX_INTERVENTION_FERTILITY and fm <= MAX_INTERVENTION_FERTILITY:
            pool_c.append(w_i)
            fert_map_out[w_i] = fr
    return pool_c, fert_map_out


def build_adaptive_null_b(
    doc_id: str,
    i_c_idx: Sequence[int],
    word_surprisals: Sequence[float],
    f_rob: Any,
    *,
    b_sub: int = PRIMARY_B_SUB,
) -> Tuple[List[int], List[int], int]:
    """Within-POS surprisal split Null-B (100% crash-free adaptive m_B <= B_sub)."""
    pool = [int(i) for i in i_c_idx]
    if len(pool) < 2:
        return [], [], 0
    ranked = sorted(pool, key=lambda i: (float(word_surprisals[i]), int(i)), reverse=True)
    half = len(ranked) // 2
    hi_pool = ranked[:half]
    lo_pool = ranked[half : 2 * half]
    if isinstance(f_rob, dict):
        fert_map = {i: int(f_rob[i]) for i in pool}
    else:
        if len(f_rob) <= max(pool):
            raise ValueError("f_rob must cover every index in i_c_idx (refusing silent unit fallback)")
        fert_map = {i: int(f_rob[i]) for i in pool}
    cap_hi = sum(fert_map[i] for i in hi_pool)
    cap_lo = sum(fert_map[i] for i in lo_pool)
    m_b = int(min(int(b_sub), cap_hi, cap_lo))
    if m_b <= 0:
        return [], [], 0
    m_hi = _pack_half_nullb(doc_id, "NullB_hi", hi_pool, fert_map, target_sub=m_b, tol=1)
    m_lo = _pack_half_nullb(doc_id, "NullB_lo", lo_pool, fert_map, target_sub=m_b, tol=1)
    return m_hi, m_lo, m_b


def map_token_surprisals_to_words(
    token_nll: Sequence[float],
    offsets: Sequence[Tuple[int, int]],
    word_spans: Sequence[Tuple[int, int]],
) -> List[float]:
    """Aggregate token-level BASE NLLs onto precomputed word character spans (ZERO spaCy!)."""
    n_words = len(word_spans)
    word_sum = [0.0] * n_words
    word_cnt = [0] * n_words
    w_idx = 0
    # token_nll[k] corresponds to target token at index k+1 (offset[k+1])
    for k, nll in enumerate(token_nll):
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
            word_sum[j] += float(nll)
            word_cnt[j] += 1
            j += 1
    fallback_mean = float(sum(token_nll) / max(1, len(token_nll)))
    return [word_sum[i] / word_cnt[i] if word_cnt[i] > 0 else fallback_mean for i in range(n_words)]


# ---------------------------------------------------------------------------
# Stage 1.5a-c: Dual Qwen2.5-1.5B Surprisal + Baselines + Phase-3 + R6 Gate
# ---------------------------------------------------------------------------
def load_qwen1p5_pair(load_instruct: bool = True) -> Tuple[Any, Optional[Any], Any]:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from scripts.colab.common import native_bf16_supported

    os.environ.setdefault("HF_HUB_DISABLE_IMPLICIT_TOKEN", "1")
    os.environ.setdefault("HF_XET_HIGH_PERFORMANCE", "1")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if native_bf16_supported() else torch.float16
    if not torch.cuda.is_available():
        dtype = torch.float32

    tok = AutoTokenizer.from_pretrained(QWEN_BASE_REPO, revision=QWEN_BASE_REV, use_fast=True)
    tok.padding_side = "right"
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token

    base_model = AutoModelForCausalLM.from_pretrained(
        QWEN_BASE_REPO,
        revision=QWEN_BASE_REV,
        use_safetensors=True,
        torch_dtype=dtype,
    ).to(device)
    base_model.eval()

    inst_model = None
    if load_instruct:
        inst_model = AutoModelForCausalLM.from_pretrained(
            QWEN_INST_REPO,
            revision=QWEN_INST_REV,
            use_safetensors=True,
            torch_dtype=dtype,
        ).to(device)
        inst_model.eval()
    return base_model, inst_model, tok


def run_surprisal_shard(cfg: Dict[str, Any], started_at: float) -> Path:
    import numpy as np
    import pandas as pd
    import torch

    burst_id = cfg["burst_id"]
    shard_idx = cfg["shard_idx"]
    num_shards = cfg["num_shards"]
    stage_dir = cfg["repo_out"] / "results" / "stage1_5"
    shard_path = stage_dir / f"surprisal_shard_{shard_idx}.parquet"
    manifest_path = cfg["repo_out"] / "manifests" / f"{burst_id}.json"

    manifest_df, text_map, manifest_src_path = load_spine_and_manifest(cfg)
    shard_df = slice_shard(manifest_df, shard_idx, num_shards)

    if not (shard_path.exists() and not cfg["force"]):
        clean_hf_cache(min_free_gib=cfg["min_free_gib"], force=False)
        base_model, inst_model, tok = load_qwen1p5_pair(load_instruct=True)
        device = next(base_model.parameters()).device

        ckpt_path = stage_dir / f".ckpt_{burst_id}_shard{shard_idx}.parquet"
        done_ids: set[str] = set()
        records: List[Dict[str, Any]] = []
        if ckpt_path.exists() and not cfg["force"]:
            prev = pd.read_parquet(ckpt_path)
            records = prev.to_dict(orient="records")
            done_ids = set(prev["doc_id"].astype(str))

        pending = shard_df[~shard_df["doc_id"].astype(str).isin(done_ids)].reset_index(drop=True)
        bs = resolve_safe_batch_size(cfg["batch_size"], get_cuda_vram_gib(), mode="surprisal")
        tok.padding_side = "right"

        # Load lightweight fast tokenizers (0 weights) whenever exact I_C / f_rob are not pre-stored.
        has_precomputed_fert = (
            ("I_C_idx_json" in shard_df.columns or "I_C_idx" in shard_df.columns)
            and ("f_rob_json" in shard_df.columns or "f_rob" in shard_df.columns)
        )
        rob_tok: Any = None
        mod_tok: Any = None
        rob_f_cache: Dict[str, int] = {}
        mod_f_cache: Dict[str, int] = {}
        if not has_precomputed_fert:
            rob_tok, mod_tok = load_fertility_tokenizers()

        for start in range(0, len(pending), bs):
            batch_df = pending.iloc[start : start + bs]
            batch_texts = [text_map[str(d)] for d in batch_df["doc_id"].astype(str)]
            enc = tok(
                batch_texts,
                add_special_tokens=False,
                padding=True,
                truncation=True,
                max_length=1024,
                return_offsets_mapping=True,
                return_tensors="pt",
            )
            offsets_batch = enc.pop("offset_mapping").tolist()
            input_ids = enc["input_ids"].to(device)
            attn_mask = enc["attention_mask"].to(device)

            with torch.inference_mode():
                targets = input_ids[:, 1:]
                valid_mask = attn_mask[:, 1:].bool()

                # Stage 1: BASE model forward; free base_logits & p_base immediately to bound peak VRAM
                base_logits = base_model(input_ids=input_ids, attention_mask=attn_mask).logits[:, :-1, :].float()
                logp_base = torch.log_softmax(base_logits, dim=-1)
                del base_logits
                tok_logp_base = logp_base.gather(-1, targets.unsqueeze(-1)).squeeze(-1)
                p_base = torch.exp(logp_base)
                ent_base = -(p_base * logp_base).sum(dim=-1)
                del p_base

                # Stage 2: INSTRUCT model forward; free inst_logits immediately
                inst_logits = inst_model(input_ids=input_ids, attention_mask=attn_mask).logits[:, :-1, :].float()
                logp_inst = torch.log_softmax(inst_logits, dim=-1)
                del inst_logits
                tok_logp_inst = logp_inst.gather(-1, targets.unsqueeze(-1)).squeeze(-1)
                p_inst = torch.exp(logp_inst)
                ent_inst = -(p_inst * logp_inst).sum(dim=-1)

                # Stage 3: Cross-entropy H(p_inst, p_base) & analytical Fast-DetectGPT moments
                mu_score = (p_inst * logp_base).sum(dim=-1)
                xent_inst_base = -mu_score
                var_score = (p_inst * logp_base.square()).sum(dim=-1) - mu_score.square()

                # Stage 4: LAPD (arXiv:2604.16923v2); free logp_inst, logp_base, p_inst, diff_lp immediately
                tok_lapd = tok_logp_inst - tok_logp_base
                diff_lp = logp_inst - logp_base
                del logp_inst, logp_base
                mu_lapd = (p_inst * diff_lp).sum(dim=-1)
                diff_lp.sub_(mu_lapd.unsqueeze(-1))
                diff_lp.square_()
                var_lapd = (p_inst * diff_lp).sum(dim=-1).clamp_min(0.0)
                del p_inst, diff_lp

            for b_i, (_, row) in enumerate(batch_df.iterrows()):
                vm = valid_mask[b_i]
                n_tok = int(vm.sum().item())
                if n_tok < 2:
                    nll_base_np = np.zeros(2, dtype=np.float64)
                    nll_inst_np = np.zeros(2, dtype=np.float64)
                    ent_b_np = np.zeros(2, dtype=np.float64)
                    ent_i_np = np.zeros(2, dtype=np.float64)
                    xent_np = np.ones(2, dtype=np.float64)
                    fast_dgpt = 0.0
                    lapd_raw = 0.0
                    lapd_std = 0.0
                else:
                    lb = tok_logp_base[b_i, vm].cpu().numpy().astype(np.float64)
                    li = tok_logp_inst[b_i, vm].cpu().numpy().astype(np.float64)
                    nll_base_np = -lb
                    nll_inst_np = -li
                    ent_b_np = ent_base[b_i, vm].cpu().numpy().astype(np.float64)
                    ent_i_np = ent_inst[b_i, vm].cpu().numpy().astype(np.float64)
                    xent_np = xent_inst_base[b_i, vm].cpu().numpy().astype(np.float64)

                    mu_b = mu_score[b_i, vm].cpu().numpy().astype(np.float64)
                    var_b = np.clip(var_score[b_i, vm].cpu().numpy().astype(np.float64), 1e-8, None)
                    fast_dgpt = float((np.sum(lb - mu_b)) / math.sqrt(float(np.sum(var_b))))

                    dl = tok_lapd[b_i, vm].cpu().numpy().astype(np.float64)
                    ml = mu_lapd[b_i, vm].cpu().numpy().astype(np.float64)
                    vl = np.clip(var_lapd[b_i, vm].cpu().numpy().astype(np.float64), 1e-8, None)
                    lapd_raw = float(np.mean(dl))
                    lapd_std = float(np.sum(dl - ml) / math.sqrt(float(np.sum(vl))))

                mean_nll_base = float(np.mean(nll_base_np))
                mean_nll_inst = float(np.mean(nll_inst_np))
                doc_ppl = float(math.exp(min(mean_nll_base, 50.0)))
                bino_ratio, bino_score = compute_binoculars_metrics(nll_base_np, xent_np, eps=1e-8)
                ppr_base, relppr_base = compute_relppr(ent_b_np)
                ppr_inst, relppr_inst = compute_relppr(ent_i_np)
                relppr_ratio = float(relppr_inst / max(relppr_base, 1e-8))
                diveye_feats = compute_diveye_9_features(nll_base_np)

                # Word-level BASE surprisal & adaptive Null-B (exact f_rob<=4 & f_mod<=4, ZERO spaCy)
                def _parse_json_or_list(val: Any) -> List[Any]:
                    if val is None or (isinstance(val, float) and math.isnan(val)):
                        return []
                    if isinstance(val, str):
                        return json.loads(val) if val.strip() else []
                    return list(val)

                word_spans = _parse_json_or_list(row.get("token_spans_json", row.get("word_spans_json", row.get("word_spans"))))
                u_c_idx = [int(x) for x in _parse_json_or_list(row.get("U_C_idx_json", row.get("U_C_idx")))]
                m_c_idx = [int(x) for x in _parse_json_or_list(row.get("M_C_idx_json", row.get("M_C_idx")))]
                m_f_idx = [int(x) for x in _parse_json_or_list(row.get("M_F_idx_json", row.get("M_F_idx")))]
                i_c_pre = [int(x) for x in _parse_json_or_list(row.get("I_C_idx_json", row.get("I_C_idx")))]
                f_rob_pre = [int(x) for x in _parse_json_or_list(row.get("f_rob_json", row.get("f_rob")))]

                if (not i_c_pre or not f_rob_pre) and (rob_tok is None or mod_tok is None):
                    rob_tok, mod_tok = load_fertility_tokenizers()

                i_c_idx, fert_map = resolve_nullb_pool_and_fertility(
                    text=batch_texts[b_i],
                    word_spans=word_spans,
                    pos_seq=str(row.get("pos_seq", "")),
                    u_c_idx=u_c_idx,
                    i_c_idx_pre=i_c_pre,
                    f_rob_pre=f_rob_pre,
                    rob_tok=rob_tok,
                    mod_tok=mod_tok,
                    rob_f_cache=rob_f_cache,
                    mod_f_cache=mod_f_cache,
                )

                word_surps = map_token_surprisals_to_words(nll_base_np, offsets_batch[b_i], word_spans)
                masked_idx = [int(i) for i in (m_c_idx + m_f_idx) if int(i) < len(word_surps)]
                masked_surprisal = float(np.mean([word_surps[i] for i in masked_idx])) if masked_idx else mean_nll_base
                m_c_hi, m_c_lo, null_b_m = build_adaptive_null_b(
                    str(row["doc_id"]), i_c_idx, word_surps, fert_map, b_sub=PRIMARY_B_SUB
                )

                rec = {
                    "doc_id": str(row["doc_id"]),
                    "mean_nll_base": mean_nll_base,
                    "mean_nll_inst": mean_nll_inst,
                    "likelihood_score": -mean_nll_base,
                    "doc_ppl": doc_ppl,
                    "masked_surprisal": masked_surprisal,
                    "binoculars_ratio_qwen1p5": bino_ratio,
                    "binoculars_qwen1p5": bino_score,
                    "binoculars_score": bino_score,
                    "fast_detectgpt_qwen1p5": fast_dgpt,
                    "lapd_raw_qwen1p5": lapd_raw,
                    "lapd_std_qwen1p5": lapd_std,
                    "ppr_base_qwen1p5": ppr_base,
                    "relppr_base_qwen1p5": relppr_base,
                    "relppr_inst_qwen1p5": relppr_inst,
                    "relppr_ratio_qwen1p5": relppr_ratio,
                    "M_C_hi_idx_json": json.dumps(m_c_hi, separators=(",", ":")),
                    "M_C_lo_idx_json": json.dumps(m_c_lo, separators=(",", ":")),
                    "null_b_m": int(null_b_m),
                    **diveye_feats,
                }
                records.append(rec)

            if (start // bs) % 25 == 0 and records:
                atomic_write_parquet(pd.DataFrame(records), ckpt_path, repo_safe=True)

        shard_out_df = pd.DataFrame(records).drop_duplicates(subset=["doc_id"], keep="last").reset_index(drop=True)
        atomic_write_parquet(shard_out_df, shard_path, repo_safe=True, compression="zstd")
        if ckpt_path.exists():
            ckpt_path.unlink(missing_ok=True)
        unload_cuda_objects(base_model, inst_model, tok)
        clean_hf_cache(min_free_gib=cfg["min_free_gib"], force=False)

    # Check if all 3 shards exist (always triggered on B1.5c or final shard)
    expected_shards = [stage_dir / f"surprisal_shard_{i}.parquet" for i in range(num_shards)]
    artifacts: List[Tuple[str, Path, str]] = [("surprisal_shard", shard_path, "repo")]
    merge_meta: Dict[str, Any] = {"merged": False}

    if all(p.exists() for p in expected_shards):
        merged_artifacts, merge_meta = finalize_phase3_diveye_and_r6(
            cfg, manifest_df, manifest_src_path, expected_shards, stage_dir
        )
        artifacts.extend(merged_artifacts)

    return write_burst_manifest(
        cfg["repo_out"],
        burst_id,
        started_at,
        metadata={
            "shard_idx": shard_idx,
            "num_shards": num_shards,
            "shard_rows": len(shard_df),
            "models": {
                "base": {"repo_id": QWEN_BASE_REPO, "revision": QWEN_BASE_REV},
                "instruct": {"repo_id": QWEN_INST_REPO, "revision": QWEN_INST_REV},
            },
            **merge_meta,
        },
        artifacts=artifacts,
    )


def select_r6_human_cohorts(joined: Any) -> Tuple[Any, Any]:
    """Select unedited human cohorts for Risk R6 calibration (calib) and AUROC evaluation (eval)."""
    import pandas as pd

    is_human = joined["is_ai"].fillna(0).astype(int) == 0
    is_unedited = (
        joined["is_ai_edited"].fillna(0).astype(int) == 0
        if "is_ai_edited" in joined.columns
        else pd.Series(True, index=joined.index)
    )
    split_s = joined["split"].astype(str)
    calib_h = joined[(split_s == "calib") & is_human & is_unedited]
    eval_h = joined[split_s.isin(["eval_raid", "eval_ood", "eval_slice3"]) & is_human & is_unedited]
    return calib_h, eval_h


def _auroc_binary(y_true: Sequence[int], y_score: Sequence[float]) -> float:
    import numpy as np

    y = np.asarray(y_true, dtype=np.int64)
    s = np.asarray(y_score, dtype=np.float64)
    pos = s[y == 1]
    neg = s[y == 0]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    # Mann-Whitney U via average ranks
    order = np.argsort(s)
    ranks = np.empty_like(order, dtype=np.float64)
    sorted_s = s[order]
    n = len(s)
    i = 0
    while i < n:
        j = i
        while j + 1 < n and sorted_s[j + 1] == sorted_s[i]:
            j += 1
        avg_r = 0.5 * (i + j) + 1.0
        ranks[order[i : j + 1]] = avg_r
        i = j + 1
    sum_pos = float(np.sum(ranks[y == 1]))
    n_pos, n_neg = len(pos), len(neg)
    return float((sum_pos - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def finalize_phase3_diveye_and_r6(
    cfg: Dict[str, Any],
    manifest_df: Any,
    manifest_src_path: Path,
    shard_paths: Sequence[Path],
    stage_dir: Path,
) -> Tuple[List[Tuple[str, Path, str]], Dict[str, Any]]:
    """Merge B1.5a-c shards, write Phase-3 spine_manifest, fit DivEye-XGB on dev_fit, check Risk R6."""
    import numpy as np
    import pandas as pd

    scores_df = pd.concat([pd.read_parquet(p) for p in shard_paths], ignore_index=True)
    scores_df = scores_df.drop_duplicates(subset=["doc_id"], keep="last").sort_values("doc_id").reset_index(drop=True)

    # Fit DivEye-XGB strictly on split == "dev_fit" (9 raw DivEye features)
    diveye_cols = [f"diveye_{i}" for i in range(1, 10)]
    meta_cols = [
        c
        for c in (
            "doc_id",
            "split",
            "is_ai",
            "is_ai_edited",
            "source",
            "attack",
            "attack_type",
            "model",
            "model_family",
            "component_id",
            "bge_cosine",
        )
        if c in manifest_df.columns
    ]
    joined = manifest_df[meta_cols].merge(scores_df, on="doc_id", how="inner")

    dev_fit = joined[joined["split"].astype(str) == "dev_fit"]
    X_train = dev_fit[diveye_cols].fillna(0.0).to_numpy(dtype=np.float64)
    y_train = dev_fit["is_ai"].astype(int).to_numpy()
    X_all = joined[diveye_cols].fillna(0.0).to_numpy(dtype=np.float64)

    clf_name = "HistGradientBoostingClassifier"
    try:
        from xgboost import XGBClassifier

        clf = XGBClassifier(
            n_estimators=200,
            max_depth=4,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_lambda=1.0,
            random_state=cfg["seed"],
            eval_metric="logloss",
        )
        clf_name = "XGBClassifier"
    except ImportError:
        from sklearn.ensemble import HistGradientBoostingClassifier

        clf = HistGradientBoostingClassifier(
            max_iter=200, max_depth=4, learning_rate=0.05, l2_regularization=1.0, random_state=cfg["seed"]
        )

    if len(np.unique(y_train)) >= 2:
        clf.fit(X_train, y_train)
        probs = clf.predict_proba(X_all)[:, 1]
    else:
        probs = np.full(len(X_all), 0.5, dtype=np.float64)

    scores_df = scores_df.merge(
        pd.DataFrame({"doc_id": joined["doc_id"], "diveye_xgb_prob": probs}),
        on="doc_id",
        how="left",
    )

    # Populate Phase-3 spine_manifest.parquet with NullB_idx_json, null_b_m, doc_ppl, masked_surprisal
    nullb_cols = scores_df[["doc_id", "M_C_hi_idx_json", "M_C_lo_idx_json", "null_b_m", "doc_ppl", "masked_surprisal"]].copy()
    nullb_cols["NullB_idx_json"] = [
        json.dumps(
            {"M_C_hi": json.loads(hi), "M_C_lo": json.loads(lo), "m_B": int(mb)},
            separators=(",", ":"),
        )
        for hi, lo, mb in zip(nullb_cols["M_C_hi_idx_json"], nullb_cols["M_C_lo_idx_json"], nullb_cols["null_b_m"])
    ]
    drop_old = [
        c
        for c in ("M_C_hi_idx_json", "M_C_lo_idx_json", "M_C_hi_idx", "M_C_lo_idx", "null_b_m", "NullB_idx_json", "NullB_idx", "doc_ppl", "masked_surprisal")
        if c in manifest_df.columns
    ]
    phase3_manifest = manifest_df.drop(columns=drop_old).merge(nullb_cols, on="doc_id", how="left")
    phase3_path = cfg["repo_out"] / "data" / "spine_manifest.parquet"
    atomic_write_parquet(phase3_manifest, phase3_path, repo_safe=True, compression="zstd")

    merged_scores_path = stage_dir / "qwen25_1p5b_scores.parquet"
    atomic_write_parquet(scores_df, merged_scores_path, repo_safe=True, compression="zstd")

    # Risk R6 EASE Efficacy Gate:
    # Calibrate 1% native FPR threshold on calib native human components, then compare
    # clean Qwen3-8B / OLMo-3-7B vs EASE Qwen3-8B / OLMo-3-7B on Fast-DetectGPT & Likelihood.
    calib_h, eval_h = select_r6_human_cohorts(joined)
    model_col = "model" if "model" in joined.columns else "model_family"
    attack_col = "attack" if "attack" in joined.columns else "attack_type"
    clean_q_o = joined[
        joined[model_col].astype(str).isin(["qwen3-8b", "olmo3-7b"])
        & (joined[attack_col].astype(str).isin(["clean", "none"]))
    ]
    ease_q_o = joined[
        joined[model_col].astype(str).isin(["qwen3-8b", "olmo3-7b"])
        & (joined[attack_col].astype(str) == "ease")
    ]

    r6_metrics: Dict[str, Any] = {}
    tpr_drops: List[float] = []
    auroc_drops: List[float] = []
    for metric_col in ("fast_detectgpt_qwen1p5", "likelihood_score"):
        if len(calib_h) > 0 and len(clean_q_o) > 0 and len(ease_q_o) > 0:
            # 99th percentile on native calib human docs
            tau_1 = float(np.quantile(calib_h[metric_col].to_numpy(dtype=np.float64), 0.99))
            tpr_clean = float((clean_q_o[metric_col].to_numpy(dtype=np.float64) >= tau_1).mean())
            tpr_ease = float((ease_q_o[metric_col].to_numpy(dtype=np.float64) >= tau_1).mean())
            tpr_drop = tpr_clean - tpr_ease
            auroc_clean = _auroc_binary(
                [0] * len(eval_h) + [1] * len(clean_q_o),
                list(eval_h[metric_col]) + list(clean_q_o[metric_col]),
            )
            auroc_ease = _auroc_binary(
                [0] * len(eval_h) + [1] * len(ease_q_o),
                list(eval_h[metric_col]) + list(ease_q_o[metric_col]),
            )
            auroc_drop = auroc_clean - auroc_ease
            tpr_drops.append(tpr_drop)
            auroc_drops.append(auroc_drop)
            r6_metrics[metric_col] = {
                "tau_1pct": round(tau_1, 6),
                "tpr1_clean": round(tpr_clean, 4),
                "tpr1_ease": round(tpr_ease, 4),
                "tpr1_drop": round(tpr_drop, 4),
                "auroc_clean": round(auroc_clean, 4),
                "auroc_ease": round(auroc_ease, 4),
                "auroc_drop": round(auroc_drop, 4),
            }

    mean_tpr_drop = float(np.mean(tpr_drops)) if tpr_drops else 0.0
    mean_auroc_drop = float(np.mean(auroc_drops)) if auroc_drops else 0.0
    rewrite_bge = joined["bge_cosine"].dropna() if "bge_cosine" in joined.columns else pd.Series(dtype=float)
    min_bge = float(rewrite_bge.min()) if len(rewrite_bge) else 1.0
    r6_passed = bool((mean_tpr_drop >= 0.15 or mean_auroc_drop >= 0.10) and min_bge >= 0.80)

    r6_report = {
        "r6_gate_passed": r6_passed,
        "criteria": {
            "mean_tpr1_drop_min": 0.15,
            "mean_auroc_drop_min": 0.10,
            "min_bge_cosine": 0.80,
        },
        "mean_tpr1_drop": round(mean_tpr_drop, 4),
        "mean_auroc_drop": round(mean_auroc_drop, 4),
        "observed_min_bge_cosine": round(min_bge, 4),
        "n_clean_qwen_olmo": int(len(clean_q_o)),
        "n_ease_qwen_olmo": int(len(ease_q_o)),
        "metrics": r6_metrics,
        "diveye_estimator": clf_name,
        "diveye_train_rows": int(len(dev_fit)),
        "null_b_full_budget_rate": round(float((scores_df["null_b_m"] == 10).mean()), 4),
    }
    r6_path = stage_dir / "r6_ease_gate.json"
    atomic_write_json(r6_report, r6_path)

    return (
        [
            ("qwen25_1p5b_scores", merged_scores_path, "repo"),
            ("phase3_spine_manifest", phase3_path, "repo"),
            ("r6_ease_gate", r6_path, "repo"),
        ],
        {
            "merged": True,
            "total_merged_rows": len(scores_df),
            "diveye_estimator": clf_name,
            "r6_gate_passed": r6_passed,
            "r6_mean_tpr1_drop": round(mean_tpr_drop, 4),
            "r6_mean_auroc_drop": round(mean_auroc_drop, 4),
        },
    )


# ---------------------------------------------------------------------------
# Stage 1.5d: BASE Qwen2.5-1.5B CPD (k=1) via Length-1 [w_{t-1}] Sparse Gather
# ---------------------------------------------------------------------------
def compute_base_cpd_k1_sparse(
    model: Any,
    tokenizer: Any,
    doc_ids: Sequence[str],
    texts: Sequence[str],
    *,
    cpd_batch_size: int = 256,
    full_batch_size: int = 4,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Exact CPD (k=1) per arXiv:2611.32778v1:

    1. Tokenize with add_special_tokens=False.
    2. Collect unique observed bigrams (w_{t-1}, w_t) for targets t=1..T-1 (1-indexed 2..T).
    3. Forward BASE LM on length-1 batches [[u]] with explicit position_ids=0 and
       assert input_ids.shape[1] == 1; gather ONLY observed successor log-probs (< 1 GB RAM).
    4. Compare full-context log p(w_t | w_{<t}) against k=1 log p(w_t | w_{t-1}).
    """
    import numpy as np
    import torch

    device = next(model.parameters()).device
    full_batch_size = resolve_safe_batch_size(full_batch_size, get_cuda_vram_gib(), mode="cpd")

    # Step 1: tokenize without special tokens & index unique bigrams u -> set(v)
    encoded_docs: List[List[int]] = []
    succ_by_prev: Dict[int, set[int]] = defaultdict(set)
    for txt in texts:
        ids = tokenizer.encode(txt, add_special_tokens=False, truncation=True, max_length=1024)
        encoded_docs.append(ids)
        for t in range(1, len(ids)):
            succ_by_prev[int(ids[t - 1])].add(int(ids[t]))

    unique_prev = sorted(succ_by_prev.keys())
    bigram_logp: Dict[Tuple[int, int], float] = {}

    # Step 2: length-1 batched forward pass with explicit position_id=0 and shape assertion
    for start in range(0, len(unique_prev), cpd_batch_size):
        u_chunk = unique_prev[start : start + cpd_batch_size]
        input_ids = torch.tensor([[u] for u in u_chunk], dtype=torch.long, device=device)
        assert input_ids.shape[1] == 1, f"CPD(k=1) invariant violated: shape={tuple(input_ids.shape)}"
        position_ids = torch.zeros_like(input_ids)
        with torch.inference_mode():
            logits = model(input_ids=input_ids, position_ids=position_ids).logits[:, 0, :].float()
            log_probs = torch.log_softmax(logits, dim=-1)
            del logits
        for row_i, u in enumerate(u_chunk):
            vs = sorted(succ_by_prev[u])
            v_idx = torch.tensor(vs, dtype=torch.long, device=device)
            gathered = log_probs[row_i].index_select(0, v_idx).cpu().tolist()
            for v, lp in zip(vs, gathered):
                bigram_logp[(u, v)] = float(lp)
        del log_probs

    # Step 3: full-context BASE log-probs for exact paired difference delta_t = lp_full - lp_k1
    records: List[Dict[str, Any]] = []
    for start in range(0, len(doc_ids), full_batch_size):
        chunk_ids = encoded_docs[start : start + full_batch_size]
        chunk_doc_ids = doc_ids[start : start + full_batch_size]
        max_len = max((len(x) for x in chunk_ids), default=2)
        pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0
        padded = torch.full((len(chunk_ids), max(2, max_len)), pad_id, dtype=torch.long, device=device)
        mask = torch.zeros_like(padded)
        for b_i, seq in enumerate(chunk_ids):
            if seq:
                padded[b_i, : len(seq)] = torch.tensor(seq, dtype=torch.long, device=device)
                mask[b_i, : len(seq)] = 1

        with torch.inference_mode():
            logits = model(input_ids=padded, attention_mask=mask).logits[:, :-1, :].float()
            log_probs = torch.log_softmax(logits, dim=-1)
            del logits
            targets = padded[:, 1:]
            tok_lp = log_probs.gather(-1, targets.unsqueeze(-1)).squeeze(-1).cpu().numpy()
            del log_probs

        for b_i, (did, seq) in enumerate(zip(chunk_doc_ids, chunk_ids)):
            if len(seq) < 2:
                records.append(
                    {
                        "doc_id": str(did),
                        "cpd_k1_base": 0.0,
                        "cpd_k1_mean_logp_k1": 0.0,
                        "cpd_k1_mean_logp_full": 0.0,
                        "cpd_k1_std_delta": 0.0,
                        "cpd_k1_n_bigrams": 0,
                    }
                )
                continue
            n_t = len(seq) - 1
            lp_full = tok_lp[b_i, :n_t].astype(np.float64)
            lp_k1 = np.array([bigram_logp[(int(seq[t - 1]), int(seq[t]))] for t in range(1, len(seq))], dtype=np.float64)
            delta = lp_full - lp_k1
            records.append(
                {
                    "doc_id": str(did),
                    "cpd_k1_base": float(np.mean(delta)),
                    "cpd_k1_mean_logp_k1": float(np.mean(lp_k1)),
                    "cpd_k1_mean_logp_full": float(np.mean(lp_full)),
                    "cpd_k1_std_delta": float(np.std(delta)),
                    "cpd_k1_n_bigrams": int(n_t),
                }
            )

    stats = {
        "unique_prev_tokens": len(unique_prev),
        "unique_observed_bigrams": len(bigram_logp),
        "add_special_tokens": False,
        "position_id": 0,
        "input_seq_len_asserted": 1,
    }
    return records, stats


def run_b1_5d_cpd(cfg: Dict[str, Any], started_at: float) -> Path:
    import pandas as pd

    burst_id = "B1.5d"
    stage_dir = cfg["repo_out"] / "results" / "stage1_5"
    out_path = stage_dir / "qwen25_1p5b_cpd_k1.parquet"
    manifest_path = cfg["repo_out"] / "manifests" / f"{burst_id}.json"

    if out_path.exists() and manifest_path.exists() and not cfg["force"]:
        print(f"[{burst_id}] Already completed ({out_path}); skipping.")
        return manifest_path

    manifest_df, text_map, _ = load_spine_and_manifest(cfg)
    shard_df = slice_shard(manifest_df, cfg["shard_idx"], cfg["num_shards"])
    doc_ids = shard_df["doc_id"].astype(str).tolist()
    texts = [text_map[d] for d in doc_ids]

    clean_hf_cache(min_free_gib=cfg["min_free_gib"], force=False)
    base_model, _, tok = load_qwen1p5_pair(load_instruct=False)
    records, cpd_stats = compute_base_cpd_k1_sparse(
        base_model,
        tok,
        doc_ids,
        texts,
        cpd_batch_size=cfg["cpd_batch_size"],
        full_batch_size=cfg["cpd_full_batch_size"],
    )
    unload_cuda_objects(base_model, tok)
    cache_stats = clean_hf_cache(min_free_gib=cfg["min_free_gib"], force=False)

    cpd_df = pd.DataFrame(records).sort_values("doc_id").reset_index(drop=True)
    atomic_write_parquet(cpd_df, out_path, repo_safe=True, compression="zstd")

    artifacts: List[Tuple[str, Path, str]] = [("qwen25_1p5b_cpd_k1", out_path, "repo")]
    # Merge into qwen25_1p5b_scores.parquet if already present
    merged_scores_path = stage_dir / "qwen25_1p5b_scores.parquet"
    if merged_scores_path.exists() and cfg["num_shards"] == 1:
        scores_df = pd.read_parquet(merged_scores_path)
        drop_cols = [c for c in cpd_df.columns if c != "doc_id" and c in scores_df.columns]
        scores_df = scores_df.drop(columns=drop_cols).merge(cpd_df, on="doc_id", how="left")
        atomic_write_parquet(scores_df, merged_scores_path, repo_safe=True, compression="zstd")
        artifacts.append(("qwen25_1p5b_scores_with_cpd", merged_scores_path, "repo"))

    return write_burst_manifest(
        cfg["repo_out"],
        burst_id,
        started_at,
        metadata={
            "model_repo_id": QWEN_BASE_REPO,
            "model_revision": QWEN_BASE_REV,
            "rows": len(cpd_df),
            "cpd_k1_stats": cpd_stats,
            "cache_cleanup": cache_stats,
        },
        artifacts=artifacts,
    )


def main(argv: Optional[Sequence[str]] = None) -> int:
    started_at = time.time()
    cfg = parse_runtime_config(argv)
    if cfg["burst_id"] in ("B1.5a", "B1.5b", "B1.5c"):
        manifest = run_surprisal_shard(cfg, started_at)
    elif cfg["burst_id"] == "B1.5d":
        manifest = run_b1_5d_cpd(cfg, started_at)
    else:
        raise ValueError(f"Unhandled burst_id={cfg['burst_id']}")
    print(f"[{cfg['burst_id']}] Completed -> {manifest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
