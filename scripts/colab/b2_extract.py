#!/usr/bin/env python3
"""Stage 2 Colab Burst Runner (B2.1-B2.10) for TOPOSHEAR.

ZERO spaCy installs! Uses pinned layer tuples from
``toposhear.config.ENCODER_LAYER_TUPLES``:
  - modernbert-large: (10, 20, 26)
  - modernbert-base:  (8, 15, 20)
  - roberta-large:    (8, 17, 22)
  - deberta-v3-large: (8, 17, 22)
  - roberta-base:     (4, 8, 11)

Bursts:
  - B2.1-B2.3: answerdotai/ModernBERT-large (use_safetensors=True,
      reference_compile=False, bf16+sdpa) dual [MASK] + token-ID iterative
      left-to-right Gibbs MLM-Infill (3 shards of ~2,534 docs).
  - B2.4: answerdotai/ModernBERT-base (use_safetensors=True,
      reference_compile=False, bf16+sdpa) [MASK] (all 7,600 docs).
  - B2.5-B2.7: FacebookAI/roberta-large (use_safetensors=True, bf16+sdpa,
      max_length=512) dual [MASK] + token-ID iterative Gibbs MLM-Infill (3 shards).
  - B2.8-B2.9: microsoft/deberta-v3-large (torch>=2.6, use_safetensors=False,
      attn_implementation="eager", strictly bf16 on L4/A100 or fp32 on T4 —
      NEVER fp16!) [MASK] (2 shards of 3,800 docs).
  - B2.10: Ablations on stratified 1,600-doc subset: roberta-base (4,8,11),
      unclipped 1024-subword ModernBERT-large, Single-Subword-Only sub-cohort
      (m=10 / m=8 fallback + per-stratum coverage %), strictly disjoint
      |C|,|F|>=31 & ov_C=ov_F=0 subset, |U|=48 (n_0=24),
      B_sub in {6, 10, 14}, and propensity-matched Null-B.

Logs per-encoder m_sub_encoder(M_C) and m_sub_encoder(M_F) in manifest.json
(token-ID), Metric-Shear-Only, Study-4 POS-Centroid CPI-E, 18-dim Null-B
log-ratios, and all 48 (45) TOPOSHEAR features. Zero raw text ever enters
OUT_DIR / "repo".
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
import time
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

from toposhear.config import CANONICAL_DEPTH_KEYS
from toposhear.tda import landscape_l2_diff

# ---------------------------------------------------------------------------
# Pinned Layer Tuples (import from toposhear.config with exact default)
# ---------------------------------------------------------------------------
_DEFAULT_ENCODER_LAYER_TUPLES: Dict[str, Tuple[int, int, int]] = {
    "modernbert-large": (10, 20, 26),
    "modernbert-base": (8, 15, 20),
    "roberta-large": (8, 17, 22),
    "deberta-v3-large": (8, 17, 22),
    "roberta-base": (4, 8, 11),
}
try:
    from toposhear.config import ENCODER_LAYER_TUPLES as _PKG_LAYER_TUPLES

    ENCODER_LAYER_TUPLES: Dict[str, Tuple[int, int, int]] = {
        **_DEFAULT_ENCODER_LAYER_TUPLES,
        **{k: tuple(int(x) for x in v) for k, v in dict(_PKG_LAYER_TUPLES).items()},
    }
except Exception:
    ENCODER_LAYER_TUPLES = dict(_DEFAULT_ENCODER_LAYER_TUPLES)

ENCODER_SPECS: Dict[str, Dict[str, Any]] = {
    "modernbert-large": {
        "repo_id": "answerdotai/ModernBERT-large",
        "revision": "45bb4654a4d5",
        "use_safetensors": True,
        "reference_compile": False,
        "attn_implementation": "sdpa",
        "max_length": 512,
        "supports_mlm_infill": True,
        "never_fp16": False,
    },
    "modernbert-base": {
        "repo_id": "answerdotai/ModernBERT-base",
        "revision": "8949b909ec90",
        "use_safetensors": True,
        "reference_compile": False,
        "attn_implementation": "sdpa",
        "max_length": 512,
        "supports_mlm_infill": False,
        "never_fp16": False,
    },
    "roberta-large": {
        "repo_id": "FacebookAI/roberta-large",
        "revision": "722cf37b1afa",
        "use_safetensors": True,
        "reference_compile": None,
        "attn_implementation": "sdpa",
        "max_length": 512,
        "supports_mlm_infill": True,
        "never_fp16": False,
    },
    "deberta-v3-large": {
        "repo_id": "microsoft/deberta-v3-large",
        "revision": "64a8c8eab3e3",
        "use_safetensors": False,
        "reference_compile": None,
        "attn_implementation": "eager",
        "max_length": 512,
        "supports_mlm_infill": False,
        "never_fp16": True,
        "min_torch": (2, 6, 0),
    },
    "roberta-base": {
        "repo_id": "FacebookAI/roberta-base",
        "revision": "e2da8e2f811d",
        "use_safetensors": True,
        "reference_compile": None,
        "attn_implementation": "sdpa",
        "max_length": 512,
        "supports_mlm_infill": False,
        "never_fp16": False,
    },
}

VALID_BURST_IDS = (
    "B2.1",
    "B2.2",
    "B2.3",
    "B2.4",
    "B2.5",
    "B2.6",
    "B2.7",
    "B2.8",
    "B2.9",
    "B2.10",
)

BURST_ROUTING: Dict[str, Tuple[str, bool, int, int]] = {
    # burst_id: (encoder_key, run_gibbs_infill, default_shard_idx, default_num_shards)
    "B2.1": ("modernbert-large", True, 0, 3),
    "B2.2": ("modernbert-large", True, 1, 3),
    "B2.3": ("modernbert-large", True, 2, 3),
    "B2.4": ("modernbert-base", False, 0, 1),
    "B2.5": ("roberta-large", True, 0, 3),
    "B2.6": ("roberta-large", True, 1, 3),
    "B2.7": ("roberta-large", True, 2, 3),
    "B2.8": ("deberta-v3-large", False, 0, 2),
    "B2.9": ("deberta-v3-large", False, 1, 2),
    "B2.10": ("ablation", False, 0, 1),
}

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

TAU0_NTS = 0.02
TAU0_SRTD = 0.05
TAU0_LAM = 0.05
EPS_NORM = 1e-12


# ---------------------------------------------------------------------------
# Dual-Mode Config, Privacy Guard, Atomic IO, Cache & GPU Hygiene
# ---------------------------------------------------------------------------
def _load_json_if_exists(path: Path) -> Dict[str, Any]:
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return {}


def parse_runtime_config(argv: Optional[Sequence[str]] = None) -> Dict[str, Any]:
    parser = argparse.ArgumentParser(description="TOPOSHEAR Stage-2 Multi-Encoder Extraction (B2.1-B2.10)")
    parser.add_argument("--burst-id", type=str, default=None, choices=VALID_BURST_IDS)
    parser.add_argument("--repo-dir", type=str, default=None)
    parser.add_argument("--data-dir", type=str, default=None)
    parser.add_argument("--out-dir", type=str, default=None)
    parser.add_argument("--shard-idx", type=int, default=None)
    parser.add_argument("--num-shards", type=int, default=None)
    parser.add_argument("--config", type=str, default=None)
    parser.add_argument("--seed", type=int, default=20261206)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--ablation-n", type=int, default=1600)
    parser.add_argument("--drop-h1", action="store_true", help="Drop 3 delta_rho_lam1 cols if Stage-0 H1 sub-gate failed")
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
    burst_id = str(_resolve(args.burst_id, "TOPOSHEAR_BURST_ID", "burst_id", "B2.1"))
    if burst_id not in VALID_BURST_IDS:
        raise ValueError(f"Unsupported burst_id={burst_id!r}; expected {VALID_BURST_IDS}")

    _, _, def_idx, def_num = BURST_ROUTING[burst_id]
    shard_idx = int(_resolve(args.shard_idx, "TOPOSHEAR_SHARD_IDX", "shard_idx", def_idx))
    num_shards = int(_resolve(args.num_shards, "TOPOSHEAR_NUM_SHARDS", "num_shards", def_num))
    if not (0 <= shard_idx < num_shards):
        raise ValueError(f"Invalid shard bounds: shard_idx={shard_idx}, num_shards={num_shards}")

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
        "batch_size": max(1, int(args.batch_size)),
        "ablation_n": int(args.ablation_n),
        "drop_h1": bool(args.drop_h1),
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
        "stage": "stage2_extract",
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


# ---------------------------------------------------------------------------
# Exact v3 Math Core: Kahan Geodesic, NTS-M, SRTD-lite Alg. 4, Landscapes, eta
# ---------------------------------------------------------------------------
def kahan_geodesic_cloud(H: np.ndarray) -> Tuple[np.ndarray, int]:
    """Float64 cloud-local centering + exact Kahan geodesic metric D in [0, 1]."""
    X = np.asarray(H, dtype=np.float64)
    mu = np.mean(X, axis=0, keepdims=True)
    V = X - mu
    norms = np.linalg.norm(V, axis=1, keepdims=True)
    degen_mask = (norms[:, 0] < EPS_NORM)
    n_degen = int(np.sum(degen_mask))
    safe_norms = np.maximum(norms, EPS_NORM)
    U = V / safe_norms
    if n_degen > 0:
        U[degen_mask] = 0.0

    diff = U[:, None, :] - U[None, :, :]
    summ = U[:, None, :] + U[None, :, :]
    d_minus = np.linalg.norm(diff, axis=-1)
    d_plus = np.linalg.norm(summ, axis=-1)
    D = (2.0 / math.pi) * np.arctan2(d_minus, d_plus)
    np.fill_diagonal(D, 0.0)
    return D, n_degen


class _UnionFind:
    def __init__(self, n: int) -> None:
        self.parent = list(range(n))
        self.rank = [0] * n

    def copy(self) -> "_UnionFind":
        c = _UnionFind.__new__(_UnionFind)
        c.parent = self.parent.copy()
        c.rank = self.rank.copy()
        return c

    def find(self, x: int) -> int:
        p = self.parent
        while p[x] != x:
            p[x] = p[p[x]]
            x = p[x]
        return x

    def connected(self, a: int, b: int) -> bool:
        return self.find(a) == self.find(b)

    def union(self, a: int, b: int) -> bool:
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return False
        if self.rank[ra] < self.rank[rb]:
            ra, rb = rb, ra
        self.parent[rb] = ra
        if self.rank[ra] == self.rank[rb]:
            self.rank[ra] += 1
        return True


def kruskal_mst(D: np.ndarray) -> List[Tuple[float, int, int]]:
    """Deterministic Kruskal MST with exact (weight, i, j) tie-breaking."""
    n = D.shape[0]
    edges: List[Tuple[float, int, int]] = []
    for i in range(n):
        for j in range(i + 1, n):
            edges.append((float(D[i, j]), i, j))
    edges.sort(key=lambda e: (e[0], e[1], e[2]))
    uf = _UnionFind(n)
    mst: List[Tuple[float, int, int]] = []
    for w, i, j in edges:
        if uf.union(i, j):
            mst.append((w, i, j))
            if len(mst) == n - 1:
                break
    return mst


def _minimax_matrix_from_mst(n: int, mst: Sequence[Tuple[float, int, int]]) -> np.ndarray:
    """Compute exact 0D merge times m_D(u, v) = max edge weight on unique MST path."""
    adj: List[List[Tuple[int, float]]] = [[] for _ in range(n)]
    for w, i, j in mst:
        adj[i].append((j, w))
        adj[j].append((i, w))
    M = np.zeros((n, n), dtype=np.float64)
    for src in range(n):
        stack: List[Tuple[int, int, float]] = [(src, -1, 0.0)]
        while stack:
            u, parent, max_w = stack.pop()
            M[src, u] = max_w
            for v, w in adj[u]:
                if v != parent:
                    stack.append((v, u, w if w > max_w else max_w))
    return M


def _midranks(x: np.ndarray) -> np.ndarray:
    order = np.argsort(x, kind="mergesort")
    ranks = np.empty(len(x), dtype=np.float64)
    s = x[order]
    n = len(s)
    i = 0
    while i < n:
        j = i
        while j + 1 < n and s[j + 1] == s[i]:
            j += 1
        avg = 0.5 * (i + j) + 1.0
        ranks[order[i : j + 1]] = avg
        i = j + 1
    return ranks


def compute_nts_m(D: np.ndarray, D_prime: np.ndarray) -> float:
    """Exact NTS-M shear tau_NTS = 1 - rho_S(m_D, m_D') in [0, 2] with zero-var guard."""
    n = D.shape[0]
    mst_d = kruskal_mst(D)
    mst_p = kruskal_mst(D_prime)
    edge_set = sorted({(i, j) for _, i, j in mst_d} | {(i, j) for _, i, j in mst_p})
    if not edge_set:
        return 0.0
    m_d = _minimax_matrix_from_mst(n, mst_d)
    m_p = _minimax_matrix_from_mst(n, mst_p)
    v1 = np.array([m_d[i, j] for i, j in edge_set], dtype=np.float64)
    v2 = np.array([m_p[i, j] for i, j in edge_set], dtype=np.float64)
    r1 = _midranks(v1)
    r2 = _midranks(v2)
    c1 = r1 - np.mean(r1)
    c2 = r2 - np.mean(r2)
    var1 = float(np.dot(c1, c1))
    var2 = float(np.dot(c2, c2))
    if var1 == 0.0 and var2 == 0.0:
        rho_s = 1.0
    elif var1 == 0.0 or var2 == 0.0:
        rho_s = 0.0
    else:
        rho_s = float(np.dot(c1, c2) / math.sqrt(var1 * var2))
        rho_s = max(-1.0, min(1.0, rho_s))
    return float(1.0 - rho_s)


def compute_srtd_lite(D: np.ndarray, D_prime: np.ndarray) -> float:
    """Exact SRTD-lite Alg. 4 with off-diag 0.9-quantile, copy(SubTree), break, Add e."""
    n = D.shape[0]
    tri = np.triu_indices(n, k=1)
    q_d = float(np.quantile(D[tri], 0.9))
    q_p = float(np.quantile(D_prime[tri], 0.9))
    if q_d <= 0.0 or q_p <= 0.0:
        return 0.0
    Dn = D / q_d
    Pn = D_prime / q_p
    D_min = np.minimum(Dn, Pn)
    D_max = np.maximum(Dn, Pn)
    e_min = kruskal_mst(D_min)
    e_max = kruskal_mst(D_max)

    subtree = _UnionFind(n)
    total = 0.0
    for w_birth, u, v in e_min:
        if subtree.connected(u, v):
            continue
        temp_graph = subtree.copy()
        for w_death, u2, v2 in e_max:
            temp_graph.union(u2, v2)
            if temp_graph.connected(u, v):
                if w_death > w_birth:
                    total += float(w_death - w_birth)
                break  # Mandatory Alg. 4 fix: emit exact n-1 bars
        subtree.union(u, v)
    return float(total)


def _persistence_landscape_from_dgm(dgm: np.ndarray, n_layers: int = 5, grid_size: int = 64) -> np.ndarray:
    grid = np.linspace(0.0, 1.0, grid_size, dtype=np.float64)
    if dgm.size == 0:
        return np.zeros((n_layers, grid_size), dtype=np.float64)
    finite = dgm[np.isfinite(dgm[:, 0]) & np.isfinite(dgm[:, 1]) & (dgm[:, 1] > dgm[:, 0])]
    if finite.size == 0:
        return np.zeros((n_layers, grid_size), dtype=np.float64)
    b = finite[:, 0:1]
    d = finite[:, 1:2]
    tents = np.maximum(0.0, np.minimum(grid[None, :] - b, d - grid[None, :]))
    tents_sorted = np.sort(tents, axis=0)[::-1]
    out = np.zeros((n_layers, grid_size), dtype=np.float64)
    k = min(n_layers, tents_sorted.shape[0])
    out[:k] = tents_sorted[:k]
    return out


def _pd0_from_mst(D: np.ndarray) -> np.ndarray:
    mst = kruskal_mst(D)
    if not mst:
        return np.empty((0, 2), dtype=np.float64)
    return np.array([[0.0, w] for w, _, _ in mst], dtype=np.float64)


def _pd1_via_ripser(D: np.ndarray) -> np.ndarray:
    try:
        from ripser import ripser

        dgms = ripser(D, maxdim=1, distance_matrix=True)["dgms"]
        if len(dgms) > 1 and dgms[1].size > 0:
            return np.asarray(dgms[1], dtype=np.float64)
        return np.empty((0, 2), dtype=np.float64)
    except Exception:
        return np.empty((0, 2), dtype=np.float64)


def _exact_bottleneck_0d(dgm1: np.ndarray, dgm2: np.ndarray) -> float:
    """Exact bottleneck distance for 0D VR diagrams (all births=0) via gudhi.hera or exact 1D match."""
    try:
        import gudhi

        if hasattr(gudhi, "bottleneck_distance"):
            return float(gudhi.bottleneck_distance(dgm1, dgm2, e=0.0))
        from gudhi.hera import bottleneck_distance

        return float(bottleneck_distance(dgm1, dgm2, delta=0.0))
    except Exception:
        pass
    # Exact 1D matching for birth=0 diagrams: optimal bijection pairs sorted deaths or matches to diagonal (d/2)
    a = np.sort(dgm1[:, 1]) if dgm1.size else np.empty(0, dtype=np.float64)
    b = np.sort(dgm2[:, 1]) if dgm2.size else np.empty(0, dtype=np.float64)
    m = max(len(a), len(b))
    if m == 0:
        return 0.0
    ap = np.pad(a, (m - len(a), 0), mode="constant", constant_values=0.0)
    bp = np.pad(b, (m - len(b), 0), mode="constant", constant_values=0.0)
    # Pairwise cost min(|a_i - b_i|, max(a_i/2, b_i/2))
    pair_cost = np.minimum(np.abs(ap - bp), np.maximum(0.5 * ap, 0.5 * bp))
    return float(np.max(pair_cost))


def compute_cloud_pair_metrics(
    H_base: np.ndarray,
    H_pert: np.ndarray,
    *,
    compute_h1: bool = False,
) -> Dict[str, Any]:
    D, deg0 = kahan_geodesic_cloud(H_base)
    Dp, deg1 = kahan_geodesic_cloud(H_pert)
    tau_nts = compute_nts_m(D, Dp)
    sigma_srtd = compute_srtd_lite(D, Dp)

    pd0_base = _pd0_from_mst(D)
    pd0_pert = _pd0_from_mst(Dp)
    lam0_base = _persistence_landscape_from_dgm(pd0_base)
    lam0_pert = _persistence_landscape_from_dgm(pd0_pert)
    d_lam0_norm = float(landscape_l2_diff(lam0_base, lam0_pert))

    d_inf = float(np.max(np.abs(D - Dp)))
    if d_inf == 0.0:
        eta0 = 0.0
    else:
        w_inf = _exact_bottleneck_0d(pd0_base, pd0_pert)
        eta0 = float(min(1.0, max(0.0, w_inf / d_inf)))

    # Metric-Shear-Only & Study-4 POS-Centroid displacement
    d_frob = float(np.linalg.norm(D - Dp, ord="fro"))
    base_frob = float(np.linalg.norm(D, ord="fro"))
    metric_shear = float(d_frob / (base_frob + EPS_NORM))
    cent_shift = np.mean(np.asarray(H_pert, dtype=np.float64), axis=0) - np.mean(
        np.asarray(H_base, dtype=np.float64), axis=0
    )

    out: Dict[str, Any] = {
        "tau_nts": tau_nts,
        "sigma_srtd": sigma_srtd,
        "d_lam0": d_lam0_norm,
        "eta0": eta0,
        "metric_shear": metric_shear,
        "cent_shift_vec": cent_shift,
        "n_degen": deg0 + deg1,
    }
    if compute_h1:
        pd1_base = _pd1_via_ripser(D)
        pd1_pert = _pd1_via_ripser(Dp)
        lam1_base = _persistence_landscape_from_dgm(pd1_base)
        lam1_pert = _persistence_landscape_from_dgm(pd1_pert)
        out["d_lam1"] = float(landscape_l2_diff(lam1_base, lam1_pert))
        out["pd1_empty"] = bool(pd1_base.size == 0)
    return out


def laplace_log_ratio(val: float, null_mean: float, tau0: float) -> float:
    return float(math.log((float(val) + tau0) / (float(null_mean) + tau0)))


def walsh_hadamard_2x2(a_cc: float, a_cf: float, a_fc: float, a_ff: float) -> Tuple[float, float, float, float, float, float]:
    w1 = 0.25 * (a_cc + a_cf + a_fc + a_ff)
    w2 = 0.50 * (a_cc + a_cf - a_fc - a_ff)
    w3 = 0.50 * (a_cc - a_cf + a_fc - a_ff)
    w4 = 0.50 * (a_cc - a_cf - a_fc + a_ff)
    sigma_cross = a_fc - a_cf
    gamma_couple = -w4
    return w1, w2, w3, w4, sigma_cross, gamma_couple


# ---------------------------------------------------------------------------
# Encoder Loading & Token-ID Dual Counterfactual Engine ([MASK] + Gibbs Infill)
# ---------------------------------------------------------------------------
def load_encoder(encoder_key: str, *, need_mlm_head: bool) -> Tuple[Any, Any, Dict[str, Any]]:
    import torch
    from transformers import AutoModel, AutoModelForMaskedLM, AutoTokenizer

    spec = ENCODER_SPECS[encoder_key]
    if "min_torch" in spec:
        cur_t = _parse_ver(torch.__version__)
        if cur_t < spec["min_torch"]:
            raise RuntimeError(f"DeBERTa-v3 requires torch>={spec['min_torch']}; found {torch.__version__}")

    from scripts.colab.common import load_deberta_tokenizer, native_bf16_supported

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if spec["never_fp16"]:
        # Strictly bf16 on L4/A100 or fp32 on T4 — NEVER fp16!
        dtype = torch.bfloat16 if native_bf16_supported() else torch.float32
    else:
        if torch.cuda.is_available():
            dtype = torch.bfloat16 if native_bf16_supported() else torch.float16
        else:
            dtype = torch.float32

    if "deberta" in encoder_key:
        tok = load_deberta_tokenizer(spec["repo_id"], spec["revision"])
    else:
        tok = AutoTokenizer.from_pretrained(spec["repo_id"], revision=spec["revision"], use_fast=True)
    load_kwargs: Dict[str, Any] = {
        "revision": spec["revision"],
        "use_safetensors": spec["use_safetensors"],
        "torch_dtype": dtype,
        "attn_implementation": spec["attn_implementation"],
    }
    if spec.get("reference_compile") is not None:
        load_kwargs["reference_compile"] = spec["reference_compile"]

    model_cls = AutoModelForMaskedLM if need_mlm_head else AutoModel
    try:
        model = model_cls.from_pretrained(spec["repo_id"], **load_kwargs).to(device)
    except TypeError:
        load_kwargs.pop("reference_compile", None)
        model = model_cls.from_pretrained(spec["repo_id"], **load_kwargs).to(device)
    model.eval()
    return model, tok, {**spec, "dtype": str(dtype), "device": str(device)}


def build_vocab_space_masks(tokenizer: Any, vocab_size: int, device: Any) -> Tuple[Any, Any]:
    """Precompute boolean masks over decoder vocab_size for leading-space (Ġ) vs continuation tokens.

    Keeps padded decoder indices ``>= len(tokenizer)`` strictly ``False`` in both masks.
    """
    import torch

    tok_len = len(tokenizer)
    v_size = max(int(vocab_size), 1)
    eff_limit = min(tok_len, v_size)
    special_ids = set(int(x) for x in (getattr(tokenizer, "all_special_ids", None) or []) if x is not None)
    lead_space = np.zeros(v_size, dtype=bool)
    non_space = np.zeros(v_size, dtype=bool)

    vocab = tokenizer.get_vocab()
    for tok_str, tid in vocab.items():
        tid_i = int(tid)
        if tid_i < 0 or tid_i >= eff_limit or tid_i in special_ids or not tok_str:
            continue
        if tok_str.startswith("\u0120") or tok_str.startswith("\u2581") or tok_str.startswith(" "):
            lead_space[tid_i] = True
        else:
            non_space[tid_i] = True

    # Safety guard if tokenizer lacks explicit space markers; padded tail >= len(tokenizer) remains False
    valid_non_special = np.zeros(v_size, dtype=bool)
    valid_non_special[:eff_limit] = True
    for sid in special_ids:
        if 0 <= sid < v_size:
            valid_non_special[sid] = False

    if not lead_space.any():
        lead_space = valid_non_special.copy()
    if not non_space.any():
        non_space = lead_space.copy()

    return (
        torch.tensor(lead_space, dtype=torch.bool, device=device),
        torch.tensor(non_space, dtype=torch.bool, device=device),
    )


def align_words_to_subwords(
    text: str,
    word_spans: Sequence[Tuple[int, int]],
    tokenizer: Any,
    max_length: int,
) -> Tuple[List[int], List[List[int]]]:
    enc = tokenizer(
        text,
        add_special_tokens=True,
        truncation=True,
        max_length=max_length,
        return_offsets_mapping=True,
    )
    input_ids = [int(x) for x in enc["input_ids"]]
    offsets = enc["offset_mapping"]
    word_to_toks: List[List[int]] = [[] for _ in range(len(word_spans))]
    w_idx = 0
    n_words = len(word_spans)
    for tok_pos, (ts, te) in enumerate(offsets):
        if te <= ts:
            continue
        while w_idx < n_words and word_spans[w_idx][1] <= ts:
            w_idx += 1
        j = w_idx
        while j < n_words and word_spans[j][0] < te:
            word_to_toks[j].append(tok_pos)
            j += 1
    return input_ids, word_to_toks


def _word_mean_states(
    hidden: np.ndarray,
    word_indices: Sequence[int],
    word_to_toks: Sequence[Sequence[int]],
) -> np.ndarray:
    d = hidden.shape[-1]
    out = np.zeros((len(word_indices), d), dtype=np.float64)
    for k, w_i in enumerate(word_indices):
        t_pos = word_to_toks[w_i] if 0 <= w_i < len(word_to_toks) else []
        if t_pos:
            out[k] = hidden[t_pos].astype(np.float64).mean(axis=0)
    return out


def extract_document_dual_operators(
    model: Any,
    tokenizer: Any,
    text: str,
    word_spans: Sequence[Tuple[int, int]],
    u_c: Sequence[int],
    u_f: Sequence[int],
    m_c: Sequence[int],
    m_f: Sequence[int],
    null_a_draws: Sequence[Sequence[int]],
    m_c_hi: Sequence[int],
    m_c_lo: Sequence[int],
    layers: Sequence[int],
    *,
    max_length: int,
    run_gibbs: bool,
    lead_space_mask: Optional[Any],
    non_space_mask: Optional[Any],
    drop_h1: bool,
) -> Tuple[Dict[str, Any], Optional[Dict[str, Any]], Dict[str, int]]:
    """Run [MASK] (11 seqs) and optional iterative left-to-right Gibbs MLM-Infill strictly in token-ID space."""
    import torch

    device = next(model.parameters()).device
    mask_id = int(tokenizer.mask_token_id)
    base_ids, word_to_toks = align_words_to_subwords(text, word_spans, tokenizer, max_length=max_length)
    seq_len = len(base_ids)

    # Intervention slot list (index 0 is baseline; indices 1..K are counterfactual masks)
    interventions: List[Tuple[str, List[int]]] = [
        ("MC", list(m_c)),
        ("MF", list(m_f)),
    ]
    for r, draw in enumerate(null_a_draws):
        interventions.append((f"NullA_{r}", list(draw)))
    has_null_b = bool(m_c_hi and m_c_lo)
    if has_null_b:
        interventions.append(("NullB_hi", list(m_c_hi)))
        interventions.append(("NullB_lo", list(m_c_lo)))

    # Per-encoder actual subword counts (subword budget diagnostic)
    m_sub_mc = sum(len(word_to_toks[w]) for w in m_c if 0 <= w < len(word_to_toks))
    m_sub_mf = sum(len(word_to_toks[w]) for w in m_f if 0 <= w < len(word_to_toks))
    sub_diag = {"m_sub_encoder_MC": int(m_sub_mc), "m_sub_encoder_MF": int(m_sub_mf), "seq_len": int(seq_len)}

    # Construct K_mask sequences in token-ID space (observer U spans stay bit-for-bit identical)
    seq_batch = [list(base_ids)]
    word_slot_maps: List[List[Tuple[List[int], List[int]]]] = []
    for _name, w_list in interventions:
        arr = list(base_ids)
        slots: List[Tuple[List[int], List[int]]] = []
        for w in w_list:
            t_pos = [p for p in word_to_toks[w] if 0 <= p < seq_len][:4] if 0 <= w < len(word_to_toks) else []
            if t_pos:
                orig_toks = [base_ids[p] for p in t_pos]
                for p in t_pos:
                    arr[p] = mask_id
                slots.append((t_pos, orig_toks))
        seq_batch.append(arr)
        word_slot_maps.append(slots)

    input_tensor = torch.tensor(seq_batch, dtype=torch.long, device=device)
    attn_mask = torch.ones_like(input_tensor)

    with torch.inference_mode():
        outputs = model(input_ids=input_tensor, attention_mask=attn_mask, output_hidden_states=True)
        hs_mask = {L: outputs.hidden_states[L].float().cpu().numpy() for L in layers}
        pass1_logits = outputs.logits[1:].float() if run_gibbs and hasattr(outputs, "logits") else None

    u_all = list(u_c) + list(u_f)
    mask_features = _assemble_operator_features(
        hs_mask,
        word_to_toks,
        u_c,
        u_f,
        u_all,
        layers,
        n_null_a=len(null_a_draws),
        has_null_b=has_null_b,
        drop_h1=drop_h1,
        m_sub_diag=sub_diag,
    )

    gibbs_features: Optional[Dict[str, Any]] = None
    if run_gibbs and pass1_logits is not None and lead_space_mask is not None and non_space_mask is not None:
        infill_ids = input_tensor[1:].clone()
        n_iv = len(interventions)
        max_fert = max(
            (len(t_pos) for slots in word_slot_maps for t_pos, _ in slots),
            default=1,
        )
        max_fert = min(4, max_fert)

        # Pass 1 already computed logits for j=1 (slot 0 of each masked word)
        lead_bool_cpu = lead_space_mask.cpu().numpy()
        for iv_i in range(n_iv):
            for t_pos, orig_toks in word_slot_maps[iv_i]:
                p0 = t_pos[0]
                orig0 = orig_toks[0]
                has_lead = bool(lead_bool_cpu[orig0]) if 0 <= orig0 < len(lead_bool_cpu) else True
                allowed = lead_space_mask if has_lead else non_space_mask
                row_logits = pass1_logits[iv_i, p0].clone()
                row_logits[~allowed] = float("-inf")
                if len(t_pos) == 1 and 0 <= orig0 < row_logits.shape[0]:
                    row_logits[orig0] = float("-inf")
                infill_ids[iv_i, p0] = int(torch.argmax(row_logits).item())

        # Left-to-right continuation passes j = 2 .. max_fert <= 4 (strictly non-Ġ)
        for slot_j in range(1, max_fert):
            active_rows = [
                iv_i
                for iv_i in range(n_iv)
                if any(len(t_pos) > slot_j for t_pos, _ in word_slot_maps[iv_i])
            ]
            if not active_rows:
                break
            sub_in = infill_ids[active_rows]
            with torch.inference_mode():
                sub_logits = model(
                    input_ids=sub_in,
                    attention_mask=torch.ones_like(sub_in),
                    output_hidden_states=False,
                ).logits.float()
            for local_i, iv_i in enumerate(active_rows):
                for t_pos, orig_toks in word_slot_maps[iv_i]:
                    if len(t_pos) <= slot_j:
                        continue
                    pj = t_pos[slot_j]
                    row_logits = sub_logits[local_i, pj].clone()
                    row_logits[~non_space_mask] = float("-inf")
                    # Exclude ONLY the exact original token tuple on the final subword
                    if slot_j == len(t_pos) - 1:
                        prev_matched = all(
                            int(infill_ids[iv_i, t_pos[k]].item()) == int(orig_toks[k])
                            for k in range(slot_j)
                        )
                        if prev_matched and 0 <= orig_toks[slot_j] < row_logits.shape[0]:
                            row_logits[orig_toks[slot_j]] = float("-inf")
                    infill_ids[iv_i, pj] = int(torch.argmax(row_logits).item())

        # Assert zero remaining mask_token_id at all masked positions after Gibbs infill
        for iv_i in range(n_iv):
            for t_pos, _ in word_slot_maps[iv_i]:
                for p in t_pos:
                    if int(infill_ids[iv_i, p].item()) == mask_id:
                        raise RuntimeError(
                            f"Gibbs infill left residual mask_token_id={mask_id} at iv={iv_i}, pos={p}"
                        )

        # Final batched hidden-state pass on the infilled ID sequences
        with torch.inference_mode():
            infill_out = model(
                input_ids=infill_ids,
                attention_mask=torch.ones_like(infill_ids),
                output_hidden_states=True,
            )
            hs_infill = {
                L: np.concatenate([hs_mask[L][0:1], infill_out.hidden_states[L].float().cpu().numpy()], axis=0)
                for L in layers
            }

        gibbs_features = _assemble_operator_features(
            hs_infill,
            word_to_toks,
            u_c,
            u_f,
            u_all,
            layers,
            n_null_a=len(null_a_draws),
            has_null_b=has_null_b,
            drop_h1=drop_h1,
            m_sub_diag=sub_diag,
        )
        gibbs_features["gibbs_max_fert"] = int(max_fert)

    return mask_features, gibbs_features, sub_diag


def _assemble_operator_features(
    hs_by_layer: Dict[int, np.ndarray],
    word_to_toks: Sequence[Sequence[int]],
    u_c: Sequence[int],
    u_f: Sequence[int],
    u_all: Sequence[int],
    layers: Sequence[int],
    *,
    n_null_a: int,
    has_null_b: bool,
    drop_h1: bool,
    m_sub_diag: Dict[str, int],
) -> Dict[str, Any]:
    """Compute exact 48 (45) TOPOSHEAR features + Metric-Shear + POS-Centroid CPI-E + 18-dim Null-B."""
    row: Dict[str, Any] = {
        "m_sub_encoder_MC": m_sub_diag["m_sub_encoder_MC"],
        "m_sub_encoder_MF": m_sub_diag["m_sub_encoder_MF"],
    }
    total_degen = 0
    pd1_empty_count = 0

    idx_mc = 1
    idx_mf = 2
    idx_na_start = 3
    idx_na_end = 3 + n_null_a
    idx_nb_hi = idx_na_end
    idx_nb_lo = idx_na_end + 1

    clouds = [("UC", u_c, False), ("UF", u_f, False), ("U", u_all, not drop_h1)]

    if len(layers) != len(CANONICAL_DEPTH_KEYS):
        raise ValueError(
            f"Expected {len(CANONICAL_DEPTH_KEYS)} layers matching {CANONICAL_DEPTH_KEYS}; got {layers}"
        )

    for depth_key, L in zip(CANONICAL_DEPTH_KEYS, layers):
        H_all = hs_by_layer[L]  # [K_total, seq_len, d]
        per_cloud_mc: Dict[str, Dict[str, Any]] = {}
        per_cloud_mf: Dict[str, Dict[str, Any]] = {}
        per_cloud_na: Dict[str, List[Dict[str, Any]]] = {}
        per_cloud_nb_hi: Dict[str, Dict[str, Any]] = {}
        per_cloud_nb_lo: Dict[str, Dict[str, Any]] = {}

        for cname, w_idx, do_h1 in clouds:
            h_base = _word_mean_states(H_all[0], w_idx, word_to_toks)
            h_mc = _word_mean_states(H_all[idx_mc], w_idx, word_to_toks)
            h_mf = _word_mean_states(H_all[idx_mf], w_idx, word_to_toks)
            per_cloud_mc[cname] = compute_cloud_pair_metrics(h_base, h_mc, compute_h1=do_h1)
            per_cloud_mf[cname] = compute_cloud_pair_metrics(h_base, h_mf, compute_h1=do_h1)
            na_list = []
            for r_idx in range(idx_na_start, idx_na_end):
                h_na = _word_mean_states(H_all[r_idx], w_idx, word_to_toks)
                na_list.append(compute_cloud_pair_metrics(h_base, h_na, compute_h1=do_h1))
            per_cloud_na[cname] = na_list
            total_degen += per_cloud_mc[cname]["n_degen"] + per_cloud_mf[cname]["n_degen"]
            if do_h1 and per_cloud_mc[cname].get("pd1_empty", False):
                pd1_empty_count += 1

            if has_null_b and cname in ("UC", "UF"):
                h_hi = _word_mean_states(H_all[idx_nb_hi], w_idx, word_to_toks)
                h_lo = _word_mean_states(H_all[idx_nb_lo], w_idx, word_to_toks)
                per_cloud_nb_hi[cname] = compute_cloud_pair_metrics(h_base, h_hi, compute_h1=False)
                per_cloud_nb_lo[cname] = compute_cloud_pair_metrics(h_base, h_lo, compute_h1=False)

        # Core 0D Walsh-Hadamard block (3 ops x 4 dims = 12/layer -> 36 total)
        for op_name, raw_key, tau0 in (
            ("nts", "tau_nts", TAU0_NTS),
            ("srtd", "sigma_srtd", TAU0_SRTD),
            ("lam0", "d_lam0", TAU0_LAM),
        ):
            null_uc = float(np.mean([d[raw_key] for d in per_cloud_na["UC"]]))
            null_uf = float(np.mean([d[raw_key] for d in per_cloud_na["UF"]]))
            a_cc = laplace_log_ratio(per_cloud_mc["UC"][raw_key], null_uc, tau0)
            a_cf = laplace_log_ratio(per_cloud_mc["UF"][raw_key], null_uf, tau0)
            a_fc = laplace_log_ratio(per_cloud_mf["UC"][raw_key], null_uc, tau0)
            a_ff = laplace_log_ratio(per_cloud_mf["UF"][raw_key], null_uf, tau0)
            w1, w2, w3, w4, s_cross, g_couple = walsh_hadamard_2x2(a_cc, a_cf, a_fc, a_ff)
            row[f"w1_{depth_key}_{op_name}"] = w1
            row[f"w2_{depth_key}_{op_name}"] = w2
            row[f"w3_{depth_key}_{op_name}"] = w3
            row[f"w4_{depth_key}_{op_name}"] = w4
            row[f"sigma_cross_{depth_key}_{op_name}"] = s_cross
            row[f"gamma_couple_{depth_key}_{op_name}"] = g_couple
            row[f"nulla_raw_{depth_key}_{op_name}_UC"] = null_uc
            row[f"nulla_raw_{depth_key}_{op_name}_UF"] = null_uf

            # 18-dim budget-canceling Null-B log-ratios (3 layers x 3 ops x 2 clouds)
            if has_null_b:
                for cn in ("UC", "UF"):
                    row[f"nullb_{depth_key}_{op_name}_{cn}"] = laplace_log_ratio(
                        per_cloud_nb_hi[cn][raw_key], per_cloud_nb_lo[cn][raw_key], tau0
                    )
            else:
                for cn in ("UC", "UF"):
                    row[f"nullb_{depth_key}_{op_name}_{cn}"] = float("nan")

        # 9-dim Stability block: delta_eta0_{depth_key}_{UC,UF,U}
        for cn in ("UC", "UF", "U"):
            row[f"delta_eta0_{depth_key}_{cn}"] = float(per_cloud_mc[cn]["eta0"] - per_cloud_mf[cn]["eta0"])

        # 3-dim optional Joint H1 block: delta_rho_lam1_{depth_key}_U
        if not drop_h1:
            null_u_h1 = float(np.mean([d.get("d_lam1", 0.0) for d in per_cloud_na["U"]]))
            rho_h1_mc = laplace_log_ratio(per_cloud_mc["U"].get("d_lam1", 0.0), null_u_h1, TAU0_LAM)
            rho_h1_mf = laplace_log_ratio(per_cloud_mf["U"].get("d_lam1", 0.0), null_u_h1, TAU0_LAM)
            row[f"delta_rho_lam1_{depth_key}_U"] = float(rho_h1_mc - rho_h1_mf)

        # Mechanistic Decomposition Controls (exact same forward passes):
        # 1) Pairwise Metric-Shear-Only
        # 2) Study-4 POS-Centroid CPI-E (residual norm vs Null-A mean centroid shift)
        for cn in ("UC", "UF", "U"):
            null_met = float(np.mean([d["metric_shear"] for d in per_cloud_na[cn]]))
            row[f"delta_met_{depth_key}_{cn}_MC"] = laplace_log_ratio(per_cloud_mc[cn]["metric_shear"], null_met, TAU0_SRTD)
            row[f"delta_met_{depth_key}_{cn}_MF"] = laplace_log_ratio(per_cloud_mf[cn]["metric_shear"], null_met, TAU0_SRTD)
            null_cent_mean = np.mean([d["cent_shift_vec"] for d in per_cloud_na[cn]], axis=0)
            row[f"r_cent_{depth_key}_{cn}_MC"] = float(np.linalg.norm(per_cloud_mc[cn]["cent_shift_vec"] - null_cent_mean))
            row[f"r_cent_{depth_key}_{cn}_MF"] = float(np.linalg.norm(per_cloud_mf[cn]["cent_shift_vec"] - null_cent_mean))

    row["n_degen_vectors"] = int(total_degen)
    row["pd1_empty_layers"] = int(pd1_empty_count)
    return row


# ---------------------------------------------------------------------------
# Spine Loading & Sharding
# ---------------------------------------------------------------------------
def load_phase3_spine(cfg: Dict[str, Any]) -> Tuple[Any, Dict[str, str]]:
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
        raise FileNotFoundError(f"Phase-3 spine_manifest.parquet not found in {[str(p) for p in m_cands]}")
    if t_path is None:
        raise FileNotFoundError(f"spine_v1.parquet not found in {[str(p) for p in t_cands]}")

    manifest = pd.read_parquet(m_path).sort_values("doc_id").reset_index(drop=True)
    texts = pd.read_parquet(t_path)
    t_col = next((c for c in ("text", "clipped_text", "full_text", "raw_text") if c in texts.columns), "text")
    text_map = dict(zip(texts["doc_id"].astype(str), texts[t_col].astype(str)))
    return manifest, text_map


def _parse_json_or_list(val: Any) -> List[Any]:
    if val is None or (isinstance(val, float) and math.isnan(val)):
        return []
    if isinstance(val, str):
        return json.loads(val) if val.strip() else []
    return list(val)


def _parse_row_indices(row: Any) -> Dict[str, Any]:
    word_spans = _parse_json_or_list(row.get("token_spans_json", row.get("word_spans_json", row.get("word_spans"))))
    u_c = [int(x) for x in _parse_json_or_list(row.get("U_C_idx_json", row.get("U_C_idx")))]
    u_f = [int(x) for x in _parse_json_or_list(row.get("U_F_idx_json", row.get("U_F_idx")))]
    m_c = [int(x) for x in _parse_json_or_list(row.get("M_C_idx_json", row.get("M_C_idx")))]
    m_f = [int(x) for x in _parse_json_or_list(row.get("M_F_idx_json", row.get("M_F_idx")))]
    null_a = [[int(x) for x in draw] for draw in _parse_json_or_list(row.get("NullA_idx_json", row.get("NullA_idx")))]

    i_c = [int(x) for x in _parse_json_or_list(row.get("I_C_idx_json", row.get("I_C_idx")))]
    i_f = [int(x) for x in _parse_json_or_list(row.get("I_F_idx_json", row.get("I_F_idx")))]
    pos_seq = row.get("pos_seq")
    if isinstance(pos_seq, str) and pos_seq:
        if not i_c:
            uc_set = set(u_c)
            i_c = [idx for idx, ch in enumerate(pos_seq) if ch == "C" and idx not in uc_set]
        if not i_f:
            uf_set = set(u_f)
            i_f = [idx for idx, ch in enumerate(pos_seq) if ch == "F" and idx not in uf_set]

    m_c_hi: List[int] = []
    m_c_lo: List[int] = []
    if row.get("M_C_hi_idx_json") and row.get("M_C_lo_idx_json"):
        m_c_hi = [int(x) for x in _parse_json_or_list(row["M_C_hi_idx_json"])]
        m_c_lo = [int(x) for x in _parse_json_or_list(row["M_C_lo_idx_json"])]
    elif row.get("NullB_idx_json"):
        nb = json.loads(str(row["NullB_idx_json"])) if isinstance(row["NullB_idx_json"], str) and row["NullB_idx_json"].strip() else {}
        if isinstance(nb, dict):
            m_c_hi = [int(x) for x in nb.get("M_C_hi", [])]
            m_c_lo = [int(x) for x in nb.get("M_C_lo", [])]
    elif row.get("M_C_hi_idx") is not None and row.get("M_C_lo_idx") is not None:
        m_c_hi = [int(x) for x in row["M_C_hi_idx"]]
        m_c_lo = [int(x) for x in row["M_C_lo_idx"]]
    elif isinstance(row.get("NullB_idx"), dict):
        m_c_hi = [int(x) for x in row["NullB_idx"].get("M_C_hi", [])]
        m_c_lo = [int(x) for x in row["NullB_idx"].get("M_C_lo", [])]

    return {
        "word_spans": word_spans,
        "u_c": u_c,
        "u_f": u_f,
        "i_c": i_c,
        "i_f": i_f,
        "m_c": m_c,
        "m_f": m_f,
        "null_a": null_a,
        "m_c_hi": m_c_hi,
        "m_c_lo": m_c_lo,
    }


def run_primary_encoder_burst(
    cfg: Dict[str, Any],
    *,
    encoder_key: str,
    run_gibbs: bool,
    started_at: float,
) -> Path:
    import pandas as pd

    burst_id = cfg["burst_id"]
    shard_idx = cfg["shard_idx"]
    num_shards = cfg["num_shards"]
    stage_dir = cfg["repo_out"] / "results" / "stage2"
    mask_shard_path = stage_dir / f"{encoder_key}_mask_shard{shard_idx}.parquet"
    gibbs_shard_path = stage_dir / f"{encoder_key}_gibbs_shard{shard_idx}.parquet"
    manifest_path = cfg["repo_out"] / "manifests" / f"{burst_id}.json"

    already_done = mask_shard_path.exists() and (not run_gibbs or gibbs_shard_path.exists()) and manifest_path.exists()
    if already_done and not cfg["force"]:
        print(f"[{burst_id}] Shard already completed; skipping.")
        return manifest_path

    manifest_df, text_map = load_phase3_spine(cfg)
    n_total = len(manifest_df)
    start_i = (n_total * shard_idx) // num_shards
    end_i = (n_total * (shard_idx + 1)) // num_shards
    shard_df = manifest_df.iloc[start_i:end_i].reset_index(drop=True)

    layers = ENCODER_LAYER_TUPLES[encoder_key]
    clean_hf_cache(min_free_gib=cfg["min_free_gib"], force=False)
    model, tok, load_info = load_encoder(encoder_key, need_mlm_head=run_gibbs)
    device = next(model.parameters()).device
    if run_gibbs:
        out_emb = model.get_output_embeddings()
        vocab_size = (
            int(out_emb.weight.shape[0])
            if out_emb is not None and hasattr(out_emb, "weight")
            else int(getattr(model.config, "vocab_size", len(tok)))
        )
        lead_mask, non_mask = build_vocab_space_masks(tok, vocab_size, device)
    else:
        lead_mask, non_mask = None, None

    ckpt_mask = stage_dir / f".ckpt_{burst_id}_mask.parquet"
    ckpt_gibbs = stage_dir / f".ckpt_{burst_id}_gibbs.parquet"
    mask_rows: List[Dict[str, Any]] = []
    gibbs_rows: List[Dict[str, Any]] = []
    done_ids: set[str] = set()
    if ckpt_mask.exists() and not cfg["force"]:
        prev_m = pd.read_parquet(ckpt_mask)
        mask_rows = prev_m.to_dict(orient="records")
        done_ids = set(prev_m["doc_id"].astype(str))
        if run_gibbs and ckpt_gibbs.exists():
            gibbs_rows = pd.read_parquet(ckpt_gibbs).to_dict(orient="records")

    m_sub_mc_vals: List[int] = []
    m_sub_mf_vals: List[int] = []

    for idx_i, (_, row) in enumerate(shard_df.iterrows()):
        did = str(row["doc_id"])
        if did in done_ids:
            continue
        parsed = _parse_row_indices(row)
        m_feat, g_feat, s_diag = extract_document_dual_operators(
            model,
            tok,
            text_map[did],
            parsed["word_spans"],
            parsed["u_c"],
            parsed["u_f"],
            parsed["m_c"],
            parsed["m_f"],
            parsed["null_a"],
            parsed["m_c_hi"],
            parsed["m_c_lo"],
            layers,
            max_length=int(ENCODER_SPECS[encoder_key]["max_length"]),
            run_gibbs=run_gibbs,
            lead_space_mask=lead_mask,
            non_space_mask=non_mask,
            drop_h1=cfg["drop_h1"],
        )
        m_feat["doc_id"] = did
        mask_rows.append(m_feat)
        m_sub_mc_vals.append(s_diag["m_sub_encoder_MC"])
        m_sub_mf_vals.append(s_diag["m_sub_encoder_MF"])
        if g_feat is not None:
            g_feat["doc_id"] = did
            gibbs_rows.append(g_feat)

        if (idx_i + 1) % 100 == 0:
            atomic_write_parquet(pd.DataFrame(mask_rows), ckpt_mask, repo_safe=True)
            if run_gibbs and gibbs_rows:
                atomic_write_parquet(pd.DataFrame(gibbs_rows), ckpt_gibbs, repo_safe=True)

    unload_cuda_objects(model, tok, lead_mask, non_mask)
    cache_stats = clean_hf_cache(min_free_gib=cfg["min_free_gib"], force=False)

    mask_df = pd.DataFrame(mask_rows).drop_duplicates(subset=["doc_id"], keep="last").sort_values("doc_id")
    atomic_write_parquet(mask_df, mask_shard_path, repo_safe=True, compression="zstd")
    artifacts: List[Tuple[str, Path, str]] = [(f"{encoder_key}_mask_shard{shard_idx}", mask_shard_path, "repo")]

    if run_gibbs:
        gibbs_df = pd.DataFrame(gibbs_rows).drop_duplicates(subset=["doc_id"], keep="last").sort_values("doc_id")
        atomic_write_parquet(gibbs_df, gibbs_shard_path, repo_safe=True, compression="zstd")
        artifacts.append((f"{encoder_key}_gibbs_shard{shard_idx}", gibbs_shard_path, "repo"))

    ckpt_mask.unlink(missing_ok=True)
    ckpt_gibbs.unlink(missing_ok=True)

    # Auto-merge shards when all shards for this encoder are complete
    merged_flags: Dict[str, bool] = {"mask_merged": False, "gibbs_merged": False}
    mask_shards = [stage_dir / f"{encoder_key}_mask_shard{i}.parquet" for i in range(num_shards)]
    if all(p.exists() for p in mask_shards):
        full_mask = pd.concat([pd.read_parquet(p) for p in mask_shards], ignore_index=True)
        full_mask = full_mask.drop_duplicates(subset=["doc_id"], keep="last").sort_values("doc_id").reset_index(drop=True)
        merged_m_path = stage_dir / f"{encoder_key}_mask.parquet"
        atomic_write_parquet(full_mask, merged_m_path, repo_safe=True, compression="zstd")
        artifacts.append((f"{encoder_key}_mask_merged", merged_m_path, "repo"))
        merged_flags["mask_merged"] = True

    if run_gibbs:
        gibbs_shards = [stage_dir / f"{encoder_key}_gibbs_shard{i}.parquet" for i in range(num_shards)]
        if all(p.exists() for p in gibbs_shards):
            full_gibbs = pd.concat([pd.read_parquet(p) for p in gibbs_shards], ignore_index=True)
            full_gibbs = full_gibbs.drop_duplicates(subset=["doc_id"], keep="last").sort_values("doc_id").reset_index(drop=True)
            merged_g_path = stage_dir / f"{encoder_key}_gibbs.parquet"
            atomic_write_parquet(full_gibbs, merged_g_path, repo_safe=True, compression="zstd")
            artifacts.append((f"{encoder_key}_gibbs_merged", merged_g_path, "repo"))
            merged_flags["gibbs_merged"] = True

    return write_burst_manifest(
        cfg["repo_out"],
        burst_id,
        started_at,
        metadata={
            "encoder_key": encoder_key,
            "encoder_repo_id": ENCODER_SPECS[encoder_key]["repo_id"],
            "encoder_revision": ENCODER_SPECS[encoder_key]["revision"],
            "layers": list(layers),
            "run_gibbs_infill": run_gibbs,
            "drop_h1": cfg["drop_h1"],
            "feature_schema_dim": 45 if cfg["drop_h1"] else 48,
            "shard_idx": shard_idx,
            "num_shards": num_shards,
            "shard_rows": len(mask_df),
            "load_info": load_info,
            # Mandatory per-encoder m_sub logging
            "m_sub_encoder_MC_mean": round(float(np.mean(m_sub_mc_vals)), 3) if m_sub_mc_vals else None,
            "m_sub_encoder_MF_mean": round(float(np.mean(m_sub_mf_vals)), 3) if m_sub_mf_vals else None,
            "m_sub_encoder_MC_std": round(float(np.std(m_sub_mc_vals)), 3) if m_sub_mc_vals else None,
            "m_sub_encoder_MF_std": round(float(np.std(m_sub_mf_vals)), 3) if m_sub_mf_vals else None,
            **merged_flags,
            "cache_cleanup": cache_stats,
        },
        artifacts=artifacts,
    )


# ---------------------------------------------------------------------------
# B2.10: Stratified 1,600-Doc Ablation Suite
# ---------------------------------------------------------------------------
def _stratified_subset(df: Any, n_target: int, seed: int) -> Any:
    import pandas as pd

    if len(df) <= n_target:
        return df.reset_index(drop=True)
    strata_col = df["split"].astype(str) + "|" + df["source"].astype(str) + "|" + df["is_ai"].astype(str)
    work = df.copy()
    work["_stratum"] = strata_col
    groups = list(work.groupby("_stratum", sort=True))
    total = len(work)
    picked_frames = []
    for s_name, grp in groups:
        k = max(1, int(round(n_target * (len(grp) / float(total)))))
        k = min(k, len(grp))
        picked_frames.append(grp.sample(n=k, random_state=seed))
    sub = pd.concat(picked_frames, ignore_index=True).drop(columns=["_stratum"])
    if len(sub) > n_target:
        sub = sub.sample(n=n_target, random_state=seed)
    return sub.sort_values("doc_id").reset_index(drop=True)


def _hash_sorted(doc_id: str, salt: str, items: Sequence[int]) -> List[int]:
    return sorted(items, key=lambda i: hashlib.sha256(f"{doc_id}|{salt}|{i}".encode("utf-8")).hexdigest())


def compute_word_f_rob(
    text: str,
    word_spans: Sequence[Tuple[int, int]],
    rob_tokenizer: Any,
    cache: Optional[Dict[str, int]] = None,
) -> List[int]:
    """Compute exact per-word RoBERTa-large fertility f_rob(w) using lightweight fast tokenizer (0 weights)."""
    out: List[int] = []
    for ws, we in word_spans:
        word = text[int(ws) : int(we)]
        if cache is not None and word in cache:
            out.append(cache[word])
            continue
        f_val = max(1, len(rob_tokenizer.encode(" " + word, add_special_tokens=False)))
        if cache is not None:
            cache[word] = f_val
        out.append(f_val)
    return out


def _pack_budget_simple(
    doc_id: str,
    salt: str,
    pool: Sequence[int],
    fert: Sequence[int],
    target: int,
    tol: int = 1,
    excl: Optional[set[int]] = None,
) -> List[int]:
    ex = excl or set()
    ordered = _hash_sorted(doc_id, salt, [i for i in pool if i not in ex]) + _hash_sorted(
        doc_id, salt, [i for i in pool if i in ex]
    )
    chosen: List[int] = []
    cur = 0
    for idx in ordered:
        f = int(fert[idx]) if idx < len(fert) else 1
        if cur + f <= target + tol:
            chosen.append(idx)
            cur += f
            if cur >= target:
                break
    if abs(cur - target) > tol:
        dp: Dict[int, List[int]] = {0: []}
        for idx in ordered[:48]:
            f = int(fert[idx]) if idx < len(fert) else 1
            nxt: Dict[int, List[int]] = {}
            for s, seq in dp.items():
                ns = s + f
                if ns <= target + tol and ns not in dp and ns not in nxt:
                    nxt[ns] = seq + [idx]
            dp.update(nxt)
            if target in dp:
                return sorted(dp[target])
        best_s = min(dp.keys(), key=lambda s: (abs(s - target), s))
        return sorted(dp[best_s])
    return sorted(chosen)


def _draw_single_subword_null_a(
    doc_id: str,
    i_c1: Sequence[int],
    i_f1: Sequence[int],
    mc_1: Sequence[int],
    mf_1: Sequence[int],
    half: int,
    n_draws: int = 6,
) -> List[List[int]]:
    """Draw single-subword Null-A excluding mc_1/mf_1 first (strict disjointness priority)."""
    mc_set = set(mc_1)
    mf_set = set(mf_1)
    c1_disj = [w for w in i_c1 if w not in mc_set]
    c1_ov = [w for w in i_c1 if w in mc_set]
    f1_disj = [w for w in i_f1 if w not in mf_set]
    f1_ov = [w for w in i_f1 if w in mf_set]
    return [
        sorted(
            (_hash_sorted(doc_id, f"ss_naC_{r}", c1_disj) + _hash_sorted(doc_id, f"ss_naC_{r}", c1_ov))[:half]
            + (_hash_sorted(doc_id, f"ss_naF_{r}", f1_disj) + _hash_sorted(doc_id, f"ss_naF_{r}", f1_ov))[:half]
        )
        for r in range(n_draws)
    ]


def _draw_coupled_null_a_budget(
    doc_id: str,
    salt_prefix: str,
    i_c: Sequence[int],
    i_f: Sequence[int],
    m_c: Sequence[int],
    m_f: Sequence[int],
    fert: Sequence[int],
    b_val: int,
    n_draws: int = 6,
) -> List[List[int]]:
    """Coupled 50/50 exact budget packing: pack C near b_val//2, then pack F to s_f = b_val - s_c."""
    mc_set, mf_set = set(m_c), set(m_f)
    half_b = b_val // 2
    draws: List[List[int]] = []
    for r in range(n_draws):
        c_part = _pack_budget_simple(doc_id, f"{salt_prefix}_naC_{r}", i_c, fert, target=half_b, tol=1, excl=mc_set)
        s_c = sum(int(fert[i]) if i < len(fert) else 1 for i in c_part)
        s_f = max(1, b_val - s_c)
        f_part = _pack_budget_simple(doc_id, f"{salt_prefix}_naF_{r}", i_f, fert, target=s_f, tol=0, excl=mf_set)
        draws.append(sorted(c_part + f_part))
    return draws


def _propensity_matched_null_b(
    i_c: Sequence[int],
    m_c_hi: Sequence[int],
    m_c_lo: Sequence[int],
    fert: Sequence[int],
    n_words: int,
    target_sub: int = 10,
) -> Tuple[List[int], List[int]]:
    """Greedy 1-to-1 matching on (fertility, doc quartile) between high- and low-surprisal content words."""
    hi_set = set(int(x) for x in m_c_hi)
    lo_set = set(int(x) for x in m_c_lo)
    rem_hi = [int(x) for x in i_c if int(x) in hi_set] or [int(x) for x in m_c_hi]
    rem_lo = [int(x) for x in i_c if int(x) in lo_set] or [int(x) for x in m_c_lo]
    denom = max(1, n_words)

    def _feat(idx: int) -> Tuple[int, int]:
        f = int(fert[idx]) if idx < len(fert) else 1
        q = min(3, int((idx * 4) // denom))
        return (f, q)

    avail_lo = list(rem_lo)
    matched_hi: List[int] = []
    matched_lo: List[int] = []
    sub_acc = 0
    for h_i in rem_hi:
        if not avail_lo or sub_acc >= target_sub:
            break
        fh, qh = _feat(h_i)
        best_l = min(avail_lo, key=lambda l_i: (abs(_feat(l_i)[0] - fh), abs(_feat(l_i)[1] - qh), l_i))
        avail_lo.remove(best_l)
        matched_hi.append(h_i)
        matched_lo.append(best_l)
        sub_acc += fh
    return sorted(matched_hi), sorted(matched_lo)


def run_b2_10_ablations(cfg: Dict[str, Any], started_at: float) -> Path:
    import pandas as pd

    burst_id = "B2.10"
    stage_dir = cfg["repo_out"] / "results" / "stage2" / "ablations"
    manifest_path = cfg["repo_out"] / "manifests" / f"{burst_id}.json"
    if manifest_path.exists() and (stage_dir / "ablation_summary.json").exists() and not cfg["force"]:
        print(f"[{burst_id}] Ablation suite already completed; skipping.")
        return manifest_path

    manifest_df, text_map = load_phase3_spine(cfg)
    sub_df = _stratified_subset(manifest_df, cfg["ablation_n"], cfg["seed"])
    artifacts: List[Tuple[str, Path, str]] = []
    ablation_stats: Dict[str, Any] = {"ablation_subset_n": len(sub_df)}

    # 1) roberta-base (4, 8, 11) [MASK]
    model_rb, tok_rb, _ = load_encoder("roberta-base", need_mlm_head=False)
    rb_layers = ENCODER_LAYER_TUPLES["roberta-base"]
    rb_rows = []
    for _, row in sub_df.iterrows():
        did = str(row["doc_id"])
        p = _parse_row_indices(row)
        feat, _, _ = extract_document_dual_operators(
            model_rb, tok_rb, text_map[did], p["word_spans"],
            p["u_c"], p["u_f"], p["m_c"], p["m_f"], p["null_a"], p["m_c_hi"], p["m_c_lo"],
            rb_layers, max_length=512, run_gibbs=False, lead_space_mask=None, non_space_mask=None,
            drop_h1=cfg["drop_h1"],
        )
        feat["doc_id"] = did
        rb_rows.append(feat)
    unload_cuda_objects(model_rb, tok_rb)
    rb_path = stage_dir / "roberta_base_l4_8_11.parquet"
    atomic_write_parquet(pd.DataFrame(rb_rows), rb_path, repo_safe=True)
    artifacts.append(("ablation_roberta_base", rb_path, "repo"))

    # 2-7) ModernBERT-large ablations: unclipped 1024, Single-Subword-Only (m=10/m=8),
    #      disjoint |C|,|F|>=31 & ov_C=ov_F=0, |U|=48 (n_0=24), B_sub in {6,10,14}, propensity Null-B
    model_ml, tok_ml, _ = load_encoder("modernbert-large", need_mlm_head=False)
    ml_layers = ENCODER_LAYER_TUPLES["modernbert-large"]

    unclipped_rows: List[Dict[str, Any]] = []
    single_sub_rows: List[Dict[str, Any]] = []
    disjoint_rows: List[Dict[str, Any]] = []
    u48_rows: List[Dict[str, Any]] = []
    bsub_rows: Dict[int, List[Dict[str, Any]]] = {6: [], 10: [], 14: []}
    prop_nullb_rows: List[Dict[str, Any]] = []

    ss_elig_m10 = 0
    ss_elig_m8 = 0
    ss_by_stratum: Dict[str, Dict[str, int]] = {}
    disjoint_count = 0
    rob_tok_for_frob: Optional[Any] = None
    rob_f_cache: Dict[str, int] = {}

    for _, row in sub_df.iterrows():
        did = str(row["doc_id"])
        txt = text_map[did]
        p = _parse_row_indices(row)
        stratum = f"{row.get('split', 'unk')}|{row.get('source', 'unk')}"
        ss_by_stratum.setdefault(stratum, {"total": 0, "m10": 0, "m8": 0})
        ss_by_stratum[stratum]["total"] += 1

        f_rob = [int(x) for x in _parse_json_or_list(row.get("f_rob_json", row.get("f_rob")))]
        if not f_rob:
            if rob_tok_for_frob is None:
                from transformers import AutoTokenizer

                rob_spec = ENCODER_SPECS["roberta-large"]
                rob_tok_for_frob = AutoTokenizer.from_pretrained(
                    rob_spec["repo_id"], revision=rob_spec["revision"], use_fast=True
                )
            f_rob = compute_word_f_rob(txt, p["word_spans"], rob_tok_for_frob, cache=rob_f_cache)
        i_c = p["i_c"]
        i_f = p["i_f"]
        n_c = int(row.get("content_count", row.get("n_content", len(p["u_c"]) + len(i_c))))
        n_f = int(row.get("function_count", row.get("n_function", len(p["u_f"]) + len(i_f))))
        ov_c = float(row.get("null_a_ov_c", row.get("null_a_ov_C", 0.0)))
        ov_f = float(row.get("null_a_ov_f", row.get("null_a_ov_F", 0.0)))

        # 2) Unclipped 1024-subword ModernBERT-large
        f1024, _, _ = extract_document_dual_operators(
            model_ml, tok_ml, txt, p["word_spans"],
            p["u_c"], p["u_f"], p["m_c"], p["m_f"], p["null_a"], p["m_c_hi"], p["m_c_lo"],
            ml_layers, max_length=1024, run_gibbs=False, lead_space_mask=None, non_space_mask=None,
            drop_h1=cfg["drop_h1"],
        )
        f1024["doc_id"] = did
        unclipped_rows.append(f1024)

        # 4) Strictly disjoint |C|,|F|>=31 AND ov_C=ov_F=0 subset — 512-clipped features!
        if n_c >= 31 and n_f >= 31 and ov_c == 0.0 and ov_f == 0.0:
            disjoint_count += 1
            f_disj, _, _ = extract_document_dual_operators(
                model_ml, tok_ml, txt, p["word_spans"],
                p["u_c"], p["u_f"], p["m_c"], p["m_f"], p["null_a"], p["m_c_hi"], p["m_c_lo"],
                ml_layers, max_length=512, run_gibbs=False, lead_space_mask=None, non_space_mask=None,
                drop_h1=cfg["drop_h1"],
            )
            f_disj["doc_id"] = did
            f_disj["n_content"] = n_c
            f_disj["n_function"] = n_f
            disjoint_rows.append(f_disj)

        # 3) Single-Subword-Only sub-cohort (m=10 or m=8 fallback + coverage % logged)
        i_c1 = [w for w in i_c if w < len(f_rob) and int(f_rob[w]) == 1]
        i_f1 = [w for w in i_f if w < len(f_rob) and int(f_rob[w]) == 1]
        ss_m = 10 if (len(i_c1) >= 10 and len(i_f1) >= 10) else (8 if (len(i_c1) >= 8 and len(i_f1) >= 8) else 0)
        if ss_m > 0:
            if ss_m == 10:
                ss_elig_m10 += 1
                ss_by_stratum[stratum]["m10"] += 1
            else:
                ss_elig_m8 += 1
                ss_by_stratum[stratum]["m8"] += 1
            mc_1 = sorted(_hash_sorted(did, "ss_MC", i_c1)[:ss_m])
            mf_1 = sorted(_hash_sorted(did, "ss_MF", i_f1)[:ss_m])
            half = ss_m // 2
            na_1 = _draw_single_subword_null_a(did, i_c1, i_f1, mc_1, mf_1, half, n_draws=6)
            fss, _, _ = extract_document_dual_operators(
                model_ml, tok_ml, txt, p["word_spans"],
                p["u_c"], p["u_f"], mc_1, mf_1, na_1, [], [],
                ml_layers, max_length=512, run_gibbs=False, lead_space_mask=None, non_space_mask=None,
                drop_h1=cfg["drop_h1"],
            )
            fss["doc_id"] = did
            fss["single_subword_m"] = ss_m
            single_sub_rows.append(fss)

        # 5) |U| = 48 (n_0 = 24) if doc has >= 24 content & >= 24 function words outside M
        excl_m = set(p["m_c"]) | set(p["m_f"])
        cand_c48 = sorted(set(p["u_c"]) | {w for w in i_c if w not in excl_m})
        cand_f48 = sorted(set(p["u_f"]) | {w for w in i_f if w not in excl_m})
        if len(cand_c48) >= 24 and len(cand_f48) >= 24:
            u_c24 = sorted(_hash_sorted(did, "u48_C", cand_c48)[:24])
            u_f24 = sorted(_hash_sorted(did, "u48_F", cand_f48)[:24])
            fu48, _, _ = extract_document_dual_operators(
                model_ml, tok_ml, txt, p["word_spans"],
                u_c24, u_f24, p["m_c"], p["m_f"], p["null_a"], [], [],
                ml_layers, max_length=512, run_gibbs=False, lead_space_mask=None, non_space_mask=None,
                drop_h1=False,
            )
            fu48["doc_id"] = did
            u48_rows.append(fu48)

        # 6) Budget sweep B_sub in {6, 10, 14} with coupled 50/50 exact budget packing (s_f = b_val - s_c)
        for b_val in (6, 10, 14):
            mc_b = _pack_budget_simple(did, f"b{b_val}_MC", i_c, f_rob, target=b_val, tol=1)
            mf_b = _pack_budget_simple(did, f"b{b_val}_MF", i_f, f_rob, target=b_val, tol=1)
            na_b = _draw_coupled_null_a_budget(did, f"b{b_val}", i_c, i_f, mc_b, mf_b, f_rob, b_val, n_draws=6)
            if mc_b and mf_b:
                fb, _, _ = extract_document_dual_operators(
                    model_ml, tok_ml, txt, p["word_spans"],
                    p["u_c"], p["u_f"], mc_b, mf_b, na_b, [], [],
                    ml_layers, max_length=512, run_gibbs=False, lead_space_mask=None, non_space_mask=None,
                    drop_h1=cfg["drop_h1"],
                )
                fb["doc_id"] = did
                fb["b_sub"] = b_val
                bsub_rows[b_val].append(fb)

        # 7) Propensity-matched Null-B
        if p["m_c_hi"] and p["m_c_lo"]:
            pm_hi, pm_lo = _propensity_matched_null_b(i_c, p["m_c_hi"], p["m_c_lo"], f_rob, len(p["word_spans"]))
            if pm_hi and pm_lo:
                fpnb, _, _ = extract_document_dual_operators(
                    model_ml, tok_ml, txt, p["word_spans"],
                    p["u_c"], p["u_f"], p["m_c"], p["m_f"], p["null_a"], pm_hi, pm_lo,
                    ml_layers, max_length=512, run_gibbs=False, lead_space_mask=None, non_space_mask=None,
                    drop_h1=cfg["drop_h1"],
                )
                fpnb["doc_id"] = did
                prop_nullb_rows.append(fpnb)

    unload_cuda_objects(model_ml, tok_ml, rob_tok_for_frob)
    cache_stats = clean_hf_cache(min_free_gib=cfg["min_free_gib"], force=False)

    def _save_if(rows: List[Dict[str, Any]], fname: str, key: str) -> None:
        if rows:
            p = stage_dir / fname
            atomic_write_parquet(pd.DataFrame(rows), p, repo_safe=True)
            artifacts.append((key, p, "repo"))

    _save_if(unclipped_rows, "modernbert_large_unclipped_1024.parquet", "ablation_unclipped_1024")
    _save_if(single_sub_rows, "single_subword_only.parquet", "ablation_single_subword")
    _save_if(disjoint_rows, "strictly_disjoint_ge31_ov0.parquet", "ablation_disjoint_ge31")
    _save_if(u48_rows, "observer_u48_n0_24.parquet", "ablation_u48")
    for b_val in (6, 10, 14):
        _save_if(bsub_rows[b_val], f"budget_bsub_{b_val}.parquet", f"ablation_bsub_{b_val}")
    _save_if(prop_nullb_rows, "propensity_matched_null_b.parquet", "ablation_propensity_nullb")

    stratum_cov = {
        s: {
            "total": d["total"],
            "m10_pct": round(100.0 * d["m10"] / max(1, d["total"]), 2),
            "m8_fallback_pct": round(100.0 * d["m8"] / max(1, d["total"]), 2),
            "combined_pct": round(100.0 * (d["m10"] + d["m8"]) / max(1, d["total"]), 2),
        }
        for s, d in ss_by_stratum.items()
    }
    ablation_stats.update(
        {
            "single_subword_m10_count": ss_elig_m10,
            "single_subword_m8_fallback_count": ss_elig_m8,
            "single_subword_total_coverage_pct": round(100.0 * (ss_elig_m10 + ss_elig_m8) / max(1, len(sub_df)), 2),
            "single_subword_stratum_coverage": stratum_cov,
            "strictly_disjoint_ge31_ov0_count": disjoint_count,
            "u48_eligible_count": len(u48_rows),
            "propensity_null_b_count": len(prop_nullb_rows),
            "cache_cleanup": cache_stats,
        }
    )
    summary_path = stage_dir / "ablation_summary.json"
    atomic_write_json(ablation_stats, summary_path)
    artifacts.append(("ablation_summary", summary_path, "repo"))

    return write_burst_manifest(
        cfg["repo_out"],
        burst_id,
        started_at,
        metadata=ablation_stats,
        artifacts=artifacts,
    )


def main(argv: Optional[Sequence[str]] = None) -> int:
    started_at = time.time()
    cfg = parse_runtime_config(argv)
    burst_id = cfg["burst_id"]
    enc_key, run_gibbs, _, _ = BURST_ROUTING[burst_id]
    if burst_id == "B2.10":
        manifest = run_b2_10_ablations(cfg, started_at)
    else:
        manifest = run_primary_encoder_burst(cfg, encoder_key=enc_key, run_gibbs=run_gibbs, started_at=started_at)
    print(f"[{burst_id}] Completed -> {manifest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
