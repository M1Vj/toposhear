#!/usr/bin/env python3
"""Stage 4 Colab Burst Runner (B4.1-B4.4) for TOPOSHEAR.

ZERO spaCy installs!
Bursts:
  - B4.1-B4.2 (2 shards):
      Full 28-layer ModernBERT-large depth sweep (l = 1..28) on stratified
      subset + Random-POS Bipartition Null + No-op (M = empty) sanity check
      (asserted <= 1e-12) + article_deletion U_F / M_F channel dissection.
  - B4.3:
      R = 12 coupled 50/50 Null-A repeats & Q = 3 independent observer cloud
      seeds stability analysis on ModernBERT-large (10, 20, 26).
  - B4.4:
      TOPOSHEAR + LAPD/CPD complementarity (locked 2-feature calib-fit fusion
      vs matched-capacity Centroid/Metric-Shear fusion) & EASE per-token /
      per-layer (l = 1..28) dissection comparing clean vs EASE generations.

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

from toposhear.tda import landscape_l2_diff

VALID_BURST_IDS = ("B4.1", "B4.2", "B4.3", "B4.4")

MODERNBERT_L_REPO = "answerdotai/ModernBERT-large"
MODERNBERT_L_REV = "45bb4654a4d5"
ROBERTA_L_REPO = "FacebookAI/roberta-large"
ROBERTA_L_REV = "722cf37b1afa"

_DEFAULT_LAYERS_MB_L = (10, 20, 26)
try:
    from toposhear.config import ENCODER_LAYER_TUPLES as _PKG_TUPLES

    PRIMARY_LAYERS = tuple(int(x) for x in _PKG_TUPLES.get("modernbert-large", _DEFAULT_LAYERS_MB_L))
except Exception:
    PRIMARY_LAYERS = _DEFAULT_LAYERS_MB_L

ALL_28_LAYERS = tuple(range(1, 29))
TAU0_NTS = 0.02
TAU0_SRTD = 0.05
TAU0_LAM = 0.05
EPS_NORM = 1e-12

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
    parser = argparse.ArgumentParser(description="TOPOSHEAR Stage-4 Mechanistic Probes (B4.1-B4.4)")
    parser.add_argument("--burst-id", type=str, default=None, choices=VALID_BURST_IDS)
    parser.add_argument("--repo-dir", type=str, default=None)
    parser.add_argument("--data-dir", type=str, default=None)
    parser.add_argument("--out-dir", type=str, default=None)
    parser.add_argument("--shard-idx", type=int, default=None)
    parser.add_argument("--num-shards", type=int, default=None)
    parser.add_argument("--config", type=str, default=None)
    parser.add_argument("--seed", type=int, default=20261206)
    parser.add_argument("--depth-subset-n", type=int, default=800)
    parser.add_argument("--stability-subset-n", type=int, default=600)
    parser.add_argument("--ease-subset-n", type=int, default=400)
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
    burst_id = str(_resolve(args.burst_id, "TOPOSHEAR_BURST_ID", "burst_id", "B4.1"))
    if burst_id not in VALID_BURST_IDS:
        raise ValueError(f"Unsupported burst_id={burst_id!r}; expected {VALID_BURST_IDS}")

    def_shards = {"B4.1": (0, 2), "B4.2": (1, 2)}.get(burst_id, (0, 1))
    shard_idx = int(_resolve(args.shard_idx, "TOPOSHEAR_SHARD_IDX", "shard_idx", def_shards[0]))
    num_shards = int(_resolve(args.num_shards, "TOPOSHEAR_NUM_SHARDS", "num_shards", def_shards[1]))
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
        "depth_subset_n": int(args.depth_subset_n),
        "stability_subset_n": int(args.stability_subset_n),
        "ease_subset_n": int(args.ease_subset_n),
        "min_free_gib": float(args.min_free_gib),
        "force": bool(args.force),
    }


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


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
        "stage": "stage4_probes",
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
# Self-Contained Exact v3 Geometry & TDA Primitives
# ---------------------------------------------------------------------------
def kahan_geodesic(H: np.ndarray) -> np.ndarray:
    X = np.asarray(H, dtype=np.float64)
    V = X - np.mean(X, axis=0, keepdims=True)
    norms = np.linalg.norm(V, axis=1, keepdims=True)
    degen = norms[:, 0] < EPS_NORM
    U = V / np.maximum(norms, EPS_NORM)
    if np.any(degen):
        U[degen] = 0.0
    dm = np.linalg.norm(U[:, None, :] - U[None, :, :], axis=-1)
    dp = np.linalg.norm(U[:, None, :] + U[None, :, :], axis=-1)
    D = (2.0 / math.pi) * np.arctan2(dm, dp)
    np.fill_diagonal(D, 0.0)
    return D


class _UF:
    def __init__(self, n: int) -> None:
        self.p = list(range(n))
        self.r = [0] * n

    def copy(self) -> "_UF":
        c = _UF.__new__(_UF)
        c.p = self.p.copy()
        c.r = self.r.copy()
        return c

    def find(self, x: int) -> int:
        while self.p[x] != x:
            self.p[x] = self.p[self.p[x]]
            x = self.p[x]
        return x

    def connected(self, a: int, b: int) -> bool:
        return self.find(a) == self.find(b)

    def union(self, a: int, b: int) -> bool:
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return False
        if self.r[ra] < self.r[rb]:
            ra, rb = rb, ra
        self.p[rb] = ra
        if self.r[ra] == self.r[rb]:
            self.r[ra] += 1
        return True


def kruskal_mst(D: np.ndarray) -> List[Tuple[float, int, int]]:
    n = D.shape[0]
    edges = [(float(D[i, j]), i, j) for i in range(n) for j in range(i + 1, n)]
    edges.sort(key=lambda e: (e[0], e[1], e[2]))
    uf = _UF(n)
    mst: List[Tuple[float, int, int]] = []
    for w, i, j in edges:
        if uf.union(i, j):
            mst.append((w, i, j))
            if len(mst) == n - 1:
                break
    return mst


def _minimax(n: int, mst: Sequence[Tuple[float, int, int]]) -> np.ndarray:
    adj: List[List[Tuple[int, float]]] = [[] for _ in range(n)]
    for w, i, j in mst:
        adj[i].append((j, w))
        adj[j].append((i, w))
    M = np.zeros((n, n), dtype=np.float64)
    for src in range(n):
        stack = [(src, -1, 0.0)]
        while stack:
            u, par, mw = stack.pop()
            M[src, u] = mw
            for v, w in adj[u]:
                if v != par:
                    stack.append((v, u, w if w > mw else mw))
    return M


def _midranks(x: np.ndarray) -> np.ndarray:
    order = np.argsort(x, kind="mergesort")
    ranks = np.empty(len(x), dtype=np.float64)
    s = x[order]
    i, n = 0, len(s)
    while i < n:
        j = i
        while j + 1 < n and s[j + 1] == s[i]:
            j += 1
        ranks[order[i : j + 1]] = 0.5 * (i + j) + 1.0
        i = j + 1
    return ranks


def compute_nts_m(D: np.ndarray, Dp: np.ndarray) -> Tuple[float, np.ndarray]:
    """Return (tau_NTS, per-vertex MST rewiring participation vector)."""
    n = D.shape[0]
    m1 = kruskal_mst(D)
    m2 = kruskal_mst(Dp)
    e1 = {(i, j) for _, i, j in m1}
    e2 = {(i, j) for _, i, j in m2}
    c_edges = sorted(e1 | e2)
    sym_diff = e1 ^ e2
    vertex_rewire = np.zeros(n, dtype=np.float64)
    for i, j in sym_diff:
        vertex_rewire[i] += 1.0
        vertex_rewire[j] += 1.0
    if not c_edges:
        return 0.0, vertex_rewire
    mm1 = _minimax(n, m1)
    mm2 = _minimax(n, m2)
    r1 = _midranks(np.array([mm1[i, j] for i, j in c_edges], dtype=np.float64))
    r2 = _midranks(np.array([mm2[i, j] for i, j in c_edges], dtype=np.float64))
    c1, c2 = r1 - np.mean(r1), r2 - np.mean(r2)
    v1, v2 = float(np.dot(c1, c1)), float(np.dot(c2, c2))
    if v1 == 0.0 and v2 == 0.0:
        rho_s = 1.0
    elif v1 == 0.0 or v2 == 0.0:
        rho_s = 0.0
    else:
        rho_s = max(-1.0, min(1.0, float(np.dot(c1, c2) / math.sqrt(v1 * v2))))
    return float(1.0 - rho_s), vertex_rewire


def compute_srtd_lite(D: np.ndarray, Dp: np.ndarray) -> float:
    n = D.shape[0]
    tri = np.triu_indices(n, k=1)
    q1 = float(np.quantile(D[tri], 0.9))
    q2 = float(np.quantile(Dp[tri], 0.9))
    if q1 <= 0.0 or q2 <= 0.0:
        return 0.0
    Dn, Pn = D / q1, Dp / q2
    e_min = kruskal_mst(np.minimum(Dn, Pn))
    e_max = kruskal_mst(np.maximum(Dn, Pn))
    subtree = _UF(n)
    total = 0.0
    for wb, u, v in e_min:
        if subtree.connected(u, v):
            continue
        tmp = subtree.copy()
        for wd, u2, v2 in e_max:
            tmp.union(u2, v2)
            if tmp.connected(u, v):
                if wd > wb:
                    total += float(wd - wb)
                break
        subtree.union(u, v)
    return float(total)


def compute_dlam0(D: np.ndarray, Dp: np.ndarray) -> float:
    grid = np.linspace(0.0, 1.0, 64, dtype=np.float64)

    def _lam(mat: np.ndarray) -> np.ndarray:
        mst = kruskal_mst(mat)
        if not mst:
            return np.zeros((5, 64), dtype=np.float64)
        deaths = np.array([w for w, _, _ in mst], dtype=np.float64)[:, None]
        tents = np.maximum(0.0, np.minimum(grid[None, :], deaths - grid[None, :]))
        ts = np.sort(tents, axis=0)[::-1]
        out = np.zeros((5, 64), dtype=np.float64)
        k = min(5, ts.shape[0])
        out[:k] = ts[:k]
        return out

    return float(landscape_l2_diff(_lam(D), _lam(Dp)))


def lap_log_ratio(v: float, nm: float, tau0: float) -> float:
    return float(math.log((v + tau0) / (nm + tau0)))


# ---------------------------------------------------------------------------
# Spine, ModernBERT-large & Subword Alignment Helpers
# ---------------------------------------------------------------------------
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


def load_modernbert_large() -> Tuple[Any, Any]:
    import torch
    from transformers import AutoModel, AutoTokenizer

    from scripts.colab.common import native_bf16_supported

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if native_bf16_supported() else torch.float16
    if not torch.cuda.is_available():
        dtype = torch.float32
    tok = AutoTokenizer.from_pretrained(MODERNBERT_L_REPO, revision=MODERNBERT_L_REV, use_fast=True)
    try:
        model = AutoModel.from_pretrained(
            MODERNBERT_L_REPO,
            revision=MODERNBERT_L_REV,
            use_safetensors=True,
            reference_compile=False,
            attn_implementation="sdpa",
            torch_dtype=dtype,
        ).to(device)
    except TypeError:
        model = AutoModel.from_pretrained(
            MODERNBERT_L_REPO,
            revision=MODERNBERT_L_REV,
            use_safetensors=True,
            torch_dtype=dtype,
        ).to(device)
    model.eval()
    return model, tok


def align_words(text: str, word_spans: Sequence[Tuple[int, int]], tokenizer: Any, max_length: int = 512) -> Tuple[List[int], List[List[int]]]:
    enc = tokenizer(text, add_special_tokens=True, truncation=True, max_length=max_length, return_offsets_mapping=True)
    ids = [int(x) for x in enc["input_ids"]]
    offsets = enc["offset_mapping"]
    w2t: List[List[int]] = [[] for _ in range(len(word_spans))]
    wi, nw = 0, len(word_spans)
    for tp, (ts, te) in enumerate(offsets):
        if te <= ts:
            continue
        while wi < nw and word_spans[wi][1] <= ts:
            wi += 1
        j = wi
        while j < nw and word_spans[j][0] < te:
            w2t[j].append(tp)
            j += 1
    return ids, w2t


def _word_states(hidden: np.ndarray, w_indices: Sequence[int], w2t: Sequence[Sequence[int]]) -> np.ndarray:
    d = hidden.shape[-1]
    out = np.zeros((len(w_indices), d), dtype=np.float64)
    for k, wi in enumerate(w_indices):
        pos = w2t[wi] if 0 <= wi < len(w2t) else []
        if pos:
            out[k] = hidden[pos].astype(np.float64).mean(axis=0)
    return out


def _hash_sorted(doc_id: str, salt: str, items: Sequence[int]) -> List[int]:
    return sorted(items, key=lambda i: hashlib.sha256(f"{doc_id}|{salt}|{i}".encode("utf-8")).hexdigest())


def _pack_exact(doc_id: str, salt: str, pool: Sequence[int], f_rob: Sequence[int], target: int, tol: int = 1, excl: Optional[set[int]] = None) -> List[int]:
    ex = excl or set()
    ordered = _hash_sorted(doc_id, salt, [i for i in pool if i not in ex]) + _hash_sorted(doc_id, salt, [i for i in pool if i in ex])
    chosen: List[int] = []
    cur = 0
    for idx in ordered:
        f = int(f_rob[idx]) if idx < len(f_rob) else 1
        if cur + f <= target + tol:
            chosen.append(idx)
            cur += f
            if cur >= target:
                break
    if abs(cur - target) > tol:
        dp: Dict[int, List[int]] = {0: []}
        for idx in ordered[:48]:
            f = int(f_rob[idx]) if idx < len(f_rob) else 1
            nxt = {}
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


def _draw_coupled_null_a(
    doc_id: str,
    salt_prefix: str,
    i_c: Sequence[int],
    i_f: Sequence[int],
    m_c: Sequence[int],
    m_f: Sequence[int],
    f_rob: Sequence[int],
    n_draws: int,
    b_sub: int = 10,
) -> List[List[int]]:
    mc_set, mf_set = set(m_c), set(m_f)
    draws: List[List[int]] = []
    for r in range(n_draws):
        c_part = _pack_exact(doc_id, f"{salt_prefix}_C_{r}", i_c, f_rob, target=b_sub // 2, tol=1, excl=mc_set)
        s_c = sum(int(f_rob[i]) if i < len(f_rob) else 1 for i in c_part)
        s_f = max(1, b_sub - s_c)
        f_part = _pack_exact(doc_id, f"{salt_prefix}_F_{r}", i_f, f_rob, target=s_f, tol=0, excl=mf_set)
        draws.append(sorted(c_part + f_part))
    return draws


def _forward_masks(
    model: Any,
    tokenizer: Any,
    text: str,
    word_spans: Sequence[Tuple[int, int]],
    mask_sets: Sequence[Sequence[int]],
    layers: Sequence[int],
) -> Tuple[Dict[int, np.ndarray], List[List[int]]]:
    import torch

    device = next(model.parameters()).device
    mask_id = int(tokenizer.mask_token_id)
    base_ids, w2t = align_words(text, word_spans, tokenizer, max_length=512)
    seq_len = len(base_ids)
    seqs = [list(base_ids)]
    for m_words in mask_sets:
        arr = list(base_ids)
        for w in m_words:
            if 0 <= w < len(w2t):
                for p in w2t[w]:
                    if 0 <= p < seq_len:
                        arr[p] = mask_id
        seqs.append(arr)
    inp = torch.tensor(seqs, dtype=torch.long, device=device)
    with torch.inference_mode():
        out = model(input_ids=inp, attention_mask=torch.ones_like(inp), output_hidden_states=True)
        hs = {L: out.hidden_states[L].float().cpu().numpy() for L in layers}
    return hs, w2t


def _layer_2x2_metrics(
    H_layer: np.ndarray,
    w2t: Sequence[Sequence[int]],
    u_c: Sequence[int],
    u_f: Sequence[int],
    n_null_a: int,
) -> Dict[str, float]:
    """Extract 2x2 coupling matrix A^(l) (a_CC, a_CF, a_FC, a_FF) + Sigma_cross + Gamma_couple + Metric/Centroid."""
    h0_c = _word_states(H_layer[0], u_c, w2t)
    h0_f = _word_states(H_layer[0], u_f, w2t)
    d0_c = kahan_geodesic(h0_c)
    d0_f = kahan_geodesic(h0_f)

    def _eval(seq_idx: int, d0: np.ndarray, h0: np.ndarray, u_idx: Sequence[int]) -> Tuple[float, float, float, float, float]:
        hp = _word_states(H_layer[seq_idx], u_idx, w2t)
        dp = kahan_geodesic(hp)
        nts, _ = compute_nts_m(d0, dp)
        srtd = compute_srtd_lite(d0, dp)
        lam0 = compute_dlam0(d0, dp)
        met = float(np.linalg.norm(d0 - dp, ord="fro") / (np.linalg.norm(d0, ord="fro") + EPS_NORM))
        cent = float(np.linalg.norm(np.mean(hp, axis=0) - np.mean(h0, axis=0)))
        return nts, srtd, lam0, met, cent

    mc_c = _eval(1, d0_c, h0_c, u_c)
    mc_f = _eval(1, d0_f, h0_f, u_f)
    mf_c = _eval(2, d0_c, h0_c, u_c)
    mf_f = _eval(2, d0_f, h0_f, u_f)

    na_c = [_eval(3 + r, d0_c, h0_c, u_c) for r in range(n_null_a)]
    na_f = [_eval(3 + r, d0_f, h0_f, u_f) for r in range(n_null_a)]
    nm_c = [float(np.mean([x[k] for x in na_c])) for k in range(5)]
    nm_f = [float(np.mean([x[k] for x in na_f])) for k in range(5)]

    a_cc_nts = lap_log_ratio(mc_c[0], nm_c[0], TAU0_NTS)
    a_cf_nts = lap_log_ratio(mc_f[0], nm_f[0], TAU0_NTS)
    a_fc_nts = lap_log_ratio(mf_c[0], nm_c[0], TAU0_NTS)
    a_ff_nts = lap_log_ratio(mf_f[0], nm_f[0], TAU0_NTS)

    a_cc_srtd = lap_log_ratio(mc_c[1], nm_c[1], TAU0_SRTD)
    a_cf_srtd = lap_log_ratio(mc_f[1], nm_f[1], TAU0_SRTD)
    a_fc_srtd = lap_log_ratio(mf_c[1], nm_c[1], TAU0_SRTD)
    a_ff_srtd = lap_log_ratio(mf_f[1], nm_f[1], TAU0_SRTD)

    a_cc_lam0 = lap_log_ratio(mc_c[2], nm_c[2], TAU0_LAM)
    a_cf_lam0 = lap_log_ratio(mc_f[2], nm_f[2], TAU0_LAM)
    a_fc_lam0 = lap_log_ratio(mf_c[2], nm_c[2], TAU0_LAM)
    a_ff_lam0 = lap_log_ratio(mf_f[2], nm_f[2], TAU0_LAM)

    return {
        "a_CC_nts": a_cc_nts,
        "a_CF_nts": a_cf_nts,
        "a_FC_nts": a_fc_nts,
        "a_FF_nts": a_ff_nts,
        "sigma_cross_nts": a_fc_nts - a_cf_nts,
        "gamma_couple_nts": 0.5 * (a_cf_nts + a_fc_nts - a_cc_nts - a_ff_nts),
        "sigma_cross_srtd": a_fc_srtd - a_cf_srtd,
        "sigma_cross_lam0": a_fc_lam0 - a_cf_lam0,
        "metric_shear_FC": lap_log_ratio(mf_c[3], nm_c[3], TAU0_SRTD),
        "metric_shear_CF": lap_log_ratio(mc_f[3], nm_f[3], TAU0_SRTD),
        "centroid_FC": mf_c[4] - nm_c[4],
        "centroid_CF": mc_f[4] - nm_f[4],
    }


# ---------------------------------------------------------------------------
# B4.1-B4.2: 28-Layer Depth Sweep + Random-POS Null + No-op<=1e-12 + article_deletion
# ---------------------------------------------------------------------------
def _parse_json_or_list(val: Any) -> List[Any]:
    if val is None or (isinstance(val, float) and math.isnan(val)):
        return []
    if isinstance(val, str):
        return json.loads(val) if val.strip() else []
    return list(val)


_ROBERTA_FAST_TOK_CACHE: Optional[Any] = None


def _get_roberta_fast_tokenizer() -> Any:
    """Lazy-load lightweight fast roberta-large tokenizer (0 weights) for exact f_rob computation."""
    global _ROBERTA_FAST_TOK_CACHE
    if _ROBERTA_FAST_TOK_CACHE is None:
        from transformers import AutoTokenizer

        _ROBERTA_FAST_TOK_CACHE = AutoTokenizer.from_pretrained(
            ROBERTA_L_REPO, revision=ROBERTA_L_REV, use_fast=True
        )
    return _ROBERTA_FAST_TOK_CACHE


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


def _extract_row_partition(
    row: Any,
    txt: str,
    tokenizer: Any,
    *,
    rob_tokenizer: Optional[Any] = None,
    rob_f_cache: Optional[Dict[str, int]] = None,
) -> Dict[str, Any]:
    word_spans = _parse_json_or_list(row.get("token_spans_json", row.get("word_spans_json", row.get("word_spans"))))
    u_c = [int(x) for x in _parse_json_or_list(row.get("U_C_idx_json", row.get("U_C_idx")))]
    u_f = [int(x) for x in _parse_json_or_list(row.get("U_F_idx_json", row.get("U_F_idx")))]
    m_c = [int(x) for x in _parse_json_or_list(row.get("M_C_idx_json", row.get("M_C_idx")))]
    m_f = [int(x) for x in _parse_json_or_list(row.get("M_F_idx_json", row.get("M_F_idx")))]
    null_a = [[int(x) for x in d] for d in _parse_json_or_list(row.get("NullA_idx_json", row.get("NullA_idx")))]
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
    f_rob = [int(x) for x in _parse_json_or_list(row.get("f_rob_json", row.get("f_rob")))]
    if not f_rob:
        rtok = rob_tokenizer if rob_tokenizer is not None else _get_roberta_fast_tokenizer()
        f_rob = compute_word_f_rob(txt, word_spans, rtok, cache=rob_f_cache)
    return {
        "word_spans": word_spans,
        "f_rob": f_rob,
        "u_c": u_c,
        "u_f": u_f,
        "i_c": i_c,
        "i_f": i_f,
        "m_c": m_c,
        "m_f": m_f,
        "null_a": null_a,
    }


def _select_depth_subset(manifest_df: Any, n_target: int, seed: int) -> Any:
    import pandas as pd

    if len(manifest_df) == 0 or n_target <= 0:
        return manifest_df.iloc[0:0].copy().reset_index(drop=True)

    atk_col = "attack" if "attack" in manifest_df.columns else "attack_type"
    atk = manifest_df.get(atk_col, pd.Series("", index=manifest_df.index)).astype(str).str.lower()
    art_cap = n_target // 2

    # 1) Restrict paired_art strictly to attack in {"article_deletion", "none"}, capped at n_target // 2
    art_del = manifest_df[atk == "article_deletion"]
    comp_ids = set(art_del["component_id"].astype(str)) if "component_id" in manifest_df.columns else set()
    if comp_ids:
        paired_art_all = manifest_df[
            manifest_df["component_id"].astype(str).isin(comp_ids) & atk.isin(["article_deletion", "none"])
        ]
    else:
        paired_art_all = manifest_df.iloc[0:0]

    if len(paired_art_all) > art_cap and art_cap > 0:
        rng = np.random.default_rng(seed)
        cids_sorted = sorted(paired_art_all["component_id"].astype(str).unique().tolist())
        perm = rng.permutation(len(cids_sorted))
        picked_frames = []
        picked_n = 0
        for p_idx in perm:
            cid = cids_sorted[int(p_idx)]
            grp = paired_art_all[paired_art_all["component_id"].astype(str) == cid]
            if picked_n + len(grp) <= art_cap:
                picked_frames.append(grp)
                picked_n += len(grp)
            if picked_n >= art_cap:
                break
        if picked_frames:
            paired_art = pd.concat(picked_frames, ignore_index=True)
        else:
            paired_art = paired_art_all.sample(n=min(art_cap, len(paired_art_all)), random_state=seed)
    else:
        paired_art = paired_art_all.copy()

    # 2) Fill remaining quota (>= n_target // 2) with class-balanced (50% human / 50% AI) across eval_raid + eval_ood
    used_ids = set(paired_art["doc_id"].astype(str))
    rem_all = manifest_df[~manifest_df["doc_id"].astype(str).isin(used_ids)]
    need = max(0, n_target - len(paired_art))

    extra_parts = []
    if need > 0 and len(rem_all) > 0:
        if "split" in rem_all.columns:
            eval_pool = rem_all[rem_all["split"].astype(str).isin(["eval_raid", "eval_ood"])]
        else:
            eval_pool = rem_all
        eval_ids = set(eval_pool["doc_id"].astype(str))
        fallback_pool = rem_all[~rem_all["doc_id"].astype(str).isin(eval_ids)]

        def _take_class(pool_primary: Any, pool_fallback: Any, cls_val: int, k_want: int, rs: int) -> Any:
            if k_want <= 0:
                return manifest_df.iloc[0:0]
            p1 = pool_primary[pool_primary["is_ai"].astype(int) == cls_val]
            taken1 = p1.sample(n=min(k_want, len(p1)), random_state=rs) if len(p1) > 0 else manifest_df.iloc[0:0]
            rem_k = k_want - len(taken1)
            if rem_k > 0 and len(pool_fallback) > 0:
                p2 = pool_fallback[pool_fallback["is_ai"].astype(int) == cls_val]
                taken2 = p2.sample(n=min(rem_k, len(p2)), random_state=rs + 1) if len(p2) > 0 else manifest_df.iloc[0:0]
                return pd.concat([taken1, taken2], ignore_index=True)
            return taken1

        if "is_ai" in rem_all.columns:
            n_h_want = (need + 1) // 2
            n_a_want = need - n_h_want
            h_take = _take_class(eval_pool, fallback_pool, 0, n_h_want, seed)
            a_take = _take_class(eval_pool, fallback_pool, 1, n_a_want, seed + 17)
            extra_parts.extend([h_take, a_take])
            taken_ids = set(h_take["doc_id"].astype(str)) | set(a_take["doc_id"].astype(str))
            still_need = need - len(taken_ids)
            if still_need > 0:
                leftover_eval = eval_pool[~eval_pool["doc_id"].astype(str).isin(taken_ids)]
                leftover_any = rem_all[~rem_all["doc_id"].astype(str).isin(taken_ids)]
                src_pool = leftover_eval if len(leftover_eval) >= still_need else leftover_any
                if len(src_pool) > 0:
                    extra_parts.append(src_pool.sample(n=min(still_need, len(src_pool)), random_state=seed + 31))
        else:
            src_pool = eval_pool if len(eval_pool) >= need else rem_all
            extra_parts.append(src_pool.sample(n=min(need, len(src_pool)), random_state=seed))

    sub = pd.concat([paired_art] + extra_parts, ignore_index=True) if extra_parts else paired_art
    return sub.drop_duplicates(subset=["doc_id"]).sort_values("doc_id").reset_index(drop=True)


def run_b4_1_2_depth_and_dissection(cfg: Dict[str, Any], started_at: float) -> Path:
    import pandas as pd

    burst_id = cfg["burst_id"]
    shard_idx = cfg["shard_idx"]
    num_shards = cfg["num_shards"]
    stage_dir = cfg["repo_out"] / "results" / "stage4"
    depth_path = stage_dir / f"depth_sweep_shard_{shard_idx}.parquet"
    rand_path = stage_dir / f"random_pos_null_shard_{shard_idx}.parquet"
    art_path = stage_dir / f"article_deletion_dissection_shard_{shard_idx}.parquet"
    manifest_path = cfg["repo_out"] / "manifests" / f"{burst_id}.json"

    if depth_path.exists() and rand_path.exists() and manifest_path.exists() and not cfg["force"]:
        print(f"[{burst_id}] Depth sweep shard already completed; skipping.")
        return manifest_path

    manifest_df, text_map = load_spine(cfg)
    sub_df = _select_depth_subset(manifest_df, cfg["depth_subset_n"], cfg["seed"])
    n = len(sub_df)
    shard_df = sub_df.iloc[(n * shard_idx) // num_shards : (n * (shard_idx + 1)) // num_shards].reset_index(drop=True)

    clean_hf_cache(min_free_gib=cfg["min_free_gib"], force=False)
    model, tok = load_modernbert_large()

    depth_rows: List[Dict[str, Any]] = []
    rand_rows: List[Dict[str, Any]] = []
    art_rows: List[Dict[str, Any]] = []
    max_noop_delta = 0.0
    noop_checked_layers = 0
    rob_f_cache: Dict[str, int] = {}

    for doc_i, (_, row) in enumerate(shard_df.iterrows()):
        did = str(row["doc_id"])
        txt = text_map[did]
        rp = _extract_row_partition(row, txt, tok, rob_f_cache=rob_f_cache)
        word_spans = rp["word_spans"]
        f_rob = rp["f_rob"]
        u_c = rp["u_c"]
        u_f = rp["u_f"]
        m_c = rp["m_c"]
        m_f = rp["m_f"]
        null_a = rp["null_a"]
        i_c = rp["i_c"]
        i_f = rp["i_f"]

        # Real POS partition: 28-layer sweep
        hs_real, w2t = _forward_masks(model, tok, txt, word_spans, [m_c, m_f] + null_a, ALL_28_LAYERS)

        # Mandatory No-op (M = empty) sanity check (<= 1e-12) on first 5 docs of shard across all 28 layers
        if doc_i < 5:
            for L in ALL_28_LAYERS:
                h0 = _word_states(hs_real[L][0], u_c, w2t)
                d0 = kahan_geodesic(h0)
                t_nts, _ = compute_nts_m(d0, d0)
                t_srtd = compute_srtd_lite(d0, d0)
                t_lam0 = compute_dlam0(d0, d0)
                max_noop_delta = max(max_noop_delta, abs(t_nts), abs(t_srtd), abs(t_lam0))
                noop_checked_layers += 1

        atk_val = str(row.get("attack", row.get("attack_type", "")))
        is_art_del_pair = "article_deletion" in atk_val.lower() or str(row.get("split", "")) == "eval_raid"
        for L in ALL_28_LAYERS:
            m2 = _layer_2x2_metrics(hs_real[L], w2t, u_c, u_f, len(null_a))
            rec = {
                "doc_id": did,
                "component_id": str(row.get("component_id", "")),
                "split": str(row.get("split", "")),
                "attack": atk_val,
                "is_ai": int(row.get("is_ai", 0)),
                "layer": int(L),
                **m2,
            }
            depth_rows.append(rec)
            if is_art_del_pair:
                art_rows.append(rec)

        # Random-POS Bipartition Null: permute C/F labels preserving exact (|C|, |F|) counts
        all_cf = sorted(set(u_c) | set(u_f) | set(i_c) | set(i_f))
        n_c_tot = len(set(u_c) | set(i_c))
        if len(all_cf) >= n_c_tot + 28 and n_c_tot >= 28:
            perm = _hash_sorted(did, f"rand_pos_{cfg['seed']}", all_cf)
            c_rand = sorted(perm[:n_c_tot])
            f_rand = sorted(perm[n_c_tot:])
            uc_r = sorted(_hash_sorted(did, "rand_UC", c_rand)[:16])
            uf_r = sorted(_hash_sorted(did, "rand_UF", f_rand)[:16])
            ic_r = [w for w in c_rand if w not in set(uc_r) and (w >= len(f_rob) or int(f_rob[w]) <= 4)]
            if_r = [w for w in f_rand if w not in set(uf_r) and (w >= len(f_rob) or int(f_rob[w]) <= 4)]
            if len(ic_r) >= 10 and len(if_r) >= 10:
                mc_r = _pack_exact(did, "rand_MC", ic_r, f_rob, target=10, tol=1)
                mf_r = _pack_exact(did, "rand_MF", if_r, f_rob, target=10, tol=1)
                na_r = _draw_coupled_null_a(did, "rand_NA", ic_r, if_r, mc_r, mf_r, f_rob, n_draws=6)
                hs_rand, _ = _forward_masks(model, tok, txt, word_spans, [mc_r, mf_r] + na_r, ALL_28_LAYERS)
                for L in ALL_28_LAYERS:
                    mr = _layer_2x2_metrics(hs_rand[L], w2t, uc_r, uf_r, len(na_r))
                    rand_rows.append(
                        {
                            "doc_id": did,
                            "is_ai": int(row.get("is_ai", 0)),
                            "layer": int(L),
                            **mr,
                        }
                    )

    unload_cuda_objects(model, tok)
    cache_stats = clean_hf_cache(min_free_gib=cfg["min_free_gib"], force=False)

    if max_noop_delta > 1e-12:
        raise RuntimeError(f"NO-OP SANITY CHECK FAILED: max_noop_delta={max_noop_delta:.3e} > 1e-12")

    atomic_write_parquet(pd.DataFrame(depth_rows), depth_path, repo_safe=True)
    atomic_write_parquet(pd.DataFrame(rand_rows), rand_path, repo_safe=True)
    artifacts: List[Tuple[str, Path, str]] = [
        (f"depth_sweep_shard_{shard_idx}", depth_path, "repo"),
        (f"random_pos_null_shard_{shard_idx}", rand_path, "repo"),
    ]
    if art_rows:
        atomic_write_parquet(pd.DataFrame(art_rows), art_path, repo_safe=True)
        artifacts.append((f"article_deletion_shard_{shard_idx}", art_path, "repo"))

    # Auto-merge shards when all shards exist
    merged = False
    d_shards = [stage_dir / f"depth_sweep_shard_{i}.parquet" for i in range(num_shards)]
    r_shards = [stage_dir / f"random_pos_null_shard_{i}.parquet" for i in range(num_shards)]
    if all(p.exists() for p in d_shards) and all(p.exists() for p in r_shards):
        full_d = pd.concat([pd.read_parquet(p) for p in d_shards], ignore_index=True)
        full_r = pd.concat([pd.read_parquet(p) for p in r_shards], ignore_index=True)
        dm_p = stage_dir / "depth_sweep_28layers.parquet"
        rm_p = stage_dir / "random_pos_null_28layers.parquet"
        atomic_write_parquet(full_d, dm_p, repo_safe=True)
        atomic_write_parquet(full_r, rm_p, repo_safe=True)
        artifacts.extend([("depth_sweep_28layers", dm_p, "repo"), ("random_pos_null_28layers", rm_p, "repo")])
        a_shards = [stage_dir / f"article_deletion_dissection_shard_{i}.parquet" for i in range(num_shards)]
        if all(p.exists() for p in a_shards):
            full_a = pd.concat([pd.read_parquet(p) for p in a_shards], ignore_index=True)
            am_p = stage_dir / "article_deletion_dissection.parquet"
            atomic_write_parquet(full_a, am_p, repo_safe=True)
            artifacts.append(("article_deletion_dissection", am_p, "repo"))
        merged = True

    return write_burst_manifest(
        cfg["repo_out"],
        burst_id,
        started_at,
        metadata={
            "shard_idx": shard_idx,
            "num_shards": num_shards,
            "docs_in_shard": len(shard_df),
            "layers_swept": list(ALL_28_LAYERS),
            "noop_max_abs_delta": float(max_noop_delta),
            "noop_checked_layer_instances": int(noop_checked_layers),
            "noop_passed_1e_12": bool(max_noop_delta <= 1e-12),
            "merged": merged,
            "cache_cleanup": cache_stats,
        },
        artifacts=artifacts,
    )


# ---------------------------------------------------------------------------
# B4.3: R = 12 Null-A Repeats & Q = 3 Independent Observer Cloud Seeds
# ---------------------------------------------------------------------------
def run_b4_3_stability(cfg: Dict[str, Any], started_at: float) -> Path:
    import pandas as pd

    burst_id = "B4.3"
    stage_dir = cfg["repo_out"] / "results" / "stage4"
    out_path = stage_dir / "stability_r12_q3.parquet"
    summary_path = stage_dir / "stability_summary.json"
    manifest_path = cfg["repo_out"] / "manifests" / f"{burst_id}.json"

    if out_path.exists() and summary_path.exists() and manifest_path.exists() and not cfg["force"]:
        print(f"[{burst_id}] Stability probe already completed; skipping.")
        return manifest_path

    manifest_df, text_map = load_spine(cfg)
    sub_df = manifest_df.sample(n=min(cfg["stability_subset_n"], len(manifest_df)), random_state=cfg["seed"]).sort_values("doc_id").reset_index(drop=True)

    clean_hf_cache(min_free_gib=cfg["min_free_gib"], force=False)
    model, tok = load_modernbert_large()

    rows: List[Dict[str, Any]] = []
    r_grid = (2, 4, 6, 8, 12)
    rob_f_cache: Dict[str, int] = {}

    for _, row in sub_df.iterrows():
        did = str(row["doc_id"])
        txt = text_map[did]
        rp = _extract_row_partition(row, txt, tok, rob_f_cache=rob_f_cache)
        word_spans = rp["word_spans"]
        f_rob = rp["f_rob"]
        u_c0 = rp["u_c"]
        u_f0 = rp["u_f"]
        i_c0 = rp["i_c"]
        i_f0 = rp["i_f"]
        m_c0 = rp["m_c"]
        m_f0 = rp["m_f"]

        # Part A: R = 12 coupled 50/50 Null-A repeats on canonical observer cloud (q = 0)
        na12 = _draw_coupled_null_a(did, "stab_r12", i_c0, i_f0, m_c0, m_f0, f_rob, n_draws=12)
        hs_r12, w2t = _forward_masks(model, tok, txt, word_spans, [m_c0, m_f0] + na12, PRIMARY_LAYERS)

        rec: Dict[str, Any] = {"doc_id": did, "is_ai": int(row.get("is_ai", 0))}
        for r_val in r_grid:
            sig_vals = []
            for L in PRIMARY_LAYERS:
                m2 = _layer_2x2_metrics(hs_r12[L], w2t, u_c0, u_f0, r_val)
                sig_vals.append(m2["sigma_cross_nts"])
            rec[f"sigma_cross_nts_R{r_val}"] = float(np.mean(sig_vals))

        # Part B: Q = 3 independent observer cloud seeds (q = 0, 1, 2)
        c_all = sorted(set(u_c0) | set(i_c0))
        f_all = sorted(set(u_f0) | set(i_f0))
        rec["sigma_cross_nts_Q0"] = rec["sigma_cross_nts_R6"]
        for q in (1, 2):
            uc_q = sorted(_hash_sorted(did, f"obs_Q{q}_C", c_all)[:16])
            uf_q = sorted(_hash_sorted(did, f"obs_Q{q}_F", f_all)[:16])
            ic_q = [w for w in c_all if w not in set(uc_q) and (w >= len(f_rob) or int(f_rob[w]) <= 4)]
            if_q = [w for w in f_all if w not in set(uf_q) and (w >= len(f_rob) or int(f_rob[w]) <= 4)]
            if len(ic_q) >= 10 and len(if_q) >= 10:
                mc_q = _pack_exact(did, f"obs_Q{q}_MC", ic_q, f_rob, target=10, tol=1)
                mf_q = _pack_exact(did, f"obs_Q{q}_MF", if_q, f_rob, target=10, tol=1)
                na_q = _draw_coupled_null_a(did, f"obs_Q{q}_NA", ic_q, if_q, mc_q, mf_q, f_rob, n_draws=6)
                hs_q, _ = _forward_masks(model, tok, txt, word_spans, [mc_q, mf_q] + na_q, PRIMARY_LAYERS)
                rec[f"sigma_cross_nts_Q{q}"] = float(
                    np.mean([_layer_2x2_metrics(hs_q[L], w2t, uc_q, uf_q, 6)["sigma_cross_nts"] for L in PRIMARY_LAYERS])
                )
            else:
                rec[f"sigma_cross_nts_Q{q}"] = float("nan")
        rows.append(rec)

    unload_cuda_objects(model, tok)
    cache_stats = clean_hf_cache(min_free_gib=cfg["min_free_gib"], force=False)

    df = pd.DataFrame(rows)
    atomic_write_parquet(df, out_path, repo_safe=True)

    def _corr(a: np.ndarray, b: np.ndarray) -> float:
        mask = np.isfinite(a) & np.isfinite(b)
        if np.sum(mask) < 3:
            return float("nan")
        x, y = a[mask] - np.mean(a[mask]), b[mask] - np.mean(b[mask])
        d = math.sqrt(float(np.dot(x, x) * np.dot(y, y)))
        return float(np.dot(x, y) / d) if d > 1e-12 else 0.0

    r_conv = {}
    ref_r12 = df["sigma_cross_nts_R12"].to_numpy(dtype=np.float64)
    for r_val in r_grid:
        cur = df[f"sigma_cross_nts_R{r_val}"].to_numpy(dtype=np.float64)
        r_conv[f"R{r_val}_vs_R12"] = {
            "pearson_r": round(_corr(cur, ref_r12), 4),
            "mae": round(float(np.nanmean(np.abs(cur - ref_r12))), 5),
        }

    q0 = df["sigma_cross_nts_Q0"].to_numpy(dtype=np.float64)
    q1 = df["sigma_cross_nts_Q1"].to_numpy(dtype=np.float64)
    q2 = df["sigma_cross_nts_Q2"].to_numpy(dtype=np.float64)
    q_stab = {
        "Q0_Q1_pearson": round(_corr(q0, q1), 4),
        "Q0_Q2_pearson": round(_corr(q0, q2), 4),
        "Q1_Q2_pearson": round(_corr(q1, q2), 4),
    }

    summary = {
        "rows": len(df),
        "layers": list(PRIMARY_LAYERS),
        "r_convergence": r_conv,
        "q_observer_seed_stability": q_stab,
        "cache_cleanup": cache_stats,
    }
    atomic_write_json(summary, summary_path)

    return write_burst_manifest(
        cfg["repo_out"],
        burst_id,
        started_at,
        metadata=summary,
        artifacts=[
            ("stability_r12_q3", out_path, "repo"),
            ("stability_summary", summary_path, "repo"),
        ],
    )


# ---------------------------------------------------------------------------
# B4.4: TOPOSHEAR + LAPD/CPD Complementarity & EASE Per-Token/Per-Layer Dissection
# ---------------------------------------------------------------------------
def _binary_auroc(y: np.ndarray, s: np.ndarray) -> float:
    mask = np.isfinite(s)
    y, s = y[mask], s[mask]
    pos = s[y == 1]
    neg = s[y == 0]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    ranks = _midranks(s)
    n1, n0 = len(pos), len(neg)
    return float((np.sum(ranks[y == 1]) - n1 * (n1 + 1) / 2.0) / (n1 * n0))


def _resolve_result_path(cfg: Dict[str, Any], *rel_candidates: str) -> Optional[Path]:
    """Search [repo_out/results/..., repo_dir/results/...] so fresh Colab bursts find prior stage outputs."""
    search_roots = [cfg["repo_out"] / "results", cfg["repo_dir"] / "results"]
    for rel in rel_candidates:
        for root in search_roots:
            cand = root / rel
            if cand.exists():
                return cand
    return None


def run_b4_4_complementarity_and_ease(cfg: Dict[str, Any], started_at: float) -> Path:
    import pandas as pd
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler

    burst_id = "B4.4"
    stage_dir = cfg["repo_out"] / "results" / "stage4"
    dissect_path = stage_dir / "ease_token_layer_dissection.parquet"
    summary_path = stage_dir / "complementarity_summary.json"
    manifest_path = cfg["repo_out"] / "manifests" / f"{burst_id}.json"

    if dissect_path.exists() and summary_path.exists() and manifest_path.exists() and not cfg["force"]:
        print(f"[{burst_id}] Complementarity & EASE dissection already completed; skipping.")
        return manifest_path

    manifest_df, text_map = load_spine(cfg)

    # Part A: Live per-token & per-layer (l=1..28) EASE vs clean dissection on ModernBERT-large
    atk_col = "attack" if "attack" in manifest_df.columns else "attack_type"
    mod_col = "model" if "model" in manifest_df.columns else "model_family"
    clean_ease_mask = manifest_df.get(atk_col, pd.Series("", index=manifest_df.index)).astype(str).isin(["clean", "none", "ease"]) & (
        manifest_df.get(mod_col, pd.Series("", index=manifest_df.index)).astype(str).isin(["qwen3-8b", "olmo3-7b"])
    )
    ease_df = manifest_df[clean_ease_mask].sort_values("doc_id").head(cfg["ease_subset_n"]).reset_index(drop=True)
    if len(ease_df) == 0:
        ease_df = manifest_df.head(min(100, len(manifest_df))).reset_index(drop=True)

    clean_hf_cache(min_free_gib=cfg["min_free_gib"], force=False)
    model, tok = load_modernbert_large()

    dissect_rows: List[Dict[str, Any]] = []
    rob_f_cache: Dict[str, int] = {}
    for _, row in ease_df.iterrows():
        did = str(row["doc_id"])
        txt = text_map[did]
        rp = _extract_row_partition(row, txt, tok, rob_f_cache=rob_f_cache)
        word_spans = rp["word_spans"]
        u_c = rp["u_c"]
        u_f = rp["u_f"]
        m_c = rp["m_c"]
        m_f = rp["m_f"]
        null_a = rp["null_a"]

        hs, w2t = _forward_masks(model, tok, txt, word_spans, [m_c, m_f] + null_a, ALL_28_LAYERS)
        for L in ALL_28_LAYERS:
            m2 = _layer_2x2_metrics(hs[L], w2t, u_c, u_f, len(null_a))
            # Per-token displacement & MST rewiring under M_F on U_C vs under M_C on U_F
            h0_c = _word_states(hs[L][0], u_c, w2t)
            h_mf_c = _word_states(hs[L][2], u_c, w2t)
            h0_f = _word_states(hs[L][0], u_f, w2t)
            h_mc_f = _word_states(hs[L][1], u_f, w2t)
            _, rewire_c = compute_nts_m(kahan_geodesic(h0_c), kahan_geodesic(h_mf_c))
            _, rewire_f = compute_nts_m(kahan_geodesic(h0_f), kahan_geodesic(h_mc_f))
            tok_disp_c = np.linalg.norm(h_mf_c - h0_c, axis=1)
            tok_disp_f = np.linalg.norm(h_mc_f - h0_f, axis=1)
            dissect_rows.append(
                {
                    "doc_id": did,
                    "model": str(row.get(mod_col, "")),
                    "attack": str(row.get(atk_col, "")),
                    "is_ai": int(row.get("is_ai", 0)),
                    "layer": int(L),
                    "uc_mean_tok_disp_under_MF": float(np.mean(tok_disp_c)),
                    "uc_max_tok_disp_under_MF": float(np.max(tok_disp_c)),
                    "uf_mean_tok_disp_under_MC": float(np.mean(tok_disp_f)),
                    "uc_mean_mst_rewire_under_MF": float(np.mean(rewire_c)),
                    "uf_mean_mst_rewire_under_MC": float(np.mean(rewire_f)),
                    **m2,
                }
            )

    unload_cuda_objects(model, tok)
    cache_stats = clean_hf_cache(min_free_gib=cfg["min_free_gib"], force=False)
    atomic_write_parquet(pd.DataFrame(dissect_rows), dissect_path, repo_safe=True)

    # Part B: Locked 2-feature calib-fit fusion [frozen TOPOSHEAR logit, LAPD/CPD] vs matched-capacity controls
    comp_results: Dict[str, Any] = {"available": False}
    mb_path = _resolve_result_path(cfg, "stage2/modernbert-large_mask.parquet")
    q_path = _resolve_result_path(cfg, "stage1_5/qwen25_1p5b_scores.parquet")
    cpd_path = _resolve_result_path(cfg, "stage1_5/qwen25_1p5b_cpd_k1.parquet")
    f7_path = _resolve_result_path(cfg, "stage3/falcon7b_scores.parquet")

    if mb_path is not None and (q_path is not None or f7_path is not None):
        mb_df = pd.read_parquet(mb_path)
        meta_cols = [c for c in ("doc_id", "split", "source", atk_col, "is_ai") if c in manifest_df.columns]
        df = manifest_df[meta_cols].merge(mb_df, on="doc_id", how="inner")
        if q_path is not None:
            df = df.merge(pd.read_parquet(q_path), on="doc_id", how="inner")
        if cpd_path is not None and "cpd_k1_base" not in df.columns:
            df = df.merge(pd.read_parquet(cpd_path)[["doc_id", "cpd_k1_base"]], on="doc_id", how="left")
        if f7_path is not None:
            f7_df = pd.read_parquet(f7_path)
            f7_cols = ["doc_id"] + [c for c in ("falcon7b_lapd_std", "falcon7b_cpd_k1") if c in f7_df.columns and c not in df.columns]
            if len(f7_cols) > 1:
                df = df.merge(f7_df[f7_cols], on="doc_id", how="left")

        topo_cols = [c for c in mb_df.columns if c.startswith(("w1_l", "w2_l", "w3_l", "w4_l", "delta_eta0_l", "delta_rho_lam1_l"))]
        cent_cols = [c for c in mb_df.columns if c.startswith("r_cent_l")]
        met_cols = [c for c in mb_df.columns if c.startswith("delta_met_l")]

        dev = df[df["split"].astype(str) == "dev_fit"]
        cal = df[df["split"].astype(str) == "calib"]
        if len(dev) >= 20 and len(cal) >= 20 and topo_cols:
            def _fit_frozen_logit(cols: List[str]) -> np.ndarray:
                pipe = Pipeline([("sc", StandardScaler()), ("lr", LogisticRegression(C=1.0, max_iter=1000))])
                pipe.fit(dev[cols].fillna(0.0).to_numpy(), dev["is_ai"].astype(int).to_numpy())
                return pipe.decision_function(df[cols].fillna(0.0).to_numpy()).astype(np.float64)

            df["frozen_topo_logit"] = _fit_frozen_logit(topo_cols)
            df["frozen_cent_logit"] = _fit_frozen_logit(cent_cols) if cent_cols else 0.0
            df["frozen_met_logit"] = _fit_frozen_logit(met_cols) if met_cols else 0.0

            cal_mask = (df["split"].astype(str) == "calib").to_numpy()
            cal_y = df.loc[cal_mask, "is_ai"].astype(int).to_numpy()
            cal_nat_h = cal_mask & (df["is_ai"].astype(int).to_numpy() == 0)

            fusion_table: Dict[str, Any] = {}
            one_d_candidates = ("lapd_std_qwen1p5", "cpd_k1_base", "falcon7b_lapd_std", "falcon7b_cpd_k1")
            for one_d_col in [c for c in one_d_candidates if c in df.columns]:
                scores_map: Dict[str, np.ndarray] = {"1d_only": df[one_d_col].fillna(0.0).to_numpy(dtype=np.float64)}
                for tag, f_col in (
                    ("topo_plus_1d", "frozen_topo_logit"),
                    ("cent_plus_1d", "frozen_cent_logit"),
                    ("met_plus_1d", "frozen_met_logit"),
                ):
                    X_pair = df[[f_col, one_d_col]].fillna(0.0).to_numpy(dtype=np.float64)
                    fuse_lr = Pipeline([("sc", StandardScaler()), ("lr", LogisticRegression(C=1.0, max_iter=1000))])
                    fuse_lr.fit(X_pair[cal_mask], cal_y)
                    scores_map[tag] = fuse_lr.decision_function(X_pair).astype(np.float64)

                # Evaluate on eval_raid, EASE, paraphrase
                eval_subsets = {
                    "eval_raid": (df["split"].astype(str) == "eval_raid").to_numpy(),
                    "eval_ease": (
                        (df[atk_col].astype(str) == "ease") | ((df["split"].astype(str) == "eval_raid") & (df["is_ai"].astype(int) == 0))
                    ).to_numpy(),
                    "eval_paraphrase": (
                        (df[atk_col].astype(str) == "paraphrase") | ((df["split"].astype(str) == "eval_raid") & (df["is_ai"].astype(int) == 0))
                    ).to_numpy(),
                }
                per_1d: Dict[str, Any] = {}
                for sub_name, smask in eval_subsets.items():
                    if not np.any(smask):
                        continue
                    sub_y = df.loc[smask, "is_ai"].astype(int).to_numpy()
                    sub_res = {}
                    for m_name, sc_vec in scores_map.items():
                        tau1 = float(np.quantile(sc_vec[cal_nat_h], 0.99)) if np.any(cal_nat_h) else 0.0
                        pos_sc = sc_vec[smask][sub_y == 1]
                        tpr1 = float((pos_sc >= tau1).mean()) if len(pos_sc) else float("nan")
                        sub_res[m_name] = {
                            "auroc": round(_binary_auroc(sub_y, sc_vec[smask]), 4),
                            "tpr1": round(tpr1, 4),
                        }
                    per_1d[sub_name] = sub_res
                fusion_table[one_d_col] = per_1d
            comp_results = {
                "available": True,
                "resolved_inputs": {
                    "modernbert_mask": str(mb_path.name),
                    "qwen_scores": str(q_path.name) if q_path is not None else None,
                    "qwen_cpd": str(cpd_path.name) if cpd_path is not None else None,
                    "falcon7b_scores": str(f7_path.name) if f7_path is not None else None,
                },
                "topo_feature_dim": len(topo_cols),
                "fusion_results": fusion_table,
            }

    summary = {
        "ease_dissection_rows": len(dissect_rows),
        "ease_docs_analyzed": len(ease_df),
        "complementarity": comp_results,
        "cache_cleanup": cache_stats,
    }
    atomic_write_json(summary, summary_path)

    return write_burst_manifest(
        cfg["repo_out"],
        burst_id,
        started_at,
        metadata=summary,
        artifacts=[
            ("ease_token_layer_dissection", dissect_path, "repo"),
            ("complementarity_summary", summary_path, "repo"),
        ],
    )


def main(argv: Optional[Sequence[str]] = None) -> int:
    started_at = time.time()
    cfg = parse_runtime_config(argv)
    b = cfg["burst_id"]
    if b in ("B4.1", "B4.2"):
        manifest = run_b4_1_2_depth_and_dissection(cfg, started_at)
    elif b == "B4.3":
        manifest = run_b4_3_stability(cfg, started_at)
    elif b == "B4.4":
        manifest = run_b4_4_complementarity_and_ease(cfg, started_at)
    else:
        raise ValueError(f"Unhandled burst_id={b}")
    print(f"[{b}] Completed -> {manifest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
