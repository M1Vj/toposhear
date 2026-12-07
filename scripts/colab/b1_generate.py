#!/usr/bin/env python3
"""Stage 1 Colab Burst Runner (B1.1-B1.7) for TOPOSHEAR.

Native HuggingFace ``generate()`` ONLY (zero vLLM) with ~10% over-generation /
retry buffers across B1.1-B1.7:
  - B1.1: Qwen/Qwen3-8B (b968826d9c46), enable_thinking=False + strip <think>.
  - B1.2: allenai/OLMo-3-7B-Instruct (6e5971d9eba4), transformers>=4.57.1,
          explicit prose system role.
  - B1.3: ibm-granite/granite-3.3-8b-instruct (51dd4bc2ade4), thinking=False
          + strip <think>.
  - B1.4: Sequential mistralai/Mistral-7B-Instruct-v0.3 (c170c708c41d,
          ignore_patterns=["consolidated.safetensors"]) -> unload ->
          HuggingFaceTB/SmolLM3-3B (a07cc9a04f16, enable_thinking=False / /no_think).
  - B1.5: Real decoding-time EASE on Qwen/Qwen3-8B using
          toposhear.baselines.make_torch_ease_logits_processor() with exact
          (20, 1.0, 2.0, 0.5, 137.0, 19.0) and double-temperature guard.
  - B1.6: Real decoding-time EASE on allenai/OLMo-3-7B-Instruct with explicit
          prose system role + exact EASE processor + double-temperature guard.
  - B1.7: Sequential Mistral-7B-Instruct-v0.3 + SmolLM3-3B generating 200
          cross-family paraphrases, 100 lex-sub attacks, and 200 paired 2D
          AI-edited human controls (1-to-1 matched to 200 held-out Slice-3
          originals), verified via BAAI/bge-base-en-v1.5 (a5beb1e3e68b,
          use_safetensors=True, cosine >= 0.80), followed by pinned
          spacy==3.8.18 + en_core_web_sm + lightweight ModernBERT-large /
          RoBERTa-large / DeBERTa-v3-large tokenizers for 480/508 clip,
          f_rob<=4 & f_mod<=4, |C|,|F|>=28, U_C/U_F/M_C/M_F/NullA packing,
          emitting Phase-2 text-free repo/data/spine_manifest.parquet (7,600)
          and out-of-repo cache/spine_v1.parquet (7,600, Zstd).

Dual-mode execution: Colab IPython stream_exec (optional burst_config.json or
TOPOSHEAR_* env vars) AND standalone CLI via argparse.parse_known_args().
Zero raw text ever enters OUT_DIR / "repo".
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import inspect
import json
import math
import os
import platform
import re
import shutil
import subprocess
import sys
import time
import unicodedata
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

# ---------------------------------------------------------------------------
# Path bootstrap & HF transfer defaults (Colab & standalone CLI)
# ---------------------------------------------------------------------------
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

# ---------------------------------------------------------------------------
# Pinned Stage-1 Constants & HF Revisions
# ---------------------------------------------------------------------------
VALID_BURST_IDS = ("B1.1", "B1.2", "B1.3", "B1.4", "B1.5", "B1.6", "B1.7")
MAX_REPO_ARTIFACT_BYTES = 10 * 1024 * 1024  # 10 MiB hard ceiling
MIN_7B_8B_VRAM_GIB = 18.0

MODEL_SPECS: Dict[str, Dict[str, Any]] = {
    "qwen3-8b": {
        "repo_id": "Qwen/Qwen3-8B",
        "revision": "b968826d9c46",
        "ignore_patterns": ["*.bin", "*.onnx", "onnx/*"],
        "thinking_mode": "qwen3",
        "explicit_prose_system": False,
        "min_vram_gib": MIN_7B_8B_VRAM_GIB,
    },
    "olmo3-7b": {
        "repo_id": "allenai/OLMo-3-7B-Instruct",
        "revision": "6e5971d9eba4",
        "ignore_patterns": ["*.bin", "*.onnx", "onnx/*"],
        "thinking_mode": "none",
        "explicit_prose_system": True,
        "min_transformers": (4, 57, 1),
        "min_vram_gib": MIN_7B_8B_VRAM_GIB,
    },
    "granite-3.3-8b": {
        "repo_id": "ibm-granite/granite-3.3-8b-instruct",
        "revision": "51dd4bc2ade4",
        "ignore_patterns": ["*.bin", "*.onnx", "onnx/*"],
        "thinking_mode": "granite",
        "explicit_prose_system": False,
        "min_vram_gib": MIN_7B_8B_VRAM_GIB,
    },
    "mistral-7b-v0.3": {
        "repo_id": "mistralai/Mistral-7B-Instruct-v0.3",
        "revision": "c170c708c41d",
        "ignore_patterns": ["consolidated.safetensors", "*.bin"],
        "thinking_mode": "none",
        "explicit_prose_system": False,
        "min_vram_gib": MIN_7B_8B_VRAM_GIB,
    },
    "smollm3-3b": {
        "repo_id": "HuggingFaceTB/SmolLM3-3B",
        "revision": "a07cc9a04f16",
        "ignore_patterns": ["*.bin", "*.onnx", "onnx/*"],
        "thinking_mode": "smollm3",
        "explicit_prose_system": False,
    },
    "bge-base-en-v1.5": {
        "repo_id": "BAAI/bge-base-en-v1.5",
        "revision": "a5beb1e3e68b",
    },
}

TOKENIZER_REFS: Dict[str, Tuple[str, str]] = {
    "modernbert-large": ("answerdotai/ModernBERT-large", "45bb4654a4d5"),
    "roberta-large": ("FacebookAI/roberta-large", "722cf37b1afa"),
    "deberta-v3-large": ("microsoft/deberta-v3-large", "64a8c8eab3e3"),
}

EASE_PARAMS = {
    "top_k": 20,
    "temperature": 1.0,
    "delta": 2.0,
    "beta": 0.5,
    "w1": 137.0,
    "w2": 19.0,
}

PROSE_SYSTEM_PROMPT = (
    "You are a knowledgeable writer. Produce clear, cohesive, natural English prose "
    "in plain paragraphs. Do not emit tool calls, JSON, bullet lists, markdown fences, "
    "or conversational preambles."
)

CONTENT_POS = frozenset({"NOUN", "PROPN", "VERB", "ADJ", "ADV", "NUM"})
FUNCTION_POS = frozenset({"DET", "ADP", "AUX", "CCONJ", "SCONJ", "PRON", "PART"})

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
        "source_text",
        "candidate_text",
    }
)

PREAMBLE_PATTERNS = (
    re.compile(
        r"^(?:(?:Sure|Certainly|Of course)[!,.:]?\s*)+(?:Here(?:'s| is| are)[^:\n]*:\s*)?",
        re.IGNORECASE,
    ),
    re.compile(r"^(?:Here(?:'s| is| are)[^:\n]*:\s*)", re.IGNORECASE),
    re.compile(r"^(?:Title|Abstract|Response):\s*", re.IGNORECASE),
)
THINK_SPAN_RE = re.compile(r"<think>.*?</think>", re.IGNORECASE | re.DOTALL)
UNCLOSED_THINK_RE = re.compile(r"<think>.*$", re.IGNORECASE | re.DOTALL)


# ---------------------------------------------------------------------------
# Dual-Mode Config, Atomic IO, Privacy Guard, Cache & GPU Hygiene
# ---------------------------------------------------------------------------
def _load_json_if_exists(path: Path) -> Dict[str, Any]:
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return {}


def parse_runtime_config(argv: Optional[Sequence[str]] = None) -> Dict[str, Any]:
    parser = argparse.ArgumentParser(
        description="TOPOSHEAR Stage-1 Generation & Phase-2 Manifest Runner (B1.1-B1.7)"
    )
    parser.add_argument("--burst-id", type=str, default=None, choices=VALID_BURST_IDS)
    parser.add_argument("--repo-dir", type=str, default=None)
    parser.add_argument("--data-dir", type=str, default=None)
    parser.add_argument("--out-dir", type=str, default=None)
    parser.add_argument("--shard-idx", type=int, default=None)
    parser.add_argument("--num-shards", type=int, default=None)
    parser.add_argument("--config", type=str, default=None)
    parser.add_argument("--seed", type=int, default=20261206)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--overgen-ratio", type=float, default=0.12)
    parser.add_argument("--min-bge-cosine", type=float, default=0.80)
    parser.add_argument("--max-retries", type=int, default=2)
    parser.add_argument("--min-free-gib", type=float, default=25.0)
    parser.add_argument("--force", action="store_true")
    args, _unknown = parser.parse_known_args(argv)

    default_cfg_path = Path(args.config) if args.config else Path("/content/toposhear/burst_config.json")
    file_cfg = _load_json_if_exists(default_cfg_path)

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
    burst_id = str(_resolve(args.burst_id, "TOPOSHEAR_BURST_ID", "burst_id", "B1.1"))
    if burst_id not in VALID_BURST_IDS:
        raise ValueError(f"Unsupported burst_id={burst_id!r}; expected one of {VALID_BURST_IDS}")

    shard_idx = int(_resolve(args.shard_idx, "TOPOSHEAR_SHARD_IDX", "shard_idx", 0))
    num_shards = int(_resolve(args.num_shards, "TOPOSHEAR_NUM_SHARDS", "num_shards", 1))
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
        "overgen_ratio": float(args.overgen_ratio),
        "min_bge_cosine": float(args.min_bge_cosine),
        "max_retries": int(args.max_retries),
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


def assert_repo_safe_df(df: Any, target_path: Path) -> None:
    cols = set(str(c) for c in df.columns)
    bad = sorted(cols & FORBIDDEN_REPO_TEXT_COLS)
    if bad:
        raise RuntimeError(
            f"PRIVACY VIOLATION: refusing to write raw text columns {bad} into repo output {target_path}"
        )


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


def get_hf_hub_cache_dir() -> Path:
    if os.environ.get("HUGGINGFACE_HUB_CACHE"):
        return Path(os.environ["HUGGINGFACE_HUB_CACHE"]).expanduser()
    if os.environ.get("HF_HOME"):
        return Path(os.environ["HF_HOME"]).expanduser() / "hub"
    return Path.home() / ".cache" / "huggingface" / "hub"


def free_disk_gib(path: Path) -> float:
    probe = path if path.exists() else path.parent
    while not probe.exists() and probe != probe.parent:
        probe = probe.parent
    usage = shutil.disk_usage(probe)
    return usage.free / float(1024**3)


def clean_hf_cache(min_free_gib: float = 25.0, force: bool = False) -> Dict[str, Any]:
    hub_dir = get_hf_hub_cache_dir()
    free_before = free_disk_gib(hub_dir)
    removed: List[str] = []
    if hub_dir.exists() and (force or free_before < min_free_gib):
        for entry in sorted(hub_dir.glob("models--*")):
            if entry.is_dir():
                shutil.rmtree(entry, ignore_errors=True)
                removed.append(entry.name)
    free_after = free_disk_gib(hub_dir)
    return {
        "hub_dir": str(hub_dir),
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
    artifact_records = []
    for name, path, scope in artifacts:
        if path.exists():
            artifact_records.append(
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
    transformers_ver = None
    try:
        import torch

        torch_ver = torch.__version__
        if torch.cuda.is_available():
            gpu_name = torch.cuda.get_device_name(0)
    except Exception:
        pass
    try:
        import transformers

        transformers_ver = transformers.__version__
    except Exception:
        pass

    manifest = {
        "burst_id": burst_id,
        "stage": "stage1_generate",
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "elapsed_sec": round(time.time() - started_at, 3),
        "python": platform.python_version(),
        "torch": torch_ver,
        "transformers": transformers_ver,
        "gpu": gpu_name,
        "artifacts": artifact_records,
        **metadata,
    }
    return atomic_write_json(manifest, repo_out / "manifests" / f"{burst_id}.json")


# ---------------------------------------------------------------------------
# Version & Text Normalization / Cleaning Helpers
# ---------------------------------------------------------------------------
def _parse_version_tuple(ver: str) -> Tuple[int, int, int]:
    nums = [int(x) for x in re.findall(r"\d+", ver)[:3]]
    while len(nums) < 3:
        nums.append(0)
    return (nums[0], nums[1], nums[2])


def assert_min_transformers(min_ver: Tuple[int, int, int]) -> None:
    import transformers

    cur = _parse_version_tuple(transformers.__version__)
    if cur < min_ver:
        raise RuntimeError(
            f"transformers>={'.'.join(map(str, min_ver))} required; found {transformers.__version__}"
        )


def normalize_text(text: str) -> str:
    t = unicodedata.normalize("NFC", text or "")
    t = (
        t.replace("\u201c", '"')
        .replace("\u201d", '"')
        .replace("\u2018", "'")
        .replace("\u2019", "'")
        .replace("\u2014", "-")
        .replace("\u2013", "-")
        .replace("\u2212", "-")
        .replace("\u00a0", " ")
        .replace("\r\n", "\n")
        .replace("\r", "\n")
    )
    t = re.sub(r"[ \t]+", " ", t)
    t = re.sub(r"\n{3,}", "\n\n", t)
    return t.strip()


def strip_thinking_and_preambles(text: str) -> Tuple[str, bool]:
    cleaned = THINK_SPAN_RE.sub("", text or "")
    cleaned = UNCLOSED_THINK_RE.sub("", cleaned)
    cleaned = normalize_text(cleaned)
    stripped_preamble = False
    changed = True
    while changed:
        changed = False
        for pat in PREAMBLE_PATTERNS:
            nxt = pat.sub("", cleaned).lstrip()
            if nxt != cleaned:
                cleaned = nxt
                stripped_preamble = True
                changed = True
    return cleaned.strip(), stripped_preamble


# ---------------------------------------------------------------------------
# EASE LogitsProcessor (canonical toposhear.baselines + exact fallback)
# ---------------------------------------------------------------------------
def build_ease_logits_processor(prompt_length: Optional[int] = None) -> Any:
    """Resolve toposhear.baselines.make_torch_ease_logits_processor() with exact params."""
    try:
        from toposhear.baselines import make_torch_ease_logits_processor

        sig = inspect.signature(make_torch_ease_logits_processor)
        param_names = list(sig.parameters.keys())
        kw: Dict[str, Any] = {}
        mapping: Dict[str, Any] = {
            "top_k": 20,
            "k": 20,
            "temperature": 1.0,
            "tau": 1.0,
            "delta": 2.0,
            "beta": 0.5,
            "w1": 137.0,
            "w_1": 137.0,
            "w2": 19.0,
            "w_2": 19.0,
        }
        if prompt_length is not None:
            mapping["prompt_length"] = int(prompt_length)
        for name in param_names:
            if name in mapping:
                kw[name] = mapping[name]
        if kw:
            return make_torch_ease_logits_processor(**kw)
        return make_torch_ease_logits_processor(20, 1.0, 2.0, 0.5, 137.0, 19.0)
    except Exception:
        import torch
        from transformers import LogitsProcessor

        class _FallbackEASELogitsProcessor(LogitsProcessor):
            """Exact EASE (arXiv:2610.09976v2) HF LogitsProcessor fallback."""

            def __init__(
                self,
                top_k: int = 20,
                temperature: float = 1.0,
                delta: float = 2.0,
                beta: float = 0.5,
                w1: float = 137.0,
                w2: float = 19.0,
            ) -> None:
                self.top_k = int(top_k)
                self.temperature = float(temperature)
                self.delta = float(delta)
                self.beta = float(beta)
                self.w1 = float(w1)
                self.w2 = float(w2)
                self._ln_k = math.log(float(self.top_k))

            def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor) -> torch.FloatTensor:
                k = min(self.top_k, scores.shape[-1])
                top_vals, top_idx = torch.topk(scores.float(), k=k, dim=-1)
                probs = torch.softmax(top_vals, dim=-1)
                entropy = -(probs * torch.log(probs.clamp_min(1e-12))).sum(dim=-1, keepdim=True)
                gamma = torch.clamp(1.0 - entropy / self._ln_k, min=0.0, max=1.0)
                t_step = float(input_ids.shape[-1])
                prev_tok = input_ids[:, -1:].float()
                phase = self.w1 * prev_tok + self.w2 * top_idx.float() + t_step
                shaped_top = top_vals + self.delta * gamma * torch.sin(phase)
                adaptive_temp = (self.temperature + self.beta * gamma).clamp_min(1e-6)
                scaled_top = shaped_top / adaptive_temp
                out = torch.full_like(scores, float("-inf"))
                out.scatter_(-1, top_idx, scaled_top.to(scores.dtype))
                return out

        return _FallbackEASELogitsProcessor(**EASE_PARAMS)


# ---------------------------------------------------------------------------
# Model Loading & Batched Native HF generate()
# ---------------------------------------------------------------------------
def assert_sufficient_vram(
    model_key: str,
    spec: Dict[str, Any],
    *,
    vram_gib_override: Optional[float] = None,
) -> None:
    """Fail fast on insufficient CUDA VRAM for 7B/8B generation bursts (prevents T4 CPU-offload OOM)."""
    min_vram_gib = float(spec.get("min_vram_gib", 0.0))
    if min_vram_gib <= 0.0:
        return
    if vram_gib_override is not None:
        total_vram_gib = float(vram_gib_override)
        gpu_name = "mock-cuda"
    else:
        import torch

        if not torch.cuda.is_available():
            return
        props = torch.cuda.get_device_properties(0)
        total_vram_gib = float(props.total_memory) / float(1024**3)
        gpu_name = str(props.name)
    if total_vram_gib < min_vram_gib:
        raise RuntimeError(
            f"Insufficient CUDA VRAM for {model_key} ({spec['repo_id']}): "
            f"detected {total_vram_gib:.2f} GiB on {gpu_name}, but >= {min_vram_gib:.1f} GiB "
            f"is required for 7B/8B generation bursts (refusing silent CPU offload OOM on T4)."
        )


def load_causal_lm_and_tokenizer(model_key: str) -> Tuple[Any, Any, Dict[str, Any]]:
    import torch
    from huggingface_hub import snapshot_download
    from transformers import AutoModelForCausalLM, AutoTokenizer

    spec = MODEL_SPECS[model_key]
    if "min_transformers" in spec:
        assert_min_transformers(spec["min_transformers"])
    assert_sufficient_vram(model_key, spec)

    os.environ.setdefault("HF_HUB_DISABLE_IMPLICIT_TOKEN", "1")
    os.environ.setdefault("HF_XET_HIGH_PERFORMANCE", "1")
    local_dir = snapshot_download(
        repo_id=spec["repo_id"],
        revision=spec["revision"],
        ignore_patterns=spec.get("ignore_patterns") or [],
    )
    tokenizer = AutoTokenizer.from_pretrained(local_dir, use_fast=True)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    from scripts.colab.common import native_bf16_supported

    dtype = torch.bfloat16 if native_bf16_supported() else torch.float16
    if not torch.cuda.is_available():
        dtype = torch.float32

    model = AutoModelForCausalLM.from_pretrained(
        local_dir,
        torch_dtype=dtype,
        use_safetensors=True,
        device_map="auto" if torch.cuda.is_available() else None,
        low_cpu_mem_usage=True,
    )
    model.eval()
    return model, tokenizer, spec


def format_chat_prompt(tokenizer: Any, user_prompt: str, spec: Dict[str, Any]) -> str:
    messages: List[Dict[str, str]] = []
    thinking_mode = spec.get("thinking_mode", "none")
    if spec.get("explicit_prose_system"):
        messages.append({"role": "system", "content": PROSE_SYSTEM_PROMPT})
    elif thinking_mode == "smollm3":
        messages.append({"role": "system", "content": f"/no_think\n{PROSE_SYSTEM_PROMPT}"})
    else:
        messages.append({"role": "system", "content": PROSE_SYSTEM_PROMPT})
    messages.append({"role": "user", "content": user_prompt})

    kwargs: Dict[str, Any] = {"tokenize": False, "add_generation_prompt": True}
    if thinking_mode == "qwen3":
        kwargs["enable_thinking"] = False
    elif thinking_mode == "granite":
        kwargs["thinking"] = False
    elif thinking_mode == "smollm3":
        kwargs["enable_thinking"] = False

    sys_text = "\n\n".join(m["content"] for m in messages if m["role"] == "system").strip()
    if hasattr(tokenizer, "apply_chat_template") and getattr(tokenizer, "chat_template", None):
        try:
            return str(tokenizer.apply_chat_template(messages, **kwargs))
        except Exception as exc:
            # First retry without thinking kwargs if TypeError (unsupported signature arg).
            if isinstance(exc, TypeError):
                plain_kwargs = {
                    k: v for k, v in kwargs.items() if k not in ("enable_thinking", "thinking")
                }
                try:
                    return str(tokenizer.apply_chat_template(messages, **plain_kwargs))
                except Exception:
                    pass
            # Fallback for Jinja TemplateError (e.g. system role unsupported): merge system into user.
            merged_user = f"{sys_text}\n\n{user_prompt}" if sys_text else user_prompt
            merged_messages = [{"role": "user", "content": merged_user}]
            fallback_kwargs = {"tokenize": False, "add_generation_prompt": True}
            try:
                return str(tokenizer.apply_chat_template(merged_messages, **fallback_kwargs))
            except Exception:
                pass
    return f"{sys_text}\n\n{user_prompt}\n\nResponse:\n" if sys_text else f"{user_prompt}\n\nResponse:\n"


def generate_batch_texts(
    model: Any,
    tokenizer: Any,
    spec: Dict[str, Any],
    prompts: Sequence[str],
    *,
    batch_size: int,
    seed: int,
    use_ease: bool = False,
    min_new_tokens: int = 200,
    max_new_tokens: int = 320,
) -> List[Tuple[str, bool]]:
    import torch
    from transformers import LogitsProcessorList

    results: List[Tuple[str, bool]] = []
    device = next(model.parameters()).device

    for start in range(0, len(prompts), batch_size):
        chunk = prompts[start : start + batch_size]
        formatted = [format_chat_prompt(tokenizer, p, spec) for p in chunk]
        enc = tokenizer(
            formatted,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=1536,
        )
        enc = {k: v.to(device) for k, v in enc.items()}
        input_len = enc["input_ids"].shape[1]

        gen_seed = seed + start
        torch.manual_seed(gen_seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(gen_seed)

        gen_kwargs: Dict[str, Any] = {
            "do_sample": True,
            "min_new_tokens": int(min_new_tokens),
            "max_new_tokens": int(max_new_tokens),
            "pad_token_id": tokenizer.pad_token_id,
            "eos_token_id": tokenizer.eos_token_id,
        }
        if use_ease:
            # Double-temperature guard: EASE processor already applies adaptive temp & top-20 mask.
            ease_proc = build_ease_logits_processor(prompt_length=input_len)
            gen_kwargs.update(
                {
                    "temperature": 1.0,
                    "top_k": 0,
                    "top_p": 1.0,
                    "logits_processor": LogitsProcessorList([ease_proc]),
                }
            )
        else:
            gen_kwargs.update({"temperature": 0.85, "top_p": 0.92})

        with torch.inference_mode():
            out_ids = model.generate(**enc, **gen_kwargs)

        new_tokens = out_ids[:, input_len:]
        decoded = tokenizer.batch_decode(new_tokens, skip_special_tokens=True)
        for txt in decoded:
            results.append(strip_thinking_and_preambles(txt))
    return results


# ---------------------------------------------------------------------------
# Held-out Prompt Source Loader (from Phase-1 pre-gen spine & Slice-3 originals)
# ---------------------------------------------------------------------------
def locate_phase1_inputs(cfg: Dict[str, Any]) -> Tuple[Path, Path]:
    manifest_candidates = [
        cfg["repo_out"] / "data" / "spine_manifest.parquet",
        cfg["repo_dir"] / "data" / "spine_manifest.parquet",
        cfg["data_dir"] / "spine_manifest.parquet",
    ]
    text_candidates = [
        cfg["data_dir"] / "spine_pregen.parquet",
        cfg["cache_out"] / "spine_pregen.parquet",
        cfg["data_dir"] / "spine_v1.parquet",
        cfg["cache_out"] / "spine_v1.parquet",
    ]
    manifest_path = next((p for p in manifest_candidates if p.exists()), None)
    text_path = next((p for p in text_candidates if p.exists()), None)
    if manifest_path is None:
        raise FileNotFoundError(
            f"Phase-1 spine_manifest.parquet not found in {[str(p) for p in manifest_candidates]}"
        )
    if text_path is None:
        raise FileNotFoundError(
            f"Pre-gen text cache spine_pregen.parquet not found in {[str(p) for p in text_candidates]}"
        )
    return manifest_path, text_path


def select_slice3_originals(merged: Any, target_n: int = 200) -> Any:
    """Select target_n held-out Slice-3 unedited native human originals.

    When existing Slice-3 originals have a deficit (< target_n, e.g. from MinHash
    bridge removal), preserves ALL existing Slice-3 rows and appends fallback
    unedited native human rows ONLY for the deficit, strictly excluding ``eval_esl``,
    ``dev_fit``, ``calib``, ``eval_raid``, AI rows, and AI-edited rows.
    """
    import pandas as pd

    is_human = (
        merged["is_ai"].fillna(0).astype(int) == 0
        if "is_ai" in merged.columns
        else pd.Series(True, index=merged.index)
    )
    is_unedited = (
        merged["is_ai_edited"].fillna(0).astype(int) == 0
        if "is_ai_edited" in merged.columns
        else pd.Series(True, index=merged.index)
    )
    split_s = (
        merged["split"].fillna("").astype(str)
        if "split" in merged.columns
        else pd.Series("", index=merged.index)
    )
    not_esl = split_s != "eval_esl"
    if "esl_group" in merged.columns:
        not_esl_group = ~merged["esl_group"].fillna("").astype(str).str.lower().isin(
            {"esl_raw", "esl_edited", "ai_edited", "ai"}
        )
    else:
        not_esl_group = pd.Series(True, index=merged.index)

    eligible_native_human = is_human & is_unedited & not_esl & not_esl_group

    slice_col = "sub_slice" if "sub_slice" in merged.columns else ("slice" if "slice" in merged.columns else None)
    slice_mask = pd.Series(False, index=merged.index)
    if slice_col is not None:
        slice_mask = slice_mask | merged[slice_col].astype(str).str.contains(
            "slice3|fresh|unedited", case=False, na=False
        )
    if "split" in merged.columns:
        slice_mask = slice_mask | (split_s == "eval_slice3")
    if slice_col is None and "source" in merged.columns:
        slice_mask = slice_mask | merged["source"].astype(str).str.contains(
            "slice3|fresh_orig", case=False, na=False
        )

    slice3 = merged[slice_mask & eligible_native_human].sort_values("doc_id").head(target_n)

    if len(slice3) < target_n:
        deficit = target_n - len(slice3)
        existing_ids = set(slice3["doc_id"].astype(str))
        fallback_mask = (
            ~merged["doc_id"].astype(str).isin(existing_ids)
            & ~split_s.isin(["dev_fit", "calib", "eval_raid", "eval_esl"])
            & eligible_native_human
        )
        fallback = merged[fallback_mask].sort_values("doc_id").head(deficit)
        slice3 = pd.concat([slice3, fallback], ignore_index=True)

    if len(slice3) < target_n:
        raise RuntimeError(
            f"Expected {target_n} held-out Slice-3 native human originals; found {len(slice3)}"
        )
    return slice3.reset_index(drop=True)


def load_slice3_originals(cfg: Dict[str, Any]) -> Any:
    """Load the 200 held-out Slice-3 unedited originals (+ optional held-out prompts)."""
    import pandas as pd

    manifest_path, text_path = locate_phase1_inputs(cfg)
    manifest = pd.read_parquet(manifest_path)
    texts = pd.read_parquet(text_path)

    text_col = next(
        (c for c in ("text", "clipped_text", "full_text", "raw_text") if c in texts.columns),
        None,
    )
    if text_col is None:
        raise KeyError(f"No text column found in {text_path}; columns={list(texts.columns)}")

    merged = manifest.merge(texts[["doc_id", text_col]], on="doc_id", how="inner")
    merged = merged.rename(columns={text_col: "_src_text"})

    # Verify SHA-256 integrity against manifest if present.
    if "text_sha256" in merged.columns:
        sample_check = merged.head(min(64, len(merged)))
        mismatches = sum(
            sha256_text(str(t)) != str(h)
            for t, h in zip(sample_check["_src_text"], sample_check["text_sha256"])
        )
        if mismatches > 0:
            raise RuntimeError(f"text_sha256 mismatch on {mismatches}/64 sampled pre-gen rows")

    return select_slice3_originals(merged, target_n=200)


def build_clean_generation_prompts(originals_df: Any, burst_id: str, n_needed: int) -> List[Dict[str, Any]]:
    """Construct topic/continuation prompts from held-out Slice-3 originals (deterministic per burst)."""
    records: List[Dict[str, Any]] = []
    n_orig = len(originals_df)
    burst_offset = VALID_BURST_IDS.index(burst_id) * 37
    for i in range(n_needed):
        row = originals_df.iloc[(i + burst_offset) % n_orig]
        src_text = str(row["_src_text"])
        lead_words = " ".join(src_text.split()[:35])
        domain = str(row.get("domain", row.get("source", "general")))
        prompt = (
            f"Write a cohesive, self-contained {domain} passage of 220 to 300 words "
            f"continuing the topic and register of the following opening excerpt, without "
            f"quoting or repeating it verbatim:\n\n\"{lead_words}\""
        )
        records.append(
            {
                "candidate_idx": i,
                "parent_doc_id": str(row["doc_id"]),
                "component_id": str(row.get("component_id", f"s3_{row['doc_id']}")),
                "domain": domain,
                "prompt": prompt,
            }
        )
    return records


def build_rewrite_prompts(
    source_rows: Sequence[Dict[str, Any]],
    mode: str,
) -> List[str]:
    prompts: List[str] = []
    for row in source_rows:
        src = str(row["source_text"])
        if mode == "paraphrase":
            prompts.append(
                "Paraphrase the following passage thoroughly in clear, natural English prose. "
                "Preserve all key facts, arguments, and meaning while restructuring sentences "
                "and phrasing. Keep approximately the same length (220-300 words). "
                f"Output only the paraphrased passage:\n\n{src}"
            )
        elif mode == "lex_sub":
            prompts.append(
                "Rewrite the following passage by replacing approximately 20-30% of the content "
                "words with accurate context-appropriate synonyms while keeping sentence structure, "
                "meaning, and approximate length unchanged. Output only the revised passage:\n\n"
                f"{src}"
            )
        elif mode == "ai_edit_2d":
            prompts.append(
                "Act as a careful copy-editor. Polish the grammar, clarity, cohesion, and style "
                "of the following human-written passage while preserving the author's original "
                "ideas, claims, and approximate length. Output only the edited passage:\n\n"
                f"{src}"
            )
        else:
            raise ValueError(f"Unknown rewrite mode: {mode}")
    return prompts


# ---------------------------------------------------------------------------
# BGE-base-en-v1.5 Semantic Preservation Verifier (cosine >= 0.80)
# ---------------------------------------------------------------------------
def compute_bge_cosines(
    source_texts: Sequence[str],
    rewritten_texts: Sequence[str],
    batch_size: int = 32,
) -> List[float]:
    import numpy as np
    import torch
    from transformers import AutoModel, AutoTokenizer

    from scripts.colab.common import native_bf16_supported

    spec = MODEL_SPECS["bge-base-en-v1.5"]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if native_bf16_supported() else torch.float32
    tok = AutoTokenizer.from_pretrained(spec["repo_id"], revision=spec["revision"], use_fast=True)
    model = AutoModel.from_pretrained(
        spec["repo_id"],
        revision=spec["revision"],
        use_safetensors=True,
        torch_dtype=dtype,
    ).to(device)
    model.eval()

    def _encode(texts: Sequence[str]) -> np.ndarray:
        chunks = []
        for i in range(0, len(texts), batch_size):
            batch = list(texts[i : i + batch_size])
            enc = tok(batch, padding=True, truncation=True, max_length=512, return_tensors="pt")
            enc = {k: v.to(device) for k, v in enc.items()}
            with torch.inference_mode():
                out = model(**enc)
                cls = out.last_hidden_state[:, 0].float()
                cls = torch.nn.functional.normalize(cls, p=2, dim=-1)
                chunks.append(cls.cpu().numpy())
        return np.concatenate(chunks, axis=0)

    src_emb = _encode(source_texts)
    rew_emb = _encode(rewritten_texts)
    cosines = np.sum(src_emb * rew_emb, axis=1).astype(float).tolist()
    unload_cuda_objects(model, tok)
    return cosines


# ---------------------------------------------------------------------------
# B1.7 Partitioning: Pinned spaCy 3.8.18 + Lightweight Multi-Tokenizer Clip
# ---------------------------------------------------------------------------
def ensure_pinned_spacy() -> Any:
    """Load pinned spacy==3.8.18 + en_core_web_sm (Stage 1 B1.7 ONLY)."""
    try:
        import spacy
    except ImportError:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "spacy==3.8.18"])
        import spacy

    if spacy.__version__ != "3.8.18":
        raise RuntimeError(f"Expected pinned spacy==3.8.18 in B1.7; found {spacy.__version__}")

    try:
        nlp = spacy.load("en_core_web_sm", disable=["parser", "ner", "lemmatizer"])
    except OSError:
        subprocess.check_call([sys.executable, "-m", "spacy", "download", "en_core_web_sm"])
        nlp = spacy.load("en_core_web_sm", disable=["parser", "ner", "lemmatizer"])
    return nlp


def load_lightweight_tokenizers() -> Dict[str, Any]:
    """Load lightweight tokenizer JSONs (0 model weights!) for clip & fertility checks."""
    from transformers import AutoTokenizer
    from scripts.colab.common import load_deberta_tokenizer

    toks: Dict[str, Any] = {}
    for key, (repo_id, rev) in TOKENIZER_REFS.items():
        if "deberta" in key:
            toks[key] = load_deberta_tokenizer(repo_id, rev)
        else:
            toks[key] = AutoTokenizer.from_pretrained(repo_id, revision=rev, use_fast=True)
    return toks


def clip_to_480_508_window(
    text: str,
    rob_tok: Any,
    deb_tok: Any,
    max_rob: int = 480,
    max_deb: int = 508,
) -> Tuple[str, int, int]:
    """Deterministically clip text at last complete word boundary satisfying rob<=480 & deb<=508."""
    cleaned = normalize_text(text)
    words = cleaned.split(" ")
    if not words:
        return "", 0, 0

    def _counts(k: int) -> Tuple[int, int]:
        cand = " ".join(words[:k])
        n_rob = len(rob_tok.encode(cand, add_special_tokens=False))
        n_deb = len(deb_tok.encode(cand, add_special_tokens=False))
        return n_rob, n_deb

    n_rob_full, n_deb_full = _counts(len(words))
    if n_rob_full <= max_rob and n_deb_full <= max_deb:
        return cleaned, n_rob_full, n_deb_full

    lo, hi = 1, len(words)
    best_k, best_rob, best_deb = 1, 0, 0
    while lo <= hi:
        mid = (lo + hi) // 2
        nr, nd = _counts(mid)
        if nr <= max_rob and nd <= max_deb:
            best_k, best_rob, best_deb = mid, nr, nd
            lo = mid + 1
        else:
            hi = mid - 1
    return " ".join(words[:best_k]), best_rob, best_deb


def _word_fertilities(text: str, word_spans: Sequence[Tuple[int, int]], tokenizer: Any) -> List[int]:
    enc = tokenizer(
        text,
        add_special_tokens=False,
        return_offsets_mapping=True,
        truncation=False,
    )
    offsets = enc["offset_mapping"]
    fert = [0] * len(word_spans)
    w_idx = 0
    n_words = len(word_spans)
    for tok_s, tok_e in offsets:
        if tok_e <= tok_s:
            continue
        while w_idx < n_words and word_spans[w_idx][1] <= tok_s:
            w_idx += 1
        j = w_idx
        while j < n_words and word_spans[j][0] < tok_e:
            fert[j] += 1
            j += 1
    return [max(1, f) for f in fert]


def _hash_rank(doc_id: str, salt: str, idx: int) -> str:
    return hashlib.sha256(f"{doc_id}|{salt}|{idx}".encode("utf-8")).hexdigest()


def _select_adaptive_quartile_observers(
    doc_id: str,
    salt: str,
    indices: Sequence[int],
    total_words: int,
    n_target: int = 16,
) -> Tuple[List[int], float]:
    quartiles: List[List[int]] = [[], [], [], []]
    denom = max(1, total_words)
    for idx in indices:
        q = min(3, int((idx * 4) // denom))
        quartiles[q].append(idx)
    for q in range(4):
        quartiles[q].sort(key=lambda i: _hash_rank(doc_id, f"{salt}_q{q}", i))

    per_q = n_target // 4
    chosen_by_q: List[List[int]] = [[], [], [], []]
    deficits = [0, 0, 0, 0]
    for q in range(4):
        take = min(per_q, len(quartiles[q]))
        chosen_by_q[q] = quartiles[q][:take]
        deficits[q] = per_q - take

    # Deterministic nearest-adjacent-quartile borrowing
    for q in range(4):
        need = deficits[q]
        if need <= 0:
            continue
        for dist in (1, 2, 3):
            for cand_q in (q - dist, q + dist):
                if 0 <= cand_q < 4 and need > 0:
                    already = len(chosen_by_q[cand_q])
                    avail = quartiles[cand_q][already:]
                    if avail:
                        take = min(need, len(avail))
                        chosen_by_q[cand_q].extend(avail[:take])
                        need -= take
            if need <= 0:
                break

    chosen = sorted(i for q_list in chosen_by_q for i in q_list)
    if len(chosen) < n_target:
        chosen_set = set(chosen)
        rem = [i for i in indices if i not in chosen_set]
        rem.sort(key=lambda i: _hash_rank(doc_id, f"{salt}_rem", i))
        chosen = sorted(chosen + rem[: n_target - len(chosen)])

    imbalance = sum(abs(len(chosen_by_q[q]) - per_q) for q in range(4)) / float(2 * n_target)
    return chosen, imbalance


def pick_subword_budget_exact(
    doc_id: str,
    salt: str,
    pool: Sequence[int],
    fert_map: Dict[int, int],
    total_words: int,
    target_sub: int,
    tol: int = 1,
    priority_exclude: Optional[set[int]] = None,
) -> Optional[List[int]]:
    """Quartile round-robin SHA-256 greedy subword packer with exact swap repair."""
    excl = priority_exclude or set()
    preferred = [i for i in pool if i not in excl]
    fallback = [i for i in pool if i in excl]

    def _ordered(items: Sequence[int]) -> List[int]:
        qs: List[List[int]] = [[], [], [], []]
        denom = max(1, total_words)
        for i in items:
            qs[min(3, int((i * 4) // denom))].append(i)
        for q in range(4):
            qs[q].sort(key=lambda idx: _hash_rank(doc_id, f"{salt}_q{q}", idx))
        out: List[int] = []
        max_len = max((len(x) for x in qs), default=0)
        for pos in range(max_len):
            for q in range(4):
                if pos < len(qs[q]):
                    out.append(qs[q][pos])
        return out

    ordered = _ordered(preferred) + _ordered(fallback)
    chosen: List[int] = []
    cur = 0
    for idx in ordered:
        f = fert_map[idx]
        if cur + f <= target_sub + tol:
            chosen.append(idx)
            cur += f
            if abs(cur - target_sub) <= tol and cur >= target_sub:
                break

    # Swap repair to hit exact target_sub (required for tol=0 coupled Null-A)
    chosen_set = set(chosen)
    if abs(cur - target_sub) > tol or (tol == 0 and cur != target_sub):
        # Single-item add
        for idx in ordered:
            if idx not in chosen_set and abs((cur + fert_map[idx]) - target_sub) <= tol:
                chosen.append(idx)
                chosen_set.add(idx)
                cur += fert_map[idx]
                break
    if abs(cur - target_sub) > tol or (tol == 0 and cur != target_sub):
        # Single-item swap
        for out_i in list(chosen):
            for in_i in ordered:
                if in_i in chosen_set:
                    continue
                nxt = cur - fert_map[out_i] + fert_map[in_i]
                if abs(nxt - target_sub) <= tol:
                    chosen.remove(out_i)
                    chosen_set.remove(out_i)
                    chosen.append(in_i)
                    chosen_set.add(in_i)
                    cur = nxt
                    break
            if abs(cur - target_sub) <= tol:
                break
    if abs(cur - target_sub) > tol:
        # Exact subset-sum DP fallback over ordered candidates (tiny target <= 14)
        dp: Dict[int, List[int]] = {0: []}
        for idx in ordered[:48]:
            f = fert_map[idx]
            new_states = {}
            for s, seq in dp.items():
                ns = s + f
                if ns <= target_sub + tol and ns not in dp and ns not in new_states:
                    new_states[ns] = seq + [idx]
            dp.update(new_states)
            if target_sub in dp:
                chosen = dp[target_sub]
                cur = target_sub
                break
        if abs(cur - target_sub) > tol:
            best_s = min(dp.keys(), key=lambda s: (abs(s - target_sub), s))
            if abs(best_s - target_sub) <= tol:
                chosen = dp[best_s]
                cur = best_s

    if abs(cur - target_sub) > tol:
        return None
    return sorted(chosen)


def partition_stage1_document(
    doc_id: str,
    raw_text: str,
    nlp: Any,
    toks: Dict[str, Any],
    *,
    n0: int = 16,
    b_sub: int = 10,
    n_null_a: int = 6,
) -> Optional[Dict[str, Any]]:
    """Run canonical 480/508 clip, spaCy POS partition, f<=4 guard, U/M/NullA packing."""
    clipped, n_rob, n_deb = clip_to_480_508_window(
        raw_text, toks["roberta-large"], toks["deberta-v3-large"], max_rob=480, max_deb=508
    )
    if not clipped:
        return None

    doc = nlp(clipped)
    word_spans: List[Tuple[int, int]] = []
    word_pos: List[str] = []
    for tok in doc:
        if tok.is_space:
            continue
        word_spans.append((int(tok.idx), int(tok.idx + len(tok.text))))
        word_pos.append(str(tok.pos_))

    n_words = len(word_spans)
    if n_words < 56:
        return None

    f_rob = _word_fertilities(clipped, word_spans, toks["roberta-large"])
    f_mod = _word_fertilities(clipped, word_spans, toks["modernbert-large"])
    fert_map = {i: int(f_rob[i]) for i in range(n_words)}

    c_idx = [i for i, p in enumerate(word_pos) if p in CONTENT_POS]
    f_idx = [i for i, p in enumerate(word_pos) if p in FUNCTION_POS]
    if len(c_idx) < 28 or len(f_idx) < 28:
        return None

    u_c, imb_c = _select_adaptive_quartile_observers(doc_id, "U_C", c_idx, n_words, n_target=n0)
    u_f, imb_f = _select_adaptive_quartile_observers(doc_id, "U_F", f_idx, n_words, n_target=n0)
    if len(u_c) != n0 or len(u_f) != n0:
        return None

    u_c_set, u_f_set = set(u_c), set(u_f)
    i_c = [i for i in c_idx if i not in u_c_set and f_rob[i] <= 4 and f_mod[i] <= 4]
    i_f = [i for i in f_idx if i not in u_f_set and f_rob[i] <= 4 and f_mod[i] <= 4]
    if len(i_c) < 12 or len(i_f) < 12:
        return None

    m_c = pick_subword_budget_exact(doc_id, "M_C", i_c, fert_map, n_words, target_sub=b_sub, tol=1)
    m_f = pick_subword_budget_exact(doc_id, "M_F", i_f, fert_map, n_words, target_sub=b_sub, tol=1)
    if m_c is None or m_f is None:
        return None

    m_c_set, m_f_set = set(m_c), set(m_f)
    m_union = m_c_set | m_f_set

    # Coupled strictly 50/50 POS-balanced Null-A: s_C in {4,5,6}, exact s_F = 10 - s_C (tol=0)
    null_a_draws: List[List[int]] = []
    ov_c_list: List[float] = []
    ov_f_list: List[float] = []
    jacc_union_list: List[float] = []

    for r in range(n_null_a):
        draw_ok: Optional[Tuple[List[int], List[int]]] = None
        for attempt in range(4):
            salt_c = f"NullA_C_r{r}_a{attempt}"
            salt_f = f"NullA_F_r{r}_a{attempt}"
            c_part = pick_subword_budget_exact(
                doc_id, salt_c, i_c, fert_map, n_words, target_sub=b_sub // 2, tol=1, priority_exclude=m_c_set
            )
            if c_part is None:
                continue
            s_c = sum(fert_map[i] for i in c_part)
            s_f = b_sub - s_c
            if s_f <= 0:
                continue
            f_part = pick_subword_budget_exact(
                doc_id, salt_f, i_f, fert_map, n_words, target_sub=s_f, tol=0, priority_exclude=m_f_set
            )
            if f_part is not None and (s_c + sum(fert_map[i] for i in f_part)) == b_sub:
                draw_ok = (c_part, f_part)
                break
        if draw_ok is None:
            return None
        c_part, f_part = draw_ok
        merged_draw = sorted(c_part + f_part)
        null_a_draws.append(merged_draw)
        ov_c_list.append(len(set(c_part) & m_c_set) / float(max(1, len(c_part))))
        ov_f_list.append(len(set(f_part) & m_f_set) / float(max(1, len(f_part))))
        d_set = set(merged_draw)
        jacc_union_list.append(len(d_set & m_union) / float(max(1, len(d_set | m_union))))

    inter_jaccs = []
    for a in range(len(null_a_draws)):
        sa = set(null_a_draws[a])
        for b in range(a + 1, len(null_a_draws)):
            sb = set(null_a_draws[b])
            inter_jaccs.append(len(sa & sb) / float(max(1, len(sa | sb))))

    pos_chars = ["C" if p in CONTENT_POS else ("F" if p in FUNCTION_POS else "O") for p in word_pos]
    lower_words = [
        clipped[s:e].lower()
        for (s, e), p in zip(word_spans, word_pos)
        if p in CONTENT_POS or p in FUNCTION_POS or clipped[s:e].isalpha()
    ]
    punct_cnt = sum(1 for p in word_pos if p in {"PUNCT", "SYM"})
    ic_1 = [i for i in i_c if f_rob[i] == 1 and f_mod[i] == 1]
    if_1 = [i for i in i_f if f_rob[i] == 1 and f_mod[i] == 1]
    mean_ov_c = sum(ov_c_list) / float(len(ov_c_list))
    mean_ov_f = sum(ov_f_list) / float(len(ov_f_list))
    exact_10_rate = sum(1 for d in null_a_draws if sum(fert_map[i] for i in d) == b_sub) / float(len(null_a_draws))

    return {
        "clipped_text": clipped,
        "text_sha256": sha256_text(clipped),
        "word_count": int(n_words),
        "roberta_subwords": int(n_rob),
        "deberta_subwords": int(n_deb),
        "content_count": int(len(c_idx)),
        "function_count": int(len(f_idx)),
        "pool_c_count": int(len(i_c)),
        "pool_f_count": int(len(i_f)),
        "pos_ratio": len(c_idx) / float(max(1, len(c_idx) + len(f_idx))),
        "mean_fertility_rob": sum(f_rob) / float(max(1, n_words)),
        "mean_fertility_mod": sum(f_mod) / float(max(1, n_words)),
        "ttr": len(set(lower_words)) / float(max(1, len(lower_words))),
        "punct_rate": punct_cnt / float(max(1, n_words)),
        "quartile_imbalance": 0.5 * (imb_c + imb_f),
        "null_a_exact_10_rate": float(exact_10_rate),
        "null_a_ov_c": float(mean_ov_c),
        "null_a_ov_f": float(mean_ov_f),
        "null_a_jacc_union": sum(jacc_union_list) / float(len(jacc_union_list)),
        "null_a_inter_draw_jacc": sum(inter_jaccs) / float(max(1, len(inter_jaccs))),
        "strict_disjoint_ov0": bool(len(c_idx) >= 31 and len(f_idx) >= 31 and mean_ov_c == 0.0 and mean_ov_f == 0.0),
        "single_subword_m10_eligible": bool(len(ic_1) >= 10 and len(if_1) >= 10),
        "single_subword_m8_eligible": bool(len(ic_1) >= 8 and len(if_1) >= 8),
        "pos_seq": "".join(pos_chars),
        "token_spans_json": json.dumps([[s, e] for s, e in word_spans], separators=(",", ":")),
        "U_C_idx_json": json.dumps(u_c, separators=(",", ":")),
        "U_F_idx_json": json.dumps(u_f, separators=(",", ":")),
        "M_C_idx_json": json.dumps(m_c, separators=(",", ":")),
        "M_F_idx_json": json.dumps(m_f, separators=(",", ":")),
        "NullA_idx_json": json.dumps(null_a_draws, separators=(",", ":")),
        "NullB_idx_json": "",
        "null_b_m": 0,
    }


# ---------------------------------------------------------------------------
# Burst Executors (B1.1 .. B1.7)
# ---------------------------------------------------------------------------
def _candidate_cache_path(cfg: Dict[str, Any], burst_id: str) -> Path:
    return cfg["cache_out"] / "stage1" / f"{burst_id}_candidates.parquet"


def run_single_model_gen_burst(
    cfg: Dict[str, Any],
    *,
    burst_id: str,
    model_key: str,
    target_n: int,
    use_ease: bool,
    started_at: float,
) -> Path:
    import pandas as pd

    out_cache = _candidate_cache_path(cfg, burst_id)
    manifest_path = cfg["repo_out"] / "manifests" / f"{burst_id}.json"
    if out_cache.exists() and manifest_path.exists() and not cfg["force"]:
        print(f"[{burst_id}] Already completed ({out_cache}); skipping (use --force to rerun).")
        return manifest_path

    originals = load_slice3_originals(cfg)
    n_gen = int(math.ceil(target_n * (1.0 + cfg["overgen_ratio"])))
    prompt_rows = build_clean_generation_prompts(originals, burst_id, n_gen)

    clean_hf_cache(min_free_gib=cfg["min_free_gib"], force=False)
    model, tok, spec = load_causal_lm_and_tokenizer(model_key)
    outputs = generate_batch_texts(
        model,
        tok,
        spec,
        [r["prompt"] for r in prompt_rows],
        batch_size=cfg["batch_size"],
        seed=cfg["seed"] + VALID_BURST_IDS.index(burst_id) * 1000,
        use_ease=use_ease,
        min_new_tokens=200,
        max_new_tokens=320,
    )
    unload_cuda_objects(model, tok)
    cache_stats = clean_hf_cache(min_free_gib=cfg["min_free_gib"], force=True)

    rows = []
    for r, (gen_text, preamble_stripped) in zip(prompt_rows, outputs):
        kind = "ease" if use_ease else "clean"
        rows.append(
            {
                "doc_id": f"s1_{burst_id}_{model_key}_{kind}_{r['candidate_idx']:04d}",
                "parent_doc_id": r["parent_doc_id"],
                "component_id": f"{r['component_id']}_{burst_id}_{r['candidate_idx']:04d}",
                "burst_id": burst_id,
                "model_family": model_key,
                "attack_type": "ease" if use_ease else "clean",
                "slice": "slice3_fresh_2026",
                "split": "eval_ood",
                "source": f"stage1_{model_key}_{kind}",
                "domain": r["domain"],
                "is_ai": 1,
                "is_ai_edited": 0,
                "preamble_stripped": bool(preamble_stripped),
                "bge_cosine": float("nan"),
                "candidate_text": gen_text,
                "text_sha256": sha256_text(gen_text),
            }
        )

    df = pd.DataFrame(rows)
    atomic_write_parquet(df, out_cache, repo_safe=False, compression="zstd")
    return write_burst_manifest(
        cfg["repo_out"],
        burst_id,
        started_at,
        metadata={
            "model_key": model_key,
            "model_repo_id": spec["repo_id"],
            "model_revision": spec["revision"],
            "use_ease": use_ease,
            "ease_params": EASE_PARAMS if use_ease else None,
            "target_n": target_n,
            "generated_n": len(df),
            "preamble_stripped_count": int(df["preamble_stripped"].sum()),
            "cache_cleanup": cache_stats,
        },
        artifacts=[("stage1_candidates_cache", out_cache, "cache")],
    )


def run_b1_4_dual_sequential(cfg: Dict[str, Any], started_at: float) -> Path:
    """B1.4: Sequential Mistral-7B-v0.3 (ignore consolidated) -> unload -> SmolLM3-3B."""
    import pandas as pd

    burst_id = "B1.4"
    out_cache = _candidate_cache_path(cfg, burst_id)
    manifest_path = cfg["repo_out"] / "manifests" / f"{burst_id}.json"
    if out_cache.exists() and manifest_path.exists() and not cfg["force"]:
        print(f"[{burst_id}] Already completed ({out_cache}); skipping.")
        return manifest_path

    originals = load_slice3_originals(cfg)
    n_per_model = int(math.ceil(100 * (1.0 + cfg["overgen_ratio"])))
    all_rows: List[Dict[str, Any]] = []
    cleanup_logs: Dict[str, Any] = {}

    for sub_idx, model_key in enumerate(("mistral-7b-v0.3", "smollm3-3b")):
        prompt_rows = build_clean_generation_prompts(originals, burst_id, n_per_model)
        model, tok, spec = load_causal_lm_and_tokenizer(model_key)
        outputs = generate_batch_texts(
            model,
            tok,
            spec,
            [r["prompt"] for r in prompt_rows],
            batch_size=cfg["batch_size"],
            seed=cfg["seed"] + 4000 + sub_idx * 500,
            use_ease=False,
            min_new_tokens=200,
            max_new_tokens=320,
        )
        # Mandatory sequential unload between Mistral-7B and SmolLM3-3B on L4
        unload_cuda_objects(model, tok)
        cleanup_logs[model_key] = clean_hf_cache(min_free_gib=cfg["min_free_gib"], force=True)

        for r, (gen_text, preamble_stripped) in zip(prompt_rows, outputs):
            all_rows.append(
                {
                    "doc_id": f"s1_{burst_id}_{model_key}_clean_{r['candidate_idx']:04d}",
                    "parent_doc_id": r["parent_doc_id"],
                    "component_id": f"{r['component_id']}_{burst_id}_{model_key}_{r['candidate_idx']:04d}",
                    "burst_id": burst_id,
                    "model_family": model_key,
                    "attack_type": "clean",
                    "slice": "slice3_fresh_2026",
                    "split": "eval_ood",
                    "source": f"stage1_{model_key}_clean",
                    "domain": r["domain"],
                    "is_ai": 1,
                    "is_ai_edited": 0,
                    "preamble_stripped": bool(preamble_stripped),
                    "bge_cosine": float("nan"),
                    "candidate_text": gen_text,
                    "text_sha256": sha256_text(gen_text),
                }
            )

    df = pd.DataFrame(all_rows)
    atomic_write_parquet(df, out_cache, repo_safe=False, compression="zstd")
    return write_burst_manifest(
        cfg["repo_out"],
        burst_id,
        started_at,
        metadata={
            "models": ["mistral-7b-v0.3", "smollm3-3b"],
            "sequential_unload_enforced": True,
            "target_n_per_model": 100,
            "generated_n": len(df),
            "cache_cleanup": cleanup_logs,
        },
        artifacts=[("stage1_candidates_cache", out_cache, "cache")],
    )


def run_targeted_ai_edit_retries(
    *,
    parent_jobs: Sequence[Tuple[str, List[Dict[str, Any]]]],
    rewrite_records: List[Dict[str, Any]],
    min_bge_cosine: float,
    max_retries: int,
    generate_fn: Callable[[str, Sequence[Dict[str, Any]], int], List[Dict[str, Any]]],
    score_bge_fn: Callable[[Sequence[str], Sequence[str]], List[float]],
    partition_fn: Callable[[str, str], Optional[Dict[str, Any]]],
) -> Tuple[List[Dict[str, Any]], Dict[str, Optional[Dict[str, Any]]], Dict[str, Any]]:
    """Run targeted per-parent regeneration for ai_edit_2d parents failing BGE or spaCy eligibility."""
    part_cache: Dict[str, Optional[Dict[str, Any]]] = {}
    records = list(rewrite_records)

    parent_to_model: Dict[str, str] = {}
    parent_to_srow: Dict[str, Dict[str, Any]] = {}
    for model_key, srows in parent_jobs:
        for srow in srows:
            pid = str(srow["parent_doc_id"])
            parent_to_model[pid] = model_key
            parent_to_srow[pid] = srow

    def _partition_cached(doc_id: str, text: str) -> Optional[Dict[str, Any]]:
        if doc_id not in part_cache:
            part_cache[doc_id] = partition_fn(doc_id, text)
        return part_cache[doc_id]

    def _passing_parents(recs: Sequence[Dict[str, Any]]) -> set[str]:
        passed: set[str] = set()
        ai_edit_recs = [r for r in recs if str(r.get("attack_type")) == "ai_edit_2d"]
        ai_edit_recs.sort(
            key=lambda r: (float(r.get("bge_cosine", -1.0)), str(r.get("doc_id", ""))),
            reverse=True,
        )
        for rec in ai_edit_recs:
            pid = str(rec["parent_doc_id"])
            if pid in passed:
                continue
            if float(rec.get("bge_cosine", float("nan"))) < float(min_bge_cosine):
                continue
            if _partition_cached(str(rec["doc_id"]), str(rec["candidate_text"])) is not None:
                passed.add(pid)
        return passed

    passed_parents = _passing_parents(records)
    failed_parents = [pid for pid in parent_to_srow if pid not in passed_parents]
    retry_log: List[Dict[str, Any]] = []

    for retry_round in range(1, max(0, int(max_retries)) + 1):
        if not failed_parents:
            break
        by_model: Dict[str, List[Dict[str, Any]]] = {}
        for pid in failed_parents:
            m_key = parent_to_model[pid]
            by_model.setdefault(m_key, []).append(parent_to_srow[pid])

        new_recs: List[Dict[str, Any]] = []
        for model_key, _ in parent_jobs:
            srows = by_model.get(model_key)
            if not srows:
                continue
            new_recs.extend(generate_fn(model_key, srows, retry_round))

        if new_recs:
            new_cosines = score_bge_fn(
                [r["source_text"] for r in new_recs],
                [r["candidate_text"] for r in new_recs],
            )
            for rec, cos_val in zip(new_recs, new_cosines):
                rec["bge_cosine"] = float(cos_val)
            records.extend(new_recs)

        newly_passed = _passing_parents(new_recs)
        passed_parents.update(newly_passed)
        before_n = len(failed_parents)
        failed_parents = [pid for pid in failed_parents if pid not in passed_parents]
        retry_log.append(
            {
                "retry_round": retry_round,
                "attempted_parents": before_n,
                "recovered_parents": before_n - len(failed_parents),
                "remaining_failed_parents": len(failed_parents),
            }
        )

    stats = {
        "max_retries": int(max_retries),
        "rounds_executed": len(retry_log),
        "remaining_failed_parents": len(failed_parents),
        "rounds": retry_log,
    }
    return records, part_cache, stats


def merge_phase2_manifests(p1_manifest: Any, s1_manifest_df: Any) -> Any:
    """Concat Phase-1 and Stage-1 manifests and normalize is_ai_edited to non-null int."""
    import pandas as pd

    phase2_manifest = pd.concat([p1_manifest, s1_manifest_df], ignore_index=True)
    if "is_ai_edited" not in phase2_manifest.columns:
        phase2_manifest["is_ai_edited"] = 0
    phase2_manifest["is_ai_edited"] = phase2_manifest["is_ai_edited"].fillna(0).astype(int)
    phase2_manifest = phase2_manifest.drop_duplicates(subset=["doc_id"], keep="last").reset_index(drop=True)
    return phase2_manifest


def run_b1_7_rewrites_and_phase2_manifest(cfg: Dict[str, Any], started_at: float) -> Path:
    """B1.7: Paraphrase (200), Lex-Sub (100), 2D AI-Edit (200) + BGE>=0.80 + spaCy + Phase-2 manifest."""
    import pandas as pd

    burst_id = "B1.7"
    manifest_path = cfg["repo_out"] / "manifests" / f"{burst_id}.json"
    phase2_manifest_path = cfg["repo_out"] / "data" / "spine_manifest.parquet"
    phase2_text_path = cfg["cache_out"] / "spine_v1.parquet"
    if manifest_path.exists() and phase2_manifest_path.exists() and phase2_text_path.exists() and not cfg["force"]:
        print(f"[{burst_id}] Phase-2 manifest & cache already exist; skipping.")
        return manifest_path

    # Load prior B1.1-B1.6 candidate caches
    prior_dfs: Dict[str, Any] = {}
    for prev_id in ("B1.1", "B1.2", "B1.3", "B1.4", "B1.5", "B1.6"):
        p = _candidate_cache_path(cfg, prev_id)
        if not p.exists():
            alt = cfg["data_dir"] / "stage1" / f"{prev_id}_candidates.parquet"
            p = alt if alt.exists() else p
        if not p.exists():
            raise FileNotFoundError(f"Missing prerequisite candidate cache for {prev_id}: {p}")
        prior_dfs[prev_id] = pd.read_parquet(p)

    originals = load_slice3_originals(cfg)

    # Prepare cross-family paraphrase, lex-sub, and 2D AI-edited pools with ~10% buffer
    clean_pool = pd.concat(
        [prior_dfs["B1.1"], prior_dfs["B1.2"], prior_dfs["B1.3"], prior_dfs["B1.4"]],
        ignore_index=True,
    )
    non_mistral_clean = clean_pool[clean_pool["model_family"] != "mistral-7b-v0.3"].reset_index(drop=True)
    mistral_clean = clean_pool[clean_pool["model_family"] == "mistral-7b-v0.3"].reset_index(drop=True)

    # Cross-family split: Mistral paraphrases non-Mistral clean (165 cand -> 150) & SmolLM3 paraphrases Mistral (55 cand -> 50)
    para_mistral_src = [
        {
            "parent_doc_id": str(r["doc_id"]),
            "component_id": str(r["component_id"]),
            "domain": str(r["domain"]),
            "source_family": str(r["model_family"]),
            "source_text": str(r["candidate_text"]),
        }
        for _, r in non_mistral_clean.head(165).iterrows()
    ]
    para_smol_src = [
        {
            "parent_doc_id": str(r["doc_id"]),
            "component_id": str(r["component_id"]),
            "domain": str(r["domain"]),
            "source_family": str(r["model_family"]),
            "source_text": str(r["candidate_text"]),
        }
        for _, r in mistral_clean.head(55).iterrows()
    ]

    # Lex-sub split: 56 Mistral (on non-Mistral) + 56 SmolLM3 (on Mistral/mixed) -> 100 target
    lex_mistral_src = [
        {
            "parent_doc_id": str(r["doc_id"]),
            "component_id": str(r["component_id"]),
            "domain": str(r["domain"]),
            "source_family": str(r["model_family"]),
            "source_text": str(r["candidate_text"]),
        }
        for _, r in non_mistral_clean.iloc[165 : 165 + 56].iterrows()
    ]
    lex_smol_src = [
        {
            "parent_doc_id": str(r["doc_id"]),
            "component_id": str(r["component_id"]),
            "domain": str(r["domain"]),
            "source_family": str(r["model_family"]),
            "source_text": str(r["candidate_text"]),
        }
        for _, r in mistral_clean.iloc[55 : 55 + 56].iterrows()
    ]

    # 2D AI-edited human controls: 1-to-1 matched to ALL 200 held-out unedited Slice-3 originals
    # 100 edited by Mistral-7B-v0.3 + 100 edited by SmolLM3-3B (with targeted retry loop up to --max-retries)
    edit_mistral_src = [
        {
            "parent_doc_id": str(r["doc_id"]),
            "component_id": str(r.get("component_id", f"s3_{r['doc_id']}")),
            "domain": str(r.get("domain", r.get("source", "general"))),
            "source_family": "human_original",
            "source_text": str(r["_src_text"]),
        }
        for _, r in originals.iloc[:100].iterrows()
    ]
    edit_smol_src = [
        {
            "parent_doc_id": str(r["doc_id"]),
            "component_id": str(r.get("component_id", f"s3_{r['doc_id']}")),
            "domain": str(r.get("domain", r.get("source", "general"))),
            "source_family": "human_original",
            "source_text": str(r["_src_text"]),
        }
        for _, r in originals.iloc[100:200].iterrows()
    ]

    rewrite_records: List[Dict[str, Any]] = []
    cleanup_logs: Dict[str, Any] = {}

    model_jobs = [
        ("mistral-7b-v0.3", [("paraphrase", para_mistral_src), ("lex_sub", lex_mistral_src), ("ai_edit_2d", edit_mistral_src)]),
        ("smollm3-3b", [("paraphrase", para_smol_src), ("lex_sub", lex_smol_src), ("ai_edit_2d", edit_smol_src)]),
    ]

    for m_idx, (model_key, subjobs) in enumerate(model_jobs):
        model, tok, spec = load_causal_lm_and_tokenizer(model_key)
        for j_idx, (mode, src_rows) in enumerate(subjobs):
            if not src_rows:
                continue
            prompts = build_rewrite_prompts(src_rows, mode)
            # Generate 2 initial candidates for 2D AI-edits, then targeted retries handle any remaining failures.
            n_attempts = 2 if mode == "ai_edit_2d" else 1
            for att in range(n_attempts):
                outs = generate_batch_texts(
                    model,
                    tok,
                    spec,
                    prompts,
                    batch_size=cfg["batch_size"],
                    seed=cfg["seed"] + 7000 + m_idx * 1000 + j_idx * 100 + att * 17,
                    use_ease=False,
                    min_new_tokens=180,
                    max_new_tokens=320,
                )
                for k, (srow, (gen_txt, stripped)) in enumerate(zip(src_rows, outs)):
                    rewrite_records.append(
                        {
                            "doc_id": f"s1_B1.7_{mode}_{model_key}_{k:04d}_a{att}",
                            "parent_doc_id": srow["parent_doc_id"],
                            "component_id": srow["component_id"],
                            "burst_id": burst_id,
                            "model_family": model_key,
                            "attack_type": mode,
                            "slice": "slice3_fresh_2026",
                            "split": "eval_ood",
                            "source": f"stage1_{mode}_{model_key}",
                            "domain": srow["domain"],
                            "is_ai": 0 if mode == "ai_edit_2d" else 1,
                            "is_ai_edited": 1 if mode == "ai_edit_2d" else 0,
                            "preamble_stripped": bool(stripped),
                            "source_text": srow["source_text"],
                            "candidate_text": gen_txt,
                            "text_sha256": sha256_text(gen_txt),
                        }
                    )
        # Mandatory sequential unload between Mistral-7B and SmolLM3-3B
        unload_cuda_objects(model, tok)
        cleanup_logs[model_key] = clean_hf_cache(min_free_gib=cfg["min_free_gib"], force=True)

    # Verify semantic preservation via BAAI/bge-base-en-v1.5 (cosine >= 0.80)
    bge_cosines = compute_bge_cosines(
        [r["source_text"] for r in rewrite_records],
        [r["candidate_text"] for r in rewrite_records],
        batch_size=max(16, cfg["batch_size"]),
    )
    for r, cos_val in zip(rewrite_records, bge_cosines):
        r["bge_cosine"] = float(cos_val)

    # Load pinned spaCy 3.8.18 + lightweight tokenizer JSONs (ModernBERT-L, RoBERTa-L, DeBERTa-v3-L)
    nlp = ensure_pinned_spacy()
    toks = load_lightweight_tokenizers()

    # Targeted per-parent retry loop wired to --max-retries when any ai_edit_2d parent fails BGE>=0.80 or spaCy
    def _generate_ai_edit_retry(
        model_key: str,
        failed_srows: Sequence[Dict[str, Any]],
        retry_round: int,
    ) -> List[Dict[str, Any]]:
        m_idx = 0 if model_key == "mistral-7b-v0.3" else 1
        model, tok, spec = load_causal_lm_and_tokenizer(model_key)
        prompts = build_rewrite_prompts(failed_srows, "ai_edit_2d")
        outs = generate_batch_texts(
            model,
            tok,
            spec,
            prompts,
            batch_size=cfg["batch_size"],
            seed=cfg["seed"] + 7000 + retry_round * 10000 + m_idx * 1000 + 91,
            use_ease=False,
            min_new_tokens=180,
            max_new_tokens=320,
        )
        unload_cuda_objects(model, tok)
        cleanup_logs[f"{model_key}_retry_r{retry_round}"] = clean_hf_cache(
            min_free_gib=cfg["min_free_gib"], force=True
        )
        out_recs: List[Dict[str, Any]] = []
        for k, (srow, (gen_txt, stripped)) in enumerate(zip(failed_srows, outs)):
            out_recs.append(
                {
                    "doc_id": f"s1_B1.7_ai_edit_2d_{model_key}_r{retry_round}_{k:04d}",
                    "parent_doc_id": srow["parent_doc_id"],
                    "component_id": srow["component_id"],
                    "burst_id": burst_id,
                    "model_family": model_key,
                    "attack_type": "ai_edit_2d",
                    "slice": "slice3_fresh_2026",
                    "split": "eval_ood",
                    "source": f"stage1_ai_edit_2d_{model_key}",
                    "domain": srow["domain"],
                    "is_ai": 0,
                    "is_ai_edited": 1,
                    "preamble_stripped": bool(stripped),
                    "source_text": srow["source_text"],
                    "candidate_text": gen_txt,
                    "text_sha256": sha256_text(gen_txt),
                }
            )
        return out_recs

    rewrite_records, part_cache, ai_edit_retry_stats = run_targeted_ai_edit_retries(
        parent_jobs=[("mistral-7b-v0.3", edit_mistral_src), ("smollm3-3b", edit_smol_src)],
        rewrite_records=rewrite_records,
        min_bge_cosine=cfg["min_bge_cosine"],
        max_retries=cfg["max_retries"],
        generate_fn=_generate_ai_edit_retry,
        score_bge_fn=lambda srcs, rews: compute_bge_cosines(srcs, rews, batch_size=max(16, cfg["batch_size"])),
        partition_fn=lambda did, txt: partition_stage1_document(did, txt, nlp, toks),
    )

    rew_df = pd.DataFrame(rewrite_records)
    atomic_write_parquet(rew_df, _candidate_cache_path(cfg, burst_id), repo_safe=False, compression="zstd")

    # Assemble exact 1,200 Stage-1 docs:
    # 500 clean (100/family) + 200 EASE (100 Qwen3 + 100 OLMo3) + 200 paraphrase + 100 lex-sub + 200 paired 2D AI-edited
    selected_manifest_rows: List[Dict[str, Any]] = []
    selected_text_rows: List[Dict[str, Any]] = []
    bucket_counts: Dict[str, int] = {}

    def _select_bucket(
        cand_df: Any,
        bucket_name: str,
        target_count: int,
        *,
        require_bge: bool = False,
        dedupe_parent: bool = False,
    ) -> None:
        picked = 0
        seen_parents: set[str] = set()
        ordered = cand_df.sort_values(
            by=["bge_cosine", "doc_id"] if require_bge else ["doc_id"],
            ascending=[False, True] if require_bge else [True],
        )
        for _, row in ordered.iterrows():
            if picked >= target_count:
                break
            if require_bge and float(row["bge_cosine"]) < cfg["min_bge_cosine"]:
                continue
            parent_id = str(row["parent_doc_id"])
            if dedupe_parent and parent_id in seen_parents:
                continue
            did = str(row["doc_id"])
            cached_part = part_cache.get(did) if did in part_cache else partition_stage1_document(
                did, str(row["candidate_text"]), nlp, toks
            )
            if cached_part is None:
                continue
            part = dict(cached_part)
            clipped_text = part.pop("clipped_text")
            if dedupe_parent:
                seen_parents.add(parent_id)
            manifest_row = {
                "doc_id": did,
                "source": str(row["source"]),
                "split": str(row["split"]),
                "sub_slice": str(row["slice"]),
                "domain": str(row["domain"]),
                "model": str(row["model_family"]),
                "attack": str(row["attack_type"]),
                "is_ai": int(row["is_ai"]),
                "is_ai_edited": int(row["is_ai_edited"]),
                "esl_group": "ai_edited" if int(row["is_ai_edited"]) == 1 else "ai",
                "cefr_level": "",
                "pair_id": parent_id,
                "source_id": parent_id,
                "prompt_id": parent_id,
                "component_id": str(row["component_id"]),
                "bge_cosine": float(row["bge_cosine"]) if pd.notna(row["bge_cosine"]) else float("nan"),
                **part,
            }
            selected_manifest_rows.append(manifest_row)
            selected_text_rows.append(
                {
                    "doc_id": did,
                    "full_text": clipped_text,
                    "text_sha256": manifest_row["text_sha256"],
                }
            )
            picked += 1
        bucket_counts[bucket_name] = picked
        if picked < target_count:
            raise RuntimeError(
                f"Stage-1 bucket {bucket_name!r} yielded {picked}/{target_count} eligible docs "
                "(increase --overgen-ratio or --max-retries, or rerun candidate burst)."
            )

    _select_bucket(prior_dfs["B1.1"], "clean_qwen3", 100)
    _select_bucket(prior_dfs["B1.2"], "clean_olmo3", 100)
    _select_bucket(prior_dfs["B1.3"], "clean_granite", 100)
    _select_bucket(prior_dfs["B1.4"][prior_dfs["B1.4"]["model_family"] == "mistral-7b-v0.3"], "clean_mistral", 100)
    _select_bucket(prior_dfs["B1.4"][prior_dfs["B1.4"]["model_family"] == "smollm3-3b"], "clean_smollm3", 100)
    _select_bucket(prior_dfs["B1.5"], "ease_qwen3", 100)
    _select_bucket(prior_dfs["B1.6"], "ease_olmo3", 100)
    _select_bucket(rew_df[rew_df["attack_type"] == "paraphrase"], "paraphrase", 200, require_bge=True, dedupe_parent=True)
    _select_bucket(rew_df[rew_df["attack_type"] == "lex_sub"], "lex_sub", 100, require_bge=True, dedupe_parent=True)
    _select_bucket(rew_df[rew_df["attack_type"] == "ai_edit_2d"], "ai_edit_2d", 200, require_bge=True, dedupe_parent=True)

    assert len(selected_manifest_rows) == 1200, f"Expected 1200 Stage-1 rows, got {len(selected_manifest_rows)}"

    # Merge onto Phase-1 pre-gen spine (6,400) -> Phase-2 spine (7,600)
    p1_manifest_path, p1_text_path = locate_phase1_inputs(cfg)
    p1_manifest = pd.read_parquet(p1_manifest_path)
    p1_text = pd.read_parquet(p1_text_path)
    text_col = next((c for c in ("full_text", "text", "clipped_text", "raw_text") if c in p1_text.columns), "full_text")
    p1_text_norm = p1_text[["doc_id", text_col]].rename(columns={text_col: "full_text"})
    if "text_sha256" in p1_text.columns:
        p1_text_norm["text_sha256"] = p1_text["text_sha256"]
    else:
        p1_text_norm["text_sha256"] = p1_text_norm["full_text"].map(lambda s: sha256_text(str(s)))

    s1_manifest_df = pd.DataFrame(selected_manifest_rows)
    s1_text_df = pd.DataFrame(selected_text_rows)

    phase2_manifest = merge_phase2_manifests(p1_manifest, s1_manifest_df)
    phase2_text = pd.concat([p1_text_norm, s1_text_df], ignore_index=True)
    phase2_text = phase2_text.drop_duplicates(subset=["doc_id"], keep="last").reset_index(drop=True)

    # Hard privacy assertion & atomic writes
    atomic_write_parquet(phase2_manifest, phase2_manifest_path, repo_safe=True, compression="zstd")
    atomic_write_parquet(phase2_text, phase2_text_path, repo_safe=False, compression="zstd")

    bge_pass_rate = float((rew_df["bge_cosine"] >= cfg["min_bge_cosine"]).mean()) if len(rew_df) else 0.0
    return write_burst_manifest(
        cfg["repo_out"],
        burst_id,
        started_at,
        metadata={
            "stage1_selected_rows": len(s1_manifest_df),
            "phase2_total_rows": len(phase2_manifest),
            "bucket_counts": bucket_counts,
            "bge_model": MODEL_SPECS["bge-base-en-v1.5"],
            "bge_min_cosine": cfg["min_bge_cosine"],
            "bge_candidate_pass_rate": round(bge_pass_rate, 4),
            "ai_edit_retry_stats": ai_edit_retry_stats,
            "spacy_version": "3.8.18",
            "tokenizers_loaded": {k: {"repo_id": v[0], "revision": v[1]} for k, v in TOKENIZER_REFS.items()},
            "cache_cleanup": cleanup_logs,
        },
        artifacts=[
            ("phase2_spine_manifest", phase2_manifest_path, "repo"),
            ("phase2_spine_text_cache", phase2_text_path, "cache"),
        ],
    )


def main(argv: Optional[Sequence[str]] = None) -> int:
    started_at = time.time()
    cfg = parse_runtime_config(argv)
    burst_id = cfg["burst_id"]

    if burst_id == "B1.1":
        manifest = run_single_model_gen_burst(
            cfg, burst_id="B1.1", model_key="qwen3-8b", target_n=100, use_ease=False, started_at=started_at
        )
    elif burst_id == "B1.2":
        manifest = run_single_model_gen_burst(
            cfg, burst_id="B1.2", model_key="olmo3-7b", target_n=100, use_ease=False, started_at=started_at
        )
    elif burst_id == "B1.3":
        manifest = run_single_model_gen_burst(
            cfg, burst_id="B1.3", model_key="granite-3.3-8b", target_n=100, use_ease=False, started_at=started_at
        )
    elif burst_id == "B1.4":
        manifest = run_b1_4_dual_sequential(cfg, started_at=started_at)
    elif burst_id == "B1.5":
        manifest = run_single_model_gen_burst(
            cfg, burst_id="B1.5", model_key="qwen3-8b", target_n=100, use_ease=True, started_at=started_at
        )
    elif burst_id == "B1.6":
        manifest = run_single_model_gen_burst(
            cfg, burst_id="B1.6", model_key="olmo3-7b", target_n=100, use_ease=True, started_at=started_at
        )
    elif burst_id == "B1.7":
        manifest = run_b1_7_rewrites_and_phase2_manifest(cfg, started_at=started_at)
    else:
        raise ValueError(f"Unhandled burst_id={burst_id}")

    print(f"[{burst_id}] Completed -> {manifest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
