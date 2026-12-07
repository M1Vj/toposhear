"""Shared runtime, privacy, serialization, and math utilities for TOPOSHEAR Colab bursts.

Design invariants:
- Zero ``google.colab`` imports.
- Dual-mode execution: supports both remote IPython kernel execution (where ``__file__``
  may be unset and ``sys.argv`` carries kernel flags) and standalone CLI invocation
  (``--data-dir ~/.cache/toposhear``).
- Strict public/private output separation:
  * ``OUT_DIR / "repo"`` receives ONLY text-free numeric/metadata artifacts (<= 10 MiB).
  * ``OUT_DIR / "cache"`` receives private Zstd text caches (synced out-of-repo only).
- Deterministic SHA-256 seeding, hash-ranking, and artifact manifests.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone
import gc
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import platform
import re
import shutil
import subprocess
import sys
import time
import unicodedata
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

# Avoid Colab UI secret-vault 30s timeout and enable fast Xet transfers everywhere.
os.environ.setdefault("HF_HUB_DISABLE_IMPLICIT_TOKEN", "1")
os.environ.setdefault("HF_XET_HIGH_PERFORMANCE", "1")

# ---------------------------------------------------------------------------
# Canonical constants, pinned SHAs, and privacy boundaries
# ---------------------------------------------------------------------------

DEFAULT_SEED = 20261206
MAX_REPO_ARTIFACT_BYTES = 10 * 1024 * 1024  # 10 MiB hard ceiling

FORBIDDEN_TEXT_COLUMNS = frozenset(
    {
        "full_text",
        "generation",
        "human_written_text",
        "edited_text",
        "llm_generated_text",
        "raw_text",
        "text",
        "essay",
        "prompt_text",
    }
)

CONTENT_POS = frozenset({"NOUN", "PROPN", "VERB", "ADJ", "ADV", "NUM"})
FUNCTION_POS = frozenset({"DET", "ADP", "AUX", "CCONJ", "SCONJ", "PRON", "PART"})

PRIMARY_N0 = 16  # |U_C| = |U_F| = 16, |U| = 32
PRIMARY_B_SUB = 10
PRIMARY_NULL_A_REPS = 6
MAX_INTERVENTION_FERTILITY = 4
MIN_POS_COUNT = 28
MIN_POOL_COUNT = 12
ROBERTA_MAX_SUBWORDS = 480
DEBERTA_MAX_SUBWORDS = 508

LAPLACE_TAU_NTS = 0.02
LAPLACE_TAU_SRTD = 0.05
LAPLACE_TAU_LANDSCAPE = 0.05
NORM_EPS = 1e-12

PINNED_MODELS: Dict[str, Dict[str, Any]] = {
    "modernbert-large": {
        "repo_id": "answerdotai/ModernBERT-large",
        "revision": "45bb4654a4d5",
        "layers": (10, 20, 26),
        "num_layers": 28,
        "use_safetensors": True,
        "supports_mlm_infill": True,
    },
    "modernbert-base": {
        "repo_id": "answerdotai/ModernBERT-base",
        "revision": "8949b909ec90",
        "layers": (8, 15, 20),
        "num_layers": 22,
        "use_safetensors": True,
        "supports_mlm_infill": True,
    },
    "roberta-large": {
        "repo_id": "FacebookAI/roberta-large",
        "revision": "722cf37b1afa",
        "layers": (8, 17, 22),
        "num_layers": 24,
        "use_safetensors": True,
        "supports_mlm_infill": True,
    },
    "roberta-base": {
        "repo_id": "FacebookAI/roberta-base",
        "revision": "e2da8e2f811d",
        "layers": (4, 8, 11),
        "num_layers": 12,
        "use_safetensors": True,
        "supports_mlm_infill": True,
    },
    "deberta-v3-large": {
        "repo_id": "microsoft/deberta-v3-large",
        "revision": "64a8c8eab3e3",
        "layers": (8, 17, 22),
        "num_layers": 24,
        "use_safetensors": False,
        "attn_implementation": "eager",
        "supports_mlm_infill": False,
    },
    "qwen2.5-1.5b": {
        "repo_id": "Qwen/Qwen2.5-1.5B",
        "revision": "8faed761d45a",
        "use_safetensors": True,
    },
    "qwen2.5-1.5b-instruct": {
        "repo_id": "Qwen/Qwen2.5-1.5B-Instruct",
        "revision": "989aa7980e4c",
        "use_safetensors": True,
    },
    "falcon-7b": {
        "repo_id": "tiiuae/falcon-7b",
        "revision": "ec89142b67d7",
        "use_safetensors": True,
        "trust_remote_code": False,
        "ignore_patterns": ["*.bin", "coreml/*"],
    },
    "falcon-7b-instruct": {
        "repo_id": "tiiuae/falcon-7b-instruct",
        "revision": "8782b5c5d8c9",
        "use_safetensors": True,
        "trust_remote_code": False,
        "ignore_patterns": ["*.bin", "coreml/*"],
    },
}

PINNED_DATASETS: Dict[str, Dict[str, Any]] = {
    "raid": {
        "repo_id": "liamdugan/raid",
        "revision": "865cac741884",
        "filename": "train.csv",
    },
    "detectrl_x": {
        "repo_id": "WUJUNCHAO/DetectRL-X",
        "revision": "cab73b0b0178",
    },
    "wi_locness": {
        "url": "https://www.cl.cam.ac.uk/research/nl/bea2019st/data/wi+locness_v2.1.bea19.tar.gz",
    },
    "ellipse": {
        "repo_url": "https://github.com/scrosseye/ELLIPSE-Corpus",
        "raw_base": "https://raw.githubusercontent.com/scrosseye/ELLIPSE-Corpus/main",
        "test_zip_password": "ellipse_test",
    },
    "persuade": {
        "repo_id": "nlpatunt/D_persuade_2",
        "revision": "e46574c188a8",
    },
    "mage": {
        "repo_id": "yaful/MAGE",
        "revision": "342663f0a2b7",
        "filename": "test.csv",
    },
}

# Pre-registered DetectRL-X iterative preamble-strip regexes
PREAMBLE_PATTERNS: Tuple[re.Pattern[str], ...] = (
    re.compile(
        r"^(?:(?:Sure|Certainly|Of course)[!,.:]?\s*)+(?:Here(?:'s| is| are)[^:\n]*:\s*)?",
        re.IGNORECASE,
    ),
    re.compile(r"^(?:Here(?:'s| is| are)[^:\n]*:\s*)", re.IGNORECASE),
    re.compile(r"^(?:Title|Abstract|Response):\s*", re.IGNORECASE),
)

# Multi-sentence courtesy diagnostic pattern: catches residual courtesy heads after stripping
MULTI_SENTENCE_COURTESY_RE = re.compile(
    r"^(?:Sure|Certainly|Of course|Absolutely|Happy to|I(?:'d| would) be happy to|"
    r"I can (?:certainly |gladly )?help|Here(?:'s| is| are))[^.!?\n]{0,140}[.!?]\s+",
    re.IGNORECASE,
)


# ---------------------------------------------------------------------------
# Dual-mode runtime configuration & path bootstrap
# ---------------------------------------------------------------------------


@dataclass
class BurstRuntimeConfig:
    burst_name: str
    repo_dir: Path
    data_dir: Path
    out_dir: Path
    repo_out_dir: Path
    cache_out_dir: Path
    seed: int
    extra: Dict[str, Any]

    def ensure_dirs(self) -> None:
        (self.repo_out_dir / "results").mkdir(parents=True, exist_ok=True)
        (self.repo_out_dir / "manifests").mkdir(parents=True, exist_ok=True)
        (self.repo_out_dir / "data").mkdir(parents=True, exist_ok=True)
        self.cache_out_dir.mkdir(parents=True, exist_ok=True)
        self.data_dir.mkdir(parents=True, exist_ok=True)


def add_common_args(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
    parser.add_argument(
        "--repo-dir",
        default=None,
        help="Repository checkout directory (env: TOPOSHEAR_REPO_DIR, default: /content/toposhear).",
    )
    parser.add_argument(
        "--data-dir",
        default=None,
        help="Private text cache directory (env: TOPOSHEAR_DATA_DIR, default: /content/toposhear/cache).",
    )
    parser.add_argument(
        "--out-dir",
        default=None,
        help="Root output directory containing repo/ and cache/ (env: TOPOSHEAR_OUT_DIR).",
    )
    parser.add_argument(
        "--burst-config",
        default=None,
        help="Optional JSON config override (default: <repo_dir>/burst_config.json if present).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help=f"Deterministic seed override (default: {DEFAULT_SEED}).",
    )
    return parser


def _load_burst_config_json(path: Optional[Path], burst_name: str) -> Dict[str, Any]:
    if path is None or not path.is_file():
        return {}
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:
        print(f"[common] Warning: failed to parse burst config {path}: {exc}", flush=True)
        return {}
    if not isinstance(raw, dict):
        return {}
    merged: Dict[str, Any] = {
        k: v for k, v in raw.items() if not isinstance(v, dict) or k == "extra"
    }
    section = raw.get(burst_name)
    if isinstance(section, dict):
        merged.update(section)
    return merged


def resolve_runtime_config(
    parser: argparse.ArgumentParser,
    burst_name: str,
    argv: Optional[Sequence[str]] = None,
) -> Tuple[BurstRuntimeConfig, argparse.Namespace]:
    """Parse CLI args safely under both IPython kernel execution and standalone CLI.

    Precedence: explicit CLI flags > burst_config.json > env vars > Colab defaults.
    """
    args, unknown = parser.parse_known_args(list(argv) if argv is not None else None)
    if unknown:
        print(f"[{burst_name}] Ignored non-CLI kernel/extra args: {unknown}", flush=True)

    env_repo = os.environ.get("TOPOSHEAR_REPO_DIR")
    default_repo = Path(env_repo).expanduser() if env_repo else Path("/content/toposhear")
    if not default_repo.exists() and (Path.cwd() / "scripts" / "colab").is_dir():
        default_repo = Path.cwd()

    repo_dir = Path(args.repo_dir).expanduser() if args.repo_dir else default_repo

    cfg_path_str = args.burst_config or os.environ.get("TOPOSHEAR_BURST_CONFIG")
    cfg_path = Path(cfg_path_str).expanduser() if cfg_path_str else (repo_dir / "burst_config.json")
    cfg_json = _load_burst_config_json(cfg_path, burst_name)

    if not args.repo_dir and cfg_json.get("repo_dir"):
        repo_dir = Path(str(cfg_json["repo_dir"])).expanduser()

    data_dir_val = (
        args.data_dir
        or cfg_json.get("data_dir")
        or os.environ.get("TOPOSHEAR_DATA_DIR")
        or str(repo_dir / "cache")
    )
    out_dir_val = (
        args.out_dir
        or cfg_json.get("out_dir")
        or os.environ.get("TOPOSHEAR_OUT_DIR")
        or str(repo_dir / "outputs")
    )
    seed_val = (
        args.seed
        if args.seed is not None
        else int(cfg_json.get("seed", os.environ.get("TOPOSHEAR_SEED", DEFAULT_SEED)))
    )

    data_dir = Path(str(data_dir_val)).expanduser()
    out_dir = Path(str(out_dir_val)).expanduser()
    cfg = BurstRuntimeConfig(
        burst_name=burst_name,
        repo_dir=repo_dir,
        data_dir=data_dir,
        out_dir=out_dir,
        repo_out_dir=out_dir / "repo",
        cache_out_dir=out_dir / "cache",
        seed=seed_val,
        extra=cfg_json,
    )
    cfg.ensure_dirs()

    for p in (repo_dir / "src", repo_dir):
        ps = str(p)
        if ps not in sys.path:
            sys.path.insert(0, ps)

    return cfg, args


# ---------------------------------------------------------------------------
# Package installation, system telemetry & cleanup helpers
# ---------------------------------------------------------------------------


def _requirement_satisfied(spec: str) -> bool:
    """Return True if a PEP 508 package requirement is already installed and satisfied."""
    try:
        from packaging.requirements import Requirement
        from packaging.version import Version
    except Exception:
        return False

    try:
        req = Requirement(spec)
        installed_ver = importlib.metadata.version(req.name)
    except Exception:
        return False

    if not req.specifier:
        return True
    try:
        return Version(installed_ver) in req.specifier
    except Exception:
        return False


def ensure_packages(pkgs: Sequence[str], *, upgrade_missing: bool = True) -> List[str]:
    """Install only missing/out-of-range packages via ``pip install -q``."""
    missing = [spec for spec in pkgs if not _requirement_satisfied(spec)]
    if not missing:
        return []
    cmd = [sys.executable, "-m", "pip", "install", "-q"]
    if upgrade_missing:
        cmd.append("--upgrade")
    cmd.extend(missing)
    print(f"[common] Installing packages: {' '.join(missing)}", flush=True)
    subprocess.check_call(cmd)
    if any(p.lower().startswith("hf_transfer") or p.lower().startswith("hf-transfer") for p in pkgs):
        os.environ.setdefault("HF_XET_HIGH_PERFORMANCE", "1")
    if any(p.lower().startswith("protobuf") for p in missing):
        for mod_name in list(sys.modules):
            if mod_name == "google.protobuf" or mod_name.startswith("google.protobuf."):
                sys.modules.pop(mod_name, None)
    return missing


def ensure_sentencepiece_protobuf_compat() -> None:
    """Ensure protobuf runtime >= sentencepiece gencode (fixes Colab py3.13 protobuf 6.33 vs 7.36)."""
    try:
        from sentencepiece import sentencepiece_model_pb2  # noqa: F401
        return
    except Exception as exc:
        msg = str(exc)
        if "Protobuf" not in msg and "protobuf" not in msg and "gencode" not in msg:
            return
    print("[common] Upgrading protobuf for sentencepiece gencode compatibility...", flush=True)
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "--upgrade", "protobuf"])
    for mod_name in list(sys.modules):
        if (
            mod_name == "google.protobuf"
            or mod_name.startswith("google.protobuf.")
            or mod_name == "sentencepiece"
            or mod_name.startswith("sentencepiece.")
        ):
            sys.modules.pop(mod_name, None)


def load_deberta_tokenizer(repo_id: str, revision: str) -> Any:
    """Load DeBERTa-v3 SentencePiece tokenizer safely across transformers 4.57+ and 5.x."""
    from transformers import AutoTokenizer

    ensure_sentencepiece_protobuf_compat()
    try:
        return AutoTokenizer.from_pretrained(repo_id, revision=revision, use_fast=True)
    except Exception as exc:
        print(f"[common] DeBERTa fast tokenizer fallback ({exc}); trying use_fast=False...", flush=True)
        return AutoTokenizer.from_pretrained(repo_id, revision=revision, use_fast=False)


def native_bf16_supported() -> bool:
    """Return True only for native hardware BF16 GPUs (Ampere+ sm_80+: L4/A100/G4; False on T4 sm_75)."""
    try:
        import torch

        if not torch.cuda.is_available():
            return False
        major, _minor = torch.cuda.get_device_capability(0)
        if major < 8:
            return False
        try:
            return bool(torch.cuda.is_bf16_supported(including_emulation=False))
        except TypeError:
            return bool(torch.cuda.is_bf16_supported())
    except Exception:
        return False


def get_ram_gib() -> float:
    """Return total system RAM in GiB (Linux/macOS safe, no external deps required)."""
    if os.path.isfile("/proc/meminfo"):
        try:
            with open("/proc/meminfo", "r", encoding="utf-8") as fh:
                for line in fh:
                    if line.startswith("MemTotal:"):
                        kb = int(line.split()[1])
                        return round(kb / (1024.0 * 1024.0), 2)
        except Exception:
            pass
    try:
        pages = os.sysconf("SC_PHYS_PAGES")
        page_size = os.sysconf("SC_PAGE_SIZE")
        if pages > 0 and page_size > 0:
            return round((pages * page_size) / (1024.0**3), 2)
    except Exception:
        pass
    return 0.0


def get_disk_free_gib(path: Path = Path(".")) -> float:
    target = path if path.exists() else Path(".")
    usage = shutil.disk_usage(target)
    return round(usage.free / (1024.0**3), 2)


def log_system_telemetry(tag: str = "telemetry") -> Dict[str, Any]:
    """Collect and print GPU, VRAM, RAM, disk, and library telemetry."""
    info: Dict[str, Any] = {
        "utc": datetime.now(timezone.utc).isoformat(),
        "platform": platform.platform(),
        "python": platform.python_version(),
        "cpu_count": os.cpu_count() or 1,
        "ram_gib": get_ram_gib(),
        "disk_free_gib": get_disk_free_gib(Path("/content") if Path("/content").exists() else Path.cwd()),
        "cuda_available": False,
        "gpu_name": None,
        "vram_total_gib": 0.0,
        "vram_free_gib": 0.0,
        "bf16_supported": False,
        "torch_version": None,
        "transformers_version": None,
    }
    try:
        import torch

        info["torch_version"] = torch.__version__
        info["cuda_available"] = bool(torch.cuda.is_available())
        if torch.cuda.is_available():
            props = torch.cuda.get_device_properties(0)
            free_b, total_b = torch.cuda.mem_get_info(0)
            info["gpu_name"] = props.name
            info["compute_capability"] = f"{props.major}.{props.minor}"
            info["vram_total_gib"] = round(total_b / (1024.0**3), 2)
            info["vram_free_gib"] = round(free_b / (1024.0**3), 2)
            info["bf16_supported"] = native_bf16_supported()
    except Exception:
        pass
    try:
        import transformers

        info["transformers_version"] = transformers.__version__
    except Exception:
        pass

    print(f"[{tag}] {json.dumps(info, sort_keys=True)}", flush=True)
    return info


def cleanup_cuda() -> None:
    """Release Python and CUDA allocator caches safely."""
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            if hasattr(torch.cuda, "ipc_collect"):
                torch.cuda.ipc_collect()
    except Exception:
        pass


def clear_hf_cache(extra_dirs: Optional[Sequence[Path]] = None) -> List[str]:
    """Clear ephemeral HuggingFace hub cache directories between large model loads."""
    candidates: List[Path] = []
    hf_home = os.environ.get("HF_HOME")
    if hf_home:
        candidates.append(Path(hf_home) / "hub")
    hf_hub_cache = os.environ.get("HF_HUB_CACHE")
    if hf_hub_cache:
        candidates.append(Path(hf_hub_cache))
    candidates.append(Path.home() / ".cache" / "huggingface" / "hub")
    if extra_dirs:
        candidates.extend(Path(p) for p in extra_dirs)

    cleared: List[str] = []
    seen: set[str] = set()
    for path in candidates:
        resolved = str(path.expanduser())
        if resolved in seen:
            continue
        seen.add(resolved)
        if path.is_dir():
            try:
                shutil.rmtree(path)
                path.mkdir(parents=True, exist_ok=True)
                cleared.append(path.name)
            except Exception as exc:
                print(f"[common] Warning: failed clearing cache {path.name}: {exc}", flush=True)
    return cleared


# ---------------------------------------------------------------------------
# Hashing, privacy guards & manifest writers
# ---------------------------------------------------------------------------


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def derive_seed(*parts: Any) -> int:
    joined = "|".join(str(p) for p in parts)
    digest = hashlib.sha256(joined.encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big")


def hash_rank_key(doc_id: str, item_id: Any, salt: str = "") -> str:
    return hashlib.sha256(f"{doc_id}|{salt}|{item_id}".encode("utf-8")).hexdigest()


def verify_dataframe_repo_safe(df: pd.DataFrame, label: str = "artifact") -> None:
    """Reject any raw-text columns before writing to OUT_DIR / 'repo'."""
    bad = sorted(col for col in df.columns if str(col).lower() in FORBIDDEN_TEXT_COLUMNS)
    if bad:
        raise ValueError(
            f"Refusing to write repo artifact '{label}' containing forbidden text columns: {bad}"
        )


def write_parquet_repo_safe(
    df: pd.DataFrame,
    path: Path,
    *,
    compression: str = "zstd",
    max_bytes: int = MAX_REPO_ARTIFACT_BYTES,
) -> Dict[str, Any]:
    """Write a strictly text-free, <=10 MiB Zstd Parquet artifact into OUT_DIR / 'repo'."""
    verify_dataframe_repo_safe(df, label=path.name)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    df.to_parquet(tmp, index=False, compression=compression)
    size = tmp.stat().st_size
    if size > max_bytes:
        tmp.unlink(missing_ok=True)
        raise ValueError(
            f"Repo artifact '{path.name}' exceeds {max_bytes} bytes ({size} bytes)."
        )
    tmp.replace(path)
    return {
        "name": path.name,
        "rows": int(len(df)),
        "columns": list(df.columns),
        "bytes": int(size),
        "sha256": sha256_file(path),
    }


def write_parquet_private_cache(
    df: pd.DataFrame,
    path: Path,
    *,
    compression: str = "zstd",
) -> Dict[str, Any]:
    """Write a private Zstd Parquet text cache under OUT_DIR / 'cache'."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    df.to_parquet(tmp, index=False, compression=compression)
    tmp.replace(path)
    return {
        "name": path.name,
        "rows": int(len(df)),
        "bytes": int(path.stat().st_size),
        "sha256": sha256_file(path),
    }


def verify_cache_sha256(cache_path: Path, expected_sha256: Optional[str]) -> str:
    if not cache_path.is_file():
        raise FileNotFoundError(f"Required private cache not found: {cache_path}")
    actual = sha256_file(cache_path)
    if expected_sha256 and actual != expected_sha256:
        raise ValueError(
            f"SHA-256 mismatch for {cache_path.name}: expected {expected_sha256}, got {actual}"
        )
    return actual


def write_burst_manifest(
    out_path: Path,
    payload: Dict[str, Any],
    *,
    artifact_paths: Optional[Sequence[Path]] = None,
    base_dir: Optional[Path] = None,
) -> Path:
    """Write a deterministic JSON manifest with SHA-256 checksums of all emitted files."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    record = dict(payload)
    record.setdefault("generated_utc", datetime.now(timezone.utc).isoformat())

    artifacts: Dict[str, Dict[str, Any]] = dict(record.get("artifacts", {}))
    for fp in artifact_paths or ():
        if fp.is_file():
            try:
                key = str(fp.relative_to(base_dir)) if base_dir is not None else fp.name
            except ValueError:
                key = fp.name
            artifacts[key] = {
                "bytes": int(fp.stat().st_size),
                "sha256": sha256_file(fp),
            }
    record["artifacts"] = artifacts

    tmp = out_path.with_suffix(out_path.suffix + ".tmp")
    tmp.write_text(json.dumps(record, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    tmp.replace(out_path)
    print(
        f"[manifest] Wrote {out_path.name} ({out_path.stat().st_size} B, "
        f"{len(artifacts)} hashed artifacts)",
        flush=True,
    )
    return out_path


def find_existing_file(candidates: Sequence[Path]) -> Optional[Path]:
    for p in candidates:
        if p.is_file():
            return p
    return None


# ---------------------------------------------------------------------------
# Text normalization & pre-registered preamble stripping
# ---------------------------------------------------------------------------


_SMART_TRANSLATION = str.maketrans(
    {
        "\u2018": "'",
        "\u2019": "'",
        "\u201c": '"',
        "\u201d": '"',
        "\u2013": "-",
        "\u2014": "-",
        "\u2212": "-",
        "\u00a0": " ",
        "\u200b": "",
        "\ufeff": "",
    }
)


def normalize_text(text: str, *, strip_preambles: bool = False) -> Tuple[str, Dict[str, Any]]:
    """Canonical Unicode NFC, smart punctuation normalization, and optional iterative preamble strip."""
    if text is None:
        text = ""
    s = unicodedata.normalize("NFC", str(text)).translate(_SMART_TRANSLATION)
    s = re.sub(r"\r\n?", "\n", s)
    s = re.sub(r"[ \t]+", " ", s)
    s = re.sub(r"\n{3,}", "\n\n", s).strip()

    stripped_count = 0
    matched_patterns: List[int] = []
    if strip_preambles:
        for _ in range(5):
            changed = False
            for idx, pat in enumerate(PREAMBLE_PATTERNS):
                m = pat.match(s)
                if m and m.end() > 0:
                    s = s[m.end() :].lstrip()
                    stripped_count += 1
                    matched_patterns.append(idx)
                    changed = True
                    break
            if not changed:
                break

    courtesy_match = MULTI_SENTENCE_COURTESY_RE.match(s) is not None
    meta = {
        "preamble_stripped": stripped_count > 0,
        "preamble_strip_passes": stripped_count,
        "matched_pattern_ids": matched_patterns,
        "post_strip_courtesy_flag": courtesy_match,
        "post_strip_head": s[:120],
    }
    return s, meta


# ---------------------------------------------------------------------------
# Partitioning, adaptive quartile observer cloud, coupled Null-A & Null-B (§4.2)
# ---------------------------------------------------------------------------


def adaptive_quartile_sample(
    doc_id: str,
    indices: Sequence[int],
    doc_len: int,
    n0: int = PRIMARY_N0,
    salt: str = "observer",
) -> Tuple[List[int], float]:
    """Deterministic largest-remainder adjacent-quartile observer sampling (§4.2 Step 1)."""
    if len(indices) < n0:
        raise ValueError(f"Insufficient tokens ({len(indices)}) for observer sample n0={n0}")
    target_per_q = n0 // 4
    buckets: List[List[int]] = [[], [], [], []]
    denom = max(doc_len, 1)
    for idx in indices:
        q = min(3, int((idx * 4) // denom))
        buckets[q].append(int(idx))
    for q in range(4):
        buckets[q].sort(key=lambda i: hash_rank_key(doc_id, i, f"{salt}_q{q}"))

    taken = [min(len(buckets[q]), target_per_q) for q in range(4)]
    deficit = n0 - sum(taken)
    if deficit > 0:
        # Borrow from nearest adjacent quartile deterministically
        for q in range(4):
            need = target_per_q - taken[q]
            if need <= 0:
                continue
            donors = sorted(
                (dq for dq in range(4) if dq != q),
                key=lambda dq: (abs(dq - q), dq),
            )
            for dq in donors:
                avail = len(buckets[dq]) - taken[dq]
                if avail <= 0:
                    continue
                add = min(avail, need, deficit)
                taken[dq] += add
                need -= add
                deficit -= add
                if need == 0 or deficit == 0:
                    break
            if deficit == 0:
                break
        # Final fallback if n0 not divisible by 4
        while deficit > 0:
            best_q = max(range(4), key=lambda q: len(buckets[q]) - taken[q])
            taken[best_q] += 1
            deficit -= 1

    chosen: List[int] = []
    for q in range(4):
        chosen.extend(buckets[q][: taken[q]])
    chosen.sort()
    imbalance = float(sum(abs(taken[q] - target_per_q) for q in range(4)) / (2.0 * n0))
    return chosen, imbalance


def pick_subword_budget_exact(
    doc_id: str,
    pool_indices: Sequence[int],
    subword_lens: Dict[int, int],
    doc_len: int,
    target_budget: int,
    *,
    tol: int = 1,
    avoid_set: Optional[set[int]] = None,
    salt: str = "mask",
) -> Tuple[List[int], int]:
    """Quartile round-robin SHA-256 greedy selection with swap repair for subword budget."""
    avoid = avoid_set or set()
    denom = max(doc_len, 1)

    def _ordered_candidates(items: Sequence[int]) -> List[int]:
        buckets: List[List[int]] = [[], [], [], []]
        for idx in items:
            q = min(3, int((idx * 4) // denom))
            buckets[q].append(int(idx))
        for q in range(4):
            buckets[q].sort(key=lambda i: hash_rank_key(doc_id, i, f"{salt}_q{q}"))
        out: List[int] = []
        max_len = max((len(b) for b in buckets), default=0)
        for pos in range(max_len):
            for q in range(4):
                if pos < len(buckets[q]):
                    out.append(buckets[q][pos])
        return out

    primary = _ordered_candidates([i for i in pool_indices if i not in avoid])
    secondary = _ordered_candidates([i for i in pool_indices if i in avoid])
    candidates = primary + secondary

    selected: List[int] = []
    used = 0
    lo, hi = target_budget - tol, target_budget + tol

    for idx in candidates:
        w = int(subword_lens[idx])
        if used + w <= hi:
            selected.append(idx)
            used += w
            if used == target_budget:
                return sorted(selected), used

    # Swap repair toward exact target_budget if needed
    if not (lo <= used <= hi) or (tol == 0 and used != target_budget):
        sel_set = set(selected)
        remaining = [idx for idx in candidates if idx not in sel_set]
        # Try single-item swap first (preferring non-avoid items)
        for rem in remaining:
            w_rem = int(subword_lens[rem])
            for pos, cur in enumerate(selected):
                cand_used = used - int(subword_lens[cur]) + w_rem
                if cand_used == target_budget:
                    selected[pos] = rem
                    return sorted(selected), cand_used
        # Exact subset-sum DP fallback prioritizing primary (disjoint) candidates
        if target_budget <= 20:
            dp: Dict[int, List[int]] = {0: []}
            for idx in candidates:
                w = int(subword_lens[idx])
                if w <= 0 or w > hi:
                    continue
                for s in sorted(dp.keys(), reverse=True):
                    ns = s + w
                    if ns <= hi and ns not in dp:
                        dp[ns] = dp[s] + [idx]
                if target_budget in dp:
                    return sorted(dp[target_budget]), target_budget
            for delta in range(1, tol + 1):
                for cand_s in (target_budget - delta, target_budget + delta):
                    if cand_s in dp:
                        return sorted(dp[cand_s]), cand_s

    return sorted(selected), used


def build_coupled_null_a(
    doc_id: str,
    pool_c: Sequence[int],
    pool_f: Sequence[int],
    m_c: Sequence[int],
    m_f: Sequence[int],
    subword_lens: Dict[int, int],
    doc_len: int,
    *,
    b_sub: int = PRIMARY_B_SUB,
    num_reps: int = PRIMARY_NULL_A_REPS,
) -> Tuple[List[List[int]], Dict[str, Any]]:
    """Coupled strictly 50/50 POS-balanced Null-A packing.

    First selects content words from I_C targeting s_C in {4, 5, 6} (5 +/- 1), then
    selects function words from I_F targeting exact s_F = b_sub - s_C (tol=0).
    """
    m_c_set = set(m_c)
    m_f_set = set(m_f)
    m_union = m_c_set | m_f_set
    draws: List[List[int]] = []
    ov_c_list: List[float] = []
    ov_f_list: List[float] = []
    jacc_union_list: List[float] = []
    c_sub_fracs: List[float] = []
    exact_10_hits = 0

    for r in range(num_reps):
        c_sel, s_c = pick_subword_budget_exact(
            doc_id,
            pool_c,
            subword_lens,
            doc_len,
            target_budget=b_sub // 2,
            tol=1,
            avoid_set=m_c_set,
            salt=f"nullA_r{r}_C",
        )
        s_f_target = b_sub - s_c
        f_sel, s_f = pick_subword_budget_exact(
            doc_id,
            pool_f,
            subword_lens,
            doc_len,
            target_budget=s_f_target,
            tol=0,
            avoid_set=m_f_set,
            salt=f"nullA_r{r}_F",
        )
        # If exact s_f_target was infeasible for that s_c, try s_c in {5, 4, 6}
        if s_c + s_f != b_sub:
            for alt_sc in (5, 4, 6):
                c_alt, ac = pick_subword_budget_exact(
                    doc_id,
                    pool_c,
                    subword_lens,
                    doc_len,
                    target_budget=alt_sc,
                    tol=0,
                    avoid_set=m_c_set,
                    salt=f"nullA_r{r}_C_alt{alt_sc}",
                )
                f_alt, af = pick_subword_budget_exact(
                    doc_id,
                    pool_f,
                    subword_lens,
                    doc_len,
                    target_budget=b_sub - ac,
                    tol=0,
                    avoid_set=m_f_set,
                    salt=f"nullA_r{r}_F_alt{alt_sc}",
                )
                if ac + af == b_sub:
                    c_sel, s_c, f_sel, s_f = c_alt, ac, f_alt, af
                    break

        combined = sorted(c_sel + f_sel)
        draws.append(combined)
        if s_c + s_f == b_sub:
            exact_10_hits += 1
        c_sub_fracs.append(float(s_c / max(s_c + s_f, 1)))
        ov_c_list.append(float(len(set(c_sel) & m_c_set) / max(len(c_sel), 1)))
        ov_f_list.append(float(len(set(f_sel) & m_f_set) / max(len(f_sel), 1)))
        comb_set = set(combined)
        jacc_union_list.append(
            float(len(comb_set & m_union) / max(len(comb_set | m_union), 1))
        )

    inter_jaccs: List[float] = []
    for i in range(len(draws)):
        si = set(draws[i])
        for j in range(i + 1, len(draws)):
            sj = set(draws[j])
            inter_jaccs.append(float(len(si & sj) / max(len(si | sj), 1)))

    stats = {
        "exact_10_rate": float(exact_10_hits / max(num_reps, 1)),
        "mean_c_sub_frac": float(np.mean(c_sub_fracs)) if c_sub_fracs else 0.0,
        "ov_C": float(np.mean(ov_c_list)) if ov_c_list else 0.0,
        "ov_F": float(np.mean(ov_f_list)) if ov_f_list else 0.0,
        "jacc_union": float(np.mean(jacc_union_list)) if jacc_union_list else 0.0,
        "inter_draw_jacc": float(np.mean(inter_jaccs)) if inter_jaccs else 0.0,
        "strict_disjoint_ov0": bool(
            all(v == 0.0 for v in ov_c_list) and all(v == 0.0 for v in ov_f_list)
        ),
    }
    return draws, stats


def build_null_b_split(
    doc_id: str,
    pool_c: Sequence[int],
    word_surprisals: Dict[int, float],
    subword_lens: Dict[int, int],
    doc_len: int,
    *,
    b_sub: int = PRIMARY_B_SUB,
) -> Tuple[List[int], List[int], int]:
    """Adaptive within-POS surprisal split Null-B (M_C_hi vs M_C_lo, §4.2 Step 3)."""
    ranked = sorted(
        (int(i) for i in pool_c),
        key=lambda i: (-float(word_surprisals.get(i, 0.0)), hash_rank_key(doc_id, i, "nullB")),
    )
    mid = len(ranked) // 2
    hi_pool = ranked[:mid]
    lo_pool = ranked[mid : 2 * mid] if len(ranked) >= 2 * mid else ranked[mid:]
    sum_hi = sum(int(subword_lens[i]) for i in hi_pool)
    sum_lo = sum(int(subword_lens[i]) for i in lo_pool)
    m_b = min(b_sub, sum_hi, sum_lo)
    if m_b <= 0:
        return [], [], 0
    m_hi, _ = pick_subword_budget_exact(
        doc_id, hi_pool, subword_lens, doc_len, target_budget=m_b, tol=1, salt="nullB_hi"
    )
    m_lo, _ = pick_subword_budget_exact(
        doc_id, lo_pool, subword_lens, doc_len, target_budget=m_b, tol=1, salt="nullB_lo"
    )
    return m_hi, m_lo, int(m_b)


# ---------------------------------------------------------------------------
# Union-Find & MinHash near-duplicate connected components (§2.2, §5 C8)
# ---------------------------------------------------------------------------


class UnionFind:
    def __init__(self, n: int) -> None:
        self.parent = list(range(n))
        self.rank = [0] * n

    def find(self, x: int) -> int:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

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


def _shingle_minhash(text: str, num_perm: int = 64, k: int = 5) -> np.ndarray:
    tokens = re.findall(r"[a-z0-9]+", text.lower())
    if len(tokens) < k:
        shingles = {" ".join(tokens)} if tokens else {""}
    else:
        shingles = {" ".join(tokens[i : i + k]) for i in range(len(tokens) - k + 1)}
    # Deterministic 64-hash signature via linear congruential mixing over blake2b 64-bit hashes
    prime = (1 << 61) - 1
    rng = np.random.default_rng(DEFAULT_SEED)
    a = rng.integers(1, prime - 1, size=num_perm, dtype=np.uint64)
    b = rng.integers(0, prime - 1, size=num_perm, dtype=np.uint64)
    sig = np.full(num_perm, np.uint64(prime), dtype=np.uint64)
    for sh in shingles:
        hv = int.from_bytes(hashlib.blake2b(sh.encode("utf-8"), digest_size=8).digest(), "big") % prime
        vals = (a * np.uint64(hv) + b) % np.uint64(prime)
        sig = np.minimum(sig, vals)
    return sig


def build_connected_components(
    doc_ids: Sequence[str],
    source_ids: Sequence[Optional[str]],
    prompt_ids: Sequence[Optional[str]],
    text_sha256s: Sequence[str],
    texts: Optional[Sequence[str]] = None,
    *,
    minhash_threshold: float = 0.85,
) -> List[str]:
    """Assign deterministic union-find component IDs across (source_id, prompt_id, exact_sha256, minhash)."""
    n = len(doc_ids)
    uf = UnionFind(n)

    def _link_by_key(keys: Sequence[Optional[str]]) -> None:
        first_seen: Dict[str, int] = {}
        for i, key in enumerate(keys):
            if not key:
                continue
            k = str(key).strip()
            if not k or k.lower() in {"none", "nan", "null"}:
                continue
            if k in first_seen:
                uf.union(first_seen[k], i)
            else:
                first_seen[k] = i

    _link_by_key(source_ids)
    _link_by_key(prompt_ids)
    _link_by_key(text_sha256s)

    if texts is not None and n > 1:
        # LSH banding: 16 bands x 4 rows -> high recall at Jaccard >= 0.85
        sigs = [_shingle_minhash(t, num_perm=64, k=5) for t in texts]
        buckets: Dict[Tuple[int, bytes], List[int]] = defaultdict(list)
        for idx, sig in enumerate(sigs):
            for band in range(16):
                key = (band, sig[band * 4 : (band + 1) * 4].tobytes())
                buckets[key].append(idx)
        checked: set[Tuple[int, int]] = set()
        for members in buckets.values():
            if len(members) < 2 or len(members) > 128:
                continue
            for i_pos in range(len(members)):
                u = members[i_pos]
                for j_pos in range(i_pos + 1, len(members)):
                    v = members[j_pos]
                    pair = (u, v) if u < v else (v, u)
                    if pair in checked:
                        continue
                    checked.add(pair)
                    est = float(np.mean(sigs[u] == sigs[v]))
                    if est >= minhash_threshold:
                        uf.union(u, v)

    groups: Dict[int, List[int]] = defaultdict(list)
    for i in range(n):
        groups[uf.find(i)].append(i)

    comp_ids = [""] * n
    for members in groups.values():
        canonical_key = min(doc_ids[i] for i in members)
        cid = "comp_" + hashlib.sha256(canonical_key.encode("utf-8")).hexdigest()[:16]
        for i in members:
            comp_ids[i] = cid
    return comp_ids


# ---------------------------------------------------------------------------
# Exact TOPOSHEAR mathematical primitives (§4.2, §4.4, §6.3)
# ---------------------------------------------------------------------------


def cloud_local_kahan_geodesic(
    H: np.ndarray,
    *,
    eps: float = NORM_EPS,
) -> Tuple[np.ndarray, bool]:
    """Cloud-local centering + float64 Kahan geodesic angular metric on S^{d-1} (§4.2 Step 2)."""
    X = np.asarray(H, dtype=np.float64)
    if X.ndim != 2 or X.shape[0] == 0:
        raise ValueError(f"Expected 2D non-empty hidden matrix, got shape {X.shape}")
    mu = np.mean(X, axis=0, keepdims=True)
    V = X - mu
    norms = np.linalg.norm(V, axis=1, keepdims=True)
    degenerate = bool(np.any(norms < eps))
    denom = np.maximum(norms, eps)
    U = np.where(norms < eps, 0.0, V / denom)

    diff = U[:, None, :] - U[None, :, :]
    summ = U[:, None, :] + U[None, :, :]
    num = np.linalg.norm(diff, axis=-1)
    den = np.linalg.norm(summ, axis=-1)
    D = (2.0 / math.pi) * np.arctan2(num, den)
    np.fill_diagonal(D, 0.0)
    D = 0.5 * (D + D.T)
    np.fill_diagonal(D, 0.0)
    return D, degenerate


def kruskal_mst(D: np.ndarray) -> List[Tuple[float, int, int]]:
    """Deterministic Kruskal MST with (weight, i, j) tie-breaking."""
    n = int(D.shape[0])
    edges: List[Tuple[float, int, int]] = []
    for i in range(n):
        for j in range(i + 1, n):
            edges.append((float(D[i, j]), i, j))
    edges.sort(key=lambda e: (e[0], e[1], e[2]))
    uf = UnionFind(n)
    mst: List[Tuple[float, int, int]] = []
    for w, i, j in edges:
        if uf.union(i, j):
            mst.append((w, i, j))
            if len(mst) == n - 1:
                break
    return mst


def _minimax_path_matrix(n: int, mst_edges: Sequence[Tuple[float, int, int]]) -> np.ndarray:
    """Compute exact 0D merge times m_D(i, j) = minimax edge weight along the MST path."""
    adj: List[List[Tuple[int, float]]] = [[] for _ in range(n)]
    for w, u, v in mst_edges:
        adj[u].append((v, w))
        adj[v].append((u, w))
    M = np.zeros((n, n), dtype=np.float64)
    for src in range(n):
        stack: List[Tuple[int, int, float]] = [(src, -1, 0.0)]
        while stack:
            node, parent, max_w = stack.pop()
            M[src, node] = max_w
            for nxt, w in adj[node]:
                if nxt == parent:
                    continue
                stack.append((nxt, node, w if w > max_w else max_w))
    return M


def _midranks(values: np.ndarray) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float64)
    order = np.argsort(arr, kind="mergesort")
    ranks = np.empty(len(arr), dtype=np.float64)
    i = 0
    n = len(arr)
    while i < n:
        j = i + 1
        while j < n and arr[order[j]] == arr[order[i]]:
            j += 1
        avg_rank = 0.5 * (i + j - 1) + 1.0
        ranks[order[i:j]] = avg_rank
        i = j
    return ranks


def compute_nts_m(D: np.ndarray, D_prime: np.ndarray) -> float:
    """Merge-order topological shear tau_NTS = 1 - rho_S in [0, 2] (§4.2 Step 4.1)."""
    n = int(D.shape[0])
    if n < 2:
        return 0.0
    mst_d = kruskal_mst(D)
    mst_dp = kruskal_mst(D_prime)
    cand = sorted({(min(u, v), max(u, v)) for _, u, v in mst_d} | {(min(u, v), max(u, v)) for _, u, v in mst_dp})
    if len(cand) < 2:
        return 0.0
    md = _minimax_path_matrix(n, mst_d)
    mdp = _minimax_path_matrix(n, mst_dp)
    x = np.array([md[u, v] for u, v in cand], dtype=np.float64)
    y = np.array([mdp[u, v] for u, v in cand], dtype=np.float64)
    rx = _midranks(x)
    ry = _midranks(y)
    vx = float(np.var(rx))
    vy = float(np.var(ry))
    if vx == 0.0 and vy == 0.0:
        rho_s = 1.0
    elif vx == 0.0 or vy == 0.0:
        rho_s = 0.0
    else:
        cov = float(np.mean((rx - np.mean(rx)) * (ry - np.mean(ry))))
        rho_s = max(-1.0, min(1.0, cov / math.sqrt(vx * vy)))
    return float(max(0.0, min(2.0, 1.0 - rho_s)))


def compute_srtd_lite(D: np.ndarray, D_prime: np.ndarray) -> Tuple[float, List[Tuple[float, float]]]:
    """Symmetric vertex-aligned 0D cross-barcode shear SRTD-lite (§4.2 Step 4.2, Alg. 4 fix).

    Implements exact ``TemporaryGraph <- copy(SubTree)`` + mandatory ``break`` +
    ``Add e to SubTree`` over strict off-diagonal (i < j) 0.9-quantile normalized matrices.
    """
    n = int(D.shape[0])
    if n < 2:
        return 0.0, []
    iu = np.triu_indices(n, k=1)
    q1 = float(np.quantile(D[iu], 0.9))
    q2 = float(np.quantile(D_prime[iu], 0.9))
    if q1 <= 0.0 or q2 <= 0.0:
        return 0.0, []
    A = np.asarray(D, dtype=np.float64) / q1
    B = np.asarray(D_prime, dtype=np.float64) / q2
    D_min = np.minimum(A, B)
    D_max = np.maximum(A, B)
    np.fill_diagonal(D_min, 0.0)
    np.fill_diagonal(D_max, 0.0)

    E_min = kruskal_mst(D_min)
    E_max = kruskal_mst(D_max)

    sub_tree = UnionFind(n)
    bars: List[Tuple[float, float]] = []
    for w_birth, u, v in E_min:
        if sub_tree.find(u) == sub_tree.find(v):
            continue
        # TemporaryGraph <- copy(SubTree)
        temp_uf = UnionFind(n)
        temp_uf.parent = sub_tree.parent.copy()
        temp_uf.rank = sub_tree.rank.copy()
        w_death = w_birth
        for w_e, u2, v2 in E_max:
            temp_uf.union(u2, v2)
            if temp_uf.find(u) == temp_uf.find(v):
                w_death = w_e
                break  # Mandatory break (fixes Alg. 4 line 15 bug)
        bars.append((float(w_birth), float(w_death)))
        sub_tree.union(u, v)

    sigma = float(sum(max(0.0, d - b) for b, d in bars))
    return sigma, bars


def compute_srtd_lite_union_find_reference(D: np.ndarray, D_prime: np.ndarray) -> Tuple[float, List[Tuple[float, float]]]:
    """Independent all-edge minimax reference for B0.1 parity unit test against Alg. 4."""
    n = int(D.shape[0])
    if n < 2:
        return 0.0, []
    iu = np.triu_indices(n, k=1)
    q1 = float(np.quantile(D[iu], 0.9))
    q2 = float(np.quantile(D_prime[iu], 0.9))
    if q1 <= 0.0 or q2 <= 0.0:
        return 0.0, []
    A = np.asarray(D, dtype=np.float64) / q1
    B = np.asarray(D_prime, dtype=np.float64) / q2
    D_min = np.minimum(A, B)
    D_max = np.maximum(A, B)
    np.fill_diagonal(D_min, 0.0)
    np.fill_diagonal(D_max, 0.0)

    E_min = kruskal_mst(D_min)
    # Build all off-diagonal edges of D_max sorted by weight
    all_max = sorted(
        ((float(D_max[i, j]), i, j) for i in range(n) for j in range(i + 1, n)),
        key=lambda e: (e[0], e[1], e[2]),
    )
    sub_tree = UnionFind(n)
    bars: List[Tuple[float, float]] = []
    for w_birth, u, v in E_min:
        if sub_tree.find(u) == sub_tree.find(v):
            continue
        temp_uf = UnionFind(n)
        temp_uf.parent = sub_tree.parent.copy()
        temp_uf.rank = sub_tree.rank.copy()
        w_death = w_birth
        for w_e, u2, v2 in all_max:
            temp_uf.union(u2, v2)
            if temp_uf.find(u) == temp_uf.find(v):
                w_death = w_e
                break
        bars.append((float(w_birth), float(w_death)))
        sub_tree.union(u, v)
    sigma = float(sum(max(0.0, d - b) for b, d in bars))
    return sigma, bars


def compute_persistence_landscape(
    diagram: np.ndarray,
    *,
    num_landscapes: int = 5,
    grid_size: int = 64,
) -> np.ndarray:
    """Top-J persistence landscapes on a uniform grid over [0, 1] (§4.2 Step 4.3)."""
    grid = np.linspace(0.0, 1.0, grid_size, dtype=np.float64)
    if diagram is None or len(diagram) == 0:
        return np.zeros((num_landscapes, grid_size), dtype=np.float64)
    arr = np.asarray(diagram, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] != 2:
        return np.zeros((num_landscapes, grid_size), dtype=np.float64)
    finite_mask = np.isfinite(arr[:, 0]) & np.isfinite(arr[:, 1]) & (arr[:, 1] > arr[:, 0])
    arr = arr[finite_mask]
    if len(arr) == 0:
        return np.zeros((num_landscapes, grid_size), dtype=np.float64)

    # Tent functions lambda_(b,d)(t) = max(0, min(t - b, d - t))
    tents = np.maximum(
        0.0,
        np.minimum(grid[None, :] - arr[:, 0:1], arr[:, 1:2] - grid[None, :]),
    )
    tents_sorted = np.sort(tents, axis=0)[::-1]
    out = np.zeros((num_landscapes, grid_size), dtype=np.float64)
    k = min(num_landscapes, tents_sorted.shape[0])
    out[:k, :] = tents_sorted[:k, :]
    return out


def landscape_l2_norm(delta_landscape: np.ndarray) -> float:
    """Discrete L2 norm of a (J, G) persistence landscape difference over [0, 1]."""
    g = max(delta_landscape.shape[-1] - 1, 1)
    return float(math.sqrt(float(np.sum(delta_landscape * delta_landscape)) / float(g)))


def compute_vr_diagrams(D: np.ndarray, *, maxdim: int = 0) -> List[np.ndarray]:
    """Compute finite Vietoris-Rips persistence diagrams via ripser."""
    from ripser import ripser

    res = ripser(np.asarray(D, dtype=np.float64), distance_matrix=True, maxdim=maxdim)
    dgms: List[np.ndarray] = []
    for k in range(maxdim + 1):
        arr = np.asarray(res["dgms"][k], dtype=np.float64)
        if arr.size == 0:
            dgms.append(np.empty((0, 2), dtype=np.float64))
        else:
            finite = np.isfinite(arr[:, 0]) & np.isfinite(arr[:, 1]) & (arr[:, 1] > arr[:, 0])
            dgms.append(arr[finite])
    return dgms


def exact_bottleneck_distance(dgm1: np.ndarray, dgm2: np.ndarray) -> float:
    """Exact bottleneck distance via gudhi (e=0.0 / delta=0.0 exact)."""
    import gudhi

    a = np.asarray(dgm1, dtype=np.float64)
    b = np.asarray(dgm2, dtype=np.float64)
    if a.size == 0 and b.size == 0:
        return 0.0
    if a.size == 0:
        a = np.empty((0, 2), dtype=np.float64)
    if b.size == 0:
        b = np.empty((0, 2), dtype=np.float64)
    if hasattr(gudhi, "bottleneck_distance"):
        return float(gudhi.bottleneck_distance(a, b, e=0.0))
    import gudhi.hera

    return float(gudhi.hera.bottleneck_distance(a, b, delta=0.0))


def compute_vr_efficiency(dgm1: np.ndarray, dgm2: np.ndarray, D: np.ndarray, D_prime: np.ndarray) -> float:
    """Exact Vietoris-Rips stability efficiency eta_k in [0, 1] (§4.2 Step 4.3)."""
    linf = float(np.max(np.abs(np.asarray(D, dtype=np.float64) - np.asarray(D_prime, dtype=np.float64))))
    if linf <= 0.0:
        return 0.0
    w_inf = exact_bottleneck_distance(dgm1, dgm2)
    return float(min(1.0, max(0.0, w_inf / linf)))


def laplace_log_ratio(val: float, null_mean: float, tau0: float) -> float:
    return float(math.log((float(val) + tau0) / (float(null_mean) + tau0)))


def walsh_hadamard_2x2(a_cc: float, a_cf: float, a_fc: float, a_ff: float) -> Dict[str, float]:
    """Orthogonal 4-component Walsh-Hadamard basis + interpretable cross-coupling scalars."""
    w1 = 0.25 * (a_cc + a_cf + a_fc + a_ff)
    w2 = 0.5 * (a_cc + a_cf - a_fc - a_ff)
    w3 = 0.5 * (a_cc - a_cf + a_fc - a_ff)
    w4 = 0.5 * (a_cc - a_cf - a_fc + a_ff)
    return {
        "w1": float(w1),
        "w2": float(w2),
        "w3": float(w3),
        "w4": float(w4),
        "sigma_cross": float(a_fc - a_cf),
        "gamma_couple": float(-w4),
    }


def metric_shear_only(D: np.ndarray, D_prime: np.ndarray, *, eps: float = NORM_EPS) -> float:
    """Pairwise Metric-Shear-Only baseline: ||D - D'||_F / (||D||_F + eps)."""
    A = np.asarray(D, dtype=np.float64)
    B = np.asarray(D_prime, dtype=np.float64)
    return float(np.linalg.norm(A - B, ord="fro") / (np.linalg.norm(A, ord="fro") + eps))


# ---------------------------------------------------------------------------
# Late-2026 baseline mathematical primitives (EASE, LAPD, RelPPR, DivEye, PHD)
# ---------------------------------------------------------------------------


def build_ease_logits_processor(
    *,
    top_k: int = 20,
    temperature: float = 1.0,
    delta: float = 2.0,
    beta: float = 0.5,
    w1: float = 137.0,
    w2: float = 19.0,
):
    """Exact live-verified EASE LogitsProcessor (arXiv:2610.09976v2, §6.3).

    Always pair with ``generate(do_sample=True, temperature=1.0, top_k=0, top_p=1.0)``
    to prevent double temperature scaling!
    """
    import torch
    from transformers import LogitsProcessor

    class EASELogitsProcessor(LogitsProcessor):
        def __init__(self) -> None:
            self.top_k = int(top_k)
            self.temperature = float(temperature)
            self.delta = float(delta)
            self.beta = float(beta)
            self.w1 = float(w1)
            self.w2 = float(w2)
            self.log_k = math.log(self.top_k)

        def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor) -> torch.FloatTensor:
            k = min(self.top_k, scores.shape[-1])
            topk_vals, topk_idx = torch.topk(scores, k=k, dim=-1)
            probs = torch.softmax(topk_vals.float(), dim=-1)
            entropy = -(probs * torch.log(probs.clamp_min(1e-12))).sum(dim=-1, keepdim=True)
            gamma = torch.clamp(1.0 - entropy / self.log_k, 0.0, 1.0)

            prev_tok = input_ids[:, -1:].float()
            step_t = float(input_ids.shape[-1])
            phase = self.w1 * prev_tok + self.w2 * topk_idx.float() + step_t
            shaped = topk_vals.float() + self.delta * gamma * torch.sin(phase)
            adaptive_temp = self.temperature + self.beta * gamma
            scaled = shaped / adaptive_temp

            out = torch.full_like(scores, float("-inf"))
            out.scatter_(-1, topk_idx, scaled.to(scores.dtype))
            return out

    return EASELogitsProcessor()


def assert_ease_generate_kwargs(gen_kwargs: Dict[str, Any]) -> None:
    """Double-temperature guard for HuggingFace generate() with EASELogitsProcessor."""
    if not gen_kwargs.get("do_sample", False):
        raise ValueError("EASE requires do_sample=True")
    if float(gen_kwargs.get("temperature", 1.0)) != 1.0:
        raise ValueError("EASE double-temperature guard: pass temperature=1.0 to generate()")
    if int(gen_kwargs.get("top_k", 0)) != 0:
        raise ValueError("EASE guard: pass top_k=0 to generate() (top_k=20 is applied inside EASE)")
    if float(gen_kwargs.get("top_p", 1.0)) != 1.0:
        raise ValueError("EASE guard: pass top_p=1.0 to generate()")


def compute_relppr_from_entropies(entropies: np.ndarray) -> float:
    """Exact RelPPR topological prominence on 1D token entropy curve (arXiv:2610.33767v3, §6.3).

    PPR(s) = (1/L) * sum_{t in T(s)} Prom(t) over strict interior maxima t in {1..L-2},
    Prom(t) = h_t - max(min_{[l_t, t]} h_i, min_{[t, r_t]} h_j), normalized by mean entropy.
    """
    h = np.asarray(entropies, dtype=np.float64)
    L = len(h)
    if L < 3:
        return 0.0
    mean_h = float(np.mean(h))
    if mean_h <= 1e-12:
        return 0.0
    prom_sum = 0.0
    for t in range(1, L - 1):
        if not (h[t] > h[t - 1] and h[t] > h[t + 1]):
            continue
        # Left span until strictly higher peak or start
        l_idx = t - 1
        while l_idx > 0 and h[l_idx] <= h[t]:
            l_idx -= 1
        left_min = float(np.min(h[l_idx : t + 1]))
        # Right span until strictly higher peak or end
        r_idx = t + 1
        while r_idx < L - 1 and h[r_idx] <= h[t]:
            r_idx += 1
        right_min = float(np.min(h[t : r_idx + 1]))
        prom = max(0.0, float(h[t]) - max(left_min, right_min))
        prom_sum += prom
    ppr = prom_sum / float(L)
    return float(ppr / mean_h)


def compute_lapd_score(
    logp_obs_base: np.ndarray,
    logp_obs_inst: np.ndarray,
    mean_logp_base: np.ndarray,
    var_logp_base: np.ndarray,
    mean_logp_inst: np.ndarray,
    var_logp_inst: np.ndarray,
    *,
    eps: float = 1e-8,
) -> Dict[str, float]:
    """LAPD alignment log-ratio & sampling-discrepancy standardization (arXiv:2604.16923v2, §6.3).

    Computes both the direct base-vs-instruct alignment log-ratio and the analytically
    standardized sampling discrepancy z-score under the scoring distribution.
    """
    obs_b = np.asarray(logp_obs_base, dtype=np.float64)
    obs_i = np.asarray(logp_obs_inst, dtype=np.float64)
    mu_b = np.asarray(mean_logp_base, dtype=np.float64)
    v_b = np.maximum(np.asarray(var_logp_base, dtype=np.float64), 0.0)
    mu_i = np.asarray(mean_logp_inst, dtype=np.float64)
    v_i = np.maximum(np.asarray(var_logp_inst, dtype=np.float64), 0.0)

    if len(obs_b) == 0:
        return {"lapd_score": 0.0, "lapd_align_ratio": 0.0, "lapd_z_inst": 0.0, "lapd_z_base": 0.0}

    align_diff = obs_i - obs_b
    expected_align = mu_i - mu_b
    # Standardized alignment discrepancy (creator-xi/LAPD formulation)
    z_inst = float((np.sum(obs_i - mu_i)) / math.sqrt(float(np.sum(v_i)) + eps))
    z_base = float((np.sum(obs_b - mu_b)) / math.sqrt(float(np.sum(v_b)) + eps))
    var_sum = float(np.sum(v_i + v_b)) + eps
    lapd_std = float(np.sum(align_diff - expected_align) / math.sqrt(var_sum))
    align_ratio = float(np.mean(align_diff))
    return {
        "lapd_score": lapd_std,
        "lapd_align_ratio": align_ratio,
        "lapd_z_inst": z_inst,
        "lapd_z_base": z_base,
    }


def compute_diveye_features(surprisals: np.ndarray) -> Dict[str, float]:
    """9 raw DivEye surprisal-diversity features (arXiv:2509.18880v3, §6.3)."""
    s = np.asarray(surprisals, dtype=np.float64)
    if len(s) < 2:
        return {f"diveye_f{i}": 0.0 for i in range(1, 10)}
    mean_s = float(np.mean(s))
    std_s = float(np.std(s))
    centered = s - mean_s
    skew_s = float(np.mean(centered**3) / ((std_s**3) + 1e-12))
    kurt_s = float(np.mean(centered**4) / ((std_s**4) + 1e-12)) - 3.0
    diff1 = np.diff(s)
    mean_abs_d1 = float(np.mean(np.abs(diff1)))
    std_d1 = float(np.std(diff1))
    diff2 = np.diff(diff1) if len(diff1) >= 2 else np.array([0.0])
    mean_abs_d2 = float(np.mean(np.abs(diff2)))
    q25, q75 = np.quantile(s, [0.25, 0.75])
    iqr_s = float(q75 - q25)
    # Surprisal entropy over 10 histogram bins
    hist, _ = np.histogram(s, bins=10)
    p = hist[hist > 0].astype(np.float64)
    p /= np.sum(p)
    ent_s = float(-np.sum(p * np.log(p)))
    return {
        "diveye_f1": mean_s,
        "diveye_f2": std_s,
        "diveye_f3": skew_s,
        "diveye_f4": kurt_s,
        "diveye_f5": mean_abs_d1,
        "diveye_f6": std_d1,
        "diveye_f7": mean_abs_d2,
        "diveye_f8": iqr_s,
        "diveye_f9": ent_s,
    }


def compute_phd_dimension(
    embeddings: np.ndarray,
    *,
    alpha: float = 1.0,
    min_points: int = 24,
    n_subsamples: int = 7,
    n_reruns: int = 3,
    seed: int = DEFAULT_SEED,
) -> float:
    """0D Persistent Homology Dimension (PHD, Tulchinskii et al., NeurIPS 2023, arXiv:2306.04723v2)."""
    X = np.asarray(embeddings, dtype=np.float64)
    n = X.shape[0]
    if n < min_points:
        return float("nan")
    rng = np.random.default_rng(seed)
    sizes = np.unique(np.linspace(max(12, n // 4), n, num=n_subsamples, dtype=int))
    if len(sizes) < 3:
        return float("nan")

    # Pairwise Euclidean distance matrix
    sq = np.sum(X * X, axis=1, keepdims=True)
    D_full = np.sqrt(np.maximum(sq + sq.T - 2.0 * (X @ X.T), 0.0))
    np.fill_diagonal(D_full, 0.0)

    log_n: List[float] = []
    log_e: List[float] = []
    for sz in sizes:
        e_vals: List[float] = []
        reps = 1 if sz == n else n_reruns
        for _ in range(reps):
            idx = np.arange(n) if sz == n else rng.choice(n, size=int(sz), replace=False)
            sub_d = D_full[np.ix_(idx, idx)]
            mst = kruskal_mst(sub_d)
            e_alpha = sum(max(w, 0.0) ** alpha for w, _, _ in mst)
            if e_alpha > 0.0:
                e_vals.append(e_alpha)
        if e_vals:
            log_n.append(math.log(float(sz)))
            log_e.append(math.log(float(np.mean(e_vals))))

    if len(log_n) < 2:
        return float("nan")
    slope = float(np.polyfit(np.array(log_n), np.array(log_e), 1)[0])
    denom = 1.0 - slope
    if denom <= 1e-6:
        # Match toposhear.baselines.estimate_phd_from_embeddings ambient-dimension fallback.
        return float(X.shape[1]) if X.ndim == 2 and X.shape[1] > 0 else float("nan")
    return float(alpha / denom)


def try_import_toposhear() -> Optional[Any]:
    """Return the installed/local ``toposhear`` package if present, else None."""
    try:
        import toposhear

        return toposhear
    except Exception:
        return None
