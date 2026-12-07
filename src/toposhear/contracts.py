"""Dependency-free serialization, seed, hashing, and freeze-manifest contracts.

Ported from Study 4's ``contracts.py`` and Study 3's freeze-manifest helpers.
Preserves Study 4's exact ``GLOBAL_SEED = 20260703`` default in
:func:`derive_seed` while accepting an explicit ``seed`` parameter for Lab 10
callers (``seed=20261206``).
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
import hashlib
import json
import math
import os
from pathlib import Path
import tempfile
from typing import Any

from .config import (
    GLOBAL_SEED as TOPOSHEAR_GLOBAL_SEED,
    NULL_B_18_COLUMNS,
    SCHEMA_45_COLUMNS,
    SCHEMA_48_COLUMNS,
    STUDY4_SEED,
)

# Preserve exact Study-4 default seed for backwards-compatible derive_seed().
GLOBAL_SEED: int = STUDY4_SEED
CANONICAL_JSON_ALGORITHM: str = "python-canonical-json-v1"

_DEFAULT_CODE_MODULES: tuple[str, ...] = (
    "config.py",
    "contracts.py",
    "partitions.py",
    "gates.py",
    "geometry.py",
    "tda.py",
    "nulls.py",
    "influence.py",
    "features.py",
)


def _strict_json_value(value: Any, *, path: str = "$") -> Any:
    """Validate and normalize the supported Python representation of JSON."""

    value_type = type(value)
    if value is None or value_type in {bool, int, str}:
        return value
    if value_type is float:
        if not math.isfinite(value):
            raise ValueError(f"{path} contains a non-finite number")
        return value
    if isinstance(value, Mapping):
        normalized: dict[str, Any] = {}
        for key, child in value.items():
            if not isinstance(key, str):
                raise TypeError(f"{path} contains a non-string object key")
            normalized[key] = _strict_json_value(child, path=f"{path}.{key}")
        return normalized
    if value_type is list:
        return [
            _strict_json_value(child, path=f"{path}[{index}]")
            for index, child in enumerate(value)
        ]
    raise TypeError(
        f"{path} contains unsupported type {value_type.__name__}; "
        "expected JSON null, bool, int, finite float, str, list, or mapping"
    )


def canonical_json_bytes(value: Any) -> bytes:
    """Serialize a strict JSON value into stable UTF-8 bytes."""

    normalized = _strict_json_value(value)
    text = json.dumps(
        normalized,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    )
    return text.encode("utf-8")


def canonical_json_sha256(value: Any) -> str:
    """Return the lowercase SHA-256 digest of :func:`canonical_json_bytes`."""

    return hashlib.sha256(canonical_json_bytes(value)).hexdigest()


def derive_seed(key: str, *, seed: int = GLOBAL_SEED) -> int:
    """Derive a resume-invariant 32-bit unsigned seed for a non-empty key.

    Defaults to Study 4's exact ``GLOBAL_SEED`` (``20260703``) so
    ``sha256("20260703:" + key)`` is preserved bit-for-bit. Pass
    ``seed=config.GLOBAL_SEED`` (``20261206``) for Lab 10 streams.
    """

    if not isinstance(key, str):
        raise TypeError("seed key must be a string")
    if not key:
        raise ValueError("seed key must be non-empty")
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise TypeError("seed must be an integer")
    digest = hashlib.sha256(f"{seed}:{key}".encode("utf-8")).digest()
    return int.from_bytes(digest[:4], byteorder="big", signed=False)


def file_sha256(path: str | Path, *, chunk_size: int = 65_536) -> str:
    """Compute the lowercase SHA-256 hex digest of a file on disk."""

    target = Path(path)
    hasher = hashlib.sha256()
    with target.open("rb") as handle:
        while True:
            chunk = handle.read(chunk_size)
            if not chunk:
                break
            hasher.update(chunk)
    return hasher.hexdigest()


def _normalized_source_sha256(path: Path) -> str:
    """Hash a UTF-8 source file with LF-normalized line endings."""

    raw_text = path.resolve().read_text(encoding="utf-8")
    canonical = "\n".join(raw_text.splitlines()) + "\n"
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def feature_code_hash(
    paths: str | Path | Iterable[str | Path] | None = None,
) -> str:
    """Compute a deterministic LF-normalized SHA-256 digest over feature code.

    - Single path: matches Study 3's ``feature_code_hash`` directly.
    - Multiple paths / ``None``: computes per-file LF-normalized digests over the
      supplied files (or the core ``toposhear`` modules) and hashes the sorted
      canonical JSON map.
    """

    if isinstance(paths, (str, Path)):
        return _normalized_source_sha256(Path(paths))

    if paths is None:
        pkg_dir = Path(__file__).resolve().parent
        targets = [
            pkg_dir / name
            for name in _DEFAULT_CODE_MODULES
            if (pkg_dir / name).is_file()
        ]
        if not targets:
            raise FileNotFoundError(f"no core modules found under {pkg_dir}")
        digest_map = {
            target.name: _normalized_source_sha256(target) for target in targets
        }
        return canonical_json_sha256(digest_map)

    resolved = [Path(item).resolve() for item in paths]
    if not resolved:
        raise ValueError("paths must not be empty")
    digest_map = {}
    for target in sorted(resolved, key=lambda p: (p.name, str(p))):
        key = target.name
        if key in digest_map:
            key = f"{target.parent.name}/{target.name}"
        digest_map[key] = _normalized_source_sha256(target)
    return canonical_json_sha256(digest_map)


def write_freeze_manifest(
    out_path: str | Path,
    *,
    feature_names: Iterable[str] | None = None,
    code_paths: str | Path | Iterable[str | Path] | None = None,
    metadata: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Atomically write a SHA-256-bound feature freeze manifest JSON file."""

    target = Path(out_path)
    target.parent.mkdir(parents=True, exist_ok=True)

    payload: dict[str, Any] = {
        "canonical_algorithm": CANONICAL_JSON_ALGORITHM,
        "code_hash": feature_code_hash(code_paths),
        "feature_names": (
            list(feature_names)
            if feature_names is not None
            else list(SCHEMA_48_COLUMNS)
        ),
        "schema_45_columns": list(SCHEMA_45_COLUMNS),
        "schema_48_columns": list(SCHEMA_48_COLUMNS),
        "null_b_18_columns": list(NULL_B_18_COLUMNS),
        "global_seed": TOPOSHEAR_GLOBAL_SEED,
        "study4_seed": STUDY4_SEED,
    }
    if metadata is not None:
        payload["metadata"] = dict(metadata)

    # Validate strict JSON contract before writing and bind payload digest.
    manifest_digest = canonical_json_sha256(payload)
    manifest = dict(payload)
    manifest["manifest_sha256"] = manifest_digest

    encoded = json.dumps(
        manifest,
        ensure_ascii=False,
        sort_keys=True,
        indent=2,
        allow_nan=False,
    ) + "\n"

    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{target.name}.", suffix=".tmp", dir=str(target.parent)
    )
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(encoded)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_name, target)
    except Exception:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
        raise

    return manifest


__all__ = [
    "CANONICAL_JSON_ALGORITHM",
    "GLOBAL_SEED",
    "STUDY4_SEED",
    "TOPOSHEAR_GLOBAL_SEED",
    "canonical_json_bytes",
    "canonical_json_sha256",
    "derive_seed",
    "feature_code_hash",
    "file_sha256",
    "write_freeze_manifest",
]
