"""Repository hygiene, schema boundary, size-cap, and privacy/secret guard."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
import csv
from dataclasses import dataclass
import json
from pathlib import Path
import re
import subprocess
from typing import Any

import pyarrow.parquet as pq

from .config import FORBIDDEN_TEXT_COLUMNS, MAX_TRACKED_FILE_BYTES

ALLOWED_DATA_PARQUET_PATHS: frozenset[str] = frozenset({"data/spine_manifest.parquet"})

_FORBIDDEN_WEIGHT_EXTS: frozenset[str] = frozenset(
    {".pt", ".pth", ".bin", ".safetensors", ".ckpt", ".onnx", ".h5", ".msgpack", ".pem", ".key"}
)

_FORBIDDEN_DIR_PREFIXES: tuple[str, ...] = (
    "raw/",
    "checkpoints/",
    "hf_cache/",
)

_SECRET_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("private_key", re.compile(r"BEGIN (?:RSA |EC |DSA |OPENSSH )?PRIVATE KEY")),
    ("aws_access_key", re.compile(r"\bAK" + r"IA[0-9A-Z]{16}\b")),
    ("github_token", re.compile(r"\bgh" + r"[pousr]_[A-Za-z0-9_]{20,}\b")),
    ("github_pat", re.compile(r"\bgithub_" + r"pat_[A-Za-z0-9_]{20,}\b")),
    ("hf_token", re.compile(r"\bhf" + r"_[A-Za-z0-9]{20,}\b")),
    ("google_api_key", re.compile(r"\bAI" + r"za[0-9A-Za-z\-_]{35}\b")),
    ("openai_key", re.compile(r"\bsk" + r"-[A-Za-z0-9]{20,}\b")),
    ("slack_token", re.compile(r"\bxox" + r"[baprs]-[0-9A-Za-z-]{10,}\b")),
    (
        "jwt_token",
        re.compile(r"\beyJ[A-Za-z0-9_-]{10,}\.eyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\b"),
    ),
)

_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@([A-Za-z0-9.-]+\.[A-Za-z]{2,})\b")
_SAFE_EMAIL_DOMAINS: frozenset[str] = frozenset(
    {"example.com", "example.org", "example.net", "users.noreply.github.com"}
)

_LOCAL_HOME_PATH_RE = re.compile(r"/" + r"Users/[A-Za-z0-9._-]+/")

_BINARY_SKIP_EXTS: frozenset[str] = frozenset(
    {".parquet", ".png", ".jpg", ".jpeg", ".pdf", ".zip", ".gz", ".tar", ".pyc", ".woff", ".woff2"}
)


@dataclass(frozen=True, slots=True)
class HygieneViolation:
    """One actionable repository-hygiene violation."""

    code: str
    path: str
    detail: str

    def as_dict(self) -> dict[str, str]:
        return {"code": self.code, "path": self.path, "detail": self.detail}


@dataclass(frozen=True, slots=True)
class HygieneReport:
    """Aggregate result of :func:`scan_repository`."""

    passed: bool
    files_checked: int
    violations: tuple[HygieneViolation, ...]

    def as_dict(self) -> dict[str, Any]:
        return {
            "passed": self.passed,
            "files_checked": self.files_checked,
            "violations": [v.as_dict() for v in self.violations],
        }


def _normalize_rel_path(path: Path, repo_root: Path | None = None) -> str:
    if repo_root is not None:
        try:
            rel = path.resolve().relative_to(repo_root.resolve())
            return rel.as_posix()
        except ValueError:
            pass
    return path.as_posix().removeprefix("./")


def _extract_json_keys(obj: Any, *, depth: int = 0, max_depth: int = 4) -> set[str]:
    if depth > max_depth:
        return set()
    keys: set[str] = set()
    if isinstance(obj, dict):
        for k, v in obj.items():
            if isinstance(k, str):
                keys.add(k)
            keys.update(_extract_json_keys(v, depth=depth + 1, max_depth=max_depth))
    elif isinstance(obj, list):
        for item in obj[:100]:
            keys.update(_extract_json_keys(item, depth=depth + 1, max_depth=max_depth))
    return keys


def check_forbidden_columns_in_file(
    path: Path,
    *,
    rel_path: str | None = None,
    forbidden_columns: Sequence[str] = FORBIDDEN_TEXT_COLUMNS,
) -> list[HygieneViolation]:
    """Inspect parquet/csv/tsv/json/jsonl files for forbidden raw-text columns."""

    label = rel_path or path.as_posix()
    suffix = path.suffix.lower()
    forbidden_lower = {c.lower() for c in forbidden_columns}
    found_cols: set[str] = set()

    if suffix == ".parquet":
        try:
            schema = pq.read_schema(path)
            found_cols = {name for name in schema.names if name.lower() in forbidden_lower}
        except Exception as exc:
            return [
                HygieneViolation(
                    "E_PARQUET_READ_FAILED",
                    label,
                    f"unable to inspect parquet schema: {exc}",
                )
            ]
    elif suffix in {".csv", ".tsv"}:
        delimiter = "\t" if suffix == ".tsv" else ","
        try:
            with path.open("r", encoding="utf-8-sig", errors="replace", newline="") as handle:
                header = next(csv.reader(handle, delimiter=delimiter), [])
            found_cols = {col.strip() for col in header if col.strip().lower() in forbidden_lower}
        except Exception as exc:
            return [
                HygieneViolation(
                    "E_CSV_READ_FAILED",
                    label,
                    f"unable to inspect delimited header: {exc}",
                )
            ]
    elif suffix == ".json":
        try:
            data = json.loads(path.read_text(encoding="utf-8", errors="replace"))
            keys = _extract_json_keys(data)
            found_cols = {k for k in keys if k.lower() in forbidden_lower}
        except Exception:
            return []
    elif suffix == ".jsonl":
        try:
            keys: set[str] = set()
            with path.open("r", encoding="utf-8", errors="replace") as handle:
                for line_idx, line in enumerate(handle):
                    if line_idx >= 200:
                        break
                    stripped = line.strip()
                    if not stripped:
                        continue
                    keys.update(_extract_json_keys(json.loads(stripped)))
            found_cols = {k for k in keys if k.lower() in forbidden_lower}
        except Exception:
            return []
    else:
        return []

    return [
        HygieneViolation(
            "E_FORBIDDEN_TEXT_COLUMN",
            label,
            f"forbidden raw-text column '{col}' detected",
        )
        for col in sorted(found_cols)
    ]


def check_parquet_manifest_policy(rel_path: str) -> list[HygieneViolation]:
    """Reject any ``.parquet`` file under ``data/`` outside the manifest allowlist."""

    norm = rel_path.removeprefix("./")
    if norm.startswith("data/") and norm.lower().endswith(".parquet"):
        if norm not in ALLOWED_DATA_PARQUET_PATHS:
            return [
                HygieneViolation(
                    "E_OUT_OF_MANIFEST_PARQUET",
                    norm,
                    f"parquet under data/ not in allowlist {sorted(ALLOWED_DATA_PARQUET_PATHS)}",
                )
            ]
    return []


def check_file_size(
    path: Path,
    *,
    rel_path: str | None = None,
    max_bytes: int = MAX_TRACKED_FILE_BYTES,
) -> list[HygieneViolation]:
    """Reject any tracked file strictly exceeding ``max_bytes`` (default 10 MiB)."""

    label = rel_path or path.as_posix()
    size = path.stat().st_size
    if size > max_bytes:
        return [
            HygieneViolation(
                "E_FILE_TOO_LARGE",
                label,
                f"file size {size} bytes exceeds cap of {max_bytes} bytes",
            )
        ]
    return []


def check_forbidden_filenames(rel_path: str) -> list[HygieneViolation]:
    """Reject env/key files, raw/ trees, and model weight blobs."""

    norm = rel_path.removeprefix("./")
    name = Path(norm).name
    violations: list[HygieneViolation] = []

    if name == ".env" or name.startswith(".env."):
        violations.append(
            HygieneViolation(
                "E_FORBIDDEN_ENV_FILE",
                norm,
                f"environment secret file '{name}' must not be tracked",
            )
        )
    if Path(norm).suffix.lower() in _FORBIDDEN_WEIGHT_EXTS:
        violations.append(
            HygieneViolation(
                "E_FORBIDDEN_ARTIFACT_EXTENSION",
                norm,
                f"disallowed weight/key extension '{Path(norm).suffix}'",
            )
        )
    for prefix in _FORBIDDEN_DIR_PREFIXES:
        if norm.startswith(prefix):
            violations.append(
                HygieneViolation(
                    "E_FORBIDDEN_DIRECTORY",
                    norm,
                    f"files under '{prefix}' must never be tracked",
                )
            )
    return violations


def check_text_content_hygiene(rel_path: str, content: str) -> list[HygieneViolation]:
    """Scan UTF-8 text content for secrets, private emails, and local machine paths."""

    norm = rel_path.removeprefix("./")
    violations: list[HygieneViolation] = []

    for secret_kind, pattern in _SECRET_PATTERNS:
        if pattern.search(content):
            violations.append(
                HygieneViolation(
                    "E_SECRET_DETECTED",
                    norm,
                    f"potential secret pattern ({secret_kind}) detected",
                )
            )

    for match in _EMAIL_RE.finditer(content):
        domain = match.group(1).lower()
        if domain not in _SAFE_EMAIL_DOMAINS:
            violations.append(
                HygieneViolation(
                    "E_PRIVATE_EMAIL_DETECTED",
                    norm,
                    f"non-placeholder email domain '{domain}' detected",
                )
            )
            break

    if _LOCAL_HOME_PATH_RE.search(content):
        violations.append(
            HygieneViolation(
                "E_LOCAL_ABSOLUTE_PATH",
                norm,
                "local machine user-home absolute path detected",
            )
        )

    return violations


def _list_repo_files(repo_root: Path, *, staged_only: bool) -> list[Path]:
    git_dir = repo_root / ".git"
    if git_dir.exists():
        if staged_only:
            cmd = ["git", "diff", "--cached", "--name-only", "--diff-filter=ACM", "-z"]
        else:
            cmd = ["git", "ls-files", "--cached", "--others", "--exclude-standard", "-z"]
        proc = subprocess.run(
            cmd,
            cwd=str(repo_root),
            capture_output=True,
            check=False,
        )
        if proc.returncode == 0:
            raw_entries = proc.stdout.decode("utf-8", errors="surrogateescape").split("\x00")
            return sorted(
                repo_root / entry
                for entry in raw_entries
                if entry and (repo_root / entry).is_file()
            )

    # Fallback for non-git temporary directories used in unit tests.
    skip_dirs = {".git", ".venv", "venv", "__pycache__", ".pytest_cache", ".mypy_cache"}
    collected: list[Path] = []
    for item in repo_root.rglob("*"):
        if not item.is_file():
            continue
        if any(part in skip_dirs for part in item.relative_to(repo_root).parts):
            continue
        collected.append(item)
    return sorted(collected)


def scan_file(
    path: Path,
    *,
    repo_root: Path | None = None,
    max_bytes: int = MAX_TRACKED_FILE_BYTES,
) -> list[HygieneViolation]:
    """Run all hygiene checks against one file."""

    rel = _normalize_rel_path(path, repo_root=repo_root)
    violations: list[HygieneViolation] = []
    violations.extend(check_forbidden_filenames(rel))
    violations.extend(check_parquet_manifest_policy(rel))
    violations.extend(check_file_size(path, rel_path=rel, max_bytes=max_bytes))
    violations.extend(check_forbidden_columns_in_file(path, rel_path=rel))

    if path.suffix.lower() not in _BINARY_SKIP_EXTS and path.stat().st_size <= max_bytes:
        raw = path.read_bytes()
        if b"\x00" not in raw[:8192]:
            text = raw.decode("utf-8", errors="replace")
            violations.extend(check_text_content_hygiene(rel, text))

    return violations


def scan_repository(
    repo_root: str | Path,
    *,
    staged_only: bool = False,
    paths: Iterable[str | Path] | None = None,
    max_bytes: int = MAX_TRACKED_FILE_BYTES,
) -> HygieneReport:
    """Scan staged or tracked repository files and return an aggregate :class:`HygieneReport`."""

    root = Path(repo_root).resolve()
    if paths is not None:
        targets = sorted(Path(p).resolve() for p in paths if Path(p).is_file())
    else:
        targets = _list_repo_files(root, staged_only=staged_only)

    violations: list[HygieneViolation] = []
    for target in targets:
        violations.extend(scan_file(target, repo_root=root, max_bytes=max_bytes))

    ordered = tuple(sorted(violations, key=lambda v: (v.path, v.code, v.detail)))
    return HygieneReport(
        passed=not ordered,
        files_checked=len(targets),
        violations=ordered,
    )


__all__ = [
    "ALLOWED_DATA_PARQUET_PATHS",
    "HygieneReport",
    "HygieneViolation",
    "check_file_size",
    "check_forbidden_columns_in_file",
    "check_forbidden_filenames",
    "check_parquet_manifest_policy",
    "check_text_content_hygiene",
    "scan_file",
    "scan_repository",
]
