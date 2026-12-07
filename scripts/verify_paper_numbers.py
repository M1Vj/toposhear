#!/usr/bin/env python3
"""Stage-5 Paper Number, SHA-256 Manifest, & Markdown/Math Hygiene Verifier.

Fail-closed verification gate returning exit code ``0`` ONLY when EVERY check passes:
1. Every SHA-256 hash listed in ``manifests/*.json`` matches the on-disk file.
2. Every numeric claim in ``paper/toposhear.md`` and ``README.md`` (inline
   ``<!-- claim:<path> -->...<!-- /claim -->`` tags, optional claim registry JSON,
   and structured GFM metric/Holm tables) matches ``results/stage5_summary.json``
   and ``manifests/*.json`` within exact rounding tolerance.
3. Markdown & math hygiene on ``paper/toposhear.md`` and ``README.md``:
   - Zero broken GFM tables (consistent unescaped pipe counts across every table)
   - Zero bare unescaped ``%`` inside ``$...$``, ``$$...$$``, or `` ```math `` blocks
   - Zero unbalanced ``$`` or ``$$`` math delimiters
   - Prominent ``AI Involvement & Transparency Disclosure`` heading in BOTH
     ``paper/toposhear.md`` and ``README.md``
   - Canonical ORCID ``0009-0003-3716-3129`` in ``CITATION.cff``
   - Zero local machine absolute paths, secrets, private emails, or proprietary refs.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import re
import sys
from typing import Any, Mapping, Sequence

_REPO_ROOT_DEFAULT = Path(__file__).resolve().parent.parent
if (_REPO_ROOT_DEFAULT / "src").is_dir() and str(_REPO_ROOT_DEFAULT / "src") not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT_DEFAULT / "src"))

from toposhear.contracts import canonical_json_sha256, file_sha256  # noqa: E402
from toposhear.manifest_guard import check_text_content_hygiene  # noqa: E402

CANONICAL_ORCID = "0009-0003-3716-3129"
CANONICAL_ORCID_URL = f"https://orcid.org/{CANONICAL_ORCID}"

_AI_DISCLOSURE_HEADING_RE = re.compile(
    r"^\s*#{1,6}\s+[^\n]*AI\s+Involvement\s*(?:&|and)\s*Transparency\s+Disclosure\b",
    re.IGNORECASE | re.MULTILINE,
)

_INLINE_CLAIM_RE = re.compile(
    r"<!--\s*claim:([A-Za-z0-9_.\-\[\]:/]+)(?:\s+scale=([0-9.eE+-]+))?(?:\s+tol=([0-9.eE+-]+))?\s*-->"
    r"(.*?)"
    r"<!--\s*/claim\s*-->",
    re.DOTALL,
)

_NUMBER_RE = re.compile(r"([+-]?\d+(?:,\d{3})*(?:\.\d+)?(?:[eE][+-]?\d+)?)(\s*(?:%|pp))?")
_BARE_PERCENT_RE = re.compile(r"(?<!\\)(?:\\\\)*%")
_OPERATORNAME_RE = re.compile(r"\\operatorname\b")
_GFM_FRAGILE_SINGLE_DOLLAR_RE = re.compile(r"\\[{},|]|'_|<!--")
_FENCE_OPEN_RE = re.compile(r"^(\s*)(`{3,}|~{3,})([^\n]*)$")
_TABLE_SEP_CELL_RE = re.compile(r"^:?-{3,}:?$")
MAX_MATH_RENDERERS_PER_FILE = 600


# ---------------------------------------------------------------------------
# 1. SHA-256 Manifest Verification
# ---------------------------------------------------------------------------


def _resolve_manifest_artifact_path(
    repo_root: Path,
    key_or_filename: str,
    manifest_path: Path,
) -> Path | None:
    """Resolve an artifact relative path or basename deterministically under repo_root."""
    direct = repo_root / key_or_filename
    if direct.is_file():
        return direct

    search_dirs = (
        repo_root / "results",
        repo_root / "results" / "stage1_5",
        repo_root / "results" / "stage2",
        repo_root / "results" / "stage2" / "ablations",
        repo_root / "results" / "stage3",
        repo_root / "results" / "stage4",
        repo_root / "figures",
        repo_root / "data",
        repo_root / "manifests",
        manifest_path.parent,
    )
    for d in search_dirs:
        cand = d / key_or_filename
        if cand.is_file():
            return cand
    return None


def verify_manifests(
    repo_root: Path,
    manifests_dir: Path,
) -> dict[str, Any]:
    """Verify every SHA-256 hash recorded in ``manifests/*.json``."""
    violations: list[dict[str, str]] = []
    manifest_files = sorted(manifests_dir.glob("*.json")) if manifests_dir.is_dir() else []
    if not manifest_files:
        violations.append(
            {
                "code": "E_NO_MANIFESTS",
                "path": str(manifests_dir.name),
                "detail": "no manifest JSON files found under manifests/",
            }
        )
        return {
            "passed": False,
            "manifests_checked": 0,
            "hashes_verified": 0,
            "violations": violations,
            "loaded_manifests": {},
        }

    hashes_verified = 0
    loaded_manifests: dict[str, Any] = {}

    for mf in manifest_files:
        rel_mf = mf.name
        try:
            data = json.loads(mf.read_text(encoding="utf-8"))
        except Exception as exc:
            violations.append(
                {"code": "E_MANIFEST_JSON_INVALID", "path": rel_mf, "detail": f"invalid JSON: {exc}"}
            )
            continue

        if not isinstance(data, dict):
            violations.append(
                {"code": "E_MANIFEST_NOT_OBJECT", "path": rel_mf, "detail": "manifest root must be a JSON object"}
            )
            continue

        loaded_manifests[mf.stem] = data

        # Self-digest check for freeze manifests (toposhear.contracts.write_freeze_manifest)
        if "manifest_sha256" in data and isinstance(data["manifest_sha256"], str):
            payload_only = {k: v for k, v in data.items() if k != "manifest_sha256"}
            expected_self = str(data["manifest_sha256"]).lower()
            actual_self = canonical_json_sha256(payload_only)
            hashes_verified += 1
            if actual_self != expected_self:
                violations.append(
                    {
                        "code": "E_MANIFEST_SELF_HASH_MISMATCH",
                        "path": rel_mf,
                        "detail": f"expected manifest_sha256={expected_self}, got {actual_self}",
                    }
                )

        # Collect (label, expected_sha256, expected_bytes, scope) entries across all supported shapes
        entries: list[tuple[str, str, int | None, str]] = []
        arts = data.get("artifacts")
        if isinstance(arts, dict):
            for k, rec in arts.items():
                if isinstance(rec, dict) and isinstance(rec.get("sha256"), str):
                    entries.append((str(k), str(rec["sha256"]).lower(), rec.get("bytes"), str(rec.get("scope", "repo"))))
        elif isinstance(arts, list):
            for rec in arts:
                if isinstance(rec, dict) and isinstance(rec.get("sha256"), str):
                    fname = str(rec.get("path") or rec.get("filename") or rec.get("name") or "")
                    entries.append((fname, str(rec["sha256"]).lower(), rec.get("bytes"), str(rec.get("scope", "repo"))))

        for single_key in ("output_parquet",):
            rec = data.get(single_key)
            if isinstance(rec, dict) and isinstance(rec.get("sha256"), str):
                fname = str(rec.get("path") or rec.get("name") or "")
                entries.append((fname, str(rec["sha256"]).lower(), rec.get("bytes"), "repo"))

        outputs = data.get("outputs")
        if isinstance(outputs, dict):
            for k, rec in outputs.items():
                if isinstance(rec, dict) and isinstance(rec.get("sha256"), str):
                    fname = str(rec.get("path") or rec.get("name") or k)
                    entries.append((fname, str(rec["sha256"]).lower(), rec.get("bytes"), "repo"))

        for fname, expected_sha, expected_bytes, scope in entries:
            if scope == "cache":
                # Private text caches live outside the repository; verify only if present locally
                resolved = _resolve_manifest_artifact_path(repo_root, fname, mf)
                if resolved is None:
                    continue
            else:
                resolved = _resolve_manifest_artifact_path(repo_root, fname, mf)
                if resolved is None:
                    violations.append(
                        {
                            "code": "E_MANIFEST_ARTIFACT_MISSING",
                            "path": f"{rel_mf}:{fname}",
                            "detail": f"repo artifact '{fname}' listed in manifest does not exist on disk",
                        }
                    )
                    continue

            actual_sha = file_sha256(resolved)
            hashes_verified += 1
            if actual_sha != expected_sha:
                violations.append(
                    {
                        "code": "E_SHA256_MISMATCH",
                        "path": f"{rel_mf}:{fname}",
                        "detail": f"expected sha256={expected_sha}, got {actual_sha}",
                    }
                )
            if expected_bytes is not None:
                actual_bytes = int(resolved.stat().st_size)
                if actual_bytes != int(expected_bytes):
                    violations.append(
                        {
                            "code": "E_BYTE_SIZE_MISMATCH",
                            "path": f"{rel_mf}:{fname}",
                            "detail": f"expected bytes={expected_bytes}, got {actual_bytes}",
                        }
                    )

    return {
        "passed": len(violations) == 0,
        "manifests_checked": len(manifest_files),
        "hashes_verified": hashes_verified,
        "violations": violations,
        "loaded_manifests": loaded_manifests,
    }


# ---------------------------------------------------------------------------
# 2. Numeric Claim Resolution & Verification
# ---------------------------------------------------------------------------


def resolve_dotted_path(
    root: Any,
    path_expr: str,
    *,
    loaded_manifests: Mapping[str, Any] | None = None,
) -> Any:
    """Resolve dotted path with optional ``[key]`` list lookup (e.g. ``holm_m12[C1].p_holm``)."""
    current: Any = root
    expr = path_expr.strip()
    if expr.startswith("manifest:"):
        _, rest = expr.split("manifest:", 1)
        m_name, _, sub_expr = rest.partition(":")
        if not loaded_manifests or m_name not in loaded_manifests:
            raise KeyError(f"manifest '{m_name}' not loaded")
        current = loaded_manifests[m_name]
        expr = sub_expr

    if not expr:
        return current

    token_re = re.compile(r"([^.\[\]]+)|\[([^\[\]]+)\]")
    for match in token_re.finditer(expr):
        key_part, bracket_part = match.group(1), match.group(2)
        if key_part is not None:
            if isinstance(current, Mapping) and key_part in current:
                current = current[key_part]
            elif isinstance(current, list) and key_part.isdigit():
                current = current[int(key_part)]
            else:
                raise KeyError(f"key '{key_part}' not found while resolving '{path_expr}'")
        elif bracket_part is not None:
            if isinstance(current, list):
                if bracket_part.isdigit():
                    current = current[int(bracket_part)]
                else:
                    found = None
                    for item in current:
                        if isinstance(item, Mapping) and any(
                            str(item.get(id_k, "")) == bracket_part
                            for id_k in ("contrast_id", "key", "detector", "label", "name")
                        ):
                            found = item
                            break
                    if found is None:
                        raise KeyError(f"list item '{bracket_part}' not found in '{path_expr}'")
                    current = found
            elif isinstance(current, Mapping) and bracket_part in current:
                current = current[bracket_part]
            else:
                raise KeyError(f"bracket key '{bracket_part}' not found while resolving '{path_expr}'")
    return current


def _parse_reported_number(text: str) -> tuple[float, int, str]:
    """Return ``(numeric_value, decimal_places, unit_str)`` from a markdown claim snippet."""
    m = _NUMBER_RE.search(text)
    if m is None:
        raise ValueError(f"no numeric value found in claim snippet {text!r}")
    num_str = m.group(1).replace(",", "")
    unit = (m.group(2) or "").strip()
    val = float(num_str)
    if "." in num_str and "e" not in num_str.lower():
        decimals = len(num_str.split(".", 1)[1])
    elif "e" in num_str.lower():
        decimals = 6
    else:
        decimals = 0
    return val, decimals, unit


def _check_numeric_match(
    reported: float,
    actual: float,
    *,
    decimals: int,
    unit: str,
    scale_override: float | None = None,
    tol_override: float | None = None,
) -> tuple[bool, float, float]:
    """Compare reported vs actual within exact half-ULP rounding tolerance."""
    if scale_override is not None:
        scaled_actual = actual * scale_override
    elif unit in ("%", "pp"):
        # If actual is a probability/fraction in [-1.05, 1.05], scale by 100 for %/pp
        scaled_actual = actual * 100.0 if abs(actual) <= 1.05 else actual
    else:
        scaled_actual = actual

    if tol_override is not None:
        tol = float(tol_override)
    else:
        tol = 0.5 * (10.0 ** (-decimals)) + 1e-9

    diff = abs(reported - scaled_actual)
    return (diff <= tol), scaled_actual, tol


def _extract_gfm_tables_with_lines(text: str) -> list[dict[str, Any]]:
    """Extract all GFM table blocks outside fenced code blocks."""
    lines = text.splitlines()
    tables: list[dict[str, Any]] = []
    in_fence = False
    fence_char = ""
    fence_len = 0
    i = 0
    n = len(lines)

    while i < n:
        line = lines[i]
        fm = _FENCE_OPEN_RE.match(line)
        if not in_fence and fm:
            in_fence = True
            fence_char = fm.group(2)[0]
            fence_len = len(fm.group(2))
            i += 1
            continue
        if in_fence:
            stripped = line.strip()
            if stripped and all(ch == fence_char for ch in stripped) and len(stripped) >= fence_len:
                in_fence = False
            i += 1
            continue

        # Detect start of a GFM table: line i has '|', line i+1 is a GFM separator row
        if "|" in line and i + 1 < n and _looks_like_separator_row(lines[i + 1]):
            block_lines: list[tuple[int, str]] = [(i + 1, line), (i + 2, lines[i + 1])]
            j = i + 2
            while j < n and lines[j].strip() and "|" in lines[j]:
                block_lines.append((j + 1, lines[j]))
                j += 1
            tables.append({"start_line": i + 1, "rows": block_lines})
            i = j
            continue
        i += 1
    return tables


def _split_gfm_row(line: str) -> list[str]:
    """Split a GFM table row on every unescaped pipe (GFM §4.10, even inside code/math)."""
    s = line.strip()
    if s.startswith("|"):
        s = s[1:]
    if s.endswith("|"):
        # Count trailing backslashes immediately preceding the final '|'
        bs = 0
        k = len(s) - 2
        while k >= 0 and s[k] == "\\":
            bs += 1
            k -= 1
        if bs % 2 == 0:
            s = s[:-1]

    cells: list[str] = []
    buf: list[str] = []
    idx = 0
    length = len(s)
    while idx < length:
        ch = s[idx]
        if ch == "\\" and idx + 1 < length and s[idx + 1] == "|":
            buf.append(ch)
            buf.append("|")
            idx += 2
            continue
        if ch == "|":
            cells.append("".join(buf).strip())
            buf = []
            idx += 1
            continue
        buf.append(ch)
        idx += 1
    cells.append("".join(buf).strip())
    return cells


def _looks_like_separator_row(line: str) -> bool:
    if "|" not in line:
        return False
    cells = _split_gfm_row(line)
    if len(cells) < 2:
        return False
    return all(_TABLE_SEP_CELL_RE.match(c.replace(" ", "")) is not None for c in cells)


def verify_numeric_claims(
    *,
    docs: Mapping[str, str],
    summary: Mapping[str, Any],
    loaded_manifests: Mapping[str, Any],
    registry_entries: Sequence[Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    """Verify inline claim tags, optional registry entries, and canonical GFM summary tables."""
    violations: list[dict[str, str]] = []
    claims_checked = 0

    # (A) Inline <!-- claim:path -->value<!-- /claim --> tags
    for doc_label, content in docs.items():
        for match in _INLINE_CLAIM_RE.finditer(content):
            path_expr = match.group(1)
            scale_str = match.group(2)
            tol_str = match.group(3)
            snippet = match.group(4).strip()
            claims_checked += 1
            try:
                actual_raw = resolve_dotted_path(summary, path_expr, loaded_manifests=loaded_manifests)
                if actual_raw is None or isinstance(actual_raw, bool):
                    raise ValueError(f"resolved value at '{path_expr}' is non-numeric ({actual_raw!r})")
                actual_f = float(actual_raw)
                reported, decimals, unit = _parse_reported_number(snippet)
                scale_ov = float(scale_str) if scale_str is not None else None
                tol_ov = float(tol_str) if tol_str is not None else None
                ok, expected_scaled, tol = _check_numeric_match(
                    reported, actual_f, decimals=decimals, unit=unit, scale_override=scale_ov, tol_override=tol_ov
                )
                if not ok:
                    violations.append(
                        {
                            "code": "E_CLAIM_NUMBER_MISMATCH",
                            "path": f"{doc_label}:{path_expr}",
                            "detail": (
                                f"reported={reported} ({snippet!r}) vs actual={expected_scaled:.6f} "
                                f"(raw={actual_f}, tol={tol:.6g})"
                            ),
                        }
                    )
            except Exception as exc:
                violations.append(
                    {
                        "code": "E_CLAIM_RESOLUTION_FAILED",
                        "path": f"{doc_label}:{path_expr}",
                        "detail": str(exc),
                    }
                )

    # (B) Optional external JSON claim registry
    for entry in registry_entries or ():
        doc_key = str(entry.get("file", "paper/toposhear.md"))
        content = docs.get(doc_key)
        if content is None:
            violations.append(
                {"code": "E_REGISTRY_FILE_MISSING", "path": doc_key, "detail": "registry target file not loaded"}
            )
            continue
        pat = str(entry["pattern"])
        path_expr = str(entry["path"])
        scale_ov = float(entry["scale"]) if entry.get("scale") is not None else None
        tol_ov = float(entry["tolerance"]) if entry.get("tolerance") is not None else None
        claims_checked += 1
        m = re.search(pat, content)
        if m is None:
            violations.append(
                {"code": "E_REGISTRY_PATTERN_NOT_FOUND", "path": f"{doc_key}:{path_expr}", "detail": f"pattern {pat!r} not found"}
            )
            continue
        snippet = m.group(1) if m.lastindex else m.group(0)
        try:
            actual_f = float(resolve_dotted_path(summary, path_expr, loaded_manifests=loaded_manifests))
            reported, decimals, unit = _parse_reported_number(snippet)
            ok, expected_scaled, tol = _check_numeric_match(
                reported, actual_f, decimals=decimals, unit=unit, scale_override=scale_ov, tol_override=tol_ov
            )
            if not ok:
                violations.append(
                    {
                        "code": "E_CLAIM_NUMBER_MISMATCH",
                        "path": f"{doc_key}:{path_expr}",
                        "detail": f"reported={reported} vs actual={expected_scaled:.6f} (tol={tol:.6g})",
                    }
                )
        except Exception as exc:
            violations.append(
                {"code": "E_CLAIM_RESOLUTION_FAILED", "path": f"{doc_key}:{path_expr}", "detail": str(exc)}
            )

    # (C) Automatic GFM table row verification for canonical detector & Holm M=12 tables
    det_map = summary.get("detectors") or {}
    holm_list = summary.get("holm_m12") or []
    holm_by_id = {str(item.get("contrast_id")): item for item in holm_list if isinstance(item, Mapping)}
    primary_split = "eval_all" if summary.get("mode") == "full" else "pilot_raid_oof"

    for doc_label, content in docs.items():
        for tbl in _extract_gfm_tables_with_lines(content):
            if len(tbl["rows"]) < 3:
                continue
            headers = [h.lower().strip("*` ") for h in _split_gfm_row(tbl["rows"][0][1])]
            col_auroc = next((i for i, h in enumerate(headers) if h == "auroc"), None)
            col_sauc = next((i for i, h in enumerate(headers) if h in ("sauc@1%", "sauc_1pct", "sauc@1\\%")), None)
            col_tpr1 = next((i for i, h in enumerate(headers) if h in ("tpr@1%", "tpr@1%fpr", "tpr_1pct")), None)
            col_tpr5 = next((i for i, h in enumerate(headers) if h in ("tpr@5%", "tpr@5%fpr", "tpr_5pct")), None)
            col_pholm = next((i for i, h in enumerate(headers) if h in ("p_holm", "p-holm")), None)

            for line_no, raw_row in tbl["rows"][2:]:
                cells = _split_gfm_row(raw_row)
                if not cells or len(cells) != len(headers):
                    continue
                row_key = cells[0].strip("*` ")
                # Detector table check
                if row_key in det_map and any(c is not None for c in (col_auroc, col_sauc, col_tpr1, col_tpr5)):
                    sp_dict = (det_map[row_key].get("splits") or {}).get(primary_split) or {}
                    for col_i, metric_k in (
                        (col_auroc, "auroc"),
                        (col_sauc, "sauc_1pct"),
                        (col_tpr1, "tpr_1pct"),
                        (col_tpr5, "tpr_5pct"),
                    ):
                        if col_i is None or sp_dict.get(metric_k) is None:
                            continue
                        cell_txt = cells[col_i]
                        if "<!-- claim:" in cell_txt or cell_txt in ("-", "—", "N/A", "n/a", ""):
                            continue
                        try:
                            rep, dec, unit = _parse_reported_number(cell_txt)
                            claims_checked += 1
                            ok, exp_s, tol = _check_numeric_match(
                                rep, float(sp_dict[metric_k]), decimals=dec, unit=unit
                            )
                            if not ok:
                                violations.append(
                                    {
                                        "code": "E_TABLE_NUMBER_MISMATCH",
                                        "path": f"{doc_label}:L{line_no}:{row_key}.{metric_k}",
                                        "detail": f"table cell={rep} vs actual={exp_s:.6f} (tol={tol:.6g})",
                                    }
                                )
                        except ValueError:
                            continue
                # Holm M=12 table check
                if row_key in holm_by_id and col_pholm is not None:
                    cell_txt = cells[col_pholm]
                    if "<!-- claim:" not in cell_txt and cell_txt not in ("-", "—", "N/A", ""):
                        try:
                            rep, dec, unit = _parse_reported_number(cell_txt)
                            claims_checked += 1
                            actual_p = float(holm_by_id[row_key]["p_holm"])
                            ok, exp_s, tol = _check_numeric_match(rep, actual_p, decimals=dec, unit=unit)
                            if not ok:
                                violations.append(
                                    {
                                        "code": "E_TABLE_NUMBER_MISMATCH",
                                        "path": f"{doc_label}:L{line_no}:{row_key}.p_holm",
                                        "detail": f"table p_holm={rep} vs actual={exp_s:.6g} (tol={tol:.6g})",
                                    }
                                )
                        except ValueError:
                            continue

    return {
        "passed": len(violations) == 0,
        "claims_checked": claims_checked,
        "violations": violations,
    }


# ---------------------------------------------------------------------------
# 3. Markdown, GFM Table, Math & Transparency / ORCID Hygiene Checks
# ---------------------------------------------------------------------------


def check_gfm_tables(doc_label: str, content: str) -> list[dict[str, str]]:
    """Verify zero broken GFM tables (consistent pipe counts & valid separator rows)."""
    violations: list[dict[str, str]] = []
    lines = content.splitlines()
    in_fence = False
    fence_char = ""
    fence_len = 0
    i = 0
    n = len(lines)

    while i < n:
        line = lines[i]
        fm = _FENCE_OPEN_RE.match(line)
        if not in_fence and fm:
            in_fence = True
            fence_char = fm.group(2)[0]
            fence_len = len(fm.group(2))
            i += 1
            continue
        if in_fence:
            stripped = line.strip()
            if stripped and all(ch == fence_char for ch in stripped) and len(stripped) >= fence_len:
                in_fence = False
            i += 1
            continue

        if "|" in line and i + 1 < n and _looks_like_separator_row(lines[i + 1]):
            header_cols = len(_split_gfm_row(line))
            sep_cols = len(_split_gfm_row(lines[i + 1]))
            if header_cols != sep_cols:
                violations.append(
                    {
                        "code": "E_BROKEN_GFM_TABLE",
                        "path": f"{doc_label}:L{i + 1}",
                        "detail": f"header has {header_cols} columns but separator row has {sep_cols}",
                    }
                )
            j = i + 2
            while j < n and lines[j].strip() and "|" in lines[j]:
                row_cols = len(_split_gfm_row(lines[j]))
                if row_cols != header_cols:
                    violations.append(
                        {
                            "code": "E_BROKEN_GFM_TABLE",
                            "path": f"{doc_label}:L{j + 1}",
                            "detail": f"table body row has {row_cols} columns; expected {header_cols}",
                        }
                    )
                j += 1
            i = j
            continue
        i += 1
    return violations


def check_math_hygiene(
    doc_label: str,
    content: str,
    *,
    max_math_renderers: int = MAX_MATH_RENDERERS_PER_FILE,
) -> tuple[list[dict[str, str]], dict[str, int]]:
    """Enforce GitHub Chromium MathJax P0 rules & delimiter hygiene.

    Checks:
    1. Strict ``<= 600`` ``<math-renderer>`` budget per Markdown file (inline + fenced math).
    2. ZERO ``$$...$$`` display math blocks (must use fenced ```` ```math ```` blocks).
    3. ZERO ``\\operatorname{...}`` macros anywhere (must use ``\\mathrm{...}``).
    4. Zero bare unescaped ``%`` inside math expressions.
    5. Zero unbalanced ``$`` / ``$$`` delimiters.
    """
    violations: list[dict[str, str]] = []
    lines = content.splitlines()

    in_fence = False
    fence_char = ""
    fence_len = 0
    in_math_fence = False
    prose_lines: list[tuple[int, str]] = []
    math_renderer_count = 0
    dollar_display_count = 0
    operatorname_count = 0

    for line_no, line in enumerate(lines, start=1):
        fm = _FENCE_OPEN_RE.match(line)
        if not in_fence and fm:
            in_fence = True
            fence_char = fm.group(2)[0]
            fence_len = len(fm.group(2))
            lang = fm.group(3).strip().lower()
            in_math_fence = lang in ("math", "latex", "tex")
            if in_math_fence:
                math_renderer_count += 1
            continue
        if in_fence:
            stripped = line.strip()
            if stripped and all(ch == fence_char for ch in stripped) and len(stripped) >= fence_len:
                in_fence = False
                in_math_fence = False
                continue
            if in_math_fence:
                if _BARE_PERCENT_RE.search(line):
                    violations.append(
                        {
                            "code": "E_BARE_PERCENT_IN_MATH",
                            "path": f"{doc_label}:L{line_no}",
                            "detail": "bare unescaped '%' inside ```math block",
                        }
                    )
                if _OPERATORNAME_RE.search(line):
                    operatorname_count += 1
                    violations.append(
                        {
                            "code": "E_FORBIDDEN_OPERATORNAME",
                            "path": f"{doc_label}:L{line_no}",
                            "detail": "forbidden '\\operatorname' in ```math block (use '\\mathrm{...}')",
                        }
                    )
            continue
        prose_lines.append((line_no, line))

    # Walk prose outside inline code spans to track $$ and $ math regions cleanly
    in_display = False
    in_inline = False
    display_open_line = 0
    inline_open_line = 0
    math_buf: list[str] = []

    def _flush_math_buf(open_line: int, kind: str) -> None:
        nonlocal operatorname_count
        expr = "".join(math_buf)
        if _BARE_PERCENT_RE.search(expr):
            violations.append(
                {
                    "code": "E_BARE_PERCENT_IN_MATH",
                    "path": f"{doc_label}:L{open_line}",
                    "detail": f"bare unescaped '%' inside {kind} math expression",
                }
            )
        if _OPERATORNAME_RE.search(expr):
            operatorname_count += 1
            violations.append(
                {
                    "code": "E_FORBIDDEN_OPERATORNAME",
                    "path": f"{doc_label}:L{open_line}",
                    "detail": f"forbidden '\\operatorname' inside {kind} math expression (use '\\mathrm{{...}}')",
                }
            )
        if kind == "$...$" and _GFM_FRAGILE_SINGLE_DOLLAR_RE.search(expr):
            violations.append(
                {
                    "code": "E_GFM_FRAGILE_INLINE_MATH",
                    "path": f"{doc_label}:L{open_line}",
                    "detail": (
                        "single-dollar inline math contains GFM-stripped escapes or HTML comments "
                        "(use GitHub backtick math $`...`$ or move comments outside math)"
                    ),
                }
            )
        math_buf.clear()

    for line_no, line in prose_lines:
        i = 0
        length = len(line)
        in_code_span = False
        code_tick_len = 0

        while i < length:
            ch = line[i]
            # Handle inline code spans (skip only when NOT inside math)
            if not in_display and not in_inline and ch == "`":
                j = i
                while j < length and line[j] == "`":
                    j += 1
                run = j - i
                if not in_code_span:
                    in_code_span = True
                    code_tick_len = run
                elif run == code_tick_len:
                    in_code_span = False
                i = j
                continue

            if in_code_span:
                i += 1
                continue

            # Escaped characters outside or inside math
            if ch == "\\" and i + 1 < length:
                if in_display or in_inline:
                    math_buf.append(ch)
                    math_buf.append(line[i + 1])
                i += 2
                continue

            # Display math delimiter $$ (FORBIDDEN on GitHub — must use fenced ```math blocks!)
            if ch == "$" and i + 1 < length and line[i + 1] == "$":
                if in_inline:
                    violations.append(
                        {
                            "code": "E_UNBALANCED_MATH_DELIMITER",
                            "path": f"{doc_label}:L{line_no}",
                            "detail": f"found '$$' while inline '$' from line {inline_open_line} is still open",
                        }
                    )
                    in_inline = False
                    math_buf.clear()
                if not in_display:
                    in_display = True
                    display_open_line = line_no
                    math_renderer_count += 1
                    dollar_display_count += 1
                    violations.append(
                        {
                            "code": "E_FORBIDDEN_DOLLAR_DISPLAY_MATH",
                            "path": f"{doc_label}:L{line_no}",
                            "detail": "forbidden '$$' display math block (use fenced ```math ... ``` instead)",
                        }
                    )
                    math_buf.clear()
                else:
                    _flush_math_buf(display_open_line, "$$...$$")
                    in_display = False
                i += 2
                continue

            # GitHub backtick-delimited inline math: $`...`$
            if not in_display and not in_inline and ch == "$" and i + 1 < length and line[i + 1] == "`":
                close_pos = line.find("`$", i + 2)
                if close_pos == -1:
                    violations.append(
                        {
                            "code": "E_UNBALANCED_MATH_DELIMITER",
                            "path": f"{doc_label}:L{line_no}",
                            "detail": "unclosed GitHub inline math '$`...`$'",
                        }
                    )
                    i += 2
                    continue
                math_renderer_count += 1
                math_buf.clear()
                math_buf.append(line[i + 2 : close_pos])
                _flush_math_buf(line_no, "$`...`$")
                i = close_pos + 2
                continue

            # Inline math delimiter $
            if ch == "$" and not in_display:
                if not in_inline:
                    in_inline = True
                    inline_open_line = line_no
                    math_renderer_count += 1
                    math_buf.clear()
                else:
                    _flush_math_buf(inline_open_line, "$...$")
                    in_inline = False
                i += 1
                continue

            if in_display or in_inline:
                math_buf.append(ch)
            i += 1

        # Inline $...$ should not silently dangle across blank lines
        if in_inline and not line.strip():
            violations.append(
                {
                    "code": "E_UNBALANCED_MATH_DELIMITER",
                    "path": f"{doc_label}:L{inline_open_line}",
                    "detail": "unclosed inline '$' math delimiter before blank line",
                }
            )
            in_inline = False
            math_buf.clear()
        elif in_display:
            math_buf.append("\n")

    if in_display:
        violations.append(
            {
                "code": "E_UNBALANCED_MATH_DELIMITER",
                "path": f"{doc_label}:L{display_open_line}",
                "detail": "unclosed '$$' display math delimiter at end of file",
            }
        )
    if in_inline:
        violations.append(
            {
                "code": "E_UNBALANCED_MATH_DELIMITER",
                "path": f"{doc_label}:L{inline_open_line}",
                "detail": "unclosed '$' inline math delimiter at end of file",
            }
        )

    if math_renderer_count > max_math_renderers:
        violations.append(
            {
                "code": "E_MATH_RENDERER_BUDGET_EXCEEDED",
                "path": doc_label,
                "detail": f"found {math_renderer_count} <math-renderer> spans (strict cap <= {max_math_renderers})",
            }
        )

    stats = {
        "math_renderer_count": math_renderer_count,
        "dollar_display_blocks": dollar_display_count,
        "operatorname_occurrences": operatorname_count,
    }
    return violations, stats


def check_disclosure_and_orcid(
    *,
    docs: Mapping[str, str],
    citation_path: Path,
) -> list[dict[str, str]]:
    """Require prominent AI Involvement & Transparency Disclosure heading & canonical ORCID."""
    violations: list[dict[str, str]] = []
    for doc_label, content in docs.items():
        if _AI_DISCLOSURE_HEADING_RE.search(content) is None:
            violations.append(
                {
                    "code": "E_MISSING_AI_DISCLOSURE_HEADING",
                    "path": doc_label,
                    "detail": "missing prominent markdown heading 'AI Involvement & Transparency Disclosure'",
                }
            )

    if not citation_path.is_file():
        violations.append(
            {
                "code": "E_CITATION_CFF_MISSING",
                "path": "CITATION.cff",
                "detail": f"missing {citation_path.name}",
            }
        )
    else:
        cit_text = citation_path.read_text(encoding="utf-8", errors="replace")
        if CANONICAL_ORCID not in cit_text or CANONICAL_ORCID_URL not in cit_text:
            violations.append(
                {
                    "code": "E_MISSING_CANONICAL_ORCID",
                    "path": "CITATION.cff",
                    "detail": f"CITATION.cff must include canonical ORCID {CANONICAL_ORCID_URL}",
                }
            )
    return violations


# ---------------------------------------------------------------------------
# Master Verifier Runner & CLI
# ---------------------------------------------------------------------------


def verify_all(
    *,
    repo_root: Path,
    summary_path: Path,
    manifests_dir: Path,
    paper_path: Path,
    readme_path: Path,
    citation_path: Path,
    claim_registry_path: Path | None = None,
) -> dict[str, Any]:
    all_violations: list[dict[str, str]] = []

    # 1. Manifests SHA-256 verification
    man_res = verify_manifests(repo_root, manifests_dir)
    all_violations.extend(man_res["violations"])

    # 2. Load stage5_summary.json
    summary: dict[str, Any] = {}
    if not summary_path.is_file():
        all_violations.append(
            {
                "code": "E_SUMMARY_JSON_MISSING",
                "path": summary_path.name,
                "detail": f"missing required summary JSON at {summary_path.name}",
            }
        )
    else:
        try:
            summary = json.loads(summary_path.read_text(encoding="utf-8"))
        except Exception as exc:
            all_violations.append(
                {"code": "E_SUMMARY_JSON_INVALID", "path": summary_path.name, "detail": f"invalid JSON: {exc}"}
            )

    # 3. Load paper/toposhear.md, README.md, and optional PREREGISTRATION.md
    docs: dict[str, str] = {}
    for label, fp in (("paper/toposhear.md", paper_path), ("README.md", readme_path)):
        if not fp.is_file():
            all_violations.append(
                {"code": "E_REQUIRED_DOC_MISSING", "path": label, "detail": f"required document '{label}' is missing"}
            )
        else:
            docs[label] = fp.read_text(encoding="utf-8")

    extra_docs: dict[str, str] = {}
    prereg_path = repo_root / "PREREGISTRATION.md"
    if prereg_path.is_file():
        extra_docs["PREREGISTRATION.md"] = prereg_path.read_text(encoding="utf-8")

    # 4. Claim registry (optional file) + inline/table numeric claim verification
    registry_entries: list[Mapping[str, Any]] = []
    if claim_registry_path is not None and claim_registry_path.is_file():
        raw_reg = json.loads(claim_registry_path.read_text(encoding="utf-8"))
        if isinstance(raw_reg, list):
            registry_entries = raw_reg
        elif isinstance(raw_reg, dict) and isinstance(raw_reg.get("claims"), list):
            registry_entries = raw_reg["claims"]

    claims_res = (
        verify_numeric_claims(
            docs=docs,
            summary=summary,
            loaded_manifests=man_res["loaded_manifests"],
            registry_entries=registry_entries,
        )
        if summary and docs
        else {"passed": False, "claims_checked": 0, "violations": []}
    )
    all_violations.extend(claims_res["violations"])

    # 5. Markdown tables, GitHub Chromium MathJax P0 rules, AI disclosure, ORCID, and privacy hygiene
    hygiene_violations: list[dict[str, str]] = []
    math_stats: dict[str, dict[str, int]] = {}
    for doc_label, content in {**docs, **extra_docs}.items():
        hygiene_violations.extend(check_gfm_tables(doc_label, content))
        m_viols, m_stat = check_math_hygiene(doc_label, content)
        hygiene_violations.extend(m_viols)
        math_stats[doc_label] = m_stat
        for hv in check_text_content_hygiene(doc_label, content):
            hygiene_violations.append(hv.as_dict())

    hygiene_violations.extend(check_disclosure_and_orcid(docs=docs, citation_path=citation_path))

    if citation_path.is_file():
        for hv in check_text_content_hygiene("CITATION.cff", citation_path.read_text(encoding="utf-8", errors="replace")):
            hygiene_violations.append(hv.as_dict())

    if manifests_dir.is_dir():
        for mf in sorted(manifests_dir.glob("*.json")):
            for hv in check_text_content_hygiene(f"manifests/{mf.name}", mf.read_text(encoding="utf-8", errors="replace")):
                hygiene_violations.append(hv.as_dict())

    all_violations.extend(hygiene_violations)

    passed = len(all_violations) == 0
    return {
        "passed": passed,
        "status": "PASS" if passed else "FAIL",
        "manifests_checked": man_res["manifests_checked"],
        "hashes_verified": man_res["hashes_verified"],
        "claims_checked": claims_res["claims_checked"],
        "docs_checked": sorted({**docs, **extra_docs}.keys()),
        "math_stats": math_stats,
        "violation_count": len(all_violations),
        "violations": all_violations,
    }


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Verify TOPOSHEAR SHA-256 manifests, paper/README numeric claims, GFM/math hygiene, AI disclosure & ORCID."
    )
    parser.add_argument("--repo-root", type=Path, default=_REPO_ROOT_DEFAULT)
    parser.add_argument("--summary-json", type=Path, default=None)
    parser.add_argument("--manifests-dir", type=Path, default=None)
    parser.add_argument("--paper", type=Path, default=None)
    parser.add_argument("--readme", type=Path, default=None)
    parser.add_argument("--citation", type=Path, default=None)
    parser.add_argument("--claim-registry", type=Path, default=None)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    repo_root = args.repo_root.resolve()
    summary_path = (args.summary_json or (repo_root / "results" / "stage5_summary.json")).resolve()
    manifests_dir = (args.manifests_dir or (repo_root / "manifests")).resolve()
    paper_path = (args.paper or (repo_root / "paper" / "toposhear.md")).resolve()
    readme_path = (args.readme or (repo_root / "README.md")).resolve()
    citation_path = (args.citation or (repo_root / "CITATION.cff")).resolve()
    default_reg = repo_root / "results" / "paper_claim_registry.json"
    claim_registry_path = args.claim_registry.resolve() if args.claim_registry else (default_reg if default_reg.is_file() else None)

    report = verify_all(
        repo_root=repo_root,
        summary_path=summary_path,
        manifests_dir=manifests_dir,
        paper_path=paper_path,
        readme_path=readme_path,
        citation_path=citation_path,
        claim_registry_path=claim_registry_path,
    )
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
