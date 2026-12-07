#!/usr/bin/env python3
"""Reproducible 3-phase TOPOSHEAR spine builder & local cache verifier CLI.

3-Phase Canonical Spine Progression (7,600 total evaluated documents + 900 disjoint pilot):
  Phase 1 (Pre-Gen Spine — 6,400 docs + 900 disjoint Stage-0 pilot):
    - Burst B0.2a (`scripts/colab/b0_2a_raid.py`): bounded-RAM (< 3.5 GB) chunked stream of
      `liamdugan/raid@865cac741884` (`train.csv`, 11.78 GB) -> private `raid_candidates.parquet`.
    - Burst B0.2b (`scripts/colab/b0_2b_spine.py`): streams `DetectRL-X` (`cab73b0b0178`),
      `W&I+LOCNESS`, `ELLIPSE`, `PERSUADE 2.0` (`e46574c188a8`), and `MAGE` (`342663f0a2b7`);
      applies canonical 480/508 clipping, pinned `spacy==3.8.18 + en_core_web_sm`, fertility
      guard (`f_rob <= 4 and f_mod <= 4`), observer cloud (`n_0=16`), coupled 50/50 `Null-A`
      (`R=6`), union-find components, and Gate-0 checks -> text-free `data/spine_manifest.parquet`
      (6,400 rows, < 10 MiB) + `results/stage0_pilot_manifest.parquet` (900 rows) + private
      out-of-repo Zstd caches (`spine_pregen.parquet`, `stage0_pilot.parquet`).
  Phase 2 (Stage-1 Generations — +1,200 docs -> 7,600 total):
    - Burst B1.7: runs pinned `spacy==3.8.18 + en_core_web_sm` + 480/508 clip + `|C|,|F|>=28`
      check on the 1,200 Stage-1 docs (`500` clean + `200` EASE + `200` paraphrase + `100`
      lex-sub + `200` paired 2D AI-edited controls) and appends rows to `data/spine_manifest.parquet`
      and private `spine_v1.parquet`.
  Phase 3 (Full-Spine Null-B Surprisal Split — 7,600 rows):
    - Bursts B1.5a-c: computes BASE `Qwen/Qwen2.5-1.5B` (`8faed761d45a`) word-level surprisals
      and populates `NullB_idx` (`M_C_hi`, `M_C_lo`, `null_b_m`) across all 7,600 manifest rows
      prior to Stage 2 multi-encoder TOPOSHEAR extraction.

Privacy Boundary:
  - Committed `data/spine_manifest.parquet` MUST remain strictly text-free and <= 10 MiB.
  - Private Zstd text caches live strictly out-of-repo (`~/.cache/toposhear/`) and are
    SHA-256 verified against `data/spine_manifest.parquet` before every burst.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
from typing import Any, Dict, List, Optional

REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (REPO_ROOT / "src", REPO_ROOT):
    _ps = str(_p)
    if _ps not in sys.path:
        sys.path.insert(0, _ps)

import pandas as pd

from scripts.colab.common import (
    FORBIDDEN_TEXT_COLUMNS,
    MAX_REPO_ARTIFACT_BYTES,
    PINNED_DATASETS,
    sha256_file,
    sha256_text,
)


PIPELINE_SPEC: Dict[str, Any] = {
    "name": "TOPOSHEAR 3-Phase Canonical Spine Pipeline",
    "target_total_docs": 7600,
    "target_pregen_docs": 6400,
    "target_stage1_docs": 1200,
    "target_stage0_pilot_docs": 900,
    "privacy_invariants": {
        "max_repo_manifest_bytes": MAX_REPO_ARTIFACT_BYTES,
        "forbidden_repo_columns": sorted(FORBIDDEN_TEXT_COLUMNS),
        "private_cache_default_dir": "~/.cache/toposhear",
    },
    "pinned_datasets": PINNED_DATASETS,
    "phases": [
        {
            "phase": "Phase 1 (B0.2a -> B0.2b)",
            "bursts": ["scripts/colab/b0_2a_raid.py", "scripts/colab/b0_2b_spine.py"],
            "rows_manifest": 6400,
            "rows_pilot": 900,
            "outputs_repo": [
                "data/spine_manifest.parquet",
                "results/stage0_pilot_manifest.parquet",
                "manifests/b0_2a_raid.json",
                "manifests/b0_2b_spine.json",
            ],
            "outputs_private_cache": [
                "raid_candidates.parquet",
                "spine_pregen.parquet",
                "stage0_pilot.parquet",
            ],
        },
        {
            "phase": "Phase 2 (B1.7)",
            "bursts": ["B1.1-B1.6 -> B1.7"],
            "rows_manifest": 7600,
            "outputs_repo": ["data/spine_manifest.parquet"],
            "outputs_private_cache": ["spine_v1.parquet"],
        },
        {
            "phase": "Phase 3 (B1.5a-c)",
            "bursts": ["B1.5a-c (BASE Qwen2.5-1.5B surprisals -> NullB_idx)"],
            "rows_manifest": 7600,
            "outputs_repo": ["data/spine_manifest.parquet"],
            "outputs_private_cache": [],
        },
    ],
}


def verify_local_cache(
    manifest_path: Path,
    cache_path: Path,
    *,
    expected_cache_sha256: Optional[str] = None,
) -> Dict[str, Any]:
    """Verify a private Zstd text cache against a text-free repo manifest."""
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Manifest not found: {manifest_path}")
    if not cache_path.is_file():
        raise FileNotFoundError(f"Private cache not found: {cache_path}")

    man_size = manifest_path.stat().st_size
    if man_size > MAX_REPO_ARTIFACT_BYTES:
        raise ValueError(
            f"Manifest {manifest_path.name} exceeds 10 MiB limit ({man_size} bytes)."
        )

    df_man = pd.read_parquet(manifest_path)
    bad_cols = sorted(c for c in df_man.columns if str(c).lower() in FORBIDDEN_TEXT_COLUMNS)
    if bad_cols:
        raise ValueError(
            f"Privacy violation: manifest {manifest_path.name} contains raw-text columns {bad_cols}"
        )

    actual_cache_sha = sha256_file(cache_path)
    if expected_cache_sha256 and actual_cache_sha != expected_cache_sha256:
        raise ValueError(
            f"Cache file SHA-256 mismatch: expected {expected_cache_sha256}, got {actual_cache_sha}"
        )

    df_cache = pd.read_parquet(cache_path)
    required_cache_cols = {"doc_id", "text_sha256", "full_text"}
    missing_cache = sorted(required_cache_cols - set(df_cache.columns))
    if missing_cache:
        raise ValueError(f"Private cache missing required columns: {missing_cache}")

    merged = df_man[["doc_id", "split", "component_id", "text_sha256"]].merge(
        df_cache[["doc_id", "text_sha256", "full_text"]],
        on="doc_id",
        how="left",
        suffixes=("_man", "_cache"),
    )

    missing_rows = int(merged["full_text"].isna().sum())
    sha_mismatches = 0
    for row in merged.itertuples(index=False):
        if pd.isna(row.full_text):
            continue
        computed = sha256_text(str(row.full_text))
        if computed != str(row.text_sha256_man) or computed != str(row.text_sha256_cache):
            sha_mismatches += 1

    # Check connected-component disjointness across dev_fit, calib, and eval splits
    def _group(sp: str) -> str:
        return sp if sp in {"dev_fit", "calib", "stage0_pilot"} else "final_eval"

    comp_splits: Dict[str, set[str]] = {}
    for row in df_man[["component_id", "split"]].itertuples(index=False):
        comp_splits.setdefault(str(row.component_id), set()).add(_group(str(row.split)))
    leaked_comps = sum(1 for s in comp_splits.values() if len(s) > 1)

    passed = (missing_rows == 0) and (sha_mismatches == 0) and (leaked_comps == 0)
    return {
        "passed": passed,
        "manifest_name": manifest_path.name,
        "manifest_bytes": int(man_size),
        "manifest_sha256": sha256_file(manifest_path),
        "manifest_rows": int(len(df_man)),
        "cache_name": cache_path.name,
        "cache_bytes": int(cache_path.stat().st_size),
        "cache_sha256": actual_cache_sha,
        "cache_rows": int(len(df_cache)),
        "missing_rows": missing_rows,
        "row_sha256_mismatches": sha_mismatches,
        "component_split_leaks": leaked_comps,
        "splits": {k: int(v) for k, v in df_man["split"].value_counts().items()},
    }


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="TOPOSHEAR 3-Phase Canonical Spine Pipeline & Local Cache Verifier"
    )
    sub = parser.add_subparsers(dest="cmd")

    sub.add_parser("plan", help="Print the canonical 3-phase spine pipeline specification.")

    p_ver = sub.add_parser(
        "verify", help="Verify a local private text cache against data/spine_manifest.parquet."
    )
    p_ver.add_argument(
        "--manifest",
        default=str(REPO_ROOT / "data" / "spine_manifest.parquet"),
        help="Path to text-free spine manifest parquet.",
    )
    p_ver.add_argument(
        "--cache",
        default=str(Path("~/.cache/toposhear/spine_pregen.parquet").expanduser()),
        help="Path to private out-of-repo text cache parquet.",
    )
    p_ver.add_argument(
        "--expected-cache-sha256",
        default=None,
        help="Optional expected SHA-256 hex digest of the cache parquet file.",
    )

    p_run = sub.add_parser(
        "run-phase1",
        help="Execute Phase-1 pre-gen spine build (B0.2a -> B0.2b) on a remote/authorized host.",
    )
    p_run.add_argument("--data-dir", required=True, help="Private cache directory (e.g. ~/.cache/toposhear).")
    p_run.add_argument("--out-dir", required=True, help="Output root directory (creates repo/ and cache/).")
    p_run.add_argument("--skip-pip", action="store_true", help="Pass --skip-pip to burst scripts.")

    args, _ = parser.parse_known_args(argv)
    cmd = args.cmd or "plan"

    if cmd == "plan":
        print(json.dumps(PIPELINE_SPEC, indent=2, sort_keys=True))
        return 0

    if cmd == "verify":
        res = verify_local_cache(
            Path(args.manifest).expanduser(),
            Path(args.cache).expanduser(),
            expected_cache_sha256=args.expected_cache_sha256,
        )
        print(json.dumps(res, indent=2, sort_keys=True))
        return 0 if res["passed"] else 1

    if cmd == "run-phase1":
        from scripts.colab import b0_2a_raid, b0_2b_spine

        common_argv = ["--data-dir", args.data_dir, "--out-dir", args.out_dir]
        if args.skip_pip:
            common_argv.append("--skip-pip")
        rc1 = b0_2a_raid.main(common_argv)
        if rc1 != 0:
            return rc1
        return b0_2b_spine.main(common_argv)

    return 2


if __name__ == "__main__":
    rc = main()
    if rc != 0:
        raise SystemExit(rc)
