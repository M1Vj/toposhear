#!/usr/bin/env python3
"""Stage-0 Burst B0.2a — Bounded-RAM RAID 11.78 GB Chunked Candidate Filter (<= 30 min).

Streams ``liamdugan/raid`` ``train.csv`` (pinned SHA ``865cac741884``) using C-backed
``pandas.read_csv(..., chunksize=50_000, engine="c")`` with per-chunk ``gc.collect()``
so peak RAM stays strictly ``< 3.5 GB`` (safe even on 12.7 GB T4 runtimes).

Deterministically hashes ``source_id`` into 5 pairwise-disjoint buckets:
- ``dev_fit``: non-OOD human + AI candidates (~2.5x oversample of 1,000 target)
- ``calib``: native human + non-OOD AI candidates (~2.5x oversample of 1,400 target)
- ``eval_raid``: OOD models (gpt4/mistral/gpt3) clean + paraphrase/synonym/article_deletion
  preserving exact ``adv_source_id`` clean+attacked pairing
- ``stage0_pilot``: strictly disjoint RAID candidates for the 700-doc RAID pilot slice
  (300 native H + 200 clean AI + 200 attacked AI; NEVER overlaps calib or eval_raid)
- ``slice3_originals``: held-out RAID ``wiki``/``abstracts`` unedited human originals

Emits:
  OUT_DIR / "cache/raid_candidates.parquet"  (private Zstd text cache — out-of-repo only!)
  OUT_DIR / "repo/manifests/b0_2a_raid.json" (text-free repo-safe summary + SHA-256)
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import gc
import hashlib
import os
from pathlib import Path
import sys
import time
from typing import Any, Dict, List, Set, Tuple


def _bootstrap_paths() -> Path:
    candidates: List[Path] = []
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

import pandas as pd

from scripts.colab.common import (
    PINNED_DATASETS,
    add_common_args,
    cleanup_cuda,
    clear_hf_cache,
    ensure_packages,
    log_system_telemetry,
    resolve_runtime_config,
    write_burst_manifest,
    write_parquet_private_cache,
)

REQUIRED_PACKAGES = (
    "huggingface_hub",
    "pandas",
    "pyarrow",
)

OOD_MODELS = frozenset({"gpt4", "gpt3", "mistral", "mistral-chat"})
TARGET_ATTACKS = frozenset({"none", "paraphrase", "synonym", "article_deletion"})
SLICE3_DOMAINS = frozenset({"wiki", "abstracts"})
RAID_USECOLS = [
    "id",
    "adv_source_id",
    "source_id",
    "model",
    "decoding",
    "repetition_penalty",
    "attack",
    "domain",
    "generation",
]


def _source_bucket(source_id: str) -> Tuple[str, int]:
    """Deterministic partition of RAID source_id into 5 strictly disjoint buckets."""
    h = int.from_bytes(
        hashlib.sha256(f"toposhear_raid_bucket_v1|{source_id}".encode("utf-8")).digest()[:4],
        "big",
    )
    u = h % 10000
    if u < 2000:
        return "dev_fit", u
    if u < 4800:
        return "calib", u - 2000
    if u < 7200:
        return "eval_raid", u - 4800
    if u < 8800:
        return "stage0_pilot", u - 7200
    return "slice3_originals", u - 8800


def _sub_rank(key: str) -> int:
    return int.from_bytes(
        hashlib.sha256(f"toposhear_raid_subrank_v1|{key}".encode("utf-8")).digest()[:4],
        "big",
    )


def _keep_cap_row(
    bucket_rows: List[Dict[str, Any]],
    counter: Counter,
    cap_key: Tuple[Any, ...],
    per_key_cap: int,
    total_cap: int,
    row_dict: Dict[str, Any],
) -> bool:
    if len(bucket_rows) >= total_cap:
        return False
    if counter[cap_key] >= per_key_cap:
        return False
    bucket_rows.append(row_dict)
    counter[cap_key] += 1
    return True


def stream_raid_candidates(csv_path: Path, *, chunksize: int = 50_000) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Single-pass chunked streaming filter over RAID train.csv (< 3.5 GB peak RAM)."""
    dev_h: List[Dict[str, Any]] = []
    dev_ai: List[Dict[str, Any]] = []
    calib_h: List[Dict[str, Any]] = []
    calib_ai: List[Dict[str, Any]] = []
    eval_h: List[Dict[str, Any]] = []
    eval_ai_all: List[Dict[str, Any]] = []
    pilot_h: List[Dict[str, Any]] = []
    pilot_ai_clean: List[Dict[str, Any]] = []
    pilot_ai_atk: List[Dict[str, Any]] = []
    slice3_h: List[Dict[str, Any]] = []

    c_dev_h: Counter = Counter()
    c_dev_ai: Counter = Counter()
    c_calib_h: Counter = Counter()
    c_calib_ai: Counter = Counter()
    c_eval_h: Counter = Counter()
    c_pilot_h: Counter = Counter()
    c_pilot_clean: Counter = Counter()
    c_pilot_atk: Counter = Counter()
    c_slice3: Counter = Counter()

    # Keep a bounded deterministic subset of eval_raid source_ids so all 4 attacks
    # (none, paraphrase, synonym, article_deletion) are jointly retained with exact pairing.
    eval_ai_seen_per_key: Set[Tuple[str, str, str, str]] = set()
    pilot_atk_seen_sources: Set[Tuple[str, str]] = set()

    total_rows = 0
    chunks_read = 0
    attack_seen_counts: Counter = Counter()
    t0 = time.perf_counter()

    reader = pd.read_csv(
        csv_path,
        usecols=RAID_USECOLS,
        chunksize=chunksize,
        engine="c",
        dtype={
            "id": "string",
            "adv_source_id": "string",
            "source_id": "string",
            "model": "string",
            "decoding": "string",
            "repetition_penalty": "string",
            "attack": "string",
            "domain": "string",
            "generation": "string",
        },
        keep_default_na=True,
    )

    for chunk in reader:
        chunks_read += 1
        total_rows += len(chunk)

        atk_series = chunk["attack"].fillna("none").astype(str).str.lower()
        for k, v in atk_series.value_counts().items():
            attack_seen_counts[str(k)] += int(v)

        # Fast vectorized pre-filter to target attacks only
        mask = atk_series.isin(TARGET_ATTACKS) & chunk["generation"].notna()
        sub = chunk.loc[mask]
        if sub.empty:
            del chunk, sub
            gc.collect()
            continue

        # Iterate over compact Python tuples for minimal memory overhead
        for row in sub.itertuples(index=False):
            text = str(row.generation) if row.generation is not None else ""
            if len(text.strip()) < 20:
                continue

            rid = str(row.id)
            sid = str(row.source_id)
            adv_sid = "" if pd.isna(row.adv_source_id) else str(row.adv_source_id)
            model = str(row.model).strip().lower()
            decoding = "" if pd.isna(row.decoding) else str(row.decoding).strip().lower()
            rep_pen = "" if pd.isna(row.repetition_penalty) else str(row.repetition_penalty).strip().lower()
            attack = "none" if pd.isna(row.attack) else str(row.attack).strip().lower()
            domain = "" if pd.isna(row.domain) else str(row.domain).strip().lower()

            bucket, sub_u = _source_bucket(sid)
            is_human = model == "human"

            def _make_record(target_slice: str) -> Dict[str, Any]:
                return {
                    "doc_id": f"raid_{rid}",
                    "raid_id": rid,
                    "adv_source_id": adv_sid if adv_sid else rid,
                    "source_id": f"raid_src_{sid}",
                    "prompt_id": f"raid_src_{sid}",
                    "target_slice": target_slice,
                    "source": "raid",
                    "domain": domain,
                    "model": model,
                    "decoding": decoding,
                    "repetition_penalty": rep_pen,
                    "attack": attack,
                    "is_ai": 0 if is_human else 1,
                    "full_text": text,
                }

            if bucket == "dev_fit":
                if is_human and attack == "none":
                    _keep_cap_row(dev_h, c_dev_h, (domain,), 220, 1400, _make_record("dev_fit"))
                elif (
                    (not is_human)
                    and (model not in OOD_MODELS)
                    and attack == "none"
                    and rep_pen in {"no", ""}
                ):
                    _keep_cap_row(dev_ai, c_dev_ai, (domain, model), 55, 1400, _make_record("dev_fit"))

            elif bucket == "calib":
                if is_human and attack == "none":
                    _keep_cap_row(calib_h, c_calib_h, (domain,), 360, 2300, _make_record("calib"))
                elif (
                    (not is_human)
                    and (model not in OOD_MODELS)
                    and attack == "none"
                    and rep_pen in {"no", ""}
                ):
                    _keep_cap_row(calib_ai, c_calib_ai, (domain, model), 65, 1600, _make_record("calib"))

            elif bucket == "eval_raid":
                if is_human and attack == "none":
                    _keep_cap_row(eval_h, c_eval_h, (domain,), 200, 1300, _make_record("eval_raid"))
                elif (
                    (not is_human)
                    and (model in OOD_MODELS)
                    and rep_pen in {"no", ""}
                    and sub_u < 650  # ~870 deterministic eval_raid source_ids (< 20k rows across 4 attacks)
                ):
                    # Keep at most 1 clean+attacked trajectory per (source_id, model, decoding, attack)
                    dedup_key = (sid, model, decoding, attack)
                    if dedup_key not in eval_ai_seen_per_key:
                        eval_ai_seen_per_key.add(dedup_key)
                        eval_ai_all.append(_make_record("eval_raid"))

            elif bucket == "stage0_pilot":
                if is_human and attack == "none":
                    _keep_cap_row(pilot_h, c_pilot_h, (domain,), 140, 900, _make_record("stage0_pilot"))
                elif (not is_human) and attack == "none" and rep_pen in {"no", ""}:
                    _keep_cap_row(
                        pilot_ai_clean, c_pilot_clean, (domain, model), 35, 650, _make_record("stage0_pilot")
                    )
                elif (
                    (not is_human)
                    and attack in {"paraphrase", "synonym", "article_deletion"}
                    and rep_pen in {"no", ""}
                ):
                    key_src = (sid, attack)
                    if key_src not in pilot_atk_seen_sources:
                        if _keep_cap_row(
                            pilot_ai_atk,
                            c_pilot_atk,
                            (attack, domain),
                            55,
                            850,
                            _make_record("stage0_pilot"),
                        ):
                            pilot_atk_seen_sources.add(key_src)

            elif bucket == "slice3_originals":
                if is_human and attack == "none" and domain in SLICE3_DOMAINS:
                    _keep_cap_row(
                        slice3_h, c_slice3, (domain,), 320, 600, _make_record("slice3_originals")
                    )

        del chunk, sub
        gc.collect()
        if chunks_read % 20 == 0:
            print(
                f"[b0_2a_raid] chunk={chunks_read} rows={total_rows:,} "
                f"kept_eval_ai={len(eval_ai_all):,} elapsed={time.perf_counter()-t0:.1f}s",
                flush=True,
            )

    # Pair-join validation on eval_raid AI rows: keep clean docs and attacked docs whose
    # clean parent (raid_id == adv_source_id) exists in eval_ai_all, then subsample to ~2.5x quota.
    eval_clean_by_id: Dict[str, Dict[str, Any]] = {}
    eval_atk_by_parent: Dict[str, Dict[str, Dict[str, Any]]] = defaultdict(dict)
    for rec in eval_ai_all:
        if rec["attack"] == "none":
            eval_clean_by_id[rec["raid_id"]] = rec
        else:
            eval_atk_by_parent[rec["adv_source_id"]][rec["attack"]] = rec

    # Rank parents that have all 3 target attacks first, then partial pairs
    paired_eval_ai: List[Dict[str, Any]] = []
    parent_ids = sorted(
        eval_clean_by_id.keys(),
        key=lambda pid: (-len(eval_atk_by_parent.get(pid, {})), _sub_rank(pid)),
    )
    pair_domain_model_counts: Counter = Counter()
    for pid in parent_ids:
        atks = eval_atk_by_parent.get(pid, {})
        if not atks:
            continue
        parent_rec = eval_clean_by_id[pid]
        key_dm = (parent_rec["domain"], parent_rec["model"])
        if pair_domain_model_counts[key_dm] >= 35:
            continue
        pair_domain_model_counts[key_dm] += 1
        paired_eval_ai.append(parent_rec)
        for atk_name in ("paraphrase", "synonym", "article_deletion"):
            if atk_name in atks:
                paired_eval_ai.append(atks[atk_name])
        if len(paired_eval_ai) >= 3600:
            break

    all_rows = (
        dev_h
        + dev_ai
        + calib_h
        + calib_ai
        + eval_h
        + paired_eval_ai
        + pilot_h
        + pilot_ai_clean
        + pilot_ai_atk
        + slice3_h
    )
    df = pd.DataFrame(all_rows)
    if df.empty:
        raise RuntimeError("No candidate rows collected from RAID train.csv!")

    # Hard assert strict pairwise source_id disjointness across all 5 buckets
    slice_sources: Dict[str, Set[str]] = {
        sl: set(grp["source_id"].astype(str))
        for sl, grp in df.groupby("target_slice")
    }
    slice_names = sorted(slice_sources.keys())
    for i in range(len(slice_names)):
        for j in range(i + 1, len(slice_names)):
            s1, s2 = slice_names[i], slice_names[j]
            overlap = slice_sources[s1] & slice_sources[s2]
            assert not overlap, f"RAID source_id leakage between {s1} and {s2}: {len(overlap)} shared"

    summary = {
        "total_raid_rows_scanned": int(total_rows),
        "chunks_read": int(chunks_read),
        "chunksize": int(chunksize),
        "attack_counts_scanned": dict(attack_seen_counts),
        "kept_total_rows": int(len(df)),
        "kept_by_slice": {k: int(v) for k, v in df["target_slice"].value_counts().items()},
        "kept_by_slice_is_ai": {
            f"{sl}_ai{ai}": int(cnt)
            for (sl, ai), cnt in df.groupby(["target_slice", "is_ai"]).size().items()
        },
        "eval_raid_attack_counts": {
            k: int(v)
            for k, v in df.loc[df["target_slice"] == "eval_raid", "attack"].value_counts().items()
        },
        "eval_raid_ood_models": {
            k: int(v)
            for k, v in df.loc[df["target_slice"] == "eval_raid", "model"].value_counts().items()
        },
        "unique_source_ids_by_slice": {sl: len(s) for sl, s in slice_sources.items()},
        "pairwise_source_overlap": 0,
    }
    return df, summary


def main(argv: List[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="TOPOSHEAR B0.2a Bounded-RAM RAID Candidate Filter")
    add_common_args(parser)
    parser.add_argument("--chunksize", type=int, default=50_000, help="CSV chunksize (default: 50000).")
    parser.add_argument("--raid-csv", default=None, help="Optional local path to RAID train.csv.")
    parser.add_argument("--skip-pip", action="store_true", help="Skip pip installation check.")
    parser.add_argument("--keep-hf-cache", action="store_true", help="Do not clear HF cache after filtering.")
    cfg, args = resolve_runtime_config(parser, "b0_2a_raid", argv)

    t_start = time.perf_counter()
    if not args.skip_pip:
        ensure_packages(REQUIRED_PACKAGES)
    os.environ["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = "1"
    os.environ["HF_XET_HIGH_PERFORMANCE"] = "1"
    telemetry = log_system_telemetry("b0_2a_raid")

    if args.raid_csv:
        csv_path = Path(args.raid_csv).expanduser()
    else:
        from huggingface_hub import hf_hub_download

        raid_spec = PINNED_DATASETS["raid"]
        print(
            f"[b0_2a_raid] Downloading {raid_spec['repo_id']}@{raid_spec['revision']}/{raid_spec['filename']}...",
            flush=True,
        )
        csv_path = Path(
            hf_hub_download(
                repo_id=raid_spec["repo_id"],
                filename=raid_spec["filename"],
                repo_type="dataset",
                revision=raid_spec["revision"],
            )
        )

    df, summary = stream_raid_candidates(csv_path, chunksize=int(args.chunksize))

    cache_path = cfg.cache_out_dir / "raid_candidates.parquet"
    cache_meta = write_parquet_private_cache(df, cache_path)
    del df
    gc.collect()

    if not args.keep_hf_cache and not args.raid_csv:
        clear_hf_cache()
    cleanup_cuda()

    manifest_path = cfg.repo_out_dir / "manifests" / "b0_2a_raid.json"
    payload = {
        "burst": "b0_2a_raid",
        "status": "PASS",
        "wall_seconds": round(time.perf_counter() - t_start, 2),
        "telemetry": telemetry,
        "dataset": PINNED_DATASETS["raid"],
        "summary": summary,
        "private_cache": cache_meta,
    }
    write_burst_manifest(manifest_path, payload, artifact_paths=[], base_dir=cfg.repo_out_dir)
    print(
        f"[b0_2a_raid] Saved {cache_meta['rows']} RAID candidates ({cache_meta['bytes']/1e6:.2f} MB Zstd) "
        f"in {payload['wall_seconds']}s",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    rc = main()
    if rc != 0:
        raise SystemExit(rc)
