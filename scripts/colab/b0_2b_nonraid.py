#!/usr/bin/env python3
"""Stage-0 Parallel Disjoint Prep Burst B0.2b_nonraid (DetectRL-X + ESL + MAGE, <= 15 min).

Processes the 5 non-RAID pre-gen corpora strictly in parallel with B0.2a (RAID):
- DetectRL-X (Binary/binary_general_open.json, ijson yajl2_c, english & test, widened preamble strip + courtesy check)
- W&I+LOCNESS (joint pair eligibility, replacement=null skip, CEFR A >= 70% gate, N.dev.json)
- ELLIPSE (train.csv + test.zip pwd=b'ellipse_test')
- PERSUADE 2.0 (ell_status.strip() in {'Yes', 'No'})
- MAGE (utf-8-sig, inverted polarity is_ai = int(label == 0))

Emits:
  OUT_DIR / "cache/nonraid_processed.parquet"      (private Zstd cache — out-of-repo only!)
  OUT_DIR / "repo/manifests/b0_2b_nonraid.json"    (text-free attrition, CEFR funnel & DetectRL-X preamble-strip audit)
"""

from __future__ import annotations

import argparse
import gc
import os
from pathlib import Path
import sys
import time
from typing import Any, Dict, List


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
    PINNED_MODELS,
    add_common_args,
    cleanup_cuda,
    clear_hf_cache,
    ensure_packages,
    get_ram_gib,
    load_deberta_tokenizer,
    log_system_telemetry,
    resolve_runtime_config,
    write_burst_manifest,
    write_parquet_private_cache,
)
from scripts.colab.b0_2b_spine import (
    REQUIRED_PACKAGES,
    ensure_spacy_model,
    load_detectrl_x_candidates,
    load_ellipse_candidates,
    load_mage_candidates,
    load_persuade_candidates,
    load_wi_locness_candidates,
    process_documents_batch,
)


def main(argv: List[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="TOPOSHEAR B0.2b_nonraid Parallel Preprocessor")
    add_common_args(parser)
    parser.add_argument("--skip-pip", action="store_true")
    cfg, args = resolve_runtime_config(parser, "b0_2b_nonraid", argv)

    t0 = time.perf_counter()
    if not args.skip_pip:
        ensure_packages(REQUIRED_PACKAGES)
    os.environ["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = "1"
    os.environ["HF_XET_HIGH_PERFORMANCE"] = "1"
    telemetry = log_system_telemetry("b0_2b_nonraid")

    ram_gib = get_ram_gib()
    n_process = 1 if ram_gib < 20.0 else min(4, os.cpu_count() or 1)

    from transformers import AutoTokenizer

    nlp = ensure_spacy_model()
    rob_tok = AutoTokenizer.from_pretrained(
        PINNED_MODELS["roberta-large"]["repo_id"],
        revision=PINNED_MODELS["roberta-large"]["revision"],
        use_fast=True,
    )
    mod_tok = AutoTokenizer.from_pretrained(
        PINNED_MODELS["modernbert-large"]["repo_id"],
        revision=PINNED_MODELS["modernbert-large"]["revision"],
        use_fast=True,
    )
    deb_tok = load_deberta_tokenizer(
        PINNED_MODELS["deberta-v3-large"]["repo_id"],
        PINNED_MODELS["deberta-v3-large"]["revision"],
    )

    all_elig: List[Dict[str, Any]] = []
    stats: Dict[str, Any] = {}

    print("[b0_2b_nonraid] 1/5 DetectRL-X...", flush=True)
    det_raw, det_diag = load_detectrl_x_candidates(max_pairs_buffer=1600)
    det_proc = process_documents_batch(det_raw, nlp, rob_tok, mod_tok, deb_tok, n_process=n_process)
    det_elig = [r for r in det_proc if r["eligible"]]
    stats["detectrl_x"] = {
        **det_diag,
        "processed": len(det_proc),
        "eligible": len(det_elig),
        "retention": round(len(det_elig) / max(len(det_proc), 1), 4),
    }
    all_elig.extend(det_elig)
    del det_raw, det_proc, det_elig
    gc.collect()

    print("[b0_2b_nonraid] 2/5 W&I+LOCNESS...", flush=True)
    wi_pairs_raw, wi_nat_raw = load_wi_locness_candidates()
    wi_flat = [x for p in wi_pairs_raw for x in (p["raw"], p["edited"])]
    wi_flat_proc = process_documents_batch(wi_flat, nlp, rob_tok, mod_tok, deb_tok, n_process=n_process)
    wi_nat_proc = process_documents_batch(wi_nat_raw, nlp, rob_tok, mod_tok, deb_tok, n_process=n_process)
    wi_pair_map: Dict[str, Dict[str, Dict[str, Any]]] = {}
    for r in wi_flat_proc:
        role = "edited" if r["esl_group"] == "esl_edited" else "raw"
        wi_pair_map.setdefault(r["pair_id"], {})[role] = r
    cefr_funnel: Dict[str, Any] = {}
    wi_elig_rows: List[Dict[str, Any]] = []
    for lvl in ("A", "B", "C"):
        pids = [pid for pid, m in wi_pair_map.items() if m.get("raw", {}).get("cefr_level") == lvl]
        epids = [
            pid for pid in pids
            if wi_pair_map[pid].get("raw", {}).get("eligible")
            and wi_pair_map[pid].get("edited", {}).get("eligible")
        ]
        cefr_funnel[lvl] = {
            "total_pairs": len(pids),
            "joint_eligible_pairs": len(epids),
            "retention_rate": round(len(epids) / max(len(pids), 1), 4),
        }
        for pid in epids:
            wi_elig_rows.append(wi_pair_map[pid]["raw"])
            wi_elig_rows.append(wi_pair_map[pid]["edited"])
    wi_nat_elig = [r for r in wi_nat_proc if r["eligible"]]
    cefr_funnel["N"] = {
        "total_docs": len(wi_nat_proc),
        "eligible_docs": len(wi_nat_elig),
        "retention_rate": round(len(wi_nat_elig) / max(len(wi_nat_proc), 1), 4),
    }
    stats["wi_locness_cefr_funnel"] = cefr_funnel
    stats["wi_cefr_a_ge_70pct"] = bool(cefr_funnel["A"]["retention_rate"] >= 0.70)
    all_elig.extend(wi_elig_rows)
    all_elig.extend(wi_nat_elig)
    del wi_pairs_raw, wi_nat_raw, wi_flat, wi_flat_proc, wi_nat_proc, wi_elig_rows, wi_nat_elig
    gc.collect()

    print("[b0_2b_nonraid] 3/5 ELLIPSE...", flush=True)
    ell_raw = load_ellipse_candidates()
    ell_proc = process_documents_batch(ell_raw, nlp, rob_tok, mod_tok, deb_tok, n_process=n_process)
    ell_elig = [r for r in ell_proc if r["eligible"]]
    stats["ellipse"] = {
        "processed": len(ell_proc),
        "eligible": len(ell_elig),
        "retention": round(len(ell_elig) / max(len(ell_proc), 1), 4),
    }
    all_elig.extend(ell_elig)
    del ell_raw, ell_proc, ell_elig
    gc.collect()

    print("[b0_2b_nonraid] 4/5 PERSUADE 2.0...", flush=True)
    pers_raw = load_persuade_candidates(max_per_group=800)
    pers_proc = process_documents_batch(pers_raw, nlp, rob_tok, mod_tok, deb_tok, n_process=n_process)
    pers_elig = [r for r in pers_proc if r["eligible"]]
    stats["persuade"] = {
        "processed": len(pers_proc),
        "eligible": len(pers_elig),
        "retention": round(len(pers_elig) / max(len(pers_proc), 1), 4),
    }
    all_elig.extend(pers_elig)
    del pers_raw, pers_proc, pers_elig
    gc.collect()

    print("[b0_2b_nonraid] 5/5 MAGE...", flush=True)
    mage_raw = load_mage_candidates(max_per_class=600)
    mage_proc = process_documents_batch(mage_raw, nlp, rob_tok, mod_tok, deb_tok, n_process=n_process)
    mage_elig = [r for r in mage_proc if r["eligible"]]
    stats["mage"] = {
        "processed": len(mage_proc),
        "eligible": len(mage_elig),
        "retention": round(len(mage_elig) / max(len(mage_proc), 1), 4),
    }
    all_elig.extend(mage_elig)
    del mage_raw, mage_proc, mage_elig
    gc.collect()

    df_out = pd.DataFrame(all_elig)
    cache_path = cfg.cache_out_dir / "nonraid_processed.parquet"
    cache_meta = write_parquet_private_cache(df_out, cache_path)
    del df_out, all_elig
    clear_hf_cache()
    cleanup_cuda()

    manifest_path = cfg.repo_out_dir / "manifests" / "b0_2b_nonraid.json"
    payload = {
        "burst": "b0_2b_nonraid",
        "status": "PASS" if stats["wi_cefr_a_ge_70pct"] else "CEFR_A_BELOW_70",
        "wall_seconds": round(time.perf_counter() - t0, 2),
        "telemetry": telemetry,
        "spacy_n_process": n_process,
        "stats": stats,
        "private_cache": cache_meta,
    }
    write_burst_manifest(manifest_path, payload, artifact_paths=[], base_dir=cfg.repo_out_dir)
    print(
        f"[b0_2b_nonraid] status={payload['status']} rows={cache_meta['rows']} wall={payload['wall_seconds']}s",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    rc = main()
    if rc != 0:
        raise SystemExit(rc)
