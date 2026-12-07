#!/usr/bin/env python3
"""Stage-0 End-to-End Resumable Burst (B0.2a -> B0.2b -> B0.3 -> B0.4 -> B0.5).

Sequentially executes all remaining Stage-0 steps inside a single Colab
``L4,A100,T4 --high-mem`` lease with a graceful soft time-budget guard
(default ``2600s`` inside a ``3400s`` lease timeout) so every completed step
syncs down intact and is automatically skipped on resume.

Preserves strict ``< 3.5 GB`` peak RAM hygiene (``clear_hf_cache()`` +
``cleanup_cuda()`` + ``gc.collect()`` between steps) and emits every canonical
per-burst SHA-256 manifest:
1. ``B0.2a`` -> ``cache/raid_candidates.parquet``, ``manifests/b0_2a_raid.json``
2. ``B0.2b`` -> ``repo/data/spine_manifest.parquet``, ``repo/results/stage0_pilot_manifest.parquet``,
   ``cache/{spine_pregen,stage0_pilot}.parquet``, ``manifests/b0_2b_spine.json``
3. ``B0.3``  -> ``repo/results/{b0_3_pilot_lm,stage0_pilot_nullb}.parquet``, ``manifests/b0_3_pilot_lm.json``
4. ``B0.4``  -> ``repo/results/b0_4_modernbert_pilot.parquet``, ``manifests/b0_4_modernbert_pilot.json``
5. ``B0.5``  -> ``repo/results/b0_5_roberta_pilot.parquet``, ``repo/results/stage0_kill_gate_report.json``,
   ``manifests/b0_5_roberta_pilot.json``
"""

from __future__ import annotations

import argparse
import gc
import os
from pathlib import Path
import sys
import time
from typing import List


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

from scripts.colab.common import (
    add_common_args,
    cleanup_cuda,
    clear_hf_cache,
    find_existing_file,
    log_system_telemetry,
    resolve_runtime_config,
)
from scripts.colab import b0_2a_raid, b0_2b_spine, b0_3_pilot_lm, b0_4_5_pilot_topo


def main(argv: List[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="TOPOSHEAR Resumable Stage-0 Runner (B0.2a -> B0.5)")
    add_common_args(parser)
    parser.add_argument(
        "--soft-time-budget-sec",
        type=float,
        default=2600.0,
        help="Stop gracefully before starting a new heavy step once elapsed exceeds this threshold.",
    )
    parser.add_argument(
        "--lm-only",
        action="store_true",
        help="Run disjoint B0.3 LM-only + B0.4 + B0.5 (--skip-eval) in parallel with standalone B0.3 PHD.",
    )
    cfg, args = resolve_runtime_config(parser, "b0_stage0_prep", argv)

    t0 = time.perf_counter()
    soft_budget = float(cfg.extra.get("soft_time_budget_sec", args.soft_time_budget_sec))
    lm_only_mode = bool(args.lm_only or cfg.extra.get("lm_only", False))
    log_system_telemetry("b0_stage0_prep")

    step_argv = [
        "--repo-dir", str(cfg.repo_dir),
        "--data-dir", str(cfg.data_dir),
        "--out-dir", str(cfg.out_dir),
        "--seed", str(cfg.seed),
    ]
    if getattr(args, "burst_config", None):
        step_argv.extend(["--burst-config", str(args.burst_config)])

    def _within_budget(step_label: str) -> bool:
        elapsed = time.perf_counter() - t0
        if elapsed >= soft_budget:
            print(
                f"[b0_stage0_prep] Soft time budget reached ({elapsed:.1f}s >= {soft_budget:.1f}s) "
                f"before {step_label}; exiting 0 cleanly so completed checkpoints sync down.",
                flush=True,
            )
            return False
        return True

    existing_pilot = find_existing_file(
        [cfg.data_dir / "stage0_pilot.parquet", cfg.cache_out_dir / "stage0_pilot.parquet"]
    )
    existing_man = find_existing_file(
        [
            cfg.repo_out_dir / "results" / "stage0_pilot_manifest.parquet",
            cfg.repo_dir / "results" / "stage0_pilot_manifest.parquet",
        ]
    )
    existing_spine = find_existing_file(
        [
            cfg.repo_out_dir / "data" / "spine_manifest.parquet",
            cfg.repo_dir / "data" / "spine_manifest.parquet",
        ]
    )
    b02b_already_done = (
        existing_pilot is not None and existing_man is not None and existing_spine is not None
    )

    # Step 1: B0.2a (RAID chunked filter)
    existing_raid = find_existing_file(
        [cfg.data_dir / "raid_candidates.parquet", cfg.cache_out_dir / "raid_candidates.parquet"]
    )
    if existing_raid is None and not b02b_already_done:
        print("[b0_stage0_prep] === Step 1/5: Running B0.2a (RAID chunked filter) ===", flush=True)
        rc = b0_2a_raid.main(step_argv)
        if rc != 0:
            return rc
        clear_hf_cache()
        cleanup_cuda()
        gc.collect()
    else:
        reason = existing_raid if existing_raid is not None else "B0.2b outputs already present"
        print(f"[b0_stage0_prep] Skipping B0.2a ({reason})", flush=True)

    # Step 2: B0.2b (Pre-gen spine + Disjoint Stage-0 pilot + Gate-0)
    if not b02b_already_done:
        if not _within_budget("B0.2b"):
            return 0
        print("[b0_stage0_prep] === Step 2/5: Running B0.2b (Pre-gen spine + Pilot + Gate-0) ===", flush=True)
        rc = b0_2b_spine.main(step_argv)
        if rc != 0:
            return rc
        clear_hf_cache()
        cleanup_cuda()
        gc.collect()
    else:
        print(f"[b0_stage0_prep] Skipping B0.2b (found {existing_pilot})", flush=True)

    # Step 3: B0.3 (Pilot Qwen2.5-1.5B stack + BASE CPD(k=1) [+ Dual-Backbone PHD] + NullB_idx)
    b03_target_name = "b0_3_pilot_lm_core.parquet" if lm_only_mode else "b0_3_pilot_lm.parquet"
    existing_b03 = find_existing_file(
        [
            cfg.repo_out_dir / "results" / b03_target_name,
            cfg.repo_dir / "results" / b03_target_name,
            cfg.repo_out_dir / "results" / "b0_3_pilot_lm.parquet",
            cfg.repo_dir / "results" / "b0_3_pilot_lm.parquet",
        ]
    )
    existing_nullb = find_existing_file(
        [
            cfg.repo_out_dir / "results" / "stage0_pilot_nullb.parquet",
            cfg.repo_dir / "results" / "stage0_pilot_nullb.parquet",
        ]
    )
    if existing_b03 is None or existing_nullb is None:
        if not _within_budget("B0.3"):
            return 0
        b03_args = [*step_argv, "--only", "lm"] if lm_only_mode else list(step_argv)
        print(f"[b0_stage0_prep] === Step 3/5: Running B0.3 (lm_only={lm_only_mode}) ===", flush=True)
        rc = b0_3_pilot_lm.main(b03_args)
        if rc != 0:
            return rc
        clear_hf_cache()
        cleanup_cuda()
        gc.collect()
    else:
        print(f"[b0_stage0_prep] Skipping B0.3 (found {existing_b03})", flush=True)

    # Step 4: B0.4 (ModernBERT-large Dual [MASK] + Gibbs MLM-Infill + Diagnostics)
    existing_b04 = find_existing_file(
        [
            cfg.repo_out_dir / "results" / "b0_4_modernbert_pilot.parquet",
            cfg.repo_dir / "results" / "b0_4_modernbert_pilot.parquet",
        ]
    )
    if existing_b04 is None:
        if not _within_budget("B0.4"):
            return 0
        print("[b0_stage0_prep] === Step 4/5: Running B0.4 (ModernBERT-large pilot) ===", flush=True)
        rc = b0_4_5_pilot_topo.main([*step_argv, "--part", "1", "--encoder", "modernbert-large"])
        if rc != 0:
            return rc
        clear_hf_cache()
        cleanup_cuda()
        gc.collect()
    else:
        print(f"[b0_stage0_prep] Skipping B0.4 (found {existing_b04})", flush=True)

    # Step 5: B0.5 (RoBERTa-large pilot [+ Full 5-fold OOF Stage-0 4-Gate Kill-Gate])
    existing_b05 = find_existing_file(
        [
            cfg.repo_out_dir / "results" / "b0_5_roberta_pilot.parquet",
            cfg.repo_dir / "results" / "b0_5_roberta_pilot.parquet",
        ]
    )
    existing_gate = find_existing_file(
        [
            cfg.repo_out_dir / "results" / "stage0_kill_gate_report.json",
            cfg.repo_dir / "results" / "stage0_kill_gate_report.json",
        ]
    )
    step5_done = (existing_b05 is not None) if lm_only_mode else (existing_gate is not None)
    if not step5_done:
        if not _within_budget("B0.5"):
            return 0
        print(f"[b0_stage0_prep] === Step 5/5: Running B0.5 (RoBERTa-large, skip_eval={lm_only_mode}) ===", flush=True)
        b05_args = [*step_argv, "--part", "2", "--encoder", "roberta-large"]
        if lm_only_mode:
            b05_args.append("--skip-eval")
        rc = b0_4_5_pilot_topo.main(b05_args)
        if rc != 0:
            return rc
        clear_hf_cache()
        cleanup_cuda()
        gc.collect()
    else:
        print(f"[b0_stage0_prep] Skipping B0.5 (found {existing_b05 or existing_gate})", flush=True)

    elapsed = round(time.perf_counter() - t0, 2)
    print(f"[b0_stage0_prep] ALL STAGE-0 STEPS COMPLETE in {elapsed}s", flush=True)
    return 0


if __name__ == "__main__":
    rc = main()
    if rc != 0:
        raise SystemExit(rc)
