#!/usr/bin/env python3
"""CLI entrypoint for repository hygiene, schema boundary, size, and secret checks."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys


def _bootstrap_src(repo_root: Path) -> None:
    src_dir = repo_root / "src"
    if src_dir.is_dir() and str(src_dir) not in sys.path:
        sys.path.insert(0, str(src_dir))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run TOPOSHEAR repository hygiene, schema, size, and privacy checks."
    )
    parser.add_argument(
        "--repo-root",
        type=Path,
        default=Path(__file__).resolve().parent.parent,
        help="Repository root directory (defaults to parent of scripts/).",
    )
    parser.add_argument(
        "--staged",
        action="store_true",
        help="Scan only git-staged files (used by .githooks/pre-commit).",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        dest="emit_json",
        help="Emit machine-readable JSON report.",
    )
    args = parser.parse_args(argv)

    repo_root = args.repo_root.resolve()
    _bootstrap_src(repo_root)

    from toposhear.manifest_guard import scan_repository

    report = scan_repository(repo_root, staged_only=args.staged)
    if args.emit_json:
        print(json.dumps(report.as_dict(), indent=2, sort_keys=True))
    else:
        mode = "staged" if args.staged else "repository"
        status = "PASS" if report.passed else "FAIL"
        print(
            f"[toposhear-hygiene] {status}: checked {report.files_checked} {mode} file(s), "
            f"{len(report.violations)} violation(s)."
        )
        for violation in report.violations:
            print(f"  - [{violation.code}] {violation.path}: {violation.detail}")
    return 0 if report.passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
