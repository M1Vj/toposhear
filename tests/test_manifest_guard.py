"""Unit tests for manifest_guard, repo hygiene CLI, git pre-commit hook, and CI workflow."""

from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys

import pandas as pd
import pytest

from toposhear import manifest_guard

REPO_ROOT = Path(__file__).resolve().parent.parent


@pytest.mark.parametrize(
    "bad_col",
    ["full_text", "generation", "human_written_text", "edited_text"],
)
def test_manifest_guard_catches_forbidden_columns_in_parquet_csv_json(
    tmp_path: Path, bad_col: str
) -> None:
    df = pd.DataFrame({"doc_id": ["d1"], bad_col: ["some text"]})

    pq_file = tmp_path / "data" / "spine_manifest.parquet"
    pq_file.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(pq_file, index=False)
    v_pq = manifest_guard.check_forbidden_columns_in_file(pq_file, rel_path="data/spine_manifest.parquet")
    assert any(v.code == "E_FORBIDDEN_TEXT_COLUMN" for v in v_pq)

    csv_file = tmp_path / "sample.csv"
    df.to_csv(csv_file, index=False)
    v_csv = manifest_guard.check_forbidden_columns_in_file(csv_file, rel_path="sample.csv")
    assert any(v.code == "E_FORBIDDEN_TEXT_COLUMN" for v in v_csv)

    json_file = tmp_path / "sample.json"
    json_file.write_text(json.dumps([{"doc_id": "d1", bad_col: "abc"}]), encoding="utf-8")
    v_json = manifest_guard.check_forbidden_columns_in_file(json_file, rel_path="sample.json")
    assert any(v.code == "E_FORBIDDEN_TEXT_COLUMN" for v in v_json)

    jsonl_file = tmp_path / "sample.jsonl"
    jsonl_file.write_text(json.dumps({"doc_id": "d1", bad_col: "abc"}) + "\n", encoding="utf-8")
    v_jsonl = manifest_guard.check_forbidden_columns_in_file(jsonl_file, rel_path="sample.jsonl")
    assert any(v.code == "E_FORBIDDEN_TEXT_COLUMN" for v in v_jsonl)


def test_manifest_guard_allows_clean_spine_manifest_and_blocks_out_of_manifest_parquet(
    tmp_path: Path,
) -> None:
    data_dir = tmp_path / "data"
    data_dir.mkdir(parents=True, exist_ok=True)

    clean_pq = data_dir / "spine_manifest.parquet"
    pd.DataFrame(
        {
            "doc_id": ["d1"],
            "source": ["raid"],
            "split": ["dev_fit"],
            "component_id": ["cmp_abc"],
            "text_sha256": ["0" * 64],
            "word_count": [120],
        }
    ).to_parquet(clean_pq, index=False)
    assert manifest_guard.scan_file(clean_pq, repo_root=tmp_path) == []

    bad_pq = data_dir / "extra_dump.parquet"
    pd.DataFrame({"doc_id": ["d1"]}).to_parquet(bad_pq, index=False)
    viols = manifest_guard.scan_file(bad_pq, repo_root=tmp_path)
    assert any(v.code == "E_OUT_OF_MANIFEST_PARQUET" for v in viols)


def test_manifest_guard_enforces_10mib_size_cap(tmp_path: Path) -> None:
    f = tmp_path / "big.txt"
    f.write_bytes(b"a" * 2048)
    assert manifest_guard.check_file_size(f, max_bytes=2048) == []
    viols = manifest_guard.check_file_size(f, max_bytes=1024)
    assert any(v.code == "E_FILE_TOO_LARGE" for v in viols)


def test_manifest_guard_catches_secrets_emails_and_local_paths(
    tmp_path: Path,
) -> None:
    # Build synthetic fixtures dynamically so this test file contains zero guarded literals.
    fake_aws = "AK" + "IA1234567890ABCDEF"
    fake_gh = "gh" + "p_" + "a" * 36
    fake_hf = "hf" + "_" + "b" * 30
    fake_openai = "sk" + "-" + "c" * 30
    fake_slack = "xox" + "b-123456789012"
    fake_google = "AI" + "za" + "d" * 35
    fake_priv_key = "-----BEGIN RSA " + "PRIVATE KEY-----"
    fake_jwt = "eyJ" + "a" * 12 + ".eyJ" + "b" * 12 + "." + "c" * 12
    fake_email = "owner" + "@" + "private-mail.org"
    fake_local = "/" + "Users/" + "someone/secret/file.py"

    for sample in (
        f"key = '{fake_aws}'",
        f"tok = '{fake_gh}'",
        f"tok = '{fake_hf}'",
        f"tok = '{fake_openai}'",
        f"tok = '{fake_slack}'",
        f"tok = '{fake_google}'",
        fake_priv_key,
        fake_jwt,
    ):
        assert any(
            v.code == "E_SECRET_DETECTED"
            for v in manifest_guard.check_text_content_hygiene("src/a.py", sample)
        )
    assert any(
        v.code == "E_PRIVATE_EMAIL_DETECTED"
        for v in manifest_guard.check_text_content_hygiene("src/a.py", fake_email)
    )
    assert (
        manifest_guard.check_text_content_hygiene("src/a.py", "user@example.com") == []
    )
    assert any(
        v.code == "E_LOCAL_ABSOLUTE_PATH"
        for v in manifest_guard.check_text_content_hygiene("src/a.py", fake_local)
    )


def test_manifest_guard_blocks_forbidden_filenames() -> None:
    assert any(
        v.code == "E_FORBIDDEN_ENV_FILE"
        for v in manifest_guard.check_forbidden_filenames(".env.local")
    )
    assert any(
        v.code == "E_FORBIDDEN_ARTIFACT_EXTENSION"
        for v in manifest_guard.check_forbidden_filenames("models/weights.safetensors")
    )
    assert any(
        v.code == "E_FORBIDDEN_DIRECTORY"
        for v in manifest_guard.check_forbidden_filenames("raw/corpus.txt")
    )


def test_precommit_hook_ci_workflow_and_live_repo_hygiene() -> None:
    hook = REPO_ROOT / ".githooks" / "pre-commit"
    assert hook.is_file()
    assert os.access(hook, os.X_OK)

    ci_yml = REPO_ROOT / ".github" / "workflows" / "ci.yml"
    assert ci_yml.is_file()
    ci_text = ci_yml.read_text(encoding="utf-8")
    assert "pytest" in ci_text
    assert "scripts/check_repo_hygiene.py" in ci_text
    assert "scripts/verify_paper_numbers.py" in ci_text
    assert '"3.11"' in ci_text and '"3.12"' in ci_text

    # Run actual CLI script on live repository.
    proc = subprocess.run(
        [sys.executable, str(REPO_ROOT / "scripts" / "check_repo_hygiene.py"), "--repo-root", str(REPO_ROOT)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "PASS" in proc.stdout

    # JSON output mode works cleanly.
    proc_json = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "scripts" / "check_repo_hygiene.py"),
            "--repo-root",
            str(REPO_ROOT),
            "--json",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_json.returncode == 0
    payload = json.loads(proc_json.stdout)
    assert payload["passed"] is True
    assert payload["violations"] == []


def test_scan_repository_aggregate_catches_mixed_violations(tmp_path: Path) -> None:
    (tmp_path / "src").mkdir()
    (tmp_path / "data").mkdir()
    (tmp_path / "src" / "clean.py").write_text("x = 42\n", encoding="utf-8")
    (tmp_path / "src" / "leak.py").write_text(
        "p = '" + "/" + "Users/" + "alice/proj'\n", encoding="utf-8"
    )
    pd.DataFrame({"doc_id": ["1"], "full_text": ["leak"]}).to_parquet(
        tmp_path / "data" / "spine_manifest.parquet", index=False
    )
    report = manifest_guard.scan_repository(tmp_path)
    assert report.passed is False
    codes = {v.code for v in report.violations}
    assert "E_LOCAL_ABSOLUTE_PATH" in codes
    assert "E_FORBIDDEN_TEXT_COLUMN" in codes
