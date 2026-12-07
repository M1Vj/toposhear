"""Unit tests for config constants, CITATION.cff ORCID handoff, and contracts."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import pytest
import yaml

from toposhear import config, contracts

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_core_constants_match_preregistered_v3_spec() -> None:
    assert config.GLOBAL_SEED == 20261206
    assert config.STUDY4_SEED == 20260703
    assert config.CONTENT_POS == ("NOUN", "PROPN", "VERB", "ADJ", "ADV", "NUM")
    assert config.FUNCTION_POS == ("DET", "ADP", "AUX", "CCONJ", "SCONJ", "PRON", "PART")
    assert set(config.CONTENT_POS).isdisjoint(config.FUNCTION_POS)
    assert config.OBSERVER_PER_POS == 16
    assert config.SUBWORD_BUDGET == 10
    assert config.MIN_ELIGIBLE_PER_POS == 28
    assert config.DISJOINT_SENSITIVITY_FLOOR == 31
    assert config.NULL_B_FULL_BUDGET_FLOOR == 38
    assert config.MAX_INTERVENTION_FERTILITY == 4
    assert config.NULL_A_REPEATS == 6
    assert config.ROBERTA_CLIP_MAX_SUBWORDS == 480
    assert config.DEBERTA_CLIP_MAX_SUBWORDS == 508
    assert config.TAU0_NTS == pytest.approx(0.02)
    assert config.TAU0_SRTD == pytest.approx(0.05)
    assert config.TAU0_LANDSCAPE == pytest.approx(0.05)
    assert config.FORBIDDEN_TEXT_COLUMNS == (
        "full_text",
        "generation",
        "human_written_text",
        "edited_text",
    )
    assert config.MAX_TRACKED_FILE_BYTES == 10 * 1024 * 1024


def test_r3a_pinned_encoder_layer_tuples() -> None:
    assert dict(config.ENCODER_LAYER_TUPLES) == {
        "modernbert-large": (10, 20, 26),
        "modernbert-base": (8, 15, 20),
        "roberta-large": (8, 17, 22),
        "deberta-v3-large": (8, 17, 22),
        "roberta-base": (4, 8, 11),
    }
    for name, layers in config.ENCODER_LAYER_TUPLES.items():
        assert config.MODEL_REPOS[name]["layers"] == layers


def test_pinned_model_repos_and_trap_guards() -> None:
    expected_revs = {
        "modernbert-large": ("answerdotai/ModernBERT-large", "45bb4654a4d5"),
        "modernbert-base": ("answerdotai/ModernBERT-base", "8949b909ec90"),
        "roberta-large": ("FacebookAI/roberta-large", "722cf37b1afa"),
        "roberta-base": ("FacebookAI/roberta-base", "e2da8e2f811d"),
        "deberta-v3-large": ("microsoft/deberta-v3-large", "64a8c8eab3e3"),
        "qwen3-8b": ("Qwen/Qwen3-8B", "b968826d9c46"),
        "olmo-3-7b-instruct": ("allenai/OLMo-3-7B-Instruct", "6e5971d9eba4"),
        "mistral-7b-instruct-v0.3": ("mistralai/Mistral-7B-Instruct-v0.3", "c170c708c41d"),
        "granite-3.3-8b-instruct": ("ibm-granite/granite-3.3-8b-instruct", "51dd4bc2ade4"),
        "smollm3-3b": ("HuggingFaceTB/SmolLM3-3B", "a07cc9a04f16"),
        "qwen2.5-1.5b": ("Qwen/Qwen2.5-1.5B", "8faed761d45a"),
        "qwen2.5-1.5b-instruct": ("Qwen/Qwen2.5-1.5B-Instruct", "989aa7980e4c"),
        "falcon-7b": ("tiiuae/falcon-7b", "ec89142b67d7"),
        "falcon-7b-instruct": ("tiiuae/falcon-7b-instruct", "8782b5c5d8c9"),
        "bge-base-en-v1.5": ("BAAI/bge-base-en-v1.5", "a5beb1e3e68b"),
        "desklib-v1.01": ("desklib/ai-text-detector-v1.01", "5fdea974cd42"),
    }
    for key, (repo_id, rev) in expected_revs.items():
        entry = config.MODEL_REPOS[key]
        assert entry["repo_id"] == repo_id
        assert entry["revision"] == rev

    assert config.MODEL_REPOS["deberta-v3-large"]["use_safetensors"] is False
    assert config.MODEL_REPOS["deberta-v3-large"]["allow_fp16"] is False
    assert config.MODEL_REPOS["deberta-v3-large"]["attn_implementation"] == "eager"
    assert config.MODEL_REPOS["falcon-7b"]["trust_remote_code"] is False
    assert "coreml/*" in config.MODEL_REPOS["falcon-7b"]["ignore_patterns"]
    assert "consolidated.safetensors" in config.MODEL_REPOS["mistral-7b-instruct-v0.3"]["ignore_patterns"]


def test_pinned_column_schemas_exact_counts_and_endpoints() -> None:
    assert len(config.CORE_36_COLUMNS) == 36
    assert config.CORE_36_COLUMNS[0] == "w1_l35_nts"
    assert config.CORE_36_COLUMNS[-1] == "w4_l90_lam0"

    assert len(config.OPTIONAL_ETA0_9_COLUMNS) == 9
    assert config.OPTIONAL_ETA0_9_COLUMNS[0] == "delta_eta0_l35_UC"
    assert config.OPTIONAL_ETA0_9_COLUMNS[-1] == "delta_eta0_l90_U"

    assert len(config.OPTIONAL_H1_3_COLUMNS) == 3
    assert config.OPTIONAL_H1_3_COLUMNS == (
        "delta_rho_lam1_l35_U",
        "delta_rho_lam1_l70_U",
        "delta_rho_lam1_l90_U",
    )

    assert len(config.SCHEMA_45_COLUMNS) == 45
    assert len(config.SCHEMA_48_COLUMNS) == 48
    assert len(set(config.SCHEMA_48_COLUMNS)) == 48
    assert config.SCHEMA_45_COLUMNS == config.SCHEMA_48_COLUMNS[:45]

    assert len(config.NULL_B_18_COLUMNS) == 18
    assert len(set(config.NULL_B_18_COLUMNS)) == 18
    assert config.NULL_B_18_COLUMNS[0] == "nullb_l35_nts_UC"
    assert config.NULL_B_18_COLUMNS[-1] == "nullb_l90_lam0_UF"


def test_citation_cff_exact_canonical_orcid_author_block() -> None:
    cff_path = REPO_ROOT / "CITATION.cff"
    assert cff_path.is_file()
    parsed = yaml.safe_load(cff_path.read_text(encoding="utf-8"))
    assert parsed["authors"] == [
        {
            "family-names": "Mabansag",
            "given-names": "Vj Formaran",
            "alias": "M1Vj",
            "orcid": "https://orcid.org/0009-0003-3716-3129",
            "affiliation": "Visayas State University, Department of Computer Science and Technology",
        }
    ]
    assert parsed["repository-code"] == "https://github.com/M1Vj/toposhear"


def test_canonical_json_bytes_determinism_and_strictness() -> None:
    a = {"b": [1, True, None, "café"], "a": 1.5}
    b = {"a": 1.5, "b": [1, True, None, "café"]}
    assert contracts.canonical_json_bytes(a) == contracts.canonical_json_bytes(b)
    assert contracts.canonical_json_sha256(a) == contracts.canonical_json_sha256(b)
    assert len(contracts.canonical_json_sha256(a)) == 64


@pytest.mark.parametrize(
    "bad_value,exc_type",
    [
        (float("nan"), ValueError),
        (float("inf"), ValueError),
        (-math.inf, ValueError),
        ((1, 2), TypeError),
        ({1: "x"}, TypeError),
        ({1, 2}, TypeError),
    ],
)
def test_canonical_json_rejects_malformed_values(bad_value: object, exc_type: type[Exception]) -> None:
    with pytest.raises(exc_type):
        contracts.canonical_json_bytes(bad_value)


def test_derive_seed_preserves_study4_default_and_supports_lab10_seed() -> None:
    assert contracts.GLOBAL_SEED == 20260703
    expected_s4 = int.from_bytes(
        hashlib.sha256(b"20260703:doc_1:mask").digest()[:4], "big"
    )
    assert contracts.derive_seed("doc_1:mask") == expected_s4

    expected_l10 = int.from_bytes(
        hashlib.sha256(b"20261206:doc_1:mask").digest()[:4], "big"
    )
    assert contracts.derive_seed("doc_1:mask", seed=config.GLOBAL_SEED) == expected_l10
    assert expected_s4 != expected_l10


def test_derive_seed_rejects_invalid_inputs() -> None:
    with pytest.raises(ValueError):
        contracts.derive_seed("")
    with pytest.raises(TypeError):
        contracts.derive_seed(123)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        contracts.derive_seed("k", seed=True)  # type: ignore[arg-type]


def test_file_sha256_and_feature_code_hash_crlf_invariance(tmp_path: Path) -> None:
    f_lf = tmp_path / "a.py"
    f_crlf = tmp_path / "b.py"
    f_lf.write_bytes(b"x = 1\ny = 2\n")
    f_crlf.write_bytes(b"x = 1\r\ny = 2\r\n")

    assert contracts.file_sha256(f_lf) != contracts.file_sha256(f_crlf)
    assert contracts.feature_code_hash(f_lf) == contracts.feature_code_hash(f_crlf)

    default_hash = contracts.feature_code_hash()
    assert len(default_hash) == 64
    assert default_hash == contracts.feature_code_hash()


def test_write_freeze_manifest_atomic_and_self_consistent(tmp_path: Path) -> None:
    out_file = tmp_path / "manifests" / "freeze.json"
    manifest = contracts.write_freeze_manifest(
        out_file,
        feature_names=config.SCHEMA_48_COLUMNS,
        metadata={"stage": "stage0", "version": 3},
    )
    assert out_file.is_file()
    loaded = json.loads(out_file.read_text(encoding="utf-8"))
    assert loaded == manifest
    assert loaded["global_seed"] == 20261206
    assert loaded["study4_seed"] == 20260703
    assert len(loaded["feature_names"]) == 48

    digest = loaded.pop("manifest_sha256")
    assert digest == contracts.canonical_json_sha256(loaded)


def test_dataset_repos_pinned_revisions() -> None:
    assert config.DATASET_REPOS["raid"]["revision"] == "865cac741884"
    assert config.DATASET_REPOS["detectrl-x"]["revision"] == "cab73b0b0178"
    assert config.DATASET_REPOS["persuade-2"]["revision"] == "e46574c188a8"
    assert config.DATASET_REPOS["mage"]["revision"] == "342663f0a2b7"


def test_feature_code_hash_multi_file_and_empty_error(tmp_path: Path) -> None:
    f1 = tmp_path / "m1.py"
    f2 = tmp_path / "m2.py"
    f1.write_text("a = 1\n", encoding="utf-8")
    f2.write_text("b = 2\n", encoding="utf-8")
    h12 = contracts.feature_code_hash([f1, f2])
    h21 = contracts.feature_code_hash([f2, f1])
    assert h12 == h21 and len(h12) == 64
    with pytest.raises(ValueError):
        contracts.feature_code_hash([])
