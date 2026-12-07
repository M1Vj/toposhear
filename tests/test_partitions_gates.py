"""Unit tests for partitions, DetectRL-X preamble stripping, connected components, and Gate-0."""

from __future__ import annotations

import hashlib

import pytest

from toposhear import contracts, gates, partitions


def _valid_manifest() -> dict[str, object]:
    d = "a" * 64
    return {
        "schema_version": gates.GATE_SCHEMA_VERSION,
        "dataset_revision": "rev-1",
        "dataset_digest": d,
        "source_rights_decision": gates.REMOTE_PROCESSING_AUTHORIZATION,
        "source_rights_digest": d,
        "split_policy_digest": d,
        "normalization_id": "norm-v1",
        "window_policy_id": "win-480",
        "canonical_algorithm": contracts.CANONICAL_JSON_ALGORITHM,
    }


def _valid_records() -> list[dict[str, object]]:
    return [
        {
            "record_id": "r0",
            "label": 0,
            "source_stratum": "raid_wiki",
            "component_id": "cmp_000",
            "split": "dev_fit",
            "normalization_id": "norm-v1",
            "window_policy_id": "win-480",
            "content_digest": "0" * 64,
        },
        {
            "record_id": "r1",
            "label": 1,
            "source_stratum": "raid_wiki",
            "component_id": "cmp_001",
            "split": "dev_fit",
            "normalization_id": "norm-v1",
            "window_policy_id": "win-480",
            "content_digest": "1" * 64,
        },
        {
            "record_id": "r2",
            "label": 0,
            "source_stratum": "raid_wiki",
            "component_id": "cmp_002",
            "split": "eval",
            "normalization_id": "norm-v1",
            "window_policy_id": "win-480",
            "content_digest": "2" * 64,
        },
        {
            "record_id": "r3",
            "label": 1,
            "source_stratum": "raid_wiki",
            "component_id": "cmp_003",
            "split": "eval",
            "normalization_id": "norm-v1",
            "window_policy_id": "win-480",
            "content_digest": "3" * 64,
        },
    ]


def test_normalize_text_nfc_quotes_dashes_and_whitespace() -> None:
    decomposed = "Cafe\u0301 \u201chello\u201d \u2014 it\u2019s\u00a0ok\u200b\u2026\r\n\r\n\r\nNext   line\t!"
    cleaned = partitions.normalize_text(decomposed)
    assert cleaned == 'Caf\u00e9 "hello" - it\'s ok...\n\nNext line !'
    with pytest.raises(TypeError):
        partitions.normalize_text(123)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "raw,expected_body,min_strips",
    [
        ("Sure, here is the essay: The rapid shift in climate.", "The rapid shift in climate.", 1),
        ("Certainly! Here's a revised version:\nThis paper studies...", "This paper studies...", 1),
        ("Of course, here are the notes: Alpha beta gamma.", "Alpha beta gamma.", 1),
        ("Here\u2019s the requested abstract: Persistent homology measures...", "Persistent homology measures...", 1),
        ("Title: A Study of Syntax\nBody text.", "A Study of Syntax\nBody text.", 1),
        ("Abstract: We propose a method.", "We propose a method.", 1),
        ("Response: The answer is clear.", "The answer is clear.", 1),
        (
            "Sure! Certainly, here is your draft:\nAbstract: In this work we show...",
            "In this work we show...",
            2,
        ),
        ("SURE, HERE IS THE TEXT:\nTitle: Hello World", "Hello World", 2),
    ],
)
def test_strip_detectrl_preamble_widened_iterative_patterns(
    raw: str, expected_body: str, min_strips: int
) -> None:
    cleaned, stripped, count = partitions.strip_detectrl_preamble(raw)
    assert cleaned == expected_body
    assert stripped is True
    assert count >= min_strips


def test_strip_detectrl_preamble_leaves_clean_prose_untouched() -> None:
    prose = "The historical archive records five distinct studies across two semesters."
    cleaned, stripped, count = partitions.strip_detectrl_preamble(prose)
    assert cleaned == prose
    assert stripped is False
    assert count == 0


def test_r3b_post_strip_head_and_residual_courtesy_detector() -> None:
    tricky = "Sure, I can help with that! Here is the revised essay: The economy grew."
    post, stripped, _ = partitions.strip_detectrl_preamble(tricky)
    assert stripped is True
    assert post.startswith("I can help with that!")
    assert partitions.detect_residual_courtesy(tricky) is True
    assert partitions.detect_residual_courtesy(post) is True
    assert partitions.detect_residual_courtesy("I'd be happy to write that essay for you.") is True
    assert partitions.detect_residual_courtesy("As an AI language model, I cannot verify.") is True
    assert partitions.detect_residual_courtesy("Great question! Here is the summary: Data.") is True
    assert (
        partitions.detect_residual_courtesy(
            "Empirical studies of essay coherence evaluate discourse markers across grades."
        )
        is False
    )

    head = partitions.inspect_post_strip_head("   Line one\n\tline two   " + "x" * 200, n_chars=40)
    assert len(head) == 40
    assert "\n" not in head and "\t" not in head
    assert head.startswith("Line one line two ")


def test_union_find_and_canonical_component_id_order_invariance() -> None:
    uf = partitions.UnionFind(["a", "b", "c", "d"])
    uf.union("a", "b")
    uf.union("b", "c")
    assert uf.find("a") == uf.find("c")
    assert uf.find("a") != uf.find("d")

    cid1 = partitions.canonical_component_id(["doc_b", "doc_a", "doc_c"])
    cid2 = partitions.canonical_component_id(["doc_c", "doc_a", "doc_b"])
    assert cid1 == cid2
    assert cid1.startswith("cmp_") and len(cid1) == 68

    with pytest.raises(ValueError):
        partitions.canonical_component_id([])
    with pytest.raises(ValueError):
        partitions.canonical_component_id(["dup", "dup"])


def test_build_connected_components_exact_ids_and_minhash_neardup() -> None:
    base_text = (
        "the quick brown fox jumps smoothly over the lazy sleeping dog in the bright "
        "morning sunlight across the quiet meadow near the old wooden bridge"
    )
    near_dup = base_text.replace("wooden bridge", "stone bridge")
    unrelated = (
        "quantum entanglement experiments demonstrate nonlocal correlations between "
        "spatially separated photons measured through cryogenic superconducting detectors"
    )
    recs = [
        {"record_id": "d1", "text": base_text, "source_id": "src_1"},
        {"record_id": "d2", "text": unrelated, "source_id": "src_1"},  # shares source_id
        {"record_id": "d3", "text": near_dup, "prompt_id": "p_99"},  # near-dup of d1
        {"record_id": "d4", "text": "short alpha text", "prompt_id": "p_99"},  # shares prompt_id with d3
        {"record_id": "d5", "text": unrelated, "source_id": "src_other"},  # exact sha256 match with d2
        {
            "record_id": "d6",
            "text": "completely distinct botanical taxonomy specimen catalogued in autumn",
            "source_id": "src_isolated",
        },
    ]
    comps = partitions.build_connected_components(recs, minhash_threshold=0.80)
    # d1-d2 (source_id), d1-d3 (minhash near-dup), d3-d4 (prompt_id), d2-d5 (exact text) -> 1 component!
    assert len({comps["d1"], comps["d2"], comps["d3"], comps["d4"], comps["d5"]}) == 1
    assert comps["d6"] != comps["d1"]

    # Row-order invariance.
    comps_rev = partitions.build_connected_components(list(reversed(recs)), minhash_threshold=0.80)
    assert comps == comps_rev


def test_sample_observer_cloud_balanced_and_adjacent_borrowing() -> None:
    # Balanced: 8 words per quartile -> exact 4 per quartile, imbalance == 0.0.
    pos_balanced = [i * 3 for i in range(32)]
    obs, imb = partitions.sample_observer_cloud(
        pos_balanced, n_words=96, doc_id="doc_bal", pos_tag="C", n_obs=16
    )
    assert len(obs) == 16
    assert obs == sorted(obs)
    assert len(set(obs)) == 16
    assert imb == pytest.approx(0.0)

    # Order-invariant determinism.
    obs_perm, imb_perm = partitions.sample_observer_cloud(
        list(reversed(pos_balanced)), n_words=96, doc_id="doc_bal", pos_tag="C", n_obs=16
    )
    assert obs_perm == obs
    assert imb_perm == imb

    # Starved Q0 (only 1 word in Q0, plenty in Q1/Q2/Q3): borrows from Q1 (nearest neighbor!).
    pos_skewed = [2] + list(range(25, 45)) + list(range(50, 62)) + list(range(75, 87))
    obs_sk, imb_sk = partitions.sample_observer_cloud(
        pos_skewed, n_words=100, doc_id="doc_skew", pos_tag="F", n_obs=16
    )
    assert len(obs_sk) == 16
    q_counts = [sum(1 for w in obs_sk if min(3, (4 * w) // 100) == q) for q in range(4)]
    assert q_counts == [1, 7, 4, 4]
    expected_imb = (abs(1 - 4) + abs(7 - 4) + 0 + 0) / 32.0
    assert imb_sk == pytest.approx(expected_imb)


def test_study4_contiguous_partitions_and_matched_random_masks() -> None:
    parts = partitions.contiguous_partitions(range(10), n_partitions=4)
    assert [len(p) for p in parts] == [3, 3, 2, 2]

    m1 = partitions.matched_random_masks(
        range(20), 4, document_key="d0", partition_index=0, repeats=4, special_positions=[0, 19]
    )
    m2 = partitions.matched_random_masks(
        range(20), 4, document_key="d0", partition_index=0, repeats=4, special_positions=[0, 19]
    )
    assert m1 == m2
    assert len(m1) == 4
    for mask in m1:
        assert len(mask) == 4
        assert 0 not in mask and 19 not in mask


def test_gate0_clean_pass_and_order_invariance() -> None:
    recs = _valid_records()
    manifest = _valid_manifest()
    rep1 = gates.evaluate_gate(recs, manifest, {"word_count": 0.62, "ttr": 0.71})
    rep2 = gates.evaluate_gate(list(reversed(recs)), manifest, {"ttr": 0.71, "word_count": 0.62})
    assert rep1.passed is True
    assert rep1.hard_stop is False
    assert rep1.has_alarm is False
    assert rep1.digest == rep2.digest
    assert rep1.records_digest == rep2.records_digest


def test_gate0_alarm_vs_hard_stop_shallow_auroc() -> None:
    rep_alarm = gates.evaluate_gate(_valid_records(), _valid_manifest(), {"word_count": 0.85})
    assert rep_alarm.passed is True
    assert rep_alarm.has_alarm is True
    assert gates.REASON_SHALLOW_AUROC_ALARM in rep_alarm.reason_codes

    rep_stop = gates.evaluate_gate(_valid_records(), _valid_manifest(), {"word_count": 0.995})
    assert rep_stop.passed is False
    assert rep_stop.hard_stop is True
    assert gates.REASON_SHALLOW_AUROC_HARD_STOP in rep_stop.reason_codes


@pytest.mark.parametrize(
    "mutation,expected_code",
    [
        ("duplicate_id", gates.REASON_DUPLICATE_RECORD_ID),
        ("single_label", gates.REASON_MISSING_LABEL_CLASS),
        ("source_determinism", gates.REASON_SOURCE_LABEL_DETERMINISM),
        ("norm_asymmetry", gates.REASON_NORMALIZATION_ASYMMETRY),
        ("component_leak", gates.REASON_COMPONENT_SPLIT_LEAKAGE),
        ("digest_bridge", gates.REASON_CONTENT_DIGEST_BRIDGE),
        ("invalid_record", gates.REASON_INVALID_RECORD),
    ],
)
def test_gate0_fail_closed_violation_codes(mutation: str, expected_code: str) -> None:
    recs = _valid_records()
    if mutation == "duplicate_id":
        recs[1]["record_id"] = recs[0]["record_id"]
    elif mutation == "single_label":
        for r in recs:
            r["label"] = 0
    elif mutation == "source_determinism":
        recs[0]["source_stratum"] = "human_only"
        recs[2]["source_stratum"] = "human_only"
    elif mutation == "norm_asymmetry":
        recs[1]["normalization_id"] = "norm-v2"
        recs[3]["normalization_id"] = "norm-v2"
    elif mutation == "component_leak":
        recs[2]["component_id"] = recs[0]["component_id"]
    elif mutation == "digest_bridge":
        recs[2]["content_digest"] = recs[0]["content_digest"]
    elif mutation == "invalid_record":
        recs[0]["label"] = True  # bool rejected as non-int label

    report = gates.evaluate_gate(recs, _valid_manifest(), {"word_count": 0.55})
    assert report.passed is False
    assert expected_code in report.reason_codes


def test_check_pilot_disjointness_enforces_stage0_boundary() -> None:
    ok = gates.check_pilot_disjointness(
        ["cmp_p1", "cmp_p2"], ["cmp_c1", "cmp_c2"], ["cmp_e1", "cmp_e2"]
    )
    assert ok.passed is True
    assert ok.pilot_calib_overlap_count == 0
    assert ok.pilot_eval_overlap_count == 0

    leak_calib = gates.check_pilot_disjointness(
        ["cmp_p1", "cmp_c1"], ["cmp_c1", "cmp_c2"], ["cmp_e1"]
    )
    assert leak_calib.passed is False
    assert leak_calib.pilot_calib_overlap_count == 1
    assert gates.REASON_PILOT_COMPONENT_LEAKAGE in leak_calib.reason_codes

    leak_eval = gates.check_pilot_disjointness(
        ["cmp_p1", "cmp_e1"], ["cmp_c1"], ["cmp_e1", "cmp_e2"]
    )
    assert leak_eval.passed is False
    assert leak_eval.pilot_eval_overlap_count == 1
    assert gates.REASON_PILOT_COMPONENT_LEAKAGE in leak_eval.reason_codes

    leak_calib_eval = gates.check_pilot_disjointness(
        ["cmp_p1"], ["cmp_shared"], ["cmp_shared"]
    )
    assert leak_calib_eval.passed is False
    assert gates.REASON_COMPONENT_SPLIT_LEAKAGE in leak_calib_eval.reason_codes


def test_check_attrition_gates_thresholds_and_bounds() -> None:
    assert gates.check_attrition_gates(0.70, 0.10).passed is True
    assert gates.check_attrition_gates(0.84, -0.05).passed is True

    low_cefr = gates.check_attrition_gates(0.699, 0.05)
    assert low_cefr.passed is False
    assert gates.REASON_CEFR_A_RETENTION_LOW in low_cefr.reason_codes

    high_gap = gates.check_attrition_gates(0.80, 0.105)
    assert high_gap.passed is False
    assert gates.REASON_ARTICLE_DELETION_ATTRITION_GAP in high_gap.reason_codes

    neg_gap = gates.check_attrition_gates(0.80, -0.15)
    assert neg_gap.passed is False
    assert gates.REASON_ARTICLE_DELETION_ATTRITION_GAP in neg_gap.reason_codes

    bad = gates.check_attrition_gates(float("nan"), 0.02)
    assert bad.passed is False
    assert gates.REASON_ATTRITION_METRIC_INVALID in bad.reason_codes


def test_gate0_invalid_manifest_window_asymmetry_and_hostile_iterable() -> None:
    bad_manifest = _valid_manifest()
    bad_manifest["source_rights_decision"] = "unauthorized"
    rep_m = gates.evaluate_gate(_valid_records(), bad_manifest, {"word_count": 0.6})
    assert rep_m.passed is False
    assert gates.REASON_INVALID_MANIFEST in rep_m.reason_codes

    recs = _valid_records()
    recs[1]["window_policy_id"] = "win-256"
    recs[3]["window_policy_id"] = "win-256"
    rep_w = gates.evaluate_gate(recs, _valid_manifest(), {"word_count": 0.6})
    assert rep_w.passed is False
    assert gates.REASON_WINDOW_POLICY_ASYMMETRY in rep_w.reason_codes
    assert gates.REASON_MANIFEST_MISMATCH in rep_w.reason_codes

    rep_bad_auroc = gates.evaluate_gate(_valid_records(), _valid_manifest(), {"word_count": 1.5})
    assert rep_bad_auroc.passed is False
    assert gates.REASON_SHALLOW_AUROC_INVALID in rep_bad_auroc.reason_codes

    def exploding_gen():
        yield _valid_records()[0]
        raise RuntimeError("boom")

    rep_hostile = gates.evaluate_gate(exploding_gen(), _valid_manifest(), {"word_count": 0.6})
    assert rep_hostile.passed is False
    assert gates.REASON_INVALID_RECORD in rep_hostile.reason_codes


def test_partitions_validation_edge_cases() -> None:
    with pytest.raises(ValueError):
        partitions.sample_observer_cloud([0, 1, 2], n_words=10, doc_id="d", pos_tag="C", n_obs=16)
    with pytest.raises(ValueError):
        partitions.sample_observer_cloud(list(range(20)), n_words=10, doc_id="d", pos_tag="C", n_obs=16)
    assert partitions.build_connected_components([]) == {}
    with pytest.raises(ValueError):
        partitions.build_connected_components([{"record_id": "dup"}, {"record_id": "dup"}])
