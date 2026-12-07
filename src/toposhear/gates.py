"""Fail-closed Gate-0 metadata, headroom, pilot-disjointness, and attrition gates.

Ported from Study 4's pure-Python ``gates.py`` and extended with Lab 10's
Stage-0 pilot disjointness invariant
(``comp(Stage0_pilot) ∩ (comp(calib) ∪ comp(final_eval)) = ∅``) and ESL /
``article_deletion`` attrition gates.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable
from dataclasses import dataclass
from itertools import islice
import math
import re
from typing import Any
import unicodedata

from .contracts import CANONICAL_JSON_ALGORITHM, canonical_json_sha256

GATE_SCHEMA_VERSION = 1

RECORD_FIELDS = frozenset(
    {
        "record_id",
        "label",
        "source_stratum",
        "component_id",
        "split",
        "normalization_id",
        "window_policy_id",
        "content_digest",
    }
)
MANIFEST_FIELDS = frozenset(
    {
        "schema_version",
        "dataset_revision",
        "dataset_digest",
        "source_rights_decision",
        "source_rights_digest",
        "split_policy_digest",
        "normalization_id",
        "window_policy_id",
        "canonical_algorithm",
    }
)
MAX_METADATA_TEXT_CHARS = 512
MAX_GATE_RECORDS = 250_000
MAX_SHALLOW_METRICS = 64
_SAFE_METRIC_NAME = re.compile(r"[a-z][a-z0-9_.-]{0,63}\Z")
_SHA256_DIGEST_FIELDS = frozenset(
    {"dataset_digest", "source_rights_digest", "split_policy_digest"}
)
_LOWERCASE_SHA256 = re.compile(r"[0-9a-f]{64}\Z")

AUROC_ALARM_THRESHOLD = 0.80
AUROC_HARD_STOP_THRESHOLD = 0.99
REMOTE_PROCESSING_AUTHORIZATION = "remote-processing-authorized"

MIN_CEFR_A_RETENTION = 0.70
MAX_CLEAN_VS_ARTDEL_GAP = 0.10

# Stable API reason codes.
REASON_INVALID_RECORD = "E_INVALID_RECORD"
REASON_DUPLICATE_RECORD_ID = "E_DUPLICATE_RECORD_ID"
REASON_MISSING_LABEL_CLASS = "E_MISSING_LABEL_CLASS"
REASON_SOURCE_LABEL_DETERMINISM = "E_SOURCE_LABEL_DETERMINISM"
REASON_NORMALIZATION_ASYMMETRY = "E_NORMALIZATION_ASYMMETRY"
REASON_WINDOW_POLICY_ASYMMETRY = "E_WINDOW_POLICY_ASYMMETRY"
REASON_MANIFEST_MISMATCH = "E_MANIFEST_MISMATCH"
REASON_INVALID_MANIFEST = "E_INVALID_MANIFEST"
REASON_COMPONENT_SPLIT_LEAKAGE = "E_COMPONENT_SPLIT_LEAKAGE"
REASON_CONTENT_DIGEST_BRIDGE = "E_CONTENT_DIGEST_BRIDGE"
REASON_SHALLOW_AUROC_INVALID = "E_SHALLOW_AUROC_INVALID"
REASON_SHALLOW_AUROC_ALARM = "E_SHALLOW_AUROC_ALARM"
REASON_SHALLOW_AUROC_HARD_STOP = "E_SHALLOW_AUROC_HARD_STOP"
REASON_PILOT_COMPONENT_LEAKAGE = "E_PILOT_COMPONENT_LEAKAGE"
REASON_CEFR_A_RETENTION_LOW = "E_CEFR_A_RETENTION_LOW"
REASON_ARTICLE_DELETION_ATTRITION_GAP = "E_ARTICLE_DELETION_ATTRITION_GAP"
REASON_ATTRITION_METRIC_INVALID = "E_ATTRITION_METRIC_INVALID"

# Compatibility aliases from Study 4.
REASON_RECORD_MALFORMED = REASON_INVALID_RECORD
REASON_DUPLICATE_RECORD_IDS = REASON_DUPLICATE_RECORD_ID
REASON_COMPONENT_LEAKAGE = REASON_COMPONENT_SPLIT_LEAKAGE
REASON_CONTENT_BRIDGE = REASON_CONTENT_DIGEST_BRIDGE
REASON_NORMALIZATION_MANIFEST_MISMATCH = REASON_MANIFEST_MISMATCH
REASON_WINDOW_MANIFEST_MISMATCH = REASON_MANIFEST_MISMATCH

_HARD_STOP = "hard_stop"
_ALARM = "alarm"
_PASS = "pass"

_FINDING_MESSAGES = {
    REASON_INVALID_RECORD: "one or more records do not satisfy the strict metadata schema",
    REASON_DUPLICATE_RECORD_ID: "record identifiers are not unique",
    REASON_MISSING_LABEL_CLASS: "both binary label classes are required",
    REASON_SOURCE_LABEL_DETERMINISM: "source strata deterministically identify labels or lack positive support for both labels",
    REASON_NORMALIZATION_ASYMMETRY: "normalization policy differs between label classes",
    REASON_WINDOW_POLICY_ASYMMETRY: "window policy differs between label classes",
    REASON_MANIFEST_MISMATCH: "record metadata does not match the bound manifest",
    REASON_INVALID_MANIFEST: "the required dataset manifest is missing or malformed",
    REASON_COMPONENT_SPLIT_LEAKAGE: "a component occurs in more than one split",
    REASON_CONTENT_DIGEST_BRIDGE: "a content digest bridges components or splits",
    REASON_SHALLOW_AUROC_INVALID: "one or more Tier-B AUROC values are invalid",
    REASON_SHALLOW_AUROC_ALARM: "a Tier-B shallow AUROC reached the alarm threshold",
    REASON_SHALLOW_AUROC_HARD_STOP: "a Tier-B shallow AUROC reached the hard-stop threshold",
    REASON_PILOT_COMPONENT_LEAKAGE: "Stage-0 pilot components intersect calib or final_eval components",
    REASON_CEFR_A_RETENTION_LOW: "CEFR A retention fell below the pre-registered 0.70 floor",
    REASON_ARTICLE_DELETION_ATTRITION_GAP: "clean-vs-article_deletion retention gap exceeded 10 percentage points",
    REASON_ATTRITION_METRIC_INVALID: "one or more attrition metrics are non-finite or out of valid bounds",
}


@dataclass(frozen=True, slots=True, order=True)
class GateFinding:
    """One immutable machine-readable gate finding."""

    code: str
    message: str
    severity: str = _HARD_STOP
    count: int = 1

    def __post_init__(self) -> None:
        if type(self.code) is not str or not self.code:
            raise ValueError("finding code must be a non-empty string")
        if type(self.message) is not str or not self.message:
            raise ValueError("finding message must be a non-empty string")
        if self.severity not in {_HARD_STOP, _ALARM}:
            raise ValueError("finding severity must be hard_stop or alarm")
        if type(self.count) is not int or self.count <= 0:
            raise ValueError("finding count must be a positive integer")


@dataclass(frozen=True, slots=True, order=True)
class ShallowAuroc:
    """One validated shallow control result in deterministic output order."""

    name: str
    value: float
    status: str

    def __post_init__(self) -> None:
        if type(self.name) is not str or _SAFE_METRIC_NAME.fullmatch(self.name) is None:
            raise ValueError("AUROC name must be a non-empty string")
        if type(self.value) is not float or not math.isfinite(self.value):
            raise ValueError("AUROC value must be finite")
        if not 0.0 <= self.value <= 1.0:
            raise ValueError("AUROC value must be in [0, 1]")
        if self.status not in {_PASS, _ALARM, _HARD_STOP}:
            raise ValueError("unknown AUROC status")


@dataclass(frozen=True, slots=True)
class GateReport:
    """Immutable, content-free result of :func:`evaluate_gate`."""

    schema_version: int
    passed: bool
    hard_stop: bool
    findings: tuple[GateFinding, ...]
    shallow_aurocs: tuple[ShallowAuroc, ...]
    record_count: int
    component_count: int
    split_count: int
    records_digest: str
    manifest_digest: str
    digest: str

    def __post_init__(self) -> None:
        if type(self.schema_version) is not int or self.schema_version <= 0:
            raise ValueError("report schema_version must be a positive integer")
        if type(self.passed) is not bool or type(self.hard_stop) is not bool:
            raise TypeError("passed and hard_stop must be booleans")
        if self.hard_stop != (not self.passed):
            raise ValueError("hard_stop must be the inverse of passed")
        if type(self.findings) is not tuple or type(self.shallow_aurocs) is not tuple:
            raise TypeError("findings and shallow_aurocs must be tuples")
        if any(not isinstance(item, GateFinding) for item in self.findings):
            raise TypeError("findings must contain GateFinding values")
        if any(not isinstance(item, ShallowAuroc) for item in self.shallow_aurocs):
            raise TypeError("shallow_aurocs must contain ShallowAuroc values")
        for name, value in (
            ("record_count", self.record_count),
            ("component_count", self.component_count),
            ("split_count", self.split_count),
        ):
            if type(value) is not int or value < 0:
                raise ValueError(f"{name} must be a non-negative integer")
        for name, value in (
            ("records_digest", self.records_digest),
            ("manifest_digest", self.manifest_digest),
            ("digest", self.digest),
        ):
            if type(value) is not str:
                raise TypeError(f"{name} must be a string")

    @property
    def reason_codes(self) -> tuple[str, ...]:
        return tuple(dict.fromkeys(finding.code for finding in self.findings))

    @property
    def failed(self) -> bool:
        return not self.passed

    @property
    def has_alarm(self) -> bool:
        return any(finding.severity == _ALARM for finding in self.findings)

    def as_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "passed": self.passed,
            "hard_stop": self.hard_stop,
            "findings": [
                {
                    "code": finding.code,
                    "message": finding.message,
                    "severity": finding.severity,
                    "count": finding.count,
                }
                for finding in self.findings
            ],
            "shallow_aurocs": [
                {
                    "name": metric.name,
                    "value": metric.value,
                    "status": metric.status,
                }
                for metric in self.shallow_aurocs
            ],
            "record_count": self.record_count,
            "component_count": self.component_count,
            "split_count": self.split_count,
            "records_digest": self.records_digest,
            "manifest_digest": self.manifest_digest,
            "digest": self.digest,
        }

    to_dict = as_dict


@dataclass(frozen=True, slots=True)
class PilotDisjointnessReport:
    """Result of :func:`check_pilot_disjointness`."""

    passed: bool
    pilot_count: int
    calib_count: int
    eval_count: int
    pilot_calib_overlap_count: int
    pilot_eval_overlap_count: int
    calib_eval_overlap_count: int
    findings: tuple[GateFinding, ...]

    @property
    def reason_codes(self) -> tuple[str, ...]:
        return tuple(dict.fromkeys(finding.code for finding in self.findings))

    def as_dict(self) -> dict[str, Any]:
        return {
            "passed": self.passed,
            "pilot_count": self.pilot_count,
            "calib_count": self.calib_count,
            "eval_count": self.eval_count,
            "pilot_calib_overlap_count": self.pilot_calib_overlap_count,
            "pilot_eval_overlap_count": self.pilot_eval_overlap_count,
            "calib_eval_overlap_count": self.calib_eval_overlap_count,
            "findings": [
                {
                    "code": f.code,
                    "message": f.message,
                    "severity": f.severity,
                    "count": f.count,
                }
                for f in self.findings
            ],
        }


@dataclass(frozen=True, slots=True)
class AttritionGateReport:
    """Result of :func:`check_attrition_gates`."""

    passed: bool
    cefr_a_retention: float | None
    clean_vs_artdel_gap: float | None
    min_cefr_a_retention: float
    max_clean_vs_artdel_gap: float
    findings: tuple[GateFinding, ...]

    @property
    def reason_codes(self) -> tuple[str, ...]:
        return tuple(dict.fromkeys(finding.code for finding in self.findings))

    def as_dict(self) -> dict[str, Any]:
        return {
            "passed": self.passed,
            "cefr_a_retention": self.cefr_a_retention,
            "clean_vs_artdel_gap": self.clean_vs_artdel_gap,
            "min_cefr_a_retention": self.min_cefr_a_retention,
            "max_clean_vs_artdel_gap": self.max_clean_vs_artdel_gap,
            "findings": [
                {
                    "code": f.code,
                    "message": f.message,
                    "severity": f.severity,
                    "count": f.count,
                }
                for f in self.findings
            ],
        }


def _finding(
    code: str, *, severity: str = _HARD_STOP, count: int = 1
) -> GateFinding:
    return GateFinding(code, _FINDING_MESSAGES[code], severity, count)


def _safe_metadata_text(value: Any) -> bool:
    if type(value) is not str or not value.strip() or len(value) > MAX_METADATA_TEXT_CHARS:
        return False
    try:
        value.encode("utf-8")
    except UnicodeEncodeError:
        return False
    return not any(unicodedata.category(ch).startswith("C") for ch in value)


def _materialize_records(records: Any) -> tuple[tuple[dict[str, Any], ...], int, int]:
    try:
        iterator = iter(records)
        materialized = tuple(islice(iterator, MAX_GATE_RECORDS + 1))
    except Exception:
        return (), 1, 0
    if not materialized or len(materialized) > MAX_GATE_RECORDS:
        return (), 1, 0

    valid: list[dict[str, Any]] = []
    invalid_count = 0
    record_ids: list[str] = []
    for row in materialized:
        if type(row) is not dict:
            invalid_count += 1
            continue
        try:
            if set(row.keys()) != RECORD_FIELDS:
                invalid_count += 1
                continue
        except Exception:
            invalid_count += 1
            continue

        malformed = False
        normalized: dict[str, Any] = {}
        for field in RECORD_FIELDS:
            value = row[field]
            if field == "label":
                if type(value) is not int or value not in {0, 1}:
                    malformed = True
                else:
                    normalized[field] = value
                continue
            if type(value) is not str or not value.strip() or "\x00" in value:
                malformed = True
            elif not _safe_metadata_text(value):
                malformed = True
            else:
                normalized[field] = value
        if malformed:
            invalid_count += 1
            continue
        valid.append(normalized)
        record_ids.append(normalized["record_id"])

    duplicate_count = len(record_ids) - len(set(record_ids))
    return tuple(valid), invalid_count, duplicate_count


def _normalize_manifest(manifest: Any) -> tuple[dict[str, Any] | None, bool]:
    if type(manifest) is not dict or set(manifest) != MANIFEST_FIELDS:
        return None, True
    if type(manifest["schema_version"]) is not int or manifest["schema_version"] != GATE_SCHEMA_VERSION:
        return None, True
    for field in MANIFEST_FIELDS - {"schema_version"}:
        value = manifest[field]
        if not _safe_metadata_text(value):
            return None, True
        if field in _SHA256_DIGEST_FIELDS and _LOWERCASE_SHA256.fullmatch(value) is None:
            return None, True
    if manifest["source_rights_decision"] != REMOTE_PROCESSING_AUTHORIZATION:
        return None, True
    if manifest["canonical_algorithm"] != CANONICAL_JSON_ALGORITHM:
        return None, True
    return dict(manifest), False


def _records_digest(rows: tuple[dict[str, Any], ...]) -> str:
    ordered = sorted(
        rows,
        key=lambda row: tuple(row[field] for field in sorted(RECORD_FIELDS)),
    )
    return canonical_json_sha256(ordered)


def _manifest_digest(manifest: dict[str, Any]) -> str:
    return canonical_json_sha256({key: manifest[key] for key in sorted(manifest)})


def _metric_status(value: float) -> str:
    if value >= AUROC_HARD_STOP_THRESHOLD:
        return _HARD_STOP
    if value >= AUROC_ALARM_THRESHOLD:
        return _ALARM
    return _PASS


def _validate_shallow_aurocs(
    shallow_aurocs: Any,
) -> tuple[tuple[ShallowAuroc, ...], tuple[GateFinding, ...]]:
    if type(shallow_aurocs) is not dict or not shallow_aurocs:
        return (), (_finding(REASON_SHALLOW_AUROC_INVALID),)
    if len(shallow_aurocs) > MAX_SHALLOW_METRICS:
        return (), (_finding(REASON_SHALLOW_AUROC_INVALID),)

    metrics: list[ShallowAuroc] = []
    invalid_count = 0
    try:
        items = tuple(shallow_aurocs.items())
    except Exception:
        return (), (_finding(REASON_SHALLOW_AUROC_INVALID),)
    for name, value in items:
        if type(name) is not str or _SAFE_METRIC_NAME.fullmatch(name) is None:
            invalid_count += 1
            continue
        if type(value) not in {int, float} or isinstance(value, bool):
            invalid_count += 1
            continue
        try:
            numeric = float(value)
        except (OverflowError, TypeError, ValueError):
            invalid_count += 1
            continue
        if not math.isfinite(numeric) or not 0.0 <= numeric <= 1.0:
            invalid_count += 1
            continue
        metrics.append(ShallowAuroc(name, numeric, _metric_status(numeric)))

    findings: list[GateFinding] = []
    if invalid_count:
        findings.append(_finding(REASON_SHALLOW_AUROC_INVALID, count=invalid_count))
    if any(metric.status == _HARD_STOP for metric in metrics):
        findings.append(
            _finding(
                REASON_SHALLOW_AUROC_HARD_STOP,
                count=sum(metric.status == _HARD_STOP for metric in metrics),
            )
        )
    elif any(metric.status == _ALARM for metric in metrics):
        findings.append(
            _finding(
                REASON_SHALLOW_AUROC_ALARM,
                severity=_ALARM,
                count=sum(metric.status == _ALARM for metric in metrics),
            )
        )
    return tuple(sorted(metrics)), tuple(findings)


def _build_report(
    findings: Iterable[GateFinding],
    shallow: tuple[ShallowAuroc, ...],
    rows: tuple[dict[str, Any], ...],
    manifest: dict[str, Any] | None,
) -> GateReport:
    deduped: dict[tuple[str, str, str], int] = defaultdict(int)
    for finding in findings:
        deduped[(finding.code, finding.message, finding.severity)] += finding.count
    ordered_findings = tuple(
        GateFinding(code, message, severity, count)
        for (code, message, severity), count in sorted(deduped.items())
    )
    hard_stop = any(finding.severity == _HARD_STOP for finding in ordered_findings)
    components = {row["component_id"] for row in rows}
    splits = {row["split"] for row in rows}
    normalized_manifest_digest = _manifest_digest(manifest) if manifest is not None else ""
    payload = {
        "schema_version": GATE_SCHEMA_VERSION,
        "passed": not hard_stop,
        "hard_stop": hard_stop,
        "findings": [
            {
                "code": finding.code,
                "message": finding.message,
                "severity": finding.severity,
                "count": finding.count,
            }
            for finding in ordered_findings
        ],
        "shallow_aurocs": [
            {"name": metric.name, "value": metric.value, "status": metric.status}
            for metric in shallow
        ],
        "record_count": len(rows),
        "component_count": len(components),
        "split_count": len(splits),
        "records_digest": _records_digest(rows),
        "manifest_digest": normalized_manifest_digest,
    }
    report_digest = canonical_json_sha256(payload)
    return GateReport(
        schema_version=GATE_SCHEMA_VERSION,
        passed=not hard_stop,
        hard_stop=hard_stop,
        findings=ordered_findings,
        shallow_aurocs=shallow,
        record_count=len(rows),
        component_count=len(components),
        split_count=len(splits),
        records_digest=payload["records_digest"],
        manifest_digest=normalized_manifest_digest,
        digest=report_digest,
    )


def _evaluate_gate_impl(records: Any, manifest: Any, shallow_aurocs: Any) -> GateReport:
    rows, invalid_count, duplicate_count = _materialize_records(records)
    findings: list[GateFinding] = []
    if invalid_count:
        findings.append(_finding(REASON_INVALID_RECORD, count=invalid_count))
    if duplicate_count:
        findings.append(_finding(REASON_DUPLICATE_RECORD_ID, count=duplicate_count))

    normalized_manifest, manifest_invalid = _normalize_manifest(manifest)
    if manifest_invalid:
        findings.append(_finding(REASON_INVALID_MANIFEST))

    if rows:
        labels = {row["label"] for row in rows}
        if labels != {0, 1}:
            findings.append(_finding(REASON_MISSING_LABEL_CLASS))

        if labels == {0, 1}:
            source_labels: dict[str, set[int]] = defaultdict(set)
            policy_values: dict[str, dict[int, set[str]]] = {
                "normalization_id": {0: set(), 1: set()},
                "window_policy_id": {0: set(), 1: set()},
            }
            component_splits: dict[str, set[str]] = defaultdict(set)
            digest_components: dict[str, set[str]] = defaultdict(set)
            digest_splits: dict[str, set[str]] = defaultdict(set)
            for row in rows:
                source_labels[row["source_stratum"]].add(row["label"])
                for field in policy_values:
                    policy_values[field][row["label"]].add(row[field])
                component_splits[row["component_id"]].add(row["split"])
                digest_components[row["content_digest"]].add(row["component_id"])
                digest_splits[row["content_digest"]].add(row["split"])

            if source_labels and any(values != {0, 1} for values in source_labels.values()):
                findings.append(_finding(REASON_SOURCE_LABEL_DETERMINISM))
            if policy_values["normalization_id"][0] != policy_values["normalization_id"][1]:
                findings.append(_finding(REASON_NORMALIZATION_ASYMMETRY))
            if policy_values["window_policy_id"][0] != policy_values["window_policy_id"][1]:
                findings.append(_finding(REASON_WINDOW_POLICY_ASYMMETRY))
            if any(len(splits) > 1 for splits in component_splits.values()):
                findings.append(_finding(REASON_COMPONENT_SPLIT_LEAKAGE))
            if any(
                len(digest_components[digest]) > 1 or len(digest_splits[digest]) > 1
                for digest in digest_components
            ):
                findings.append(_finding(REASON_CONTENT_DIGEST_BRIDGE))

            if normalized_manifest is not None:
                for field in ("normalization_id", "window_policy_id"):
                    if any(row[field] != normalized_manifest[field] for row in rows):
                        findings.append(_finding(REASON_MANIFEST_MISMATCH))
                        break

    shallow, shallow_findings = _validate_shallow_aurocs(shallow_aurocs)
    findings.extend(shallow_findings)
    return _build_report(findings, shallow, rows, normalized_manifest)


def evaluate_gate(records: Any, manifest: Any, shallow_aurocs: Any) -> GateReport:
    """Evaluate Gate-0 metadata validity and shallow headroom gates fail-closed."""

    try:
        return _evaluate_gate_impl(records, manifest, shallow_aurocs)
    except Exception:
        return _build_report((_finding(REASON_INVALID_RECORD),), (), (), None)


def _materialize_component_set(values: Any) -> tuple[set[str], int]:
    if isinstance(values, (str, bytes)):
        return set(), 1
    try:
        materialized = tuple(islice(iter(values), MAX_GATE_RECORDS + 1))
    except Exception:
        return set(), 1
    if len(materialized) > MAX_GATE_RECORDS:
        return set(), 1
    result: set[str] = set()
    invalid = 0
    for item in materialized:
        if not _safe_metadata_text(item):
            invalid += 1
        else:
            result.add(item)
    return result, invalid


def check_pilot_disjointness(
    pilot_comps: Iterable[str],
    calib_comps: Iterable[str],
    eval_comps: Iterable[str],
) -> PilotDisjointnessReport:
    """Enforce ``comp(Stage0_pilot) ∩ (comp(calib) ∪ comp(final_eval)) = ∅``."""

    pilot_set, inv_p = _materialize_component_set(pilot_comps)
    calib_set, inv_c = _materialize_component_set(calib_comps)
    eval_set, inv_e = _materialize_component_set(eval_comps)

    findings: list[GateFinding] = []
    invalid_total = inv_p + inv_c + inv_e
    if invalid_total:
        findings.append(_finding(REASON_INVALID_RECORD, count=invalid_total))

    pilot_calib_overlap = pilot_set & calib_set
    pilot_eval_overlap = pilot_set & eval_set
    calib_eval_overlap = calib_set & eval_set

    pilot_leak_count = len(pilot_calib_overlap | pilot_eval_overlap)
    if pilot_leak_count > 0:
        findings.append(
            _finding(REASON_PILOT_COMPONENT_LEAKAGE, count=pilot_leak_count)
        )
    if calib_eval_overlap:
        findings.append(
            _finding(REASON_COMPONENT_SPLIT_LEAKAGE, count=len(calib_eval_overlap))
        )

    ordered = tuple(sorted(findings))
    return PilotDisjointnessReport(
        passed=not ordered,
        pilot_count=len(pilot_set),
        calib_count=len(calib_set),
        eval_count=len(eval_set),
        pilot_calib_overlap_count=len(pilot_calib_overlap),
        pilot_eval_overlap_count=len(pilot_eval_overlap),
        calib_eval_overlap_count=len(calib_eval_overlap),
        findings=ordered,
    )


def check_attrition_gates(
    cefr_a_retention: float,
    clean_vs_artdel_gap: float,
    *,
    min_cefr_a_retention: float = MIN_CEFR_A_RETENTION,
    max_clean_vs_artdel_gap: float = MAX_CLEAN_VS_ARTDEL_GAP,
) -> AttritionGateReport:
    """Enforce Stage-0 attrition gates (CEFR A >= 0.70, clean-vs-artdel <= 0.10)."""

    findings: list[GateFinding] = []

    valid_cefr: float | None = None
    if (
        isinstance(cefr_a_retention, bool)
        or not isinstance(cefr_a_retention, (int, float))
        or not math.isfinite(float(cefr_a_retention))
        or not (0.0 <= float(cefr_a_retention) <= 1.0)
    ):
        findings.append(_finding(REASON_ATTRITION_METRIC_INVALID))
    else:
        valid_cefr = float(cefr_a_retention)
        if valid_cefr < min_cefr_a_retention:
            findings.append(_finding(REASON_CEFR_A_RETENTION_LOW))

    valid_gap: float | None = None
    if (
        isinstance(clean_vs_artdel_gap, bool)
        or not isinstance(clean_vs_artdel_gap, (int, float))
        or not math.isfinite(float(clean_vs_artdel_gap))
        or not (-1.0 <= float(clean_vs_artdel_gap) <= 1.0)
    ):
        findings.append(_finding(REASON_ATTRITION_METRIC_INVALID))
    else:
        valid_gap = float(clean_vs_artdel_gap)
        if abs(valid_gap) > max_clean_vs_artdel_gap:
            findings.append(_finding(REASON_ARTICLE_DELETION_ATTRITION_GAP))

    deduped: dict[tuple[str, str, str], int] = defaultdict(int)
    for item in findings:
        deduped[(item.code, item.message, item.severity)] += item.count
    ordered = tuple(
        GateFinding(code, msg, sev, count)
        for (code, msg, sev), count in sorted(deduped.items())
    )
    return AttritionGateReport(
        passed=not ordered,
        cefr_a_retention=valid_cefr,
        clean_vs_artdel_gap=valid_gap,
        min_cefr_a_retention=min_cefr_a_retention,
        max_clean_vs_artdel_gap=max_clean_vs_artdel_gap,
        findings=ordered,
    )


__all__ = [
    "AUROC_ALARM_THRESHOLD",
    "AUROC_HARD_STOP_THRESHOLD",
    "AttritionGateReport",
    "CANONICAL_JSON_ALGORITHM",
    "GATE_SCHEMA_VERSION",
    "GateFinding",
    "GateReport",
    "MANIFEST_FIELDS",
    "MAX_CLEAN_VS_ARTDEL_GAP",
    "MAX_GATE_RECORDS",
    "MAX_METADATA_TEXT_CHARS",
    "MAX_SHALLOW_METRICS",
    "MIN_CEFR_A_RETENTION",
    "PilotDisjointnessReport",
    "REASON_ARTICLE_DELETION_ATTRITION_GAP",
    "REASON_ATTRITION_METRIC_INVALID",
    "REASON_CEFR_A_RETENTION_LOW",
    "REASON_COMPONENT_LEAKAGE",
    "REASON_COMPONENT_SPLIT_LEAKAGE",
    "REASON_CONTENT_BRIDGE",
    "REASON_CONTENT_DIGEST_BRIDGE",
    "REASON_DUPLICATE_RECORD_ID",
    "REASON_DUPLICATE_RECORD_IDS",
    "REASON_INVALID_MANIFEST",
    "REASON_INVALID_RECORD",
    "REASON_MANIFEST_MISMATCH",
    "REASON_MISSING_LABEL_CLASS",
    "REASON_NORMALIZATION_ASYMMETRY",
    "REASON_NORMALIZATION_MANIFEST_MISMATCH",
    "REASON_PILOT_COMPONENT_LEAKAGE",
    "REASON_RECORD_MALFORMED",
    "REASON_SHALLOW_AUROC_ALARM",
    "REASON_SHALLOW_AUROC_HARD_STOP",
    "REASON_SHALLOW_AUROC_INVALID",
    "REASON_SOURCE_LABEL_DETERMINISM",
    "REASON_WINDOW_MANIFEST_MISMATCH",
    "REASON_WINDOW_POLICY_ASYMMETRY",
    "RECORD_FIELDS",
    "REMOTE_PROCESSING_AUTHORIZATION",
    "ShallowAuroc",
    "check_attrition_gates",
    "check_pilot_disjointness",
    "evaluate_gate",
]
