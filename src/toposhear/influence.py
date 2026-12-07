"""Ported Study-4 CPI-E partition influence and Lab-10 POS-centroid CPI-E comparator.

Fixes Study 4's ``influence.py:652`` centering defect: whenever a fitted
:class:`FirstPrincipalAxis` is supplied, ``signed_projection`` is computed via
``axis.transform(residual)`` (centered by ``axis.mean``) rather than an
uncentered dot product, guaranteeing exact parity within ``<= 1e-12``.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
import hashlib
import math
from numbers import Real
from types import MappingProxyType
from typing import Any

import numpy as np

from .contracts import GLOBAL_SEED

EPSILON = 1e-12
NULL_MASK_REPEATS = 4
PARTITION_COUNT = 4
MAX_VECTOR_DIMENSION = 4096
MAX_PCA_ROWS = 10_000
MAX_PCA_ITERATIONS = 4096
_PCA_DEFAULT_MAX_ITER = 128

SUMMARY_FIELDS = (
    "residual_l2",
    "cosine_change",
    "raw_null_norm_ratio",
    "signed_projection",
)


def _is_real(value: Any) -> bool:
    return isinstance(value, Real) and not isinstance(value, bool)


def _materialize(
    value: Any, *, name: str, limit: int | None = None
) -> tuple[Any, ...]:
    if isinstance(value, (str, bytes, bytearray)):
        raise TypeError(f"{name} must be an iterable of numeric values")
    try:
        iterator = iter(value)
    except Exception as exc:
        raise TypeError(f"{name} must be an iterable") from exc
    if limit is None:
        try:
            return tuple(iterator)
        except Exception as exc:
            raise TypeError(f"{name} must be an iterable") from exc
    if type(limit) is not int or limit <= 0:
        raise ValueError("materialization limit must be a positive integer")
    materialized: list[Any] = []
    for _index in range(limit + 1):
        try:
            materialized.append(next(iterator))
        except StopIteration:
            return tuple(materialized)
        except Exception as exc:
            raise TypeError(f"{name} must be an iterable") from exc
        if len(materialized) > limit:
            raise ValueError(f"{name} exceeds maximum length {limit}")
    raise AssertionError("bounded materialization loop did not terminate")


def _validate_vector(
    value: Any, *, name: str, dimension: int | None = None, allow_empty: bool = False
) -> tuple[float, ...]:
    values = _materialize(value, name=name, limit=MAX_VECTOR_DIMENSION)
    if not values and not allow_empty:
        raise ValueError(f"{name} must not be empty")
    converted: list[float] = []
    for index, item in enumerate(values):
        if not _is_real(item):
            raise TypeError(f"{name}[{index}] must be a real number")
        try:
            numeric = float(item)
        except (OverflowError, TypeError, ValueError) as exc:
            raise ValueError(f"{name}[{index}] is not representable as a float") from exc
        if not math.isfinite(numeric):
            raise ValueError(f"{name}[{index}] must be finite")
        converted.append(numeric)
    if dimension is not None and len(converted) != dimension:
        raise ValueError(f"{name} has dimension {len(converted)}; expected {dimension}")
    return tuple(converted)


def _norm(vector: Iterable[float]) -> float:
    result = 0.0
    for component in vector:
        result = math.hypot(result, component)
    if not math.isfinite(result):
        raise ValueError("vector norm is not finite")
    return result


def _unit_vector(vector: tuple[float, ...], *, name: str) -> tuple[float, ...]:
    scale = max((abs(value) for value in vector), default=0.0)
    if not math.isfinite(scale):
        raise ValueError(f"{name} norm is not finite")
    if scale == 0.0:
        raise ValueError(f"{name} must have non-zero norm")
    try:
        scaled = tuple(value / scale for value in vector)
        scaled_norm = math.hypot(*scaled) if scaled else 0.0
        if not math.isfinite(scaled_norm) or scaled_norm == 0.0:
            raise ValueError(f"{name} norm cannot be used for normalization")
        normalized = tuple(value / scaled_norm for value in scaled)
    except ZeroDivisionError as exc:
        raise ValueError(f"{name} norm cannot be used for normalization") from exc
    if not all(math.isfinite(value) for value in normalized):
        raise ValueError(f"{name} normalization is not finite")
    return normalized


def _validate_axis(value: Any, *, dimension: int) -> tuple[float, ...]:
    axis = _validate_vector(value, name="axis", dimension=dimension)
    return _unit_vector(axis, name="axis")


def _dot(first: Iterable[float], second: Iterable[float]) -> float:
    try:
        result = math.fsum(left * right for left, right in zip(first, second, strict=True))
    except OverflowError as exc:
        raise ValueError("vector dot product is not finite") from exc
    if not math.isfinite(result):
        raise ValueError("vector dot product is not finite")
    return result


def _subtract(first: tuple[float, ...], second: tuple[float, ...]) -> tuple[float, ...]:
    try:
        result = tuple(left - right for left, right in zip(first, second, strict=True))
    except OverflowError as exc:
        raise ValueError("vector displacement is not finite") from exc
    if not all(math.isfinite(value) for value in result):
        raise ValueError("vector displacement is not finite")
    return result


def _mean_vectors(
    vectors: tuple[tuple[float, ...], ...], *, dimension: int
) -> tuple[float, ...]:
    if not vectors:
        raise ValueError("at least one vector is required")
    try:
        mean = tuple(
            math.fsum(vector[index] for vector in vectors) / len(vectors)
            for index in range(dimension)
        )
    except OverflowError as exc:
        raise ValueError("vector mean is not finite") from exc
    if not all(math.isfinite(value) for value in mean):
        raise ValueError("vector mean is not finite")
    return mean


def _negate(vector: tuple[float, ...]) -> tuple[float, ...]:
    return tuple(-value for value in vector)


def _partition_vector(
    value: Any, *, name: str, dimension: int
) -> tuple[float, ...] | None:
    if value is None:
        return None
    materialized = _materialize(value, name=name, limit=MAX_VECTOR_DIMENSION)
    if not materialized:
        return None
    return _validate_vector(materialized, name=name, dimension=dimension)


def _partition_null_vectors(
    value: Any, *, name: str, dimension: int, expected_repeats: int
) -> tuple[tuple[float, ...], ...] | None:
    if value is None:
        return None
    materialized = _materialize(value, name=name, limit=expected_repeats)
    if not materialized:
        return None
    if len(materialized) != expected_repeats:
        raise ValueError(
            f"{name} must contain exactly {expected_repeats} null-mask repeats"
        )
    vectors: list[tuple[float, ...]] = []
    for repeat_index, item in enumerate(materialized):
        vectors.append(
            _validate_vector(
                item,
                name=f"{name}[{repeat_index}]",
                dimension=dimension,
            )
        )
    return tuple(vectors) if vectors else None


def _scalar_summary(values: Iterable[tuple[int, float]]) -> "ScalarSummary":
    observed = tuple(values)
    if not observed:
        return ScalarSummary(None, None, None, None)

    numbers = tuple(value for _, value in observed)
    try:
        mean = math.fsum(numbers) / len(numbers)
        variance = math.fsum((value - mean) ** 2 for value in numbers) / len(numbers)
    except OverflowError as exc:
        raise ValueError("partition summary is not finite") from exc
    standard_deviation = math.sqrt(max(0.0, variance))
    maximum = max(numbers)

    if len(observed) < 2:
        slope: float | None = None
    else:
        endpoint_observed = tuple(sorted(observed, key=lambda item: item[0]))
        first_index, first_value = endpoint_observed[0]
        last_index, last_value = endpoint_observed[-1]
        denominator = float(last_index - first_index)
        slope = None if denominator == 0.0 else (last_value - first_value) / denominator
    result = ScalarSummary(mean, standard_deviation, maximum, slope)
    if not all(
        value is None or math.isfinite(value)
        for value in (result.mean, result.std, result.maximum, result.slope)
    ):
        raise ValueError("partition summary is not finite")
    return result


@dataclass(frozen=True, slots=True)
class ScalarSummary:
    """Population summary of one scalar feature over observed partitions."""

    mean: float | None
    std: float | None
    maximum: float | None
    slope: float | None

    def as_dict(self) -> dict[str, float | None]:
        return {
            "mean": self.mean,
            "std": self.std,
            "maximum": self.maximum,
            "slope": self.slope,
        }


@dataclass(frozen=True, slots=True)
class PartitionInfluence:
    """Raw, null-corrected, and scalar influence features for one partition."""

    partition_index: int
    raw_displacement: tuple[float, ...] | None
    null_mean_displacement: tuple[float, ...] | None
    residual: tuple[float, ...] | None
    residual_l2: float | None
    cosine_change: float | None
    raw_null_norm_ratio: float | None
    signed_projection: float | None

    def as_dict(self) -> dict[str, Any]:
        return {
            "partition_index": self.partition_index,
            "raw_displacement": self.raw_displacement,
            "null_mean_displacement": self.null_mean_displacement,
            "residual": self.residual,
            "residual_l2": self.residual_l2,
            "cosine_change": self.cosine_change,
            "raw_null_norm_ratio": self.raw_null_norm_ratio,
            "signed_projection": self.signed_projection,
        }


@dataclass(frozen=True, slots=True)
class InfluenceResult:
    """Immutable per-partition influence features and scalar summaries."""

    partitions: tuple[PartitionInfluence, ...]
    summary: Mapping[str, ScalarSummary]

    def __post_init__(self) -> None:
        if not isinstance(self.partitions, tuple):
            raise TypeError("partitions must be a tuple")
        object.__setattr__(self, "summary", MappingProxyType(dict(self.summary)))

    def __iter__(self):
        return iter(self.partitions)

    def __len__(self) -> int:
        return len(self.partitions)

    def as_dict(self) -> dict[str, Any]:
        return {
            "partitions": [partition.as_dict() for partition in self.partitions],
            "summary": {
                name: summary.as_dict() for name, summary in self.summary.items()
            },
        }


@dataclass(frozen=True, slots=True)
class PosCentroidCPIEResult:
    """Lab-10 POS-partitioned centroid CPI-E comparator outputs for one cloud."""

    residual_c: tuple[float, ...]
    residual_f: tuple[float, ...]
    residual_l2_c: float
    residual_l2_f: float
    cosine_change_c: float
    cosine_change_f: float
    raw_null_norm_ratio_c: float
    raw_null_norm_ratio_f: float
    signed_projection_c: float | None
    signed_projection_f: float | None

    def as_dict(self) -> dict[str, Any]:
        return {
            "residual_l2_c": self.residual_l2_c,
            "residual_l2_f": self.residual_l2_f,
            "cosine_change_c": self.cosine_change_c,
            "cosine_change_f": self.cosine_change_f,
            "raw_null_norm_ratio_c": self.raw_null_norm_ratio_c,
            "raw_null_norm_ratio_f": self.raw_null_norm_ratio_f,
            "signed_projection_c": self.signed_projection_c,
            "signed_projection_f": self.signed_projection_f,
        }


class FirstPrincipalAxis:
    """Deterministic first principal axis fitted on one training fold."""

    __slots__ = ("_mean", "_axis", "_eigenvalue", "_iterations", "_initialized")

    def __init__(
        self,
        mean: tuple[float, ...],
        axis: tuple[float, ...],
        eigenvalue: float,
        iterations: int,
    ) -> None:
        object.__setattr__(self, "_mean", tuple(mean))
        object.__setattr__(self, "_axis", tuple(axis))
        object.__setattr__(self, "_eigenvalue", eigenvalue)
        object.__setattr__(self, "_iterations", iterations)
        object.__setattr__(self, "_initialized", True)

    def __setattr__(self, name: str, value: Any) -> None:
        if getattr(self, "_initialized", False):
            raise AttributeError("FirstPrincipalAxis is immutable")
        object.__setattr__(self, name, value)

    def __delattr__(self, name: str) -> None:
        raise AttributeError("FirstPrincipalAxis is immutable")

    @classmethod
    def fit(
        cls,
        vectors: Iterable[Iterable[Real]],
        *,
        max_iter: int = _PCA_DEFAULT_MAX_ITER,
        tol: float = 1e-12,
    ) -> "FirstPrincipalAxis":
        if (
            isinstance(max_iter, bool)
            or not isinstance(max_iter, int)
            or not 0 < max_iter <= MAX_PCA_ITERATIONS
        ):
            raise ValueError(
                f"max_iter must be a positive integer <= {MAX_PCA_ITERATIONS}"
            )
        if not _is_real(tol):
            raise TypeError("tol must be a finite positive real number")
        tolerance = float(tol)
        if not math.isfinite(tolerance) or tolerance <= 0.0:
            raise ValueError("tol must be a finite positive real number")

        materialized = _materialize(vectors, name="vectors", limit=MAX_PCA_ROWS)
        if len(materialized) < 2:
            raise ValueError("at least two training vectors are required")
        first = _validate_vector(materialized[0], name="vectors[0]")
        dimension = len(first)
        rows = [first]
        for index, vector in enumerate(materialized[1:], start=1):
            rows.append(
                _validate_vector(vector, name=f"vectors[{index}]", dimension=dimension)
            )
        training = tuple(sorted(rows))
        mean = _mean_vectors(training, dimension=dimension)
        centered = tuple(_subtract(vector, mean) for vector in training)
        total_variance = math.fsum(_dot(vector, vector) for vector in centered) / len(
            centered
        )
        if not math.isfinite(total_variance) or total_variance <= 0.0:
            raise ValueError("training vectors have zero variance")

        def covariance_apply(candidate: tuple[float, ...]) -> tuple[float, ...]:
            row_dot_weights = tuple(_dot(vector, candidate) for vector in centered)
            return tuple(
                math.fsum(
                    row_dot_weights[row_index] * centered[row_index][column]
                    for row_index in range(len(centered))
                )
                / len(centered)
                for column in range(dimension)
            )

        def normalize_start(vector: tuple[float, ...]) -> tuple[float, ...] | None:
            vector_norm = _norm(vector)
            if vector_norm == 0.0:
                return None
            return tuple(value / vector_norm for value in vector)

        largest_row = max(centered, key=lambda row: (_norm(row), tuple(row)))
        starts: list[tuple[float, ...]] = []
        largest_start = normalize_start(largest_row)
        if largest_start is not None:
            starts.append(largest_start)
        weighted = [0.0] * dimension
        for row_index, vector in enumerate(centered):
            digest = hashlib.sha256(
                f"{GLOBAL_SEED}:pca-start:{row_index}".encode("utf-8")
            ).digest()
            magnitude = 0.5 + int.from_bytes(digest[:8], "big") / float(1 << 64)
            coefficient = magnitude if digest[8] & 1 else -magnitude
            for column, value in enumerate(vector):
                weighted[column] += coefficient * value
        weighted_start = normalize_start(tuple(weighted))
        if weighted_start is not None and weighted_start not in starts:
            starts.append(weighted_start)

        candidates: list[tuple[float, tuple[float, ...], int, bool]] = []
        for start in starts:
            candidate = start
            converged = False
            iterations = 0
            for iteration in range(1, max_iter + 1):
                projected = covariance_apply(candidate)
                projected_norm = _norm(projected)
                if projected_norm == 0.0:
                    break
                updated = tuple(value / projected_norm for value in projected)
                if _dot(updated, candidate) < 0.0:
                    updated = _negate(updated)
                iterations = iteration
                if (
                    max(
                        abs(left - right)
                        for left, right in zip(updated, candidate, strict=True)
                    )
                    <= tolerance
                ):
                    candidate = updated
                    converged = True
                    break
                candidate = updated
            eigenvalue = _dot(candidate, covariance_apply(candidate))
            if eigenvalue > 0.0 and math.isfinite(eigenvalue):
                candidates.append((eigenvalue, candidate, iterations, converged))

        if not candidates:
            raise RuntimeError(
                "principal-axis power iteration produced no positive Rayleigh axis"
            )
        eigenvalue, axis, iterations, _converged = max(
            candidates,
            key=lambda item: (item[0], tuple(-abs(value) for value in item[1])),
        )
        largest_index = max(range(dimension), key=lambda index: abs(axis[index]))
        if axis[largest_index] < 0.0:
            axis = _negate(axis)
        axis_norm = _norm(axis)
        axis = tuple(value / axis_norm for value in axis)
        return cls(mean, axis, eigenvalue, iterations)

    @property
    def mean(self) -> tuple[float, ...]:
        return self._mean

    @property
    def axis(self) -> tuple[float, ...]:
        return self._axis

    @property
    def eigenvalue(self) -> float:
        return self._eigenvalue

    @property
    def iterations(self) -> int:
        return self._iterations

    def _transform_one(self, vector: Any) -> float:
        values = _validate_vector(vector, name="vector", dimension=len(self._axis))
        centered = _subtract(values, self._mean)
        result = _dot(centered, self._axis)
        if not math.isfinite(result):
            raise ValueError("principal-axis projection is not finite")
        return result

    def transform(self, values: Any) -> float | tuple[float, ...]:
        materialized = _materialize(values, name="values", limit=MAX_PCA_ROWS)
        if not materialized:
            raise ValueError("values must not be empty")
        if all(_is_real(item) for item in materialized):
            return self._transform_one(materialized)
        return tuple(self._transform_one(vector) for vector in materialized)

    def transform_many(self, vectors: Iterable[Iterable[Real]]) -> tuple[float, ...]:
        materialized = _materialize(vectors, name="vectors", limit=MAX_PCA_ROWS)
        if not materialized:
            raise ValueError("vectors must not be empty")
        return tuple(self._transform_one(vector) for vector in materialized)

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, FirstPrincipalAxis):
            return NotImplemented
        return (
            self._mean == other._mean
            and self._axis == other._axis
            and self._eigenvalue == other._eigenvalue
            and self._iterations == other._iterations
        )


def _prepare_projector(
    axis: Any, *, dimension: int
) -> tuple[FirstPrincipalAxis | None, tuple[float, ...] | None, tuple[float, ...] | None]:
    """Validate axis and retain centering mean when available (fixes Study 4 L652)."""

    if axis is None:
        return None, None, None
    if isinstance(axis, FirstPrincipalAxis):
        if len(axis.axis) != dimension or len(axis.mean) != dimension:
            raise ValueError(
                f"FirstPrincipalAxis has dimension {len(axis.axis)}; expected {dimension}"
            )
        return axis, None, None
    if (
        hasattr(axis, "axis")
        and hasattr(axis, "mean")
        and not isinstance(axis, (str, bytes, bytearray))
    ):
        unit = _validate_axis(getattr(axis, "axis"), dimension=dimension)
        mean = _validate_vector(getattr(axis, "mean"), name="axis.mean", dimension=dimension)
        return None, unit, mean
    if hasattr(axis, "axis") and not isinstance(axis, (str, bytes, bytearray)):
        unit = _validate_axis(getattr(axis, "axis"), dimension=dimension)
        return None, unit, None
    unit = _validate_axis(axis, dimension=dimension)
    return None, unit, None


def _project_residual(
    residual: tuple[float, ...],
    pca_axis: FirstPrincipalAxis | None,
    unit_axis: tuple[float, ...] | None,
    axis_mean: tuple[float, ...] | None,
) -> float | None:
    if pca_axis is not None:
        return float(pca_axis.transform(residual))
    if unit_axis is None:
        return None
    target = _subtract(residual, axis_mean) if axis_mean is not None else residual
    return _dot(target, unit_axis)


def summarize_partition_scalars(
    partitions: Iterable[PartitionInfluence],
) -> Mapping[str, ScalarSummary]:
    materialized = _materialize(partitions, name="partitions", limit=PARTITION_COUNT)
    summaries = {
        field: _scalar_summary(
            (partition.partition_index, getattr(partition, field))
            for partition in materialized
            if getattr(partition, field) is not None
        )
        for field in SUMMARY_FIELDS
    }
    return MappingProxyType(summaries)


def compute_partition_influence(
    z: Iterable[Real],
    z_mask: Iterable[Iterable[Real] | None],
    z_nullmask_r: Iterable[Any],
    axis: Iterable[Real] | FirstPrincipalAxis | None = None,
    *,
    null_repeats: int = NULL_MASK_REPEATS,
) -> InfluenceResult:
    """Compute matched-mask-corrected partition influence with centered axis projection."""

    full = _validate_vector(z, name="z")
    dimension = len(full)
    full_norm = _norm(full)
    if full_norm == 0.0:
        raise ValueError("z must have non-zero norm")
    masked_partitions = _materialize(z_mask, name="z_mask", limit=PARTITION_COUNT)
    null_partitions = _materialize(
        z_nullmask_r, name="z_nullmask_r", limit=PARTITION_COUNT
    )
    if len(masked_partitions) != PARTITION_COUNT:
        raise ValueError(f"exactly {PARTITION_COUNT} partitions are required")
    if len(masked_partitions) != len(null_partitions):
        raise ValueError("z_mask and z_nullmask_r must have the same partition count")
    pca_axis, unit_axis, axis_mean = _prepare_projector(axis, dimension=dimension)

    features: list[PartitionInfluence] = []
    for partition_index, (masked_value, null_value) in enumerate(
        zip(masked_partitions, null_partitions, strict=True)
    ):
        masked = _partition_vector(
            masked_value,
            name=f"z_mask[{partition_index}]",
            dimension=dimension,
        )
        null_vectors = _partition_null_vectors(
            null_value,
            name=f"z_nullmask_r[{partition_index}]",
            dimension=dimension,
            expected_repeats=null_repeats,
        )
        if masked is None or null_vectors is None:
            if masked is not None or null_vectors is not None:
                raise ValueError(
                    f"partition {partition_index} must provide both mask and null values"
                )
            features.append(
                PartitionInfluence(
                    partition_index,
                    None,
                    None,
                    None,
                    None,
                    None,
                    None,
                    None,
                )
            )
            continue

        raw = _subtract(full, masked)
        null_displacements = tuple(_subtract(full, null) for null in null_vectors)
        null_mean = _mean_vectors(null_displacements, dimension=dimension)
        residual = _subtract(raw, null_mean)
        residual_l2 = _norm(residual)

        masked_norm = _norm(masked)
        if masked_norm == 0.0:
            raise ValueError(f"z_mask[{partition_index}] must have non-zero norm")
        cosine = _dot(
            _unit_vector(full, name="z"),
            _unit_vector(masked, name=f"z_mask[{partition_index}]"),
        )
        cosine = min(1.0, max(-1.0, cosine))
        cosine_change = 1.0 - cosine
        raw_norm = _norm(raw)
        null_norm = _norm(null_mean)
        raw_null_norm_ratio = raw_norm / (null_norm + EPSILON)
        if not math.isfinite(raw_null_norm_ratio):
            raise ValueError("raw/null norm ratio is not finite")
        # Fixed Study-4 L652 defect: centered projection via axis.transform(residual).
        signed_projection = _project_residual(residual, pca_axis, unit_axis, axis_mean)

        features.append(
            PartitionInfluence(
                partition_index,
                raw,
                null_mean,
                residual,
                residual_l2,
                cosine_change,
                raw_null_norm_ratio,
                signed_projection,
            )
        )

    partition_tuple = tuple(features)
    return InfluenceResult(partition_tuple, summarize_partition_scalars(partition_tuple))


def _cloud_centroid(cloud_or_vec: Any, *, name: str) -> tuple[float, ...]:
    arr = np.asarray(cloud_or_vec, dtype=np.float64)
    if arr.ndim == 2:
        if arr.shape[0] < 1 or arr.shape[1] < 1:
            raise ValueError(f"{name} must be non-empty")
        vec = np.mean(arr, axis=0)
    elif arr.ndim == 1:
        if arr.shape[0] < 1:
            raise ValueError(f"{name} must be non-empty")
        vec = arr
    else:
        raise ValueError(f"{name} must be 1D centroid or 2D cloud; got ndim={arr.ndim}")
    if not np.all(np.isfinite(vec)):
        raise ValueError(f"{name} contains non-finite values")
    return tuple(float(x) for x in vec)


def compute_pos_centroid_cpie(
    base_cloud: np.ndarray | Sequence[float],
    masked_c_cloud: np.ndarray | Sequence[float],
    masked_f_cloud: np.ndarray | Sequence[float],
    null_clouds: Sequence[np.ndarray | Sequence[float]],
    *,
    axis: Iterable[Real] | FirstPrincipalAxis | None = None,
) -> PosCentroidCPIEResult:
    """Compute Lab-10's POS-partitioned centroid CPI-E comparator on observer cloud V.

    Accepts either 2D cloud matrices ``(n_vertices, d)`` or 1D centroids ``(d,)``.
    Uses the fixed centered :class:`FirstPrincipalAxis` projection when ``axis`` is
    supplied.
    """

    if not null_clouds:
        raise ValueError("null_clouds must contain at least one repeat")
    c_base = _cloud_centroid(base_cloud, name="base_cloud")
    dim = len(c_base)
    c_mc = _cloud_centroid(masked_c_cloud, name="masked_c_cloud")
    c_mf = _cloud_centroid(masked_f_cloud, name="masked_f_cloud")
    if len(c_mc) != dim or len(c_mf) != dim:
        raise ValueError("cloud dimensions must match base_cloud")
    c_nulls = tuple(
        _cloud_centroid(item, name=f"null_clouds[{idx}]")
        for idx, item in enumerate(null_clouds)
    )
    if any(len(vec) != dim for vec in c_nulls):
        raise ValueError("all null_clouds must match base_cloud dimension")

    d_c = _subtract(c_base, c_mc)
    d_f = _subtract(c_base, c_mf)
    d_nulls = tuple(_subtract(c_base, c_n) for c_n in c_nulls)
    d_null_mean = _mean_vectors(d_nulls, dimension=dim)

    res_c = _subtract(d_c, d_null_mean)
    res_f = _subtract(d_f, d_null_mean)

    base_norm = _norm(c_base)
    mc_norm = _norm(c_mc)
    mf_norm = _norm(c_mf)
    if base_norm > 0.0 and mc_norm > 0.0:
        cos_c = min(1.0, max(-1.0, _dot(_unit_vector(c_base, name="base"), _unit_vector(c_mc, name="mc"))))
        cosine_change_c = 1.0 - cos_c
    else:
        cosine_change_c = 0.0
    if base_norm > 0.0 and mf_norm > 0.0:
        cos_f = min(1.0, max(-1.0, _dot(_unit_vector(c_base, name="base"), _unit_vector(c_mf, name="mf"))))
        cosine_change_f = 1.0 - cos_f
    else:
        cosine_change_f = 0.0

    null_norm = _norm(d_null_mean)
    pca_axis, unit_axis, axis_mean = _prepare_projector(axis, dimension=dim)

    return PosCentroidCPIEResult(
        residual_c=res_c,
        residual_f=res_f,
        residual_l2_c=_norm(res_c),
        residual_l2_f=_norm(res_f),
        cosine_change_c=cosine_change_c,
        cosine_change_f=cosine_change_f,
        raw_null_norm_ratio_c=_norm(d_c) / (null_norm + EPSILON),
        raw_null_norm_ratio_f=_norm(d_f) / (null_norm + EPSILON),
        signed_projection_c=_project_residual(res_c, pca_axis, unit_axis, axis_mean),
        signed_projection_f=_project_residual(res_f, pca_axis, unit_axis, axis_mean),
    )


__all__ = [
    "EPSILON",
    "FirstPrincipalAxis",
    "InfluenceResult",
    "MAX_PCA_ITERATIONS",
    "MAX_PCA_ROWS",
    "MAX_VECTOR_DIMENSION",
    "NULL_MASK_REPEATS",
    "PARTITION_COUNT",
    "PartitionInfluence",
    "PosCentroidCPIEResult",
    "SUMMARY_FIELDS",
    "ScalarSummary",
    "compute_partition_influence",
    "compute_pos_centroid_cpie",
    "summarize_partition_scalars",
]
