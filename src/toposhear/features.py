"""Walsh-Hadamard 2x2 coupling transform, 48/45-dim TOPOSHEAR schemas, Null-B 18-dim vector, and ZS modes."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import math
from typing import Any

import numpy as np
import pandas as pd

from .config import (
    CANONICAL_DEPTH_KEYS,
    CLOUD_KEYS,
    CORE_OPERATORS,
    NULL_B_18_COLUMNS,
    NULL_B_CLOUD_KEYS,
    SCHEMA_45_COLUMNS,
    SCHEMA_48_COLUMNS,
    TAU0_BY_OPERATOR,
    TAU0_LANDSCAPE,
)
from .geometry import compute_cloud_distance_matrix
from .tda import (
    compute_nts_m,
    compute_persistence_diagram_0d,
    compute_persistence_diagram_1d,
    compute_srtd_lite,
    compute_vr_efficiency,
    landscape_l2_diff,
    laplace_log_ratio,
    persistence_landscape,
)


def walsh_hadamard_2x2(
    a_cc: float, a_cf: float, a_fc: float, a_ff: float
) -> dict[str, float]:
    """Apply the orthogonal 2x2 Walsh-Hadamard basis + interpretable coupling diagnostics.

    Basis transform (det = -0.5, orthogonal rows):
        ``w1 = 0.25 * (a_cc + a_cf + a_fc + a_ff)``
        ``w2 = 0.50 * (a_cc + a_cf - a_fc - a_ff)``
        ``w3 = 0.50 * (a_cc - a_cf + a_fc - a_ff)``
        ``w4 = 0.50 * (a_cc - a_cf - a_fc + a_ff)``
    Diagnostics:
        ``sigma_cross = a_fc - a_cf`` (== ``w3 - w2``)
        ``gamma_couple = -w4``
    """

    vals = (float(a_cc), float(a_cf), float(a_fc), float(a_ff))
    if not all(math.isfinite(v) for v in vals):
        raise ValueError("walsh_hadamard_2x2 inputs must be finite")
    cc, cf, fc, ff = vals
    w1 = 0.25 * (cc + cf + fc + ff)
    w2 = 0.5 * (cc + cf - fc - ff)
    w3 = 0.5 * (cc - cf + fc - ff)
    w4 = 0.5 * (cc - cf - fc + ff)
    return {
        "w1": w1,
        "w2": w2,
        "w3": w3,
        "w4": w4,
        "sigma_cross": fc - cf,
        "gamma_couple": -w4,
    }


def _extract_2x2_operator(
    op_entry: Mapping[str, Any], op_name: str
) -> tuple[float, float, float, float]:
    """Accept either precomputed ``{CC, CF, FC, FF}`` log-ratios or raw ``{UC, UF}`` shear dicts."""

    if all(k in op_entry for k in ("CC", "CF", "FC", "FF")):
        return (
            float(op_entry["CC"]),
            float(op_entry["CF"]),
            float(op_entry["FC"]),
            float(op_entry["FF"]),
        )
    if all(k in op_entry for k in ("a_cc", "a_cf", "a_fc", "a_ff")):
        return (
            float(op_entry["a_cc"]),
            float(op_entry["a_cf"]),
            float(op_entry["a_fc"]),
            float(op_entry["a_ff"]),
        )
    if "UC" in op_entry and "UF" in op_entry:
        tau0 = TAU0_BY_OPERATOR[op_name]
        uc = op_entry["UC"]
        uf = op_entry["UF"]
        a_cc = laplace_log_ratio(uc["mc"], uc["null"], tau0)
        a_fc = laplace_log_ratio(uc["mf"], uc["null"], tau0)
        a_cf = laplace_log_ratio(uf["mc"], uf["null"], tau0)
        a_ff = laplace_log_ratio(uf["mf"], uf["null"], tau0)
        return (a_cc, a_cf, a_fc, a_ff)
    raise KeyError(
        f"operator '{op_name}' must provide (CC, CF, FC, FF), (a_cc..a_ff), or (UC, UF) raw dicts"
    )


def _extract_delta_eta0(eta0_entry: Mapping[str, Any], cloud: str) -> float:
    val = eta0_entry[cloud]
    if isinstance(val, Mapping):
        return float(val["mc"]) - float(val["mf"])
    return float(val)


def _extract_delta_rho_lam1(lam1_entry: Any) -> float:
    if isinstance(lam1_entry, Mapping):
        if "U" in lam1_entry:
            lam1_entry = lam1_entry["U"]
        if isinstance(lam1_entry, Mapping):
            if "null" in lam1_entry:
                rho_mc = laplace_log_ratio(
                    lam1_entry["mc"], lam1_entry["null"], TAU0_LANDSCAPE
                )
                rho_mf = laplace_log_ratio(
                    lam1_entry["mf"], lam1_entry["null"], TAU0_LANDSCAPE
                )
                return rho_mc - rho_mf
            return float(lam1_entry["mc"]) - float(lam1_entry["mf"])
    return float(lam1_entry)


def compute_layer_metrics_from_clouds(
    base_clouds: Mapping[str, np.ndarray],
    mc_clouds: Mapping[str, np.ndarray],
    mf_clouds: Mapping[str, np.ndarray],
    null_clouds: Mapping[str, Sequence[np.ndarray]],
    *,
    include_h1: bool = True,
    num_layers: int = 5,
    grid_points: int = 64,
) -> dict[str, Any]:
    """Compute one layer's full TOPOSHEAR metric dictionary directly from observer clouds."""

    d_base: dict[str, np.ndarray] = {}
    d_mc: dict[str, np.ndarray] = {}
    d_mf: dict[str, np.ndarray] = {}
    d_nulls: dict[str, list[np.ndarray]] = {}
    pd0_base: dict[str, np.ndarray] = {}
    lam0_base: dict[str, np.ndarray] = {}

    for cloud in CLOUD_KEYS:
        d_base[cloud], _ = compute_cloud_distance_matrix(base_clouds[cloud])
        d_mc[cloud], _ = compute_cloud_distance_matrix(mc_clouds[cloud])
        d_mf[cloud], _ = compute_cloud_distance_matrix(mf_clouds[cloud])
        d_nulls[cloud] = [
            compute_cloud_distance_matrix(arr)[0] for arr in null_clouds[cloud]
        ]
        pd0_base[cloud] = compute_persistence_diagram_0d(d_base[cloud])
        lam0_base[cloud] = persistence_landscape(
            pd0_base[cloud], num_layers=num_layers, grid_points=grid_points
        )

    def _raw_0d(cloud: str, d_pert: np.ndarray) -> tuple[float, float, float, float]:
        nts = compute_nts_m(d_base[cloud], d_pert)
        srtd, _ = compute_srtd_lite(d_base[cloud], d_pert)
        pd0_p = compute_persistence_diagram_0d(d_pert)
        lam0_p = persistence_landscape(
            pd0_p, num_layers=num_layers, grid_points=grid_points
        )
        lam0_diff = landscape_l2_diff(lam0_base[cloud], lam0_p)
        eta0 = compute_vr_efficiency(d_base[cloud], d_pert, pd0_base[cloud], pd0_p)
        return nts, srtd, lam0_diff, eta0

    nts_raw: dict[str, dict[str, Any]] = {}
    srtd_raw: dict[str, dict[str, Any]] = {}
    lam0_raw: dict[str, dict[str, Any]] = {}
    eta0_dict: dict[str, dict[str, float]] = {}

    for cloud in CLOUD_KEYS:
        nts_mc, srtd_mc, lam0_mc, eta0_mc = _raw_0d(cloud, d_mc[cloud])
        nts_mf, srtd_mf, lam0_mf, eta0_mf = _raw_0d(cloud, d_mf[cloud])
        eta0_dict[cloud] = {"mc": eta0_mc, "mf": eta0_mf}

        if cloud in ("UC", "UF"):
            null_nts, null_srtd, null_lam0 = [], [], []
            for d_n in d_nulls[cloud]:
                nn, ns, nl, _ = _raw_0d(cloud, d_n)
                null_nts.append(nn)
                null_srtd.append(ns)
                null_lam0.append(nl)
            nts_raw[cloud] = {"mc": nts_mc, "mf": nts_mf, "null": null_nts}
            srtd_raw[cloud] = {"mc": srtd_mc, "mf": srtd_mf, "null": null_srtd}
            lam0_raw[cloud] = {"mc": lam0_mc, "mf": lam0_mf, "null": null_lam0}

    result: dict[str, Any] = {
        "nts": nts_raw,
        "srtd": srtd_raw,
        "lam0": lam0_raw,
        "eta0": eta0_dict,
    }

    if include_h1:
        pd1_b = compute_persistence_diagram_1d(d_base["U"])
        lam1_b = persistence_landscape(
            pd1_b, num_layers=num_layers, grid_points=grid_points
        )
        pd1_mc = compute_persistence_diagram_1d(d_mc["U"])
        pd1_mf = compute_persistence_diagram_1d(d_mf["U"])
        diff_mc = landscape_l2_diff(
            lam1_b,
            persistence_landscape(pd1_mc, num_layers=num_layers, grid_points=grid_points),
        )
        diff_mf = landscape_l2_diff(
            lam1_b,
            persistence_landscape(pd1_mf, num_layers=num_layers, grid_points=grid_points),
        )
        null_diffs = [
            landscape_l2_diff(
                lam1_b,
                persistence_landscape(
                    compute_persistence_diagram_1d(d_n),
                    num_layers=num_layers,
                    grid_points=grid_points,
                ),
            )
            for d_n in d_nulls["U"]
        ]
        result["lam1"] = {"mc": diff_mc, "mf": diff_mf, "null": null_diffs}

    return result


def extract_document_toposhear_row(
    layer_metrics: Mapping[str, Mapping[str, Any]],
    *,
    include_h1: bool = True,
    include_diagnostics: bool = True,
) -> dict[str, float]:
    """Emit the exact pinned 48-dim (or 45-dim) TOPOSHEAR row plus coupling diagnostics.

    Canonical keys follow ``SCHEMA_48_COLUMNS`` (when ``include_h1=True``) or
    ``SCHEMA_45_COLUMNS`` (when ``include_h1=False``). When ``include_diagnostics=True``,
    also appends ``sigma_cross_{depth}_{op}`` and ``gamma_couple_{depth}_{op}``;
    downstream linear models must slice strictly ``SCHEMA_48_COLUMNS`` /
    ``SCHEMA_45_COLUMNS`` to preserve exact full rank.
    """

    row: dict[str, float] = {}
    diagnostics: dict[str, float] = {}

    for depth in CANONICAL_DEPTH_KEYS:
        if depth not in layer_metrics:
            raise KeyError(f"missing required depth key '{depth}' in layer_metrics")
        lm = layer_metrics[depth]
        for op in CORE_OPERATORS:
            a_cc, a_cf, a_fc, a_ff = _extract_2x2_operator(lm[op], op)
            wh = walsh_hadamard_2x2(a_cc, a_cf, a_fc, a_ff)
            row[f"w1_{depth}_{op}"] = wh["w1"]
            row[f"w2_{depth}_{op}"] = wh["w2"]
            row[f"w3_{depth}_{op}"] = wh["w3"]
            row[f"w4_{depth}_{op}"] = wh["w4"]
            diagnostics[f"sigma_cross_{depth}_{op}"] = wh["sigma_cross"]
            diagnostics[f"gamma_couple_{depth}_{op}"] = wh["gamma_couple"]

    for depth in CANONICAL_DEPTH_KEYS:
        eta0_entry = layer_metrics[depth]["eta0"]
        for cloud in CLOUD_KEYS:
            val = _extract_delta_eta0(eta0_entry, cloud)
            if not math.isfinite(val):
                raise ValueError(f"non-finite delta_eta0_{depth}_{cloud}")
            row[f"delta_eta0_{depth}_{cloud}"] = val

    if include_h1:
        for depth in CANONICAL_DEPTH_KEYS:
            val = _extract_delta_rho_lam1(layer_metrics[depth]["lam1"])
            if not math.isfinite(val):
                raise ValueError(f"non-finite delta_rho_lam1_{depth}_U")
            row[f"delta_rho_lam1_{depth}_U"] = val

    expected_schema = SCHEMA_48_COLUMNS if include_h1 else SCHEMA_45_COLUMNS
    ordered_row = {col: row[col] for col in expected_schema}
    if include_diagnostics:
        ordered_row.update(diagnostics)
    return ordered_row


def compute_null_b_18_vector(
    layer_null_b_raw: Mapping[str, Mapping[str, Any]],
) -> dict[str, float]:
    """Compute the 18-dim budget-canceling Null-B log-ratio vector (budget-canceling across layers and operators).

    Uses operator-specific Laplace pseudocounts ``tau0 in {0.02, 0.05, 0.05}`` for
    ``nts``, ``srtd``, and ``lam0`` respectively.
    """

    out: dict[str, float] = {}
    for depth in CANONICAL_DEPTH_KEYS:
        if depth not in layer_null_b_raw:
            raise KeyError(f"missing required depth key '{depth}' in layer_null_b_raw")
        lm = layer_null_b_raw[depth]
        for op in CORE_OPERATORS:
            tau0 = TAU0_BY_OPERATOR[op]
            op_map = lm[op]
            for cloud in NULL_B_CLOUD_KEYS:
                entry = op_map[cloud]
                if isinstance(entry, Mapping):
                    tau_hi = float(entry["hi"])
                    tau_lo = float(entry["lo"])
                else:
                    tau_hi, tau_lo = float(entry[0]), float(entry[1])
                if not (
                    math.isfinite(tau_hi)
                    and math.isfinite(tau_lo)
                    and tau_hi >= 0.0
                    and tau_lo >= 0.0
                ):
                    raise ValueError(
                        f"Null-B raw shears for {depth}/{op}/{cloud} must be finite non-negative"
                    )
                out[f"nullb_{depth}_{op}_{cloud}"] = float(
                    math.log((tau_hi + tau0) / (tau_lo + tau0))
                )
    return {col: out[col] for col in NULL_B_18_COLUMNS}


def _sigma_cross_series(df: pd.DataFrame, depth: str, op: str) -> np.ndarray:
    diag_col = f"sigma_cross_{depth}_{op}"
    if diag_col in df.columns:
        return df[diag_col].to_numpy(dtype=np.float64)
    # Exact algebraic identity: w3 - w2 == a_fc - a_cf == sigma_cross.
    return df[f"w3_{depth}_{op}"].to_numpy(dtype=np.float64) - df[
        f"w2_{depth}_{op}"
    ].to_numpy(dtype=np.float64)


def _gamma_couple_series(df: pd.DataFrame, depth: str, op: str) -> np.ndarray:
    diag_col = f"gamma_couple_{depth}_{op}"
    if diag_col in df.columns:
        return df[diag_col].to_numpy(dtype=np.float64)
    return -df[f"w4_{depth}_{op}"].to_numpy(dtype=np.float64)


def _zscore_from_mask(values: np.ndarray, mask: np.ndarray) -> tuple[np.ndarray, float, float]:
    ref = values[mask]
    if ref.size < 2:
        raise ValueError("calib_native_mask must select at least 2 native human reference docs")
    mu = float(np.mean(ref))
    sd = float(np.std(ref, ddof=1))
    if not math.isfinite(sd) or sd <= 1e-12:
        sd = 1.0
    return (values - mu) / sd, mu, sd


def compute_toposhear_zs0(
    df: pd.DataFrame,
    calib_native_mask: np.ndarray | Sequence[bool],
) -> np.ndarray:
    """Compute strict zero-shot ``TOPOSHEAR-ZS-0`` using zero AI labels (§4.5 L256).

    Computes the native-human reference z-score (fit strictly on ``calib_native_mask``)
    of the a-priori pre-registered scalar ``-(1/3) * sum_{l} sigma_cross_l_nts``.
    """

    mask = np.asarray(calib_native_mask, dtype=bool)
    if mask.ndim != 1 or mask.shape[0] != len(df):
        raise ValueError("calib_native_mask length must match df")
    stacked = np.vstack([_sigma_cross_series(df, d, "nts") for d in CANONICAL_DEPTH_KEYS])
    raw = -np.mean(stacked, axis=0)
    scores, _, _ = _zscore_from_mask(raw, mask)
    return scores


def fit_toposhear_zs_sign(
    df: pd.DataFrame,
    dev_fit_mask: np.ndarray | Sequence[bool],
    dev_fit_y: np.ndarray | Sequence[int],
    calib_native_mask: np.ndarray | Sequence[bool],
) -> dict[str, Any]:
    """Fit 1-bit signs on ``dev_fit`` and human-reference moments on disjoint ``calib``."""

    dev_mask = np.asarray(dev_fit_mask, dtype=bool)
    cal_mask = np.asarray(calib_native_mask, dtype=bool)
    if dev_mask.ndim != 1 or dev_mask.shape[0] != len(df):
        raise ValueError("dev_fit_mask length must match df")
    if cal_mask.ndim != 1 or cal_mask.shape[0] != len(df):
        raise ValueError("calib_native_mask length must match df")
    if np.any(dev_mask & cal_mask):
        raise ValueError("dev_fit_mask and calib_native_mask must be strictly disjoint")

    y_arr = np.asarray(dev_fit_y)
    if y_arr.ndim != 1:
        raise ValueError("dev_fit_y must be 1D")
    if y_arr.shape[0] == len(df):
        y_dev = y_arr[dev_mask]
    elif y_arr.shape[0] == int(np.sum(dev_mask)):
        y_dev = y_arr
    else:
        raise ValueError(
            "dev_fit_y length must match either len(df) or dev_fit_mask.sum()"
        )
    if not (np.any(y_dev == 0) and np.any(y_dev == 1)):
        raise ValueError("dev_fit_y must contain both human (0) and AI (1) labels")

    terms: dict[str, np.ndarray] = {
        "rho_nts": np.mean(
            np.vstack([df[f"w1_{d}_nts"].to_numpy(dtype=np.float64) for d in CANONICAL_DEPTH_KEYS]),
            axis=0,
        ),
        "rho_srtd": np.mean(
            np.vstack([df[f"w1_{d}_srtd"].to_numpy(dtype=np.float64) for d in CANONICAL_DEPTH_KEYS]),
            axis=0,
        ),
        "sigma_cross": np.mean(
            np.vstack(
                [
                    _sigma_cross_series(df, d, op)
                    for d in CANONICAL_DEPTH_KEYS
                    for op in CORE_OPERATORS
                ]
            ),
            axis=0,
        ),
        "gamma_couple": np.mean(
            np.vstack(
                [
                    _gamma_couple_series(df, d, op)
                    for d in CANONICAL_DEPTH_KEYS
                    for op in CORE_OPERATORS
                ]
            ),
            axis=0,
        ),
    }

    signs: dict[str, int] = {}
    moments: dict[str, tuple[float, float]] = {}
    z_terms: list[np.ndarray] = []

    for name, vals in terms.items():
        z_vals, mu, sd = _zscore_from_mask(vals, cal_mask)
        moments[name] = (mu, sd)
        dev_z = z_vals[dev_mask]
        mean_ai = float(np.mean(dev_z[y_dev == 1]))
        mean_h = float(np.mean(dev_z[y_dev == 0]))
        sign = 1 if mean_ai >= mean_h else -1
        signs[name] = sign
        z_terms.append(sign * z_vals)

    composite = np.mean(np.vstack(z_terms), axis=0)
    return {
        "scores": composite,
        "signs": signs,
        "calib_moments": moments,
    }


def compute_toposhear_zs_sign(
    df: pd.DataFrame,
    dev_fit_mask: np.ndarray | Sequence[bool],
    dev_fit_y: np.ndarray | Sequence[int],
    calib_native_mask: np.ndarray | Sequence[bool],
) -> np.ndarray:
    """Compute dev-oriented unsupervised composite ``TOPOSHEAR-ZS-Sign`` (§4.5 L257)."""

    return fit_toposhear_zs_sign(df, dev_fit_mask, dev_fit_y, calib_native_mask)["scores"]


__all__ = [
    "compute_layer_metrics_from_clouds",
    "compute_null_b_18_vector",
    "compute_toposhear_zs0",
    "compute_toposhear_zs_sign",
    "extract_document_toposhear_row",
    "fit_toposhear_zs_sign",
    "walsh_hadamard_2x2",
]
