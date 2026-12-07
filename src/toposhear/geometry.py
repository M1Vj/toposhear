"""Cloud-local centering, Kahan geodesic metric, and pairwise metric-shear primitives."""

from __future__ import annotations

import numpy as np


def _validate_cloud(H: np.ndarray, *, name: str = "H") -> np.ndarray:
    arr = np.asarray(H, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError(f"{name} must be a 2D array of shape (n, d); got ndim={arr.ndim}")
    if arr.shape[0] < 1 or arr.shape[1] < 1:
        raise ValueError(f"{name} must have non-empty shape (n>=1, d>=1); got {arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} contains non-finite values")
    return arr


def center_and_normalize_cloud(
    H: np.ndarray, eps: float = 1e-12
) -> tuple[np.ndarray, bool]:
    """Center a point cloud by its cloud-local mean and project to ``S^{d-1}``.

    Computes in ``float64``:
        ``v_i = h_i - mu_V``,
        ``u_i = v_i / max(||v_i||_2, eps)``,
    mapping any vector with ``||v_i||_2 < eps`` explicitly to zero and setting
    ``degenerate = True``.
    """

    if not np.isfinite(eps) or eps <= 0.0:
        raise ValueError("eps must be finite and positive")
    arr = _validate_cloud(H, name="H")
    mu = np.mean(arr, axis=0, keepdims=True)
    centered = arr - mu
    norms = np.linalg.norm(centered, axis=1, keepdims=True)
    degen_mask = norms[:, 0] < eps
    degenerate = bool(np.any(degen_mask))
    unit = centered / np.maximum(norms, eps)
    if degenerate:
        unit[degen_mask] = 0.0
    return unit, degenerate


def kahan_geodesic_matrix(U: np.ndarray) -> np.ndarray:
    """Compute exact normalized Kahan geodesic distance matrix in ``[0, 1]``.

    ``D[i, j] = (2 / pi) * atan2(||u_i - u_j||_2, ||u_i + u_j||_2)`` for ``i != j``
    and exact ``0.0`` on the diagonal.
    """

    arr = _validate_cloud(U, name="U")
    diff = arr[:, None, :] - arr[None, :, :]
    summ = arr[:, None, :] + arr[None, :, :]
    norm_diff = np.linalg.norm(diff, axis=2)
    norm_sum = np.linalg.norm(summ, axis=2)
    dist = (2.0 / np.pi) * np.arctan2(norm_diff, norm_sum)
    dist = 0.5 * (dist + dist.T)
    np.fill_diagonal(dist, 0.0)
    return dist.astype(np.float64, copy=False)


def compute_cloud_distance_matrix(
    H: np.ndarray, eps: float = 1e-12
) -> tuple[np.ndarray, bool]:
    """Center, normalize, and compute the Kahan geodesic matrix for cloud ``H``."""

    unit, degenerate = center_and_normalize_cloud(H, eps=eps)
    return kahan_geodesic_matrix(unit), degenerate


def metric_shear_only(
    D: np.ndarray, D_prime: np.ndarray, eps: float = 1e-12
) -> float:
    """Compute relative Frobenius metric shear ``||D - D'||_F / (||D||_F + eps)``."""

    if not np.isfinite(eps) or eps <= 0.0:
        raise ValueError("eps must be finite and positive")
    d1 = np.asarray(D, dtype=np.float64)
    d2 = np.asarray(D_prime, dtype=np.float64)
    if d1.ndim != 2 or d1.shape[0] != d1.shape[1] or d1.shape != d2.shape:
        raise ValueError(
            f"D and D_prime must be matching square 2D matrices; got {d1.shape} vs {d2.shape}"
        )
    if not (np.all(np.isfinite(d1)) and np.all(np.isfinite(d2))):
        raise ValueError("distance matrices must be finite")
    num = float(np.linalg.norm(d1 - d2, ord="fro"))
    den = float(np.linalg.norm(d1, ord="fro")) + eps
    return num / den


__all__ = [
    "center_and_normalize_cloud",
    "compute_cloud_distance_matrix",
    "kahan_geodesic_matrix",
    "metric_shear_only",
]
