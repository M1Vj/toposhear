"""Unit tests for cloud-local geometry, Kahan geodesic, Prop. 1.2/1.3, and Study-4 L652 fix."""

from __future__ import annotations

import numpy as np
import pytest
from scipy.stats import ortho_group

from toposhear import geometry, influence, tda


def test_center_and_normalize_cloud_basic_and_degenerate() -> None:
    rng = np.random.default_rng(20261206)
    H = rng.normal(loc=3.5, scale=2.0, size=(16, 32))
    U, degen = geometry.center_and_normalize_cloud(H)
    assert U.dtype == np.float64
    assert degen is False
    norms = np.linalg.norm(U, axis=1)
    assert np.allclose(norms, 1.0, atol=1e-14)

    # Constant cloud -> all centered vectors are 0 < eps -> mapped to 0, degenerate=True.
    H_const = np.ones((8, 12), dtype=np.float64) * 7.25
    U_const, degen_const = geometry.center_and_normalize_cloud(H_const)
    assert degen_const is True
    assert np.all(U_const == 0.0)


def test_kahan_geodesic_exact_zero_diag_symmetry_and_analytical_angles() -> None:
    U = np.array(
        [
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [-1.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
        ],
        dtype=np.float64,
    )
    D = geometry.kahan_geodesic_matrix(U)
    assert D.dtype == np.float64
    assert np.max(np.abs(np.diag(D))) == 0.0
    assert np.max(np.abs(D - D.T)) == 0.0
    assert D[0, 1] == pytest.approx(0.5, abs=1e-15)
    assert D[0, 2] == pytest.approx(1.0, abs=1e-15)
    assert D[0, 3] == pytest.approx(0.0, abs=1e-15)
    assert np.all((D >= 0.0) & (D <= 1.0))


def test_kahan_geodesic_triangle_inequality() -> None:
    rng = np.random.default_rng(101)
    H = rng.normal(size=(24, 16))
    D, degen = geometry.compute_cloud_distance_matrix(H)
    assert not degen
    # Check D[i, k] <= D[i, j] + D[j, k] + 1e-14 for all triples.
    violation = np.max(D[:, None, :] - (D[:, :, None] + D[None, :, :]))
    assert violation <= 1e-14


def test_prop12_orthogonal_scale_shift_invariance() -> None:
    rng = np.random.default_rng(20261206)
    H = rng.normal(size=(16, 16))
    D_ref, _ = geometry.compute_cloud_distance_matrix(H)

    max_err = 0.0
    for alpha in (1e-4, 1e-2, 1.0, 1e2, 1e4):
        Q = ortho_group.rvs(16, random_state=rng)
        b = rng.normal(scale=1.0, size=(1, 16))
        H_trans = alpha * (H @ Q.T) + b
        D_trans, degen = geometry.compute_cloud_distance_matrix(H_trans)
        assert not degen
        assert np.max(np.abs(np.diag(D_trans))) == 0.0
        err = float(np.max(np.abs(D_ref - D_trans)))
        max_err = max(max_err, err)

    assert max_err <= 1e-11


def test_geometry_validation_guards() -> None:
    with pytest.raises(ValueError):
        geometry.center_and_normalize_cloud(np.array([1.0, 2.0]))
    with pytest.raises(ValueError):
        geometry.center_and_normalize_cloud(np.array([[1.0, np.nan], [0.0, 1.0]]))
    with pytest.raises(ValueError):
        geometry.center_and_normalize_cloud(np.ones((2, 2)), eps=0.0)
    with pytest.raises(ValueError):
        geometry.metric_shear_only(np.zeros((3, 3)), np.zeros((4, 4)))
    with pytest.raises(ValueError):
        geometry.metric_shear_only(np.array([[0.0, np.inf], [0.0, 0.0]]), np.zeros((2, 2)))


def test_prop13_cloud_local_shift_invariance_and_separation_from_centroid_cpie() -> None:
    rng = np.random.default_rng(777)
    H_uc = rng.normal(size=(16, 32))
    delta_mu = rng.normal(size=(32,))
    delta_mu = 2.0 * delta_mu / np.linalg.norm(delta_mu)

    # Pure rigid centroid shift ||Delta mu_C|| = 2.0:
    H_shifted = H_uc + delta_mu[None, :]
    D_base, _ = geometry.compute_cloud_distance_matrix(H_uc)
    D_shifted, _ = geometry.compute_cloud_distance_matrix(H_shifted)

    assert float(np.max(np.abs(D_base - D_shifted))) <= 1e-14
    assert tda.compute_nts_m(D_base, D_shifted) == 0.0
    srtd_val, _ = tda.compute_srtd_lite(D_base, D_shifted)
    assert srtd_val <= 1e-14

    # Yet POS-centroid CPI-E detects the full ||delta_mu|| == 2.0 shift!
    cpie_shift = influence.compute_pos_centroid_cpie(
        H_uc, H_shifted, H_uc, [H_uc, H_uc, H_uc, H_uc]
    )
    assert cpie_shift.residual_l2_c == pytest.approx(2.0, abs=1e-12)

    # Conversely, zero-mean internal rewiring produces 0 centroid shift & strictly positive TDA shear!
    E = rng.normal(scale=1.5, size=(16, 32))
    E -= np.mean(E, axis=0, keepdims=True)
    H_rewired = H_uc + E
    D_rewired, _ = geometry.compute_cloud_distance_matrix(H_rewired)
    cpie_zero = influence.compute_pos_centroid_cpie(
        H_uc, H_rewired, H_uc, [H_uc, H_uc, H_uc, H_uc]
    )
    assert cpie_zero.residual_l2_c <= 1e-12
    assert tda.compute_nts_m(D_base, D_rewired) > 0.05
    srtd_rewired, _ = tda.compute_srtd_lite(D_base, D_rewired)
    assert srtd_rewired > 0.05


def test_metric_shear_only_properties() -> None:
    rng = np.random.default_rng(12)
    D, _ = geometry.compute_cloud_distance_matrix(rng.normal(size=(16, 8)))
    D_p, _ = geometry.compute_cloud_distance_matrix(rng.normal(size=(16, 8)))
    assert geometry.metric_shear_only(D, D) == 0.0
    assert geometry.metric_shear_only(D, D_p) > 0.0
    zeros = np.zeros((4, 4))
    assert geometry.metric_shear_only(zeros, zeros) == 0.0


def test_study4_influence_l652_centering_regression() -> None:
    """Explicit regression test for Study-4 influence.py:652 centering defect (<= 1e-12)."""

    # Fit FirstPrincipalAxis on residuals with a large non-zero mean so uncentered dot diverges.
    train_vectors = [
        (5.0 + 2.0 * t, -3.0 + 0.5 * t, 2.0 - 0.3 * t, 4.0 + 0.1 * t)
        for t in (-3.0, -2.0, -1.0, 0.5, 1.5, 2.5, 3.5)
    ]
    axis = influence.FirstPrincipalAxis.fit(train_vectors)
    assert sum(abs(m) for m in axis.mean) > 10.0

    z = (1.0, 2.0, 3.0, 4.0)
    z_mask = [
        (0.2, 2.4, 2.7, 3.5),
        (1.3, 1.5, 3.2, 3.9),
        None,
        (0.8, 1.9, 2.5, 4.4),
    ]
    z_null = [
        [(0.9, 2.1, 2.9, 3.9), (1.1, 1.9, 3.0, 4.1), (0.95, 2.05, 3.1, 4.0), (1.05, 1.95, 2.95, 3.95)],
        [(1.0, 1.9, 3.0, 4.0), (1.1, 2.0, 2.9, 4.0), (0.9, 2.1, 3.1, 4.1), (1.0, 2.0, 3.0, 3.9)],
        None,
        [(0.95, 2.0, 2.9, 4.1), (1.05, 1.95, 3.05, 3.95), (1.0, 2.05, 2.95, 4.05), (0.98, 2.02, 3.0, 4.0)],
    ]
    res = influence.compute_partition_influence(z, z_mask, z_null, axis=axis)

    checked = 0
    for part in res.partitions:
        if part.residual is None:
            assert part.signed_projection is None
            continue
        expected_centered = float(axis.transform(part.residual))
        uncentered_buggy = sum(r * a for r, a in zip(part.residual, axis.axis))
        # Confirm the mean shift actually separates centered vs uncentered!
        assert abs(expected_centered - uncentered_buggy) > 1.0
        assert part.signed_projection is not None
        assert abs(part.signed_projection - expected_centered) <= 1e-12
        checked += 1
    assert checked == 3


def test_pos_centroid_cpie_centering_regression_with_2d_clouds() -> None:
    rng = np.random.default_rng(2026)
    train_res = rng.normal(loc=4.0, scale=1.0, size=(20, 8))
    axis = influence.FirstPrincipalAxis.fit(train_res.tolist())

    H_base = rng.normal(size=(16, 8))
    H_mc = H_base + rng.normal(scale=0.3, size=(16, 8))
    H_mf = H_base + rng.normal(scale=0.3, size=(16, 8))
    H_nulls = [H_base + rng.normal(scale=0.2, size=(16, 8)) for _ in range(6)]

    out = influence.compute_pos_centroid_cpie(H_base, H_mc, H_mf, H_nulls, axis=axis)
    assert out.signed_projection_c is not None
    assert out.signed_projection_f is not None
    assert abs(out.signed_projection_c - float(axis.transform(out.residual_c))) <= 1e-12
    assert abs(out.signed_projection_f - float(axis.transform(out.residual_f))) <= 1e-12


def test_influence_validation_and_immutability() -> None:
    axis = influence.FirstPrincipalAxis.fit([[0.0, 1.0], [2.0, 3.0], [4.0, 5.0]])
    with pytest.raises(AttributeError):
        axis.mean = (0.0, 0.0)  # type: ignore[misc]
    with pytest.raises(ValueError):
        influence.compute_partition_influence(
            (1.0, 2.0, 3.0),
            [(1.0, 1.0, 1.0)] * 4,
            [[(1.0, 1.0, 1.0)] * 4] * 4,
            axis=axis,  # dimension mismatch (2 vs 3)
        )
    # Raw vector axis without mean still works via unit dot product.
    res = influence.compute_partition_influence(
        (1.0, 2.0),
        [(0.5, 2.0), None, None, None],
        [[(0.8, 2.0)] * 4, None, None, None],
        axis=(3.0, 0.0),
    )
    assert res.partitions[0].signed_projection == pytest.approx(0.3, abs=1e-12)


def test_first_principal_axis_row_order_invariance_and_1d_cpie_parity() -> None:
    vecs = [[1.0, 2.0, -1.0], [3.0, 1.0, 0.5], [-2.0, 4.0, 2.0], [0.5, -1.5, 3.0]]
    a1 = influence.FirstPrincipalAxis.fit(vecs)
    a2 = influence.FirstPrincipalAxis.fit(list(reversed(vecs)))
    assert a1 == a2
    assert len(a1.transform_many(vecs)) == 4
    with pytest.raises(ValueError):
        influence.FirstPrincipalAxis.fit([[1.0, 1.0], [1.0, 1.0]])

    rng = np.random.default_rng(999)
    H_b = rng.normal(size=(16, 3))
    H_c = H_b + 0.4
    H_f = H_b - 0.2
    H_n = [H_b + 0.1] * 6
    r2d = influence.compute_pos_centroid_cpie(H_b, H_c, H_f, H_n, axis=a1)
    r1d = influence.compute_pos_centroid_cpie(
        H_b.mean(axis=0), H_c.mean(axis=0), H_f.mean(axis=0), [x.mean(axis=0) for x in H_n], axis=a1
    )
    assert r2d.residual_l2_c == pytest.approx(r1d.residual_l2_c, abs=1e-14)
    assert r2d.signed_projection_c == pytest.approx(r1d.signed_projection_c, abs=1e-14)
    assert r2d.signed_projection_f == pytest.approx(r1d.signed_projection_f, abs=1e-14)
