"""Unit tests for Kruskal MST, NTS-M, SRTD-lite Alg. 4, 0D/1D VR diagrams, landscapes, and bottleneck."""

from __future__ import annotations

import math

import numpy as np
import pytest

from toposhear import geometry, tda


def _independent_all_edge_srtd_reference(
    D: np.ndarray, D_prime: np.ndarray
) -> tuple[float, list[tuple[float, float]]]:
    """Independent all-edge union-find reference for SRTD-lite cross-barcode."""

    n = D.shape[0]
    triu = np.triu_indices(n, k=1)
    q1 = float(np.quantile(D[triu], 0.9))
    q2 = float(np.quantile(D_prime[triu], 0.9))
    if q1 <= 0.0 or q2 <= 0.0:
        return 0.0, []
    dn1 = D / q1
    dn2 = D_prime / q2
    d_min = np.minimum(dn1, dn2)
    d_max = np.maximum(dn1, dn2)

    all_min_edges = sorted(
        (float(d_min[i, j]), i, j) for i in range(n) for j in range(i + 1, n)
    )
    all_max_edges = sorted(
        (float(d_max[i, j]), i, j) for i in range(n) for j in range(i + 1, n)
    )

    parent = list(range(n))

    def find(p: list[int], x: int) -> int:
        while p[x] != x:
            p[x] = p[p[x]]
            x = p[x]
        return x

    bars: list[tuple[float, float]] = []
    for w_b, u, v in all_min_edges:
        ru, rv = find(parent, u), find(parent, v)
        if ru == rv:
            continue
        tmp = parent.copy()
        for w_d, a, b in all_max_edges:
            ra, rb = find(tmp, a), find(tmp, b)
            if ra != rb:
                tmp[rb] = ra
            if find(tmp, u) == find(tmp, v):
                bars.append((w_b, w_d))
                break
        parent[rv] = ru

    return float(sum(max(0.0, d - b) for b, d in bars)), bars


def test_kruskal_mst_exact_edge_count_and_tie_breaking() -> None:
    # Equal-weight complete graph K_6: deterministic (weight, i, j) selects star from node 0.
    D = np.ones((6, 6), dtype=np.float64) - np.eye(6, dtype=np.float64)
    mst = tda.kruskal_mst(D)
    assert len(mst) == 5
    assert [(i, j) for _, i, j in mst] == [(0, 1), (0, 2), (0, 3), (0, 4), (0, 5)]


def test_mst_minimax_distances_matches_tree_path_max() -> None:
    # Path graph 0 -1- 1 -5- 2 -2- 3 with longer chords.
    D = np.array(
        [
            [0.0, 1.0, 9.0, 9.0],
            [1.0, 0.0, 5.0, 9.0],
            [9.0, 5.0, 0.0, 2.0],
            [9.0, 9.0, 2.0, 0.0],
        ]
    )
    vals = tda.mst_minimax_distances(D, [(0, 1), (0, 2), (0, 3), (1, 3), (2, 2)])
    assert np.allclose(vals, [1.0, 5.0, 5.0, 5.0, 0.0])


def test_nts_m_self_zero_symmetry_and_monotone_invariance() -> None:
    rng = np.random.default_rng(20261206)
    D1, _ = geometry.compute_cloud_distance_matrix(rng.normal(size=(16, 12)))
    D2, _ = geometry.compute_cloud_distance_matrix(rng.normal(size=(16, 12)))

    assert tda.compute_nts_m(D1, D1) == 0.0
    assert tda.compute_nts_m(D1, D2) == pytest.approx(tda.compute_nts_m(D2, D1), abs=1e-15)
    assert 0.0 <= tda.compute_nts_m(D1, D2) <= 2.0

    # Strictly increasing monotonic transform g(d) = d^3 + 2*d + exp(d) - 1 leaves NTS-M identically 0.
    D1_mono = D1**3 + 2.0 * D1 + np.expm1(D1)
    np.fill_diagonal(D1_mono, 0.0)
    assert tda.compute_nts_m(D1, D1_mono) == 0.0


def test_nts_m_wang_hu_theorem_41_zero_variance_guard() -> None:
    D_const_1 = np.ones((8, 8)) - np.eye(8)
    D_const_2 = 3.0 * (np.ones((8, 8)) - np.eye(8))
    rng = np.random.default_rng(5)
    D_var, _ = geometry.compute_cloud_distance_matrix(rng.normal(size=(8, 6)))

    # Both constant -> rho_S = 1.0 -> tau_NTS = 0.0.
    assert tda.compute_nts_m(D_const_1, D_const_2) == 0.0
    # One constant, one non-constant -> rho_S = 0.0 -> tau_NTS = 1.0.
    assert tda.compute_nts_m(D_const_1, D_var) == pytest.approx(1.0, abs=1e-15)
    assert tda.compute_nts_m(D_var, D_const_1) == pytest.approx(1.0, abs=1e-15)


def test_srtd_lite_alg4_200_trials_exact_reference_match() -> None:
    rng = np.random.default_rng(20261206)
    max_diff = 0.0
    max_asym = 0.0
    max_self = 0.0
    negative_bars = 0

    for _ in range(200):
        H1 = rng.normal(size=(16, 12))
        H2 = H1 + rng.normal(scale=0.35, size=(16, 12))
        D1, _ = geometry.compute_cloud_distance_matrix(H1)
        D2, _ = geometry.compute_cloud_distance_matrix(H2)

        sig, bars = tda.compute_srtd_lite(D1, D2)
        sig_rev, _ = tda.compute_srtd_lite(D2, D1)
        sig_self, bars_self = tda.compute_srtd_lite(D1, D1)
        ref_sig, ref_bars = _independent_all_edge_srtd_reference(D1, D2)

        assert len(bars) == 15  # exact n - 1
        assert len(bars_self) == 15
        for b, d in bars:
            if d < b - 1e-15:
                negative_bars += 1
        assert bars == ref_bars
        max_diff = max(max_diff, abs(sig - ref_sig))
        max_asym = max(max_asym, abs(sig - sig_rev))
        max_self = max(max_self, abs(sig_self))

    assert negative_bars == 0
    assert max_diff == 0.0
    assert max_asym == 0.0
    assert max_self == 0.0


def test_srtd_lite_scale_invariance_and_zero_quantile_guard() -> None:
    rng = np.random.default_rng(99)
    D1, _ = geometry.compute_cloud_distance_matrix(rng.normal(size=(16, 8)))
    D2, _ = geometry.compute_cloud_distance_matrix(rng.normal(size=(16, 8)))

    s1, _ = tda.compute_srtd_lite(D1, D2)
    s2, _ = tda.compute_srtd_lite(7.5 * D1, 0.125 * D2)
    assert abs(s1 - s2) <= 1e-13

    zeros = np.zeros((8, 8))
    assert tda.compute_srtd_lite(zeros, D1[:8, :8]) == (0.0, [])


def test_persistence_diagram_0d_matches_mst() -> None:
    rng = np.random.default_rng(7)
    D, _ = geometry.compute_cloud_distance_matrix(rng.normal(size=(16, 10)))
    pd0 = tda.compute_persistence_diagram_0d(D)
    mst = tda.kruskal_mst(D)
    assert pd0.shape == (15, 2)
    assert np.all(pd0[:, 0] == 0.0)
    assert np.allclose(pd0[:, 1], [w for w, _, _ in mst])


def test_persistence_diagram_1d_exact_analytical_shapes() -> None:
    # Unit square (side 1, diagonal sqrt(2)): exact single 1D bar (1.0, sqrt(2)).
    s2 = math.sqrt(2.0)
    D_sq = np.array(
        [
            [0.0, 1.0, s2, 1.0],
            [1.0, 0.0, 1.0, s2],
            [s2, 1.0, 0.0, 1.0],
            [1.0, s2, 1.0, 0.0],
        ]
    )
    pd1_sq = tda.compute_persistence_diagram_1d(D_sq, force_pure_python=True)
    assert pd1_sq.shape == (1, 2)
    assert pd1_sq[0, 0] == pytest.approx(1.0, abs=1e-14)
    assert pd1_sq[0, 1] == pytest.approx(s2, abs=1e-14)

    # Regular 8-gon on unit circle (Adamaszek-Adams 2017):
    # born at side length 2*sin(pi/8), dies at 3-step chord 2*sin(3*pi/8) where triangles fill the cycle.
    theta = np.linspace(0.0, 2.0 * np.pi, 8, endpoint=False)
    pts = np.column_stack([np.cos(theta), np.sin(theta)])
    D_oct = np.linalg.norm(pts[:, None, :] - pts[None, :, :], axis=2)
    pd1_oct = tda.compute_persistence_diagram_1d(D_oct, force_pure_python=True)
    assert pd1_oct.shape == (1, 2)
    assert pd1_oct[0, 0] == pytest.approx(2.0 * math.sin(math.pi / 8.0), abs=1e-12)
    assert pd1_oct[0, 1] == pytest.approx(2.0 * math.sin(3.0 * math.pi / 8.0), abs=1e-12)

    # Regular hexagon on unit circle: born at 1.0, dies at sqrt(3).
    theta6 = np.linspace(0.0, 2.0 * np.pi, 6, endpoint=False)
    pts6 = np.column_stack([np.cos(theta6), np.sin(theta6)])
    D_hex = np.linalg.norm(pts6[:, None, :] - pts6[None, :, :], axis=2)
    pd1_hex = tda.compute_persistence_diagram_1d(D_hex, force_pure_python=True)
    assert pd1_hex.shape == (1, 2)
    assert pd1_hex[0, 0] == pytest.approx(1.0, abs=1e-12)
    assert pd1_hex[0, 1] == pytest.approx(math.sqrt(3.0), abs=1e-12)

    # Regular simplex (all off-diag = 1.0): zero 1D holes.
    D_simp = np.ones((6, 6)) - np.eye(6)
    pd1_simp = tda.compute_persistence_diagram_1d(D_simp, force_pure_python=True)
    assert pd1_simp.shape == (0, 2)


def test_persistence_landscape_and_l2_diff_analytical() -> None:
    # Single tent on [0, 1]: Lambda(t) = min(t, 1-t); integral_0^1 Lambda(t)^2 dt = 1/12.
    pd = np.array([[0.0, 1.0]], dtype=np.float64)
    L = tda.persistence_landscape(pd, num_layers=5, grid_points=1001, t_min=0.0, t_max=1.0)
    assert L.shape == (5, 1001)
    assert np.all(L[1:] == 0.0)
    L_zero = np.zeros_like(L)
    l2 = tda.landscape_l2_diff(L, L_zero, t_min=0.0, t_max=1.0)
    assert l2 == pytest.approx(math.sqrt(1.0 / 12.0), abs=1e-5)
    assert tda.landscape_l2_diff(L, L) == 0.0

    # Empty diagram -> zero landscape.
    L_empty = tda.persistence_landscape(np.empty((0, 2)), num_layers=5, grid_points=64)
    assert np.all(L_empty == 0.0)

    # Layer ordering: L[k] >= L[k+1] pointwise.
    pd_multi = np.array([[0.0, 0.8], [0.1, 0.9], [0.2, 0.7], [0.0, 0.5]])
    Lm = tda.persistence_landscape(pd_multi, num_layers=5, grid_points=64)
    assert np.all(Lm[:-1] >= Lm[1:] - 1e-15)


def test_bottleneck_distance_exact_analytical_cases() -> None:
    # Identical diagrams -> 0.0.
    pd_a = np.array([[0.0, 0.4], [0.1, 0.8]])
    assert tda.bottleneck_distance_exact(pd_a, pd_a, force_scipy=True) == 0.0

    # Direct matching cheaper than diagonal: shift death by 0.1 (diag costs are 0.25 and 0.30).
    pd_x = np.array([[0.0, 0.5]])
    pd_y = np.array([[0.0, 0.6]])
    assert tda.bottleneck_distance_exact(pd_x, pd_y, force_scipy=True) == pytest.approx(0.1)

    # Diagonal matching cheaper than cross-matching: diag costs 0.05 vs pair dist 0.5.
    pd_p = np.array([[0.0, 0.1]])
    pd_q = np.array([[0.5, 0.6]])
    assert tda.bottleneck_distance_exact(pd_p, pd_q, force_scipy=True) == pytest.approx(0.05)

    # Empty vs non-empty -> max half-persistence.
    assert tda.bottleneck_distance_exact(np.empty((0, 2)), pd_a, force_scipy=True) == pytest.approx(0.35)
    assert tda.bottleneck_distance_exact(pd_a, np.empty((0, 2)), force_scipy=True) == pytest.approx(0.35)

    # Unequal cardinalities: one point matched directly (0.04), extra point matched to diagonal (0.15).
    pd_u = np.array([[0.0, 0.8], [0.2, 0.5]])
    pd_v = np.array([[0.0, 0.84]])
    assert tda.bottleneck_distance_exact(pd_u, pd_v, force_scipy=True) == pytest.approx(0.15)


def test_vr_efficiency_eta0_and_eta1_strictly_in_unit_interval() -> None:
    rng = np.random.default_rng(20261206)
    max_eta0 = 0.0
    for _ in range(200):
        H1 = rng.normal(size=(16, 10))
        H2 = H1 + rng.normal(scale=0.3, size=(16, 10))
        D1, _ = geometry.compute_cloud_distance_matrix(H1)
        D2, _ = geometry.compute_cloud_distance_matrix(H2)
        pd1 = tda.compute_persistence_diagram_0d(D1)
        pd2 = tda.compute_persistence_diagram_0d(D2)
        eta0 = tda.compute_vr_efficiency(D1, D2, pd1, pd2)
        assert 0.0 <= eta0 <= 1.0
        max_eta0 = max(max_eta0, eta0)
        assert tda.compute_vr_efficiency(D1, D1, pd1, pd1) == 0.0
    assert max_eta0 <= 1.0

    # Also verify exact H_1 VR stability eta_1 in [0, 1] on 16-vertex clouds.
    for _ in range(15):
        H1 = rng.normal(size=(16, 4))
        H2 = H1 + rng.normal(scale=0.2, size=(16, 4))
        D1, _ = geometry.compute_cloud_distance_matrix(H1)
        D2, _ = geometry.compute_cloud_distance_matrix(H2)
        pd1 = tda.compute_persistence_diagram_1d(D1, force_pure_python=True)
        pd2 = tda.compute_persistence_diagram_1d(D2, force_pure_python=True)
        eta1 = tda.compute_vr_efficiency(D1, D2, pd1, pd2)
        assert 0.0 <= eta1 <= 1.0


def test_laplace_log_ratio_bounds_and_discretization_smoothing() -> None:
    assert tda.laplace_log_ratio(0.0, [0.0, 0.0, 0.0], 0.02) == 0.0
    # Proposal §4.4 L252: 0-vs-1 MST swap q = 0.00357 with tau0 = 0.02 -> ~+0.1643 (vs +22 unsmoothed).
    val = tda.laplace_log_ratio(0.00357, [0.0] * 6, 0.02)
    assert val == pytest.approx(math.log((0.00357 + 0.02) / 0.02), abs=1e-12)
    assert 0.16 < val < 0.17

    with pytest.raises(ValueError):
        tda.laplace_log_ratio(-0.1, [0.1], 0.02)
    with pytest.raises(ValueError):
        tda.laplace_log_ratio(0.1, [], 0.02)
    with pytest.raises(ValueError):
        tda.laplace_log_ratio(0.1, [0.1], 0.0)


def test_tda_metric_axioms_and_input_validation() -> None:
    rng = np.random.default_rng(77)
    pds = [
        tda.compute_persistence_diagram_0d(
            geometry.compute_cloud_distance_matrix(rng.normal(size=(16, 8)))[0]
        )
        for _ in range(3)
    ]
    # Bottleneck symmetry & triangle inequality.
    d01 = tda.bottleneck_distance_exact(pds[0], pds[1], force_scipy=True)
    d10 = tda.bottleneck_distance_exact(pds[1], pds[0], force_scipy=True)
    d12 = tda.bottleneck_distance_exact(pds[1], pds[2], force_scipy=True)
    d02 = tda.bottleneck_distance_exact(pds[0], pds[2], force_scipy=True)
    assert d01 == pytest.approx(d10, abs=1e-15)
    assert d02 <= d01 + d12 + 1e-14

    # Landscape L2 symmetry & triangle inequality.
    ls = [tda.persistence_landscape(p, num_layers=5, grid_points=64) for p in pds]
    l01 = tda.landscape_l2_diff(ls[0], ls[1])
    l10 = tda.landscape_l2_diff(ls[1], ls[0])
    l12 = tda.landscape_l2_diff(ls[1], ls[2])
    l02 = tda.landscape_l2_diff(ls[0], ls[2])
    assert l01 == pytest.approx(l10, abs=1e-15)
    assert l02 <= l01 + l12 + 1e-14

    with pytest.raises(ValueError):
        tda.kruskal_mst(np.zeros((3, 4)))
    with pytest.raises(ValueError):
        tda.kruskal_mst(np.array([[0.0, -1.0], [-1.0, 0.0]]))
    with pytest.raises(ValueError):
        tda.compute_nts_m(np.zeros((3, 3)), np.zeros((4, 4)))
