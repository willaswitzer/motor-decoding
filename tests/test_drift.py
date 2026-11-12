"""Known-answer tests for Experiment E's alignment, normalization, bootstrap and decision code
(experiments/drift.py; spec docs/specs/experiment-e-drift-v3.md)."""
import sys
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "experiments"))
sys.path.insert(0, str(REPO))
import drift


def latents(n=600, k=4, seed=0):
    rng = np.random.default_rng(seed)
    return rng.normal(size=(n, k)) @ rng.normal(size=(k, k)) + rng.normal(size=k)


def test_cca_map_recovers_an_invertible_linear_change_of_basis():
    L0 = latents()
    rng = np.random.default_rng(1)
    A = rng.normal(size=(4, 4)) + 3 * np.eye(4)
    shift = rng.normal(size=4)
    Ld = L0 @ A + shift                                 # day d sees the same latents in another basis
    apply = drift.cca_map(L0, Ld)
    np.testing.assert_allclose(apply(Ld), L0, atol=1e-8)
    fresh = latents(seed=5)
    np.testing.assert_allclose(apply(fresh @ A + shift), fresh, atol=1e-8)   # the map, not just the pairs


def test_cca_map_with_fewer_day_d_dimensions_recovers_the_shared_subspace():
    """Spec v3: kd < k0. Day d sees only 2 of day 0's 4 latent directions, in another basis; the map
    puts them back in day 0's space and holds the canonical variables with no day-d partner at their mean."""
    rng = np.random.default_rng(7)
    shared = rng.normal(size=(600, 2))
    private = rng.normal(size=(600, 2))
    mix = rng.normal(size=(4, 4)) + 3 * np.eye(4)
    L0 = np.concatenate([shared, private], 1) @ mix + 2.0
    A = rng.normal(size=(2, 2)) + 3 * np.eye(2)
    Ld = shared @ A - 1.0
    mapped = drift.cca_map(L0, Ld)(Ld)
    assert mapped.shape == (600, 4)
    # With the shared directions perfectly correlated, the map is the least-squares projection of day 0's
    # centred latents onto day d's span (the canonical variables with no partner are held at 0).
    L0c, Ldc = L0 - L0.mean(0), Ld - Ld.mean(0)
    coef, *_ = np.linalg.lstsq(Ldc, L0c, rcond=None)
    np.testing.assert_allclose(mapped, Ldc @ coef + L0.mean(0), atol=1e-8)
    fresh = rng.normal(size=(50, 2))
    np.testing.assert_allclose(drift.cca_map(L0, Ld)(fresh @ A - 1.0), (fresh @ A - 1.0 - Ld.mean(0)) @ coef + L0.mean(0),
                               atol=1e-8)


def test_cca_map_with_equal_dimensions_is_the_frozen_formula_bit_for_bit():
    L0 = latents()
    rng = np.random.default_rng(1)
    Ld = L0 @ (rng.normal(size=(4, 4)) + 3 * np.eye(4)) + rng.normal(size=4)
    mean0, meand = L0.mean(0), Ld.mean(0)
    q0, r0 = np.linalg.qr(L0 - mean0)
    qd, rd = np.linalg.qr(Ld - meand)
    u, _, vt = np.linalg.svd(q0.T @ qd)
    frozen = np.linalg.solve(rd, vt.T) @ np.linalg.inv(np.linalg.solve(r0, u))
    z = latents(seed=9)
    assert np.array_equal(drift.cca_map(L0, Ld)(z), (z - meand) @ frozen + mean0)
    q, _ = np.linalg.qr(rng.normal(size=(4, 4)))
    Lp = L0 @ q + 1.5
    u, _, vt = np.linalg.svd((Lp - Lp.mean(0)).T @ (L0 - mean0))
    assert np.array_equal(drift.procrustes_map(L0, Lp)(z), (z - Lp.mean(0)) @ (u @ vt) + mean0)


def test_maps_refuse_more_day_d_dimensions_than_day_0():
    L0 = latents(k=2)
    Ld = latents(k=3, seed=4)[:, :3]
    with pytest.raises(ValueError):
        drift.cca_map(L0, Ld)
    with pytest.raises(ValueError):
        drift.procrustes_map(L0, Ld)


def test_procrustes_map_with_fewer_day_d_dimensions_is_semi_orthogonal():
    L0 = latents()
    Ld = L0[:, :2] * 1.0 + 3.0
    apply = drift.procrustes_map(L0, Ld)
    assert apply(Ld).shape == (600, 4)
    np.testing.assert_allclose(apply(Ld).mean(0), L0.mean(0), atol=1e-8)


def test_own_channel_pca_uses_day_d_channels_on_the_calibration_bins_and_caps_k_at_rank():
    """Spec v3: own channels pass 0.5 Hz on the calibration bins only; k_d = min(k0, channels, rank)."""
    rng = np.random.default_rng(0)
    T, bin_size = 400, 0.02
    arrays = np.array(["M1"] * 6 + ["PMd"] * 20)
    pooled = np.zeros((T, 26), np.float32)
    cal = np.zeros(T, bool)
    cal[:200] = True
    for c in [0, 1, 2]:                                  # 3 M1 channels active on the calibration bins
        pooled[:, c] = rng.poisson(0.2, size=T)
    pooled[200:, 3] = rng.poisson(0.5, size=200)        # active only outside the calibration bins
    for c in range(6, 26):
        pooled[:, c] = rng.poisson(0.3, size=T)
    pooled[:, 25] = pooled[:, 24]                        # a duplicate column: rank 19 on PMd
    saved = drift.ARRAYS0
    drift.ARRAYS0 = arrays
    try:
        d = {"pooled": pooled, "session": {"bin_size": bin_size}}
        X_own, pca, own, report = drift.own_channel_pca(d, cal, [10, 15])
    finally:
        drift.ARRAYS0 = saved
    assert list(np.flatnonzero(own[:6])) == [0, 1, 2]
    assert report["M1"] == (3, 3)
    assert report["PMd"] == (20, 15)
    assert drift.pc_dims(pca) == [3, 15]
    Z = drift.pc_scores(X_own, pca)
    np.testing.assert_allclose(Z[cal].mean(0), 0, atol=1e-4)


def test_procrustes_map_recovers_a_rotation_but_not_a_shear():
    L0 = latents()
    q, _ = np.linalg.qr(np.random.default_rng(2).normal(size=(4, 4)))
    apply = drift.procrustes_map(L0, L0 @ q + 1.5)
    np.testing.assert_allclose(apply(L0 @ q + 1.5), L0, atol=1e-8)
    shear = np.eye(4)
    shear[0, 1] = 2.0
    residual = drift.procrustes_map(L0, L0 @ shear)(L0 @ shear) - L0
    assert np.abs(residual).max() > 0.1


def test_fit_pca_caps_k_at_the_channels_per_array_and_centres_on_the_given_rows():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(200, 20)) + 5
    arrays = np.array(["M1"] * 6 + ["PMd"] * 14)
    rows = np.zeros(200, bool)
    rows[:100] = True
    pca = drift.fit_pca(X, rows, arrays)
    assert drift.pc_dims(pca) == [6, 14]                 # M1 capped at its 6 channels; PMd 14 < 15
    Z = drift.pc_scores(X, pca)
    np.testing.assert_allclose(Z[:100].mean(0), 0, atol=1e-5)
    assert Z.shape == (200, 20)


def test_moment_match_equals_rezscoring_on_the_calibration_bins():
    rng = np.random.default_rng(3)
    Xd = rng.normal(2.0, 3.0, size=(300, 3))
    Xd[:, 2] = 0.0                                      # silent on day d
    cal = np.zeros(300, bool)
    cal[:50] = True
    mu0, sd0 = np.array([1.0, -1.0, 4.0]), np.array([0.5, 2.0, 1.0])
    out = drift.moment_match(Xd, cal, mu0, sd0)
    z_day0 = (out - mu0) / sd0                           # what a decoder z-scoring with day-0 statistics sees
    z_cal = (Xd[:, :2] - Xd[cal, :2].mean(0)) / Xd[cal, :2].std(0)
    np.testing.assert_allclose(z_day0[:, :2], z_cal, atol=1e-12)
    np.testing.assert_allclose(out[:, 2], 4.0)


def test_gather_gives_each_occurrence_its_own_resample_row():
    per_session = [np.arange(6) * 1.0, 100 + np.arange(6) * 1.0]      # 2 sessions, B = 3, n = 2
    draws = np.array([[0, 0], [1, 0], [1, 1]])
    np.testing.assert_allclose(drift.gather(per_session, draws), [[0, 1], [102, 3], [104, 105]])


def test_seed_matched_k_divides_per_seed_before_averaging():
    np.testing.assert_allclose(drift.seed_matched_k(np.array([[0.4], [0.3]]), np.array([[0.8], [0.3]])), [0.75])


@pytest.mark.parametrize("holds, testable, expected", [
    ({"Wiener": True, "Kalman": True, "GRU": True, "Transformer": False}, None, "supported"),
    ({"Wiener": True, "Kalman": False, "GRU": True, "Transformer": False}, None, "not supported"),
    ({"Wiener": True, "Kalman": True, "GRU": True, "Transformer": True},
     {"Wiener": True, "Kalman": False, "GRU": False, "Transformer": True}, "inconclusive (too few testable decoders)"),
    ({"Wiener": True, "Kalman": True, "GRU": True, "Transformer": False},
     {"Wiener": True, "Kalman": True, "GRU": False, "Transformer": True}, "not supported"),
])
def test_h4_rule_needs_three_of_four_testable_decoders(holds, testable, expected):
    if testable is None:
        testable = dict.fromkeys(holds, True)
    assert drift.decide_h4(holds, testable) == expected


@pytest.mark.parametrize("r_ci, drop_ci, below, expected", [
    ((0.55, 0.9), (0.10, 0.2), 0, "supported"),
    ((0.10, 0.45), (0.10, 0.2), 0, "not supported"),
    ((0.40, 0.70), (0.10, 0.2), 0, "inconclusive (CI straddles 0.5)"),
    ((0.55, 0.9), (0.05, 0.2), 0, "inconclusive (late-group drop CI lower bound <= 0.05 R²)"),
    ((0.55, 0.9), (0.10, 0.2), 4, "inconclusive (calibration budget too small to align)"),
    ((0.55, 0.9), (0.10, 0.2), 3, "supported"),        # 3 of 11 is not more than a third
])
def test_h5_rule_checks_the_gates_before_the_recovery_interval(r_ci, drop_ci, below, expected):
    assert drift.decide_h5(r_ci, drop_ci, below, 11) == expected


def test_window_rows_refuses_windows_past_the_session_edges():
    assert drift.window_rows(5, 100) is None
    assert drift.window_rows(60, 100) is None
    assert drift.window_rows(59, 100) is not None
    rows = drift.window_rows(10, 100)
    assert rows[0] == 0 and rows[-1] == 50 and len(rows) == 51
