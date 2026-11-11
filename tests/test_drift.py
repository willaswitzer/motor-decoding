"""Known-answer tests for Experiment E's alignment, normalization, bootstrap and decision code
(experiments/drift.py; spec docs/specs/experiment-e-drift-v1.md)."""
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
