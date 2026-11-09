"""Known-answer tests for experiments/dynamics.py (Experiment B, B1-B2), synthetic data only.

Usage:  python -m pytest tests/test_dynamics.py -v -s
"""
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "experiments"))
import dynamics


def rotating_states(omega=2.0, n_conditions=8, n_times=20, dt=0.02, k=6, seed=0, noise=0.0):
    """X [C, T, k]: conditions start on a circle and rotate at omega rad/s in the first
    plane (exactly skew-symmetric dynamics), with a slowly decaying second plane."""
    rng = np.random.default_rng(seed)
    A = np.zeros((k, k))
    A[0, 1], A[1, 0] = -omega, omega
    A[2, 2] = A[3, 3] = -1.0
    step = np.eye(k) + dt * A                    # Euler: a near-rotation
    X = np.zeros((n_conditions, n_times, k))
    for c in range(n_conditions):
        angle = 2 * np.pi * c / n_conditions
        X[c, 0] = [np.cos(angle), np.sin(angle), 0.3 * np.cos(2 * angle), 0.3 * np.sin(2 * angle), 0.0, 0.0]
        for t in range(1, n_times):
            X[c, t] = step @ X[c, t - 1]
    return X + noise * rng.standard_normal(X.shape)


def test_jpca_recovers_a_known_rotation():
    X = rotating_states(omega=2 * np.pi * 1.5)              # 1.5 Hz
    out = dynamics.jpca(X, bin_s=0.02)
    print(f"\nrotation: share {out['rotational_share']:.3f}, frequency {out['frequency_hz']:.2f} Hz (true 1.5)")
    assert out["rotational_share"] > 0.9
    assert abs(out["frequency_hz"] - 1.5) < 0.1
    # The plane found is the rotating one (first two axes).
    assert np.linalg.norm(out["plane"][:2]) > 0.99


def test_jpca_finds_little_rotation_in_pure_decay():
    rng = np.random.default_rng(1)
    X = np.zeros((8, 20, 6))
    X[:, 0] = rng.standard_normal((8, 6))
    for t in range(1, 20):
        X[:, t] = 0.95 * X[:, t - 1]
    out = dynamics.jpca(X, bin_s=0.02)
    print(f"\npure decay: rotational share {out['rotational_share']:.3f}")
    assert out["rotational_share"] < 0.1


def test_pca_variance_known_answer():
    rng = np.random.default_rng(2)
    T, N, C = 10, 20, 8
    basis = np.linalg.qr(rng.standard_normal((N, N)))[0]
    scores = rng.standard_normal((T * C, 3)) * [3.0, 2.0, 1.0]
    flat = scores @ basis[:3]
    D = flat.reshape(T, C, N).transpose(0, 2, 1)
    curve = dynamics.pca_variance(D)
    assert np.isclose(curve[2], 1.0) and curve[0] < curve[1] < curve[2]


def test_soft_normalize_centres_conditions():
    rng = np.random.default_rng(3)
    D = rng.random((10, 5, 8)) * 50
    Z = dynamics.soft_normalize(D)
    assert np.allclose(Z.mean(axis=2), 0)


def test_tme_surrogates_match_the_marginal_second_moments():
    """Average mode second moments over many surrogates equal the data's (relative error
    < 5% in Frobenius norm), for a tensor with structure in all three modes."""
    rng = np.random.default_rng(4)
    T, N, C = 8, 12, 6
    D = np.einsum("ti,nj,ck,ijk->tnc", rng.standard_normal((T, T)), rng.standard_normal((N, N)),
                  rng.standard_normal((C, C)), rng.standard_normal((T, N, C)))
    model = dynamics.tme_fit(D)
    targets = dynamics.mode_moments(D)
    sums = [np.zeros_like(t) for t in targets]
    n = 2000
    for _ in range(n):
        for k, m in enumerate(dynamics.mode_moments(dynamics.tme_sample(model, rng))):
            sums[k] += m
    errors = [np.linalg.norm(s / n - t) / np.linalg.norm(t) for s, t in zip(sums, targets)]
    print(f"\nTME relative moment errors (T, N, C): {np.round(errors, 4)}")
    assert max(errors) < 0.05


def test_tme_handles_rank_deficient_modes():
    """As in Experiment B: more units than time x condition samples, and the cross-condition
    mean removed (condition mode rank C - 1). Surrogates must still match all three mode
    second moments (< 5%) and keep the cross-condition mean at zero."""
    rng = np.random.default_rng(5)
    T, N, C = 10, 100, 8
    D = rng.standard_normal((T, N, C)) @ np.diag(np.linspace(2, 0.5, C))
    D = np.einsum("ti,nj,ijc->tnc", rng.standard_normal((T, T)), rng.standard_normal((N, 20)) @ rng.standard_normal((20, N)) / 5, D)
    D = D - D.mean(axis=2, keepdims=True)
    model = dynamics.tme_fit(D)
    targets = dynamics.mode_moments(D)
    sums = [np.zeros_like(t) for t in targets]
    n = 1000
    for _ in range(n):
        S = dynamics.tme_sample(model, rng)
        assert np.allclose(S.mean(axis=2), 0, atol=1e-8)
        for k, m in enumerate(dynamics.mode_moments(S)):
            sums[k] += m
    errors = [np.linalg.norm(s / n - t) / np.linalg.norm(t) for s, t in zip(sums, targets)]
    print(f"\nrank-deficient TME relative moment errors (T, N, C): {np.round(errors, 4)}")
    assert max(errors) < 0.05


def test_tme_expected_moments_are_exact_on_rank_deficient_data():
    """The fitted model's exact expected moments equal the data's (to 1e-6), including a
    centred condition mode and more units than samples."""
    rng = np.random.default_rng(6)
    D = rng.standard_normal((10, 100, 8)) * np.linspace(0.2, 3, 100)[None, :, None]
    D = D - D.mean(axis=2, keepdims=True)
    errors = dynamics.tme_moment_errors(D, dynamics.tme_fit(D))
    print(f"\nexact expected-moment errors: {errors}")
    assert max(errors) < 1e-6
