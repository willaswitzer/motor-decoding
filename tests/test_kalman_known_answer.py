"""Known-answer test for decoders/linear.py::KalmanDecoder (phase-1 review, question 2).

Data are simulated from a known linear-Gaussian model with a position/velocity/acceleration
state (Wu et al. 2006's state), at a realistic scale: N_UNITS units, 20 ms bins,
N_TRAIN training and N_TEST test bins. The reference is the Kalman filter run with the TRUE
generating parameters (A, Q, H, R), the best a linear-Gaussian decoder can do on these data.
Our decoder, fit by least squares on the training bins, must come within TOLERANCE of the
true-parameter filter's test R² on velocity. It cannot match exactly: it estimates its
parameters, and it builds acceleration from velocity by finite differences (np.gradient),
which approximates the simulated acceleration. TOLERANCE was fixed before the first run.

Usage:  python -m pytest tests/test_kalman_known_answer.py -v -s
"""
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "experiments"))
sys.path.insert(0, str(REPO))
from common import metrics
from decoders import KalmanDecoder

SEED = 0
N_UNITS = 100
N_TRAIN = 30000
N_TEST = 8000
BIN = 0.02                 # s
TOLERANCE = 0.03           # R² below the true-parameter filter that is still a pass
# SD of each unit's noise, relative to tuning of SD ~1. Chosen so the true-parameter filter
# scores ~0.72 test R², in the range real decoders reach here (noise 1 gave 0.9995: too easy
# to discriminate; probed 5 / 10 / 20 / 40 -> 0.99 / 0.97 / 0.90 / 0.72).
OBSERVATION_NOISE = 40.0


def simulate(rng):
    """State [T, 6] = (px, py, vx, vy, ax, ay) from a damped PVA process; observations
    [T, N] = H state + Gaussian noise. Returns (state, observations, A, Q, H, R)."""
    n_bins = N_TRAIN + N_TEST
    A = np.eye(6)
    for axis in range(2):
        position, velocity, acceleration = axis, 2 + axis, 4 + axis
        A[position, position] = 0.999          # weak pull to the center keeps position bounded
        A[position, velocity] = BIN
        A[velocity, velocity] = 0.98
        A[velocity, acceleration] = BIN
        A[acceleration, acceleration] = 0.9
    Q = np.diag([1e-6, 1e-6, 1e-4, 1e-4, 4.0, 4.0])
    state = np.zeros((n_bins, 6))
    for t in range(1, n_bins):
        state[t] = A @ state[t - 1] + rng.multivariate_normal(np.zeros(6), Q)
    # Tuning: each unit is a random linear function of the standardized state.
    H = rng.normal(size=(N_UNITS, 6)) / state.std(0)
    R = np.diag(np.full(N_UNITS, OBSERVATION_NOISE ** 2))
    observations = state @ H.T + rng.normal(scale=OBSERVATION_NOISE, size=(n_bins, N_UNITS))
    return state, observations, A, Q, H, R


def true_parameter_filter(observations, A, Q, H, R):
    """Standard (time-varying) Kalman filter with the generating parameters; returns the
    filtered state [T, 6]."""
    estimate = np.zeros(6)
    covariance = Q.copy()
    filtered = np.zeros((len(observations), 6))
    R_inverse = np.linalg.inv(R)
    for t in range(len(observations)):
        predicted = A @ estimate
        predicted_covariance = A @ covariance @ A.T + Q
        # Information form of the update (N_UNITS >> 6).
        covariance = np.linalg.inv(np.linalg.inv(predicted_covariance) + H.T @ R_inverse @ H)
        estimate = predicted + covariance @ H.T @ R_inverse @ (observations[t] - H @ predicted)
        filtered[t] = estimate
    return filtered


def test_fitted_kalman_approaches_the_true_parameter_filter():
    rng = np.random.default_rng(SEED)
    state, observations, A, Q, H, R = simulate(rng)
    velocity = state[:, 2:4]
    position = state[:, 0:2]
    train = np.zeros(len(state), bool)
    train[:N_TRAIN] = True
    test = ~train

    true_r2 = metrics(velocity[test], true_parameter_filter(observations, A, Q, H, R)[test, 2:4])["r2"]
    decoder = KalmanDecoder(state="pva", lag=0, q_scale=1.0, r_shrink=0.0).fit(
        observations.astype(np.float32), velocity, train, position=position, bin_size=BIN)
    fitted_r2 = metrics(velocity[test], decoder.predict(observations.astype(np.float32), rows=test))["r2"]
    print(f"\ntrue-parameter filter test R² {true_r2:.4f}; fitted KalmanDecoder {fitted_r2:.4f}; "
          f"gap {true_r2 - fitted_r2:+.4f} (tolerance {TOLERANCE})")
    assert 0.3 < true_r2 < 0.98          # the simulation is neither trivial nor hopeless
    assert fitted_r2 > true_r2 - TOLERANCE


CONVERGENCE_TRAIN = 120000
CONVERGENCE_TOLERANCE = 0.01


def test_fitted_kalman_converges_to_the_true_parameter_filter_with_more_data(monkeypatch):
    """With 4x the training bins the estimation error should mostly vanish: a gap that does
    not shrink would point to an implementation error rather than finite-sample noise."""
    monkeypatch.setattr(sys.modules[__name__], "N_TRAIN", CONVERGENCE_TRAIN)
    rng = np.random.default_rng(SEED)
    state, observations, A, Q, H, R = simulate(rng)
    velocity = state[:, 2:4]
    train = np.zeros(len(state), bool)
    train[:CONVERGENCE_TRAIN] = True
    test = ~train
    true_r2 = metrics(velocity[test], true_parameter_filter(observations, A, Q, H, R)[test, 2:4])["r2"]
    decoder = KalmanDecoder(state="pva", lag=0, q_scale=1.0, r_shrink=0.0).fit(
        observations.astype(np.float32), velocity, train, position=state[:, 0:2], bin_size=BIN)
    fitted_r2 = metrics(velocity[test], decoder.predict(observations.astype(np.float32), rows=test))["r2"]
    print(f"\n{CONVERGENCE_TRAIN} training bins: true {true_r2:.4f}, fitted {fitted_r2:.4f}, gap {true_r2 - fitted_r2:+.4f}")
    assert fitted_r2 > true_r2 - CONVERGENCE_TOLERANCE
