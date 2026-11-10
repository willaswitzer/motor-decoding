"""Known-answer tests for the impulse-response measurement (experiments/impulse_response.py; spec
docs/specs/impulse-response-v1.md), on linear recurrences where the answer is known by hand, plus
mutants the tests must catch."""
import math
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "experiments"))
sys.path.insert(0, str(REPO))
import impulse_response as I


def linear_system(lam, w):
    """Scalar state h' = λ h + x·w, readout y = h (as a [B, 1] output)."""
    w = torch.tensor(w, dtype=torch.float32)

    def step(x, h):
        return lam * h + (x @ w)[:, None]
    return step, (lambda h: h)


@pytest.mark.parametrize("lam", [0.5, 0.8, 0.9, 0.97])
def test_decay_time_of_a_single_mode(lam):
    curve = lam ** np.arange(1501)
    tau, cens = I.decay_time(curve)
    assert not cens and tau == math.ceil(math.log(0.1) / math.log(lam))
    assert abs(I.implied_tau10(lam) - math.log(10) / -math.log(lam)) < 1e-12


def test_response_curves_pulse_each_unit_once():
    lam, w = 0.9, [1.0, 2.0, 0.5]
    step, readout = linear_system(lam, w)
    P, T = 2, 60
    h0 = torch.randn(P, 1)
    x_seq = torch.randn(P, T + 1, 3)                       # real-looking inputs; they cancel in Δ
    dh, dy, yc, _ = I.response_curves(step, readout, h0, x_seq, pulse=1.0)
    want = np.mean(w) * lam ** np.arange(T + 1)
    assert np.allclose(dh, want[None], rtol=1e-4, atol=1e-6)
    assert np.allclose(dy, want[None], rtol=1e-4, atol=1e-6)
    # Mutant: pulsing every unit at once would give sum(w) λ^τ, not the mean over units.
    assert not np.allclose(dy[0, 0], np.sum(w))
    # Mutant: a pulse held on every bin would not decay.
    assert dy[0, -1] < 0.01 * dy[0, 0]
    tau, cens = I.decay_time(dy.mean(0))
    assert not cens and tau == math.ceil(math.log(0.1) / math.log(lam))


def test_decay_is_measured_after_the_peak():
    lam = 0.9
    tt = np.arange(1501)
    curve = tt * lam ** tt                                  # starts at 0, peaks near τ = 9.5
    tau, cens = I.decay_time(curve)
    peak = curve.argmax()
    assert not cens and tau > peak and curve[tau] < 0.1 * curve[peak] <= curve[tau - 1]
    # Mutant: searching from the pulse would stop at τ = 0 (the curve starts below 10% of the peak).
    from_pulse = np.flatnonzero(curve < 0.1 * curve.max())[0]
    assert from_pulse == 0 and from_pulse != tau


def test_censoring_and_clean_vs_clean():
    tau, cens = I.decay_time(0.999 ** np.arange(1501))
    assert cens and tau == 1500                             # right-censored at the horizon
    with pytest.raises(ValueError):                         # mutant: clean compared with clean
        I.decay_time(np.zeros(1501))


def test_injection_points_respect_the_horizon():
    bins = [np.arange(100, 200), np.arange(900, 1000)]
    pts = I.injection_points(bins, n_bins=1700, horizon=1500)
    assert pts == [(0, 124), (0, 149), (0, 174)]            # the second trial's points do not fit
    assert len(I.injection_points(bins, n_bins=3000, horizon=1500)) == 6
