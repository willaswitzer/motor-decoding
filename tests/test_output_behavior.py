"""Known-answer tests for items 22, 23, 37 (experiments/output_behavior.py; spec
docs/specs/output-behavior-v1.md), plus mutants the tests must catch."""
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "experiments"))
sys.path.insert(0, str(REPO))
import output_behavior as O

rng = np.random.default_rng(0)


def smooth_series(n):
    x = np.cumsum(rng.normal(size=(n, 2)), axis=0)
    return x - x.mean(0)


def test_lag_of_a_delayed_copy():
    trials = [np.arange(i * 200, i * 200 + 200) for i in range(6)]
    true = np.concatenate([smooth_series(200) for _ in trials])
    decoded = np.zeros_like(true)
    for b in trials:                                   # decoded[t] = true[t - 3] within each trial
        decoded[b[3:]] = true[b[:-3]]
    s = O.lag_sums(true, decoded, trials).sum(0)       # pooled over trials
    curve = O.corr_from_sums(s)                        # [lags, axes]
    assert O.lag_of(curve[:, 0]) == 3 and O.lag_of(curve[:, 1]) == 3     # positive = decoder lags
    # Mutant: a sign flip would report -3.
    assert O.lag_of(curve[::-1, 0]) == -3


def test_pairs_never_cross_trial_boundaries():
    trials = [np.arange(0, 10), np.arange(10, 20)]
    true = np.arange(20, dtype=float)[:, None].repeat(2, 1)
    s = O.lag_sums(true, true, trials, max_lag=2)
    # At lag +2 each 10-bin trial contributes 8 pairs (not 9 or 10, as pairs across the boundary would).
    assert s[0, 4, 0, 0] == 8 and s[1, 4, 0, 0] == 8


def test_gain_is_decoded_on_true():
    trials = [np.arange(0, 500)]
    true = rng.normal(scale=20, size=(500, 2))
    decoded = 0.7 * true + rng.normal(scale=5, size=(500, 2))
    slope = O.slope_from_sums(O.reg_sums(true, decoded, trials).sum(0))
    assert np.allclose(slope, 0.7, atol=0.05)
    # Mutant: true regressed on decoded gives a slope above 1 / 0.7 * shrinkage, clearly not 0.7.
    flipped = O.slope_from_sums(O.reg_sums(decoded, true, trials).sum(0))
    assert np.all(flipped > 1.1)


def test_hold_rms():
    trials = [np.arange(0, 50)]
    s = O.rms_sums(np.zeros((50, 2)), trials)
    assert s[0, 0] == 50 and s[0, 1] == 0.0
    s = O.rms_sums(np.full((50, 2), 3.0), trials)
    assert np.isclose(np.sqrt(s[0, 1] / s[0, 0]), np.sqrt(18.0))
