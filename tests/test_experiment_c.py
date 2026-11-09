"""Known-answer tests for experiments/experiment_c_area2.py helpers (H7). Synthetic data,
plus the onset-bin mapping on the real session's bin grid.

Usage:  python -m pytest tests/test_experiment_c.py -v -s
"""
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "experiments"))
sys.path.insert(0, str(REPO))
import area2_data
import experiment_c_area2 as c


def test_matching_recovers_known_pairs_and_applies_the_caliper():
    rng = np.random.default_rng(0)
    b = rng.standard_normal((40, 4))
    a_close = b[:25] + 0.01 * rng.standard_normal((25, 4))          # 25 near-copies
    a_far = 10 + rng.standard_normal((10, 4))                        # 10 far away
    a = np.vstack([a_close, a_far])
    ia, ib, d = c.match_pairs(a, b)
    pairs = dict(zip(ia, ib))
    assert all(pairs.get(i) == i for i in range(25))                 # each near-copy matched to its source
    assert not any(i >= 25 for i in ia)                              # far rows exceed the caliper
    assert (d <= c.CALIPER).all()


def test_balanced_accuracy_known_answer():
    truth = np.array([1] * 30 + [0] * 70)
    correct = np.array([1.0] * 30 + [0.0] * 70)                      # all of class 1 right, all of 0 wrong
    point, low, high = c.balanced_accuracy_ci(truth, correct, n_resamples=200)
    assert point == 0.5 and low == 0.5 and high == 0.5


def test_onset_bin_contains_the_onset_time():
    s = area2_data.get_session()
    half = s["bin_size"] / 2
    for time_s in [s["t"][100] - half, s["t"][100], s["t"][100] + half - 1e-6, s["t"][5000] + 0.004]:
        b = c.onset_bin(s, time_s)
        assert s["t"][b] - half <= time_s < s["t"][b] + half
