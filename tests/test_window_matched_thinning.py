"""Tests for the post hoc window-matched thinning (experiments/window_matched_thinning.py):
in each pair the unit faster IN THE WINDOW is thinned to its partner's window rate, the
slower unit is untouched, and counts never grow. Real pairs and rates; no decoder.

Usage:  python -m pytest tests/test_window_matched_thinning.py -v -s
"""
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "experiments"))
sys.path.insert(0, str(REPO))
import unit_sets
import window_matched_thinning as wmt
from common import split_trials
from data import get_session, list_sessions


def test_window_rates_matched_and_slower_unit_untouched():
    session = get_session(list_sessions().path[0])
    spikes, bin_size = session["spikes"], session["bin_size"]
    train = split_trials(session["trial_ids"])[0]
    window = train & (np.linalg.norm(session["velocity"], axis=1) > wmt.MOVING)
    rates = spikes[window].mean(0) / bin_size
    pairs = unit_sets.unit_sets(session)["pairs"][0]
    m1, pmd = wmt.window_thinned(spikes, pairs, rates, 0)
    n_window = int(window.sum())
    assert np.all(m1 <= spikes[:, pairs[:, 0]]) and np.all(pmd <= spikes[:, pairs[:, 1]])
    for k, (u_m1, u_pmd) in enumerate(pairs):
        slow_unit, slow, fast = ((u_m1, m1[:, k], pmd[:, k]) if rates[u_m1] < rates[u_pmd]
                                 else (u_pmd, pmd[:, k], m1[:, k]))
        assert np.array_equal(slow, spikes[:, slow_unit])
        target = min(rates[u_m1], rates[u_pmd])
        noise = np.sqrt(target * bin_size / n_window) / bin_size
        assert abs(fast[window].mean() / bin_size - target) < 6 * noise + 1e-9
    ks, _, _ = wmt.log_rate_ks(m1, pmd, window, bin_size)
    print(f"\nwindow-rate KS after window-matched thinning (draw 0): {ks:.3f}")
    assert ks < 0.2
