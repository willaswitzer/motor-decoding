"""D-TC: the descriptive field dropped_among_active in results/dtc_selection.json, rebuilt here
independently of experiments/dtc.py's train stage (decision log 2026-12-10, D-TC deviation 3).

For each variant: the dropped channels that pass the 0.5 Hz filter on the Experiment A training bins,
in channel-number order. Expected: all channels -> [], without duplicates -> [24, 31] (both checked).
Read-only.

Usage:  python -m pytest tests/test_dtc_dropped_among_active.py -v
"""
import json
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "experiments"))
sys.path.insert(0, str(REPO))

SELECTION = REPO / "results" / "dtc_selection.json"
EXPECTED = {"all channels": [], "without duplicates (rule 13)": [24, 31]}

pytestmark = pytest.mark.skipif(not SELECTION.exists(), reason="D-TC has not been run")


def test_dropped_among_active_matches_independent_rebuild():
    import channel_loss_random as h1
    import dtc
    from common import split_trials
    from decoders import active_units

    sel = json.loads(SELECTION.read_text())
    session = dtc.load_session()
    train = split_trials(session["trial_ids"])[0]
    active = active_units(session["spikes"], train, session["bin_size"], h1.MIN_RATE_HZ)
    assert active.shape == (96,) and active.dtype == bool
    checked = 0
    for variant, expected in EXPECTED.items():
        entry = sel["variants"][variant]
        rebuilt = [int(c) for c in entry["dropped"] if active[c]]
        assert rebuilt == expected
        assert entry["dropped_among_active"] == rebuilt
        assert entry["n_channels"] == int(active.sum()) - len(rebuilt)
        checked += 1
    assert checked == 2
