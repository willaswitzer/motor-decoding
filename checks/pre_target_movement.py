"""Descriptive check for Figure 1(e, f)'s caption (Willa, 2026-11-09): what the movement
before target onset is, and how much of it enters the all-bins R².

On monkey M's Experiment A test block (day 0, bin-end labels):
  - for each test trial, the cursor's distance from the screen centre (the origin) at the
    trial's first bin and at target onset, and the previous trial's target direction;
  - the test bins above 10 cm/s, how many precede their trial's go cue, and how many of
    those also precede target onset (i.e. fall before any target is shown).
Reads only the NWB file through data.py; nothing is fit.

Usage:  python checks/pre_target_movement.py   # writes checks/pre_target_movement.json
"""
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "experiments"))
from common import split_trials
from data import get_session, list_sessions

OUT = REPO / "checks" / "pre_target_movement.json"
EXAMPLE_TRIAL = 230          # Figure 1(e, f), results/example_trial.json


def main():
    s = get_session(list_sessions().path[0])
    tr, t, ids, pos = s["trials"], s["t"], s["trial_ids"], s["position"]
    test = split_trials(ids)[2]
    speed = np.hypot(*s["velocity"].T)
    event = lambda col: np.array([tr.loc[i, col] if i >= 0 else np.nan for i in ids])
    go, onset = event("go_cue_time"), event("target_on_time")
    fast = test & (speed > 10)
    pre_go, pre_onset = fast & (t < go), fast & (t < onset)

    trials = [int(i) for i in np.unique(ids[test])]
    start = {i: float(np.hypot(*pos[np.flatnonzero(ids == i)[0]])) for i in trials}
    at_onset = {i: float(np.hypot(*pos[np.searchsorted(t, tr.loc[i, "target_on_time"])])) for i in trials}
    first = np.flatnonzero(ids == EXAMPLE_TRIAL)[0]
    prev = tr.loc[:EXAMPLE_TRIAL - 1]
    prev = prev[prev.result == "R"].iloc[-1]
    out = {
        "test_block": {
            "n_trials": len(trials),
            "start_distance_cm": {"median": float(np.median(list(start.values()))), "min": min(start.values()),
                                  "max": max(start.values())},
            "distance_at_target_onset_cm": {"median": float(np.median(list(at_onset.values()))),
                                            "max": max(at_onset.values())},
            "bins_above_10cms": int(fast.sum()),
            "of_which_before_go_cue": int(pre_go.sum()),
            "fraction_before_go_cue": float(pre_go.sum() / fast.sum()),
            "of_those_also_before_target_onset": int(pre_onset.sum()),
        },
        "example_trial": {
            "trial": EXAMPLE_TRIAL, "start_position_cm": [float(v) for v in pos[first]],
            "previous_rewarded_trial": int(prev.name), "previous_target_dir_rad": float(prev.target_dir),
            "target_dir_rad": float(tr.loc[EXAMPLE_TRIAL, "target_dir"]),
        },
    }
    OUT.write_text(json.dumps(out, indent=2) + "\n")
    b = out["test_block"]
    print(f"{b['of_which_before_go_cue']}/{b['bins_above_10cms']} fast test bins before the go cue "
          f"({b['fraction_before_go_cue']:.1%}); {b['of_those_also_before_target_onset']} of them before target onset; "
          f"start {b['start_distance_cm']['median']:.1f} cm from centre (median), at onset <= {b['distance_at_target_onset_cm']['max']:.2f} cm")


if __name__ == "__main__":
    main()
