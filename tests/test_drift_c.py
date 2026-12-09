"""Unit tests for Experiment E-C's own rules (experiments/drift_c.py; spec docs/specs/experiment-e-c-v1.md):
the windows rule, the four groups, the 13-trial capped calibration, and the session lists the spec names
(from the committed metadata table, checks/e_c_session_metadata.json). No decoding."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "experiments"))
import drift_c

METADATA = REPO / "checks" / "e_c_session_metadata.json"


def test_window_keeps_m_bounds_with_three_sessions():
    bounds, how = drift_c.window((14, 32), [19, 20, 28, 29, 61])
    assert bounds == (14, 32)
    assert how == "M's bounds"


def test_window_shifts_with_fewer_than_three_sessions():
    bounds, how = drift_c.window((462, 508), [19, 20, 28, 29, 500, 501, 522, 524, 634])
    assert bounds == (500, 546)
    assert how.startswith("shifted")


def test_window_with_no_session_after_the_bound():
    bounds, _ = drift_c.window((462, 508), [19, 20, 28])
    assert bounds is None


def test_groups():
    early, late = (14, 32), (522, 568)
    assert drift_c.group_of(19, early, late) == "early"
    assert drift_c.group_of(61, early, late) == "middle"
    assert drift_c.group_of(532, early, late) == "late"
    assert drift_c.group_of(634, early, late) == "beyond"
    with pytest.raises(ValueError):
        drift_c.group_of(5, early, late)


def test_metadata_table_gives_the_spec_windows():
    record = json.loads(METADATA.read_text())
    sessions = record["sessions"]
    assert len(sessions) == 53
    days = []
    names = []
    for row in sessions[1:]:
        days.append(row["day"])
        names.append("ses-CO-" + row["session"])
    early, _ = drift_c.window(drift_c.EARLY_M, days)
    late, _ = drift_c.window(drift_c.LATE_M, days)
    assert early == (14, 32)
    assert late == (522, 568)
    groups = {"early": [], "middle": [], "late": [], "beyond": []}
    for name, day in zip(names, days):
        groups[drift_c.group_of(day, early, late)].append(name)
    assert groups["early"] == drift_c.EXPECTED_EARLY
    assert groups["late"] == drift_c.EXPECTED_LATE
    assert len(groups["middle"]) == drift_c.EXPECTED_MIDDLE
    assert len(groups["beyond"]) == drift_c.EXPECTED_BEYOND


def synthetic_day(n_trials, bins_per_trial=5):
    trial_ids = np.repeat(np.arange(n_trials), bins_per_trial)
    train = trial_ids < int(round(0.7 * n_trials))
    return {"session": {"trial_ids": trial_ids}, "train": train}


def test_capped_calibration_takes_the_first_13_training_trials():
    d = synthetic_day(1000)
    ids, mask, n_train = drift_c.calibration_capped(d, 13)
    assert n_train == 700
    assert ids == list(range(13))
    assert int(mask.sum()) == 13 * 5


def test_capped_calibration_keeps_a_smaller_budget():
    d = synthetic_day(80)
    ids, _, n_train = drift_c.calibration_capped(d, 13)
    assert n_train == 56
    assert len(ids) == 5
