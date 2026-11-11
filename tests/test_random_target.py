"""Known-answer tests for item 28's reach structure and templates (experiments/random_target.py;
spec docs/specs/item28-random-target-v2.md, "Baselines")."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "experiments"))
sys.path.insert(0, str(REPO))
import random_target as rt

BIN = 0.02


def toy_session():
    """Two rewarded trials of 20 bins each (trial 0: bins 0-19, go cues at bins 2 and 10; trial 1:
    bins 20-39, no go-cue time), plus 5 unrewarded bins. The cursor moves +x at 1 cm per bin from
    each go bin."""
    n = 45
    t = np.arange(n) * BIN + BIN / 2                       # bin centers
    trial_ids = np.full(n, -1, np.int32)
    trial_ids[0:20] = 0
    trial_ids[20:40] = 1
    position = np.zeros((n, 2), np.float32)
    position[2:10, 0] = np.arange(8)                        # reach 1: 0 -> 8 cm at bin 10
    position[10:20, 0] = 8 + 0.5 * np.arange(10)            # reach 2: from 8 cm, 0.5 cm per bin
    velocity = np.zeros((n, 2), np.float32)
    velocity[2:10, 0] = 50.0
    velocity[10:20, 0] = 25.0
    trials = pd.DataFrame({"go_cue_time_array": [np.array([2 * BIN + 0.001, 10 * BIN + 0.005, np.nan]),
                                                 np.array([np.nan, np.nan])],
                           "result": ["R", "R"]}, index=[0, 1])
    return {"t": t, "bin_size": BIN, "trial_ids": trial_ids, "position": position, "velocity": velocity,
            "trials": trials}


def test_reach_table_splits_trials_at_go_bins_and_skips_trials_without_cues():
    table = rt.reach_table(toy_session())
    reaches = table[0]["reaches"]
    assert [r["go_bin"] for r in reaches] == [2, 10]
    assert list(reaches[0]["bins"]) == list(range(2, 10))
    assert list(reaches[1]["bins"]) == list(range(10, 20))
    np.testing.assert_allclose(reaches[0]["d"], [8.0, 0.0])            # position at the next go bin - at its own
    np.testing.assert_allclose(reaches[1]["d"], [4.5, 0.0])            # last reach: to the trial's last bin
    assert table[1]["reaches"] == []


def test_speed_template_is_the_mean_velocity_by_offset_with_coverage():
    s = toy_session()
    table = rt.reach_table(s)
    template = rt.build_speed_template(s["velocity"], table, [0, 1])
    # 2 reaches: offsets 0-7 are covered by both (mean of 50 and 25), 8-9 by reach 2 only (1 of 2 = coverage 0.5).
    for offset in range(8):
        np.testing.assert_allclose(template[offset], [37.5, 0.0])
    np.testing.assert_allclose(template[9], [25.0, 0.0])
    assert sorted(template) == list(range(10))


def test_oracle_profile_scales_by_reach_displacement():
    s = toy_session()
    table = rt.reach_table(s)
    profile = rt.build_oracle_profile(s["velocity"], table, [0])
    # reach 1: v·d/|d|² = 50*8/64 = 6.25; reach 2: 25*4.5/20.25 = 1.2346
    np.testing.assert_allclose(profile[0], (6.25 + 25 * 4.5 / 4.5 ** 2) / 2)
    prediction = rt.predict_template("oracle", profile, table, [0], 45)
    np.testing.assert_allclose(prediction[2], profile[0] * np.array([8.0, 0.0]), rtol=1e-6)
    np.testing.assert_allclose(prediction[10], profile[0] * np.array([4.5, 0.0]), rtol=1e-6)


def test_oracle_profile_ignores_reaches_shorter_than_the_minimum_distance():
    s = toy_session()
    s["position"][10:20, 0] = 8.0 + 0.01 * np.arange(10)            # reach 2 moves 0.09 cm
    table = rt.reach_table(s)
    profile = rt.build_oracle_profile(s["velocity"], table, [0])
    np.testing.assert_allclose(profile[0], 6.25)                      # reach 1 alone
    assert sorted(profile) == list(range(8))


def test_templates_predict_zero_before_the_first_go_bin_and_on_trials_without_cues():
    s = toy_session()
    table = rt.reach_table(s)
    template = rt.build_speed_template(s["velocity"], table, [0])
    prediction = rt.predict_template("speed", template, table, [0, 1], 45)
    assert np.all(prediction[:2] == 0)                                 # before trial 0's first go bin
    assert np.all(prediction[20:] == 0)                                # trial 1: no go cue; and outside trials
    np.testing.assert_allclose(prediction[2], [37.5, 0.0])


def test_template_uses_training_trials_only():
    s = toy_session()
    table = rt.reach_table(s)
    with_both = rt.build_speed_template(s["velocity"], table, [0])
    s["velocity"][20:40] = 1e6                                         # trial 1 (not in the training ids) changes
    assert rt.build_speed_template(s["velocity"], rt.reach_table(s), [0]).keys() == with_both.keys()
    for offset in with_both:
        np.testing.assert_allclose(rt.build_speed_template(s["velocity"], rt.reach_table(s), [0])[offset],
                                   with_both[offset])


@pytest.mark.parametrize("values, expected", [([{"GRU": .6, "Transformer": .5, "Wiener": .4, "Kalman": .3}], True),
                                              ([{"GRU": .6, "Transformer": .39, "Wiener": .4, "Kalman": .3}], False)])
def test_ranking_rule_needs_both_deep_above_both_linear(values, expected):
    assert rt.deep_beats_linear_every_fold(values) is expected
