"""Gates for the template baselines (experiments/template_baseline.py), on synthetic trials.

Checks the pre-registered rule (decision log, 2026-11-08): onset definition, training
trials only, the half-coverage window with zero outside it, go-cue alignment for the fair
template, and a known answer.

Usage:  python -m pytest tests/test_template_baseline.py -v -s
"""
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "experiments"))
sys.path.insert(0, str(REPO))
import template_baseline as template

REACH_LENGTH = 6
PROFILE = np.array([[0, 0], [1, 0], [4, 1], [6, 2], [3, 1], [0, 0]], dtype=np.float32)


def make_trials(n_trials, go_offsets, reach_delays, target=0, trial_length=12, gap=3):
    """
    Synthetic session pieces: velocity [T, 2] and a trial table. Trial i lasts trial_length
    bins; its go cue is go_offsets[i] bins after its start; PROFILE starts reach_delays[i]
    bins after the go cue; velocity is zero elsewhere.
    """
    n_bins = n_trials * (trial_length + gap)
    velocity = np.zeros((n_bins, 2), dtype=np.float32)
    table = {}
    for index in range(n_trials):
        start = index * (trial_length + gap)
        go_bin = start + go_offsets[index]
        reach_start = go_bin + reach_delays[index]
        velocity[reach_start:reach_start + REACH_LENGTH] = PROFILE
        table[index] = {"bins": np.arange(start, start + trial_length), "target": target, "go_bin": go_bin}
    return velocity, table


def test_onset_is_first_bin_after_go_above_fraction_of_peak():
    velocity, table = make_trials(1, go_offsets=[2], reach_delays=[3])
    # A fast bin BEFORE the go cue must be ignored.
    velocity[table[0]["go_bin"] - 1] = [50.0, 0.0]
    onset, found = template.movement_onset_bin(velocity, table[0])
    speeds = np.linalg.norm(PROFILE, axis=1)
    first_above = int(np.flatnonzero(speeds > template.ONSET_FRACTION * speeds.max())[0])
    expected = table[0]["go_bin"] + 3 + first_above
    print(f"\nonset bin {onset} (expected {expected}), found {found}")
    assert found and onset == expected


def test_onset_falls_back_to_go_cue_when_nothing_moves():
    velocity, table = make_trials(1, go_offsets=[2], reach_delays=[3])
    velocity[:] = 0.0
    velocity[table[0]["go_bin"]] = [0.0, 0.0]
    onset, found = template.movement_onset_bin(velocity, table[0])
    # Zero speed everywhere: no bin exceeds 15% of a zero peak.
    assert not found and onset == table[0]["go_bin"]


def test_known_answer_identical_reaches_give_r2_one():
    velocity, table = make_trials(4, go_offsets=[2, 3, 2, 4], reach_delays=[3, 1, 2, 2])
    aligned, n_fallbacks = template.alignment_bins(table, velocity, "oracle")
    templates = template.build_templates(velocity, table, aligned, train_ids=[0, 1, 2])
    prediction = template.predict(templates, table, aligned, [3], len(velocity))
    test = np.zeros(len(velocity), bool)
    test[table[3]["bins"]] = True
    r2 = template.score(velocity, prediction, test)["clean"]["r2"]
    print(f"\noracle on identical reaches with different reaction times: R² {r2:.6f}, fallbacks {n_fallbacks}")
    assert n_fallbacks == 0
    assert abs(r2 - 1.0) < 1e-6


def test_templates_use_training_trials_only():
    velocity, table = make_trials(4, go_offsets=[2, 2, 2, 2], reach_delays=[2, 2, 2, 2])
    aligned, _ = template.alignment_bins(table, velocity, "fair")
    clean = template.build_templates(velocity, table, aligned, train_ids=[0, 1, 2])
    # Corrupt the test trial's velocity: the templates must not change.
    corrupted = velocity.copy()
    corrupted[table[3]["bins"]] = np.nan
    from_corrupted = template.build_templates(corrupted, table, aligned, train_ids=[0, 1, 2])
    for offset in clean[0]:
        assert np.array_equal(clean[0][offset], from_corrupted[0][offset])


def test_fair_prediction_ignores_test_kinematics_and_oracle_does_not():
    velocity, table = make_trials(4, go_offsets=[2, 2, 2, 2], reach_delays=[2, 2, 2, 2])
    shifted = velocity.copy()
    # The test trial reaches 2 bins later than the training trials.
    test_bins = table[3]["bins"]
    shifted[test_bins] = 0.0
    shifted[table[3]["go_bin"] + 4:table[3]["go_bin"] + 4 + REACH_LENGTH] = PROFILE
    predictions = {}
    for name, kinematics in [("original", velocity), ("shifted", shifted)]:
        for variant in ["fair", "oracle"]:
            aligned, _ = template.alignment_bins(table, kinematics, variant)
            templates = template.build_templates(kinematics, table, aligned, train_ids=[0, 1, 2])
            predictions[(name, variant)] = template.predict(templates, table, aligned, [3], len(velocity))
    fair_same = np.array_equal(predictions[("original", "fair")], predictions[("shifted", "fair")])
    oracle_same = np.array_equal(predictions[("original", "oracle")], predictions[("shifted", "oracle")])
    print(f"\nfair prediction unchanged by test kinematics: {fair_same}; oracle unchanged: {oracle_same}")
    assert fair_same
    assert not oracle_same


def test_window_needs_half_coverage_and_predicts_zero_outside():
    # Four training trials; only one is long enough to reach offset +9 from its go cue.
    velocity, table = make_trials(5, go_offsets=[2, 2, 2, 2, 2], reach_delays=[2, 2, 2, 2, 2])
    for trial_id in [0, 1, 2]:
        table[trial_id]["bins"] = table[trial_id]["bins"][:9]
    aligned, _ = template.alignment_bins(table, velocity, "fair")
    templates = template.build_templates(velocity, table, aligned, train_ids=[0, 1, 2, 3])
    offsets = sorted(templates[0])
    print(f"\ntemplate offsets kept: {offsets[0]} to {offsets[-1]}")
    # Offsets reached by 1 of 4 trials (25% < 50%) are dropped.
    assert max(offsets) == 9 - 1 - 2
    prediction = template.predict(templates, table, aligned, [4], len(velocity))
    beyond = table[4]["bins"][table[4]["bins"] - aligned[4] > max(offsets)]
    assert len(beyond) > 0
    assert np.all(prediction[beyond] == 0.0)


def test_movement_only_subset_with_too_few_bins_gets_no_metrics():
    velocity, table = make_trials(2, go_offsets=[2, 2], reach_delays=[2, 2])
    # Scale the second reach so the two fast bins differ (identical bins have zero variance).
    velocity[table[1]["bins"]] *= 1.5
    test = np.zeros(len(velocity), bool)
    test[table[0]["bins"]] = True
    test[table[1]["bins"]] = True
    scores = template.score(velocity, velocity, test)
    # Neither reach exceeds 10 cm/s (peak 6.3 and 9.5), so that subset is empty; one bin per
    # reach exceeds 5 cm/s, so the two test trials give a 2-bin subset.
    print(f"\nscored subsets: {sorted(scores)}; clean bins {scores['clean']['n_bins']}")
    assert "moving_above_10cms" not in scores
    assert "moving_above_5cms" in scores and scores["moving_above_5cms"]["n_bins"] >= 2


def test_fair_template_is_zero_before_the_go_bin_and_the_template_from_it():
    velocity, table = make_trials(4, go_offsets=[3, 3, 3, 3], reach_delays=[2, 2, 2, 2])
    # Give every trial nonzero velocity just before and at its go bin, so both sides of the
    # boundary have nonzero template values and the check means something.
    for trial in table.values():
        velocity[trial["go_bin"] - 1] = [1.0, 1.0]
        velocity[trial["go_bin"]] = [2.0, 0.0]
    aligned, _ = template.alignment_bins(table, velocity, "fair")
    templates = template.build_templates(velocity, table, aligned, train_ids=[0, 1, 2])
    assert np.array_equal(templates[0][-1], [1.0, 1.0]) and np.array_equal(templates[0][0], [2.0, 0.0])

    causal = template.predict(templates, table, aligned, [3], len(velocity), zero_before_go=True)
    go_bin = table[3]["go_bin"]
    before = table[3]["bins"][table[3]["bins"] < go_bin]
    print(f"\nlast pre-go bin: {causal[go_bin - 1]}; go bin: {causal[go_bin]} (template {templates[0][0]})")
    assert np.all(causal[before] == 0.0)
    assert np.array_equal(causal[go_bin - 1], [0.0, 0.0])
    assert np.array_equal(causal[go_bin], templates[0][0])
    # Without the flag (the oracle's behavior) the pre-go template value is used.
    uncausal = template.predict(templates, table, aligned, [3], len(velocity))
    assert np.array_equal(uncausal[go_bin - 1], templates[0][-1])
