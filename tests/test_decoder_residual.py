"""Gates for movement-only R² (item 26) and within-target residual R² (item 33), on
synthetic data: the definitions fixed in the decision log on 2026-11-08.

Usage:  python -m pytest tests/test_decoder_residual.py -v -s
"""
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "experiments"))
sys.path.insert(0, str(REPO))
import decoder_movement_residual as analysis
import template_baseline as template
from test_template_baseline import make_trials

N_BINS = 400


def make_data():
    """Velocity = a per-trial 'template' part plus a trial-specific part; all bins are test."""
    rng = np.random.default_rng(0)
    reference = np.zeros((N_BINS, 2))
    reference[50:150] = [12.0, 0.0]
    reference[250:350] = [0.0, 12.0]
    trial_specific = rng.normal(scale=3.0, size=(N_BINS, 2))
    velocity = reference + trial_specific
    test = np.ones(N_BINS, bool)
    return velocity, reference, trial_specific, test


def test_template_replay_scores_at_most_zero_residual_r2():
    velocity, reference, trial_specific, test = make_data()
    scores = analysis.residual_scores(velocity, reference, reference, analysis.subsets(velocity, test))
    print(f"\nreplay residual R²: {sorted((k, round(v['r2'], 4)) for k, v in scores.items())}")
    for values in scores.values():
        assert values["r2"] <= 1e-12


def test_perfect_decoder_scores_one_and_template_part_alone_scores_nothing_extra():
    velocity, reference, trial_specific, test = make_data()
    masks = analysis.subsets(velocity, test)
    perfect = analysis.residual_scores(velocity, velocity, reference, masks)
    for values in perfect.values():
        assert abs(values["r2"] - 1.0) < 1e-9
    # A decoder that gets the template part right and half of the trial-specific part.
    half = analysis.residual_scores(velocity, reference + 0.5 * trial_specific, reference, masks)
    print(f"\nhalf the trial-specific part: residual R² (all bins) {half['all']['r2']:.4f}")
    assert 0.5 < half["all"]["r2"] < 1.0


def test_movement_subsets_use_true_speed_and_exclude_all():
    velocity, reference, trial_specific, test = make_data()
    masks = analysis.subsets(velocity, test)
    speed = np.linalg.norm(velocity, axis=1)
    assert np.array_equal(masks["moving_above_10cms"], speed > 10.0)
    assert np.array_equal(masks["moving_above_5cms"], speed > 5.0)
    movement = analysis.movement_scores(velocity, velocity, masks)
    assert "all" not in movement
    assert movement["moving_above_10cms"]["n_bins"] == int((speed > 10.0).sum())


def test_reference_is_zero_before_the_go_bin_and_the_template_from_it():
    # Training and test trials with nonzero velocity before the go cue, so an unzeroed
    # oracle template would predict nonzero values there.
    velocity, table = make_trials(4, go_offsets=[3, 3, 3, 3], reach_delays=[2, 3, 2, 2])
    for trial in table.values():
        velocity[trial["go_bin"] - 2:trial["go_bin"]] = [1.0, 1.0]
    reference, n_fallbacks = analysis.oracle_reference(table, velocity, train_ids=[0, 1, 2], test_ids=[3])
    trial = table[3]
    before = trial["bins"][trial["bins"] < trial["go_bin"]]
    after = trial["bins"][trial["bins"] >= trial["go_bin"]]
    print(f"\nreference before go bin max |T| {np.abs(reference[before]).max()}; after go bin max |T| {np.abs(reference[after]).max():.2f}")
    assert np.all(reference[before] == 0.0)
    assert np.abs(reference[after]).max() > 0
    # Without zeroing, the onset-aligned template would be nonzero before the go bin.
    aligned, _ = template.alignment_bins(table, velocity, "oracle")
    unzeroed = template.predict(template.build_templates(velocity, table, aligned, [0, 1, 2]), table, aligned, [3], len(velocity))
    assert np.abs(unzeroed[before]).max() > 0


def test_post_go_mask_starts_at_the_go_bin():
    velocity, table = make_trials(2, go_offsets=[3, 4], reach_delays=[2, 2])
    mask = analysis.post_go_mask(table, [0, 1], len(velocity))
    for trial in table.values():
        assert not mask[trial["go_bin"] - 1] and mask[trial["go_bin"]]
