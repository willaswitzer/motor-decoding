"""Tests for experiments/bootstrap.py (spec docs/specs/uncertainty-and-blocked-cv-v1.md,
Part A). Synthetic data only; the coverage gate itself is checks/bootstrap_coverage.py.

Usage:  python -m pytest tests/test_bootstrap.py -v
"""
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "experiments"))
import bootstrap
from common import metrics


def toy(rng, n_trials=6, bins=40):
    """y_true, y_pred [T, 2] and per-trial bin indices for n_trials trials of `bins` bins,
    with 5-bin gaps between trials (gap bins are never scored)."""
    T = n_trials * (bins + 5)
    y_true = rng.normal(size=(T, 2)) * [3.0, 1.0] + [1.0, -2.0]
    y_pred = y_true + rng.normal(size=(T, 2))
    trial_bins = [np.arange(k * (bins + 5), k * (bins + 5) + bins) for k in range(n_trials)]
    return y_true, y_pred, trial_bins


def test_each_trial_once_equals_common_metrics():
    rng = np.random.default_rng(0)
    y_true, y_pred, trial_bins = toy(rng)
    stats = bootstrap.trial_stats(y_true, y_pred, trial_bins)
    bins = np.concatenate(trial_bins)
    r2 = bootstrap.r2_from_counts(stats, np.ones((1, len(trial_bins))))[0]
    assert np.isclose(r2, metrics(y_true[bins], y_pred[bins])["r2"], rtol=0, atol=1e-12)


def test_counts_equal_explicit_duplication():
    """A resample's R² equals metrics() on the drawn trials' bins concatenated, duplicates
    included."""
    rng = np.random.default_rng(1)
    y_true, y_pred, trial_bins = toy(rng)
    stats = bootstrap.trial_stats(y_true, y_pred, trial_bins)
    counts = bootstrap.resample_counts(len(trial_bins), 5, seed=3)
    for row in counts:
        bins = np.concatenate([trial_bins[k] for k in range(len(trial_bins)) for _ in range(int(row[k]))])
        expected = metrics(y_true[bins], y_pred[bins])["r2"]
        assert np.isclose(bootstrap.r2_from_counts(stats, row[None])[0], expected, rtol=0, atol=1e-12)


def test_empty_trials_contribute_nothing():
    """A trial with no scored bins (e.g. never above a speed threshold) changes nothing."""
    rng = np.random.default_rng(2)
    y_true, y_pred, trial_bins = toy(rng)
    with_empty = trial_bins + [np.array([], dtype=int)]
    a = bootstrap.trial_stats(y_true, y_pred, trial_bins)
    b = bootstrap.trial_stats(y_true, y_pred, with_empty)
    assert np.allclose(bootstrap.r2_from_counts(a, np.ones((1, len(trial_bins)))),
                       bootstrap.r2_from_counts(b, np.r_[np.ones(len(trial_bins)), 5.0][None]))


def test_resample_counts_shape_sum_and_determinism():
    counts = bootstrap.resample_counts(28, 100, seed=0)
    assert counts.shape == (100, 28)
    assert (counts.sum(1) == 28).all()
    assert np.array_equal(counts, bootstrap.resample_counts(28, 100, seed=0))
    assert not np.array_equal(counts, bootstrap.resample_counts(28, 100, seed=1))


def test_identical_sides_give_a_zero_difference():
    rng = np.random.default_rng(3)
    stats = bootstrap.trial_stats(*toy(rng))
    counts = bootstrap.resample_counts(6, 200)
    point, (low, high) = bootstrap.paired_difference([stats], [stats], counts)
    assert point == 0.0 and low == 0.0 and high == 0.0


def test_paired_ci_is_narrower_than_unpaired_for_correlated_sides():
    """Two decoders whose errors share most of their trial structure: pairing removes the
    shared trial-to-trial variation, so the paired CI of the difference is narrower than
    the CI implied by treating the two sides' resamples as independent."""
    rng = np.random.default_rng(4)
    y_true, y_pred, trial_bins = toy(rng, n_trials=20)
    y_other = y_pred + 0.3 * rng.normal(size=y_pred.shape)
    a = bootstrap.trial_stats(y_true, y_pred, trial_bins)
    b = bootstrap.trial_stats(y_true, y_other, trial_bins)
    counts = bootstrap.resample_counts(20, 1000)
    _, (low, high) = bootstrap.paired_difference([a], [b], counts)
    unpaired = (bootstrap.seed_mean_r2([a], counts)
                - bootstrap.seed_mean_r2([b], bootstrap.resample_counts(20, 1000, seed=9)))
    unpaired_low, unpaired_high = bootstrap.percentile_ci(unpaired)
    assert high - low < 0.5 * (unpaired_high - unpaired_low)


def test_seed_mean_and_joint_intervals():
    """One seed: the joint (trials and seeds) interval equals the primary one. Identical
    seeds: the joint interval equals the primary one too (redrawing seeds changes nothing).
    Different seeds: the seed-mean point is the mean of the per-seed points."""
    rng = np.random.default_rng(5)
    y_true, y_pred, trial_bins = toy(rng)
    s1 = bootstrap.trial_stats(y_true, y_pred, trial_bins)
    s2 = bootstrap.trial_stats(y_true, y_pred + 0.5 * rng.normal(size=y_pred.shape), trial_bins)
    counts = bootstrap.resample_counts(6, 300)
    assert np.allclose(bootstrap.joint_seed_trial_r2([s1], counts), bootstrap.seed_mean_r2([s1], counts))
    assert np.allclose(bootstrap.joint_seed_trial_r2([s1, s1], counts), bootstrap.seed_mean_r2([s1, s1], counts))
    point, _ = bootstrap.interval([s1, s2], counts)
    once = np.ones((1, 6))
    expected = np.mean([bootstrap.r2_from_counts(s, once)[0] for s in [s1, s2]])
    assert np.isclose(point, expected)


def test_iid_sanity_coverage():
    """Machinery sanity check (not the gate): independent trials with iid errors, where
    the percentile bootstrap should be close to nominal. 200 sets of 28 trials; true R²
    from 4,000 trials of the same generator. Wide bounds: this only catches a broken
    implementation (e.g. resampling bins instead of trials, or a wrong percentile)."""
    rng = np.random.default_rng(6)

    def stats_for(n):
        scale = rng.lognormal(0, 0.3, size=(n, 1, 1))              # trial-level variation
        y = rng.normal(size=(n, 50, 2)) * scale
        error = 0.5 * rng.normal(size=(n, 50, 2))
        bins = [np.arange(k * 50, (k + 1) * 50) for k in range(n)]
        return bootstrap.trial_stats(y.reshape(-1, 2), (y + error).reshape(-1, 2), bins)

    true_r2 = bootstrap.r2_from_counts(stats_for(4000), np.ones((1, 4000)))[0]
    counts = bootstrap.resample_counts(28, 1000)
    hits = 0
    for _ in range(200):
        _, (low, high) = bootstrap.interval([stats_for(28)], counts)
        hits += low <= true_r2 <= high
    print(f"\niid sanity coverage {hits / 200:.3f}")
    assert 0.85 <= hits / 200 <= 0.995
