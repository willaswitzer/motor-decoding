"""Trial-level bootstrap for R² (spec docs/specs/uncertainty-and-blocked-cv-v1.md, Part A).

The resampling unit is the trial: a resample draws n trials with replacement from the n
test trials, and R² is recomputed on the pooled bins of the drawn trials (a trial drawn
twice counts twice). Pooled R² needs only per-trial sums, so each trial is reduced once to
its sufficient statistics and every resample is a weighted sum of them:

    per trial k and axis a:  n_k (bins), Σ y, Σ y², SSE = Σ (y - ŷ)²
    pooled over a resample with counts c_k:  SSE = Σ c_k SSE_k,
    SST = Σ c_k Σy²_k - (Σ c_k Σy_k)² / Σ c_k n_k        (deviation from the pooled mean)
    R² = mean over the 2 axes of 1 - SSE / SST           (as common.metrics)

CI = the 2.5th and 97.5th percentiles over resamples. Deep decoders: the primary interval
is on the seed-mean R² (each resample scores every seed on the same trials, then averages);
the secondary interval also redraws the seeds with replacement in each resample.
"""
import numpy as np

N_RESAMPLES = 2000
RESAMPLE_SEED = 0          # a resampling seed, not a model seed
CI_LEVEL = 0.95


def trial_stats(y_true, y_pred, trial_bins):
    """Sufficient statistics [n_trials, 2 axes, 4] = (n, Σy, Σy², SSE) per trial and axis.
    y_true, y_pred [T, 2]; trial_bins: list of index arrays, one per trial (the bins to
    score; may be empty, e.g. a trial with no bin above a speed threshold)."""
    stats = np.zeros((len(trial_bins), 2, 4))
    for k, bins in enumerate(trial_bins):
        y = y_true[bins].astype(np.float64)
        error = y - y_pred[bins].astype(np.float64)
        stats[k, :, 0] = len(bins)
        stats[k, :, 1] = y.sum(0)
        stats[k, :, 2] = (y ** 2).sum(0)
        stats[k, :, 3] = (error ** 2).sum(0)
    return stats


def r2_from_counts(stats, counts):
    """R² (mean over axes) for each row of counts [B, n_trials] (how often each trial is
    drawn) from stats [n_trials, 2, 4]. Returns [B]."""
    pooled = np.einsum("bk,kaj->baj", counts, stats)        # [B, 2 axes, 4]
    n, total, squares, sse = pooled[..., 0], pooled[..., 1], pooled[..., 2], pooled[..., 3]
    sst = squares - total ** 2 / n
    return (1 - sse / sst).mean(-1)


def resample_counts(n_trials, n_resamples=N_RESAMPLES, seed=RESAMPLE_SEED):
    """counts [n_resamples, n_trials]: how often each trial is drawn in each resample (n
    draws with replacement; each row sums to n_trials)."""
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, n_trials, size=(n_resamples, n_trials))
    counts = np.zeros((n_resamples, n_trials))
    np.add.at(counts, (np.arange(n_resamples)[:, None], draws), 1)
    return counts


def percentile_ci(values, level=CI_LEVEL):
    """(low, high) percentiles of values [B] for a central interval at `level`."""
    tail = 100 * (1 - level) / 2
    low, high = np.percentile(values, [tail, 100 - tail])
    return float(low), float(high)


def seed_mean_r2(stats_per_seed, counts):
    """Seed-mean R² per resample [B]: every seed scored on the same resampled trials, then
    averaged (primary interval). stats_per_seed: list of trial_stats, one per seed."""
    return np.mean([r2_from_counts(stats, counts) for stats in stats_per_seed], axis=0)


def joint_seed_trial_r2(stats_per_seed, counts, seed=RESAMPLE_SEED + 1):
    """Secondary interval: in each resample, also draw len(stats_per_seed) seeds with
    replacement and average their R² on that resample's trials. Returns [B]."""
    per_seed = np.stack([r2_from_counts(stats, counts) for stats in stats_per_seed])  # [S, B]
    rng = np.random.default_rng(seed)
    n_seeds, n_resamples = per_seed.shape
    drawn = rng.integers(0, n_seeds, size=(n_resamples, n_seeds))
    return per_seed[drawn, np.arange(n_resamples)[:, None]].mean(1)


def interval(stats_per_seed, counts):
    """Point estimate (on all test trials once) and primary CI of the seed-mean R².
    stats_per_seed: list of trial_stats (one entry for a deterministic decoder)."""
    once = np.ones((1, counts.shape[1]))
    point = float(seed_mean_r2(stats_per_seed, once)[0])
    return point, percentile_ci(seed_mean_r2(stats_per_seed, counts))


def paired_difference(stats_a, stats_b, counts):
    """Point estimate and CI of seed-mean R²(a) - seed-mean R²(b), both sides scored on the
    same resampled trials in every resample. stats_a, stats_b: lists of trial_stats."""
    once = np.ones((1, counts.shape[1]))
    point = float(seed_mean_r2(stats_a, once)[0] - seed_mean_r2(stats_b, once)[0])
    differences = seed_mean_r2(stats_a, counts) - seed_mean_r2(stats_b, counts)
    return point, percentile_ci(differences)
