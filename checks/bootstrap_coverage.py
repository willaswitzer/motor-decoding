"""Bootstrap coverage gate (spec docs/specs/uncertainty-and-blocked-cv-v1.md, Part A).

Does the trial-bootstrap 95% CI (experiments/bootstrap.py) contain the true R² about 95%
of the time at our test-set size? Simulated test sets, sized like ours:
  - 28 trials of 283 bins (20 ms), 8 targets (4 trials for 4 targets, 3 for the other 4);
  - true velocity: a bell-shaped reach toward the trial's target, with trial-level
    variation in onset, peak speed, duration and direction, plus small hold noise;
  - decoder error, two generators declared before any run (2026-11-08, Willa):
      G1: AR(1) within each trial (lag-1 correlation ERROR_RHO) plus a constant per-trial
          offset (a fraction OFFSET_SHARE of the error variance), independent of velocity.
      G2: the G1 error carrying half the error variance, plus a speed-proportional
          component carrying the other half: speed(t) / RMS speed x an AR(1) noise of unit
          variance (same ERROR_RHO), so errors grow during reaches as real decoders' do.
    Both are scaled so the population R² is about TARGET_R2.
For each generator, the true value is the pooled R² on N_POPULATION simulated trials from
that generator. N_SETS simulated test sets each get the N_RESAMPLES-resample percentile CI;
coverage = fraction of sets whose CI contains the true value, with its binomial SE, and the
misses are split by side (true value below or above the CI).

Rules fixed before running: (1) the coverage reported next to CIs is the LOWER of G1's and
G2's; both are reported here. (2) From the spec: if that coverage is below 90%, it is
printed next to every CI reported under the spec. (3) The method is not changed (no BCa or
bootstrap-t): the iid sanity test in tests/test_bootstrap.py (coverage 0.875 over 200 sets)
counts as a result already seen.

Usage:  python checks/bootstrap_coverage.py      # writes checks/bootstrap_coverage.json
"""
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "experiments"))
import bootstrap

SEED = 0
N_TRIALS = 28
BINS_PER_TRIAL = 283
N_TARGETS = 8
TARGET_R2 = 0.78
N_SETS = 1000
N_POPULATION = 2000
N_RESAMPLES = bootstrap.N_RESAMPLES
THRESHOLD = 0.90

# Reach profile (bins of 20 ms; cm/s).
ONSET_RANGE = (90, 130)        # movement onset bin, uniform
PEAK_SPEED = 30.0              # median peak speed
PEAK_SPEED_LOG_SD = 0.2        # lognormal spread of peak speed across trials
WIDTH_RANGE = (5.0, 8.0)       # SD of the bell in bins, uniform (reach ~0.5 s)
DIRECTION_SD = 0.1             # radians around the target direction
HOLD_NOISE_SD = 0.5            # cm/s
# Decoder error.
ERROR_RHO = 0.9                # lag-1 correlation within a trial
OFFSET_SHARE = 0.25            # share of error variance that is a per-trial constant


def simulate_velocity(rng, n_trials):
    """True velocity [n_trials, BINS_PER_TRIAL, 2]; targets cycle 0..7 (28 trials: four
    targets get 4 trials, four get 3)."""
    targets = np.resize(np.arange(N_TARGETS), n_trials)
    t = np.arange(BINS_PER_TRIAL)
    velocity = np.zeros((n_trials, BINS_PER_TRIAL, 2))
    for k in range(n_trials):
        onset = rng.uniform(*ONSET_RANGE)
        width = rng.uniform(*WIDTH_RANGE)
        peak = PEAK_SPEED * np.exp(rng.normal(0, PEAK_SPEED_LOG_SD))
        direction = 2 * np.pi * targets[k] / N_TARGETS + rng.normal(0, DIRECTION_SD)
        speed = peak * np.exp(-0.5 * ((t - onset - 3 * width) / width) ** 2)
        velocity[k] = speed[:, None] * [np.cos(direction), np.sin(direction)]
    return velocity + rng.normal(0, HOLD_NOISE_SD, velocity.shape)


GENERATORS = {"G1": 0.0, "G2": 0.5}     # share of error variance that is speed-proportional


def ar1(rng, n_trials, sd):
    """AR(1) noise [n_trials, BINS_PER_TRIAL, 2], stationary SD sd from the first bin."""
    innovation_sd = sd * np.sqrt(1 - ERROR_RHO ** 2)
    noise = np.zeros((n_trials, BINS_PER_TRIAL, 2))
    noise[:, 0] = rng.normal(0, sd, (n_trials, 2))
    for b in range(1, BINS_PER_TRIAL):
        noise[:, b] = ERROR_RHO * noise[:, b - 1] + rng.normal(0, innovation_sd, (n_trials, 2))
    return noise


def simulate_error(rng, velocity, error_sd, speed_share, rms_speed):
    """Decoder error [n_trials, BINS_PER_TRIAL, 2] with total SD about error_sd per axis.
    A share 1 - speed_share is G1's error (AR(1) plus a per-trial offset, OFFSET_SHARE of
    it); a share speed_share is speed(t) / rms_speed x unit AR(1) noise (G2)."""
    n_trials = len(velocity)
    base_sd = error_sd * np.sqrt(1 - speed_share)
    error = (ar1(rng, n_trials, base_sd * np.sqrt(1 - OFFSET_SHARE))
             + rng.normal(0, base_sd * np.sqrt(OFFSET_SHARE), (n_trials, 1, 2)))
    if speed_share > 0:
        speed = np.linalg.norm(velocity, axis=-1, keepdims=True)
        error += error_sd * np.sqrt(speed_share) * speed / rms_speed * ar1(rng, n_trials, 1.0)
    return error


def stats_of(velocity, error):
    """bootstrap.trial_stats for simulated trials (each trial's bins scored)."""
    n_trials = len(velocity)
    y_true = velocity.reshape(-1, 2)
    y_pred = (velocity + error).reshape(-1, 2)
    trial_bins = [np.arange(k * BINS_PER_TRIAL, (k + 1) * BINS_PER_TRIAL) for k in range(n_trials)]
    return bootstrap.trial_stats(y_true, y_pred, trial_bins)


def run_generator(name, speed_share):
    """Coverage for one generator (its own random stream, so G1 does not depend on G2)."""
    rng = np.random.default_rng([SEED, list(GENERATORS).index(name)])
    # Error scale from a calibration population: error variance = (1 - TARGET_R2) x the
    # pooled velocity variance; RMS speed (over all bins) normalizes G2's speed component.
    calibration = simulate_velocity(rng, N_POPULATION)
    error_sd = float(np.sqrt((1 - TARGET_R2) * calibration.reshape(-1, 2).var(0).mean()))
    rms_speed = float(np.sqrt((np.linalg.norm(calibration, axis=-1) ** 2).mean()))

    # True value: pooled R² on a fresh population from the same generator.
    population = simulate_velocity(rng, N_POPULATION)
    true_r2 = float(bootstrap.r2_from_counts(
        stats_of(population, simulate_error(rng, population, error_sd, speed_share, rms_speed)),
        np.ones((1, N_POPULATION)))[0])

    counts = bootstrap.resample_counts(N_TRIALS, N_RESAMPLES, seed=SEED + 1)
    covered, below, above, widths, points = 0, 0, 0, [], []
    for _ in range(N_SETS):
        velocity = simulate_velocity(rng, N_TRIALS)
        stats = stats_of(velocity, simulate_error(rng, velocity, error_sd, speed_share, rms_speed))
        point, (low, high) = bootstrap.interval([stats], counts)
        points.append(point)
        widths.append(high - low)
        if low <= true_r2 <= high:
            covered += 1
        elif true_r2 < low:
            below += 1
        else:
            above += 1
    coverage = covered / N_SETS
    result = {"speed_share": speed_share, "error_sd_cm_s": error_sd, "true_r2": true_r2,
              "mean_point_r2": float(np.mean(points)), "sd_point_r2": float(np.std(points, ddof=1)),
              "mean_ci_width": float(np.mean(widths)), "coverage": coverage,
              "coverage_se": float(np.sqrt(coverage * (1 - coverage) / N_SETS)),
              "true_below_ci": below, "true_above_ci": above}
    print(f"{name}: true R² {true_r2:.3f}; point R² {result['mean_point_r2']:.3f} ± "
          f"{result['sd_point_r2']:.3f}; mean CI width {result['mean_ci_width']:.3f}; COVERAGE "
          f"{coverage:.3f} ± {result['coverage_se']:.3f} (true below CI {below}, above CI {above})")
    return result


def main():
    result = {"seed": SEED, "n_trials": N_TRIALS, "bins_per_trial": BINS_PER_TRIAL,
              "n_targets": N_TARGETS, "n_sets": N_SETS, "n_resamples": N_RESAMPLES,
              "threshold": THRESHOLD, "generators": {}}
    for name, speed_share in GENERATORS.items():
        result["generators"][name] = run_generator(name, speed_share)
    reported = min(g["coverage"] for g in result["generators"].values())
    result["coverage_reported"] = reported
    result["below_threshold"] = reported < THRESHOLD
    (REPO / "checks" / "bootstrap_coverage.json").write_text(json.dumps(result, indent=2) + "\n")
    print(f"coverage reported next to CIs (lower of G1, G2): {reported:.3f}; below "
          f"{THRESHOLD:.0%}: {result['below_threshold']}"
          + ("  -> print it next to every CI" if result["below_threshold"] else ""))


if __name__ == "__main__":
    main()
