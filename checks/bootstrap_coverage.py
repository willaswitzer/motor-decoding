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

Rules fixed before running: (1) the coverage reported next to CIs is the LOWER of the
generators' (G1, G2, and G3, added after G1 and G2 were seen: see GENERATORS); all are
reported here. (2) From the spec: if that coverage is below 90%, it is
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


def simulate_velocity(rng, n_trials, peak_log_sd=PEAK_SPEED_LOG_SD):
    """True velocity [n_trials, BINS_PER_TRIAL, 2]; targets cycle 0..7 (28 trials: four
    targets get 4 trials, four get 3)."""
    targets = np.resize(np.arange(N_TARGETS), n_trials)
    t = np.arange(BINS_PER_TRIAL)
    velocity = np.zeros((n_trials, BINS_PER_TRIAL, 2))
    for k in range(n_trials):
        onset = rng.uniform(*ONSET_RANGE)
        width = rng.uniform(*WIDTH_RANGE)
        peak = PEAK_SPEED * np.exp(rng.normal(0, peak_log_sd))
        direction = 2 * np.pi * targets[k] / N_TARGETS + rng.normal(0, DIRECTION_SD)
        speed = peak * np.exp(-0.5 * ((t - onset - 3 * width) / width) ** 2)
        velocity[k] = speed[:, None] * [np.cos(direction), np.sin(direction)]
    return velocity + rng.normal(0, HOLD_NOISE_SD, velocity.shape)


# Generator parameters. speed_share: share of error variance that is speed-proportional;
# scale_log_sd: log-SD of a per-trial error-scale multiplier (normalized so the mean
# squared multiplier is 1; 0 = none). G3 is defined below.
GENERATORS = {
    "G1": {"speed_share": 0.0, "rho": ERROR_RHO, "offset_share": OFFSET_SHARE,
           "scale_log_sd": 0.0, "peak_log_sd": PEAK_SPEED_LOG_SD},
    "G2": {"speed_share": 0.5, "rho": ERROR_RHO, "offset_share": OFFSET_SHARE,
           "scale_log_sd": 0.0, "peak_log_sd": PEAK_SPEED_LOG_SD},
    # G3: ADDED AFTER G1 AND G2 WERE SEEN (2026-11-08, Willa), because the real per-trial
    # error-variance spread (checks/gate_heterogeneity.json: log-SD 0.617, training and
    # validation trials only) exceeded G2's (0.392). Calibrated on simulated data to the
    # measured statistics (checks/gate_g3_calibration.json: spread 0.606 vs 0.617, offset
    # share 0.098 vs 0.096, lag-1 autocorrelation 0.921 vs 0.975; offset_share is on the
    # extended grid's top edge, its statistic matched). Conservative in direction: under
    # the lower-of-generators rule it can only lower the reported coverage.
    "G3": {"speed_share": 0.75, "rho": 0.95, "offset_share": 0.1,
           "scale_log_sd": 0.1, "peak_log_sd": 0.189857617020607},
}


def ar1(rng, n_trials, sd, rho=ERROR_RHO):
    """AR(1) noise [n_trials, BINS_PER_TRIAL, 2], stationary SD sd from the first bin."""
    innovation_sd = sd * np.sqrt(1 - rho ** 2)
    noise = np.zeros((n_trials, BINS_PER_TRIAL, 2))
    noise[:, 0] = rng.normal(0, sd, (n_trials, 2))
    for b in range(1, BINS_PER_TRIAL):
        noise[:, b] = rho * noise[:, b - 1] + rng.normal(0, innovation_sd, (n_trials, 2))
    return noise


def simulate_error(rng, velocity, error_sd, params, rms_speed):
    """Decoder error [n_trials, BINS_PER_TRIAL, 2] with total SD about error_sd per axis.
    A share 1 - speed_share is AR(1) (lag-1 correlation rho) plus a per-trial offset
    (offset_share of it); a share speed_share is speed(t) / rms_speed x unit AR(1) noise;
    if scale_log_sd > 0, each trial's error is multiplied by exp(scale_log_sd z - scale_log_sd²)
    (mean square 1). G1 and G2 draw no multiplier, so their random streams are unchanged."""
    n_trials = len(velocity)
    rho, offset_share, speed_share = params["rho"], params["offset_share"], params["speed_share"]
    base_sd = error_sd * np.sqrt(1 - speed_share)
    error = (ar1(rng, n_trials, base_sd * np.sqrt(1 - offset_share), rho)
             + rng.normal(0, base_sd * np.sqrt(offset_share), (n_trials, 1, 2)))
    if speed_share > 0:
        speed = np.linalg.norm(velocity, axis=-1, keepdims=True)
        error += error_sd * np.sqrt(speed_share) * speed / rms_speed * ar1(rng, n_trials, 1.0, rho)
    if params["scale_log_sd"] > 0:
        sigma = params["scale_log_sd"]
        error *= np.exp(sigma * rng.normal(size=(n_trials, 1, 1)) - sigma ** 2)
    return error


def stats_of(velocity, error):
    """bootstrap.trial_stats for simulated trials (each trial's bins scored)."""
    n_trials = len(velocity)
    y_true = velocity.reshape(-1, 2)
    y_pred = (velocity + error).reshape(-1, 2)
    trial_bins = [np.arange(k * BINS_PER_TRIAL, (k + 1) * BINS_PER_TRIAL) for k in range(n_trials)]
    return bootstrap.trial_stats(y_true, y_pred, trial_bins)


def calibrated(rng, params):
    """Error SD (error variance = (1 - TARGET_R2) x pooled velocity variance) and RMS speed
    (normalizes the speed-proportional component), from a calibration population."""
    calibration = simulate_velocity(rng, N_POPULATION, params["peak_log_sd"])
    error_sd = float(np.sqrt((1 - TARGET_R2) * calibration.reshape(-1, 2).var(0).mean()))
    rms_speed = float(np.sqrt((np.linalg.norm(calibration, axis=-1) ** 2).mean()))
    return error_sd, rms_speed


def run_generator(name, params):
    """Coverage for one generator (its own random stream, so G1 does not depend on G2)."""
    rng = np.random.default_rng([SEED, list(GENERATORS).index(name)])
    error_sd, rms_speed = calibrated(rng, params)

    # True value: pooled R² on a fresh population from the same generator.
    population = simulate_velocity(rng, N_POPULATION, params["peak_log_sd"])
    true_r2 = float(bootstrap.r2_from_counts(
        stats_of(population, simulate_error(rng, population, error_sd, params, rms_speed)),
        np.ones((1, N_POPULATION)))[0])

    counts = bootstrap.resample_counts(N_TRIALS, N_RESAMPLES, seed=SEED + 1)
    covered, below, above, widths, points = 0, 0, 0, [], []
    for _ in range(N_SETS):
        velocity = simulate_velocity(rng, N_TRIALS, params["peak_log_sd"])
        stats = stats_of(velocity, simulate_error(rng, velocity, error_sd, params, rms_speed))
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
    result = {**params, "error_sd_cm_s": error_sd, "true_r2": true_r2,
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
    for name, params in GENERATORS.items():
        result["generators"][name] = run_generator(name, params)
    reported = min(g["coverage"] for g in result["generators"].values())
    result["coverage_reported"] = reported
    result["below_threshold"] = reported < THRESHOLD
    (REPO / "checks" / "bootstrap_coverage.json").write_text(json.dumps(result, indent=2) + "\n")
    print(f"coverage reported next to CIs (lowest of {', '.join(GENERATORS)}): {reported:.3f}; below "
          f"{THRESHOLD:.0%}: {result['below_threshold']}"
          + ("  -> print it next to every CI" if result["below_threshold"] else ""))


if __name__ == "__main__":
    main()
