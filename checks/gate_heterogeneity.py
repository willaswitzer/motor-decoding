"""Is the coverage gate's generator as heterogeneous across trials as the real data?
(Willa, 2026-11-08, before any real-data CI.) Uses TRAINING and VALIDATION trials only;
the test block is never read.

Real data (day 0, bin-end labels):
  - peak speed per trial (training + validation trials): log-SD across trials, against
    the gate's PEAK_SPEED_LOG_SD (0.2);
  - GRU seed-1 error on VALIDATION trials (cached Experiment A model; full-session
    prediction): per trial, the error mean square (over bins and axes); its log-SD across
    trials; the offset share (variance of per-trial mean error / total error variance,
    averaged over axes; the gate's OFFSET_SHARE is 0.25 of G1's error); the lag-1
    autocorrelation of the error within trials (the gate's ERROR_RHO is 0.9).
The same error statistics are computed on 27 x 1,000 simulated trials of G1 and G2, so
"exceeds the gate" compares like with like.

Rule (Willa, before running): if the real peak-speed log-SD exceeds 0.2, or the real
per-trial error-variance log-SD or offset share exceeds the larger of G1's and G2's, a
generator G3 calibrated to the measured values is added (labelled as added after G1/G2
were seen; conservative in direction) and the lower-of-generators rule applies.
Otherwise this is logged and 0.946 stands.

Usage:  python checks/gate_heterogeneity.py      # writes checks/gate_heterogeneity.json
"""
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "experiments"))
sys.path.insert(0, str(REPO / "checks"))
sys.path.insert(0, str(REPO))
import baselines_figures
import bootstrap_coverage as gate
import channel_loss_random as channel_loss
import template_baseline as template
from common import split_trials
from data import get_session, list_sessions
from decoders import active_units, causal_gaussian_smooth

OUT_JSON = REPO / "checks" / "gate_heterogeneity.json"


def error_statistics(errors):
    """errors: list of per-trial error arrays [bins, 2]. Returns the log-SD of per-trial
    error mean square, the offset share and the within-trial lag-1 autocorrelation."""
    mean_square = np.array([(e ** 2).mean() for e in errors])
    all_errors = np.concatenate(errors)
    trial_means = np.array([e.mean(0) for e in errors])                  # [n, 2]
    offset_share = float((trial_means.var(0) / all_errors.var(0)).mean())
    centered = [e - e.mean(0) for e in errors]
    lag1 = float(np.mean([np.sum(c[1:] * c[:-1]) / np.sum(c ** 2) for c in centered]))
    return {"log_sd_error_mean_square": float(np.log(mean_square).std(ddof=1)),
            "offset_share": offset_share, "lag1_autocorrelation": lag1}


def simulated(name, speed_share, n_trials, n_sets=1000):
    """Mean of the error statistics over n_sets simulated sets of n_trials (as the gate)."""
    rng = np.random.default_rng([gate.SEED, 100 + list(gate.GENERATORS).index(name)])
    params = gate.GENERATORS[name]
    error_sd, rms_speed = gate.calibrated(rng, params)
    collected = []
    for _ in range(n_sets):
        velocity = gate.simulate_velocity(rng, n_trials, params["peak_log_sd"])
        error = gate.simulate_error(rng, velocity, error_sd, params, rms_speed)
        collected.append(error_statistics(list(error)))
    peaks = np.linalg.norm(gate.simulate_velocity(rng, 2000, params["peak_log_sd"]), axis=-1).max(1)
    out = {k: float(np.mean([c[k] for c in collected])) for k in collected[0]}
    out["peak_speed_log_sd"] = float(np.log(peaks).std(ddof=1))
    return out


def main():
    session = get_session(list_sessions().path[0])
    velocity = session["velocity"]
    train, val, test = split_trials(session["trial_ids"])
    keep = active_units(session["spikes"], train, session["bin_size"], channel_loss.MIN_RATE_HZ)
    features = causal_gaussian_smooth(session["spikes"][:, keep], channel_loss.SMOOTH_SD_BINS)
    trial_ids = session["trial_ids"]
    speed = np.linalg.norm(velocity, axis=1)

    train_val_ids = template.trial_ids_in(session, train | val)
    peaks = np.array([speed[trial_ids == tid].max() for tid in train_val_ids])
    model = baselines_figures.cached_deep_model("GRU", 1, features, velocity, train, val, session, keep)
    prediction = model.predict(features)
    val_ids = template.trial_ids_in(session, val)
    errors = [(prediction - velocity)[trial_ids == tid] for tid in val_ids]
    real = {"peak_speed_log_sd": float(np.log(peaks).std(ddof=1)), "n_trials_peak": len(peaks),
            "n_val_trials": len(val_ids), **error_statistics(errors)}
    sim = {name: simulated(name, None, len(val_ids)) for name in ["G1", "G2"]}

    exceeds = {
        "peak_speed_log_sd": real["peak_speed_log_sd"] > gate.PEAK_SPEED_LOG_SD,
        "log_sd_error_mean_square": real["log_sd_error_mean_square"] > max(s["log_sd_error_mean_square"] for s in sim.values()),
        "offset_share": real["offset_share"] > max(s["offset_share"] for s in sim.values()),
    }
    result = {"real": real, "simulated": sim, "gate_peak_speed_log_sd": gate.PEAK_SPEED_LOG_SD,
              "exceeds": exceeds, "add_G3": any(exceeds.values())}
    OUT_JSON.write_text(json.dumps(result, indent=2) + "\n")
    print(f"real (train+val peaks, {len(peaks)} trials; GRU seed 1 val errors, {len(val_ids)} trials): "
          + ", ".join(f"{k} {v:.3f}" for k, v in real.items() if isinstance(v, float)))
    for name, s in sim.items():
        print(f"{name} (mean over 1,000 sets of {len(val_ids)}): " + ", ".join(f"{k} {v:.3f}" for k, v in s.items()))
    print(f"exceeds: {exceeds} -> add G3: {result['add_G3']}; saved {OUT_JSON}")


if __name__ == "__main__":
    main()
