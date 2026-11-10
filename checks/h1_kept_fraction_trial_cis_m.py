"""Descriptive (Willa, 2026-11-09; the frozen H1 verdict is not re-decided): trial-bootstrap
CIs on monkey M's H1 kept-fraction differences vs Kalman (50% zeroed random loss) on the
Experiment A test block (28 trials), for GRU, Transformer, GRU+dropout, Transformer+dropout.
Same method as checks/replication_kept_fraction_cis.py (monkeys C and T), so Figure 4b can
show the same two intervals for all three monkeys.

Resampling unit = Experiment A test trial (28), 2,000 resamples (experiments/bootstrap.py);
in each resample, kept = mean over seeds 1-5 and the 10 draws of R²(draw) / R²(clean), both
on the resampled trials; difference = deep kept - Kalman kept; 95% percentile CI. Models and
draws exactly as experiments/channel_loss_random.py scored them: Wiener/Kalman refit
(deterministic), deep models from the cache (a cache miss raises; nothing is trained), the
same DRAW_SEED sequence, the 500-bin warm start. Each point difference is first REPRODUCED
and checked against results/channel_loss_random_h1.csv (4 decimals); any mismatch stops the
script before anything is written. Coverage: checks/bootstrap_coverage.json (28 trials).
Phase 1 keeps all units (manifest rule 13), so there is no without-duplicates line here.

Usage:  python checks/h1_kept_fraction_trial_cis_m.py   # writes checks/h1_kept_fraction_trial_cis_m.json
"""
import csv
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "experiments"))
sys.path.insert(0, str(REPO))
import bootstrap
import channel_loss_random as h1
import model_cache
import uncertainty_bootstrap as ub
from common import metrics, split_trials
from data import get_session, list_sessions
from decoders import KalmanDecoder, WienerDecoder, active_units, causal_gaussian_smooth

OUT_JSON = REPO / "checks" / "h1_kept_fraction_trial_cis_m.json"
COVERAGE_JSON = REPO / "checks" / "bootstrap_coverage.json"
DEEP = ["GRU", "Transformer", "GRU+dropout", "Transformer+dropout"]


def committed():
    with open(REPO / "results" / "channel_loss_random_h1.csv") as f:
        return {r["decoder"]: float(r["difference"]) for r in csv.DictReader(f)
                if r["mode"] == h1.H1_MODE and r["measure"] == "kept"}


def must_not_train():
    raise AssertionError("cache miss: this check only reads channel_loss_random's cached models")


def main():
    session = get_session(list_sessions().path[0])
    y = session["velocity"]
    train, val, test = split_trials(session["trial_ids"])
    keep = active_units(session["spikes"], train, session["bin_size"], h1.MIN_RATE_HZ)
    X = causal_gaussian_smooth(session["spikes"][:, keep], h1.SMOOTH_SD_BINS)
    models = {("Wiener", 0): WienerDecoder(**h1.CONFIG["Wiener"]).fit(X, y, train),
              ("Kalman", 0): KalmanDecoder(**h1.CONFIG["Kalman"]).fit(X, y, train, position=session["position"],
                                                                   bin_size=session["bin_size"])}
    for label in DEEP:
        for s in h1.REPORTED_SEEDS:
            config = h1.deep_cache_config(label, s, keep, train, val, session)
            models[(label, s)], _, _ = model_cache.get_or_train(label, config, must_not_train, h1.MODELS)

    N = X.shape[1]
    rng = np.random.default_rng(h1.DRAW_SEED)
    draws = {p: [rng.choice(N, size=int(round(p * N)), replace=False) for _ in range(h1.N_DRAWS)]
             for p in h1.LOSS_FRACS}[h1.H1_LOSS_FRAC]
    s0 = max(0, np.flatnonzero(test)[0] - h1.WARMUP_BINS)
    Xs, ts = X[s0:], test[s0:]
    trials = ub.TestTrials(session, test)
    position = {b: i for i, b in enumerate(np.flatnonzero(test))}
    bins = [np.array([position[b] for b in tb]) for tb in trials.bins(np.ones(len(y), bool))]
    y_test = y[test]
    counts = bootstrap.resample_counts(len(trials.ids), bootstrap.N_RESAMPLES)

    rows, resampled = [], {}
    for (label, s), m in models.items():
        preds = [m.predict(Xs, rows=ts)]
        for units in draws:
            Xd = Xs.copy()
            Xd[:, units] = 0.0
            preds.append(m.predict(Xd, rows=ts))
        r2 = [metrics(y_test, p)["r2"] for p in preds]
        rows.append({"decoder": label, "seed": s, "mode": "zeroed", "loss_frac": 0.0, "draw": 0, "r2": r2[0]})
        rows += [{"decoder": label, "seed": s, "mode": "zeroed", "loss_frac": h1.H1_LOSS_FRAC, "draw": j, "r2": r}
                 for j, r in enumerate(r2[1:])]
        boot = [bootstrap.r2_from_counts(bootstrap.trial_stats(y_test, p, bins), counts) for p in preds]
        resampled[(label, s)] = np.mean([b / boot[0] for b in boot[1:]], axis=0)
    point = {c["decoder"]: c for c in h1.compare_with_reference(rows, h1.H1_MODE, "kept")}
    ref = committed()
    coverage = json.loads(COVERAGE_JSON.read_text())
    coverage = coverage["coverage_reported"]
    out = {"n_resamples": bootstrap.N_RESAMPLES, "n_test_trials": len(trials.ids), "n_units": int(N),
           "coverage_gate_28_trials": coverage,
           "note": "descriptive; the frozen H1 verdict is not re-decided", "decoders": {}}
    for label in DEEP:
        reproduced = point[label]["difference"]
        if abs(reproduced - ref[label]) > 5e-5:
            raise SystemExit(f"MISMATCH M {label}: reproduced {reproduced} vs committed {ref[label]}; stopping")
        diff = np.mean([resampled[(label, s)] for s in h1.REPORTED_SEEDS], axis=0) - resampled[("Kalman", 0)]
        low, high = bootstrap.percentile_ci(diff)
        out["decoders"][label] = {"difference": reproduced, "two_se": point[label]["threshold"],
                                  "trial_ci": [low, high], "ci_includes_0": bool(low <= 0 <= high)}
        print(f"  M {label:20s} kept - Kalman {reproduced:+.3f} (2·SE {point[label]['threshold']:.3f}); "
              f"trial CI [{low:+.3f}, {high:+.3f}] (n={len(trials.ids)}; gate coverage {coverage})")
    OUT_JSON.write_text(json.dumps(out, indent=2) + "\n")
    print(f"all reproduction checks passed; saved {OUT_JSON}")


if __name__ == "__main__":
    main()
