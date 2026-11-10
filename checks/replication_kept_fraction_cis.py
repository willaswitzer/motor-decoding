"""Descriptive (Willa, 2026-11-09; the frozen H1 verdicts on C and T are not re-decided):
trial-bootstrap CIs on the H1 kept-fraction differences vs Kalman (50% zeroed random loss)
for GRU, Transformer, GRU+dropout, Transformer+dropout, on monkeys C and T, all units and
without duplicates (experiments/replication.py; results/replication.csv).

Method as monkey M's H1 blocked-CV CIs (experiments/h1_blocked_cv.py): resampling unit =
Experiment A test trial (24 per monkey), 2,000 resamples (experiments/bootstrap.py); in each
resample, kept = mean over seeds 1-5 and the 10 draws of R²(draw) / R²(clean), both on the
resampled trials; difference = deep kept - Kalman kept; 95% percentile CI. Predictions as
the replication scored them: the same cached models (nothing is trained), the same 10 draws
(DRAW_SEED sequence), the 500-bin warm start. Each point difference is first REPRODUCED
from these predictions and checked against results/replication.csv (4 decimals); any
mismatch stops the script. Coverage: checks/bootstrap_coverage_24.json (the gate rerun at
24 trials) is written next to every CI.

Usage:  python checks/replication_kept_fraction_cis.py   # writes checks/replication_kept_fraction_cis.json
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
import replication
import uncertainty_bootstrap as ub
from common import metrics, split_trials
from data import get_session
from decoders import KalmanDecoder, WienerDecoder, active_units, causal_gaussian_smooth

OUT_JSON = REPO / "checks" / "replication_kept_fraction_cis.json"
COVERAGE_JSON = REPO / "checks" / "bootstrap_coverage_24.json"
DEEP = ["GRU", "Transformer", "GRU+dropout", "Transformer+dropout"]
VARIANTS = ["all units", "without duplicates (rule 13)"]


def committed(sub):
    """Selected settings and committed kept-fraction differences from results/replication.csv."""
    settings, kept = {}, {}
    with open(REPO / "results" / "replication.csv") as f:
        for r in csv.DictReader(f):
            if r["monkey"] != sub:
                continue
            q = r["quantity"]
            if r["variant"] == "all units" and q in ("selection Wiener", "selection Kalman"):
                settings[q.split()[1]] = json.loads(r["note"])
            elif r["variant"] == "all units" and q in ("selection GRU", "selection Transformer"):
                settings[q.split()[1]] = int(r["value"])
            elif q.startswith("H1 kept fraction "):
                kept[(r["variant"], q.removeprefix("H1 kept fraction ").removesuffix(" - Kalman"))] = float(r["value"])
    return settings, kept


def must_not_train():
    raise AssertionError("cache miss: this check only reads the replication's cached models")


def run_variant(sub, session, settings, drop, committed_kept, counts):
    velocity = session["velocity"]
    train, val, test = split_trials(session["trial_ids"])
    keep = active_units(session["spikes"], train, session["bin_size"], h1.MIN_RATE_HZ)
    keep[drop] = False
    X = causal_gaussian_smooth(session["spikes"][:, keep], h1.SMOOTH_SD_BINS)
    w, k = settings["Wiener"], settings["Kalman"]
    models = {("Wiener", 0): WienerDecoder(n_lags=int(w["n_lags"]), alpha=float(w["alpha"])).fit(X, velocity, train),
              ("Kalman", 0): KalmanDecoder(state="pva", lag=int(k["lag"]), q_scale=float(k["q_scale"]),
                                           r_shrink=float(k["r_shrink"])).fit(X, velocity, train, position=session["position"],
                                                                              bin_size=session["bin_size"])}
    for label in DEEP:
        kind, dropout = label.split("+")[0], (h1.TRAIN_DROPOUT if "+dropout" in label else 0.0)
        for s in replication.SEEDS:
            decoder = replication.make_deep(kind, settings[kind], s, dropout, quick=False)
            config = model_cache.cache_config(decoder, h1.INPUT_SPEC, h1.target_spec(session),
                                              session["session"].split("_")[1], keep, train, val)
            models[(label, s)], _, trained = model_cache.get_or_train(label, config, must_not_train, h1.MODELS)
    # Draws and warm start exactly as replication.run_monkey.
    N = X.shape[1]
    rng = np.random.default_rng(h1.DRAW_SEED)
    draws = {p: [rng.choice(N, size=int(round(p * N)), replace=False) for _ in range(h1.N_DRAWS)] for p in h1.LOSS_FRACS}[h1.H1_LOSS_FRAC]
    s0 = max(0, np.flatnonzero(test)[0] - h1.WARMUP_BINS)
    Xs, ts = X[s0:], test[s0:]
    trials = ub.TestTrials(session, test)
    # trial_bins index into the test-row predictions (predict(..., rows=ts) returns test rows only).
    test_index = np.flatnonzero(test)
    position = {b: i for i, b in enumerate(test_index)}
    bins = [np.array([position[b] for b in tb]) for tb in trials.bins(np.ones(len(velocity), bool))]
    y_test = velocity[test]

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
        resampled[(label, s)] = np.mean([b / boot[0] for b in boot[1:]], axis=0)     # kept per resample, mean over draws
    point = {c["decoder"]: c for c in h1.compare_with_reference(rows, h1.H1_MODE, "kept")}
    kalman = resampled[("Kalman", 0)]
    out = {}
    for label in DEEP:
        reproduced = point[label]["difference"]
        if abs(reproduced - committed_kept[label]) > 5e-5:
            raise SystemExit(f"MISMATCH {sub} {label}: reproduced {reproduced} vs committed {committed_kept[label]}; stopping")
        diff = np.mean([resampled[(label, s)] for s in replication.SEEDS], axis=0) - kalman
        low, high = bootstrap.percentile_ci(diff)
        out[label] = {"difference": reproduced, "two_se": point[label]["threshold"],
                      "trial_ci": [low, high], "ci_includes_0": bool(low <= 0 <= high)}
    return out, int(keep.sum())


def main():
    coverage = json.loads(COVERAGE_JSON.read_text())["coverage_reported"]
    selection = json.loads((REPO / "checks" / "item15_session_selection.json").read_text())
    synchrony = json.loads((REPO / "checks" / "unit_synchrony_item15.json").read_text())
    result = {"n_resamples": bootstrap.N_RESAMPLES, "coverage_gate_24_trials": coverage,
              "note": "descriptive; the frozen H1 verdicts are not re-decided", "monkeys": {}}
    for sub in ["sub-C", "sub-T"]:
        session = get_session(REPO / "data" / selection[sub]["chosen"]["file"])
        settings, kept = committed(sub)
        train = split_trials(session["trial_ids"])[0]
        rates = session["spikes"][train].mean(0) / session["bin_size"]
        pairs = [p["units"] for p in synchrony[sub]["flagged_pairs"] if p["flag"] == "duplicate"]
        n_trials = len(ub.TestTrials(session, split_trials(session["trial_ids"])[2]).ids)
        counts = bootstrap.resample_counts(n_trials, bootstrap.N_RESAMPLES)
        result["monkeys"][sub] = {"n_test_trials": n_trials}
        for variant in VARIANTS:
            drop = [] if variant == "all units" else replication.cluster_drop(pairs, rates)
            cis, n_units = run_variant(sub, session, settings, drop, {d: kept[(variant, d)] for d in DEEP}, counts)
            result["monkeys"][sub][variant] = {"n_units": n_units, **cis}
            for d, c in cis.items():
                print(f"  {sub} [{variant[:12]:12s}] {d:20s} kept - Kalman {c['difference']:+.3f} (2·SE {c['two_se']:.3f}); "
                      f"trial CI [{c['trial_ci'][0]:+.3f}, {c['trial_ci'][1]:+.3f}]{'  includes 0' if c['ci_includes_0'] else ''} "
                      f"(n={n_trials}; gate coverage {coverage:.3f})")
    OUT_JSON.write_text(json.dumps(result, indent=2) + "\n")
    print(f"all reproduction checks passed; saved {OUT_JSON}")


if __name__ == "__main__":
    main()
