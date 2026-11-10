"""Descriptive, for Figure 1 (no verdicts): decoded vs true cursor velocity on one
representative Experiment A test trial (monkey M, day 0), for all four decoders.

Selection rule (fixed before any per-trial number was computed; Willa, 2026-11-09):
per test trial, R² of the seed-mean GRU prediction (seeds 1-5) over that trial's test bins;
the chosen trial is the one whose R² is closest to the median of the 28 per-trial values
(ties: the earlier trial).

Models exactly as experiments/channel_loss_random.py scores the clean condition (Experiment A
settings): Wiener and Kalman refit (deterministic); GRU and Transformer from the model cache,
seeds 1-5 (a cache miss raises; nothing is trained); prediction over the test block with the
500-bin warm start. Deep traces are the mean of the 5 seeds' predictions.

Usage:  python experiments/example_trial.py   # writes results/example_trial.csv and .json
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
import channel_loss_random as h1
import model_cache
import uncertainty_bootstrap as ub
from common import metrics, split_trials
from data import get_session, list_sessions
from decoders import KalmanDecoder, WienerDecoder, active_units, causal_gaussian_smooth

OUT_CSV = REPO / "results" / "example_trial.csv"
OUT_JSON = REPO / "results" / "example_trial.json"
DECODERS = ["GRU", "Transformer", "Wiener", "Kalman"]


def must_not_train():
    raise AssertionError("cache miss: this script only reads cached models")


def main():
    session = get_session(list_sessions().path[0])
    y = session["velocity"]
    train, val, test = split_trials(session["trial_ids"])
    keep = active_units(session["spikes"], train, session["bin_size"], h1.MIN_RATE_HZ)
    X = causal_gaussian_smooth(session["spikes"][:, keep], h1.SMOOTH_SD_BINS)
    s0 = max(0, np.flatnonzero(test)[0] - h1.WARMUP_BINS)
    Xs, ts = X[s0:], test[s0:]

    pred = {"Wiener": WienerDecoder(**h1.CONFIG["Wiener"]).fit(X, y, train).predict(Xs, rows=ts),
            "Kalman": KalmanDecoder(**h1.CONFIG["Kalman"]).fit(X, y, train, position=session["position"],
                                                            bin_size=session["bin_size"]).predict(Xs, rows=ts)}
    for label in ["GRU", "Transformer"]:
        per_seed = []
        for s in h1.REPORTED_SEEDS:
            config = h1.deep_cache_config(label, s, keep, train, val, session)
            m, _, _ = model_cache.get_or_train(label, config, must_not_train, h1.MODELS)
            per_seed.append(m.predict(Xs, rows=ts))
        pred[label] = np.mean(per_seed, axis=0)

    y_test = y[test]
    trials = ub.TestTrials(session, test)
    position = {b: i for i, b in enumerate(np.flatnonzero(test))}
    bins = {tid: np.array([position[b] for b in tb]) for tid, tb in zip(trials.ids, trials.bins(np.ones(len(y), bool)))}
    per_trial = {int(tid): {d: float(metrics(y_test[b], pred[d][b])["r2"]) for d in DECODERS} for tid, b in bins.items()}
    gru = np.array([per_trial[int(t)]["GRU"] for t in trials.ids])
    median = float(np.median(gru))
    chosen = int(trials.ids[int(np.argmin(np.abs(gru - median)))])     # argmin takes the earlier trial on ties

    b = bins[chosen]
    test_index = np.flatnonzero(test)[b]
    t0 = session["t"][test_index[0]]
    row = session["trials"].loc[chosen]
    frame = {"bin": test_index, "time_s": session["t"][test_index] - t0,
             "true_vx": y_test[b, 0], "true_vy": y_test[b, 1]}
    for d in DECODERS:
        frame[f"{d}_vx"], frame[f"{d}_vy"] = pred[d][b, 0], pred[d][b, 1]
    pd.DataFrame(frame).to_csv(OUT_CSV, index=False)
    OUT_JSON.write_text(json.dumps({
        "rule": "test trial whose seed-mean GRU R² is closest to the median of the 28 per-trial values (ties: earlier)",
        "chosen_trial": chosen, "n_test_trials": len(trials.ids), "median_gru_r2": median,
        "chosen_trial_r2": per_trial[chosen], "target_id": int(row["target_id"]),
        "target_on_s": float(row["target_on_time"] - t0), "go_cue_s": float(row["go_cue_time"] - t0),
        "per_trial_r2": per_trial}, indent=2) + "\n")
    print(f"trial {chosen}: GRU R² {per_trial[chosen]['GRU']:.3f} (median {median:.3f}); "
          + ", ".join(f"{d} {per_trial[chosen][d]:.3f}" for d in DECODERS))


if __name__ == "__main__":
    main()
