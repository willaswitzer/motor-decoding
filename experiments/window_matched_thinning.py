"""Post hoc, descriptive (Willa, 2026-11-09; no verdicts): window-matched thinning for the
per-area comparisons. The frozen v2 analyses (item 13 / H3, H6 Part 2) thin each rate-
matched pair's faster unit to its partner's OVERALL training-bin rate; the scored windows
still differ in rate after that (H3: movement-window KS 0.44-0.50, M1 faster; H6:
delay-window KS 0.12-0.18, PMd faster), in the hypothesized direction in both. Here the
thinning rates come from the scored window instead, so the rates match where each analysis
scores:
  - H3: rates over Experiment A training bins with true speed > 10 cm/s; decoders Wiener
    and Kalman only (re-selected per set on validation with frozen rule 10, as item 13);
    test R² above 10 cm/s (and all bins); effect M1 - PMd paired per draw, 2·SE and a
    trial-bootstrap CI (28 test trials).
  - H6: rates over the primary delay windows (target onset + 200 ms to the go bin) of the
    Experiment A training trials; logistic regression only (as H6), blocked-CV folds
    pooled over all trials; effect PMd - M1 paired per draw, 2·SE.
Same pairs and draws as v2 (experiments/unit_sets.py). In each pair the unit faster IN
THE WINDOW is thinned, every count c becoming Binomial(c, r_slow / r_fast) over the whole
session, seed WINDOW_SEED_BASE + draw (recorded). Reported next to the frozen results,
with the window-rate KS after thinning and the overall-rate KS it leaves.

Usage:  python experiments/window_matched_thinning.py     # writes results/window_matched_thinning.csv
"""
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy.stats import ks_2samp

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import bootstrap
import channel_loss_random as channel_loss
import delay_target as h6
import folds as folds_module
import per_area
import template_baseline as template
import uncertainty_bootstrap as ub
import unit_sets as unit_sets_module
from common import ROOT, metrics, split_trials, start_run
from data import get_session, list_sessions
from decoders import causal_gaussian_smooth

OUT_CSV = ROOT / "results" / "window_matched_thinning.csv"
WINDOW_SEED_BASE = 3000
MOVING = 10.0


def window_thinned(spikes, pairs, window_rates, draw):
    """(m1_counts, pmd_counts) [T, n_pairs]: in each pair the unit faster in the window
    (window_rates, Hz) is thinned to its partner's window rate; seed WINDOW_SEED_BASE + draw."""
    rng = np.random.default_rng(WINDOW_SEED_BASE + draw)
    m1 = spikes[:, pairs[:, 0]].astype(np.int64).copy()
    pmd = spikes[:, pairs[:, 1]].astype(np.int64).copy()
    for k, (u_m1, u_pmd) in enumerate(pairs):
        r_m1, r_pmd = window_rates[u_m1], window_rates[u_pmd]
        if r_m1 > r_pmd > 0:
            m1[:, k] = rng.binomial(m1[:, k], r_pmd / r_m1)
        elif r_pmd > r_m1 > 0:
            pmd[:, k] = rng.binomial(pmd[:, k], r_m1 / r_pmd)
    return m1.astype(np.float32), pmd.astype(np.float32)


def log_rate_ks(a, b, mask, bin_size):
    rate = lambda c: np.log(np.maximum(c[mask].mean(0) / bin_size, 1e-3))
    return float(ks_2samp(rate(a), rate(b)).statistic), float(np.median(np.exp(rate(a)))), float(np.median(np.exp(rate(b))))


def run(session):
    t_start = time.time()
    spikes, bin_size, velocity = session["spikes"], session["bin_size"], session["velocity"]
    train, val, test = split_trials(session["trial_ids"])
    speed = np.linalg.norm(velocity, axis=1)
    sets = unit_sets_module.unit_sets(session)
    pairs = sets["pairs"]
    table = template.trial_table(session)
    primary = h6.windows(session, table, h6.WINDOW_OFFSET_S)
    train_ids = template.trial_ids_in(session, train)
    delay_train = np.zeros(len(velocity), bool)
    for t in train_ids:
        delay_train[primary[t]] = True
    moving_train = train & (speed > MOVING)
    windows = {"H3": moving_train, "H6": delay_train}
    rows = []

    for analysis, window in windows.items():
        window_rates = spikes[window].mean(0) / bin_size
        thinned = [window_thinned(spikes, p, window_rates, j) for j, p in enumerate(pairs)]
        for j, (m1, pmd) in enumerate(thinned):
            ks_w, med_m1_w, med_pmd_w = log_rate_ks(m1, pmd, window, bin_size)
            ks_o, med_m1_o, med_pmd_o = log_rate_ks(m1, pmd, train, bin_size)
            rows.append({"analysis": analysis, "quantity": "rate_ks", "name": f"draw {j} (seed {WINDOW_SEED_BASE + j})",
                         "value": ks_w, "note": f"window KS after thinning {ks_w:.3f} (median M1 {med_m1_w:.2f}, PMd {med_pmd_w:.2f} Hz); "
                                                f"overall-rate KS it leaves {ks_o:.3f} (median M1 {med_m1_o:.2f}, PMd {med_pmd_o:.2f} Hz)"})

        if analysis == "H3":
            subsets = {"moving_above_10cms": test & (speed > MOVING), "all": test}
            trials = ub.TestTrials(session, test)
            trial_bins = {s: trials.bins(m) for s, m in subsets.items()}
            resamples = bootstrap.resample_counts(len(trials.ids), bootstrap.N_RESAMPLES)
            for label in ["Wiener", "Kalman"]:
                r2 = {s: np.zeros((2, len(pairs))) for s in subsets}
                stats = {s: [[None] * len(pairs) for _ in range(2)] for s in subsets}
                for j, counts_pair in enumerate(thinned):
                    for a, counts in enumerate(counts_pair):
                        features = causal_gaussian_smooth(counts, channel_loss.SMOOTH_SD_BINS)
                        model, _, _ = per_area.fit_linear(label, features, velocity, train, val, session)
                        prediction = model.predict(features)
                        for s, mask in subsets.items():
                            r2[s][a, j] = metrics(velocity[mask], prediction[mask])["r2"]
                            stats[s][a][j] = bootstrap.trial_stats(velocity, prediction, trial_bins[s])
                for s in subsets:
                    effect, se = per_area.thinned_effect(r2[s][0][None], r2[s][1][None])
                    diffs = np.mean([bootstrap.r2_from_counts(stats[s][0][j], resamples)
                                     - bootstrap.r2_from_counts(stats[s][1][j], resamples) for j in range(len(pairs))], axis=0)
                    low, high = bootstrap.percentile_ci(diffs)
                    rows.append({"analysis": "H3", "quantity": "effect_M1_minus_PMd", "name": f"{label} {s}", "value": effect,
                                 "note": f"2·SE {2 * se:.3f}; trial CI [{low:+.3f}, {high:+.3f}]; M1 {r2[s][0].mean():.3f}, PMd {r2[s][1].mean():.3f}"})
                print(f"  H3 {label} done ({time.time() - t_start:.0f} s)")
        else:
            trials_h6 = [t for t in sorted(table) if len(primary[t]) > 0]
            target = {t: table[t]["target"] for t in trials_h6}
            accuracy = np.zeros((2, len(pairs)))
            correct_all = {}
            for j, counts_pair in enumerate(thinned):
                for a, counts in enumerate(counts_pair):
                    predictions = {}
                    for fold in folds_module.make_folds(session["trial_ids"]):
                        split = {k: [t for t in trials_h6 if t in set(ids)] for k, ids in
                                 [("train", fold.train_trials), ("val", fold.val_trials), ("test", fold.test_trials)]}
                        y = {k: np.array([target[t] for t in ids]) for k, ids in split.items()}
                        X = {k: h6.mean_rates(counts, bin_size, primary, ids, np.arange(counts.shape[1])) for k, ids in split.items()}
                        pred, _ = h6.fit_logistic(X["train"], y["train"], X["val"], y["val"], X["test"])
                        predictions.update(dict(zip(split["test"], pred)))
                    scored = sorted(predictions)
                    accuracy[a, j] = np.mean([predictions[t] == target[t] for t in scored])
            effect, se = h6.paired_area_effect(accuracy[1][None], accuracy[0][None])
            rows.append({"analysis": "H6", "quantity": "effect_PMd_minus_M1", "name": "logistic (pooled CV accuracy)", "value": effect,
                         "note": f"2·SE {2 * se:.3f}; M1 {accuracy[0].mean():.3f}, PMd {accuracy[1].mean():.3f}; per draw "
                                 + ", ".join(f"{d:+.3f}" for d in accuracy[1] - accuracy[0])})
            print(f"  H6 logistic done ({time.time() - t_start:.0f} s)")

    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_CSV, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print("POST HOC, DESCRIPTIVE (no verdicts; the frozen v2 results stand)")
    for row in rows:
        print(f"  {row['analysis']} {row['quantity']:22s} {row['name']:34s} {row['value']:+.3f}  {row['note']}")
    print(f"saved {OUT_CSV} ({time.time() - t_start:.0f} s)")


if __name__ == "__main__":
    start_run([str(OUT_CSV.relative_to(ROOT))])
    run(get_session(list_sessions().path[0]))
