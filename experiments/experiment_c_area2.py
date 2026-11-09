"""H7 (Experiment C): does area 2 separate sensed from self-generated movement? Spec (frozen
2026-11-09): docs/specs/h7-area2-v1.md. Data: area2_data.py (DANDI 000127 v0.220113.0359).

Epochs: passive = the bump in a passive trial, active = the reach in an active trial, each
aligned to its move_onset_time (onset bin = the bin containing it). A trial is used only if
every bin of the windows it needs is valid; dropped trials are counted.
Part 1: bump vs reach from mean raw rates over [onset, onset + 100 ms) (5 bins); L2 logistic
regression, C on each fold's validation trials (grid 10^-3..10^3; at an edge one extension,
adopted only if it gains at least one validation trial's worth of accuracy); blocked folds
(folds.make_folds on this session); balanced accuracy with a class-stratified trial bootstrap
(2,000). Baselines: chance 0.5, majority rate, kinematic control (mean and peak per axis of
hand velocity and acceleration in the window). Kinematics-matched set: Hungarian matching of
bumps to reaches on standardized mean velocity and mean acceleration over the window,
caliper 0.5 pooled SD, at least 30 pairs. Context control: [onset - 100 ms, onset) on both sets.
Part 2: Wiener filter (Experiment A grids, rule 10, re-selected per fold on validation)
trained on active trials' [onset - 100, onset + 500 ms) bins, tested on held-out folds'
active and passive [onset - 100, onset + 300 ms) bins; R² within each set, correlation, gain;
difference CI by independent trial bootstraps; speed-matched sensitivity; GRU secondary
(seeds 1-5); bump-trained reference (blocked CV within passive trials).
Rule 13: no duplicate units in this dataset (checks/unit_synchrony_area2.json): the
without-duplicates lines equal the main results.

Usage:  python experiments/experiment_c_area2.py     # writes results/experiment_c_area2.csv
"""
import csv
import sys
import time
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment
from sklearn.linear_model import LogisticRegression

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import area2_data
import bootstrap
import channel_loss_random as channel_loss
import folds as folds_module
import per_area
from common import ROOT, metrics, start_run, verdict_prefix
from decoders import active_units, causal_gaussian_smooth
from decoders.rnn import GRUDecoder

OUT_CSV = ROOT / "results" / "experiment_c_area2.csv"
C_GRID = [10.0 ** k for k in range(-3, 4)]
CALIPER = 0.5
MIN_PAIRS = 30
MIN_LOSS = 0.10
SEEDS = [1, 2, 3, 4, 5]
W = 5                                     # bins per 100 ms


def onset_bin(session, time_s):
    """Index of the bin whose [start, end) contains time_s."""
    starts = session["t"] - session["bin_size"] / 2
    return int(np.searchsorted(starts, time_s, side="right") - 1)


def match_pairs(a, b, caliper=CALIPER):
    """One-to-one optimal matching of rows of a [n_a, f] to rows of b [n_b, f] (features
    standardized by the pooled SD), keeping pairs within the caliper. Returns (i_a, i_b, d)."""
    pooled = np.vstack([a, b])
    mu, sd = pooled.mean(0), pooled.std(0) + 1e-12
    za, zb = (a - mu) / sd, (b - mu) / sd
    cost = np.linalg.norm(za[:, None, :] - zb[None, :, :], axis=2)
    ia, ib = linear_sum_assignment(cost)
    keep = cost[ia, ib] <= caliper
    return ia[keep], ib[keep], cost[ia, ib][keep]


def fit_logistic(Xtr, ytr, Xva, yva, Xte):
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6
    z = lambda X: (X - mu) / sd
    score = lambda c: (LogisticRegression(C=c, max_iter=5000).fit(z(Xtr), ytr).predict(z(Xva)) == yva).mean()
    scores = {c: score(c) for c in C_GRID}
    best = max(C_GRID, key=lambda c: (scores[c], -c))
    if best in (C_GRID[0], C_GRID[-1]):
        ext = best / 10 if best == C_GRID[0] else best * 10
        if score(ext) >= scores[best] + 1.0 / len(yva):               # one validation trial's worth
            best = ext
    return LogisticRegression(C=best, max_iter=5000).fit(z(Xtr), ytr).predict(z(Xte))


def balanced_accuracy_ci(truth, correct, n_resamples=bootstrap.N_RESAMPLES, seed=0):
    """Point balanced accuracy and 95% CI, resampling trials within each class."""
    rng = np.random.default_rng(seed)
    classes = np.unique(truth)
    point = float(np.mean([correct[truth == c].mean() for c in classes]))
    stats = []
    for _ in range(n_resamples):
        stats.append(np.mean([rng.choice(correct[truth == c], (truth == c).sum()).mean() for c in classes]))
    low, high = bootstrap.percentile_ci(np.array(stats))
    return point, low, high


def run(session):
    t_start = time.time()
    spikes, bin_size, velocity = session["spikes"], session["bin_size"], session["velocity"]
    trials = session["trials"]
    valid = session["valid"]
    T = len(session["t"])
    used = trials[(trials.result == "R") & trials.split.isin(area2_data.USED_SPLITS)]
    passive = {t: bool(r.ctr_hold_bump) for t, r in used.iterrows()}
    onset = {t: onset_bin(session, r.move_onset_time) for t, r in used.iterrows()}

    def window(t, a, b):
        return np.arange(onset[t] + a, onset[t] + b)

    need = {t: window(t, -W, 5 * W) if not passive[t] else window(t, -W, 3 * W) for t in used.index}
    ok = [t for t in used.index if need[t][0] >= 0 and need[t][-1] < T and valid[need[t]].all()]
    dropped = len(used) - len(ok)
    ids = np.array(sorted(ok))
    is_passive = np.array([passive[t] for t in ids])
    folds = folds_module.make_folds(session["trial_ids"])
    rows = []

    def add(part, name, value, low="", high="", note=""):
        rows.append({"part": part, "quantity": name, "value": value, "ci_low": low, "ci_high": high, "note": note})

    # ---------------- Part 1 ----------------
    rate = lambda t, a, b, units: spikes[window(t, a, b)][:, units].mean(0) / bin_size
    vel_bins = lambda t, a, b: velocity[np.arange(onset[t] + a - 1, onset[t] + b)]     # includes the bin before

    def kin_features(t, a, b):
        v = vel_bins(t, a, b)
        acc = np.diff(v, axis=0) / bin_size
        v = v[1:]
        return np.concatenate([v.mean(0), np.abs(v).max(0), acc.mean(0), np.abs(acc).max(0)])

    def matching_features(t):
        v = velocity[window(t, 0, W)]
        a = (velocity[onset[t] + W - 1] - velocity[onset[t] - 1]) / (W * bin_size)
        return np.concatenate([v.mean(0), a])

    def classify(trial_set, features_of):
        truth, correct = [], []
        for fold in folds:
            split = {k: [t for t in trial_set if t in set(v)] for k, v in
                     [("train", fold.train_trials), ("val", fold.val_trials), ("test", fold.test_trials)]}
            if not split["test"] or len(set(passive[t] for t in split["train"])) < 2:
                continue
            X = {k: np.array([features_of(t, fold) for t in v]) for k, v in split.items()}
            y = {k: np.array([passive[t] for t in v]) for k, v in split.items()}
            pred = fit_logistic(X["train"], y["train"], X["val"], y["val"], X["test"])
            truth += list(y["test"]); correct += list(pred == y["test"])
        return balanced_accuracy_ci(np.array(truth), np.array(correct, dtype=float))

    def neural(a, b):
        def f(t, fold):
            units = np.flatnonzero(active_units(spikes, fold.train, bin_size, 0.5))
            return rate(t, a, b, units)
        return f

    majority = max(is_passive.mean(), 1 - is_passive.mean())
    bumps, reaches = ids[is_passive], ids[~is_passive]
    ia, ib, dist = match_pairs(np.array([matching_features(t) for t in bumps]), np.array([matching_features(t) for t in reaches]))
    matched = sorted(list(bumps[ia]) + list(reaches[ib]))
    add("1", "trials used / dropped (window not fully valid)", len(ids), note=f"dropped {dropped}; passive {is_passive.sum()}, active {(~is_passive).sum()}; majority rate {majority:.3f}")
    add("1", "matched pairs (caliper 0.5 pooled SD)", len(ia), note=f"median distance {np.median(dist):.3f}" if len(dist) else "")

    results = {}
    for set_name, trial_set in [("all trials", list(ids)), ("kinematics-matched", matched)]:
        if set_name == "kinematics-matched" and len(ia) < MIN_PAIRS:
            add("1", "kinematics-matched", "not testable", note=f"{len(ia)} < {MIN_PAIRS} pairs")
            continue
        for label, f in [("neural [onset, +100 ms)", neural(0, W)), ("context control: neural [onset - 100 ms, onset)", neural(-W, 0)),
                         ("kinematic control [onset, +100 ms)", lambda t, fold: kin_features(t, 0, W))]:
            point, low, high = classify(trial_set, f)
            results[(set_name, label)] = (point, low, high)
            add("1", f"{set_name}: {label} balanced accuracy", point, low, high)
        print(f"  Part 1 {set_name} done ({time.time() - t_start:.0f} s)")

    full = results.get(("all trials", "neural [onset, +100 ms)"))
    mat = results.get(("kinematics-matched", "neural [onset, +100 ms)"))
    part1 = bool(full and full[1] > max(0.5, majority) and mat and mat[1] > 0.5)
    context = any(results.get((s, "context control: neural [onset - 100 ms, onset)"), (0, 0, 0))[1] > 0.5
                  for s in ["all trials", "kinematics-matched"])
    add("1", "Part 1 rule", str(part1), note="confounded by task context (pre-onset CI clears chance)" if context else "pre-onset context control does not clear chance")

    # ---------------- Part 2 ----------------
    keep_all = active_units(spikes, np.isin(session["trial_ids"], ids), bin_size, 0.5)
    features = causal_gaussian_smooth(spikes[:, keep_all], channel_loss.SMOOTH_SD_BINS)
    y_filled = np.nan_to_num(velocity)

    def mask_of(trial_list, a, b):
        m = np.zeros(T, bool)
        for t in trial_list:
            m[window(t, a, b)] = True
        return m

    pred_wiener = np.full((T, 2), np.nan)
    pred_bump_ref = np.full((T, 2), np.nan)
    pred_gru = {s: np.full((T, 2), np.nan) for s in SEEDS}
    for fold in folds:
        tr_active = [t for t in ids if t in set(fold.train_trials) and not passive[t]]
        va_active = [t for t in ids if t in set(fold.val_trials) and not passive[t]]
        te = [t for t in ids if t in set(fold.test_trials)]
        train_m = mask_of(tr_active, -W, 5 * W) & fold.train
        val_m = mask_of(va_active, -W, 5 * W) & fold.val
        test_m = mask_of(te, -W, 3 * W)
        model, _, _ = per_area.fit_linear("Wiener", features, y_filled, train_m, val_m, session)
        pred_wiener[test_m] = model.predict(features, rows=test_m)
        tr_p = [t for t in ids if t in set(fold.train_trials) and passive[t]]
        va_p = [t for t in ids if t in set(fold.val_trials) and passive[t]]
        if tr_p and va_p:
            ref, _, _ = per_area.fit_linear("Wiener", features, y_filled, mask_of(tr_p, -W, 3 * W) & fold.train,
                                            mask_of(va_p, -W, 3 * W) & fold.val, session)
            te_p = mask_of([t for t in te if passive[t]], -W, 3 * W)
            pred_bump_ref[te_p] = ref.predict(features, rows=te_p)
        for s in SEEDS:
            gru = GRUDecoder(**channel_loss.CONFIG["GRU"], seed=s).fit(features, y_filled, train_m, val_m, fold.excluded)
            pred_gru[s][test_m] = gru.predict(features)[test_m]
        print(f"  Part 2 fold {fold.k} done ({time.time() - t_start:.0f} s)")

    sets = {"held-out reaches": [t for t in ids if not passive[t]], "bumps": [t for t in ids if passive[t]]}
    bins_of = {k: [window(t, -W, 3 * W) for t in v] for k, v in sets.items()}

    def score(pred, set_name, mask_extra=None):
        b = np.concatenate(bins_of[set_name])
        if mask_extra is not None:
            b = b[mask_extra[b]]
        y, p = velocity[b], pred[b]
        r2 = metrics(y, p)["r2"]
        gain = [float(np.polyfit(p[:, k], y[:, k], 1)[0]) for k in range(2)]
        corr = [float(np.corrcoef(p[:, k], y[:, k])[0, 1]) for k in range(2)]
        return r2, gain, corr

    stats = {k: bootstrap.trial_stats(velocity, pred_wiener, v) for k, v in bins_of.items()}
    counts = {k: bootstrap.resample_counts(len(v), bootstrap.N_RESAMPLES, seed=i) for i, (k, v) in enumerate(bins_of.items())}
    r2_draws = {k: bootstrap.r2_from_counts(stats[k], counts[k]) for k in bins_of}
    diff_low, diff_high = bootstrap.percentile_ci(r2_draws["held-out reaches"] - r2_draws["bumps"])
    r2 = {}
    for k in sets:
        r2[k], gain, corr = score(pred_wiener, k)
        low, high = bootstrap.percentile_ci(r2_draws[k])
        add("2", f"Wiener (trained on reaches) R² on {k}", r2[k], low, high,
            note=f"gain vx {gain[0]:.2f}, vy {gain[1]:.2f}; corr vx {corr[0]:.2f}, vy {corr[1]:.2f}")
    loss = r2["held-out reaches"] - r2["bumps"]
    part2 = loss > MIN_LOSS and diff_low > 0
    add("2", "loss = R²(reaches) - R²(bumps)", loss, diff_low, diff_high, note=f"Part 2 rule: {part2} (> {MIN_LOSS} and CI excludes 0)")
    speed = np.linalg.norm(np.nan_to_num(velocity), axis=1)
    rng_r = [np.concatenate(bins_of[k]) for k in sets]
    lo = max(speed[b].min() for b in rng_r); hi = min(speed[b].max() for b in rng_r)
    shared = (speed >= lo) & (speed <= hi)
    for k in sets:
        add("2", f"speed-matched (shared speed {lo:.1f}-{hi:.1f} cm/s) Wiener R² on {k}", score(pred_wiener, k, shared)[0], note="descriptive")
    for k in sets:
        vals = [score(pred_gru[s], k)[0] for s in SEEDS]
        add("2", f"GRU (secondary, seeds 1-5) R² on {k}", float(np.mean(vals)), note="per seed " + " ".join(f"{v:.3f}" for v in vals))
    ref_r2 = score(pred_bump_ref, "bumps")[0]
    hard = ref_r2 < r2["held-out reaches"] - MIN_LOSS
    add("2", "bump-trained reference: Wiener R² on held-out bumps", ref_r2,
        note=("bumps are hard to decode (reference > 0.10 below reach-on-reach): a reach->bump drop is worded as hard-to-decode bumps"
              if hard else "bumps are decodable when trained on bumps: a reach->bump drop is not explained by difficulty alone"))
    supported = part1 and part2
    add("H7", "verdict", str(supported), note=f"Part 1 {part1}{' (confounded by task context)' if context else ''}; Part 2 {part2}"
        f"{' (worded as hard-to-decode bumps)' if (part2 and hard) else ''}; rule 13: no duplicates, lines equal")
    with open(OUT_CSV, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    for r in rows:
        ci = f" [{r['ci_low']:.3f}, {r['ci_high']:.3f}]" if r["ci_low"] != "" else ""
        v = f"{r['value']:.3f}" if isinstance(r["value"], float) else str(r["value"])
        print(f"  {r['part']:3s} {r['quantity']:72s} {v}{ci}  {r['note']}")
    print(f"  {verdict_prefix()}H7: {'supported' if supported else 'not supported'}")
    print(f"saved {OUT_CSV} ({time.time() - t_start:.0f} s)")


if __name__ == "__main__":
    start_run([str(OUT_CSV.relative_to(ROOT))])
    run(area2_data.get_session())
