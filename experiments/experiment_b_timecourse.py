"""Experiment B, B4: target-decoding accuracy against time (spec, frozen 2026-11-09:
docs/specs/experiment-b-dynamics-v1.md). Descriptive, no verdict (H6 is decided separately).

Windows of 100 ms whose nominal start times step every 50 ms; on the 20 ms grid each window
starts at the first bin starting at or after its nominal time (as H6's +200 ms boundary),
so consecutive starts are 40 or 60 ms apart (50 ms on average), and spans 5 bins.
  - target-onset alignment: nominal starts -200 ms .. +900 ms (windows end by +1,000 ms);
    a trial is used for a window only if the window ends before its go bin (no post-go
    activity can enter), so the trial count falls with time; counts are written.
  - go-cue alignment: nominal starts -600 ms .. +200 ms relative to the go cue (windows end
    by +300 ms): post-go windows include movement, read with the cursor-velocity control.
Features: mean raw rate per unit in the window (as H6). Decoder: multinomial logistic
regression exactly as H6 (delay_target.fit_logistic: C on each fold's validation trials,
frozen rule 10), item 9's blocked-CV folds, predictions pooled over the trials eligible for
the window; accuracy with a 95% trial-bootstrap CI (2,000 resamples).
Unit sets: all units (each fold's own 0.5 Hz training filter, as H6); M1 (34 units); PMd as
recorded (item 13's 10 unmatched 34-unit draws; accuracy averaged over draws); PMd and M1 at
equal firing rate (item 13's thinned pairs, with the thinning rates matched WITHIN each
window: the pair's rates over that window's bins on the Experiment A training trials).
Controls drawn per window: chance 12.5%, the majority-class rate of the eligible trials,
and the cursor-velocity control (logistic on mean cursor vx, vy in the window).
Rule 13: all units and PMd as recorded are also run without the duplicate PMd units.

Outputs: results/experiment_b_timecourse.csv, figures/experiment_b_timecourse.png.

Usage:  python experiments/experiment_b_timecourse.py
"""
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import bootstrap
import delay_target as h6
import folds as folds_module
import template_baseline as template
import unit_sets as unit_sets_module
from common import FIGURES, ROOT, split_trials, start_run
from data import get_session, list_sessions
from decoders import active_units

OUT_CSV = ROOT / "results" / "experiment_b_timecourse.csv"
FIGURE = FIGURES / "experiment_b_timecourse.png"
WINDOW_BINS = 5
ALIGNMENTS = {"target_onset": (np.arange(-200, 901, 50), "target_on_time"),
              "go_cue": (np.arange(-600, 201, 50), "go_cue_time")}
SYNCHRONY_JSON = ROOT / "checks" / "unit_synchrony.json"
WINDOW_SEED_BASE = 4000


def window_thinned(spikes, pairs, window_rates, draw, seed_base):
    """(m1, pmd) counts [T, n_pairs]: in each pair the unit faster in the window thinned to
    its partner's window rate (Binomial), seed seed_base + draw."""
    rng = np.random.default_rng(seed_base + draw)
    m1 = spikes[:, pairs[:, 0]].astype(np.int64).copy()
    pmd = spikes[:, pairs[:, 1]].astype(np.int64).copy()
    for k, (a, b) in enumerate(pairs):
        ra, rb = window_rates[a], window_rates[b]
        if ra > rb > 0:
            m1[:, k] = rng.binomial(m1[:, k], rb / ra)
        elif rb > ra > 0:
            pmd[:, k] = rng.binomial(pmd[:, k], ra / rb)
    return m1.astype(np.float32), pmd.astype(np.float32)


def run(session):
    t_start = time.time()
    spikes, bin_size, velocity = session["spikes"], session["bin_size"], session["velocity"]
    table = template.trial_table(session)
    trials_all = sorted(table)
    target = {t: table[t]["target"] for t in trials_all}
    bin_starts = session["t"] - bin_size / 2
    folds = folds_module.make_folds(session["trial_ids"])
    ea_train = split_trials(session["trial_ids"])[0]
    ea_train_ids = set(template.trial_ids_in(session, ea_train))
    sets = unit_sets_module.unit_sets(session)
    m1_units = sets["M1"]
    _, pmd_all, rates_ea = unit_sets_module.experiment_a_units(session)
    pairs_dup = [p["units"] for p in json.loads(SYNCHRONY_JSON.read_text())["flagged_pairs"] if p["flag"] == "duplicate"]
    drop = sorted({min(p, key=lambda u: rates_ea[u]) for p in pairs_dup})
    unmatched_dedup = unit_sets_module.unmatched_draws(np.setdiff1d(pmd_all, drop))
    rows = []

    def decode(window_of, eligible, features_of, name):
        """Pooled CV predictions for the eligible trials; features_of(trials) -> [n, f]."""
        predictions = {}
        for fold in folds:
            split = {k: [t for t in eligible if t in set(ids)] for k, ids in
                     [("train", fold.train_trials), ("val", fold.val_trials), ("test", fold.test_trials)]}
            if min(len(v) for v in split.values()) == 0:
                continue
            y = {k: np.array([target[t] for t in ids]) for k, ids in split.items()}
            X = {k: features_of(ids, fold) for k, ids in split.items()}
            pred, _ = h6.fit_logistic(X["train"], y["train"], X["val"], y["val"], X["test"])
            predictions.update(dict(zip(split["test"], pred)))
        scored = sorted(predictions)
        return np.array([predictions[t] == target[t] for t in scored]), scored

    for alignment, (starts_ms, column) in ALIGNMENTS.items():
        for start_ms in starts_ms:
            window = {}
            for t in trials_all:
                event = session["trials"].loc[t, column]
                first = int(np.searchsorted(bin_starts, event + start_ms / 1000, side="left"))
                window[t] = np.arange(first, first + WINDOW_BINS)
            if alignment == "target_onset":
                eligible = [t for t in trials_all if window[t][-1] < table[t]["go_bin"]]
            else:
                eligible = [t for t in trials_all if window[t][-1] <= table[t]["bins"][-1]]
            if len(eligible) < 40:
                continue
            counts = bootstrap.resample_counts(len(eligible), bootstrap.N_RESAMPLES)
            majority = float(np.bincount([target[t] for t in eligible], minlength=8).max() / len(eligible))

            def rate_features(units, source=spikes):
                return lambda ids, fold: h6.mean_rates(source, bin_size, window, ids, units)

            def per_fold_keep(ids, fold):
                keep = np.flatnonzero(active_units(spikes, fold.train, bin_size, h6.MIN_RATE_HZ))
                return h6.mean_rates(spikes, bin_size, window, ids, keep)

            def per_fold_keep_dedup(ids, fold):
                keep = np.setdiff1d(np.flatnonzero(active_units(spikes, fold.train, bin_size, h6.MIN_RATE_HZ)), drop)
                return h6.mean_rates(spikes, bin_size, window, ids, keep)

            results = {}
            results["all units"] = [decode(window, eligible, per_fold_keep, "all")[0]]
            results["all units without duplicates"] = [decode(window, eligible, per_fold_keep_dedup, "all-dup")[0]]
            results["M1"] = [decode(window, eligible, rate_features(m1_units), "M1")[0]]
            results["PMd as recorded"] = [decode(window, eligible, rate_features(u), "PMd")[0] for u in sets["pmd_unmatched"]]
            results["PMd as recorded without duplicates"] = [decode(window, eligible, rate_features(u), "PMd-dup")[0]
                                                             for u in unmatched_dedup]
            train_eligible = [t for t in eligible if t in ea_train_ids]
            train_bins = np.concatenate([window[t] for t in train_eligible])
            window_rates = spikes[train_bins].mean(0) / bin_size
            m1_thin, pmd_thin = [], []
            for j, p in enumerate(sets["pairs"]):
                a, b = window_thinned(spikes, p, window_rates, j, WINDOW_SEED_BASE)
                idx = np.arange(a.shape[1])
                m1_thin.append(decode(window, eligible, rate_features(idx, a), "M1-thin")[0])
                pmd_thin.append(decode(window, eligible, rate_features(idx, b), "PMd-thin")[0])
            results["M1 at equal rate (thinned in window)"] = m1_thin
            results["PMd at equal rate (thinned in window)"] = pmd_thin
            velocity_features = lambda ids, fold: np.array([velocity[window[t]].mean(0) for t in ids])
            results["cursor-velocity control"] = [decode(window, eligible, velocity_features, "kin")[0]]

            for name, correct_list in results.items():
                correct = np.array(correct_list, dtype=float)                     # [draws, n]
                point = float(correct.mean())
                resampled = (counts @ correct.T / counts.sum(1, keepdims=True)).mean(1)
                low, high = bootstrap.percentile_ci(resampled)
                rows.append({"alignment": alignment, "window_start_ms": int(start_ms), "unit_set": name,
                             "n_trials": len(eligible), "n_draws": len(correct_list), "accuracy": point,
                             "ci_low": low, "ci_high": high, "majority_rate": majority, "chance": 0.125})
        print(f"  {alignment} done ({time.time() - t_start:.0f} s)")

    with open(OUT_CSV, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True, gridspec_kw={"width_ratios": [1.3, 1]})
    styles = {"all units": "k", "M1": "tab:blue", "PMd as recorded": "tab:orange",
              "PMd at equal rate (thinned in window)": "tab:red", "M1 at equal rate (thinned in window)": "tab:cyan",
              "cursor-velocity control": "tab:gray"}
    for ax, alignment in zip(axes, ALIGNMENTS):
        sub = [r for r in rows if r["alignment"] == alignment]
        for name, color in styles.items():
            pts = [r for r in sub if r["unit_set"] == name]
            x = [r["window_start_ms"] + 50 for r in pts]                      # window centre
            ax.plot(x, [r["accuracy"] for r in pts], color=color, lw=1.4, label=name,
                    ls="--" if "control" in name else "-")
            ax.fill_between(x, [r["ci_low"] for r in pts], [r["ci_high"] for r in pts], color=color, alpha=0.12)
        major = [r for r in sub if r["unit_set"] == "all units"]
        ax.plot([r["window_start_ms"] + 50 for r in major], [r["majority_rate"] for r in major], color="k", lw=0.8, ls=":")
        ax.axhline(0.125, color="k", lw=0.6)
        ax.axvline(0, color="k", lw=0.6)
        ax.set_xlabel("window centre (ms) from " + ("target onset" if alignment == "target_onset" else "go cue"))
    axes[0].set_ylabel("target accuracy (pooled CV)")
    axes[1].legend(fontsize=6, loc="upper left")
    fig.suptitle("Target decoding over time (day 0; descriptive; dotted = majority class, line = chance)", fontsize=9)
    FIGURE.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURE, dpi=150, bbox_inches="tight")
    print("DESCRIPTIVE (no verdict)")
    for r in rows:
        if r["window_start_ms"] in (-200, 0, 200, 400, 600, 800) or r["alignment"] == "go_cue" and r["window_start_ms"] in (-600, -200, 0, 200):
            print(f"  {r['alignment']:12s} {r['window_start_ms']:5d} {r['unit_set']:40s} {r['accuracy']:.3f} "
                  f"[{r['ci_low']:.3f}, {r['ci_high']:.3f}] n={r['n_trials']} majority {r['majority_rate']:.3f}")
    print(f"saved {OUT_CSV}, {FIGURE} ({time.time() - t_start:.0f} s)")


if __name__ == "__main__":
    start_run([str(OUT_CSV.relative_to(ROOT)), str(FIGURE.relative_to(ROOT))])
    run(get_session(list_sessions().path[0]))
