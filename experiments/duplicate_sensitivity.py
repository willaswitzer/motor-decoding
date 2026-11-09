"""Post hoc, descriptive sensitivity check (Willa, 2026-11-09; no verdicts): the per-area
comparisons without the duplicate PMd units found by checks/unit_synchrony.py.

Duplicates: 8 cross-electrode PMd-PMd pairs whose spike trains coincide at zero lag
(index 0.77-0.95). Rule fixed before this run (lab notebook, 2026-11-09): drop the
lower-rate member of each pair, leaving 58 of 66 PMd units; M1 has none.
  - H3 as recorded (unmatched): all 34 M1 units vs 10 random 34-unit PMd draws from the
    deduplicated pool (same seed as item 13's unmatched draws, UNMATCHED_SEED), every
    item 13 decoder (Wiener and Kalman re-selected per set with rule 10; GRU and Transformer
    at Experiment A settings, seeds 1-5, cached with a set spec marked "deduplicated"; the
    M1 models are item 13's own, loaded from the cache). Test R² above 10 cm/s (and all
    bins); effect M1 - PMd as item 13's unmatched effect, with its SE and a trial CI.
  - H6 as recorded (unmatched): logistic regression on the same deduplicated draws, blocked
    CV pooled over all trials, effect PMd - M1 as H6's unmatched effect.
Reported next to the frozen results (item 13 unmatched +0.375 to +0.423; H6 unmatched
-0.018).

Usage:  python experiments/duplicate_sensitivity.py    # writes results/duplicate_sensitivity.csv (~1 h, ~100 models)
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

OUT_CSV = ROOT / "results" / "duplicate_sensitivity.csv"
SYNCHRONY_JSON = ROOT / "checks" / "unit_synchrony.json"


def dropped_units(rates):
    """Lower-rate member of each duplicate pair (the rule fixed before this run)."""
    pairs = [p["units"] for p in json.loads(SYNCHRONY_JSON.read_text())["flagged_pairs"] if p["flag"] == "duplicate"]
    return sorted({min(p, key=lambda u: rates[u]) for p in pairs})


def run(session):
    t_start = time.time()
    velocity, spikes, bin_size = session["velocity"], session["spikes"], session["bin_size"]
    train, val, test = split_trials(session["trial_ids"])
    speed = np.linalg.norm(velocity, axis=1)
    m1, pmd, rates = unit_sets_module.experiment_a_units(session)
    drop = dropped_units(rates)
    pool = np.setdiff1d(pmd, drop)
    draws = unit_sets_module.unmatched_draws(pool)
    print(f"dropped {drop}; PMd pool {len(pool)} of {len(pmd)}")
    rows = [{"analysis": "pool", "quantity": "dropped_units", "name": " ".join(map(str, drop)), "value": len(pool), "note": "PMd units kept"}]

    # H3, as recorded.
    subsets = {"moving_above_10cms": test & (speed > per_area.MOVING), "all": test}
    trials = ub.TestTrials(session, test)
    trial_bins = {s: trials.bins(m) for s, m in subsets.items()}
    resamples = bootstrap.resample_counts(len(trials.ids), bootstrap.N_RESAMPLES)
    sets = {"M1": (m1, {"kind": "unthinned", "area": "M1"})}
    for j, units in enumerate(draws):
        sets[f"PMd draw{j}"] = (units, {"kind": "unthinned", "area": "PMd", "draw": j, "deduplicated": True,
                                         "dropped_hash": per_area.model_cache.index_hash(np.array(drop))})
    r2, stats = {}, {}
    for name, (units, set_spec) in sets.items():
        features = causal_gaussian_smooth(spikes[:, units], channel_loss.SMOOTH_SD_BINS)
        predictions = {}
        for label in ["Wiener", "Kalman"]:
            model, _, _ = per_area.fit_linear(label, features, velocity, train, val, session)
            predictions[(label, 0)] = model.predict(features)
        for label in ["GRU", "Transformer"]:
            for seed in channel_loss.REPORTED_SEEDS:
                model, _ = per_area.deep_model(label, seed, features, velocity, train, val, session, units, set_spec,
                                               channel_loss.MODELS)
                predictions[(label, seed)] = model.predict(features)
        for (label, seed), prediction in predictions.items():
            for s, mask in subsets.items():
                r2[(label, name, seed, s)] = metrics(velocity[mask], prediction[mask])["r2"]
                stats[(label, name, seed, s)] = bootstrap.trial_stats(velocity, prediction, trial_bins[s])
        print(f"  H3 {name} done ({time.time() - t_start:.0f} s)")
    for s in subsets:
        for label in per_area.DECODERS:
            seeds = [0] if label in ("Wiener", "Kalman") else channel_loss.REPORTED_SEEDS
            pmd_r2 = np.array([[r2[(label, f"PMd draw{j}", sd, s)] for j in range(len(draws))] for sd in seeds])
            m1_r2 = np.array([r2[(label, "M1", sd, s)] for sd in seeds])
            effect, se = per_area.unmatched_effect(pmd_r2, m1_r2)
            diffs = np.mean([bootstrap.r2_from_counts(stats[(label, "M1", sd, s)], resamples)
                             - bootstrap.r2_from_counts(stats[(label, f"PMd draw{j}", sd, s)], resamples)
                             for sd in seeds for j in range(len(draws))], axis=0)
            low, high = bootstrap.percentile_ci(diffs)
            rows.append({"analysis": "H3", "quantity": "unmatched_effect_M1_minus_PMd_deduplicated", "name": f"{label} {s}",
                         "value": effect, "note": f"2·SE {2 * se:.3f}; trial CI [{low:+.3f}, {high:+.3f}]; M1 {m1_r2.mean():.3f}, PMd {pmd_r2.mean():.3f}"})

    # H6, as recorded (logistic).
    table = template.trial_table(session)
    primary = h6.windows(session, table, h6.WINDOW_OFFSET_S)
    trials_h6 = [t for t in sorted(table) if len(primary[t]) > 0]
    target = {t: table[t]["target"] for t in trials_h6}

    def pooled_accuracy(units):
        predictions = {}
        for fold in folds_module.make_folds(session["trial_ids"]):
            split = {k: [t for t in trials_h6 if t in set(ids)] for k, ids in
                     [("train", fold.train_trials), ("val", fold.val_trials), ("test", fold.test_trials)]}
            y = {k: np.array([target[t] for t in ids]) for k, ids in split.items()}
            X = {k: h6.mean_rates(spikes, bin_size, primary, ids, units) for k, ids in split.items()}
            pred, _ = h6.fit_logistic(X["train"], y["train"], X["val"], y["val"], X["test"])
            predictions.update(dict(zip(split["test"], pred)))
        return float(np.mean([predictions[t] == target[t] for t in sorted(predictions)]))

    m1_acc = pooled_accuracy(m1)
    pmd_acc = np.array([[pooled_accuracy(units) for units in draws]])
    effect, se = h6.area_effect(pmd_acc, np.array([m1_acc]))
    rows.append({"analysis": "H6", "quantity": "unmatched_effect_PMd_minus_M1_deduplicated", "name": "logistic (pooled CV accuracy)",
                 "value": effect, "note": f"2·SE {2 * se:.3f}; M1 {m1_acc:.3f}, PMd mean {pmd_acc.mean():.3f}"})

    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_CSV, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print("POST HOC, DESCRIPTIVE (no verdicts; the frozen results stand)")
    for row in rows:
        print(f"  {row['analysis']} {row['quantity']:44s} {row['name']:30s} {row['value']:+.3f}  {row['note']}")
    print(f"saved {OUT_CSV} ({time.time() - t_start:.0f} s)")


if __name__ == "__main__":
    start_run([str(OUT_CSV.relative_to(ROOT))])
    run(get_session(list_sessions().path[0]))
