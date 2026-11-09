"""Descriptive, post hoc (Willa, 2026-11-09; no verdict; H7 is decided): two paired comparisons
that size how much of H7 Part 1 goes beyond kinematics and beyond task context. Same trials,
folds, windows, classifier and C selection as experiments/experiment_c_area2.py.

  a. Nested, on all 364 trials, [onset, onset + 100 ms): balanced accuracy of kinematics +
     neural (the kinematic control's 8 features concatenated with the units' mean rates) vs
     kinematics alone; paired difference.
  b. Post-onset [onset, +100 ms) vs pre-onset [onset - 100 ms, onset) neural accuracy, paired
     by trial, on all trials and on the kinematics-matched set (the 39 pairs).
Paired difference CI: class-stratified trial bootstrap (2,000 resamples): each resample draws
trials with replacement within each class, and both arms are scored on the same draw.

Usage:  python checks/h7_paired_comparisons.py     # writes checks/h7_paired_comparisons.json
"""
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "experiments"))
sys.path.insert(0, str(REPO))
import area2_data
import experiment_c_area2 as c
import folds as folds_module
from decoders import active_units

OUT_JSON = REPO / "checks" / "h7_paired_comparisons.json"
N_RESAMPLES = 2000
W = c.W


def main():
    s = area2_data.get_session()
    spikes, bin_size, velocity, trials = s["spikes"], s["bin_size"], s["velocity"], s["trials"]
    used = trials[(trials.result == "R") & trials.split.isin(area2_data.USED_SPLITS)]
    passive = {t: bool(r.ctr_hold_bump) for t, r in used.iterrows()}
    onset = {t: c.onset_bin(s, r.move_onset_time) for t, r in used.iterrows()}
    ids = np.array(sorted(used.index))
    folds = folds_module.make_folds(s["trial_ids"])
    window = lambda t, a, b: np.arange(onset[t] + a, onset[t] + b)

    def kin(t):
        v = velocity[np.arange(onset[t] - 1, onset[t] + W)]
        acc = np.diff(v, axis=0) / bin_size
        v = v[1:]
        return np.concatenate([v.mean(0), np.abs(v).max(0), acc.mean(0), np.abs(acc).max(0)])

    def rates(t, a, b, units):
        return spikes[window(t, a, b)][:, units].mean(0) / bin_size

    def per_trial_correct(trial_set, features_of):
        out = {}
        for fold in folds:
            split = {k: [t for t in trial_set if t in set(v)] for k, v in
                     [("train", fold.train_trials), ("val", fold.val_trials), ("test", fold.test_trials)]}
            if not split["test"] or len(set(passive[t] for t in split["train"])) < 2:
                continue
            units = np.flatnonzero(active_units(spikes, fold.train, bin_size, 0.5))
            X = {k: np.array([features_of(t, units) for t in v]) for k, v in split.items()}
            y = {k: np.array([passive[t] for t in v]) for k, v in split.items()}
            pred = c.fit_logistic(X["train"], y["train"], X["val"], y["val"], X["test"])
            out.update({t: bool(p == yy) for t, p, yy in zip(split["test"], pred, y["test"])})
        return out

    def paired(trial_set, arm_a, arm_b, seed):
        ca, cb = per_trial_correct(trial_set, arm_a), per_trial_correct(trial_set, arm_b)
        scored = sorted(set(ca) & set(cb))
        truth = np.array([passive[t] for t in scored])
        a = np.array([ca[t] for t in scored], float)
        b = np.array([cb[t] for t in scored], float)
        bal = lambda x, idx: np.mean([x[idx[k]].mean() for k in idx])
        groups = {k: np.flatnonzero(truth == k) for k in (True, False)}
        point = (bal(a, groups), bal(b, groups))
        rng = np.random.default_rng(seed)
        diffs = []
        for _ in range(N_RESAMPLES):
            draw = {k: rng.choice(g, len(g)) for k, g in groups.items()}
            diffs.append(bal(a, draw) - bal(b, draw))
        low, high = np.percentile(diffs, [2.5, 97.5])
        return {"n_trials": len(scored), "arm_a": point[0], "arm_b": point[1], "difference": point[0] - point[1],
                "ci": [float(low), float(high)]}

    bumps = ids[[passive[t] for t in ids]]
    reaches = ids[[not passive[t] for t in ids]]
    feat = lambda t: np.concatenate([velocity[window(t, 0, W)].mean(0),
                                     (velocity[onset[t] + W - 1] - velocity[onset[t] - 1]) / (W * bin_size)])
    ia, ib, _ = c.match_pairs(np.array([feat(t) for t in bumps]), np.array([feat(t) for t in reaches]))
    matched = sorted(list(bumps[ia]) + list(reaches[ib]))

    result = {
        "a_nested_kinematics_plus_neural_vs_kinematics_all_trials": paired(
            list(ids), lambda t, u: np.concatenate([kin(t), rates(t, 0, W, u)]), lambda t, u: kin(t), seed=1),
        "b_post_vs_pre_onset_neural_all_trials": paired(
            list(ids), lambda t, u: rates(t, 0, W, u), lambda t, u: rates(t, -W, 0, u), seed=2),
        "b_post_vs_pre_onset_neural_matched": paired(
            matched, lambda t, u: rates(t, 0, W, u), lambda t, u: rates(t, -W, 0, u), seed=3),
        "n_matched_pairs": int(len(ia)),
    }
    OUT_JSON.write_text(json.dumps(result, indent=2) + "\n")
    print("DESCRIPTIVE, POST HOC (H7 is decided)")
    for k, v in result.items():
        if isinstance(v, dict):
            print(f"  {k}: {v['arm_a']:.3f} vs {v['arm_b']:.3f}, difference {v['difference']:+.3f} "
                  f"[{v['ci'][0]:+.3f}, {v['ci'][1]:+.3f}] (n={v['n_trials']})")
    print(f"saved {OUT_JSON}")


if __name__ == "__main__":
    main()
