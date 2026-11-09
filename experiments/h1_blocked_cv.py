"""H1 under blocked CV (robustness check; spec docs/specs/h1-blocked-cv-v1.md, frozen
2026-11-09). The frozen H1 verdict stays on the Experiment A block; this reports how H1's
comparisons behave when every trial is a test trial once. Folds: experiments/folds.py.

Per fold k (day 0, bin-end labels):
  - features: causal-smoothed rates of the fold's own filtered units (training bins);
  - Wiener, Kalman: Experiment A settings, refit with the fold's held_out guard;
  - GRU, Transformer: the item-9 fold models (cache); GRU+dropout, Transformer+dropout:
    trained per fold (or loaded) with the same masks and Experiment A's dropout settings,
    seeds 1-5 (experiments/blocked_cv.deep_model, which keys on the fold's masks);
  - loss: 10 draws of half the fold's units, drawn with seed DRAW_SEED + k, zeroed (their
    features set to 0) as in the frozen H1 measure; scored from 500 bins before the fold's
    first test bin (bin 0 when fewer exist) on the fold's test bins. Prediction stops at the
    fold's last test bin: every decoder is causal, so later bins cannot change it.
  - per-fold rule: channel_loss_random's frozen comparisons (compare_clean_accuracy,
    compare_with_reference on the kept fraction) on this fold's rows, the three parts
    reported ("holds in k/5 folds", descriptive).
Pooled (the whole-session check): for seed s and draw index j, each fold's draw-j lossy
prediction is placed on its test bins and all 182 trials are scored once; clean likewise.
The same frozen comparisons are applied to the pooled rows (draw j is a composite of five
independent per-fold subsets).
Trial-bootstrap CIs (182 trials, 2,000 resamples): pooled kept-fraction difference vs
Kalman for each deep decoder; per resample, kept = mean over seeds and draws of
lossy R² / clean R² on the resampled trials. Conditional on the fold models; the per-fold
range of the difference is given next to each.

Outputs: results.csv rows (experiment "h1_blocked_cv"), results/h1_blocked_cv_draws.csv,
results/h1_blocked_cv_summary.csv. Adds 50 models, so frozen rule 12's hook runs the suite.

Usage:  python experiments/h1_blocked_cv.py            # ~45 min
        python experiments/h1_blocked_cv.py --quick    # fold 1, seed 1, 2 draws; scratch/quick
"""
import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import blocked_cv
import bootstrap
import channel_loss_random as h1
import folds as folds_module
import uncertainty_bootstrap as ub
from common import QUICK_DIR, ROOT, log_result, metrics, quick_path, start_run, verdict_prefix
from data import get_session, list_sessions
from decoders import KalmanDecoder, WienerDecoder, active_units, causal_gaussian_smooth

DRAWS_CSV = ROOT / "results" / "h1_blocked_cv_draws.csv"
SUMMARY_CSV = ROOT / "results" / "h1_blocked_cv_summary.csv"
DECODERS = ["Wiener", "Kalman", "GRU", "GRU+dropout", "Transformer", "Transformer+dropout"]
DEEP = ["GRU", "GRU+dropout", "Transformer", "Transformer+dropout"]


def rule_parts(rows):
    """The frozen H1 rule's three parts on draw rows (channel_loss_random's own comparisons).
    Returns ({part: bool}, {decoder: kept-fraction comparison}, [clean comparisons])."""
    clean = h1.compare_clean_accuracy(rows)
    kept = {c["decoder"]: c for c in h1.compare_with_reference(rows, h1.H1_MODE, "kept")}
    parts = {"accuracy": all(c["difference"] > c["threshold"] for c in clean),
             "plain_more_fragile": all(kept[d]["difference"] < -kept[d]["threshold"] for d in h1.H1_PLAIN),
             "dropout_not_more_fragile": all(kept[d]["difference"] > -kept[d]["threshold"] for d in h1.H1_DROPOUT)}
    parts["all"] = all(parts.values())
    return parts, kept, clean


def run(session, quick=False):
    t_start = time.time()
    velocity = session["velocity"]
    all_folds = folds_module.make_folds(session["trial_ids"])
    folds = all_folds[:1] if quick else all_folds
    seeds = h1.REPORTED_SEEDS[:1] if quick else h1.REPORTED_SEEDS
    n_draws = 2 if quick else h1.N_DRAWS
    models_dir = QUICK_DIR / "models" if quick else h1.MODELS
    T = len(velocity)

    draw_rows = []                                  # all folds, with a "fold" column
    pooled = {}                                     # (decoder, seed, draw or -1) -> [T, 2]
    for fold in folds:
        keep = active_units(session["spikes"], fold.train, session["bin_size"], h1.MIN_RATE_HZ)
        features = causal_gaussian_smooth(session["spikes"][:, keep], h1.SMOOTH_SD_BINS)
        n_units = features.shape[1]
        rng = np.random.default_rng(h1.DRAW_SEED + fold.k)
        draws = [rng.choice(n_units, size=int(round(h1.H1_LOSS_FRAC * n_units)), replace=False)
                 for _ in range(n_draws)]
        test_bins = np.flatnonzero(fold.test)
        s0, e0 = max(0, test_bins[0] - h1.WARMUP_BINS), test_bins[-1] + 1
        Xs, ts = features[s0:e0], fold.test[s0:e0]

        def predict(model, units):
            Xd = Xs.copy()
            Xd[:, units] = 0.0
            full = np.zeros((T, 2), np.float32)
            full[fold.test] = model.predict(Xd, rows=ts)
            return full

        models = {("Wiener", 0): WienerDecoder(**h1.CONFIG["Wiener"]).fit(features, velocity, fold.train, fold.held_out),
                  ("Kalman", 0): KalmanDecoder(**h1.CONFIG["Kalman"]).fit(
                      features, velocity, fold.train, position=session["position"],
                      bin_size=session["bin_size"], held_out=fold.held_out)}
        for label in DEEP:
            for seed in seeds:
                model, trained = blocked_cv.deep_model(label, seed, features, velocity, fold, keep, session, models_dir)
                models[(label, seed)] = model
                print(f"  fold {fold.k} {label} seed {seed}: {'trained' if trained else 'cached'} ({time.time() - t_start:.0f} s)")

        for (label, seed), model in models.items():
            clean = predict(model, np.array([], int))
            pooled.setdefault((label, seed, -1), np.zeros((T, 2), np.float32))[fold.test] = clean[fold.test]
            clean_r2 = metrics(velocity[fold.test], clean[fold.test])["r2"]
            draw_rows.append({"fold": fold.k, "decoder": label, "seed": seed, "mode": "zeroed",
                              "loss_frac": 0.0, "draw": 0, "r2": clean_r2})
            lossy_r2 = []
            for j, units in enumerate(draws):
                lossy = predict(model, units)
                pooled.setdefault((label, seed, j), np.zeros((T, 2), np.float32))[fold.test] = lossy[fold.test]
                r2 = metrics(velocity[fold.test], lossy[fold.test])["r2"]
                lossy_r2.append(r2)
                draw_rows.append({"fold": fold.k, "decoder": label, "seed": seed, "mode": "zeroed",
                                  "loss_frac": h1.H1_LOSS_FRAC, "draw": j, "r2": r2})
            for condition, value, extra in [("clean", clean_r2, {}),
                                            (f"zeroed_loss{h1.H1_LOSS_FRAC:.2f}", float(np.mean(lossy_r2)),
                                             {"n_draws": len(lossy_r2), "r2_sd_over_draws": round(float(np.std(lossy_r2)), 4)})]:
                log_result({"experiment": "h1_blocked_cv", "session": session["session"], "decoder": label,
                            "condition": f"fold{fold.k}_{condition}", "seed": seed, "split": "test", "r2": round(value, 4),
                            "params": json.dumps({"fold": fold.k, "n_units": n_units, "draw_seed": h1.DRAW_SEED + fold.k,
                                                  "train_dropout": h1.TRAIN_DROPOUT if "+dropout" in label else 0.0, **extra})})
        print(f"fold {fold.k} done ({time.time() - t_start:.0f} s)")

    # Pooled rows over the folds run (all 5 in a full run: all 182 trials).
    all_test = np.zeros(T, bool)
    for fold in folds:
        all_test |= fold.test
    pooled_rows = []
    for (label, seed, j), prediction in pooled.items():
        r2 = metrics(velocity[all_test], prediction[all_test])["r2"]
        pooled_rows.append({"fold": "pooled", "decoder": label, "seed": seed, "mode": "zeroed",
                            "loss_frac": 0.0 if j < 0 else h1.H1_LOSS_FRAC, "draw": max(j, 0), "r2": r2})
        log_result({"experiment": "h1_blocked_cv", "session": session["session"], "decoder": label,
                    "condition": "pooled_clean" if j < 0 else f"pooled_zeroed_loss{h1.H1_LOSS_FRAC:.2f}_draw{j}",
                    "seed": seed, "split": "test", "r2": round(r2, 4),
                    "params": json.dumps({"folds": [f.k for f in folds]})})

    summary = []
    per_fold_kept = {d: [] for d in DEEP}
    for fold in folds:
        parts, kept, clean = rule_parts([r for r in draw_rows if r["fold"] == fold.k])
        summary.append({"scope": f"fold {fold.k}", **{f"part_{k}": v for k, v in parts.items()},
                        **{f"kept_diff_{d}": kept[d]["difference"] for d in DEEP},
                        **{f"kept_2se_{d}": kept[d]["threshold"] for d in DEEP},
                        **{f"clean_diff_{c['decoder']}": c["difference"] for c in clean}})
        for d in DEEP:
            per_fold_kept[d].append(kept[d]["difference"])
    parts, kept, clean = rule_parts(pooled_rows)
    summary.append({"scope": "pooled", **{f"part_{k}": v for k, v in parts.items()},
                    **{f"kept_diff_{d}": kept[d]["difference"] for d in DEEP},
                    **{f"kept_2se_{d}": kept[d]["threshold"] for d in DEEP},
                    **{f"clean_diff_{c['decoder']}": c["difference"] for c in clean}})

    # Trial-bootstrap CIs on the pooled kept-fraction differences vs Kalman.
    trials = ub.TestTrials(session, all_test)
    bins = trials.bins(np.ones(T, bool))
    resamples = bootstrap.resample_counts(len(trials.ids), bootstrap.N_RESAMPLES)
    r2_resampled = lambda key: bootstrap.r2_from_counts(bootstrap.trial_stats(velocity, pooled[key], bins), resamples)

    def kept_resampled(label, label_seeds):
        return np.mean([r2_resampled((label, s, j)) / r2_resampled((label, s, -1))
                        for s in label_seeds for j in range(n_draws)], axis=0)

    kalman_kept = kept_resampled("Kalman", [0])
    cis = []
    for d in DEEP:
        low, high = bootstrap.percentile_ci(kept_resampled(d, seeds) - kalman_kept)
        cis.append({"decoder": d, "pooled_kept_diff": kept[d]["difference"], "pooled_2se": kept[d]["threshold"],
                    "trial_ci_low": low, "trial_ci_high": high,
                    "per_fold_min": min(per_fold_kept[d]), "per_fold_max": max(per_fold_kept[d])})

    draws_out = quick_path(DRAWS_CSV) if quick else DRAWS_CSV
    summary_out = quick_path(SUMMARY_CSV) if quick else SUMMARY_CSV
    draws_out.parent.mkdir(parents=True, exist_ok=True)
    with open(draws_out, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(draw_rows[0]))
        writer.writeheader()
        writer.writerows(draw_rows + pooled_rows)
    with open(summary_out, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary[0]) + ["ci_decoder", "trial_ci_low", "trial_ci_high",
                                                                   "per_fold_min", "per_fold_max"])
        writer.writeheader()
        writer.writerows(summary)
        for c in cis:
            writer.writerow({"scope": "pooled trial CI", "ci_decoder": c["decoder"], "trial_ci_low": c["trial_ci_low"],
                             "trial_ci_high": c["trial_ci_high"], "per_fold_min": c["per_fold_min"],
                             "per_fold_max": c["per_fold_max"]})

    for row in summary:
        print(f"  {row['scope']:8s} accuracy {row['part_accuracy']}, plain more fragile {row['part_plain_more_fragile']}, "
              f"dropout not more fragile {row['part_dropout_not_more_fragile']} -> all {row['part_all']}")
    for c in cis:
        print(f"  pooled kept fraction, {c['decoder']:20s} - Kalman {c['pooled_kept_diff']:+.3f} (2·SE {c['pooled_2se']:.3f}); "
              f"trial CI [{c['trial_ci_low']:+.3f}, {c['trial_ci_high']:+.3f}]; folds {c['per_fold_min']:+.3f} to {c['per_fold_max']:+.3f}")
    n_hold = sum(r["part_all"] for r in summary if r["scope"].startswith("fold"))
    print(f"  {verdict_prefix()}H1 under blocked CV (descriptive; the frozen verdict stays on the Experiment A block): "
          f"holds in {n_hold}/{len(folds)} folds; pooled whole session: {'holds' if parts['all'] else 'does not hold'}")
    print(f"saved {draws_out}, {summary_out} ({time.time() - t_start:.0f} s)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true", help="fold 1, seed 1, 2 draws; scratch/quick")
    parser.add_argument("--allow-dirty", action="store_true", help="run on a dirty tree (quick checks only)")
    args = parser.parse_args()
    start_run([str(DRAWS_CSV.relative_to(ROOT)), str(SUMMARY_CSV.relative_to(ROOT))],
              allow_dirty=args.allow_dirty, quick=args.quick)
    run(get_session(list_sessions().path[0]), quick=args.quick)
