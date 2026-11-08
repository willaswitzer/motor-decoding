"""Blocked 5-fold CV of the Experiment A decoders (backlog item 9). Spec:
docs/specs/uncertainty-and-blocked-cv-v1.md, Part B (frozen 2026-11-08); folds from
experiments/folds.py.

For each test fold (day 0, bin-end labels):
  - the 0.5 Hz unit filter and every decoder's z-scoring are refit on that fold's
    training bins only; features are the causal-smoothed rates of the kept units;
  - Wiener and Kalman at Experiment A's settings (no per-fold re-selection), with the
    fold's held_out mask (their fits raise if a training row reaches held-out data);
  - GRU and Transformer at Experiment A's settings, seeds 1-5, trained with the fold's
    excluded mask (no training chunk contains a validation, test or purged bin) and
    cached by full configuration (the mask hash included); no dropout variants;
  - the fair template (go-cue aligned, zero before the go cue), built from the fold's
    training trials only and scored on its test block;
  - test R² on the fold's bins: all bins (primary) and true speed > 10 cm/s, per fold
    and POOLED: each decoder's test-fold predictions concatenated over all 5 folds (all
    182 trials; deep decoders pooled per seed, then averaged), the whole-session estimate;
  - per fold: deep - template margins, and the hold/move mix of the test block (fraction
    of test bins before the go cue; fraction with true speed > 10 cm/s).

Rule fixed in the spec: "deep > linear" holds under blocked CV if, in every fold, both
deep decoders' seed-mean R² exceed both linear decoders' R². The full order
GRU > Transformer > Wiener > Kalman is reported descriptively, with per-pair fold counts;
no verdict on GRU vs Transformer. Stated in advance: Experiment A's settings were
selected on validation trials 127-153 (19 in fold 4's test block, 8 in fold 5's); fold 5
contains the whole Experiment A test block; in fold 1 the GRU's stateful validation
scoring carries test-period spikes (not labels) into validation (early stopping only).

Outputs: results.csv rows (experiment "blocked_cv", condition "fold<k>_all" /
"fold<k>_moving_above_10cms"), results/blocked_cv_summary.csv, and the rule line.

Usage:  python experiments/blocked_cv.py            # about 70 min (100 deep models)
        python experiments/blocked_cv.py --quick    # fold 1, seed 1; scratch/quick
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
import channel_loss_random as channel_loss
import decoder_movement_residual as analysis
import folds as folds_module
import model_cache
import template_baseline as template
from common import QUICK_DIR, ROOT, log_result, metrics, quick_path, start_run, verdict_prefix
from data import get_session, list_sessions
from decoders import KalmanDecoder, WienerDecoder, active_units, causal_gaussian_smooth

SUMMARY_CSV = ROOT / "results" / "blocked_cv_summary.csv"
MOVING = 10.0
DEEP = ["GRU", "Transformer"]
LINEAR = ["Wiener", "Kalman"]
ORDER = ["GRU", "Transformer", "Wiener", "Kalman"]
TEMPLATE = template.VARIANTS["fair"]


def deep_model(label, seed, features, velocity, fold, keep, session, models_dir):
    """A cached or newly trained deep decoder for this fold (keyed by its full config,
    including the train, validation and excluded masks)."""
    decoder = channel_loss.deep_decoder(label, seed)
    session_dir = session["session"].split("_")[1]
    config = model_cache.cache_config(decoder, channel_loss.INPUT_SPEC, channel_loss.target_spec(session),
                                      session_dir, keep, fold.train, fold.val, excluded=fold.excluded)
    model, _, trained = model_cache.get_or_train(
        label, config, lambda: decoder.fit(features, velocity, fold.train, fold.val, fold.excluded), models_dir)
    return model, trained


def run(session, quick=False):
    t_start = time.time()
    velocity = session["velocity"]
    speed = np.linalg.norm(velocity, axis=1)
    all_folds = folds_module.make_folds(session["trial_ids"])
    folds = all_folds[:1] if quick else all_folds
    seeds = channel_loss.REPORTED_SEEDS[:1] if quick else channel_loss.REPORTED_SEEDS
    models_dir = QUICK_DIR / "models" if quick else channel_loss.MODELS
    table = template.trial_table(session)
    aligned, _ = template.alignment_bins(table, velocity, "fair")
    pooled = {}                     # (decoder, seed) -> full-length prediction, test bins filled
    mix = []
    summary = []
    for fold in folds:
        keep = active_units(session["spikes"], fold.train, session["bin_size"], channel_loss.MIN_RATE_HZ)
        features = causal_gaussian_smooth(session["spikes"][:, keep], channel_loss.SMOOTH_SD_BINS)
        subsets = {"all": fold.test, "moving_above_10cms": fold.test & (speed > MOVING)}
        print(f"fold {fold.k}: test trials {fold.test_trials[0]}-{fold.test_trials[-1]} "
              f"({len(fold.test_trials)}), {int(keep.sum())} units, train bins {int(fold.train.sum())}")

        predictions = {("Wiener", 0): WienerDecoder(**channel_loss.CONFIG["Wiener"]).fit(
                           features, velocity, fold.train, fold.held_out).predict(features),
                       ("Kalman", 0): KalmanDecoder(**channel_loss.CONFIG["Kalman"]).fit(
                           features, velocity, fold.train, position=session["position"],
                           bin_size=session["bin_size"], held_out=fold.held_out).predict(features)}
        for label in DEEP:
            for seed in seeds:
                model, trained = deep_model(label, seed, features, velocity, fold, keep, session, models_dir)
                predictions[(label, seed)] = model.predict(features)
                print(f"  {label} seed {seed}: {'trained' if trained else 'cached'} "
                      f"(val R² {model.val_r2:.3f}, {model.epochs_run} epochs; {time.time() - t_start:.0f} s)")

        templates = template.build_templates(velocity, table, aligned, list(fold.train_trials))
        predictions[(TEMPLATE, 0)] = template.predict(templates, table, aligned, list(fold.test_trials),
                                                      len(velocity), zero_before_go=True)
        post_go = analysis.post_go_mask(table, list(fold.test_trials), len(velocity))
        mix.append({"fold": fold.k, "pre_go_fraction": float((fold.test & ~post_go).sum() / fold.test.sum()),
                    "moving_fraction": float(subsets["moving_above_10cms"].sum() / fold.test.sum())})

        for (label, seed), prediction in predictions.items():
            filled = pooled.setdefault((label, seed), np.zeros_like(velocity, dtype=np.float32))
            filled[fold.test] = prediction[fold.test]
            for subset, mask in subsets.items():
                m = metrics(velocity[mask], prediction[mask])
                log_result({"experiment": "blocked_cv", "session": session["session"], "decoder": label,
                            "condition": f"fold{fold.k}_{subset}", "seed": seed, "split": "test", **m,
                            "params": json.dumps({"fold": fold.k, "n_test_trials": len(fold.test_trials),
                                                  "n_units": int(keep.sum()), "subset": subset,
                                                  "purge_bins": folds_module.PURGE_BINS})})
                summary.append({"fold": fold.k, "decoder": label, "seed": seed, "subset": subset,
                                "n_bins": int(mask.sum()), "r2": m["r2"]})

    # Pooled over the test folds run (all 5 in a full run: every rewarded trial).
    all_test = np.zeros(len(velocity), bool)
    for fold in folds:
        all_test |= fold.test
    pooled_subsets = {"all": all_test, "moving_above_10cms": all_test & (speed > MOVING)}
    for (label, seed), prediction in pooled.items():
        for subset, mask in pooled_subsets.items():
            m = metrics(velocity[mask], prediction[mask])
            log_result({"experiment": "blocked_cv", "session": session["session"], "decoder": label,
                        "condition": f"pooled_{subset}", "seed": seed, "split": "test", **m,
                        "params": json.dumps({"folds": [f.k for f in folds], "subset": subset,
                                              "purge_bins": folds_module.PURGE_BINS})})
            summary.append({"fold": "pooled", "decoder": label, "seed": seed, "subset": subset,
                            "n_bins": int(mask.sum()), "r2": m["r2"]})

    out = quick_path(SUMMARY_CSV) if quick else SUMMARY_CSV
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)
    print_rule(summary, [f.k for f in folds])
    print_extras(summary, [f.k for f in folds], mix)
    print(f"saved {out} ({time.time() - t_start:.0f} s)")


def seed_mean(summary, fold, decoder, subset):
    return float(np.mean([r["r2"] for r in summary
                          if r["fold"] == fold and r["decoder"] == decoder and r["subset"] == subset]))


def print_rule(summary, fold_numbers):
    """The spec's rule (all bins) and the descriptive order with per-pair fold counts."""
    for subset in ["all", "moving_above_10cms"]:
        print(f"\n{subset}: seed-mean test R² per fold")
        table = {d: [seed_mean(summary, k, d, subset) for k in fold_numbers] for d in ORDER}
        for d in ORDER:
            print(f"  {d:12s} " + "  ".join(f"{v:.3f}" for v in table[d]))
        for i, a in enumerate(ORDER):
            for b in ORDER[i + 1:]:
                wins = sum(x > y for x, y in zip(table[a], table[b]))
                print(f"  {a} > {b}: {wins}/{len(fold_numbers)} folds")
        if subset == "all":
            holds = all(min(table[d][i] for d in DEEP) > max(table[d][i] for d in LINEAR)
                        for i in range(len(fold_numbers)))
            print(f"  {verdict_prefix()}deep > linear under blocked CV (both deep > both linear in every "
                  f"fold, all bins): {'holds' if holds else 'does not hold'}")


def print_extras(summary, fold_numbers, mix):
    """Template margins, the per-fold hold/move mix, and the pooled whole-session R²."""
    for subset in ["all", "moving_above_10cms"]:
        print(f"\n{subset}: fair template and deep - template per fold")
        template_r2 = [seed_mean(summary, k, TEMPLATE, subset) for k in fold_numbers]
        print(f"  {'template':12s} " + "  ".join(f"{v:.3f}" for v in template_r2))
        for d in DEEP:
            print(f"  {d + ' - tmpl':12s} " + "  ".join(
                f"{seed_mean(summary, k, d, subset) - t:+.3f}" for k, t in zip(fold_numbers, template_r2)))
    print("\nhold/move mix of each test block")
    for row in mix:
        print(f"  fold {row['fold']}: pre-go {row['pre_go_fraction']:.3f}, > 10 cm/s {row['moving_fraction']:.3f}")
    print("\npooled over the test folds (whole-session estimate; deep: per-seed pooled, then mean ± SD)")
    for d in ORDER + [TEMPLATE]:
        for subset in ["all", "moving_above_10cms"]:
            values = [r["r2"] for r in summary if r["fold"] == "pooled" and r["decoder"] == d and r["subset"] == subset]
            sd = f" ± {np.std(values, ddof=1):.3f}" if len(values) > 1 else ""
            print(f"  {d:24s} {subset:20s} {np.mean(values):.3f}{sd}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true", help="fold 1, seed 1; every output to scratch/quick")
    parser.add_argument("--allow-dirty", action="store_true",
                        help="run on a dirty tree (quick checks only); rows carry -dirty")
    args = parser.parse_args()
    start_run([str(SUMMARY_CSV.relative_to(ROOT))], allow_dirty=args.allow_dirty, quick=args.quick)
    run(get_session(list_sessions().path[0]), quick=args.quick)
