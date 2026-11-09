"""Trial-bootstrap CIs on the pooled blocked-CV (whole-session) R² (Willa, 2026-11-08, after
the item-9 run). Same method as experiments/uncertainty_bootstrap.py (spec
docs/specs/uncertainty-and-blocked-cv-v1.md, Part A): 2,000 resamples of trials, R²
recomputed on the pooled bins of the drawn trials; deep decoders on the seed-mean
(seeds 1-5). Here the trials are all 182 rewarded trials, each scored by the fold model
that held it out (predictions concatenated over the 5 test folds).

No training: deep fold models are LOADED from the cache (a missing one raises); Wiener,
Kalman and the fair template are refit per fold exactly as experiments/blocked_cv.py
does. Every per-fold and pooled R² is first reproduced against the committed
results.csv "blocked_cv" rows (4 decimals); any mismatch stops the script.

Outputs (results/blocked_cv_bootstrap.csv):
  - R² with 95% CI for GRU, Transformer, Wiener, Kalman and the fair template, all bins
    and true speed > 10 cm/s; deep decoders also get the seed SD and its ratio to the CI
    width;
  - paired CIs (same trials on both sides): GRU, Transformer, Wiener and Kalman minus
    the fair template, and GRU - Wiener, on all bins and > 10 cm/s.
The gate's coverage (0.946) was measured at 28 trials and is written next to every CI
for reference; at 182 trials the percentile bootstrap is expected to be closer to nominal.

Usage:  python experiments/blocked_cv_bootstrap.py
"""
import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import blocked_cv
import bootstrap
import channel_loss_random as channel_loss
import folds as folds_module
import model_cache
import template_baseline as template
import uncertainty_bootstrap as ub
from common import ROOT, metrics, quick_path, start_run
from data import get_session, list_sessions
from decoders import KalmanDecoder, WienerDecoder, active_units, causal_gaussian_smooth

OUT_CSV = ROOT / "results" / "blocked_cv_bootstrap.csv"
SEEDS = channel_loss.REPORTED_SEEDS
TEMPLATE = blocked_cv.TEMPLATE
NAMES = ["GRU", "Transformer", "Wiener", "Kalman", TEMPLATE]


def load_deep(label, seed, fold, keep, session):
    """The cached fold model (same configuration as blocked_cv.deep_model); never trains."""
    decoder = channel_loss.deep_decoder(label, seed)
    session_dir = session["session"].split("_")[1]
    config = model_cache.cache_config(decoder, channel_loss.INPUT_SPEC, channel_loss.target_spec(session),
                                      session_dir, keep, fold.train, fold.val, excluded=fold.excluded)
    path = model_cache.model_path(channel_loss.MODELS, label, config)
    if not path.exists():
        raise SystemExit(f"{path.name} (fold {fold.k}, {label} seed {seed}) is not cached; run blocked_cv.py")
    return model_cache.load_model(path, config)


def run(session, quick=False):
    velocity = session["velocity"]
    speed = np.linalg.norm(velocity, axis=1)
    table = template.trial_table(session)
    aligned, _ = template.alignment_bins(table, velocity, "fair")
    folds = folds_module.make_folds(session["trial_ids"])
    pooled = {}
    for fold in folds:
        keep = active_units(session["spikes"], fold.train, session["bin_size"], channel_loss.MIN_RATE_HZ)
        features = causal_gaussian_smooth(session["spikes"][:, keep], channel_loss.SMOOTH_SD_BINS)
        predictions = {("Wiener", 0): WienerDecoder(**channel_loss.CONFIG["Wiener"]).fit(
                           features, velocity, fold.train, fold.held_out).predict(features),
                       ("Kalman", 0): KalmanDecoder(**channel_loss.CONFIG["Kalman"]).fit(
                           features, velocity, fold.train, position=session["position"],
                           bin_size=session["bin_size"], held_out=fold.held_out).predict(features)}
        templates = template.build_templates(velocity, table, aligned, list(fold.train_trials))
        predictions[(TEMPLATE, 0)] = template.predict(templates, table, aligned, list(fold.test_trials),
                                                      len(velocity), zero_before_go=True)
        for label in blocked_cv.DEEP:
            for seed in SEEDS:
                predictions[(label, seed)] = load_deep(label, seed, fold, keep, session).predict(features)
        for (label, seed), prediction in predictions.items():
            for subset, mask in [("all", fold.test), ("moving_above_10cms", fold.test & (speed > blocked_cv.MOVING))]:
                ub.check(f"fold {fold.k} {label} seed {seed} {subset}", metrics(velocity[mask], prediction[mask])["r2"],
                         ub.committed_r2(ROOT / "results.csv", experiment="blocked_cv", decoder=label,
                                         condition=f"fold{fold.k}_{subset}", seed=seed), ub.REPRODUCE_TOL)
            filled = pooled.setdefault((label, seed), np.zeros_like(velocity, dtype=np.float32))
            filled[fold.test] = prediction[fold.test]

    all_test = np.zeros(len(velocity), bool)
    for fold in folds:
        all_test |= fold.test
    trials = ub.TestTrials(session, all_test)
    subsets = {"all": trials.bins(np.ones(len(velocity), bool)),
               "moving_above_10cms": trials.bins(speed > blocked_cv.MOVING)}
    counts = bootstrap.resample_counts(len(trials.ids), bootstrap.N_RESAMPLES)
    coverage = json.loads(ub.COVERAGE_JSON.read_text())["coverage_reported"]

    stats = {}
    for name in NAMES:
        seeds = SEEDS if name in blocked_cv.DEEP else [0]
        for subset, bins in subsets.items():
            for seed in seeds:
                ub.check(f"pooled {name} seed {seed} {subset}", ub.pooled_r2(velocity, pooled[(name, seed)], bins),
                         ub.committed_r2(ROOT / "results.csv", experiment="blocked_cv", decoder=name,
                                         condition=f"pooled_{subset}", seed=seed), ub.REPRODUCE_TOL)
            stats[(name, subset)] = [ub.stats(velocity, pooled[(name, s)], bins) for s in seeds]

    rows = []
    for name in NAMES:
        for subset, bins in subsets.items():
            row = ub.r2_row(name, subset, stats[(name, subset)], counts,
                            "results.csv blocked_cv pooled (all 5 test folds)", coverage, sum(map(len, bins)))
            rows.append(row)
    for a, b in [("GRU", TEMPLATE), ("Transformer", TEMPLATE), ("Wiener", TEMPLATE), ("Kalman", TEMPLATE),
                 ("GRU", "Wiener")]:
        for subset, bins in subsets.items():
            point, (low, high) = bootstrap.paired_difference(stats[(a, subset)], stats[(b, subset)], counts)
            rows.append({"quantity": "difference", "name": f"{a} - {b}", "subset": subset,
                         "n_trials": len(trials.ids), "n_bins": sum(map(len, bins)), "point": point,
                         "ci_low": low, "ci_high": high, "n_seeds": "", "seed_sd": "",
                         "width_over_seed_sd": "", "joint_low": "", "joint_high": "",
                         "source": "results.csv blocked_cv pooled", "coverage": coverage})

    out = quick_path(OUT_CSV) if quick else OUT_CSV
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"all reproduction checks passed; {len(trials.ids)} trials, {bootstrap.N_RESAMPLES} resamples")
    for row in rows:
        extra = ""
        if row["seed_sd"] != "":
            extra = f"  seed SD {row['seed_sd']:.3f} (CI width / seed SD {row['width_over_seed_sd']:.1f})"
        print(f"  {row['quantity']:10s} {row['name']:38s} {row['subset']:20s} {row['point']:+.3f} "
              f"[{row['ci_low']:+.3f}, {row['ci_high']:+.3f}]{extra}")
    print(f"saved {out}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true", help="outputs to scratch/quick")
    parser.add_argument("--allow-dirty", action="store_true", help="run on an uncommitted tree")
    args = parser.parse_args()
    start_run([str(OUT_CSV.relative_to(ROOT))], allow_dirty=args.allow_dirty, quick=args.quick)
    run(get_session(list_sessions().path[0]), quick=args.quick)
