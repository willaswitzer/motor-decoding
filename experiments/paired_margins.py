"""Paired trial-bootstrap CIs for margins the phase-1 claims spec (v5) states without
intervals. ADDED 2026-11-08 at Willa's request, after the first CI run
(results/bootstrap_cis.csv); same method as experiments/uncertainty_bootstrap.py (spec
docs/specs/uncertainty-and-blocked-cv-v1.md, Part A): 2,000 resamples of the 28 test
trials, both sides on the same trials in every resample, seed-mean (seeds 1-5) for deep
decoders. Every side is first reproduced against its committed number.

Margins (all test bins):
  Wiener - fair template; Kalman - fair template   (full-session predictions, as in
      results.csv "baselines" and "template_baseline");
  GRU - fair template; Transformer - fair template   (full-session, seeds 1-5; the
      headline margin), on all test bins AND on bins with true speed > 10 cm/s;
  GRU - GRU+dropout; Transformer - Transformer+dropout, clean   (both sides through the
      channel-loss loss-0 path, as Willa's same-path rule requires).
An interval that includes 0 means the claims spec's wording for that margin needs a
qualifier (v6).

Usage:  python experiments/paired_margins.py     # writes results/paired_margins.csv
"""
import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import bootstrap
import channel_loss_random as channel_loss
import template_baseline as template
import uncertainty_bootstrap as ub
from common import ROOT, quick_path, split_trials, start_run
from data import get_session, list_sessions
from decoders import active_units, causal_gaussian_smooth

OUT_CSV = ROOT / "results" / "paired_margins.csv"
SEEDS = channel_loss.REPORTED_SEEDS


def run(session, quick=False):
    velocity = session["velocity"]
    train, val, test = split_trials(session["trial_ids"])
    keep = active_units(session["spikes"], train, session["bin_size"], channel_loss.MIN_RATE_HZ)
    features = causal_gaussian_smooth(session["spikes"][:, keep], channel_loss.SMOOTH_SD_BINS)
    trials = ub.TestTrials(session, test)
    bins = trials.bins(np.ones(len(velocity), bool))
    counts = bootstrap.resample_counts(len(trials.ids), bootstrap.N_RESAMPLES)
    coverage = json.loads(ub.COVERAGE_JSON.read_text())["coverage_reported"]
    fitted = ub.models(session, features, velocity, train, val, keep)
    warm = ub.warm_start_predictor(features, test)

    moving_bins = trials.bins(np.linalg.norm(velocity, axis=1) > 10.0)
    sides = {}
    moving = {}
    for label in ["GRU", "Transformer"]:
        sides[f"{label} (full session)"], moving[label] = [], []
        for seed in SEEDS:
            prediction = fitted[(label, seed)].predict(features)
            for subset_bins, experiment, condition, store in [
                    (bins, "baselines", "clean", sides[f"{label} (full session)"]),
                    (moving_bins, "movement_only_r2", "moving_above_10cms", moving[label])]:
                ub.check(f"{label} seed {seed} {condition}", ub.pooled_r2(velocity, prediction, subset_bins),
                         ub.committed_r2(ROOT / "results.csv", experiment=experiment, decoder=label,
                                         condition=condition, seed=seed), ub.REPRODUCE_TOL)
                store.append(ub.stats(velocity, prediction, subset_bins))
    for label in ["Wiener", "Kalman"]:
        prediction = fitted[(label, 0)].predict(features)
        ub.check(f"{label} clean", ub.pooled_r2(velocity, prediction, bins),
                 ub.committed_r2(ROOT / "results.csv", experiment="baselines", decoder=label,
                                 condition="clean", seed=0), ub.REPRODUCE_TOL)
        sides[label] = [ub.stats(velocity, prediction, bins)]
    table = template.trial_table(session)
    aligned, _ = template.alignment_bins(table, velocity, "fair")
    templates = template.build_templates(velocity, table, aligned, template.trial_ids_in(session, train))
    fair = template.predict(templates, table, aligned, trials.ids, len(velocity), zero_before_go=True)
    ub.check("fair template clean", ub.pooled_r2(velocity, fair, bins),
             ub.committed_r2(ROOT / "results.csv", experiment="template_baseline",
                             decoder=template.VARIANTS["fair"], condition="clean"), ub.REPRODUCE_TOL)
    sides["fair template"] = [ub.stats(velocity, fair, bins)]
    ub.check("fair template > 10 cm/s", ub.pooled_r2(velocity, fair, moving_bins),
             ub.committed_r2(ROOT / "results.csv", experiment="template_baseline",
                             decoder=template.VARIANTS["fair"], condition="moving_above_10cms"), ub.REPRODUCE_TOL)
    moving["fair template"] = [ub.stats(velocity, fair, moving_bins)]
    for label in ["GRU", "GRU+dropout", "Transformer", "Transformer+dropout"]:
        sides[label] = []
        for seed in SEEDS:
            prediction = warm(fitted[(label, seed)], np.array([], int))
            ub.check(f"{label} seed {seed} clean (warm start)", ub.pooled_r2(velocity, prediction, bins),
                     ub.committed_r2(ROOT / "results" / "channel_loss_random_draws.csv", decoder=label,
                                     seed=seed, mode="zeroed", loss_frac=0.0, draw=0), ub.EXACT_TOL)
            sides[label].append(ub.stats(velocity, prediction, bins))

    rows = []
    for a, b, path in [("Wiener", "fair template", "full session"),
                       ("Kalman", "fair template", "full session"),
                       ("GRU", "GRU+dropout", "warm start (channel-loss loss 0), both sides"),
                       ("Transformer", "Transformer+dropout", "warm start (channel-loss loss 0), both sides")]:
        point, (low, high) = bootstrap.paired_difference(sides[a], sides[b], counts)
        rows.append({"margin": f"{a} - {b}", "subset": "all", "scoring": path,
                     "n_trials": len(trials.ids), "point": point, "ci_low": low, "ci_high": high,
                     "includes_zero": low <= 0 <= high, "coverage": coverage})
    for label in ["GRU", "Transformer"]:
        for subset, a_stats, b_stats in [("all", sides[f"{label} (full session)"], sides["fair template"]),
                                         ("moving_above_10cms", moving[label], moving["fair template"])]:
            point, (low, high) = bootstrap.paired_difference(a_stats, b_stats, counts)
            rows.append({"margin": f"{label} - fair template", "subset": subset, "scoring": "full session",
                         "n_trials": len(trials.ids), "point": point, "ci_low": low, "ci_high": high,
                         "includes_zero": low <= 0 <= high, "coverage": coverage})
    out = quick_path(OUT_CSV) if quick else OUT_CSV
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"all reproduction checks passed; gate coverage {coverage:.3f}")
    for row in rows:
        print(f"  {row['margin']:36s} {row['subset']:20s} {row['point']:+.3f} [{row['ci_low']:+.3f}, {row['ci_high']:+.3f}]"
              f"  includes 0: {row['includes_zero']}")
    print(f"saved {out}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true", help="outputs to scratch/quick")
    parser.add_argument("--allow-dirty", action="store_true", help="run on an uncommitted tree")
    args = parser.parse_args()
    start_run([str(OUT_CSV.relative_to(ROOT))], allow_dirty=args.allow_dirty, quick=args.quick)
    run(get_session(list_sessions().path[0]), quick=args.quick)
