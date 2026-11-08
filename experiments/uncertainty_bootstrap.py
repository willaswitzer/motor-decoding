"""Trial-level bootstrap CIs for the phase-1 numbers (backlog items 11 and 34; spec
docs/specs/uncertainty-and-blocked-cv-v1.md, Part A, frozen 2026-11-08). No training: every
model comes from the cache, and Wiener and Kalman are refit (deterministic).

The resampling unit is the Experiment A test trial (28 trials, day 0, bin-end labels);
experiments/bootstrap.py has the method. For each quantity below the script first
REPRODUCES the committed number it puts an interval on, from the same predictions, and
stops if any differs (tolerance REPRODUCE_TOL for rows stored to 4 decimals, exact to 1e-6
for full-precision draw files). Then:

  1. R² with a 95% CI for every decoder and template, on all test bins and on bins with
     true speed > 10 cm/s. Deep decoders: primary CI on the seed-mean (seeds 1-5), the
     seed SD, the CI-width / seed-SD ratio, and the secondary joint (trials and seeds)
     interval. Clean predictions as in each number's source:
       Wiener, Kalman, GRU, Transformer: full-session prediction (results.csv
         "baselines"/"movement_only_r2" rows);
       GRU+dropout, Transformer+dropout: the channel-loss scoring (500-bin warm-up before
         the test block), whose loss-0 draws are their only committed clean numbers;
       GRU, Transformer, ALSO through that channel-loss loss-0 path (source "warm start"),
         so every plain-vs-dropout comparison, clean or lossy, uses one scoring path on
         both sides; the full-session numbers are for the Experiment A table only;
       templates (fair, oracle): results.csv "template_baseline" rows.
  2. Paired differences (same resampled trials on both sides):
       GRU - Wiener, clean, all test bins;
       GRU - GRU+dropout at 50% zeroed loss (each side averaged over the 10 draws and
         seeds 1-5; draws rebuilt exactly as channel_loss_random.py builds them);
       GRU - fair template on post-go test bins with true speed > 10 cm/s (post hoc).
  3. H2 effect-size bound: for each decoder and bank (zeroed, same-array control, as the
     frozen H2 rule), the effect = mean over seeds of (mean control-draw R² - bank-lost
     R²). Primary interval: test trials AND the 10 control draws resampled jointly (the
     draws with replacement, the same draw resample for every seed, since the draws are
     shared across seeds); its upper end is the stated bound. Also reported, labelled:
     the trials-only interval (draws fixed). Seeds are averaged, not resampled.

Coverage: the gate (checks/bootstrap_coverage.json) is read and its reported coverage
written next to every CI.

Usage:  python experiments/uncertainty_bootstrap.py           # results/bootstrap_cis.csv
        python experiments/uncertainty_bootstrap.py --quick   # 200 resamples, scratch/quick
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
import baselines_figures
import bootstrap
import channel_loss_random as channel_loss
import channel_loss_structured as structured
import decoder_movement_residual as analysis
import template_baseline as template
from common import ROOT, metrics, quick_path, split_trials, start_run
from data import get_session, list_sessions
from decoders import KalmanDecoder, WienerDecoder, active_units, causal_gaussian_smooth

OUT_CSV = ROOT / "results" / "bootstrap_cis.csv"
COVERAGE_JSON = ROOT / "checks" / "bootstrap_coverage.json"
MOVING = 10.0
REPRODUCE_TOL = 1e-4                  # results.csv rows are rounded to 4 decimals
EXACT_TOL = 1e-6                      # draw files are full precision
LOSS_FRAC = 0.5
SEEDS = channel_loss.REPORTED_SEEDS


def check(label, computed, committed, tol):
    """Stop unless a recomputed number matches the committed one."""
    if abs(computed - committed) > tol:
        raise SystemExit(f"REPRODUCTION FAILED: {label}: computed {computed:.6f}, committed "
                         f"{committed:.6f} (tolerance {tol}); no interval computed")


def committed_rows(path, **match):
    """Rows of a committed CSV whose columns equal `match` (string comparison)."""
    with open(path) as f:
        return [r for r in csv.DictReader(f) if all(r[k] == str(v) for k, v in match.items())]


def committed_r2(path, **match):
    rows = committed_rows(path, **match)
    if len(rows) != 1:
        raise SystemExit(f"expected one committed row for {match} in {path.name}, found {len(rows)}")
    return float(rows[0]["r2"])


class TestTrials:
    """The test trials and, for any bin subset, each trial's bins (for trial_stats)."""

    def __init__(self, session, test):
        self.trial_ids = session["trial_ids"]
        self.ids = template.trial_ids_in(session, test)
        self.test = test

    def bins(self, subset):
        return [np.flatnonzero((self.trial_ids == tid) & self.test & subset) for tid in self.ids]


def stats(velocity, prediction, trial_bins):
    return bootstrap.trial_stats(velocity, prediction, trial_bins)


def pooled_r2(velocity, prediction, trial_bins):
    bins = np.concatenate(trial_bins)
    return metrics(velocity[bins], prediction[bins])["r2"]


def warm_start_predictor(features, test):
    """Prediction at test bins as the channel-loss scripts score it: from WARMUP_BINS
    before the test block, with the given units silenced (zeroed). Returns a function
    (model, units) -> full-length prediction (zeros outside the test bins)."""
    s0 = max(0, np.flatnonzero(test)[0] - channel_loss.WARMUP_BINS)
    Xs, ts = features[s0:], test[s0:]

    def predict(model, units):
        Xd = Xs.copy()
        Xd[:, units] = 0.0
        full = np.zeros((len(features), 2), np.float32)
        full[test] = model.predict(Xd, rows=ts)
        return full
    return predict


def random_draws(n_units):
    """The channel_loss_random.py draws for LOSS_FRAC, rebuilt with its seed and order."""
    rng = np.random.default_rng(channel_loss.DRAW_SEED)
    draws = {p: [rng.choice(n_units, size=int(round(p * n_units)), replace=False)
                 for _ in range(channel_loss.N_DRAWS)] for p in channel_loss.LOSS_FRACS}
    return draws[LOSS_FRAC]


def bank_draws(session, keep):
    """The channel_loss_structured.py banks and same-array draws, rebuilt with its seed
    and order. Returns {bank name: (bank units, [same-array draws])}."""
    n_units = int(keep.sum())
    conds = structured.conditions(np.asarray(session["unit_array"])[keep],
                                  np.asarray(session["unit_bank"])[keep])
    rng = np.random.default_rng(structured.DRAW_SEED)
    array_of = np.asarray(session["unit_array"])[keep]
    _matched = {k: [rng.choice(n_units, size=len(v), replace=False) for _ in range(structured.N_DRAWS)]
                for k, v in conds.items()}           # drawn first in the original; consumed here
    same_array = {}
    for k, v in conds.items():
        if k.startswith("bank"):
            pool = np.flatnonzero(array_of == array_of[v[0]])
            same_array[k] = [rng.choice(pool, size=len(v), replace=False) for _ in range(structured.N_DRAWS)]
    return {k: (conds[k], same_array[k]) for k in same_array}


def models(session, features, velocity, train, val, keep):
    """{(label, seed): fitted model} for all six decoders (deep ones from the cache)."""
    out = {("Wiener", 0): WienerDecoder(**channel_loss.CONFIG["Wiener"]).fit(features, velocity, train),
           ("Kalman", 0): KalmanDecoder(**channel_loss.CONFIG["Kalman"]).fit(
               features, velocity, train, position=session["position"], bin_size=session["bin_size"])}
    for label in ["GRU", "GRU+dropout", "Transformer", "Transformer+dropout"]:
        for seed in SEEDS:
            out[(label, seed)] = baselines_figures.cached_deep_model(label, seed, features, velocity,
                                                                     train, val, session, keep)
    return out


def r2_row(name, subset_name, stats_per_seed, counts, source, coverage, n_bins):
    point, (low, high) = bootstrap.interval(stats_per_seed, counts)
    row = {"quantity": "r2", "name": name, "subset": subset_name, "n_trials": counts.shape[1],
           "n_bins": n_bins, "point": point, "ci_low": low, "ci_high": high,
           "n_seeds": len(stats_per_seed), "seed_sd": "", "width_over_seed_sd": "",
           "joint_low": "", "joint_high": "", "source": source, "coverage": coverage}
    if len(stats_per_seed) > 1:
        once = np.ones((1, counts.shape[1]))
        per_seed = [bootstrap.r2_from_counts(s, once)[0] for s in stats_per_seed]
        seed_sd = float(np.std(per_seed, ddof=1))
        joint_low, joint_high = bootstrap.percentile_ci(bootstrap.joint_seed_trial_r2(stats_per_seed, counts))
        row.update(seed_sd=seed_sd, width_over_seed_sd=(high - low) / seed_sd,
                   joint_low=joint_low, joint_high=joint_high)
    return row


def run(session, n_resamples, quick=False):
    t_start = time.time()
    velocity = session["velocity"]
    train, val, test = split_trials(session["trial_ids"])
    keep = active_units(session["spikes"], train, session["bin_size"], channel_loss.MIN_RATE_HZ)
    features = causal_gaussian_smooth(session["spikes"][:, keep], channel_loss.SMOOTH_SD_BINS)
    speed = np.linalg.norm(velocity, axis=1)
    trials = TestTrials(session, test)
    subsets = {"all": np.ones(len(velocity), bool), "moving_above_10cms": speed > MOVING}
    trial_bins = {name: trials.bins(mask) for name, mask in subsets.items()}
    counts = bootstrap.resample_counts(len(trials.ids), n_resamples)
    coverage = json.loads(COVERAGE_JSON.read_text())["coverage_reported"]
    session_name = session["session"]
    print(f"{session_name}: {len(trials.ids)} test trials, {n_resamples} resamples; "
          f"gate coverage {coverage:.3f}")

    fitted = models(session, features, velocity, train, val, keep)
    warm = warm_start_predictor(features, test)
    rows = []

    # 1. R² per decoder and template.
    full_session = {key: model.predict(features) for key, model in fitted.items()
                    if not key[0].endswith("+dropout")}
    clean_warm = {key: warm(model, np.array([], int)) for key, model in fitted.items()
                  if key[0] not in ("Wiener", "Kalman")}
    for label in ["Wiener", "Kalman", "GRU", "Transformer"]:
        seeds = [0] if label in ("Wiener", "Kalman") else SEEDS
        for subset_name, experiment, condition in [("all", "baselines", "clean"),
                                                   ("moving_above_10cms", "movement_only_r2", "moving_above_10cms")]:
            for seed in seeds:
                check(f"{label} seed {seed} {subset_name}",
                      pooled_r2(velocity, full_session[(label, seed)], trial_bins[subset_name]),
                      committed_r2(ROOT / "results.csv", experiment=experiment, decoder=label,
                                   condition=condition, seed=seed), REPRODUCE_TOL)
            stats_per_seed = [stats(velocity, full_session[(label, s)], trial_bins[subset_name]) for s in seeds]
            rows.append(r2_row(label, subset_name, stats_per_seed, counts, f"results.csv {experiment}",
                               coverage, sum(map(len, trial_bins[subset_name]))))
    for label in ["GRU", "GRU+dropout", "Transformer", "Transformer+dropout"]:
        for seed in SEEDS:
            check(f"{label} seed {seed} clean (warm start)",
                  pooled_r2(velocity, clean_warm[(label, seed)], trial_bins["all"]),
                  committed_r2(ROOT / "results" / "channel_loss_random_draws.csv", decoder=label,
                               seed=seed, mode="zeroed", loss_frac=0.0, draw=0), EXACT_TOL)
        for subset_name in subsets:
            stats_per_seed = [stats(velocity, clean_warm[(label, s)], trial_bins[subset_name]) for s in SEEDS]
            source = ("warm start: channel_loss_random_draws.csv loss 0" if subset_name == "all"
                      else "warm start: NEW, no committed row (computed here)")
            name = label if label.endswith("+dropout") else f"{label} (warm start)"
            rows.append(r2_row(name, subset_name, stats_per_seed, counts, source, coverage,
                               sum(map(len, trial_bins[subset_name]))))
    table = template.trial_table(session)
    train_ids = template.trial_ids_in(session, train)
    template_predictions = {}
    for variant, label in template.VARIANTS.items():
        aligned, _ = template.alignment_bins(table, velocity, variant)
        templates = template.build_templates(velocity, table, aligned, train_ids)
        template_predictions[variant] = template.predict(templates, table, aligned, trials.ids,
                                                         len(velocity), zero_before_go=(variant == "fair"))
        for subset_name, condition in [("all", "clean"), ("moving_above_10cms", "moving_above_10cms")]:
            check(f"{label} {subset_name}",
                  pooled_r2(velocity, template_predictions[variant], trial_bins[subset_name]),
                  committed_r2(ROOT / "results.csv", experiment="template_baseline", decoder=label,
                               condition=condition), REPRODUCE_TOL)
            rows.append(r2_row(label, subset_name, [stats(velocity, template_predictions[variant],
                                                          trial_bins[subset_name])],
                               counts, "results.csv template_baseline", coverage,
                               sum(map(len, trial_bins[subset_name]))))

    # 2. Paired differences.
    def difference_row(name, subset_name, stats_a, stats_b, source, n_bins):
        point, (low, high) = bootstrap.paired_difference(stats_a, stats_b, counts)
        return {"quantity": "difference", "name": name, "subset": subset_name,
                "n_trials": counts.shape[1], "n_bins": n_bins, "point": point, "ci_low": low,
                "ci_high": high, "n_seeds": len(stats_a), "seed_sd": "", "width_over_seed_sd": "",
                "joint_low": "", "joint_high": "", "source": source, "coverage": coverage}

    all_bins = trial_bins["all"]
    rows.append(difference_row("GRU - Wiener (clean)", "all",
                               [stats(velocity, full_session[("GRU", s)], all_bins) for s in SEEDS],
                               [stats(velocity, full_session[("Wiener", 0)], all_bins)],
                               "results.csv baselines", sum(map(len, all_bins))))

    draws = random_draws(int(keep.sum()))
    zeroed = {"GRU": [], "GRU+dropout": []}
    for label in zeroed:
        for seed in SEEDS:
            for k, units in enumerate(draws):
                prediction = warm(fitted[(label, seed)], units)
                check(f"{label} seed {seed} 50% zeroed draw {k}", pooled_r2(velocity, prediction, all_bins),
                      committed_r2(ROOT / "results" / "channel_loss_random_draws.csv", decoder=label,
                                   seed=seed, mode="zeroed", loss_frac=LOSS_FRAC, draw=k), EXACT_TOL)
                zeroed[label].append(stats(velocity, prediction, all_bins))
    rows.append(difference_row("GRU - GRU+dropout (50% zeroed)", "all", zeroed["GRU"], zeroed["GRU+dropout"],
                               "channel_loss_random_draws.csv (10 draws x 5 seeds per side)",
                               sum(map(len, all_bins))))

    post_go = analysis.post_go_mask(table, trials.ids, len(velocity))
    post_go_bins = trials.bins(post_go & (speed > MOVING))
    post_hoc_csv = ROOT / "results" / "post_hoc_post_go_splits.csv"
    for seed in SEEDS:
        check(f"GRU seed {seed} post-go > 10 cm/s",
              pooled_r2(velocity, full_session[("GRU", seed)], post_go_bins),
              float(committed_rows(post_hoc_csv, decoder="GRU", seed=seed,
                                   subset="moving_above_10cms_post_go")[0]["absolute_r2"]), EXACT_TOL)
    check("fair template post-go > 10 cm/s", pooled_r2(velocity, template_predictions["fair"], post_go_bins),
          float(committed_rows(post_hoc_csv, decoder=template.VARIANTS["fair"],
                               subset="moving_above_10cms_post_go")[0]["absolute_r2"]), EXACT_TOL)
    rows.append(difference_row("GRU - Template (fair, go cue) (post hoc)", "moving_above_10cms_post_go",
                               [stats(velocity, full_session[("GRU", s)], post_go_bins) for s in SEEDS],
                               [stats(velocity, template_predictions["fair"], post_go_bins)],
                               "results/post_hoc_post_go_splits.csv", sum(map(len, post_go_bins))))

    # 3. H2 effect-size bound (zeroed, same-array control).
    banks = bank_draws(session, keep)
    structured_csv = ROOT / "results" / "channel_loss_structured_draws.csv"
    once = np.ones((1, counts.shape[1]))
    # One draw resample per bootstrap resample, shared by every seed, decoder and bank.
    draw_rng = np.random.default_rng(bootstrap.RESAMPLE_SEED + 2)
    draw_resample = draw_rng.integers(0, structured.N_DRAWS, size=(counts.shape[0], structured.N_DRAWS))
    resample_index = np.arange(counts.shape[0])[:, None]
    for label in channel_loss.DECODERS:
        seeds = [0] if label in ("Wiener", "Kalman") else SEEDS
        for bank, (bank_units, same_array) in banks.items():
            trials_only, joint, point_effects = [], [], []
            for seed in seeds:
                model = fitted[(label, seed)]
                lost = warm(model, bank_units)
                check(f"{label} seed {seed} {bank} lost", pooled_r2(velocity, lost, all_bins),
                      committed_r2(structured_csv, decoder=label, seed=seed, mode="zeroed",
                                   condition=bank, kind="structured", draw=0), EXACT_TOL)
                control = []                                   # [n_draws, n_resamples]
                control_once = []
                for k, units in enumerate(same_array):
                    prediction = warm(model, units)
                    check(f"{label} seed {seed} {bank} same-array draw {k}", pooled_r2(velocity, prediction, all_bins),
                          committed_r2(structured_csv, decoder=label, seed=seed, mode="zeroed",
                                       condition=bank, kind="same_array", draw=k), EXACT_TOL)
                    draw_stats = stats(velocity, prediction, all_bins)
                    control.append(bootstrap.r2_from_counts(draw_stats, counts))
                    control_once.append(bootstrap.r2_from_counts(draw_stats, once)[0])
                control = np.array(control)
                lost_stats = stats(velocity, lost, all_bins)
                lost_r2 = bootstrap.r2_from_counts(lost_stats, counts)
                trials_only.append(control.mean(0) - lost_r2)
                joint.append(control[draw_resample, resample_index].mean(1) - lost_r2)
                point_effects.append(np.mean(control_once) - bootstrap.r2_from_counts(lost_stats, once)[0])
            point = float(np.mean(point_effects))
            for interval_name, effects in [("trials and draws (primary; bound = upper end)", joint),
                                           ("trials only (draws fixed)", trials_only)]:
                low, high = bootstrap.percentile_ci(np.mean(effects, axis=0))
                rows.append({"quantity": "h2_effect", "name": f"{label} {bank}",
                             "subset": f"all; {interval_name}",
                             "n_trials": counts.shape[1], "n_bins": sum(map(len, all_bins)),
                             "point": point, "ci_low": low, "ci_high": high,
                             "n_seeds": len(seeds), "seed_sd": "", "width_over_seed_sd": "",
                             "joint_low": "", "joint_high": "",
                             "source": "channel_loss_structured_draws.csv (zeroed, same-array)",
                             "coverage": coverage})
        print(f"  H2 bounds: {label} done ({time.time() - t_start:.0f} s)")

    out = quick_path(OUT_CSV) if quick else OUT_CSV
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nall reproduction checks passed; {len(rows)} rows; gate coverage {coverage:.3f} "
          f"(written next to every CI)")
    for row in rows:
        extra = ""
        if row["seed_sd"] != "":
            extra = (f"  seed SD {row['seed_sd']:.3f} (CI width / seed SD {row['width_over_seed_sd']:.1f}); "
                     f"joint [{row['joint_low']:.3f}, {row['joint_high']:.3f}]")
        print(f"  {row['quantity']:10s} {row['name']:42s} {row['subset']:27s} {row['point']:+.3f} "
              f"[{row['ci_low']:+.3f}, {row['ci_high']:+.3f}]{extra}")
    print(f"saved {out} ({time.time() - t_start:.0f} s)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true", help="200 resamples; outputs to scratch/quick")
    parser.add_argument("--allow-dirty", action="store_true",
                        help="run on an uncommitted tree (quick checks only; rows marked dirty)")
    args = parser.parse_args()
    start_run([str(OUT_CSV.relative_to(ROOT))], allow_dirty=args.allow_dirty, quick=args.quick)
    run(get_session(list_sessions().path[0]), 200 if args.quick else bootstrap.N_RESAMPLES, args.quick)
