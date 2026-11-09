"""Item 13: H3 per area. Do M1 units carry more velocity information per unit than PMd
units? Spec (frozen 2026-11-08): docs/specs/h3-per-area-protocol-v2.md.

Day 0, bin-end labels, the Experiment A splits (70/15/15 by trial, in time order). Unit
sets from experiments/unit_sets.py (Experiment A training-bin filter and rates):
  - thinned (primary; "per unit at equal firing rate"): 10 draws of 34 rate-matched
    (M1, PMd) pairs; in each pair the faster unit is thinned to its partner's rate
    (fresh recorded seed per draw), before training and testing. Draw j's M1 set and PMd
    set are its thinned pairs.
  - unmatched (secondary; "per unit as the units are"; always reported next to the
    verdict): all 34 M1 units vs 10 random 34-unit PMd draws, unthinned.
Features: causal half-Gaussian smoothing (50 ms) of each set's counts, as Experiment A.

Decoders, retrained from scratch on every set:
  - Wiener and Kalman (state pva), re-selected per set on validation R² (all validation
    bins, as Experiment A) over Experiment A's grids (Wiener lags {25, 30, 40} x alpha
    {1e2 ... 1e7}; Kalman lag {0, 2, 4, 6} x q_scale {0.01, 0.03, 0.1, 1} x r_shrink
    {0, 0.5}), with frozen rule 10: a best value at a grid edge is extended along that
    dimension (others held at the best) while the next step gains >= 0.01 val R²
    (bounds: lag >= 0, r_shrink <= 1).
  - GRU (hidden 256) and Transformer (d_model 64) at Experiment A's settings, seeds 1-5,
    cached by full configuration (the input spec names the set, draw and thinning seed).
Metric: test R² on bins with true speed > 10 cm/s (primary) and all test bins (secondary).

Effect (thinned, per decoder): e_sj = R²_M1(s, j) - R²_PMd(s, j); d_s = mean over draws;
effect = mean of d_s; SE = sqrt(var_draws / n_draws + var_seeds(d_s) / n_seeds), var_draws
the per-seed variance of e_sj over draws (seed term 0 for Wiener and Kalman). Unmatched:
d_s = R²_M1(s) - mean over draws of R²_PMd(s, j), var_draws of the PMd draw R².
Rule: H3 is supported if the thinned effect exceeds 2·SE for at least 3 of the 4 decoders
(moving bins). The unmatched result is printed next to the verdict.
Descriptive additions (Willa, 2026-11-08; no spec change, nothing re-decided):
  - per draw, the KS statistic of log MOVEMENT-window rate (Experiment A training bins with
    true speed > 10 cm/s), thinned M1 vs thinned PMd, with each side's median, next to the
    overall-rate KS: thinning matched overall rates, but H3 scores movement, where M1 fires
    hardest, so a residual gap would favor M1;
  - a trial-bootstrap 95% CI (experiments/bootstrap.py: 2,000 resamples of the 28 test
    trials; gate coverage in checks/bootstrap_coverage.json) on each decoder's thinned
    M1 - PMd effect (per resample: mean over seeds and draws of R²_M1 - R²_PMd), next to the
    frozen 2·SE verdict.

Outputs: results.csv rows (experiment "per_area"), results/per_area_effects.csv, and the
verdict lines. The run adds models to the cache, so frozen rule 12's exit hook runs the
full suite afterwards.

Usage:  python experiments/per_area.py            # about 310 deep models (~3-4 h)
        python experiments/per_area.py --quick    # 1 draw each, seed 1; scratch/quick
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
import baselines_linear
import bootstrap
import channel_loss_random as channel_loss
import delay_target as h6
import model_cache
import uncertainty_bootstrap as ub
import unit_sets as unit_sets_module
from common import QUICK_DIR, ROOT, log_result, metrics, quick_path, split_trials, start_run, verdict_prefix
from data import get_session, list_sessions
from decoders import KalmanDecoder, WienerDecoder, causal_gaussian_smooth

EFFECTS_CSV = ROOT / "results" / "per_area_effects.csv"
KS_CSV = ROOT / "results" / "per_area_rate_ks.csv"
MOVING = 10.0
SE_MULTIPLIER = 2.0
MIN_SUPPORTING = 3
RULE10_MIN_GAIN = 0.01
DECODERS = ["Wiener", "Kalman", "GRU", "Transformer"]
KALMAN_GRID = {"lag": [0, 2, 4, 6], "q_scale": [0.01, 0.03, 0.1, 1], "r_shrink": [0.0, 0.5]}
WIENER_GRID = {"n_lags": baselines_linear.WIENER_LAGS, "alpha": baselines_linear.WIENER_ALPHAS}
# One step outward from an edge value along a dimension (None: no step allowed).
STEP = {
    "n_lags": lambda v, up: v + 10 if up else (v - 5 if v > 5 else None),
    "alpha": lambda v, up: v * 10 if up else v / 10,
    "lag": lambda v, up: v + 2 if up else (v - 2 if v >= 2 else None),
    "q_scale": lambda v, up: v * 3 if up else v / 3,
    "r_shrink": lambda v, up: (min(1.0, v + 0.25) if v < 1.0 else None) if up else None,   # valid range [0, 1]
}


def select_with_rule10(grid, score):
    """Best setting over the full grid (validation score; first best kept), then frozen
    rule 10: for each dimension whose best value is at an edge, step outward (others held
    at the best) while the step gains >= RULE10_MIN_GAIN. Returns (best setting dict,
    best score, {setting tuple: score})."""
    names = list(grid)
    scores = {}

    def evaluate(setting):
        key = tuple(setting[n] for n in names)
        if key not in scores:
            scores[key] = score(setting)
        return scores[key]

    best, best_score = None, -np.inf
    for values in np.array(np.meshgrid(*[grid[n] for n in names], indexing="ij")).reshape(len(names), -1).T:
        setting = {n: (type(grid[n][0])(v)) for n, v in zip(names, values)}
        s = evaluate(setting)
        if s > best_score:
            best, best_score = setting, s
    for name in names:
        for up, at_edge in [(True, best[name] == max(grid[name])), (False, best[name] == min(grid[name]))]:
            while at_edge:
                nxt = STEP[name](best[name], up)
                if nxt is None:
                    break
                candidate = {**best, name: nxt}
                s = evaluate(candidate)
                if s >= best_score + RULE10_MIN_GAIN:
                    best, best_score = candidate, s
                else:
                    break
    return best, best_score, scores


def fit_linear(label, features, velocity, train, val, session):
    """A Wiener or Kalman decoder re-selected on validation for this unit set."""
    position, bin_size = session["position"], session["bin_size"]
    if label == "Wiener":
        make = lambda p: WienerDecoder(n_lags=int(p["n_lags"]), alpha=float(p["alpha"])).fit(features, velocity, train)
        grid = WIENER_GRID
    else:
        make = lambda p: KalmanDecoder(state="pva", lag=int(p["lag"]), q_scale=float(p["q_scale"]),
                                       r_shrink=float(p["r_shrink"])).fit(features, velocity, train,
                                                                          position=position, bin_size=bin_size)
        grid = KALMAN_GRID
    score = lambda p: metrics(velocity[val], make(p).predict(features, rows=val))["r2"]
    best, best_score, _ = select_with_rule10(grid, score)
    return make(best), best, best_score


def deep_model(label, seed, features, velocity, train, val, session, units, set_spec, models_dir):
    decoder = channel_loss.deep_decoder(label, seed)
    input_spec = {**channel_loss.INPUT_SPEC, "unit_set": set_spec}
    session_dir = session["session"].split("_")[1]
    config = model_cache.cache_config(decoder, input_spec, channel_loss.target_spec(session),
                                      session_dir, units, train, val)
    model, _, trained = model_cache.get_or_train(label, config, lambda: decoder.fit(features, velocity, train, val),
                                                 models_dir)
    return model, trained


def thinned_effect(r2_m1, r2_pmd):
    """M1 - PMd, paired per draw (arrays [n_seeds, n_draws]); see the module docstring."""
    return h6.paired_area_effect(r2_m1, r2_pmd)


def unmatched_effect(r2_pmd, r2_m1):
    """M1 - mean PMd draw (r2_pmd [n_seeds, n_draws], r2_m1 [n_seeds]); same SE as v1."""
    effect, se = h6.area_effect(r2_pmd, r2_m1)          # returns PMd - M1
    return -effect, se


def run(session, quick=False):
    t_start = time.time()
    velocity = session["velocity"]
    train, val, test = split_trials(session["trial_ids"])
    speed = np.linalg.norm(velocity, axis=1)
    subsets = {"moving_above_10cms": test & (speed > MOVING), "all": test}
    sets = unit_sets_module.unit_sets(session)
    n_draws = 1 if quick else unit_sets_module.N_DRAWS
    seeds = channel_loss.REPORTED_SEEDS[:1] if quick else channel_loss.REPORTED_SEEDS
    models_dir = QUICK_DIR / "models" if quick else channel_loss.MODELS
    pairs = sets["pairs"][:n_draws]

    # name -> (counts [T, 34], unit indices, set spec for the cache)
    unit_sets = {}
    for j, p in enumerate(pairs):
        m1_counts, pmd_counts = unit_sets_module.thinned_spikes(session["spikes"], p, sets["rates"], j)
        seed = unit_sets_module.thinning_seed(j)
        unit_sets[f"thinned_M1_draw{j}"] = (m1_counts, p[:, 0], {"kind": "thinned", "area": "M1", "draw": j, "thinning_seed": seed,
                                                                "pairs_hash": model_cache.index_hash(p.ravel())})
        unit_sets[f"thinned_PMd_draw{j}"] = (pmd_counts, p[:, 1], {"kind": "thinned", "area": "PMd", "draw": j, "thinning_seed": seed,
                                                                  "pairs_hash": model_cache.index_hash(p.ravel())})
    unit_sets["unmatched_M1"] = (session["spikes"][:, sets["M1"]], sets["M1"], {"kind": "unthinned", "area": "M1"})
    for j, units in enumerate(sets["pmd_unmatched"][:n_draws]):
        unit_sets[f"unmatched_PMd_draw{j}"] = (session["spikes"][:, units], units, {"kind": "unthinned", "area": "PMd", "draw": j})

    # Movement-window rate KS per draw (descriptive), on Experiment A training bins > 10 cm/s.
    moving_train = train & (speed > MOVING)
    from scipy.stats import ks_2samp
    movement_ks = []
    for j in range(n_draws):
        m1_counts, pmd_counts = unit_sets[f"thinned_M1_draw{j}"][0], unit_sets[f"thinned_PMd_draw{j}"][0]
        rate = lambda c: np.maximum(c[moving_train].mean(0) / session["bin_size"], 1e-3)
        r_m1, r_pmd = rate(m1_counts), rate(pmd_counts)
        movement_ks.append({"draw": j, "overall_ks_before": sets["ks_matched"][j],
                            "overall_ks_after": unit_sets_module.thinned_ks(session["spikes"], train, session["bin_size"], pairs[j], j),
                            "movement_ks_after": float(ks_2samp(np.log(r_m1), np.log(r_pmd)).statistic),
                            "movement_median_m1_hz": float(np.median(r_m1)), "movement_median_pmd_hz": float(np.median(r_pmd))})

    trials = ub.TestTrials(session, test)
    trial_bins = {subset: trials.bins(mask) for subset, mask in subsets.items()}
    resamples = bootstrap.resample_counts(len(trials.ids), bootstrap.N_RESAMPLES)
    trial_stats = {}                          # (decoder, set name, seed, subset) -> bootstrap.trial_stats
    r2 = {}                                   # (decoder, set name, seed, subset) -> R²
    selections = {}
    for name, (counts, units, set_spec) in unit_sets.items():
        features = causal_gaussian_smooth(counts, channel_loss.SMOOTH_SD_BINS)
        predictions = {}
        for label in ["Wiener", "Kalman"]:
            model, setting, val_r2 = fit_linear(label, features, velocity, train, val, session)
            selections[(label, name)] = {**setting, "val_r2": val_r2}
            predictions[(label, 0)] = model.predict(features)
        for label in ["GRU", "Transformer"]:
            for seed in seeds:
                model, _ = deep_model(label, seed, features, velocity, train, val, session, units, set_spec, models_dir)
                predictions[(label, seed)] = model.predict(features)
        for (label, seed), prediction in predictions.items():
            for subset, mask in subsets.items():
                m = metrics(velocity[mask], prediction[mask])
                r2[(label, name, seed, subset)] = m["r2"]
                trial_stats[(label, name, seed, subset)] = bootstrap.trial_stats(velocity, prediction, trial_bins[subset])
                log_result({"experiment": "per_area", "session": session["session"], "decoder": label,
                            "condition": f"{name}_{subset}", "seed": seed, "split": "test", **m,
                            "params": json.dumps({"unit_set": set_spec, "subset": subset,
                                                  **({"selected": selections[(label, name)]} if label in ("Wiener", "Kalman") else {})})})
        print(f"  {name}: done ({time.time() - t_start:.0f} s)")

    rows = []
    supporting = {}
    for subset in ["moving_above_10cms", "all"]:
        for label in DECODERS:
            label_seeds = [0] if label in ("Wiener", "Kalman") else seeds
            m1 = np.array([[r2[(label, f"thinned_M1_draw{j}", s, subset)] for j in range(n_draws)] for s in label_seeds])
            pmd = np.array([[r2[(label, f"thinned_PMd_draw{j}", s, subset)] for j in range(n_draws)] for s in label_seeds])
            effect, se = thinned_effect(m1, pmd) if n_draws > 1 else (float((m1 - pmd).mean()), float("nan"))
            un_pmd = np.array([[r2[(label, f"unmatched_PMd_draw{j}", s, subset)] for j in range(n_draws)] for s in label_seeds])
            un_m1 = np.array([r2[(label, "unmatched_M1", s, subset)] for s in label_seeds])
            un_effect, un_se = unmatched_effect(un_pmd, un_m1) if n_draws > 1 else (float(un_m1.mean() - un_pmd.mean()), float("nan"))
            positive = effect > SE_MULTIPLIER * se
            differences = np.mean([bootstrap.r2_from_counts(trial_stats[(label, f"thinned_M1_draw{j}", s, subset)], resamples)
                                   - bootstrap.r2_from_counts(trial_stats[(label, f"thinned_PMd_draw{j}", s, subset)], resamples)
                                   for s in label_seeds for j in range(n_draws)], axis=0)
            ci_low, ci_high = bootstrap.percentile_ci(differences)
            if subset == "moving_above_10cms":
                supporting[label] = positive
            rows.append({"subset": subset, "decoder": label, "thinned_effect": effect, "thinned_se": se,
                         "thinned_threshold": SE_MULTIPLIER * se, "thinned_positive": positive,
                         "thinned_trial_ci_low": ci_low, "thinned_trial_ci_high": ci_high,
                         "thinned_m1_mean": float(m1.mean()), "thinned_pmd_mean": float(pmd.mean()),
                         "unmatched_effect": un_effect, "unmatched_se": un_se,
                         "unmatched_m1_mean": float(un_m1.mean()), "unmatched_pmd_mean": float(un_pmd.mean())})
    out = quick_path(EFFECTS_CSV) if quick else EFFECTS_CSV
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    for row in rows:
        print(f"  {row['subset']:20s} {row['decoder']:12s} thinned M1 - PMd {row['thinned_effect']:+.3f} "
              f"(2·SE {row['thinned_threshold']:.3f}; positive {row['thinned_positive']}; trial CI "
              f"[{row['thinned_trial_ci_low']:+.3f}, {row['thinned_trial_ci_high']:+.3f}]); "
              f"unmatched {row['unmatched_effect']:+.3f} (2·SE {2 * row['unmatched_se']:.3f})")
    for row in movement_ks:
        print(f"  draw {row['draw']}: overall-rate KS before {row['overall_ks_before']:.3f}, after "
              f"{row['overall_ks_after']:.3f}; movement-window KS after {row['movement_ks_after']:.3f} "
              f"(median movement rate M1 {row['movement_median_m1_hz']:.2f} Hz, PMd {row['movement_median_pmd_hz']:.2f} Hz)")
    ks_out = quick_path(KS_CSV) if quick else KS_CSV
    with open(ks_out, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(movement_ks[0]))
        writer.writeheader()
        writer.writerows(movement_ks)
    n_support = sum(supporting.values())
    print(f"  {verdict_prefix()}H3 (per unit at equal firing rate, thinned, > 10 cm/s): "
          f"{'supported' if n_support >= MIN_SUPPORTING else 'not supported'} "
          f"({n_support}/{len(DECODERS)} decoders above 2·SE; needs {MIN_SUPPORTING}); unmatched (as the units are) "
          f"reported above, next to it")
    print(f"saved {out} ({time.time() - t_start:.0f} s)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true", help="1 draw each, seed 1; every output to scratch/quick")
    parser.add_argument("--allow-dirty", action="store_true", help="run on a dirty tree (quick checks only)")
    args = parser.parse_args()
    start_run([str(EFFECTS_CSV.relative_to(ROOT)), str(KS_CSV.relative_to(ROOT))],
              allow_dirty=args.allow_dirty, quick=args.quick)
    run(get_session(list_sessions().path[0]), quick=args.quick)
