"""Raw-bin sensitivity check for the channel-loss result (single seed; no verdict).

Frozen rule 3 was amended on 2026-11-07 so that every decoder, the deep ones included,
gets causally smoothed spikes (50 ms half-Gaussian). This check asks whether the H1
pattern depends on that choice: GRU and GRU+dropout are retrained on raw 20 ms bins and
compared with the cached smoothed models at 50% random channel loss.

Protocol
  - Seed 1 only (seed 0 is the selection seed, frozen rule 9): a sensitivity check, not a
    test. Settings, kept units, splits and test bins are those of channel_loss_random.
  - Unit-loss draws: the same 10 subsets at 50% loss as channel_loss_random (same
    DRAW_SEED and generation order), so smoothed and raw are compared paired per draw.
  - Raw models are cached under their own configuration (input smooth_sd_bins 0), so a
    raw model can never load as a smoothed one or the reverse.
  - The smoothed GRU, GRU+dropout and Kalman values re-evaluate committed
    channel_loss_random rows, so they are checked against those rows (clean, 50% zeroed,
    50% imputed; seed 1, Kalman's single fit) and not logged again. Any mismatch stops the
    run before anything is logged. Only the 6 raw-input rows go to results.csv; the
    summary CSV shows smoothed and raw side by side.
  - Kalman (smoothed inputs, as for every linear decoder) is the H1 reference, recomputed
    on the same draws.
  - Kept fraction = R² at 50% loss / clean R². For each input, the H1 pattern is reported
    descriptively: plain GRU kept < Kalman's, GRU+dropout kept >= Kalman's, with a 2 SE
    screen over the 10 shared draws (one seed, so no seed term).

Usage:  python experiments/raw_input_sensitivity.py
        python experiments/raw_input_sensitivity.py --quick      # 2 draws, to scratch/quick
"""
import argparse
import csv
import json
import time

import numpy as np

from common import QUICK_DIR, ROOT, log_result, metrics, quick_path, split_trials, start_run, verdict_prefix
from decoders import KalmanDecoder, active_units, causal_gaussian_smooth
import channel_loss_random as channel_loss
import model_cache

SEED = 1
LABELS = ["GRU", "GRU+dropout"]
INPUTS = {"smoothed": channel_loss.SMOOTH_SD_BINS, "raw": 0}
LOSS_FRAC = 0.5
SE_MULTIPLIER = 2.0
SUMMARY_CSV = ROOT / "results" / "raw_input_sensitivity.csv"
MODELS = channel_loss.MODELS     # a --quick run uses scratch/quick/models instead


def loss_draws(n_units, n_draws):
    """The unit subsets of channel_loss_random at LOSS_FRAC: same seed and same generation
    order (one list per loss fraction, in LOSS_FRACS order), so draw k is the same subset."""
    rng = np.random.default_rng(channel_loss.DRAW_SEED)
    draws = {}
    for loss_frac in channel_loss.LOSS_FRACS:
        subsets = []
        for _ in range(n_draws):
            subsets.append(rng.choice(n_units, size=int(round(loss_frac * n_units)), replace=False))
        draws[loss_frac] = subsets
    return draws[LOSS_FRAC]


def get_deep_model(label, input_name, features, velocity, train, val, session, keep):
    """A cached (or newly trained) deep decoder for one input type."""
    input_spec = {"smooth_sd_bins": INPUTS[input_name], "min_rate_hz": channel_loss.MIN_RATE_HZ}
    session_dir = session["session"].split("_")[1]
    config = model_cache.cache_config(channel_loss.deep_decoder(label, SEED), input_spec,
                                      channel_loss.TARGET_SPEC, session_dir, keep, train, val)

    def train_model():
        started = time.time()
        model = channel_loss.deep_decoder(label, SEED).fit(features, velocity, train, val)
        print(f"    trained {label} on {input_name} bins, seed {SEED}: val R² {model.val_r2:.3f} "
              f"({time.time() - started:.0f} s)")
        return model

    model, path, trained = model_cache.get_or_train(label, config, train_model, MODELS)
    return model


def score_draws(model, features, velocity, test, train, subsets):
    """
    Test R² clean and with each subset of units lost, in both failure modes.
    Returns {"clean": float, "zeroed": [R² per draw], "imputed": [R² per draw]}.
    Prediction starts WARMUP_BINS before the first test bin, as in channel_loss_random.
    """
    start = max(0, np.flatnonzero(test)[0] - channel_loss.WARMUP_BINS)
    features_scored = features[start:]
    velocity_scored = velocity[start:]
    test_scored = test[start:]
    training_mean = features[train].mean(0)

    clean = metrics(velocity_scored[test_scored], model.predict(features_scored, rows=test_scored))["r2"]
    scores = {"clean": clean, "zeroed": [], "imputed": []}
    for mode in ["zeroed", "imputed"]:
        for subset in subsets:
            lossy = features_scored.copy()
            # A dead channel reads zero spikes (zeroed), or is known and filled with its
            # training mean (imputed). For raw bins zero is zero spikes; for smoothed
            # features it is the smoothed value of zero spikes, also 0.
            if mode == "zeroed":
                lossy[:, subset] = 0.0
            else:
                lossy[:, subset] = training_mean[subset]
            prediction = model.predict(lossy, rows=test_scored)
            scores[mode].append(metrics(velocity_scored[test_scored], prediction)["r2"])
    return scores


def check_against_committed(smoothed_scores, session_name):
    """
    Compare re-evaluated smoothed values with the committed channel_loss_random rows (the
    R² mean over draws, stored to 4 decimals). Deep decoders: seed SEED; Kalman: its single
    deterministic fit (seed label 0). Prints each comparison; raises on any mismatch.
    """
    committed = {}
    with open(ROOT / "results.csv") as f:
        for row in csv.DictReader(f):
            if row["experiment"] == "channel_loss_random" and row["session"] == session_name:
                committed[(row["decoder"], int(row["seed"]), row["condition"])] = float(row["r2"])

    mismatches = []
    n_compared = 0
    print("\n  check: smoothed re-evaluations against committed channel_loss_random rows")
    for label, scores in smoothed_scores.items():
        if label == "Kalman":
            seed = 0
        else:
            seed = SEED
        values = {"zeroed_loss0.00": scores["clean"],
                  f"zeroed_loss{LOSS_FRAC:.2f}": float(np.mean(scores["zeroed"])),
                  f"imputed_loss{LOSS_FRAC:.2f}": float(np.mean(scores["imputed"]))}
        for condition, value in values.items():
            stored = committed[(label, seed, condition)]
            n_compared += 1
            if round(value, 4) == stored:
                outcome = "match"
            else:
                outcome = "MISMATCH"
                mismatches.append((label, condition))
            print(f"  {label:12s} seed {seed} {condition:18s} re-evaluated {round(value, 4):.4f} "
                  f"committed {stored:.4f} {outcome}")
    print(f"  compared {n_compared}; mismatches {len(mismatches)}")
    if len(mismatches) > 0:
        raise SystemExit(f"smoothed re-evaluations do not reproduce committed rows: {mismatches}; nothing logged")


def kept_versus_reference(scores, reference, mode):
    """Kept fraction minus the reference's, paired per draw: (mean, 2 SE over draws)."""
    kept = np.array(scores[mode]) / scores["clean"]
    reference_kept = np.array(reference[mode]) / reference["clean"]
    paired = kept - reference_kept
    se = float(np.sqrt(paired.var(ddof=1) / len(paired)))
    return float(paired.mean()), SE_MULTIPLIER * se


def run(session, quick=False):
    velocity = session["velocity"]
    train, val, test = split_trials(session["trial_ids"])
    keep = active_units(session["spikes"], train, session["bin_size"], channel_loss.MIN_RATE_HZ)
    n_draws = channel_loss.N_DRAWS
    if quick:
        n_draws = 2
    subsets = loss_draws(int(keep.sum()), n_draws)

    # Kalman, the H1 reference, always on smoothed inputs.
    smoothed = causal_gaussian_smooth(session["spikes"][:, keep], channel_loss.SMOOTH_SD_BINS)
    kalman = KalmanDecoder(**channel_loss.CONFIG["Kalman"]).fit(
        smoothed, velocity, train, position=session["position"], bin_size=session["bin_size"])
    reference = score_draws(kalman, smoothed, velocity, test, train, subsets)

    all_scores = {}
    for input_name in INPUTS:
        features = causal_gaussian_smooth(session["spikes"][:, keep], INPUTS[input_name])
        for label in LABELS:
            model = get_deep_model(label, input_name, features, velocity, train, val, session, keep)
            all_scores[(label, input_name)] = score_draws(model, features, velocity, test, train, subsets)

    # The smoothed models and Kalman must reproduce their committed channel_loss_random
    # rows before any new row is logged.
    smoothed_scores = {"Kalman": reference}
    for label in LABELS:
        smoothed_scores[label] = all_scores[(label, "smoothed")]
    if not quick:
        check_against_committed(smoothed_scores, session["session"])

    # Rows: only the raw-input models (one per decoder x condition, R² averaged over draws).
    log_rows = []
    for label in LABELS:
        log_rows.append((label, "raw", all_scores[(label, "raw")]))
    for label, input_name, scores in log_rows:
        conditions = {"clean": [scores["clean"]], f"zeroed_loss{LOSS_FRAC:.2f}": scores["zeroed"],
                      f"imputed_loss{LOSS_FRAC:.2f}": scores["imputed"]}
        for condition, r2s in conditions.items():
            log_result({"experiment": "raw_input_sensitivity", "session": session["session"],
                        "decoder": label, "condition": f"{input_name}_{condition}", "seed": SEED,
                        "split": "test", "r2": round(float(np.mean(r2s)), 4),
                        "params": json.dumps({"input": input_name, "n_draws": len(r2s),
                                              "r2_sd_over_draws": round(float(np.std(r2s)), 4)})})

    summarize(all_scores, reference)
    return all_scores


def summarize(all_scores, reference):
    """Print and save kept fractions, paired comparisons with Kalman, and the H1 pattern."""
    print(f"\n  single seed ({SEED}), 50% random loss; kept = R² at 50% loss / clean R²")
    print(f"  {'decoder':12s} {'input':9s} {'clean':>6s} | {'zeroed':>6s} {'kept':>5s} | {'imputed':>7s} {'kept':>5s}")
    reference_line = (f"  {'Kalman':12s} {'smoothed':9s} {reference['clean']:6.3f} | "
                      f"{np.mean(reference['zeroed']):6.3f} {np.mean(reference['zeroed']) / reference['clean']:5.0%} | "
                      f"{np.mean(reference['imputed']):7.3f} {np.mean(reference['imputed']) / reference['clean']:5.0%}")
    print(reference_line)
    summary_rows = []
    for (label, input_name), scores in all_scores.items():
        zeroed = float(np.mean(scores["zeroed"]))
        imputed = float(np.mean(scores["imputed"]))
        print(f"  {label:12s} {input_name:9s} {scores['clean']:6.3f} | {zeroed:6.3f} "
              f"{zeroed / scores['clean']:5.0%} | {imputed:7.3f} {imputed / scores['clean']:5.0%}")
        for mode in ["zeroed", "imputed"]:
            difference, threshold = kept_versus_reference(scores, reference, mode)
            summary_rows.append({"decoder": label, "input": input_name, "mode": mode, "seed": SEED,
                                 "clean_r2": round(scores["clean"], 4),
                                 "lossy_r2": round(float(np.mean(scores[mode])), 4),
                                 "kept_minus_kalman": round(difference, 4),
                                 "two_se_over_draws": round(threshold, 4)})

    print("\n  kept fraction minus Kalman's, paired per draw (2 SE over draws; one seed)")
    for row in summary_rows:
        print(f"  {row['decoder']:12s} {row['input']:9s} {row['mode']:8s} "
              f"{row['kept_minus_kalman']:+7.3f} (2 SE {row['two_se_over_draws']:.3f})")

    # The H1 pattern per input, zeroed mode: plain GRU clearly below Kalman, GRU+dropout
    # not clearly below. Descriptive only: one seed, no verdict.
    for input_name in INPUTS:
        plain = None
        dropout = None
        for row in summary_rows:
            if row["input"] == input_name and row["mode"] == "zeroed":
                if row["decoder"] == "GRU":
                    plain = row
                elif row["decoder"] == "GRU+dropout":
                    dropout = row
        plain_fragile = plain["kept_minus_kalman"] < -plain["two_se_over_draws"]
        dropout_holds = dropout["kept_minus_kalman"] > -dropout["two_se_over_draws"]
        print(f"  {verdict_prefix()}H1 pattern on {input_name} bins (descriptive, single seed): plain GRU clearly more "
              f"fragile than Kalman: {plain_fragile}; GRU+dropout not clearly more fragile: {dropout_holds}")

    with open(SUMMARY_CSV, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary_rows[0]))
        writer.writeheader()
        writer.writerows(summary_rows)
    print(f"  summary saved to {SUMMARY_CSV}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true", help="2 draws; every output to scratch/quick")
    parser.add_argument("--allow-dirty", action="store_true",
                        help="run on a dirty tree (quick checks only); rows carry -dirty")
    args = parser.parse_args()
    from data import get_session, list_sessions
    # A smoke test writes nothing into results.csv, results/ or figures/.
    if args.quick:
        SUMMARY_CSV = quick_path(SUMMARY_CSV)
        MODELS = QUICK_DIR / "models"
    start_run([SUMMARY_CSV], allow_dirty=args.allow_dirty, quick=args.quick)
    run(get_session(list_sessions().path[0]), quick=args.quick)
