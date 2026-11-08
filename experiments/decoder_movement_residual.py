"""Movement-only R² (item 26) and within-target residual R² (item 33) for the Experiment A
decoders, as defined in the decision log on 2026-11-08 before any result.

  - Models: Wiener and Kalman (one deterministic fit each) and GRU and Transformer seeds
    1-5 at the selected settings, loaded from the model cache (a missing model raises;
    nothing is retrained). Day 0, bin-end labels, the decoders' test bins.
  - Movement-only R²: each decoder scored on test bins whose TRUE speed exceeds 10 cm/s
    (primary) and 5 cm/s (sensitivity), the same subsets as the template rows.
  - Within-target residual R²: T is the committed oracle template prediction (per-target
    mean training velocity aligned to each trial's movement onset; template_baseline.py).
    Residual truth = v - T, residual prediction = yhat - T, scored on all test bins and on
    the true-speed movement subsets. Replaying the template (yhat = T) scores <= 0 by
    construction; a decoder's residual R² is trial-specific velocity decoded beyond target
    and onset timing. The oracle uses test-trial onset only to define T; the decoders
    never see it.

Usage:  python experiments/decoder_movement_residual.py
        python experiments/decoder_movement_residual.py --quick     # every output to scratch/quick
"""
import argparse
import json

import numpy as np

from common import log_result, metrics, split_trials, start_run, verdict_prefix
from decoders import KalmanDecoder, WienerDecoder, active_units, causal_gaussian_smooth
import baselines_figures
import channel_loss_random as channel_loss
import template_baseline as template

MOVING_SPEEDS = template.MOVING_SPEEDS     # [10.0, 5.0] cm/s, as for the template rows
ORACLE_NAME = template.VARIANTS["oracle"]


def subsets(velocity, test):
    """{subset name: boolean mask}: all test bins, and test bins with TRUE speed above each
    MOVING_SPEEDS threshold."""
    speed = np.linalg.norm(velocity, axis=1)
    masks = {"all": test}
    for threshold in MOVING_SPEEDS:
        masks[f"moving_above_{int(threshold)}cms"] = test & (speed > threshold)
    return masks


def movement_scores(velocity, prediction, masks):
    """Item 26: metrics of the prediction on each movement subset (not on "all")."""
    scores = {}
    for name, mask in masks.items():
        if name != "all":
            scores[name] = dict(metrics(velocity[mask], prediction[mask]), n_bins=int(mask.sum()))
    return scores


def residual_scores(velocity, prediction, reference, masks):
    """
    Item 33: metrics of (prediction - reference) against (velocity - reference) on each
    subset. velocity, prediction, reference [T, 2] cm/s.
    """
    residual_truth = velocity - reference
    residual_prediction = prediction - reference
    scores = {}
    for name, mask in masks.items():
        scores[name] = dict(metrics(residual_truth[mask], residual_prediction[mask]), n_bins=int(mask.sum()))
    return scores


def oracle_reference(session, velocity, train, test):
    """The committed oracle template prediction T [T_bins, 2] on the test trials."""
    table = template.trial_table(session)
    train_ids = template.trial_ids_in(session, train)
    test_ids = template.trial_ids_in(session, test)
    aligned, n_fallbacks = template.alignment_bins(table, velocity, "oracle")
    templates = template.build_templates(velocity, table, aligned, train_ids)
    reference = template.predict(templates, table, aligned, test_ids, len(velocity))
    return reference, n_fallbacks


def decoder_predictions(session, features, velocity, train, val, keep):
    """{(decoder, seed): full-session prediction} for the Experiment A models."""
    predictions = {}
    wiener = WienerDecoder(**channel_loss.CONFIG["Wiener"]).fit(features, velocity, train)
    predictions[("Wiener", 0)] = wiener.predict(features)
    kalman = KalmanDecoder(**channel_loss.CONFIG["Kalman"]).fit(
        features, velocity, train, position=session["position"], bin_size=session["bin_size"])
    predictions[("Kalman", 0)] = kalman.predict(features)
    for label in ["GRU", "Transformer"]:
        for seed in channel_loss.REPORTED_SEEDS:
            model = baselines_figures.cached_deep_model(label, seed, features, velocity, train, val, session, keep)
            predictions[(label, seed)] = model.predict(features)
    return predictions


def log_scores(session, experiment, decoder, seed, scores, extra):
    for condition, values in scores.items():
        rounded = {}
        for key, value in values.items():
            if key != "n_bins":
                rounded[key] = round(value, 4)
        params = dict(extra, n_bins=values["n_bins"])
        log_result({"experiment": experiment, "session": session["session"], "decoder": decoder,
                    "condition": condition, "seed": seed, "split": "test", "params": json.dumps(params),
                    **rounded})


def run(session):
    velocity = session["velocity"]
    train, val, test = split_trials(session["trial_ids"])
    keep = active_units(session["spikes"], train, session["bin_size"], channel_loss.MIN_RATE_HZ)
    features = causal_gaussian_smooth(session["spikes"][:, keep], channel_loss.SMOOTH_SD_BINS)
    masks = subsets(velocity, test)
    reference, n_fallbacks = oracle_reference(session, velocity, train, test)
    bin_counts = []
    for name, mask in masks.items():
        bin_counts.append(f"{name} {int(mask.sum())}")
    print(f"{session['session']}: label time {session.get('label_time', 'bin_center')} | bins: "
          f"{', '.join(bin_counts)} | oracle onset fallbacks {n_fallbacks}")

    # Template replay: residual prediction is 0, the reference point for item 33.
    log_scores(session, "within_target_residual", ORACLE_NAME, 0,
               residual_scores(velocity, reference, reference, masks), {"reference": "oracle template"})

    collected = {}
    for (decoder, seed), prediction in decoder_predictions(session, features, velocity, train, val, keep).items():
        movement = movement_scores(velocity, prediction, masks)
        residual = residual_scores(velocity, prediction, reference, masks)
        log_scores(session, "movement_only_r2", decoder, seed, movement, {})
        log_scores(session, "within_target_residual", decoder, seed, residual, {"reference": "oracle template"})
        for condition, values in movement.items():
            collected.setdefault(("movement", decoder, condition), []).append(values["r2"])
        for condition, values in residual.items():
            collected.setdefault(("residual", decoder, condition), []).append(values["r2"])

    print(f"\n  {verdict_prefix()}R², mean ± SD over seeds 1-5 (one fit for Wiener and Kalman)")
    for (analysis, decoder, condition), values in sorted(collected.items()):
        values = np.array(values)
        if len(values) > 1:
            spread = float(values.std(ddof=1))
        else:
            spread = 0.0
        print(f"  {analysis:9s} {condition:20s} {decoder:12s} {values.mean():.4f} ± {spread:.4f} ({len(values)})")
    return collected


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true", help="every output to scratch/quick")
    parser.add_argument("--allow-dirty", action="store_true",
                        help="run on a dirty tree (quick checks only); rows carry -dirty")
    args = parser.parse_args()
    from data import get_session, list_sessions
    start_run([], allow_dirty=args.allow_dirty, quick=args.quick)
    run(get_session(list_sessions().path[0]))
