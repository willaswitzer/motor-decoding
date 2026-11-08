"""Experiment A at its selected settings, on the reported seeds: clean day-0 test metrics
and CPU latency for Wiener, Kalman, GRU and Transformer.

The original Experiment A scripts (baselines_linear, baselines_gru, baselines_transformer)
select each decoder's settings on validation and then report seeds 0-4. This script
reruns Experiment A without re-selection: it uses the settings those scripts selected
(CONFIG in channel_loss_random.py), which were selected on bin-center labels (decision
log, 2026-11-08), and reports seeds 1-5 (seed 0 chose the deep decoders' sizes, so it is
never reported, frozen rule 9). Wiener and Kalman are deterministic: one fit each.

Scoring is as in the original scripts: predict over the whole session, score the test
bins with R², per-axis R² and correlation, MAE; time one online step on CPU. Deep models
come from the model cache (channel_loss_random.get_model), so channel_loss_random and
channel_loss_structured later reuse exactly these models.

Usage:  python experiments/baselines_fixed_config.py
        python experiments/baselines_fixed_config.py --quick     # seed 1 only, to scratch/quick
"""
import argparse
import json
import time

import numpy as np

from common import log_result, metrics, split_trials, start_run
from decoders import active_units, causal_gaussian_smooth
import channel_loss_random as channel_loss

DECODERS = ["Wiener", "Kalman", "GRU", "Transformer"]
SELECTION_NOTE = "Experiment A settings, selected on validation with bin-center labels"


def run(session, quick=False):
    velocity = session["velocity"]
    train, val, test = split_trials(session["trial_ids"])
    keep = active_units(session["spikes"], train, session["bin_size"], channel_loss.MIN_RATE_HZ)
    features = causal_gaussian_smooth(session["spikes"][:, keep], channel_loss.SMOOTH_SD_BINS)
    print(f"{session['session']}: {int(keep.sum())} units | label time "
          f"{session.get('label_time', 'bin_center')} | test bins {int(test.sum())}")
    seeds = channel_loss.REPORTED_SEEDS
    if quick:
        seeds = seeds[:1]

    test_r2 = {}
    for name in DECODERS:
        if name in ("Wiener", "Kalman"):
            decoder_seeds = [0]          # deterministic: one fit, seed label 0 as before
        else:
            decoder_seeds = seeds
        for seed in decoder_seeds:
            started = time.time()
            model = channel_loss.get_model(name, seed, features, velocity, train, val, session, keep)
            prediction = model.predict(features)
            scores = metrics(velocity[test], prediction[test])
            latency = model.step_latency_us(features)
            test_r2.setdefault(name, []).append(scores["r2"])
            print(f"  {name:12s} seed {seed}: test R² {scores['r2']:.4f} (x {scores['r2_x']:.4f}, "
                  f"y {scores['r2_y']:.4f}) | MAE {scores['mae_cm_s']:.3f} cm/s | {latency:.1f} µs/bin "
                  f"({time.time() - started:.0f} s)")
            rounded = {}
            for key, value in scores.items():
                rounded[key] = round(value, 4)
            params = {"config": channel_loss.CONFIG[name], "selection": SELECTION_NOTE}
            log_result({"experiment": "baselines", "session": session["session"], "decoder": name,
                        "condition": "clean", "seed": seed, "split": "test",
                        "latency_us": round(latency, 2), "params": json.dumps(params), **rounded})

    print("\n  test R², mean ± SD over the reported seeds (one fit for Wiener and Kalman)")
    for name in DECODERS:
        values = np.array(test_r2[name])
        if len(values) > 1:
            spread = float(values.std(ddof=1))
        else:
            spread = 0.0
        print(f"  {name:12s} {values.mean():.4f} ± {spread:.4f} ({len(values)} fit(s))")
    return test_r2


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true", help="seed 1 only; every output to scratch/quick")
    parser.add_argument("--allow-dirty", action="store_true",
                        help="run on a dirty tree (quick checks only); rows carry -dirty")
    args = parser.parse_args()
    from data import get_session, list_sessions
    if args.quick:
        # A smoke test caches no model in the real cache.
        from common import QUICK_DIR
        channel_loss.MODELS = QUICK_DIR / "models"
    start_run([], allow_dirty=args.allow_dirty, quick=args.quick)
    run(get_session(list_sessions().path[0]), quick=args.quick)
