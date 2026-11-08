"""Regenerate the Experiment A figures (baselines_linear.png, baselines_gru.png,
baselines_all.png) on the current label regime, without re-running selection.

The original scripts (baselines_linear, baselines_gru, baselines_transformer) select
settings on validation, log seed 0-4 rows and then draw their figures. This script draws
the same three figures with each script's own plot_figure, from the fixed-config models
that experiments/baselines_fixed_config.py scored: Wiener and Kalman refit
(deterministic), GRU and Transformer seeds 1-5 loaded from the model cache (a missing
model raises; nothing is trained). It logs no rows. The bar panels read Experiment A's
rows from results.csv (read_results, single label regime). Figures only; no verdicts.

Usage:  python experiments/baselines_figures.py
"""
from common import metrics, split_trials
from decoders import KalmanDecoder, WienerDecoder, active_units, causal_gaussian_smooth
import baselines_gru
import baselines_linear
import baselines_transformer
import channel_loss_random as channel_loss
import model_cache


def cached_deep_model(label, seed, features, velocity, train, val, session, keep):
    """A deep model from the cache; raises instead of training if it is missing."""
    config = channel_loss.deep_cache_config(label, seed, keep, train, val, session)
    path = model_cache.model_path(channel_loss.MODELS, label, config)
    if not path.exists():
        raise FileNotFoundError(f"{path.name} is not cached; run baselines_fixed_config.py first")
    return model_cache.load_model(path, config)


def scored(model, features, velocity, test):
    """{"pred": full-session prediction, "val_r2": ..., plus test metrics}, as the
    original scripts pass to their plot functions."""
    prediction = model.predict(features)
    row = {"pred": prediction, **metrics(velocity[test], prediction[test])}
    row["val_r2"] = getattr(model, "val_r2", None)
    return row


def run(session):
    velocity = session["velocity"]
    train, val, test = split_trials(session["trial_ids"])
    keep = active_units(session["spikes"], train, session["bin_size"], channel_loss.MIN_RATE_HZ)
    features = causal_gaussian_smooth(session["spikes"][:, keep], channel_loss.SMOOTH_SD_BINS)
    print(f"{session['session']}: label time {session.get('label_time', 'bin_center')}")

    wiener = WienerDecoder(**channel_loss.CONFIG["Wiener"]).fit(features, velocity, train)
    kalman = KalmanDecoder(**channel_loss.CONFIG["Kalman"]).fit(
        features, velocity, train, position=session["position"], bin_size=session["bin_size"])
    linear = {"Wiener": scored(wiener, features, velocity, test),
              "Kalman": scored(kalman, features, velocity, test)}
    baselines_linear.plot_figure(session, velocity, test, linear)

    deep_rows = {}
    for label in ["GRU", "Transformer"]:
        rows = []
        for seed in channel_loss.REPORTED_SEEDS:
            model = cached_deep_model(label, seed, features, velocity, train, val, session, keep)
            rows.append(scored(model, features, velocity, test))
        deep_rows[label] = rows
        print(f"  {label}: {len(rows)} cached seeds loaded")
    baselines_gru.plot_figure(session, velocity, test, deep_rows["GRU"])
    # The example trace is the seed with the best validation R² (not test), as before.
    best_transformer = deep_rows["Transformer"][0]
    for row in deep_rows["Transformer"]:
        if row["val_r2"] > best_transformer["val_r2"]:
            best_transformer = row
    baselines_transformer.plot_figure(session, velocity, test, best_transformer)


if __name__ == "__main__":
    from data import get_session, list_sessions
    run(get_session(list_sessions().path[0]))
