"""Grid-edge check for Wiener n_lags and Kalman r_shrink (frozen rule 10), validation only.

Decision rule (decision log 2026-11-08, fixed before running, 7b94268): extend only if the
best new setting beats the current best by >= 0.010 val R². Day 0, bin-end labels, the
experiments' kept units and causal smoothing; every setting is scored on the same
validation bins (predict over the whole session, rows=val; the first validation bin is
far past 50, so 50 lags change no scored bin). The test set is never scored here.

  - Wiener: alpha re-selected over {1e2 ... 1e7} at n_lags 40 and at 50; best@50 vs best@40.
  - Kalman (state pva): lag {0, 2, 4, 6} and q_scale {0.01, 0.03, 0.1, 1} re-selected at
    r_shrink 0.5, 0.75 and 1.0; best@0.75 and best@1.0 vs best@0.5. r_shrink blends the
    observation-noise matrix toward its diagonal, R <- (1 - r) R + r diag(R); 1.0 makes it
    fully diagonal, the top of the valid range [0, 1].

Usage:  python checks/grid_edge_check.py      # writes checks/grid_edge_check.json
"""
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "experiments"))
sys.path.insert(0, str(REPO))
import baselines_linear
import channel_loss_random as channel_loss
from common import metrics, split_trials
from data import get_session, list_sessions
from decoders import KalmanDecoder, WienerDecoder, active_units, causal_gaussian_smooth

THRESHOLD = 0.010
OUT_JSON = REPO / "checks" / "grid_edge_check.json"
KALMAN_LAGS = [0, 2, 4, 6]
KALMAN_QS = [0.01, 0.03, 0.1, 1]

session = get_session(list_sessions().path[0])
velocity = session["velocity"]
train, val, test = split_trials(session["trial_ids"])
keep = active_units(session["spikes"], train, session["bin_size"], channel_loss.MIN_RATE_HZ)
features = causal_gaussian_smooth(session["spikes"][:, keep], channel_loss.SMOOTH_SD_BINS)
print(f"label time {session['label_time']}; validation bins {int(val.sum())} (first {np.flatnonzero(val)[0]}); test not scored")


def val_r2(model):
    return metrics(velocity[val], model.predict(features, rows=val))["r2"]


# Wiener: best alpha at each lag count.
wiener = {}
for n_lags in [40, 50]:
    scores = {}
    for model in WienerDecoder.fit_path(features, velocity, train, n_lags, baselines_linear.WIENER_ALPHAS):
        scores[model.alpha] = val_r2(model)
    best_alpha = max(scores, key=scores.get)
    wiener[n_lags] = {"best_alpha": best_alpha, "best_val_r2": scores[best_alpha], "all": scores}
    print(f"Wiener n_lags {n_lags}: best alpha {best_alpha:g}, val R² {scores[best_alpha]:.4f}")
wiener_gain = wiener[50]["best_val_r2"] - wiener[40]["best_val_r2"]
wiener_extend = wiener_gain >= THRESHOLD
print(f"Wiener best@50 - best@40 = {wiener_gain:+.3f} -> extend: {wiener_extend}")

# Kalman: best lag and q at each r_shrink.
kalman = {}
for r_shrink in [0.5, 0.75, 1.0]:
    scores = {}
    for lag in KALMAN_LAGS:
        for q_scale in KALMAN_QS:
            model = KalmanDecoder(state="pva", lag=lag, q_scale=q_scale, r_shrink=r_shrink).fit(
                features, velocity, train, position=session["position"], bin_size=session["bin_size"])
            scores[f"lag {lag}, q {q_scale}"] = val_r2(model)
    best = max(scores, key=scores.get)
    kalman[r_shrink] = {"best": best, "best_val_r2": scores[best], "all": scores}
    print(f"Kalman r_shrink {r_shrink}: best {best}, val R² {scores[best]:.4f}")
current_kalman = kalman[0.5]["all"]["lag 2, q 0.1"]
print(f"Kalman kept setting (lag 2, q 0.1, r_shrink 0.5): val R² {current_kalman:.4f}")
kalman_gains = {}
for r_shrink in [0.75, 1.0]:
    kalman_gains[r_shrink] = kalman[r_shrink]["best_val_r2"] - kalman[0.5]["best_val_r2"]
    print(f"Kalman best@{r_shrink} - best@0.5 = {kalman_gains[r_shrink]:+.3f} -> extend: {kalman_gains[r_shrink] >= THRESHOLD}")

OUT_JSON.write_text(json.dumps({
    "label_time": session["label_time"], "threshold": THRESHOLD, "validation_bins": int(val.sum()),
    "wiener": {str(k): {"best_alpha": v["best_alpha"], "best_val_r2": v["best_val_r2"],
                        "all": {f"{a:g}": s for a, s in v["all"].items()}} for k, v in wiener.items()},
    "wiener_gain_50_vs_40": wiener_gain, "wiener_extend": wiener_extend,
    "kalman": {str(k): v for k, v in kalman.items()},
    "kalman_kept_setting_val_r2": current_kalman,
    "kalman_gains_vs_0.5": {str(k): v for k, v in kalman_gains.items()},
    "kalman_extend": any(g >= THRESHOLD for g in kalman_gains.values()),
}, indent=2) + "\n")
print(f"saved {OUT_JSON}")
