"""Kalman investigation (backlog item 25), validation only; rule fixed before running
(decision log 2026-11-08, "Kalman investigation (item 25): variants and adoption rule").

State pva throughout. For each variant, lag, q_scale {0.01, 0.03, 0.1, 1} and r_shrink
{0, 0.5} are re-selected on validation R² (bin-end labels; same validation bins for every
setting; the test set is never scored here):
  - current: smoothed inputs (50 ms half-Gaussian), lag {0, 2, 4, 6} (the existing grid)
  - variant 1: unsmoothed 20 ms bins, lag {0, 2, 4, 6}
  - variant 2: smoothed inputs, finer lag {0, 1, 2, 3, 4, 5, 6, 8, 10}
  - variant 3: unsmoothed bins, finer lag
A variant is adopted only if its best beats the kept Kalman (lag 2, q 0.1, r_shrink 0.5)
by >= 0.010 val R².

Usage:  python checks/kalman_item25.py     # writes checks/kalman_item25.json
"""
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "experiments"))
sys.path.insert(0, str(REPO))
import channel_loss_random as channel_loss
from common import metrics, split_trials
from data import get_session, list_sessions
from decoders import KalmanDecoder, active_units, causal_gaussian_smooth

THRESHOLD = 0.010
OUT_JSON = REPO / "checks" / "kalman_item25.json"
Q_GRID = [0.01, 0.03, 0.1, 1]
R_GRID = [0.0, 0.5]
COARSE_LAGS = [0, 2, 4, 6]
FINE_LAGS = [0, 1, 2, 3, 4, 5, 6, 8, 10]
VARIANTS = {"current (smoothed, coarse lag)": (channel_loss.SMOOTH_SD_BINS, COARSE_LAGS),
            "variant 1 (unsmoothed, coarse lag)": (0, COARSE_LAGS),
            "variant 2 (smoothed, fine lag)": (channel_loss.SMOOTH_SD_BINS, FINE_LAGS),
            "variant 3 (unsmoothed, fine lag)": (0, FINE_LAGS)}

session = get_session(list_sessions().path[0])
velocity = session["velocity"]
train, val, test = split_trials(session["trial_ids"])
keep = active_units(session["spikes"], train, session["bin_size"], channel_loss.MIN_RATE_HZ)


def val_r2(features, lag, q_scale, r_shrink):
    model = KalmanDecoder(state="pva", lag=lag, q_scale=q_scale, r_shrink=r_shrink).fit(
        features, velocity, train, position=session["position"], bin_size=session["bin_size"])
    return metrics(velocity[val], model.predict(features, rows=val))["r2"]


smoothed = causal_gaussian_smooth(session["spikes"][:, keep], channel_loss.SMOOTH_SD_BINS)
kept = channel_loss.CONFIG["Kalman"]
kept_val = val_r2(smoothed, kept["lag"], kept["q_scale"], kept["r_shrink"])
print(f"label time {session['label_time']}; kept Kalman (lag 2, q 0.1, r 0.5) val R² {kept_val:.4f}; test not scored")

result = {"label_time": session["label_time"], "threshold": THRESHOLD, "kept_val_r2": kept_val, "variants": {}}
adopt = []
for name, (smooth_sd_bins, lags) in VARIANTS.items():
    features = causal_gaussian_smooth(session["spikes"][:, keep], smooth_sd_bins)
    scores = {}
    for lag in lags:
        for q_scale in Q_GRID:
            for r_shrink in R_GRID:
                scores[f"lag {lag}, q {q_scale}, r {r_shrink}"] = val_r2(features, lag, q_scale, r_shrink)
    best = max(scores, key=scores.get)
    gain = scores[best] - kept_val
    adopted = gain >= THRESHOLD
    if adopted:
        adopt.append(name)
    result["variants"][name] = {"best": best, "best_val_r2": scores[best], "gain_vs_kept": gain,
                                "adopted": adopted, "all": scores}
    print(f"{name}: best {best}, val R² {scores[best]:.4f}, gain vs kept {gain:+.3f} -> adopt: {adopted}")
result["adopted"] = adopt
OUT_JSON.write_text(json.dumps(result, indent=2) + "\n")
print(f"adopted: {adopt or 'none'}; saved {OUT_JSON}")
