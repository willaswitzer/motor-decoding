"""Why does the Kalman filter underperform on day 0? A diagnostic, not a figure.

Hypothesis: much of the population activity (especially PMd, during holds and the delay
before each reach) is unrelated to velocity. The Kalman filter's generative model
(firing = H * velocity + noise) has nowhere to put that activity, so it decodes it as
velocity. The Wiener filter is fit discriminatively and learns to ignore it.

Predictions if the hypothesis is right:
  1. Kalman on M1 units alone does much better than Kalman on PMd alone or on both.
  2. During still periods (true speed < 2 cm/s) the Kalman filter predicts large speeds,
     and the Wiener filter does not.

Usage: python experiments/baselines_kalman_check.py
"""
import numpy as np

from common import metrics, split_trials
from decoders import KalmanDecoder, WienerDecoder, active_units, causal_gaussian_smooth

STILL = 2.0     # cm/s
MOVING = 10.0   # cm/s
STATE, POS = "pva", None   # set in __main__


def speed_profile(y, pred, mask):
    true_s = np.linalg.norm(y[mask], axis=1)
    pred_s = np.linalg.norm(pred[mask], axis=1)
    return pred_s[true_s < STILL].mean(), pred_s[true_s > MOVING].mean()


def best_kalman(X, y, train, val):
    best = None
    for lag in [0, 2, 4, 6]:
        m = KalmanDecoder(lag=lag, state=STATE).fit(X, y, train, position=POS, bin_size=0.02)
        r2 = metrics(y[val], m.predict(X, rows=val))["r2"]
        if best is None or r2 > best[1]:
            best = (m, r2)
    return best


if __name__ == "__main__":
    from data import get_session, list_sessions

    s = get_session(list_sessions().path[0])
    y = s["velocity"]
    POS = s["position"]
    train, val, test = split_trials(s["trial_ids"])
    keep = active_units(s["spikes"], train, s["bin_size"])
    Xall = causal_gaussian_smooth(s["spikes"], 2.5)

    ts = np.linalg.norm(y[val], axis=1)
    print(f"validation bins: {np.mean(ts < STILL):.0%} still (< {STILL} cm/s), "
          f"{np.mean(ts > MOVING):.0%} moving (> {MOVING} cm/s); "
          f"true mean speed still {ts[ts < STILL].mean():.1f}, moving {ts[ts > MOVING].mean():.1f} cm/s\n")
    print(f"{'units':12s} {'n':>4s} | {'decoder':7s} | {'val R²':>7s} | "
          f"pred speed when still | pred speed when moving")

    for label, sel in [("M1 only", s["unit_array"] == "M1"),
                       ("PMd only", s["unit_array"] == "PMd"),
                       ("both", np.ones(len(keep), bool))]:
        cols = keep & sel
        X = Xall[:, cols]
        k, k_r2 = best_kalman(X, y, train, val)
        w = max(WienerDecoder.fit_path(X, y, train, 15, [1e3, 1e4, 1e5, 1e6]),
                key=lambda m: metrics(y[val], m.predict(X, rows=val))["r2"])
        w_r2 = metrics(y[val], w.predict(X, rows=val))["r2"]
        for name, model, r2 in [("Kalman", k, k_r2), ("Wiener", w, w_r2)]:
            still, moving = speed_profile(y, model.predict(X), val)
            print(f"{label:12s} {cols.sum():4d} | {name:7s} | {r2:7.3f} | "
                  f"{still:20.1f} | {moving:22.1f}")
