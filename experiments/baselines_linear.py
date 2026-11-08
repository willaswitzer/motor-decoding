"""Experiment A, part 1: linear decoder baselines on day 0 (Wiener and steady-state Kalman).

Protocol (matches the README's fixed analysis choices):
  - 20 ms bins, spikes smoothed with a causal 50 ms half-Gaussian
  - rewarded trials only, split 70/15/15 by trial in time order
  - hyperparameters chosen on validation R²; the chosen model is scored on test once
  - results appended to results.csv, figure saved to figures/baselines_linear.png

Usage:  python experiments/baselines_linear.py            # day 0
        python experiments/baselines_linear.py --session 3
"""
import argparse
import json

import numpy as np

from common import FIGURES, log_result, metrics, split_trials, start_run
from decoders import KalmanDecoder, WienerDecoder, active_units, causal_gaussian_smooth

SMOOTH_SD_BINS = 2.5                       # 50 ms at 20 ms bins
MIN_RATE_HZ = 0.5                          # drop near-silent units (training-trial rate)
WIENER_ALPHAS = [1e2, 1e3, 1e4, 1e5, 1e6, 1e7]
WIENER_LAGS = [25, 30, 40]                 # 500-800 ms of history
KALMAN_GRID = [{"state": st, "lag": L, "q_scale": q, "r_shrink": r}
               for st in ["vel", "pva"] for L in [0, 2, 4, 6]
               for q in [0.01, 0.03, 0.1, 1] for r in [0.0, 0.5]]


def select_wiener(X, y, train, val, session):
    best, scores = None, {}
    for L in WIENER_LAGS:
        for m in WienerDecoder.fit_path(X, y, train, L, WIENER_ALPHAS):
            r2 = metrics(y[val], m.predict(X, rows=val))["r2"]
            scores[(L, m.alpha)] = r2
            if best is None or r2 > best[1]:
                best = (m, r2)
    return best[0], best[1], scores


def select_kalman(X, y, train, val, session):
    best, scores = None, {}
    for p in KALMAN_GRID:
        m = KalmanDecoder(**p).fit(X, y, train, position=session.get("position"),
                                   bin_size=session["bin_size"])
        r2 = metrics(y[val], m.predict(X, rows=val))["r2"]
        scores[tuple(p.values())] = r2
        if best is None or r2 > best[1]:
            best = (m, r2)
    return best[0], best[1], scores


def edge_warning(name, value, grid):
    if value in (grid[0], grid[-1]):
        print(f"    note: best {name} = {value} is at the edge of the grid {grid}")


def run(session, plot=True):
    y = session["velocity"]
    train, val, test = split_trials(session["trial_ids"])
    keep = active_units(session["spikes"], train, session["bin_size"], MIN_RATE_HZ)
    X = causal_gaussian_smooth(session["spikes"][:, keep], SMOOTH_SD_BINS)
    print(f"{session['session']}: {keep.sum()}/{len(keep)} units >= {MIN_RATE_HZ} Hz | "
          f"bins train/val/test {train.sum()}/{val.sum()}/{test.sum()}")

    results = {}
    for name, selector in [("Wiener", select_wiener), ("Kalman", select_kalman)]:
        model, val_r2, scores = selector(X, y, train, val, session)
        pred = model.predict(X)
        m = metrics(y[test], pred[test])
        lat = model.step_latency_us(X)
        if name == "Wiener":
            params = {"n_lags": model.n_lags, "alpha": model.alpha}
        else:
            params = {"state": model.state, "lag": model.lag, "q_scale": model.q_scale,
                      "r_shrink": model.r_shrink}
        results[name] = {"params": params, "val_r2": val_r2, "pred": pred, **m, "latency_us": lat}
        print(f"  {name:7s} {json.dumps(params):48s} val R² {val_r2:.3f} | "
              f"test R² {m['r2']:.3f} (x {m['r2_x']:.3f}, y {m['r2_y']:.3f}) | "
              f"MAE {m['mae_cm_s']:.2f} cm/s | {lat:.1f} µs/bin")
        if name == "Wiener":
            edge_warning("alpha", model.alpha, WIENER_ALPHAS)
            edge_warning("n_lags", model.n_lags, WIENER_LAGS)
        else:
            print(f"    diagnostics: {model.diagnostics()}")
            for st in ["vel", "pva"]:
                sub = {k: v for k, v in scores.items() if k[0] == st}
                k = max(sub, key=sub.get)
                print(f"    best val R² with state={st}: {sub[k]:.3f} "
                      f"(lag {k[1]}, q_scale {k[2]}, r_shrink {k[3]})")
        log_result({"experiment": "baselines", "session": session["session"], "decoder": name,
                    "condition": "clean", "seed": 0, "split": "test", "latency_us": round(lat, 2),
                    "params": json.dumps(params), **{k: round(v, 4) for k, v in m.items()}})

    if plot:
        plot_figure(session, y, test, results)
    return results


def plot_figure(session, y, test, results):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    FIGURES.mkdir(exist_ok=True)
    t = session["t"]
    tids = session["trial_ids"]
    test_trials = np.unique(tids[test])
    # pick the test trial with the largest peak speed, so the example shows a real reach
    peak = [np.linalg.norm(y[tids == k], axis=1).max() for k in test_trials]
    trial = test_trials[int(np.argmax(peak))]
    sel = tids == trial
    tt = t[sel] - t[sel][0]

    colors = {"Wiener": "#2a6fdb", "Kalman": "#d9822b"}
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.4), gridspec_kw={"width_ratios": [2, 2, 1.2]})
    for ax, k, lab in [(axes[0], 0, "x velocity"), (axes[1], 1, "y velocity")]:
        ax.plot(tt, y[sel, k], color="black", lw=2, label="true")
        for name, r in results.items():
            ax.plot(tt, r["pred"][sel, k], color=colors[name], lw=1.3, label=name)
        ax.set_title(lab, fontsize=10)
        ax.set_xlabel("time in trial (s)")
        ax.set_ylabel("cm/s")
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].legend(frameon=False, fontsize=8)

    names = list(results)
    vals = [results[n]["r2"] for n in names]
    axes[2].bar(names, vals, color=[colors[n] for n in names], width=0.6)
    for i, v in enumerate(vals):
        axes[2].text(i, v + 0.01, f"{v:.2f}", ha="center", fontsize=9)
    axes[2].set_ylim(0, 1)
    axes[2].set_ylabel("test R² (velocity)")
    axes[2].set_title("held-out trials", fontsize=10)
    axes[2].spines[["top", "right"]].set_visible(False)

    fig.suptitle(f"Experiment A: linear decoders, {session['session'].split('_')[1]}", fontsize=11)
    fig.tight_layout()
    out = FIGURES / "baselines_linear.png"
    fig.savefig(out, dpi=160)
    print(f"  figure saved to {out}")


if __name__ == "__main__":
    from data import get_session, list_sessions

    ap = argparse.ArgumentParser()
    ap.add_argument("--allow-dirty", action="store_true",
                    help="run on a dirty tree (quick checks only); rows carry -dirty")
    ap.add_argument("--session", type=int, default=0, help="index into list_sessions() (0 = day 0)")
    args = ap.parse_args()
    sessions = list_sessions()
    start_run([FIGURES / "baselines_linear.png"], allow_dirty=args.allow_dirty)
    run(get_session(sessions.path[args.session]))
