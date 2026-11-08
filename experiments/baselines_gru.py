"""Experiment A, part 2: GRU decoder on day 0, same protocol as the linear baselines.

  1. Pick the GRU size on validation R² (seed 0): hidden units in HIDDEN_GRID.
  2. Retrain the chosen size with 5 seeds; score each seed on test once.
  3. Log every seed to results.csv; print mean ± SD; save a figure comparing all decoders
     (Wiener and Kalman test R² are read back from results.csv).

Inputs are the same features the linear decoders see: units >= 0.5 Hz, causal 50 ms
half-Gaussian smoothing, 20 ms bins.

Usage:  python experiments/baselines_gru.py              # day 0, ~5-15 min on a laptop CPU
        python experiments/baselines_gru.py --quick      # 1 seed, small grid: a smoke test
"""
import argparse
import csv
import json
import time

import numpy as np

from common import FIGURES, QUICK_DIR, RESULTS, log_result, metrics, split_trials, start_run
from decoders import active_units, causal_gaussian_smooth
from decoders.rnn import GRUDecoder

SMOOTH_SD_BINS = 2.5
MIN_RATE_HZ = 0.5
HIDDEN_GRID = [128, 256, 512]
SEEDS = [0, 1, 2, 3, 4]


def run(session, quick=False, plot=True):
    y = session["velocity"]
    train, val, test = split_trials(session["trial_ids"])
    keep = active_units(session["spikes"], train, session["bin_size"], MIN_RATE_HZ)
    X = causal_gaussian_smooth(session["spikes"][:, keep], SMOOTH_SD_BINS)
    print(f"{session['session']}: {keep.sum()}/{len(keep)} units | "
          f"bins train/val/test {train.sum()}/{val.sum()}/{test.sum()}")

    grid = HIDDEN_GRID[:2] if quick else HIDDEN_GRID
    seeds = SEEDS[:1] if quick else SEEDS

    # 1. size selection on validation, seed 0
    fitted = {}
    for h in grid:
        t0 = time.time()
        m = GRUDecoder(hidden=h, seed=0).fit(X, y, train, val)
        fitted[h] = m
        print(f"  hidden {h:4d}: val R² {m.val_r2:.3f}  ({m.epochs_run} epochs, "
              f"{time.time() - t0:.0f} s)")
    best_h = max(fitted, key=lambda h: fitted[h].val_r2)
    if best_h in (grid[0], grid[-1]):
        print(f"    note: best hidden = {best_h} is at the edge of the grid {grid}")

    # 2. seeds at the chosen size (seed 0 is reused from the grid)
    rows = []
    for seed in seeds:
        m = fitted[best_h] if seed == 0 else GRUDecoder(hidden=best_h, seed=seed).fit(X, y, train, val)
        pred = m.predict(X)
        r = metrics(y[test], pred[test])
        lat = m.step_latency_us(X)
        rows.append({"seed": seed, "val_r2": m.val_r2, "pred": pred, "latency_us": lat, **r})
        print(f"  seed {seed}: val R² {m.val_r2:.3f} | test R² {r['r2']:.3f} "
              f"(x {r['r2_x']:.3f}, y {r['r2_y']:.3f}) | MAE {r['mae_cm_s']:.2f} cm/s | "
              f"{lat:.0f} µs/bin")
        log_result({"experiment": "baselines", "session": session["session"], "decoder": "GRU",
                    "condition": "clean", "seed": seed, "split": "test",
                    "latency_us": round(lat, 2), "params": json.dumps(m.params()),
                    **{k: round(v, 4) for k, v in r.items()}})

    test_r2 = np.array([r["r2"] for r in rows])
    print(f"  GRU (hidden {best_h}) test R² {test_r2.mean():.3f} ± {test_r2.std(ddof=1) if len(rows) > 1 else 0:.3f} "
          f"over {len(rows)} seed(s); latency {np.mean([r['latency_us'] for r in rows]):.0f} µs/bin")

    if plot:
        plot_figure(session, y, test, rows)
    return rows


def linear_results(session_name):
    """Most recent clean test R² for Wiener and Kalman on this session, from results.csv."""
    out = {}
    if RESULTS.exists():
        with open(RESULTS) as f:
            for row in csv.DictReader(f):
                if (row["experiment"] == "baselines" and row["session"] == session_name
                        and row["condition"] == "clean" and row["decoder"] in ("Wiener", "Kalman")):
                    out[row["decoder"]] = float(row["r2"])
    return out


def plot_figure(session, y, test, rows):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    FIGURES.mkdir(exist_ok=True)
    lin = linear_results(session["session"])
    t, tids = session["t"], session["trial_ids"]
    test_trials = np.unique(tids[test])
    peak = [np.linalg.norm(y[tids == k], axis=1).max() for k in test_trials]
    sel = tids == test_trials[int(np.argmax(peak))]
    tt = t[sel] - t[sel][0]
    best = max(rows, key=lambda r: r["val_r2"])     # chosen on validation, not test

    colors = {"Wiener": "#2a6fdb", "Kalman": "#d9822b", "GRU": "#2f9e6e"}
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.4), gridspec_kw={"width_ratios": [2, 2, 1.4]})
    axes[1].sharey(axes[0])        # same scale for x and y, so a still axis looks still
    for ax, k, lab in [(axes[0], 0, "x velocity"), (axes[1], 1, "y velocity")]:
        ax.plot(tt, y[sel, k], color="black", lw=2, label="true")
        ax.plot(tt, best["pred"][sel, k], color=colors["GRU"], lw=1.3, label="GRU")
        ax.set_title(lab, fontsize=10)
        ax.set_xlabel("time in trial (s)")
        ax.set_ylabel("cm/s")
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].legend(frameon=False, fontsize=8)

    names = [n for n in ["Kalman", "Wiener"] if n in lin] + ["GRU"]
    r2s = [r["r2"] for r in rows]
    vals = [lin[n] for n in names[:-1]] + [float(np.mean(r2s))]
    ax = axes[2]
    ax.bar(names, vals, color=[colors[n] for n in names], width=0.6)
    ax.scatter(np.full(len(r2s), len(names) - 1) + np.linspace(-0.12, 0.12, len(r2s)), r2s,
               s=12, color="black", zorder=3, label="seeds")
    for i, v in enumerate(vals):
        ax.text(i, v + 0.02, f"{v:.2f}", ha="center", fontsize=9)
    ax.set_ylim(0, 1)
    ax.set_ylabel("test R² (velocity)")
    ax.set_title("held-out trials", fontsize=10)
    ax.spines[["top", "right"]].set_visible(False)

    fig.suptitle(f"Experiment A: decoders on {session['session'].split('_')[1]}", fontsize=11)
    fig.tight_layout()
    out = FIGURES / "baselines_gru.png"
    fig.savefig(out, dpi=160)
    print(f"  figure saved to {out}")


if __name__ == "__main__":
    from data import get_session, list_sessions

    ap = argparse.ArgumentParser()
    ap.add_argument("--allow-dirty", action="store_true",
                    help="run on a dirty tree (quick checks only); rows carry -dirty")
    ap.add_argument("--session", type=int, default=0)
    ap.add_argument("--quick", action="store_true", help="1 seed, 2 sizes: check it runs")
    args = ap.parse_args()
    # A smoke test writes nothing into results.csv, results/ or figures/.
    if args.quick:
        FIGURES = QUICK_DIR
    start_run([FIGURES / "baselines_gru.png"], allow_dirty=args.allow_dirty, quick=args.quick)
    run(get_session(list_sessions().path[args.session]), quick=args.quick)
