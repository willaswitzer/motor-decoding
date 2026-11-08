"""Experiment A, part 3: small causal transformer on day 0, same protocol as the GRU.

  1. Pick d_model on validation R² (seed 0); window fixed at 50 bins (1 s), 2 layers, 4 heads.
  2. Retrain the chosen size with 5 seeds; score each on test once; log every seed.
  3. Save the final Experiment A figure with all four decoders
     (figures/baselines_all.png). Earlier decoders are read back from results.csv.

Usage:  python experiments/baselines_transformer.py            # ~10-20 min on a laptop CPU
        python experiments/baselines_transformer.py --quick    # 1 seed, 2 sizes
"""
import argparse
import csv
import json
import time

import numpy as np

from common import FIGURES, QUICK_DIR, RESULTS, log_result, metrics, split_trials, start_run
from decoders import active_units, causal_gaussian_smooth
from decoders.transformer import TransformerDecoder

SMOOTH_SD_BINS = 2.5
MIN_RATE_HZ = 0.5
D_MODEL_GRID = [32, 64, 128]
SEEDS = [0, 1, 2, 3, 4]


def run(session, quick=False, plot=True):
    y = session["velocity"]
    train, val, test = split_trials(session["trial_ids"])
    keep = active_units(session["spikes"], train, session["bin_size"], MIN_RATE_HZ)
    X = causal_gaussian_smooth(session["spikes"][:, keep], SMOOTH_SD_BINS)
    print(f"{session['session']}: {keep.sum()}/{len(keep)} units | "
          f"bins train/val/test {train.sum()}/{val.sum()}/{test.sum()}")

    grid = D_MODEL_GRID[:2] if quick else D_MODEL_GRID
    seeds = SEEDS[:1] if quick else SEEDS

    fitted = {}
    for d in grid:
        t0 = time.time()
        m = TransformerDecoder(d_model=d, seed=0).fit(X, y, train, val)
        fitted[d] = m
        print(f"  d_model {d:4d}: val R² {m.val_r2:.3f}  ({m.epochs_run} epochs, "
              f"{time.time() - t0:.0f} s)")
    best_d = max(fitted, key=lambda d: fitted[d].val_r2)
    if best_d in (grid[0], grid[-1]):
        print(f"    note: best d_model = {best_d} is at the edge of the grid {grid}")

    rows = []
    for seed in seeds:
        m = fitted[best_d] if seed == 0 else TransformerDecoder(d_model=best_d, seed=seed).fit(
            X, y, train, val)
        pred = m.predict(X)
        r = metrics(y[test], pred[test])
        lat = m.step_latency_us(X)
        rows.append({"seed": seed, "val_r2": m.val_r2, "pred": pred, "latency_us": lat, **r})
        print(f"  seed {seed}: val R² {m.val_r2:.3f} | test R² {r['r2']:.3f} "
              f"(x {r['r2_x']:.3f}, y {r['r2_y']:.3f}) | MAE {r['mae_cm_s']:.2f} cm/s | "
              f"{lat:.0f} µs/bin")
        log_result({"experiment": "baselines", "session": session["session"], "decoder": "Transformer",
                    "condition": "clean", "seed": seed, "split": "test",
                    "latency_us": round(lat, 2), "params": json.dumps(m.params()),
                    **{k: round(v, 4) for k, v in r.items()}})

    r2 = np.array([r["r2"] for r in rows])
    sd = r2.std(ddof=1) if len(r2) > 1 else 0.0
    print(f"  Transformer (d_model {best_d}) test R² {r2.mean():.3f} ± {sd:.3f} over "
          f"{len(rows)} seed(s); latency {np.mean([r['latency_us'] for r in rows]):.0f} µs/bin")

    if plot:
        plot_figure(session, y, test, max(rows, key=lambda r: r["val_r2"]))
    return rows


def logged_results(session_name):
    """Clean test R² per decoder from results.csv: the latest row for the linear decoders,
    the latest 5 seeds for the deep ones."""
    out = {}
    if RESULTS.exists():
        with open(RESULTS) as f:
            for row in csv.DictReader(f):
                if (row["experiment"] == "baselines" and row["session"] == session_name
                        and row["condition"] == "clean"):
                    out.setdefault(row["decoder"], []).append(float(row["r2"]))
    return {k: (v[-1:] if k in ("Wiener", "Kalman") else v[-5:]) for k, v in out.items()}


def plot_figure(session, y, test, best):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    FIGURES.mkdir(exist_ok=True)
    res = logged_results(session["session"])
    t, tids = session["t"], session["trial_ids"]
    test_trials = np.unique(tids[test])
    peak = [np.linalg.norm(y[tids == k], axis=1).max() for k in test_trials]
    sel = tids == test_trials[int(np.argmax(peak))]
    tt = t[sel] - t[sel][0]

    colors = {"Kalman": "#d9822b", "Wiener": "#2a6fdb", "GRU": "#2f9e6e",
              "Transformer": "#8a4fbf"}
    fig, axes = plt.subplots(1, 3, figsize=(12.5, 3.4), gridspec_kw={"width_ratios": [2, 2, 1.7]})
    axes[1].sharey(axes[0])
    for ax, k, lab in [(axes[0], 0, "x velocity"), (axes[1], 1, "y velocity")]:
        ax.plot(tt, y[sel, k], color="black", lw=2, label="true")
        ax.plot(tt, best["pred"][sel, k], color=colors["Transformer"], lw=1.3, label="Transformer")
        ax.set_title(lab, fontsize=10)
        ax.set_xlabel("time in trial (s)")
        ax.set_ylabel("cm/s")
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].legend(frameon=False, fontsize=8)

    ax = axes[2]
    names = [n for n in ["Kalman", "Wiener", "GRU", "Transformer"] if n in res]
    for i, n in enumerate(names):
        v = res[n]
        ax.bar(i, np.mean(v), color=colors[n], width=0.6)
        if len(v) > 1:
            ax.scatter(i + np.linspace(-0.12, 0.12, len(v)), v, s=10, color="black", zorder=3)
        ax.text(i, max(v) + 0.025, f"{np.mean(v):.2f}", ha="center", fontsize=9)
    ax.set_xticks(range(len(names)), names, fontsize=8)
    ax.set_ylim(0, 1)
    ax.set_ylabel("test R² (velocity)")
    ax.set_title("held-out trials (dots = seeds)", fontsize=10)
    ax.spines[["top", "right"]].set_visible(False)

    fig.suptitle(f"Experiment A: decoders on {session['session'].split('_')[1]}", fontsize=11)
    fig.tight_layout()
    out = FIGURES / "baselines_all.png"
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
    start_run([FIGURES / "baselines_all.png"], allow_dirty=args.allow_dirty, quick=args.quick)
    run(get_session(list_sessions().path[args.session]), quick=args.quick)
