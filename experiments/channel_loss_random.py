"""Experiment D: robustness to random channel loss on day 0 (tests hypothesis 1).

H1 (pre-registered): deep decoders are more accurate on clean data but more fragile at 50%
random channel loss, unless they are trained with channel dropout.

Protocol
  - Decoders and settings are fixed at what Experiment A selected on validation (CONFIG).
    Two extra deep decoders are trained with channel dropout (per-chunk loss rate drawn
    from [0, TRAIN_DROPOUT]); everything else about them is identical.
  - Loss fractions LOSS_FRACS of the 100 units; N_DRAWS random unit subsets per fraction.
    The same subsets are used for every decoder and seed, so differences between decoders
    are not luck of the draw.
  - Two ways a lost channel can look at test time (no retraining in either):
      zeroed  : the channel reads zero spikes and the decoder isn't told (a silent failure)
      imputed : the dead channels are known and replaced with their training mean
                (the cheapest fix a deployed system could apply)
  - Scored on the test trials. Prediction starts WARMUP_BINS (10 s) before the first test
    bin so stateful decoders (Kalman, GRU) settle; that is far longer than their memory.
  - results.csv gets one row per decoder x seed x mode x fraction (R² averaged over the
    draws); every draw is also saved to results/channel_loss_random_draws.csv, which the figure is made from.

Trained deep models are cached in models/ so a rerun (e.g. --plot-only or after a crash)
doesn't retrain them.

Usage:  python experiments/channel_loss_random.py              # full run
        python experiments/channel_loss_random.py --quick      # 1 seed, 2 draws: smoke test
        python experiments/channel_loss_random.py --plot-only  # redraw from results/channel_loss_random_draws.csv
"""
import argparse
import csv
import json
import time

import numpy as np

from common import FIGURES, ROOT, log_result, metrics, split_trials
from decoders import KalmanDecoder, WienerDecoder, active_units, causal_gaussian_smooth

SMOOTH_SD_BINS = 2.5
MIN_RATE_HZ = 0.5
LOSS_FRACS = [0.1, 0.25, 0.5, 0.75, 0.9]
N_DRAWS = 10
MODES = ["zeroed", "imputed"]
WARMUP_BINS = 500
TRAIN_DROPOUT = 0.5
SEEDS = [0, 1, 2, 3, 4]
DRAW_SEED = 1234

# selected in Experiment A on validation (see results.csv, experiment A)
CONFIG = {
    "Wiener": {"n_lags": 40, "alpha": 1e5},
    "Kalman": {"state": "pva", "lag": 2, "q_scale": 0.1, "r_shrink": 0.5},
    "GRU": {"hidden": 256},
    "Transformer": {"d_model": 64, "max_epochs": 100},
}
DECODERS = ["Wiener", "Kalman", "GRU", "GRU+dropout", "Transformer", "Transformer+dropout"]
DRAWS_CSV = ROOT / "results" / "channel_loss_random_draws.csv"
MODELS = ROOT / "models"


def get_model(label, seed, X, y, train, val, session):
    base = label.split("+")[0]
    if base == "Wiener":
        return WienerDecoder(**CONFIG["Wiener"]).fit(X, y, train)
    if base == "Kalman":
        return KalmanDecoder(**CONFIG["Kalman"]).fit(X, y, train, position=session["position"],
                                                    bin_size=session["bin_size"])
    import torch
    from decoders.rnn import GRUDecoder
    from decoders.transformer import TransformerDecoder

    drop = TRAIN_DROPOUT if label.endswith("+dropout") else 0.0
    path = MODELS / session["session"].split("_")[1] / f"{label}_seed{seed}.pt"
    if path.exists():
        return torch.load(path, weights_only=False)
    cls = GRUDecoder if base == "GRU" else TransformerDecoder
    t0 = time.time()
    m = cls(**CONFIG[base], unit_dropout=drop, seed=seed).fit(X, y, train, val)
    print(f"    trained {label} seed {seed}: val R² {m.val_r2:.3f} ({time.time() - t0:.0f} s)")
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(m, path)
    return m


def run(session, quick=False):
    y = session["velocity"]
    train, val, test = split_trials(session["trial_ids"])
    keep = active_units(session["spikes"], train, session["bin_size"], MIN_RATE_HZ)
    X = causal_gaussian_smooth(session["spikes"][:, keep], SMOOTH_SD_BINS)
    N = X.shape[1]
    print(f"{session['session']}: {N} units | test bins {test.sum()}")

    seeds = SEEDS[:1] if quick else SEEDS
    n_draws = 2 if quick else N_DRAWS
    rng = np.random.default_rng(DRAW_SEED)
    draws = {p: [rng.choice(N, size=int(round(p * N)), replace=False) for _ in range(n_draws)]
             for p in LOSS_FRACS}

    s0 = max(0, np.flatnonzero(test)[0] - WARMUP_BINS)
    Xs, ys, ts = X[s0:], y[s0:], test[s0:]
    x_mean = X[train].mean(0)

    rows = []
    for label in DECODERS:
        t_label = time.time()
        for seed in (seeds if label not in ("Wiener", "Kalman") else [0]):
            m = get_model(label, seed, X, y, train, val, session)
            for mode in MODES:
                for p in [0.0] + LOSS_FRACS:
                    if p == 0.0 and mode == "imputed":
                        continue
                    r2s = []
                    for d in (draws[p] if p > 0 else [np.array([], int)]):
                        Xd = Xs.copy()
                        Xd[:, d] = 0.0 if mode == "zeroed" else x_mean[d]
                        r2s.append(metrics(ys[ts], m.predict(Xd, rows=ts))["r2"])
                    modes_out = MODES if p == 0.0 else [mode]   # clean counts for both modes
                    for mo in modes_out:
                        for k, r in enumerate(r2s):
                            rows.append({"decoder": label, "seed": seed, "mode": mo,
                                         "loss_frac": p, "draw": k, "r2": r})
                        log_result({"experiment": "channel_loss_random", "session": session["session"],
                                    "decoder": label, "condition": f"{mo}_loss{p:.2f}",
                                    "seed": seed, "split": "test", "r2": round(float(np.mean(r2s)), 4),
                                    "params": json.dumps({"n_draws": len(r2s),
                                                          "r2_sd_over_draws": round(float(np.std(r2s)), 4),
                                                          "train_dropout": TRAIN_DROPOUT if "+dropout" in label else 0.0})})
        print(f"  {label:20s} done ({time.time() - t_label:.0f} s)")

    with open(DRAWS_CSV, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    summarize(rows)
    plot_figure(rows, session["session"])
    return rows


def _table(rows):
    """{(decoder, mode, p): array of R² over seeds x draws}"""
    out = {}
    for r in rows:
        out.setdefault((r["decoder"], r["mode"], float(r["loss_frac"])), []).append(float(r["r2"]))
    return {k: np.array(v) for k, v in out.items()}


def summarize(rows):
    T = _table(rows)
    print("\n  test R² (mean over seeds x draws); 'kept' = R² at 50% loss / clean R²")
    print(f"  {'decoder':20s} {'clean':>6s} | {'zeroed 50%':>10s} {'kept':>5s} | "
          f"{'imputed 50%':>11s} {'kept':>5s}")
    for dec in DECODERS:
        if (dec, "zeroed", 0.0) not in T:
            continue
        c = T[(dec, "zeroed", 0.0)].mean()
        z = T[(dec, "zeroed", 0.5)].mean()
        i = T[(dec, "imputed", 0.5)].mean()
        print(f"  {dec:20s} {c:6.3f} | {z:10.3f} {z / c:5.0%} | {i:11.3f} {i / c:5.0%}")


def plot_figure(rows, session_name):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    FIGURES.mkdir(exist_ok=True)
    T = _table(rows)
    style = {"Wiener": ("#2a6fdb", "-"), "Kalman": ("#d9822b", "-"),
             "GRU": ("#2f9e6e", "-"), "GRU+dropout": ("#2f9e6e", "--"),
             "Transformer": ("#8a4fbf", "-"), "Transformer+dropout": ("#8a4fbf", "--")}
    ps = [0.0] + LOSS_FRACS
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
    lo = 0.0
    for ax, mode in zip(axes, MODES):
        for dec in DECODERS:
            if (dec, mode, 0.0) not in T:
                continue
            mean = np.array([T[(dec, mode, p)].mean() for p in ps])
            q1 = np.array([np.percentile(T[(dec, mode, p)], 10) for p in ps])
            q9 = np.array([np.percentile(T[(dec, mode, p)], 90) for p in ps])
            c, ls = style[dec]
            ax.plot(np.array(ps) * 100, mean, color=c, ls=ls, lw=1.6, marker="o", ms=3, label=dec)
            ax.fill_between(np.array(ps) * 100, q1, q9, color=c, alpha=0.12, lw=0)
            lo = min(lo, mean.min())
        ax.axhline(0, color="grey", lw=0.6)
        ax.set_title({"zeroed": "dead channels read zero (decoder not told)",
                      "imputed": "dead channels known, filled with training mean"}[mode],
                     fontsize=10)
        ax.set_xlabel("units lost (%)")
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("test R² (velocity)")
    axes[0].set_ylim(max(lo - 0.05, -1.0), 0.9)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, frameon=False, fontsize=8, loc="lower center", ncol=len(l))
    fig.suptitle(f"Experiment D: random channel loss, {session_name.split('_')[1]} "
                 f"(bands: 10th-90th percentile over seeds x draws)", fontsize=11)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    out = FIGURES / "channel_loss_random.png"
    fig.savefig(out, dpi=160)
    print(f"  figure saved to {out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--session", type=int, default=0)
    ap.add_argument("--quick", action="store_true", help="1 seed, 2 draws: check it runs")
    ap.add_argument("--plot-only", action="store_true", help="redraw from results/channel_loss_random_draws.csv")
    args = ap.parse_args()
    if args.plot_only:
        with open(DRAWS_CSV) as f:
            rows = list(csv.DictReader(f))
        summarize(rows)
        from data import get_session, list_sessions
        plot_figure(rows, get_session(list_sessions().path[args.session])["session"])
    else:
        from data import get_session, list_sessions
        run(get_session(list_sessions().path[args.session]), quick=args.quick)
