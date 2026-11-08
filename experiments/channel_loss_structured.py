"""Experiment D, part 2: structured channel loss on day 0 (tests hypothesis 2).

H2 (pre-registered): losing a connector bank or a whole array hurts more than random loss
of the same number of units, because it removes a correlated chunk of the population.

Protocol
  - Same decoders, trained models (cached in models/ by part 1), features, test trials and
    two failure modes (zeroed / imputed) as part 1.
  - Structured conditions: each connector bank (array x bank, 6 groups) and each whole
    array (M1, PMd), all of its units silenced at test time.
  - Two matched controls per bank, N_DRAWS draws each (shared across decoders and seeds):
      random     : the same NUMBER of units silenced anywhere in the population
      same array : the same number silenced at random within the bank's own array
    The first mixes two things: a bank's spatial structure, and which array it sits on
    (M1 units carry far more velocity information than PMd units, H3). The second holds
    the array fixed, so it isolates bank structure: it is the fair test of H2.
  - Effect = R²(control) - R²(structured). Positive = structured loss hurts more.
    Whole-array loss (vs random anywhere) bears on H3: losing M1 should hurt far more
    than its size suggests.
  - results.csv: one row per decoder x seed x mode x condition (structured, and the mean of
    its matched random draws); every evaluation also goes to results/channel_loss_structured_draws.csv.

Usage:  python experiments/channel_loss_structured.py              # full run (~45 min)
        python experiments/channel_loss_structured.py --quick      # 1 seed, 2 draws
        python experiments/channel_loss_structured.py --plot-only  # redraw from results/channel_loss_structured_draws.csv
"""
import argparse
import csv
import json
import time

import numpy as np

from common import FIGURES, ROOT, log_result, metrics, split_trials
from decoders import active_units, causal_gaussian_smooth
from channel_loss_random import (DECODERS, MIN_RATE_HZ, MODES, SEEDS, SMOOTH_SD_BINS,
                                TRAIN_DROPOUT, WARMUP_BINS, get_model)

N_DRAWS = 10
DRAW_SEED = 4321
DRAWS_CSV = ROOT / "results" / "channel_loss_structured_draws.csv"


def conditions(unit_array, unit_bank):
    """{name: unit indices} for each bank (array-bank) and each whole array."""
    out = {}
    for arr in ["M1", "PMd"]:
        for bank in sorted(set(unit_bank[unit_array == arr])):
            out[f"bank {arr}-{bank}"] = np.flatnonzero((unit_array == arr) & (unit_bank == bank))
    for arr in ["M1", "PMd"]:
        out[f"array {arr}"] = np.flatnonzero(unit_array == arr)
    return {k: v for k, v in out.items() if len(v) > 0}


def run(session, quick=False):
    y = session["velocity"]
    train, val, test = split_trials(session["trial_ids"])
    keep = active_units(session["spikes"], train, session["bin_size"], MIN_RATE_HZ)
    X = causal_gaussian_smooth(session["spikes"][:, keep], SMOOTH_SD_BINS)
    N = X.shape[1]
    conds = conditions(np.asarray(session["unit_array"])[keep], np.asarray(session["unit_bank"])[keep])
    print(f"{session['session']}: {N} units | conditions: "
          + ", ".join(f"{k} ({len(v)})" for k, v in conds.items()))

    seeds = SEEDS[:1] if quick else SEEDS
    n_draws = 2 if quick else N_DRAWS
    rng = np.random.default_rng(DRAW_SEED)
    arr_of = np.asarray(session["unit_array"])[keep]
    matched = {k: [rng.choice(N, size=len(v), replace=False) for _ in range(n_draws)]
               for k, v in conds.items()}
    same_array = {}
    for k, v in conds.items():
        if k.startswith("bank"):
            pool = np.flatnonzero(arr_of == arr_of[v[0]])
            same_array[k] = [rng.choice(pool, size=len(v), replace=False) for _ in range(n_draws)]

    s0 = max(0, np.flatnonzero(test)[0] - WARMUP_BINS)
    Xs, ys, ts = X[s0:], y[s0:], test[s0:]
    x_mean = X[train].mean(0)

    def score(m, units, mode):
        Xd = Xs.copy()
        Xd[:, units] = 0.0 if mode == "zeroed" else x_mean[units]
        return metrics(ys[ts], m.predict(Xd, rows=ts))["r2"]

    rows = []
    for label in DECODERS:
        t0 = time.time()
        for seed in (seeds if label not in ("Wiener", "Kalman") else [0]):
            m = get_model(label, seed, X, y, train, val, session)
            for mode in MODES:
                for name, units in conds.items():
                    r_struct = score(m, units, mode)
                    r_rand = [score(m, d, mode) for d in matched[name]]
                    r_same = [score(m, d, mode) for d in same_array.get(name, [])]
                    rows.append({"decoder": label, "seed": seed, "mode": mode, "condition": name,
                                 "n_units": len(units), "kind": "structured", "draw": 0,
                                 "r2": r_struct})
                    rows += [{"decoder": label, "seed": seed, "mode": mode, "condition": name,
                              "n_units": len(units), "kind": "random", "draw": k, "r2": r}
                             for k, r in enumerate(r_rand)]
                    rows += [{"decoder": label, "seed": seed, "mode": mode, "condition": name,
                              "n_units": len(units), "kind": "same_array", "draw": k, "r2": r}
                             for k, r in enumerate(r_same)]
                    common = {"experiment": "channel_loss_structured", "session": session["session"], "decoder": label,
                              "seed": seed, "split": "test"}
                    extra = {"n_units": len(units),
                             "train_dropout": TRAIN_DROPOUT if "+dropout" in label else 0.0}
                    log_result({**common, "condition": f"{mode}_{name.replace(' ', '_')}",
                                "r2": round(r_struct, 4), "params": json.dumps(extra)})
                    log_result({**common, "condition": f"{mode}_{name.replace(' ', '_')}_matched_random",
                                "r2": round(float(np.mean(r_rand)), 4),
                                "params": json.dumps({**extra, "n_draws": len(r_rand),
                                                      "r2_sd_over_draws": round(float(np.std(r_rand)), 4)})})
                    if r_same:
                        log_result({**common, "condition": f"{mode}_{name.replace(' ', '_')}_matched_same_array",
                                    "r2": round(float(np.mean(r_same)), 4),
                                    "params": json.dumps({**extra, "n_draws": len(r_same),
                                                          "r2_sd_over_draws": round(float(np.std(r_same)), 4)})})
        print(f"  {label:20s} done ({time.time() - t0:.0f} s)")

    with open(DRAWS_CSV, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    summarize(rows)
    plot_figure(rows, session["session"])
    return rows


def _pairs(rows, control="random"):
    """{(decoder, mode, condition): (n_units, structured R² mean, control R² mean)},
    averaged over seeds (and draws for the control). Conditions without that control
    (whole arrays have no same-array control) are left out."""
    acc = {}
    for r in rows:
        k = (r["decoder"], r["mode"], r["condition"])
        a = acc.setdefault(k, {"n": int(r["n_units"]), "structured": [], "random": [],
                               "same_array": []})
        a[r["kind"]].append(float(r["r2"]))
    return {k: (v["n"], float(np.mean(v["structured"])), float(np.mean(v[control])))
            for k, v in acc.items() if v[control]}


def summarize(rows):
    for control, label in [("random", "random units anywhere"),
                           ("same_array", "random units in the same array (fair H2 test)")]:
        _summarize(rows, control, label)


def _summarize(rows, control, label):
    P = _pairs(rows, control)
    conds = sorted({k[2] for k in P}, key=lambda c: (c.startswith("array"), c))
    for mode in MODES:
        print(f"\n  {mode}, control = {label}")
        print(f"  effect = R²(control) - R²(structured); positive = structured loss hurts more")
        print(f"  {'decoder':20s} " + " ".join(f"{c.split()[1]:>7s}" for c in conds)
              + " | banks worse")
        print(f"  {'(units lost)':20s} " + " ".join(f"{P[(DECODERS[0], mode, c)][0]:7d}" for c in conds))
        for dec in DECODERS:
            if (dec, mode, conds[0]) not in P:
                continue
            eff = [P[(dec, mode, c)][2] - P[(dec, mode, c)][1] for c in conds]
            banks = [e for c, e in zip(conds, eff) if c.startswith("bank")]
            print(f"  {dec:20s} " + " ".join(f"{e:+7.3f}" for e in eff)
                  + f" | {sum(e > 0 for e in banks)}/{len(banks)}")


def plot_figure(rows, session_name):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    FIGURES.mkdir(exist_ok=True)
    color = {"Wiener": "#2a6fdb", "Kalman": "#d9822b", "GRU": "#2f9e6e",
             "GRU+dropout": "#2f9e6e", "Transformer": "#8a4fbf", "Transformer+dropout": "#8a4fbf"}
    fig, axes = plt.subplots(2, 2, figsize=(10, 9), sharex=True, sharey=True)
    PP = {c: _pairs(rows, c) for c in ["random", "same_array"]}
    vals = [v for P in PP.values() for (n, s, r) in P.values() for v in (s, r)]
    lo, hi = min(vals) - 0.05, max(vals) + 0.05
    for (ax, (control, mode)) in zip(axes.ravel(), [(c, m) for c in PP for m in MODES]):
        P = PP[control]
        ax.plot([lo, hi], [lo, hi], color="grey", lw=0.8, zorder=0)
        for (dec, mo, cond), (n, s, r) in P.items():
            if mo != mode:
                continue
            filled = "+dropout" not in dec
            ax.scatter(r, s, s=46 if cond.startswith("array") else 24,
                       marker="s" if cond.startswith("array") else "o",
                       facecolor=color[dec] if filled else "white", edgecolor=color[dec], lw=1.2)
            if cond.startswith("array") and dec == "GRU":
                ax.annotate(cond.split()[1], (r, s), textcoords="offset points", xytext=(6, -4),
                            fontsize=8)
        ax.set_title({"zeroed": "read zero (decoder not told)",
                      "imputed": "known, filled with training mean"}[mode]
                     + ("" if control == "random" else ", same-array control"), fontsize=10)
        ax.set_xlabel("R² with the same number of units lost at random"
                      + ("" if control == "random" else " in the same array"))
        ax.text(0.97, 0.04, "below the line:\nstructured loss hurts more", transform=ax.transAxes,
                ha="right", va="bottom", fontsize=8, color="grey")
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_xlim(lo, hi)
        ax.set_ylim(lo, hi)
    for a in axes[:, 0]:
        a.set_ylabel("R² with a bank or array lost")
    from matplotlib.lines import Line2D
    handles = [Line2D([], [], marker="o", ls="", markerfacecolor=c if "+" not in d else "white",
                      markeredgecolor=c, label=d) for d, c in color.items()]
    handles += [Line2D([], [], marker="o", ls="", color="grey", label="one bank"),
                Line2D([], [], marker="s", ls="", color="grey", label="whole array")]
    fig.legend(handles=handles, frameon=False, fontsize=8, loc="lower center", ncol=8)
    fig.suptitle(f"Structured versus random channel loss, {session_name.split('_')[1]}",
                 fontsize=11)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    out = FIGURES / "channel_loss_structured.png"
    fig.savefig(out, dpi=160)
    print(f"  figure saved to {out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--session", type=int, default=0)
    ap.add_argument("--quick", action="store_true", help="1 seed, 2 draws: check it runs")
    ap.add_argument("--plot-only", action="store_true", help="redraw from results/channel_loss_structured_draws.csv")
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
