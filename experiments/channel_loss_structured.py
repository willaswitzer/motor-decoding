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

from common import FIGURES, QUICK_DIR, ROOT, log_result, metrics, quick_path, split_trials, start_run, verdict_prefix
from decoders import active_units, causal_gaussian_smooth
from channel_loss_random import (DECODERS, MIN_RATE_HZ, MODES, SMOOTH_SD_BINS,
                                TRAIN_DROPOUT, WARMUP_BINS, get_model)

N_DRAWS = 10
# Seed 0 chose the deep decoders' sizes on validation, so it is never reported (frozen rule
# 9; decision log 2026-11-07). Wiener and Kalman are deterministic and get one fit.
REPORTED_SEEDS = [1, 2, 3, 4, 5]
DRAW_SEED = 4321
DRAWS_CSV = ROOT / "results" / "channel_loss_structured_draws.csv"

# H2 decision rule (decision log, 2026-11-07): in zeroed mode against the same-array
# control, H2 is supported if at least MIN_POSITIVE_BANKS of the 6 banks are positive for
# at least MIN_SUPPORTING_DECODERS of the 6 decoders. A bank is positive only if its
# effect exceeds SE_MULTIPLIER standard errors.
H2_MODE = "zeroed"
H2_CONTROL = "same_array"
SE_MULTIPLIER = 2.0
MIN_POSITIVE_BANKS = 5
MIN_SUPPORTING_DECODERS = 4
H2_CSV = ROOT / "results" / "channel_loss_structured_h2.csv"


def conditions(unit_array, unit_bank):
    """{name: unit indices} for each bank (array-bank) and each whole array."""
    out = {}
    for arr in ["M1", "PMd"]:
        for bank in sorted(set(unit_bank[unit_array == arr])):
            out[f"bank {arr}-{bank}"] = np.flatnonzero((unit_array == arr) & (unit_bank == bank))
    for arr in ["M1", "PMd"]:
        out[f"array {arr}"] = np.flatnonzero(unit_array == arr)
    nonempty = {}
    for k, v in out.items():
        if len(v) > 0:
            nonempty[k] = v
    return nonempty


def run(session, quick=False):
    y = session["velocity"]
    train, val, test = split_trials(session["trial_ids"])
    keep = active_units(session["spikes"], train, session["bin_size"], MIN_RATE_HZ)
    X = causal_gaussian_smooth(session["spikes"][:, keep], SMOOTH_SD_BINS)
    N = X.shape[1]
    conds = conditions(np.asarray(session["unit_array"])[keep], np.asarray(session["unit_bank"])[keep])
    described = []
    for k, v in conds.items():
        described.append(f"{k} ({len(v)})")
    print(f"{session['session']}: {N} units | conditions: " + ", ".join(described))

    seeds = REPORTED_SEEDS
    n_draws = N_DRAWS
    if quick:
        seeds = REPORTED_SEEDS[:1]
        n_draws = 2
    rng = np.random.default_rng(DRAW_SEED)
    arr_of = np.asarray(session["unit_array"])[keep]
    # Draw order matters (one RNG): every condition's random draws first, then the same-array draws.
    matched = {}
    for k, v in conds.items():
        matched[k] = []
        for _ in range(n_draws):
            matched[k].append(rng.choice(N, size=len(v), replace=False))
    same_array = {}
    for k, v in conds.items():
        if k.startswith("bank"):
            pool = np.flatnonzero(arr_of == arr_of[v[0]])
            same_array[k] = []
            for _ in range(n_draws):
                same_array[k].append(rng.choice(pool, size=len(v), replace=False))

    s0 = max(0, np.flatnonzero(test)[0] - WARMUP_BINS)
    Xs, ys, ts = X[s0:], y[s0:], test[s0:]
    x_mean = X[train].mean(0)

    def score(m, units, mode):
        Xd = Xs.copy()
        if mode == "zeroed":
            Xd[:, units] = 0.0
        else:
            Xd[:, units] = x_mean[units]
        return metrics(ys[ts], m.predict(Xd, rows=ts))["r2"]

    rows = []
    for label in DECODERS:
        t0 = time.time()
        model_seeds = seeds
        if label in ("Wiener", "Kalman"):
            model_seeds = [0]                 # deterministic decoders: one fit
        for seed in model_seeds:
            m = get_model(label, seed, X, y, train, val, session, keep)
            for mode in MODES:
                for name, units in conds.items():
                    r_struct = score(m, units, mode)
                    r_rand = []
                    for d in matched[name]:
                        r_rand.append(score(m, d, mode))
                    r_same = []
                    for d in same_array.get(name, []):
                        r_same.append(score(m, d, mode))
                    rows.append({"decoder": label, "seed": seed, "mode": mode, "condition": name,
                                 "n_units": len(units), "kind": "structured", "draw": 0,
                                 "r2": r_struct})
                    for k, r in enumerate(r_rand):
                        rows.append({"decoder": label, "seed": seed, "mode": mode, "condition": name,
                                     "n_units": len(units), "kind": "random", "draw": k, "r2": r})
                    for k, r in enumerate(r_same):
                        rows.append({"decoder": label, "seed": seed, "mode": mode, "condition": name,
                                     "n_units": len(units), "kind": "same_array", "draw": k, "r2": r})
                    common = {"experiment": "channel_loss_structured", "session": session["session"], "decoder": label,
                              "seed": seed, "split": "test"}
                    train_dropout = 0.0
                    if "+dropout" in label:
                        train_dropout = TRAIN_DROPOUT
                    extra = {"n_units": len(units), "train_dropout": train_dropout}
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
    out = {}
    for k, v in acc.items():
        if v[control]:
            out[k] = (v["n"], float(np.mean(v["structured"])), float(np.mean(v[control])))
    return out


def summarize(rows):
    for control, label in [("random", "random units anywhere"),
                           ("same_array", "random units in the same array (fair H2 test)")]:
        _summarize(rows, control, label)

    # Bank effects with their noise thresholds against the same-array control, both
    # modes; then the H2 verdict, which reads its mode and control from the H2 constants.
    all_effects = []
    for mode in MODES:
        effects = bank_effects(rows, mode, H2_CONTROL)
        print_bank_effects(effects, mode, "random units in the same array")
        all_effects += effects
    print_h2_verdict(rows)
    save_bank_effects(all_effects, H2_CSV)


def save_bank_effects(effects, path):
    """Write bank_effects output (one row per mode x decoder x bank) to a CSV."""
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(effects[0]))
        writer.writeheader()
        writer.writerows(effects)
    print(f"  bank effects saved to {path}")


def bank_effects(draw_rows, mode, control):
    """
    Effect of losing each connector bank, with its noise threshold, for every decoder.
    draw_rows: per-draw rows as in results/channel_loss_structured_draws.csv (keys
        decoder, seed, mode, condition, kind, draw, r2; values may be strings).
    mode: "zeroed" or "imputed". control: "same_array" (the H2 test) or "random".
    Returns one dict per decoder x bank: mode, control, decoder, bank, n_seeds, n_draws, effect, se,
    threshold, positive.

    For seed s, e_s = (mean over draws of R² with the control units lost) - R² with the
    bank lost; positive means losing the bank hurts more. effect = mean of e_s over seeds.
    SE = sqrt(var_draws / n_draws + var_seeds(e_s) / n_seeds), where var_draws is the
    sample variance of the control R² over draws, averaged over seeds. The same draws
    are used for every seed and decoder, so averaging over seeds does not shrink the
    draw term; var_seeds is 0 for one-seed decoders (Wiener, Kalman).
    """
    # Collect R² per (decoder, bank, seed): one structured value and the control draws.
    structured_r2 = {}
    control_r2 = {}
    for row in draw_rows:
        if row["mode"] != mode or not row["condition"].startswith("bank"):
            continue
        key = (row["decoder"], row["condition"], int(row["seed"]))
        if row["kind"] == "structured":
            structured_r2[key] = float(row["r2"])
        elif row["kind"] == control:
            control_r2.setdefault(key, []).append(float(row["r2"]))

    # Group the seeds of each (decoder, bank) pair.
    seeds_of_pair = {}
    for decoder, bank, seed in control_r2:
        seeds_of_pair.setdefault((decoder, bank), []).append(seed)

    effects = []
    for decoder in DECODERS:
        banks = []
        for pair_decoder, bank in seeds_of_pair:
            if pair_decoder == decoder:
                banks.append(bank)
        for bank in sorted(banks):
            seeds = sorted(seeds_of_pair[(decoder, bank)])

            # Per-seed effects, and the per-seed sample variance of the control draws.
            seed_effects = []
            draw_variances = []
            for seed in seeds:
                draws = np.array(control_r2[(decoder, bank, seed)])
                seed_effects.append(draws.mean() - structured_r2[(decoder, bank, seed)])
                draw_variances.append(draws.var(ddof=1))
            n_seeds = len(seeds)
            n_draws = len(control_r2[(decoder, bank, seeds[0])])
            var_draws = float(np.mean(draw_variances))
            if n_seeds > 1:
                var_seeds = float(np.var(seed_effects, ddof=1))
            else:
                var_seeds = 0.0

            effect = float(np.mean(seed_effects))
            se = float(np.sqrt(var_draws / n_draws + var_seeds / n_seeds))
            threshold = SE_MULTIPLIER * se
            effects.append({"mode": mode, "control": control, "decoder": decoder,
                            "bank": bank.split()[1], "n_seeds": n_seeds,
                            "n_draws": n_draws, "effect": round(effect, 4),
                            "se": round(se, 4), "threshold": round(threshold, 4),
                            "positive": effect > threshold})
    return effects


def print_bank_effects(effects, mode, control_label):
    """Table of bank effects: one row per decoder, each cell 'effect (threshold)', with
    '*' marking a positive bank, and the count of positive banks."""
    banks = []
    for effect in effects:
        if effect["bank"] not in banks:
            banks.append(effect["bank"])
    print(f"\n  {mode}, control = {control_label}")
    print(f"  cell = effect (2 SE threshold); * = effect > threshold, i.e. losing the bank "
          f"hurts more than the control")
    header = f"  {'decoder':20s}"
    for bank in banks:
        header += f" {bank:>16s}"
    print(header + " | positive banks")
    for decoder in DECODERS:
        line = f"  {decoder:20s}"
        n_positive = 0
        n_banks = 0
        for effect in effects:
            if effect["decoder"] != decoder:
                continue
            mark = " "
            if effect["positive"]:
                mark = "*"
                n_positive += 1
            n_banks += 1
            line += f" {effect['effect']:+7.3f} ({effect['threshold']:.3f}){mark}"
        if n_banks > 0:
            print(line + f" | {n_positive}/{n_banks}")


def count_supporting_decoders(effects):
    """
    Number of decoders with at least MIN_POSITIVE_BANKS positive banks.
    effects: bank_effects output for one mode and one control.
    Returns (n_supporting, n_decoders).
    """
    n_supporting = 0
    n_decoders = 0
    for decoder in DECODERS:
        n_positive = 0
        n_banks = 0
        for effect in effects:
            if effect["decoder"] == decoder:
                n_banks += 1
                if effect["positive"]:
                    n_positive += 1
        if n_banks == 0:
            continue
        n_decoders += 1
        if n_positive >= MIN_POSITIVE_BANKS:
            n_supporting += 1
    return n_supporting, n_decoders


def print_h2_verdict(draw_rows):
    """
    The H2 verdict (decision log, 2026-11-07). Mode and control come only from H2_MODE
    and H2_CONTROL, so the verdict cannot be computed against the wrong control; draw
    rows without same-array draws raise an error instead of giving a verdict.
    Supported if at least MIN_SUPPORTING_DECODERS decoders have at least
    MIN_POSITIVE_BANKS positive banks.
    """
    effects = bank_effects(draw_rows, H2_MODE, H2_CONTROL)
    if len(effects) == 0:
        raise ValueError(f"no {H2_CONTROL} draws in {H2_MODE} mode: cannot compute the H2 verdict")
    n_supporting, n_decoders = count_supporting_decoders(effects)
    if n_supporting >= MIN_SUPPORTING_DECODERS:
        verdict = "supported"
    else:
        verdict = "not supported"
    print(f"  {verdict_prefix()}H2 verdict ({H2_MODE}, control {H2_CONTROL}): {verdict} ({n_supporting}/{n_decoders} "
          f"decoders with at least {MIN_POSITIVE_BANKS} positive banks; needs {MIN_SUPPORTING_DECODERS})")


def _summarize(rows, control, label):
    P = _pairs(rows, control)
    names = set()
    for k in P:
        names.add(k[2])
    conds = sorted(names, key=lambda c: (c.startswith("array"), c))   # banks first, then arrays
    for mode in MODES:
        print(f"\n  {mode}, control = {label}")
        print(f"  effect = R²(control) - R²(structured); positive = structured loss hurts more")
        header, sizes = [], []
        for c in conds:
            header.append(f"{c.split()[1]:>7s}")
            sizes.append(f"{P[(DECODERS[0], mode, c)][0]:7d}")
        print(f"  {'decoder':20s} " + " ".join(header) + " | banks worse")
        print(f"  {'(units lost)':20s} " + " ".join(sizes))
        for dec in DECODERS:
            if (dec, mode, conds[0]) not in P:
                continue
            cells, n_worse, n_banks = [], 0, 0
            for c in conds:
                effect = P[(dec, mode, c)][2] - P[(dec, mode, c)][1]
                cells.append(f"{effect:+7.3f}")
                if c.startswith("bank"):
                    n_banks += 1
                    if effect > 0:
                        n_worse += 1
            print(f"  {dec:20s} " + " ".join(cells) + f" | {n_worse}/{n_banks}")


def plot_figure(rows, session_name):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    FIGURES.mkdir(exist_ok=True)
    color = {"Wiener": "#2a6fdb", "Kalman": "#d9822b", "GRU": "#2f9e6e",
             "GRU+dropout": "#2f9e6e", "Transformer": "#8a4fbf", "Transformer+dropout": "#8a4fbf"}
    fig, axes = plt.subplots(2, 2, figsize=(10, 9), sharex=True, sharey=True)
    PP = {}
    for c in ["random", "same_array"]:
        PP[c] = _pairs(rows, c)
    vals = []                                 # every structured and control R², for the axis range
    panels = []                               # (control, mode) per panel, row by row
    for c, P in PP.items():
        for (n, s, r) in P.values():
            vals.append(s)
            vals.append(r)
        for m in MODES:
            panels.append((c, m))
    lo, hi = min(vals) - 0.05, max(vals) + 0.05
    for (ax, (control, mode)) in zip(axes.ravel(), panels):
        P = PP[control]
        ax.plot([lo, hi], [lo, hi], color="grey", lw=0.8, zorder=0)
        for (dec, mo, cond), (n, s, r) in P.items():
            if mo != mode:
                continue
            size, marker = 24, "o"            # one bank
            if cond.startswith("array"):
                size, marker = 46, "s"        # a whole array
            face = color[dec]
            if "+dropout" in dec:
                face = "white"                # hollow: channel-dropout training
            ax.scatter(r, s, s=size, marker=marker, facecolor=face, edgecolor=color[dec], lw=1.2)
            if cond.startswith("array") and dec == "GRU":
                ax.annotate(cond.split()[1], (r, s), textcoords="offset points", xytext=(6, -4),
                            fontsize=8)
        title = {"zeroed": "read zero (decoder not told)", "imputed": "known, filled with training mean"}[mode]
        xlabel = "R² with the same number of units lost at random"
        if control != "random":
            title += ", same-array control"
            xlabel += " in the same array"
        ax.set_title(title, fontsize=10)
        ax.set_xlabel(xlabel)
        ax.text(0.97, 0.04, "below the line:\nstructured loss hurts more", transform=ax.transAxes,
                ha="right", va="bottom", fontsize=8, color="grey")
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_xlim(lo, hi)
        ax.set_ylim(lo, hi)
    for a in axes[:, 0]:
        a.set_ylabel("R² with a bank or array lost")
    from matplotlib.lines import Line2D
    handles = []
    for d, c in color.items():
        face = c
        if "+" in d:
            face = "white"
        handles.append(Line2D([], [], marker="o", ls="", markerfacecolor=face, markeredgecolor=c, label=d))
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
    ap.add_argument("--allow-dirty", action="store_true",
                    help="run on a dirty tree (quick checks only); rows carry -dirty")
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
        # A smoke test writes nothing into results.csv, results/ or figures/.
        if args.quick:
            DRAWS_CSV = quick_path(DRAWS_CSV)
            H2_CSV = quick_path(H2_CSV)
            FIGURES = QUICK_DIR
            # get_model is channel_loss_random's and reads that module's cache directory.
            import channel_loss_random
            channel_loss_random.MODELS = QUICK_DIR / "models"
        start_run([DRAWS_CSV, H2_CSV, FIGURES / "channel_loss_structured.png"], allow_dirty=args.allow_dirty, quick=args.quick)
        run(get_session(list_sessions().path[args.session]), quick=args.quick)
