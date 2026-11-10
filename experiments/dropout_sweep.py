"""Item 12: channel-dropout sweep and corruption-augmented training (descriptive).
Frozen spec: docs/specs/dropout-sweep-v1.md. Monkey M, day 0, the Experiment A split, GRU only.

Variants: plain GRU and channel dropout 0.5 (cached references), channel dropout 0.25 / 0.75 / 0.9
and corruption-augmented training (max rate 0.5; zeroing, noise, gain, stuck high, drift; cross-talk
held out), seeds 1-5, on all 100 units and on the 92 without duplicates (rule 13). Scored clean,
under zeroing (channel_loss_random's draws) and under item 17's corruption grid. Deciding
intervals: joint trial x draw bootstrap for loss and corruption comparisons, trial bootstrap for
clean cost.

Usage:
  python experiments/dropout_sweep.py --train-only   # train the 40 new GRUs (rule 12 runs the suite)
  python experiments/dropout_sweep.py                # score (every model must be cached)
"""
import argparse
import time

import numpy as np
import pandas as pd

import bootstrap
import channel_corruption as C
import channel_loss_random as h1
import channel_loss_retrain as R
import model_cache
from common import ROOT, start_run
from corruption_training import AugmentedGRUDecoder
from decoders.rnn import GRUDecoder

ALL, RULE13 = C.ALL, C.RULE13
VARIANTS = [ALL, RULE13]
SEEDS = [1, 2, 3, 4, 5]
RATES = {"GRU+dropout0.25": 0.25, "GRU+dropout0.75": 0.75, "GRU+dropout0.9": 0.9}
AUGMENTED = "GRU+augmented"
NEW = list(RATES) + [AUGMENTED]
REFS = ["GRU", "GRU+dropout"]                          # plain; channel dropout 0.5 (the H1 model)
LABELS = ["GRU", "GRU+dropout0.25", "GRU+dropout", "GRU+dropout0.75", "GRU+dropout0.9", AUGMENTED]
ZERO_FRACS = {ALL: h1.LOSS_FRACS, RULE13: [0.5, 0.9]}
READ_ZERO = [0.5, 0.9]
TOL = 5e-5

DRAWS_CSV = ROOT / "results" / "dropout_sweep_draws.csv"
SUMMARY_CSV = ROOT / "results" / "dropout_sweep_summary.csv"
CLEAN_CSV = ROOT / "results" / "dropout_sweep_clean.csv"
FIGURE = ROOT / "figures" / "dropout_sweep.png"


# ---------------------------------------------------------------- models

def new_decoder(label, seed):
    if label == AUGMENTED:
        return AugmentedGRUDecoder(max_rate=0.5, **h1.CONFIG["GRU"], seed=seed)
    return GRUDecoder(**h1.CONFIG["GRU"], unit_dropout=RATES[label], seed=seed)


def unit_set(d, variant):
    spec = {"kind": "all units", "experiment": "dropout_sweep"}
    if variant == RULE13:
        spec.update({"deduplicated": True, "dropped_hash": model_cache.index_hash(np.array(d["drop"]))})
    return spec


def request(label, seed, d, session, variant):
    return model_cache.cache_config(new_decoder(label, seed), {**h1.INPUT_SPEC, "unit_set": unit_set(d, variant)},
                                    h1.target_spec(session), session["session"].split("_")[1], d["pools"][variant],
                                    d["train"], d["val"])


def requests(d, session):
    return {(variant, label, s): request(label, s, d, session, variant)
            for variant in VARIANTS for label in NEW for s in SEEDS}


def get_model(label, seed, d, session, variant, allow_train=False):
    if label in REFS:
        return R.all_unit_deep(label, seed, d, session, variant), False      # cached references
    config = request(label, seed, d, session, variant)
    X, counts = d["X"][variant], session["spikes"][:, d["pools"][variant]]

    def fit():
        decoder = new_decoder(label, seed)
        if label == AUGMENTED:
            return decoder.fit(X, d["y"], d["train"], d["val"], counts=counts)
        return decoder.fit(X, d["y"], d["train"], d["val"])
    model, _, trained = model_cache.get_or_train(label, config, fit if allow_train else R.must_not_train, h1.MODELS)
    return model, trained


# ---------------------------------------------------------------- scoring

def committed_tables():
    z = pd.read_csv(h1.DRAWS_CSV)
    zero = {(r.decoder, int(r.seed), float(r.loss_frac), int(r.draw)): float(r.r2)
            for r in z[z["mode"] == "zeroed"].itertuples()}
    c = pd.read_csv(C.DRAWS_CSV)
    c = c[c.decoder.isin(REFS)]
    corr = {(r.variant, r.decoder, int(r.seed), float(r.loss_frac), int(r.draw), r.condition, r.corruption,
             None if pd.isna(r.level) else float(r.level)): float(r.r2) for r in c.itertuples()}
    t = pd.read_csv(R.DRAWS_CSV)
    retrain = {(r.decoder, int(r.seed), int(r.draw), r.condition): float(r.r2)
               for r in t[(t.variant == RULE13) & (t.loss_frac == 0.5)].itertuples()}
    return zero, corr, retrain


def score_all(session, d):
    score = R.Scorer(session, d)
    window = (score.s0, int(np.flatnonzero(d["test"])[-1]))
    zero_ref, corr_ref, retrain_ref = committed_tables()
    rows, stats = [], {}
    n_checked = 0

    def check(name, got, ref):
        nonlocal n_checked
        if ref is None or abs(got - ref) > TOL:
            raise SystemExit(f"MISMATCH {name}: {got} vs {ref}")
        n_checked += 1

    def add(variant, label, s, f, k, cond, kind, level, r2, st, clean):
        rows.append({"variant": variant, "decoder": label, "seed": s, "loss_frac": f, "draw": k, "condition": cond,
                     "corruption": kind, "level": level, "r2": r2, "clean_r2": clean, "kept": r2 / clean})
        stats[(variant, label, s, f, k, cond, kind, level)] = st

    for variant in VARIANTS:
        X = d["X"][variant]
        counts = session["spikes"][:, d["pools"][variant]]
        sigma, q99 = C.unit_stats(counts, X, d["train"])
        models = {(label, s): get_model(label, s, d, session, variant)[0] for label in LABELS for s in SEEDS}
        clean = {}
        for (label, s), m in models.items():
            r2, st = score(m, X)
            clean[(label, s)] = r2
            stats[(variant, label, s, None, None, "clean", "none", None)] = st
            rows.append({"variant": variant, "decoder": label, "seed": s, "loss_frac": 0.0, "draw": 0,
                         "condition": "clean", "corruption": "none", "level": None, "r2": r2, "clean_r2": r2, "kept": 1.0})
        # Zeroing.
        for f in ZERO_FRACS[variant]:
            for k in range(h1.N_DRAWS):
                Xz = R.silenced(X, d["draws"][variant][f][k], "zeroed", d["train"])
                for (label, s), m in models.items():
                    r2, st = score(m, Xz)
                    if label in REFS and variant == ALL:
                        check(f"zeroed {label} {s} {f} {k}", r2, zero_ref.get((label, s, f, k)))
                    if label in REFS and variant == RULE13 and f == 0.5:
                        cond = "dropout zeroed" if label == "GRU+dropout" else "silenced zeroed"
                        check(f"rule13 zeroed {label} {s} {k}", r2, retrain_ref.get(("GRU", s, k, cond)))
                    add(variant, label, s, f, k, "zeroed", "none", None, r2, st, clean[(label, s)])
            print(f"  {variant[:7]} zeroed {f:.2f} ({n_checked} references reproduced)", flush=True)
        # Item 17's corruption grid.
        for f in [f for f in C.FRACS if C.grid(variant, f)]:
            draws, seeds = C.grid(variant, f)
            for k in draws:
                cols = C.corrupted_units(d, variant, f, k)
                for kind, level in C.COMBOS:
                    corrupted, _ = C.corrupt_counts(counts, cols, kind, level, sigma, q99,
                                                    C.combo_rng(variant, f, k, kind, level), window)
                    Xc = C.corrupted_input(counts, X, cols, corrupted)
                    for label in LABELS:
                        for s in seeds:
                            r2, st = score(models[(label, s)], Xc)
                            if label in REFS:
                                check(f"item17 {variant} {label} {s} {f} {k} {kind} {level}", r2,
                                      corr_ref.get((variant, label, s, f, k, "corrupted", kind, level)))
                            add(variant, label, s, f, k, "corrupted", kind, level, r2, st, clean[(label, s)])
            print(f"  {variant[:7]} item 17 {f:.2f} ({n_checked} references reproduced)", flush=True)
    return pd.DataFrame(rows), stats, n_checked


# ---------------------------------------------------------------- comparisons

def summarize(stats, n_trials):
    boot = C.Boot(stats, n_trials, bootstrap.N_RESAMPLES)
    out, clean_rows = [], []
    for variant in VARIANTS:
        clean_key = lambda label, s: (variant, label, s, None, None, "clean", "none", None)
        # (B) clean R² and clean cost (trial bootstrap on the seed-mean R²).
        for label in LABELS:
            point, ci = bootstrap.interval([stats[clean_key(label, s)] for s in SEEDS], boot.counts)
            row = {"variant": variant, "decoder": label, "clean_r2": point, "ci_low": ci[0], "ci_high": ci[1]}
            if label != "GRU":
                p, (lo, hi) = bootstrap.paired_difference([stats[clean_key(label, s)] for s in SEEDS],
                                                          [stats[clean_key("GRU", s)] for s in SEEDS], boot.counts)
                row.update({"cost_vs_plain": p, "cost_low": lo, "cost_high": hi,
                            "reading": "above 0" if lo > 0 else "below 0" if hi < 0 else "no clear difference"})
            clean_rows.append(row)
        # (A) loss and corruption comparisons.
        conditions = [("zeroed", "none", None, f) for f in ZERO_FRACS[variant]] + \
                     [("corrupted", kind, level, 0.5) for kind, level in C.COMBOS]
        for cond, kind, level, f in conditions:
            draws = list(range(h1.N_DRAWS))
            read = (cond == "zeroed" and f in READ_ZERO) or (cond == "corrupted" and f == 0.5)
            for label in NEW + ["GRU+dropout"]:
                for ref in REFS:
                    if label == ref:
                        continue
                    for kept in (False, True):
                        a = lambda s, k: ((variant, label, s, f, k, cond, kind, level), clean_key(label, s))
                        b = lambda s, k: ((variant, ref, s, f, k, cond, kind, level), clean_key(ref, s))
                        point, two_se, trial, joint = boot.compare(a, b, SEEDS, draws, kept=kept)
                        reading = ("above 0" if joint[0] > 0 else "below 0" if joint[1] < 0 else "no clear difference") \
                            if read else "not read"
                        out.append({"variant": variant, "condition": cond, "corruption": kind, "level": level,
                                    "loss_frac": f, "comparison": f"{label} - {ref}", "metric": "kept" if kept else "r2",
                                    "point": point, "joint_low": joint[0], "joint_high": joint[1], "deciding": "joint",
                                    "reading": reading, "two_se": two_se, "trial_low": trial[0], "trial_high": trial[1]})
        print(f"  summarized {variant[:7]} ({len(out)} comparisons)", flush=True)
    return pd.DataFrame(out), pd.DataFrame(clean_rows)


# ---------------------------------------------------------------- figure

def figure(df, clean):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import figure_style as style
    style.apply()
    g = df[df.variant == ALL]
    colors = dict(zip(LABELS, ["#8a8984", "#9cc3ef", "#2a78d6", "#1a4f99", "#0b2a57", "#eb6834"]))
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))
    ax = axes[0]
    for label in LABELS:
        c = clean[(clean.variant == ALL) & (clean.decoder == label)].clean_r2.iloc[0]
        for f, marker in [(0.5, "o"), (0.9, "s")]:
            r = g[(g.decoder == label) & (g.condition == "zeroed") & (g.loss_frac == f)].r2.mean()
            ax.scatter(c, r, color=colors[label], marker=marker, s=40, label=f"{label}" if f == 0.5 else None)
    ax.set_xlabel("clean R² (test block)")
    ax.set_ylabel("R², zeroed (circle 50%, square 90%)")
    ax.set_title("Clean accuracy vs robustness")
    ax.legend(fontsize=6)
    ax = axes[1]
    for label in LABELS:
        m = g[(g.decoder == label) & (g.condition.isin(["zeroed"]))].groupby("loss_frac").kept.mean()
        ax.plot([0] + list(m.index), [1] + list(m.values), marker="o", ms=3, color=colors[label], label=label)
    ax.set_xlabel("fraction of units lost (zeroed)")
    ax.set_ylabel("kept fraction")
    ax.set_title("Unit loss")
    ax = axes[2]
    h = g[(g.condition == "corrupted") & (g.loss_frac == 0.5)].copy()
    h["combo"] = h.corruption + " " + h.level.map(lambda v: "" if pd.isna(v) else f"{v:g}")
    order = [f"{k} {'' if lv is None else f'{lv:g}'}" for k, lv in C.COMBOS]
    for i, label in enumerate(LABELS):
        m = h[h.decoder == label].groupby("combo").kept.mean().reindex(order)
        ax.scatter(np.arange(len(order)) + (i - 2.5) * 0.1, m.values, color=colors[label], s=12)
    ax.set_xticks(range(len(order)))
    ax.set_xticklabels(order, rotation=70, fontsize=6)
    ax.set_ylim(-1.6, 1.05)
    ax.set_ylabel("kept fraction at 50%")
    ax.set_title("Item 17 corruptions (cross-talk held out of augmented training)")
    fig.suptitle("Item 12: channel-dropout rate and corruption-augmented training (GRU; monkey M, day 0; descriptive)",
                 x=0.01, ha="left")
    fig.savefig(FIGURE)


# ---------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-only", action="store_true")
    args = ap.parse_args()
    from data import get_session, list_sessions
    session = get_session(list_sessions().path[0])
    if args.train_only:
        start_run([])
        d = R.setup(session)
        todo = [(v, label, s) for v in VARIANTS for label in NEW for s in SEEDS]
        print(f"{len(todo)} new GRUs", flush=True)
        for i, (v, label, s) in enumerate(todo):
            t0 = time.time()
            _, trained = get_model(label, s, d, session, v, allow_train=True)
            print(f"  [{i + 1}/{len(todo)}] {label} {v[:7]} seed {s}: {'trained' if trained else 'cached'} "
                  f"({time.time() - t0:.0f} s)", flush=True)
        return
    start_run([DRAWS_CSV, SUMMARY_CSV, CLEAN_CSV, FIGURE])
    t0 = time.time()
    d = R.setup(session)
    df, stats, n_checked = score_all(session, d)
    print(f"all references reproduced ({n_checked}); {len(df)} rows ({time.time() - t0:.0f} s)", flush=True)
    summary, clean = summarize(stats, len(R.Scorer(session, d).bins))
    df.to_csv(DRAWS_CSV, index=False)
    summary.to_csv(SUMMARY_CSV, index=False)
    clean.to_csv(CLEAN_CSV, index=False)
    figure(df, clean)
    print(f"saved outputs ({time.time() - t0:.0f} s)")


if __name__ == "__main__":
    main()
