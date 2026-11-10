"""Item 17: channel corruptions (descriptive). Frozen spec: docs/specs/channel-corruption-v1.md.
Monkey M, day 0, the Experiment A split, the 100 filtered units (rule 13: the 92 without duplicates).

The units corrupted at fraction f, draw k are exactly the units the retrain run zeroed in that draw
(channel_loss_retrain.setup). Each corruption is applied to the raw 20 ms counts of those units,
clipped at 0, then smoothed as usual; every model is fit on clean input and scored on corrupted
input. References, rescored and reproduced against results/channel_loss_retrain_draws.csv: zeroed
(undetected loss), imputed (cheap detection: known units filled with their training mean) and
retrained on the survivors (perfect detection plus retraining). No model is trained.

Comparisons (R², paired per draw and seed): A corrupted - zeroed; B retrained - corrupted;
D imputed - corrupted (dropout models: zeroed - corrupted); C dropout - plain in kept fraction.
Deciding interval: the joint trial x draw bootstrap, read at 50% only.

Usage:
  python experiments/channel_corruption.py           # full run (clean tree)
  python experiments/channel_corruption.py --quick   # 50% draw 0, seed 1, 200 resamples, scratch/quick
"""
import argparse
import json
import time

import numpy as np
import pandas as pd

import bootstrap
import channel_loss_random as h1
import channel_loss_retrain as R
from common import ROOT, quick_path, start_run
from decoders import causal_gaussian_smooth

CORRUPTION_SEED = 1717
DRAW_RESAMPLE_SEED = bootstrap.RESAMPLE_SEED + 2      # as the H2 bounds and the item 16 follow-up
HEADLINE = 0.5
ALL, RULE13 = "all units", R.RULE13
VARIANTS = [ALL, RULE13]
FRACS = h1.LOSS_FRACS
TYPES = [("gaussian", [0.5, 1.0, 2.0]), ("poisson", [0.5, 1.0, 2.0]), ("gain", [0.5, 2.0]),
         ("stuck high", [None]), ("cross-talk", [0.5, 1.0, 2.0]), ("drift", [1.0, 2.0])]
COMBOS = [(kind, level) for kind, levels in TYPES for level in levels]
PLAIN = ["Wiener", "Kalman", "GRU", "Transformer"]
DROPOUT = {"GRU+dropout": "GRU", "Transformer+dropout": "Transformer"}
REPRODUCE_TOL = 5e-5

DRAWS_CSV = ROOT / "results" / "channel_corruption_draws.csv"
SUMMARY_CSV = ROOT / "results" / "channel_corruption_summary.csv"
UNIT_STATS_CSV = ROOT / "results" / "channel_corruption_unit_stats.csv"
FIGURE = ROOT / "figures" / "channel_corruption.png"


# ---------------------------------------------------------------- corruptions

def unit_stats(counts, X, train):
    """sigma: SD of the raw counts on training bins; q99: 99th percentile of the smoothed input on training bins."""
    return counts[train].astype(np.float64).std(0), np.percentile(X[train], 99, axis=0)


def combo_rng(variant, f, k, kind, level):
    type_index = [t for t, _ in TYPES].index(kind)
    level_index = dict(TYPES)[kind].index(level)
    return np.random.default_rng([CORRUPTION_SEED, VARIANTS.index(variant), FRACS.index(f), k, type_index, level_index])


def corrupt_counts(counts, cols, kind, level, sigma, q99, rng, window, clip=True):
    """counts [T, n] (the pool's raw counts) with columns `cols` corrupted. window = (first bin of the
    warm-start window, last test bin), for drift. Returns (counts float64, cross-talk partners or None)."""
    out = counts.astype(np.float64)
    cols = np.asarray(cols)
    c = out[:, cols]
    s = sigma[cols]
    partners = None
    if kind == "gaussian":
        c = c + rng.normal(0.0, 1.0, size=c.shape) * (level * s)
    elif kind == "poisson":
        c = c + rng.poisson((level * s) ** 2, size=c.shape)
    elif kind == "gain":
        c = c * level
    elif kind == "stuck high":
        c = np.broadcast_to(q99[cols], c.shape).astype(np.float64)
    elif kind == "cross-talk":
        partners = rng.integers(0, counts.shape[1] - 1, size=len(cols))
        partners = partners + (partners >= cols)                    # uniform over the other units
        c = c + out[:, partners] * (level * s / sigma[partners])
    elif kind == "drift":
        start, end = window
        ramp = np.zeros(len(out))
        ramp[start:end + 1] = np.linspace(0.0, 1.0, end - start + 1)
        ramp[end + 1:] = 1.0
        sign = rng.choice([-1.0, 1.0], size=len(cols))
        c = c + ramp[:, None] * (sign * level * s)
    else:
        raise ValueError(kind)
    out[:, cols] = np.maximum(c, 0.0) if clip else c
    return out, partners


def corrupted_input(counts, X, cols, corrupted):
    """X with the corrupted columns re-smoothed from the corrupted counts (other columns untouched)."""
    Xc = X.copy()
    Xc[:, cols] = causal_gaussian_smooth(corrupted[:, cols], h1.SMOOTH_SD_BINS)
    return Xc


def corrupted_units(d, variant, f, k):
    """The units corrupted in draw k at fraction f: exactly those the retrain run zeroed."""
    return d["draws"][variant][f][k]


# ---------------------------------------------------------------- grid and models

def grid(variant, f):
    if variant == RULE13:
        return (list(range(10)), [1, 2, 3, 4, 5]) if f == HEADLINE else None
    return (list(range(10)), [1, 2, 3, 4, 5]) if f == HEADLINE else ([0, 1, 2], [1, 2, 3])


def models_for(variant, d, session):
    X = d["X"][variant]
    models = {}
    for label in R.LINEAR:
        setting = dict(h1.CONFIG[label])
        setting.pop("state", None)
        models[(label, 0)] = R.make_linear(label, setting, X, d, session)
    deep = ["GRU", "GRU+dropout", "Transformer", "Transformer+dropout"] if variant == ALL else ["GRU", "GRU+dropout"]
    for label in deep:
        for s in [1, 2, 3, 4, 5]:
            models[(label, s)] = R.all_unit_deep(label, s, d, session, variant)     # cache miss raises
    return models


def committed_lookup():
    c = pd.read_csv(R.DRAWS_CSV)
    table = {(r.variant, r.decoder, int(r.seed), float(r.loss_frac), int(r.draw), r.condition): float(r.r2)
             for r in c.itertuples()}
    clean = {(r.variant, r.decoder, int(r.seed), r.condition): float(r.clean_r2) for r in c.itertuples()}
    return table, clean


# ---------------------------------------------------------------- scoring

def score_all(session, d, quick=False):
    score = R.Scorer(session, d)
    window = (score.s0, int(np.flatnonzero(d["test"])[-1]))
    committed, committed_clean = committed_lookup()
    selection = json.loads(R.SELECTION_JSON.read_text())
    rows, stats, unit_rows = [], {}, []
    n_checked = 0

    def check(name, got, ref):
        nonlocal n_checked
        if ref is None or abs(got - ref) > REPRODUCE_TOL:
            raise SystemExit(f"MISMATCH {name}: {got} vs {ref}")
        n_checked += 1

    def add(variant, label, s, f, k, cond, kind, level, r2, st, clean):
        rows.append({"variant": variant, "decoder": label, "seed": s, "loss_frac": f, "draw": k, "condition": cond,
                     "corruption": kind, "level": level, "r2": r2, "clean_r2": clean, "kept": r2 / clean})
        stats[(variant, label, s, f, k, cond, kind, level)] = st

    for variant in VARIANTS:
        counts = session["spikes"][:, d["pools"][variant]]
        X = d["X"][variant]
        sigma, q99 = unit_stats(counts, X, d["train"])
        unit_rows += [{"variant": variant, "unit": int(u), "sigma_counts": float(a), "q99_smoothed": float(b)}
                      for u, a, b in zip(d["pools"][variant], sigma, q99)]
        models = models_for(variant, d, session)
        clean = {}
        for (label, s), m in models.items():
            r2, st = score(m, X)
            base = DROPOUT.get(label, label)
            cond = "dropout zeroed" if label in DROPOUT else "silenced zeroed"
            check(f"clean {variant} {label} {s}", r2, committed_clean.get((variant, base, s, cond)))
            clean[(label, s)] = r2
            stats[(variant, label, s, None, None, "clean", "none", None)] = st
        fracs = [HEADLINE] if quick else [f for f in FRACS if grid(variant, f)]
        for f in fracs:
            draws, seeds = grid(variant, f)
            if quick:
                draws, seeds = [0], [1]
            keys = [(label, s) for (label, s) in models if s == 0 or s in seeds]
            for k in draws:
                cols = corrupted_units(d, variant, f, k)
                # References: zeroed, imputed (plain), retrained on survivors.
                for label, s in keys:
                    m = models[(label, s)]
                    base = DROPOUT.get(label, label)
                    for mode in (["zeroed"] if label in DROPOUT else ["zeroed", "imputed"]):
                        r2, st = score(m, R.silenced(X, cols, mode, d["train"]))
                        cond = "dropout zeroed" if label in DROPOUT else f"silenced {mode}"
                        check(f"{variant} {label} {s} {f} {k} {cond}", r2, committed.get((variant, base, s, f, k, cond)))
                        add(variant, label, s, f, k, mode, "none", None, r2, st, clean[(label, s)])
                surv = R.survivors(d, variant, f, k)
                for label in R.LINEAR:
                    m = R.make_linear(label, selection[f"{variant} | {label} | {f}"]["setting"], X[:, surv], d, session)
                    r2, st = score(m, X[:, surv])
                    check(f"{variant} {label} {f} {k} retrained", r2, committed.get((variant, label, 0, f, k, "retrained")))
                    add(variant, label, 0, f, k, "retrained", "none", None, r2, st, clean[(label, 0)])
                for label in (R.DEEP if variant == ALL else ["GRU"]):
                    for s in seeds:
                        m, _ = R.retrained_deep(label, s, d, session, variant, f, k)          # cache miss raises
                        r2, st = score(m, X[:, surv])
                        check(f"{variant} {label} {s} {f} {k} retrained", r2,
                              committed.get((variant, label, s, f, k, "retrained")))
                        add(variant, label, s, f, k, "retrained", "none", None, r2, st, clean[(label, s)])
                # Corruptions.
                for kind, level in COMBOS:
                    corrupted, _ = corrupt_counts(counts, cols, kind, level, sigma, q99,
                                                  combo_rng(variant, f, k, kind, level), window)
                    Xc = corrupted_input(counts, X, cols, corrupted)
                    for label, s in keys:
                        r2, st = score(models[(label, s)], Xc)
                        add(variant, label, s, f, k, "corrupted", kind, level, r2, st, clean[(label, s)])
            print(f"  {variant[:7]} {f:.2f}: scored ({len(rows)} rows, {n_checked} references reproduced)", flush=True)
    return pd.DataFrame(rows), stats, pd.DataFrame(unit_rows), n_checked


# ---------------------------------------------------------------- comparisons

class Boot:
    def __init__(self, stats, n_trials, n_resamples):
        self.stats = stats
        self.counts = bootstrap.resample_counts(n_trials, n_resamples)
        self.once = np.ones((1, n_trials))
        self.draw_rng_seed = DRAW_RESAMPLE_SEED
        self._cache = {}

    def r2(self, key):
        if key not in self._cache:
            st = self.stats[key]
            self._cache[key] = (bootstrap.r2_from_counts(st, self.counts), bootstrap.r2_from_counts(st, self.once)[0])
        return self._cache[key]

    def draw_resample(self, n_draws):
        rng = np.random.default_rng(self.draw_rng_seed)
        return rng.integers(0, n_draws, size=(self.counts.shape[0], n_draws))

    def compare(self, side_a, side_b, seeds, draws, kept=False):
        """side(seed, draw) -> (stats key, clean key or None). Returns point, 2se, trial-only CI, joint CI."""
        diff, point = [], []
        for s in seeds:
            row, row_once = [], []
            for k in draws:
                vals = []
                for side in (side_a, side_b):
                    key, clean_key = side(s, k)
                    r, r_once = self.r2(key)
                    if kept:
                        c, c_once = self.r2(clean_key)
                        r, r_once = r / c, r_once / c_once
                    vals.append((r, r_once))
                row.append(vals[0][0] - vals[1][0])
                row_once.append(vals[0][1] - vals[1][1])
            diff.append(row)
            point.append(row_once)
        diff, point = np.array(diff), np.array(point)                    # [S, K, B], [S, K]
        S, K = point.shape
        if K < 2:
            se = np.nan                                                     # quick run: one draw
        elif S > 1:
            se = np.sqrt(point.var(1, ddof=1).mean() / K + point.mean(1).var(ddof=1) / S)
        else:
            se = point.std(ddof=1) / np.sqrt(K)
        B = self.counts.shape[0]
        joint = diff[:, self.draw_resample(K), np.arange(B)[:, None]].mean((0, 2))
        return float(point.mean()), float(2 * se), bootstrap.percentile_ci(diff.mean((0, 1))), bootstrap.percentile_ci(joint)


def summarize(stats, n_trials, n_resamples, quick=False):
    boot = Boot(stats, n_trials, n_resamples)
    out = []

    def record(variant, f, comparison, decoder, kind, level, seeds, draws, result):
        point, two_se, trial, joint = result
        read = f == HEADLINE and len(draws) == 10
        reading = ("above 0" if joint[0] > 0 else "below 0" if joint[1] < 0 else "no clear difference") if read \
            else "not read (3 draws)" if not quick else "not read (quick)"
        out.append({"variant": variant, "loss_frac": f, "comparison": comparison, "decoder": decoder,
                    "corruption": kind, "level": level, "n_seeds": len(seeds), "n_draws": len(draws),
                    "point": point, "joint_low": joint[0], "joint_high": joint[1], "deciding": "joint",
                    "reading": reading, "two_se": two_se, "trial_low": trial[0], "trial_high": trial[1]})

    have = {(v, lab, f) for (v, lab, s, f, k, cond, kind, level) in stats if f is not None}
    for variant in VARIANTS:
        for f in FRACS:
            if grid(variant, f) is None:
                continue
            draws, seeds = grid(variant, f)
            if quick:
                draws, seeds = [0], [1]
            labels = [lab for lab in PLAIN + list(DROPOUT) if (variant, lab, f) in have]
            if not labels:
                continue
            for label in labels:
                linear = label in R.LINEAR
                ss = [0] if linear else seeds
                base = DROPOUT.get(label, label)
                ref_detect = "zeroed" if label in DROPOUT else "imputed"
                for kind, level in COMBOS:
                    cor = lambda s, k: ((variant, label, s, f, k, "corrupted", kind, level), None)
                    zer = lambda s, k: ((variant, label, s, f, k, "zeroed", "none", None), None)
                    det = lambda s, k: ((variant, label, s, f, k, ref_detect, "none", None), None)
                    ret = lambda s, k: ((variant, base, s, f, k, "retrained", "none", None), None)
                    record(variant, f, "A corrupted - zeroed", label, kind, level, ss, draws, boot.compare(cor, zer, ss, draws))
                    record(variant, f, "B retrained - corrupted", label, kind, level, ss, draws, boot.compare(ret, cor, ss, draws))
                    record(variant, f, f"D {ref_detect} - corrupted", label, kind, level, ss, draws, boot.compare(det, cor, ss, draws))
            for dlabel, plain in DROPOUT.items():
                if (variant, dlabel, f) not in have:
                    continue
                for kind, level in COMBOS + [("zeroed", None)]:
                    cond, ck = ("corrupted", kind) if kind != "zeroed" else ("zeroed", "none")
                    a = lambda s, k: ((variant, dlabel, s, f, k, cond, ck, level),
                                      (variant, dlabel, s, None, None, "clean", "none", None))
                    b = lambda s, k: ((variant, plain, s, f, k, cond, ck, level),
                                      (variant, plain, s, None, None, "clean", "none", None))
                    record(variant, f, "C dropout - plain (kept)", f"{dlabel} - {plain}", kind, level, seeds, draws,
                           boot.compare(a, b, seeds, draws, kept=True))
        print(f"  summarized {variant[:7]} ({len(out)} comparisons)", flush=True)
    return pd.DataFrame(out)


# ---------------------------------------------------------------- figure

def figure(df, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import figure_style as style
    style.apply()
    g = df[df.variant == ALL]
    decoders = PLAIN + list(DROPOUT)
    fig, axes = plt.subplots(len(decoders), len(TYPES), figsize=(15, 13), sharex=True, sharey=True)
    for i, label in enumerate(decoders):
        h = g[g.decoder == label]
        means = h.groupby(["condition", "corruption", "level", "loss_frac"], dropna=False).kept.mean()
        for j, (kind, levels) in enumerate(TYPES):
            ax = axes[i, j]
            for cond, ls, col in [("zeroed", "--", style.INK), ("imputed", ":", style.INK), ("retrained", "-", style.NEUTRAL)]:
                src = h if cond != "retrained" else g[g.decoder == DROPOUT.get(label, label)]
                m = src[src.condition == cond].groupby("loss_frac").kept.mean()
                if len(m):
                    ax.plot(m.index, m.values, ls=ls, color=col, lw=1.2, label=cond if (i, j) == (0, 0) else None)
            for n, level in enumerate(levels):
                m = h[(h.condition == "corrupted") & (h.corruption == kind)
                      & ((h.level == level) if level is not None else h.level.isna())].groupby("loss_frac").kept.mean()
                shade = 0.45 + 0.55 * (n + 1) / len(levels)
                ax.plot(m.index, m.values, marker="o", ms=3, color=style.color(label), alpha=shade,
                        label=f"{level}" if i == 0 and level is not None else None)
            if i == 0:
                ax.set_title(kind)
                if len(levels) > 1:
                    ax.legend(title="level", fontsize=6, title_fontsize=6)
            if j == 0:
                ax.set_ylabel(f"{label}\nkept fraction")
            if i == len(decoders) - 1:
                ax.set_xlabel("fraction of units corrupted")
    axes[0, 0].legend(fontsize=6)
    fig.suptitle("Item 17: kept fraction under undetected corruption (monkey M, day 0; descriptive)", x=0.01, ha="left")
    fig.savefig(path)


# ---------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()
    outputs = [DRAWS_CSV, SUMMARY_CSV, UNIT_STATS_CSV, FIGURE]
    start_run(outputs, allow_dirty=args.quick, quick=args.quick)
    t0 = time.time()
    from data import get_session, list_sessions
    session = get_session(list_sessions().path[0])
    d = R.setup(session)
    df, stats, units, n_checked = score_all(session, d, quick=args.quick)
    print(f"all references reproduced ({n_checked}); {len(df)} rows ({time.time() - t0:.0f} s)", flush=True)
    n_trials = len(R.Scorer(session, d).bins)
    summary = summarize(stats, n_trials, 200 if args.quick else bootstrap.N_RESAMPLES, quick=args.quick)
    path = quick_path if args.quick else (lambda p: p)
    for p in outputs:
        path(p).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path(DRAWS_CSV), index=False)
    summary.to_csv(path(SUMMARY_CSV), index=False)
    units.to_csv(path(UNIT_STATS_CSV), index=False)
    figure(df, path(FIGURE))
    print(f"saved outputs ({time.time() - t0:.0f} s)")


if __name__ == "__main__":
    main()
