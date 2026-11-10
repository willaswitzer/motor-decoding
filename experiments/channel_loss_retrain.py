"""Experiment D fix: retraining on surviving units, the channel-loss upper bound (descriptive).
Frozen spec: docs/specs/channel-loss-retrain-v1.md. Monkey M, day 0, the Experiment A split.

Loss sets are channel_loss_random's random draws (DRAW_SEED sequence). Grid: at 50% loss all
10 draws, deep seeds 1-5; at 10/25/75/90% draws 0-2, deep seeds 1-3. Conditions per decoder and
draw: silenced zeroed, silenced imputed (all-unit model), channel-dropout model zeroed (deep), and
retrained on the survivors (linear settings re-selected per loss fraction on validation with rule
10; deep settings fixed). Kept fraction = lossy R² / the ORIGINAL all-unit clean R² of the same
decoder and seed (dropout condition: the dropout model's own clean R²).
Rule 13: at 50% only, draws over the 92 units without the duplicate PMd units; retrained GRU and
linear decoders vs Experiment F's deduplicated GRU / GRU+dropout and 92-unit Experiment A linear
decoders, silenced. No Transformer rule-13 line (Willa's choice).

Usage:
  python experiments/channel_loss_retrain.py --train-only   # train the retrained deep models (rule 12 runs the suite)
  python experiments/channel_loss_retrain.py                # score (every model must be cached)
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

import bootstrap
import channel_loss_random as h1
import model_cache
import per_area
import uncertainty_bootstrap as ub
from common import ROOT, metrics, split_trials, start_run
from decoders import KalmanDecoder, WienerDecoder, active_units, causal_gaussian_smooth

DRAWS_CSV = ROOT / "results" / "channel_loss_retrain_draws.csv"
SUMMARY_CSV = ROOT / "results" / "channel_loss_retrain_summary.csv"
SELECTION_JSON = ROOT / "results" / "channel_loss_retrain_selection.json"
FIGURE = ROOT / "figures" / "channel_loss_retrain.png"
SYNCHRONY_JSON = ROOT / "checks" / "unit_synchrony.json"
HEADLINE = 0.5
GRID = {0.5: (list(range(10)), [1, 2, 3, 4, 5])}
for _p in [0.1, 0.25, 0.75, 0.9]:
    GRID[_p] = ([0, 1, 2], [1, 2, 3])
DEEP = ["GRU", "Transformer"]
LINEAR = ["Wiener", "Kalman"]
RULE13 = "without duplicates (rule 13)"


# ---------------------------------------------------------------- setup

def setup(session):
    y = session["velocity"]
    train, val, test = split_trials(session["trial_ids"])
    keep = active_units(session["spikes"], train, session["bin_size"], h1.MIN_RATE_HZ)
    rates = session["spikes"][train].mean(0) / session["bin_size"]
    pairs = [p["units"] for p in json.loads(SYNCHRONY_JSON.read_text())["flagged_pairs"] if p["flag"] == "duplicate"]
    drop = sorted({min(p, key=lambda u: rates[u]) for p in pairs})
    pools = {"all units": np.flatnonzero(keep), RULE13: np.setdiff1d(np.flatnonzero(keep), drop)}
    X = {v: causal_gaussian_smooth(session["spikes"][:, pool], h1.SMOOTH_SD_BINS) for v, pool in pools.items()}
    draws = {}
    for v, pool in pools.items():
        rng = np.random.default_rng(h1.DRAW_SEED)                      # channel_loss_random's sequence
        draws[v] = {p: [rng.choice(len(pool), size=int(round(p * len(pool))), replace=False) for _ in range(h1.N_DRAWS)]
                    for p in h1.LOSS_FRACS}
    return {"y": y, "train": train, "val": val, "test": test, "pools": pools, "X": X, "draws": draws, "drop": drop}


def survivors(d, variant, p, k):
    """Column indices (into X[variant]) of the units that survive draw k at loss p."""
    n = len(d["pools"][variant])
    return np.setdiff1d(np.arange(n), d["draws"][variant][p][k])


def unit_set(d, variant, p, k):
    spec = {"kind": "surviving units", "loss_frac": p, "draw": k, "experiment": "channel_loss_retrain"}
    if variant == RULE13:
        spec.update({"deduplicated": True, "dropped_hash": model_cache.index_hash(np.array(d["drop"]))})
    return spec


def jobs(variant):
    """(loss_frac, draw, seed, label) of every retrained deep model the spec needs."""
    out = []
    for p, (draws, seeds) in GRID.items():
        if variant == RULE13 and p != HEADLINE:
            continue
        for k in draws:
            for s in seeds:
                for label in (DEEP if variant == "all units" else ["GRU"]):
                    out.append((p, k, s, label))
    return out


def must_not_train():
    raise AssertionError("cache miss: run --train-only (then the cache gate and suite) before scoring")


def retrained_deep(label, seed, d, session, variant, p, k, allow_train=False):
    cols = survivors(d, variant, p, k)
    units = d["pools"][variant][cols]
    decoder = h1.deep_decoder(label, seed)
    config = model_cache.cache_config(decoder, {**h1.INPUT_SPEC, "unit_set": unit_set(d, variant, p, k)},
                                      h1.target_spec(session), session["session"].split("_")[1], units,
                                      d["train"], d["val"])
    fit = (lambda: h1.deep_decoder(label, seed).fit(d["X"][variant][:, cols], d["y"], d["train"], d["val"])) \
        if allow_train else must_not_train
    model, _, trained = model_cache.get_or_train(label, config, fit, h1.MODELS)
    return model, trained


def all_unit_deep(label, seed, d, session, variant):
    """The all-unit model: Experiment A / channel_loss_random's cache (all units), or Experiment F's
    deduplicated GRU / GRU+dropout (rule 13)."""
    if variant == "all units":
        config = h1.deep_cache_config(label, seed, np.isin(np.arange(session["spikes"].shape[1]), d["pools"][variant]),
                                      d["train"], d["val"], session)
    else:
        import interpretability as F
        fd = F.setup(session)
        model, _ = F.deep_model(label, seed, fd, session, RULE13)
        return model
    model, _, _ = model_cache.get_or_train(label, config, must_not_train, h1.MODELS)
    return model


# ---------------------------------------------------------------- linear re-selection

def make_linear(label, setting, X, d, session):
    if label == "Wiener":
        return WienerDecoder(n_lags=int(setting["n_lags"]), alpha=float(setting["alpha"])).fit(X, d["y"], d["train"])
    return KalmanDecoder(state="pva", lag=int(setting["lag"]), q_scale=float(setting["q_scale"]),
                         r_shrink=float(setting["r_shrink"])).fit(X, d["y"], d["train"], position=session["position"],
                                                                  bin_size=session["bin_size"])


def select_linear(label, d, session, variant, p, draws):
    """One setting per loss fraction: the mean validation R² over that fraction's draws, rule 10."""
    grid = per_area.WIENER_GRID if label == "Wiener" else per_area.KALMAN_GRID
    Xs = {k: d["X"][variant][:, survivors(d, variant, p, k)] for k in draws}

    def score(setting):
        return float(np.mean([metrics(d["y"][d["val"]], make_linear(label, setting, Xs[k], d, session)
                                      .predict(Xs[k], rows=d["val"]))["r2"] for k in draws]))
    best, best_score, scores = per_area.select_with_rule10(grid, score)
    return best, best_score, len(scores)


# ---------------------------------------------------------------- scoring

class Scorer:
    """R² on the test block (500-bin warm start, as channel_loss_random) and per-trial stats."""

    def __init__(self, session, d):
        self.d = d
        test = d["test"]
        self.s0 = max(0, np.flatnonzero(test)[0] - h1.WARMUP_BINS)
        self.ts = test[self.s0:]
        self.y_test = d["y"][test]
        trials = ub.TestTrials(session, test)
        pos = {b: i for i, b in enumerate(np.flatnonzero(test))}
        self.bins = [np.array([pos[b] for b in tb]) for tb in trials.bins(np.ones(len(d["y"]), bool))]

    def __call__(self, model, X):
        pred = model.predict(X[self.s0:], rows=self.ts)
        return metrics(self.y_test, pred)["r2"], bootstrap.trial_stats(self.y_test, pred, self.bins)


def silenced(X, units, mode, train):
    Xd = X.copy()
    Xd[:, units] = 0.0 if mode == "zeroed" else X[train].mean(0)[units]
    return Xd


def score_all(session, d):
    score = Scorer(session, d)
    rows, stats, selection = [], {}, {}
    committed = pd.read_csv(ROOT / "results" / "channel_loss_random_draws.csv")
    for variant in d["pools"]:
        X = d["X"][variant]
        fracs = [p for p in GRID if variant == "all units" or p == HEADLINE]
        # all-unit models and their clean R² (the kept-fraction denominators)
        allmodels = {}
        for label in LINEAR:
            setting = dict(h1.CONFIG[label])
            setting.pop("state", None)
            allmodels[(label, 0)] = make_linear(label, setting, X, d, session)
        deep_labels = ["GRU", "GRU+dropout", "Transformer", "Transformer+dropout"] if variant == "all units" else ["GRU", "GRU+dropout"]
        seeds_needed = sorted({s for p in fracs for s in GRID[p][1]})
        for label in deep_labels:
            for s in seeds_needed:
                allmodels[(label, s)] = all_unit_deep(label, s, d, session, variant)
        clean = {key: score(m, X)[0] for key, m in allmodels.items()}
        for p in fracs:
            draws, seeds = GRID[p]
            for label in LINEAR:
                setting, val_score, n_scored = select_linear(label, d, session, variant, p, draws)
                selection[f"{variant} | {label} | {p}"] = {"setting": setting, "mean_val_r2": val_score, "n_settings_scored": n_scored}
                print(f"  {variant[:7]} {label} {p:.2f}: selected {setting} (mean val R² {val_score:.3f})", flush=True)
            for k in draws:
                units = d["draws"][variant][p][k]
                cols = survivors(d, variant, p, k)
                for (label, s), m in allmodels.items():
                    if label not in LINEAR and s not in seeds:
                        continue
                    modes = ["zeroed"] if "+dropout" in label else ["zeroed", "imputed"]
                    for mode in modes:
                        r2, st = score(m, silenced(X, units, mode, d["train"]))
                        cond = "dropout zeroed" if "+dropout" in label else f"silenced {mode}"
                        base = label.split("+")[0]
                        rows.append({"variant": variant, "decoder": base, "seed": s, "loss_frac": p, "draw": k,
                                     "condition": cond, "r2": r2, "clean_r2": clean[(label, s)], "kept": r2 / clean[(label, s)]})
                        stats[(variant, base, s, p, k, cond)] = st
                        if variant == "all units":
                            ref = committed[(committed.decoder == label) & (committed.seed == s) & (committed["mode"] == mode)
                                            & np.isclose(committed.loss_frac, p) & (committed.draw == k)].r2
                            if len(ref) != 1 or abs(float(ref.iloc[0]) - r2) > 5e-5:
                                raise SystemExit(f"MISMATCH {label} seed {s} {mode} {p} draw {k}: {r2} vs {list(ref)}")
                for label in LINEAR:
                    sel = selection[f"{variant} | {label} | {p}"]["setting"]
                    m = make_linear(label, sel, X[:, cols], d, session)
                    r2, st = score(m, X[:, cols])
                    rows.append({"variant": variant, "decoder": label, "seed": 0, "loss_frac": p, "draw": k,
                                 "condition": "retrained", "r2": r2, "clean_r2": clean[(label, 0)], "kept": r2 / clean[(label, 0)]})
                    stats[(variant, label, 0, p, k, "retrained")] = st
                for label in (DEEP if variant == "all units" else ["GRU"]):
                    for s in seeds:
                        m, _ = retrained_deep(label, s, d, session, variant, p, k)
                        r2, st = score(m, X[:, cols])
                        rows.append({"variant": variant, "decoder": label, "seed": s, "loss_frac": p, "draw": k,
                                     "condition": "retrained", "r2": r2, "clean_r2": clean[(label, s)], "kept": r2 / clean[(label, s)]})
                        stats[(variant, label, s, p, k, "retrained")] = st
                print(f"  {variant[:7]} loss {p:.2f} draw {k} scored", flush=True)
    return pd.DataFrame(rows), stats, selection


def paired(df, a, b):
    """a - b R², paired per seed and draw; SE as channel_loss_random's compare: within-seed draw
    variance / n_draws + variance of the per-seed means / n_seeds (one fit: draw term only)."""
    A = df[df.condition == a].set_index(["seed", "draw"]).r2
    B = df[df.condition == b].set_index(["seed", "draw"]).r2
    diff = (A - B).dropna()
    seeds = diff.index.get_level_values(0).unique()
    n_draws = diff.index.get_level_values(1).nunique()
    if len(seeds) > 1:
        per_seed = diff.groupby(level=0).mean()
        se = np.sqrt(diff.groupby(level=0).var(ddof=1).mean() / n_draws + per_seed.var(ddof=1) / len(seeds))
    else:
        se = diff.std(ddof=1) / np.sqrt(len(diff))
    return float(diff.mean()), float(se)


def summarize(df, stats, counts):
    out = []
    for (variant, decoder, p), g in df.groupby(["variant", "decoder", "loss_frac"]):
        row = {"variant": variant, "decoder": decoder, "loss_frac": p,
               "n_draws": g.draw.nunique(), "n_seeds": g[g.condition == "retrained"].seed.nunique()}
        for cond, h in g.groupby("condition"):
            row[f"r2 {cond}"] = h.r2.mean()
            row[f"kept {cond}"] = h.kept.mean()
        for other in ["silenced zeroed", "silenced imputed"]:
            diff, se = paired(g[g.condition.isin(["retrained", other])], "retrained", other)
            row[f"retrained - {other}"], row[f"retrained - {other} 2se"] = diff, 2 * se
        if "dropout zeroed" in set(g.condition):
            gap, gap_se = row["retrained - silenced zeroed"], row["retrained - silenced zeroed 2se"] / 2
            closed = (row["r2 dropout zeroed"] - row["r2 silenced zeroed"]) / gap
            row["gap closed by dropout"] = closed if gap > 2 * gap_se else None
        if p == HEADLINE:
            draws, seeds = sorted(g.draw.unique()), sorted(g[g.condition == "retrained"].seed.unique())

            seeds_used = [0] if decoder in LINEAR else seeds

            def boot(cond):
                """Seed- and draw-mean R² per resample (models and draws fixed, test trials resampled)."""
                return np.mean([bootstrap.r2_from_counts(stats[(variant, decoder, s, p, k, cond)], counts)
                                for s in seeds_used for k in draws], axis=0)
            for other in ["silenced zeroed"] + (["dropout zeroed"] if "dropout zeroed" in set(g.condition) else []):
                lo, hi = bootstrap.percentile_ci(boot("retrained") - boot(other))
                row[f"retrained - {other} trial CI"] = json.dumps([round(lo, 4), round(hi, 4)])
        out.append(row)
    return pd.DataFrame(out)


def figure(df):
    import figure_style as st
    fig, axes = st.new(4, width=11, height=2.9, sharey=True)
    conds = [("silenced zeroed", "-", False, "silenced, zeroed"), ("silenced imputed", ":", False, "silenced, imputed"),
             ("dropout zeroed", "--", True, "dropout-trained, zeroed"), ("retrained", "-", False, "retrained on survivors")]
    a = df[df.variant == "all units"]
    for ax, decoder in zip(axes, ["GRU", "Transformer", "Wiener", "Kalman"]):
        c = st.color(decoder)
        for cond, ls, hollow, label in conds:
            g = a[(a.decoder == decoder) & (a.condition == cond)]
            if g.empty:
                continue
            m = g.groupby("loss_frac").kept.mean()
            lw = 2.6 if cond == "retrained" else 1.6
            color = st.INK if cond == "retrained" else c
            ax.plot(m.index * 100, m.values, ls, color=color, lw=lw, marker="o", ms=3.5,
                    mfc=st.SURFACE if hollow else color, label=label)
        ax.axvline(50, color=st.MUTED, lw=0.8, ls=":")
        ax.set_title(decoder)
        ax.set_xlabel("Units lost (%)")
        ax.set_xticks([10, 25, 50, 75, 90])
    axes[0].set_ylabel("Kept fraction of the\noriginal all-unit clean R²")
    axes[0].legend(loc="lower left", fontsize=6.8)
    st.footer(fig, "Monkey M, day 0, random unit loss; descriptive. Every kept fraction divides by the same decoder's original "
                   "all-unit clean R² (seed-matched), so retraining and silencing share one scale. 50%: 10 draws, deep seeds 1-5; "
                   "other levels: 3 draws, seeds 1-3. Linear retrains re-selected per loss fraction on validation; deep settings "
                   "fixed (the deep upper bound may be understated).")
    fig.savefig(FIGURE)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-only", action="store_true")
    args = ap.parse_args()
    from data import get_session, list_sessions
    session = get_session(list_sessions().path[0])
    if args.train_only:
        start_run([])
        d = setup(session)
        for variant in d["pools"]:
            todo = jobs(variant)
            print(f"{variant}: {len(todo)} deep models", flush=True)
            for i, (p, k, s, label) in enumerate(todo):
                t0 = time.time()
                m, trained = retrained_deep(label, s, d, session, variant, p, k, allow_train=True)
                print(f"  [{i + 1}/{len(todo)}] {label} loss {p} draw {k} seed {s}: "
                      f"{'trained' if trained else 'cached'} ({time.time() - t0:.0f} s)", flush=True)
        return
    start_run([DRAWS_CSV, SUMMARY_CSV, SELECTION_JSON, FIGURE])
    d = setup(session)
    df, stats, selection = score_all(session, d)
    df.to_csv(DRAWS_CSV, index=False)
    SELECTION_JSON.write_text(json.dumps(selection, indent=2, default=float) + "\n")
    counts = bootstrap.resample_counts(len(Scorer(session, d).bins), bootstrap.N_RESAMPLES)
    summarize(df, stats, counts).to_csv(SUMMARY_CSV, index=False)
    figure(df)
    print("all silenced conditions reproduced channel_loss_random_draws.csv; saved outputs")


if __name__ == "__main__":
    main()
