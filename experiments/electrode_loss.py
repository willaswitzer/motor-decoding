"""Item 16: electrode-level channel loss (descriptive). Frozen spec: docs/specs/electrode-loss-v1.md.
Monkey M, day 0, the Experiment A split, the 100 filtered units.

Electrode loss: round(f x 192) of the file's 192 electrodes per draw (10 draws per fraction,
ELECTRODE_DRAW_SEED); every filtered unit on a lost electrode is lost. Matched control: the same
number of units drawn uniformly (MATCHED_DRAW_SEED), paired by draw. Conditions as the retrain run:
silenced zeroed / imputed (all-unit models), channel-dropout models zeroed, and (50% only) refit on
the survivors (deep seeds 1-3, settings fixed; linear re-selected on validation with rule 10, per
loss type). Kept fraction = R² / the same decoder's original all-unit clean R² (seed-matched).
Rule 13: the same electrode draws over the 92 units without duplicates; Experiment F's deduplicated
GRU and GRU+dropout and 92-unit linear decoders, silenced only (no retrained line; no Transformer).

Usage:
  python experiments/electrode_loss.py --train-only   # train the 120 retrained deep models (rule 12 runs the suite)
  python experiments/electrode_loss.py                # score (every model must be cached)
"""
import argparse
import collections
import json
import time

import numpy as np
import pandas as pd

import bootstrap
import channel_loss_random as h1
import channel_loss_retrain as R
import model_cache
import per_area
from common import ROOT, metrics, start_run

ELECTRODE_DRAW_SEED = 1616
MATCHED_DRAW_SEED = 1617
FRACS = h1.LOSS_FRACS                   # 0.1, 0.25, 0.5, 0.75, 0.9 of electrodes
N_DRAWS = 10
HEADLINE = 0.5
SEEDS = [1, 2, 3, 4, 5]                 # silenced / dropout conditions
RETRAIN_SEEDS = [1, 2, 3]               # grid b
LOSSES = ["electrode", "matched unit"]
ALL, RULE13 = "all units", R.RULE13
# Units per electrode, 100 filtered units: {units on the electrode: number of electrodes} (spec table).
EXPECTED_PER_ELECTRODE = {0: 119, 1: 47, 2: 25, 3: 1}

PER_ELECTRODE_CSV = ROOT / "results" / "electrode_loss_units_per_electrode.csv"
DRAWS_CSV = ROOT / "results" / "electrode_loss_draws.csv"
SUMMARY_CSV = ROOT / "results" / "electrode_loss_summary.csv"
DUPLICATES_CSV = ROOT / "results" / "electrode_loss_duplicates.csv"
SELECTION_JSON = ROOT / "results" / "electrode_loss_selection.json"
FIGURE = ROOT / "figures" / "electrode_loss.png"


# ---------------------------------------------------------------- electrodes and draws

def electrode_labels(path):
    """The 192 electrode labels of the NWB electrodes table, in table order (read-only)."""
    from pynwb import NWBHDF5IO
    with NWBHDF5IO(str(path), "r", load_namespaces=True) as io:
        return [str(x) for x in io.read().electrodes.to_dataframe()["label"]]


def unit_electrodes(labels, unit_label, pool):
    """Electrode index (into labels) of each unit in pool."""
    index = {lab: i for i, lab in enumerate(labels)}
    return np.array([index[str(unit_label[u])] for u in pool])


def per_electrode_counts(n_electrodes, elec_of_unit):
    c = collections.Counter(collections.Counter(elec_of_unit.tolist()).values())
    c[0] = n_electrodes - len(set(elec_of_unit.tolist()))
    return dict(sorted(c.items()))


def electrode_draws(n_electrodes, seed=ELECTRODE_DRAW_SEED):
    rng = np.random.default_rng(seed)
    return {f: [np.sort(rng.choice(n_electrodes, size=int(round(f * n_electrodes)), replace=False))
                for _ in range(N_DRAWS)] for f in FRACS}


def lost_by_electrode(elec_of_unit, lost_electrodes):
    """Column indices (into the pool) of every unit whose electrode is lost."""
    return np.flatnonzero(np.isin(elec_of_unit, lost_electrodes))


def matched_draws(counts, n_pool, seed):
    """counts: {f: [n lost per draw]} -> {f: [n uniform column indices]}, drawn in fraction, draw order."""
    rng = np.random.default_rng(seed)
    return {f: [np.sort(rng.choice(n_pool, size=n, replace=False)) for n in counts[f]] for f in FRACS}


def loss_sets(elec_of_unit, n_electrodes, matched_seed):
    edraws = electrode_draws(n_electrodes)
    electrode = {f: [lost_by_electrode(elec_of_unit, e) for e in edraws[f]] for f in FRACS}
    matched = matched_draws({f: [len(x) for x in electrode[f]] for f in FRACS}, len(elec_of_unit), matched_seed)
    return {"electrode": electrode, "matched unit": matched}, edraws


def setup(session, path):
    d = R.setup(session)
    labels = electrode_labels(path)
    d["n_electrodes"] = len(labels)
    d["elec"] = {v: unit_electrodes(labels, session["unit_label"], pool) for v, pool in d["pools"].items()}
    d["labels"] = labels
    d["loss"] = {}
    d["loss"][ALL], d["electrode_draws"] = loss_sets(d["elec"][ALL], len(labels), MATCHED_DRAW_SEED)
    d["loss"][RULE13], _ = loss_sets(d["elec"][RULE13], len(labels), [MATCHED_DRAW_SEED, 13])
    return d


def survivors(d, variant, loss, f, k):
    return np.setdiff1d(np.arange(len(d["pools"][variant])), d["loss"][variant][loss][f][k])


# ---------------------------------------------------------------- models

def unit_set(loss, f, k):
    return {"kind": "surviving units", "loss": loss, "loss_frac": f, "draw": k, "experiment": "electrode_loss"}


def jobs():
    return [(loss, k, s, label) for loss in LOSSES for k in range(N_DRAWS) for s in RETRAIN_SEEDS for label in R.DEEP]


def retrained_deep(label, seed, d, session, loss, k, allow_train=False):
    cols = survivors(d, ALL, loss, HEADLINE, k)
    units = d["pools"][ALL][cols]
    config = model_cache.cache_config(h1.deep_decoder(label, seed), {**h1.INPUT_SPEC, "unit_set": unit_set(loss, HEADLINE, k)},
                                      h1.target_spec(session), session["session"].split("_")[1], units,
                                      d["train"], d["val"])
    fit = (lambda: h1.deep_decoder(label, seed).fit(d["X"][ALL][:, cols], d["y"], d["train"], d["val"])) \
        if allow_train else R.must_not_train
    model, _, trained = model_cache.get_or_train(label, config, fit, h1.MODELS)
    return model, trained


def select_linear(label, d, session, loss):
    grid = per_area.WIENER_GRID if label == "Wiener" else per_area.KALMAN_GRID
    Xs = {k: d["X"][ALL][:, survivors(d, ALL, loss, HEADLINE, k)] for k in range(N_DRAWS)}

    def score(setting):
        return float(np.mean([metrics(d["y"][d["val"]], R.make_linear(label, setting, Xs[k], d, session)
                                      .predict(Xs[k], rows=d["val"]))["r2"] for k in Xs]))
    best, best_score, scores = per_area.select_with_rule10(grid, score)
    return best, best_score, len(scores)


# ---------------------------------------------------------------- scoring

def score_all(session, d):
    score = R.Scorer(session, d)
    committed = pd.read_csv(R.DRAWS_CSV)
    rows, stats, selection = [], {}, {}
    for variant in [ALL, RULE13]:
        X = d["X"][variant]
        models = {}
        for label in R.LINEAR:
            setting = dict(h1.CONFIG[label])
            setting.pop("state", None)
            models[(label, 0)] = R.make_linear(label, setting, X, d, session)
        deep = ["GRU", "GRU+dropout", "Transformer", "Transformer+dropout"] if variant == ALL else ["GRU", "GRU+dropout"]
        for label in deep:
            for s in SEEDS:
                models[(label, s)] = R.all_unit_deep(label, s, d, session, variant)
        clean = {key: score(m, X)[0] for key, m in models.items()}
        # Reproduction: clean R² as the retrain run recorded it.
        for (label, s), r2 in clean.items():
            cond = "dropout zeroed" if "+dropout" in label else "silenced zeroed"
            ref = committed[(committed.variant == variant) & (committed.decoder == label.split("+")[0])
                            & (committed.seed == s) & (committed.condition == cond)].clean_r2.unique()
            if len(ref) != 1 or abs(ref[0] - r2) > 5e-5:
                raise SystemExit(f"MISMATCH clean R² {variant} {label} seed {s}: {r2} vs {list(ref)}")
        print(f"  {variant[:7]}: clean R² reproduced for {len(clean)} models", flush=True)
        for f in FRACS:
            for loss in LOSSES:
                for k in range(N_DRAWS):
                    lost = d["loss"][variant][loss][f][k]
                    for (label, s), m in models.items():
                        for mode in (["zeroed"] if "+dropout" in label else ["zeroed", "imputed"]):
                            r2, st = score(m, R.silenced(X, lost, mode, d["train"]))
                            cond = "dropout zeroed" if "+dropout" in label else f"silenced {mode}"
                            base = label.split("+")[0]
                            rows.append({"variant": variant, "loss": loss, "decoder": base, "seed": s, "loss_frac": f,
                                         "draw": k, "n_lost": len(lost), "condition": cond, "r2": r2,
                                         "clean_r2": clean[(label, s)], "kept": r2 / clean[(label, s)]})
                            if f == HEADLINE:
                                stats[(variant, loss, base, s, k, cond)] = st
            print(f"  {variant[:7]} {f:.2f}: silenced scored", flush=True)
        if variant != ALL:
            continue
        for loss in LOSSES:
            for label in R.LINEAR:
                setting, val_score, n_scored = select_linear(label, d, session, loss)
                selection[f"{loss} | {label} | {HEADLINE}"] = {"setting": setting, "mean_val_r2": val_score,
                                                               "n_settings_scored": n_scored}
                print(f"  {loss} {label}: selected {setting} (mean val R² {val_score:.3f})", flush=True)
            for k in range(N_DRAWS):
                cols = survivors(d, ALL, loss, HEADLINE, k)
                n_lost = len(d["loss"][ALL][loss][HEADLINE][k])
                fitted = [((label, 0), R.make_linear(label, selection[f"{loss} | {label} | {HEADLINE}"]["setting"],
                                                     X[:, cols], d, session)) for label in R.LINEAR]
                fitted += [((label, s), retrained_deep(label, s, d, session, loss, k)[0])
                           for label in R.DEEP for s in RETRAIN_SEEDS]
                for (label, s), m in fitted:
                    r2, st = score(m, X[:, cols])
                    rows.append({"variant": ALL, "loss": loss, "decoder": label, "seed": s, "loss_frac": HEADLINE,
                                 "draw": k, "n_lost": n_lost, "condition": "retrained", "r2": r2,
                                 "clean_r2": clean[(label, s)], "kept": r2 / clean[(label, s)]})
                    stats[(ALL, loss, label, s, k, "retrained")] = st
            print(f"  {loss}: retrained scored", flush=True)
    return pd.DataFrame(rows), stats, selection


# ---------------------------------------------------------------- summaries

def paired_diff(A, B):
    """A - B (Series indexed by seed, draw): mean and SE as channel_loss_random's compare."""
    diff = (A - B).dropna()
    seeds = diff.index.get_level_values(0).unique()
    n_draws = diff.index.get_level_values(1).nunique()
    if len(seeds) > 1:
        per_seed = diff.groupby(level=0).mean()
        se = np.sqrt(diff.groupby(level=0).var(ddof=1).mean() / n_draws + per_seed.var(ddof=1) / len(seeds))
    else:
        se = diff.std(ddof=1) / np.sqrt(len(diff))
    return float(diff.mean()), float(se)


def series(g, loss, cond, seeds=None):
    h = g[(g.loss == loss) & (g.condition == cond)]
    if seeds is not None:
        h = h[h.seed.isin(seeds)]
    return h.set_index(["seed", "draw"]).r2


def ci(stats, counts, key_a, key_b, seeds, draws):
    def boot(key):
        variant, loss, decoder, cond = key
        return np.mean([bootstrap.r2_from_counts(stats[(variant, loss, decoder, s, k, cond)], counts)
                        for s in seeds for k in draws], axis=0)
    lo, hi = bootstrap.percentile_ci(boot(key_a) - boot(key_b))
    return json.dumps([round(lo, 4), round(hi, 4)])


def summarize(df, stats, counts):
    out = []
    for (variant, decoder, f), g in df.groupby(["variant", "decoder", "loss_frac"]):
        linear = decoder in R.LINEAR
        row = {"variant": variant, "decoder": decoder, "loss_frac": f, "n_draws": g.draw.nunique()}
        for loss in LOSSES:
            n = g[g.loss == loss].groupby("draw").n_lost.first()
            row[f"{loss} units lost mean"], row[f"{loss} units lost range"] = n.mean(), f"{n.min()}-{n.max()}"
        conds = [c for c in ["silenced zeroed", "silenced imputed", "dropout zeroed", "retrained"] if c in set(g.condition)]
        for cond in conds:
            for loss in LOSSES:
                h = g[(g.loss == loss) & (g.condition == cond)]
                row[f"r2 {loss} {cond}"], row[f"kept {loss} {cond}"] = h.r2.mean(), h.kept.mean()
            seeds = None if cond != "retrained" else ([0] if linear else RETRAIN_SEEDS)
            diff, se = paired_diff(series(g, "electrode", cond, seeds), series(g, "matched unit", cond, seeds))
            row[f"electrode - matched {cond}"], row[f"electrode - matched {cond} 2se"] = diff, 2 * se
        if "retrained" in conds:
            rs = [0] if linear else RETRAIN_SEEDS
            for loss in LOSSES:
                for other in ["silenced zeroed"] + (["dropout zeroed"] if "dropout zeroed" in conds else []):
                    diff, se = paired_diff(series(g, loss, "retrained", rs), series(g, loss, other, rs))
                    row[f"{loss}: retrained - {other}"], row[f"{loss}: retrained - {other} 2se"] = diff, 2 * se
                if "dropout zeroed" in conds:
                    gap, gap2se = row[f"{loss}: retrained - silenced zeroed"], row[f"{loss}: retrained - silenced zeroed 2se"]
                    closed = (series(g, loss, "dropout zeroed", rs).mean() - series(g, loss, "silenced zeroed", rs).mean()) / gap
                    row[f"{loss}: gap closed by dropout"] = closed if gap > gap2se else None
        if f == HEADLINE:
            draws = list(range(N_DRAWS))
            for cond in conds:
                seeds = [0] if linear else (RETRAIN_SEEDS if cond == "retrained" else SEEDS)
                row[f"electrode - matched {cond} trial CI"] = ci(stats, counts, (variant, "electrode", decoder, cond),
                                                                 (variant, "matched unit", decoder, cond), seeds, draws)
            if "retrained" in conds:
                rs = [0] if linear else RETRAIN_SEEDS
                for loss in LOSSES:
                    for other in ["silenced zeroed"] + (["dropout zeroed"] if "dropout zeroed" in conds else []):
                        row[f"{loss}: retrained - {other} trial CI"] = ci(stats, counts, (variant, loss, decoder, "retrained"),
                                                                          (variant, loss, decoder, other), rs, draws)
        out.append(row)
    return pd.DataFrame(out)


def duplicate_survival(d, session):
    """Per fraction and draw: duplicate pairs with exactly one member lost / with at least one lost."""
    pairs = [p["units"] for p in json.loads(R.SYNCHRONY_JSON.read_text())["flagged_pairs"] if p["flag"] == "duplicate"]
    pool = d["pools"][ALL]
    rows = []
    for loss in LOSSES:
        for f in FRACS:
            for k in range(N_DRAWS):
                lost = set(pool[d["loss"][ALL][loss][f][k]].tolist())
                hit = [(u in lost) + (v in lost) for u, v in pairs]
                rows.append({"loss": loss, "loss_frac": f, "draw": k, "pairs_one_lost": sum(h == 1 for h in hit),
                             "pairs_both_lost": sum(h == 2 for h in hit), "pairs_any_lost": sum(h >= 1 for h in hit),
                             "independent_expectation_one_given_any": 2 * (1 - f) / (2 - f)})
    return pd.DataFrame(rows)


def figure(df):
    import matplotlib.pyplot as plt
    import figure_style as st
    st.apply()
    fig, axes = plt.subplots(2, 4, figsize=(11, 5.6), sharey=True)
    conds = [("silenced zeroed", "-", "silenced, zeroed"), ("silenced imputed", ":", "silenced, imputed"),
             ("dropout zeroed", "--", "dropout-trained, zeroed")]
    a = df[df.variant == ALL]
    for j, decoder in enumerate(["GRU", "Transformer", "Wiener", "Kalman"]):
        c = st.color(decoder)
        ax = axes[0, j]
        for cond, ls, label in conds:
            for loss, color in [("electrode", c), ("matched unit", st.NEUTRAL)]:
                g = a[(a.decoder == decoder) & (a.condition == cond) & (a.loss == loss)]
                if g.empty:
                    continue
                m = g.groupby("loss_frac").kept.mean()
                ax.plot(m.index * 100, m.values, ls, color=color, lw=1.6, marker="o", ms=3,
                        label=f"{label} ({'electrode' if loss == 'electrode' else 'matched units'})")
        for loss, color in [("electrode", c), ("matched unit", st.NEUTRAL)]:
            g = a[(a.decoder == decoder) & (a.condition == "retrained") & (a.loss == loss)]
            ax.plot([50], [g.kept.mean()], "*", color=st.INK if loss == "electrode" else st.MUTED, ms=9,
                    label=f"retrained at 50% ({'electrode' if loss == 'electrode' else 'matched units'})")
        ax.set_title(decoder)
        ax.set_xlabel("Electrodes lost (%)")
        ax.set_xticks([10, 25, 50, 75, 90])
        ax = axes[1, j]
        for cond, marker in [("silenced zeroed", "o"), ("dropout zeroed", "s")]:
            g = a[(a.decoder == decoder) & (a.condition == cond)]
            if g.empty:
                continue
            m = g.groupby(["loss", "loss_frac", "draw"]).agg(kept=("kept", "mean"), n=("n_lost", "first")).reset_index()
            for loss, color in [("electrode", c), ("matched unit", st.NEUTRAL)]:
                h = m[m.loss == loss]
                ax.scatter(h.n, h.kept, s=9, marker=marker, color=color, alpha=0.75, lw=0,
                           label=f"{cond.replace('silenced ', '')} ({'electrode' if loss == 'electrode' else 'matched units'})")
        ax.set_xlabel("Units lost (%), per draw")
    axes[0, 0].set_ylabel("Kept fraction of the\noriginal all-unit clean R²")
    axes[1, 0].set_ylabel("Kept fraction (seed mean)")
    axes[0, 0].legend(loc="lower left", fontsize=5.6)
    axes[1, 0].legend(loc="lower left", fontsize=5.6)
    st.footer(fig, "Monkey M, day 0; descriptive. Top: against electrodes lost (192-electrode pool; colour = electrode loss, "
                   "grey = the same number of units lost at random, paired by draw); stars: retrained on survivors at 50% "
                   "(deep seeds 1-3). Bottom: per draw against units lost. Kept fraction divides by the same decoder's "
                   "original all-unit clean R² (seed-matched).")
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig(FIGURE)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-only", action="store_true")
    args = ap.parse_args()
    from data import get_session, list_sessions
    path = list_sessions().path[0]
    session = get_session(path)
    if args.train_only:
        start_run([])
        d = setup(session, path)
        todo = jobs()
        print(f"{len(todo)} retrained deep models", flush=True)
        for i, (loss, k, s, label) in enumerate(todo):
            t0 = time.time()
            _, trained = retrained_deep(label, s, d, session, loss, k, allow_train=True)
            print(f"  [{i + 1}/{len(todo)}] {label} {loss} draw {k} seed {s}: "
                  f"{'trained' if trained else 'cached'} ({time.time() - t0:.0f} s)", flush=True)
        return
    start_run([PER_ELECTRODE_CSV, DRAWS_CSV, SUMMARY_CSV, DUPLICATES_CSV, SELECTION_JSON, FIGURE])
    d = setup(session, path)
    counts = per_electrode_counts(d["n_electrodes"], d["elec"][ALL])
    if counts != EXPECTED_PER_ELECTRODE:
        raise SystemExit(f"units-per-electrode table differs from the spec: {counts}")
    table = pd.DataFrame([{"pool": v, "units_on_electrode": n, "electrodes": c}
                          for v in [ALL, RULE13] for n, c in per_electrode_counts(d["n_electrodes"], d["elec"][v]).items()])
    print(table.to_string(index=False), flush=True)
    df, stats, selection = score_all(session, d)
    resample = bootstrap.resample_counts(len(R.Scorer(session, d).bins), bootstrap.N_RESAMPLES)
    summary = summarize(df, stats, resample)
    dups = duplicate_survival(d, session)
    table.to_csv(PER_ELECTRODE_CSV, index=False)
    df.to_csv(DRAWS_CSV, index=False)
    summary.to_csv(SUMMARY_CSV, index=False)
    dups.to_csv(DUPLICATES_CSV, index=False)
    SELECTION_JSON.write_text(json.dumps(selection, indent=2, default=float) + "\n")
    figure(df)
    print("clean R² reproduced; saved outputs")


if __name__ == "__main__":
    main()
