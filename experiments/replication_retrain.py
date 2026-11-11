"""Retraining on surviving units: replication on monkeys C and T (descriptive).
Frozen spec: docs/specs/replication-retrain-v1.md.

Per monkey (item 15's sessions, splits, sizes and cached models): 50% random unit loss on item 15's
10 H1 draws; zeroed, imputed and channel dropout 0.5 from item 15's cached models, and decoders
retrained on the survivors (GRU and Transformer seeds 1-3; Wiener and Kalman re-selected once per
fraction with rule 10). Every condition on seeds 1-3, paired. "Replicates" in a monkey if, for both
deep decoders, retrained - dropout and dropout - zeroed (R²) each have a joint trial x draw interval
above 0. Rule 13: GRU only on the deduplicated units. Monkey M's gap-closed share is recomputed with
the same interval from its cached retrain-run models (POST HOC for M).

Usage:
  python experiments/replication_retrain.py --train-only   # train the 180 retrained GRUs/Transformers
  python experiments/replication_retrain.py                # score (every model must be cached)
"""
import argparse
import json
import time

import numpy as np
import pandas as pd

import bootstrap
import channel_corruption as C
import channel_loss_random as h1
import channel_loss_retrain as R
import model_cache
import per_area
import replication as rep
from common import ROOT, metrics, split_trials, start_run
from data import get_session
from decoders import active_units, causal_gaussian_smooth

MONKEYS = ["sub-C", "sub-T"]
ALL, RULE13 = "all units", "without duplicates (rule 13)"
SEEDS = [1, 2, 3]
F = 0.5
DEEP = ["GRU", "Transformer"]
TOL = 5e-5

DRAWS_CSV = ROOT / "results" / "replication_retrain_draws.csv"
SUMMARY_CSV = ROOT / "results" / "replication_retrain_summary.csv"
SELECTION_JSON = ROOT / "results" / "replication_retrain_selection.json"
FIGURE = ROOT / "figures" / "replication_retrain.png"


# ---------------------------------------------------------------- setup

def item15_sizes(sub):
    rows = pd.read_csv(rep.OUT_CSV)
    g = rows[(rows.monkey == sub) & (rows.variant == ALL)]
    return {k: int(g[g.quantity == f"selection {k}"].value.iloc[0]) for k in DEEP}


def setup(sub):
    selection = json.loads(rep.SELECTION.read_text())
    synchrony = json.loads(rep.SYNCHRONY.read_text())
    path = ROOT / "data" / selection[sub]["chosen"]["file"]
    session = get_session(path)
    train, val, test = split_trials(session["trial_ids"])
    rates = session["spikes"][train].mean(0) / session["bin_size"]
    pairs = [p["units"] for p in synchrony[sub]["flagged_pairs"] if p["flag"] == "duplicate"]
    drop = rep.cluster_drop(pairs, rates)
    base = active_units(session["spikes"], train, session["bin_size"], h1.MIN_RATE_HZ)
    keep = {ALL: base.copy()}
    dedup = base.copy()
    dedup[drop] = False
    keep[RULE13] = dedup
    pools = {v: np.flatnonzero(m) for v, m in keep.items()}
    X = {v: causal_gaussian_smooth(session["spikes"][:, m], h1.SMOOTH_SD_BINS) for v, m in keep.items()}
    draws = {}
    for v, pool in pools.items():
        rng = np.random.default_rng(h1.DRAW_SEED)            # item 15's H1 draws: fraction by fraction
        draws[v] = {p: [rng.choice(len(pool), size=int(round(p * len(pool))), replace=False) for _ in range(h1.N_DRAWS)]
                    for p in h1.LOSS_FRACS}
    return session, {"y": session["velocity"], "train": train, "val": val, "test": test, "keep": keep, "pools": pools,
                     "X": X, "draws": draws, "drop": drop, "sizes": item15_sizes(sub), "sub": sub}


def survivors(d, variant, k):
    return np.setdiff1d(np.arange(len(d["pools"][variant])), d["draws"][variant][F][k])


def base_model(label, seed, d, session, variant):
    """Item 15's cached model (GRU, GRU+dropout, Transformer, Transformer+dropout); never trains."""
    kind = label.split("+")[0]
    decoder = rep.make_deep(kind, d["sizes"][kind], seed, h1.TRAIN_DROPOUT if label.endswith("+dropout") else 0.0, False)
    config = model_cache.cache_config(decoder, h1.INPUT_SPEC, h1.target_spec(session), session["session"].split("_")[1],
                                      d["keep"][variant], d["train"], d["val"])
    return model_cache.get_or_train(label, config, R.must_not_train, h1.MODELS)[0]


def unit_set(d, variant, k):
    spec = {"kind": "surviving units", "loss_frac": F, "draw": k, "experiment": "replication_retrain", "monkey": d["sub"]}
    if variant == RULE13:
        spec.update({"deduplicated": True, "dropped_hash": model_cache.index_hash(np.array(d["drop"]))})
    return spec


def retrained_request(label, seed, d, session, variant, k):
    cols = survivors(d, variant, k)
    decoder = rep.make_deep(label, d["sizes"][label], seed, 0.0, False)
    return model_cache.cache_config(decoder, {**h1.INPUT_SPEC, "unit_set": unit_set(d, variant, k)},
                                    h1.target_spec(session), session["session"].split("_")[1], d["pools"][variant][cols],
                                    d["train"], d["val"]), cols


def retrained(label, seed, d, session, variant, k, allow_train=False):
    config, cols = retrained_request(label, seed, d, session, variant, k)
    fit = (lambda: rep.make_deep(label, d["sizes"][label], seed, 0.0, False).fit(
        d["X"][variant][:, cols], d["y"], d["train"], d["val"])) if allow_train else R.must_not_train
    return model_cache.get_or_train(label, config, fit, h1.MODELS)


def requests():
    out = {}
    for sub in MONKEYS:
        session, d = setup(sub)
        for variant, labels in [(ALL, DEEP), (RULE13, ["GRU"])]:
            for label in labels:
                for k in range(h1.N_DRAWS):
                    for s in SEEDS:
                        out[(sub, variant, label, k, s)] = retrained_request(label, s, d, session, variant, k)[0]
    return out


# ---------------------------------------------------------------- scoring

def item15_gate(sub, session, d, variant, models, check):
    """Item 15's committed H1 kept-fraction differences and clean R² (seeds 1-5), reproduced."""
    rows = pd.read_csv(rep.OUT_CSV)
    g = rows[(rows.monkey == sub) & (rows.variant == variant)]
    X = d["X"][variant]
    test = d["test"]
    s0 = max(0, np.flatnonzero(test)[0] - h1.WARMUP_BINS)
    Xs, ts = X[s0:], test[s0:]
    draw_rows = []
    for (name, s), m in models.items():
        draw_rows.append({"decoder": name, "seed": s, "mode": "zeroed", "loss_frac": 0.0, "draw": 0,
                          "r2": metrics(d["y"][test], m.predict(Xs, rows=ts))["r2"]})
        for k, units in enumerate(d["draws"][variant][F]):
            Xd = Xs.copy()
            Xd[:, units] = 0.0
            draw_rows.append({"decoder": name, "seed": s, "mode": "zeroed", "loss_frac": F, "draw": k,
                              "r2": metrics(d["y"][test], m.predict(Xd, rows=ts))["r2"]})
    for c in h1.compare_with_reference(draw_rows, h1.H1_MODE, "kept"):
        ref = float(g[g.quantity == f"H1 kept fraction {c['decoder']} - Kalman"].value.iloc[0])
        check(f"{sub} {variant} item-15 H1 kept {c['decoder']} - Kalman", c["difference"], ref, 6e-5)
    import uncertainty_bootstrap as ub
    trials = ub.TestTrials(session, test)
    bins = trials.bins(np.ones(len(d["y"]), bool))
    counts = bootstrap.resample_counts(len(trials.ids), bootstrap.N_RESAMPLES)
    for name in ["Wiener", "Kalman", "GRU", "Transformer", "GRU+dropout", "Transformer+dropout"]:
        seeds = [0] if name in ("Wiener", "Kalman") else [1, 2, 3, 4, 5]
        stats = [bootstrap.trial_stats(d["y"], models[(name, s)].predict(X), bins) for s in seeds]
        point, _ = bootstrap.interval(stats, counts)
        ref = float(g[g.quantity == f"clean test R² {name}"].value.iloc[0])
        check(f"{sub} {variant} item-15 clean {name}", point, ref, TOL)


def linear_models(d, session, variant, X):
    rows = pd.read_csv(rep.OUT_CSV)
    g = rows[(rows.monkey == d["sub"]) & (rows.variant == ALL)]
    out = {}
    for label in ["Wiener", "Kalman"]:
        setting = json.loads(g[g.quantity == f"selection {label}"].note.iloc[0])
        out[(label, 0)] = R.make_linear(label, setting, X, d, session)
    return out


def select_linear(label, d, session, variant):
    grid = per_area.WIENER_GRID if label == "Wiener" else per_area.KALMAN_GRID
    Xs = {k: d["X"][variant][:, survivors(d, variant, k)] for k in range(h1.N_DRAWS)}

    def score(setting):
        return float(np.mean([metrics(d["y"][d["val"]], R.make_linear(label, setting, Xs[k], d, session)
                                         .predict(Xs[k], rows=d["val"]))["r2"] for k in Xs]))
    best, best_score, scores = per_area.select_with_rule10(grid, score)
    return best, best_score, len(scores)


def score_monkey(sub, check):
    session, d = setup(sub)
    score = R.Scorer(session, d)
    rows, stats, selection = [], {}, {}

    def add(variant, label, s, k, cond, r2, st, clean):
        rows.append({"monkey": sub, "variant": variant, "decoder": label, "seed": s, "loss_frac": F, "draw": k,
                     "condition": cond, "r2": r2, "clean_r2": clean, "kept": r2 / clean})
        stats[(sub, variant, label, s, k, cond)] = st

    for variant in [ALL, RULE13]:
        X = d["X"][variant]
        labels = ["GRU", "GRU+dropout", "Transformer", "Transformer+dropout"]
        models = {(lab, s): base_model(lab, s, d, session, variant) for lab in labels for s in [1, 2, 3, 4, 5]}
        models.update(linear_models(d, session, variant, X))
        item15_gate(sub, session, d, variant, models, check)
        use = {key: m for key, m in models.items() if key[1] in [0] + SEEDS}
        if variant == RULE13:
            use = {key: m for key, m in use.items() if key[0] in ("GRU", "GRU+dropout")}
        clean = {}
        for key, m in use.items():
            r2, st = score(m, X)
            clean[key] = r2
            stats[(sub, variant, key[0], key[1], None, "clean")] = st
        for k in range(h1.N_DRAWS):
            lost = d["draws"][variant][F][k]
            for (label, s), m in use.items():
                for mode in (["zeroed"] if "+dropout" in label else ["zeroed", "imputed"]):
                    r2, st = score(m, R.silenced(X, lost, mode, d["train"]))
                    cond = "dropout zeroed" if "+dropout" in label else mode
                    add(variant, label.split("+")[0], s, k, cond, r2, st, clean[(label, s)])
        if variant == ALL:
            for label in ["Wiener", "Kalman"]:
                setting, val_score, n = select_linear(label, d, session, variant)
                selection[f"{sub} | {variant} | {label} | {F}"] = {"setting": setting, "mean_val_r2": val_score,
                                                                   "n_settings_scored": n}
        for k in range(h1.N_DRAWS):
            cols = survivors(d, variant, k)
            fitted = []
            if variant == ALL:
                fitted += [((label, 0), R.make_linear(label, selection[f"{sub} | {variant} | {label} | {F}"]["setting"],
                                                      X[:, cols], d, session)) for label in ["Wiener", "Kalman"]]
            for label in (DEEP if variant == ALL else ["GRU"]):
                for s in SEEDS:
                    fitted.append(((label, s), retrained(label, s, d, session, variant, k)[0]))
            for (label, s), m in fitted:
                r2, st = score(m, X[:, cols])
                add(variant, label, s, k, "retrained", r2, st, clean[(label, s)])
        print(f"  {sub} {variant[:7]}: scored", flush=True)
    return rows, stats, selection, len(score.bins)


def score_m(check):
    """Monkey M's retrain-run models at 50%, seeds 1-3 (POST HOC for M): zeroed, dropout, retrained."""
    from data import list_sessions
    session = get_session(list_sessions().path[0])
    d = R.setup(session)
    score = R.Scorer(session, d)
    committed = pd.read_csv(R.DRAWS_CSV)
    rows, stats = [], {}
    for variant in [ALL, RULE13]:
        X = d["X"][variant]
        labels = DEEP if variant == ALL else ["GRU"]
        for label in labels:
            for s in SEEDS:
                for name, cond in [(label, "zeroed"), (label + "+dropout", "dropout zeroed")]:
                    m = R.all_unit_deep(name, s, d, session, variant)
                    clean = score(m, X)[0]
                    stats[("M", variant, label, s, None, "clean" if cond == "zeroed" else "clean dropout")] = score(m, X)[1]
                    for k in range(h1.N_DRAWS):
                        r2, st = score(m, R.silenced(X, d["draws"][variant][F][k], "zeroed", d["train"]))
                        ref = committed[(committed.variant == variant) & (committed.decoder == label) & (committed.seed == s)
                                        & (committed.loss_frac == F) & (committed.draw == k)
                                        & (committed.condition == ("silenced zeroed" if cond == "zeroed" else cond))].r2
                        check(f"M {variant} {name} {s} {k}", r2, float(ref.iloc[0]), TOL)
                        rows.append({"monkey": "M (post hoc)", "variant": variant, "decoder": label, "seed": s,
                                     "loss_frac": F, "draw": k, "condition": cond, "r2": r2, "clean_r2": clean,
                                     "kept": r2 / clean})
                        stats[("M", variant, label, s, k, cond)] = st
                for k in range(h1.N_DRAWS):
                    m, _ = R.retrained_deep(label, s, d, session, variant, F, k)
                    cols = R.survivors(d, variant, F, k)
                    r2, st = score(m, X[:, cols])
                    ref = committed[(committed.variant == variant) & (committed.decoder == label) & (committed.seed == s)
                                    & (committed.loss_frac == F) & (committed.draw == k) & (committed.condition == "retrained")].r2
                    check(f"M {variant} {label} {s} {k} retrained", r2, float(ref.iloc[0]), TOL)
                    rows.append({"monkey": "M (post hoc)", "variant": variant, "decoder": label, "seed": s, "loss_frac": F,
                                 "draw": k, "condition": "retrained", "r2": r2, "clean_r2": None, "kept": None})
                    stats[("M", variant, label, s, k, "retrained")] = st
        print(f"  M {variant[:7]}: scored (post hoc)", flush=True)
    return rows, stats, len(score.bins)


# ---------------------------------------------------------------- comparisons

def joint(stats, n_trials, key_a, key_b, seeds, draws):
    """[S, K, B] paired differences a - b, and the shared draw resample."""
    counts = bootstrap.resample_counts(n_trials, bootstrap.N_RESAMPLES)
    once = np.ones((1, n_trials))
    diff = np.array([[bootstrap.r2_from_counts(stats[key_a(s, k)], counts) - bootstrap.r2_from_counts(stats[key_b(s, k)], counts)
                      for k in draws] for s in seeds])
    point = np.array([[bootstrap.r2_from_counts(stats[key_a(s, k)], once)[0] - bootstrap.r2_from_counts(stats[key_b(s, k)], once)[0]
                       for k in draws] for s in seeds])
    resample = np.random.default_rng(bootstrap.RESAMPLE_SEED + 2).integers(0, len(draws), size=(bootstrap.N_RESAMPLES, len(draws)))
    per_resample = diff[:, resample, np.arange(bootstrap.N_RESAMPLES)[:, None]].mean((0, 2))
    return point, per_resample, diff


def summarize(all_stats, n_trials):
    out = []
    for monkey, nt in n_trials.items():
        stats = all_stats[monkey]
        for variant in [ALL, RULE13]:
            for label in (DEEP if variant == ALL else ["GRU"]):
                key = lambda cond: (lambda s, k: (monkey, variant, label, s, k, cond))
                draws = list(range(h1.N_DRAWS))
                res = {}
                for name, a, b in [("retrained - dropout", "retrained", "dropout zeroed"),
                                   ("dropout - zeroed", "dropout zeroed", "zeroed"),
                                   ("retrained - zeroed", "retrained", "zeroed")]:
                    point, boot, _ = joint(stats, nt, key(a), key(b), SEEDS, draws)
                    lo, hi = bootstrap.percentile_ci(boot)
                    se = np.sqrt(point.var(1, ddof=1).mean() / point.shape[1] + point.mean(1).var(ddof=1) / point.shape[0])
                    res[name] = (float(point.mean()), lo, hi, boot)
                    out.append({"monkey": monkey, "variant": variant, "decoder": label, "quantity": name,
                                "point": float(point.mean()), "joint_low": lo, "joint_high": hi, "two_se": float(2 * se),
                                "above_0": bool(lo > 0)})
                num, den = res["dropout - zeroed"][3], res["retrained - zeroed"][3]
                ratio_point = res["dropout - zeroed"][0] / res["retrained - zeroed"][0]
                lo, hi = bootstrap.percentile_ci(num / den)
                reported = res["retrained - zeroed"][1] > 0
                out.append({"monkey": monkey, "variant": variant, "decoder": label, "quantity": "gap closed by dropout",
                            "point": ratio_point if reported else None, "joint_low": lo if reported else None,
                            "joint_high": hi if reported else None, "two_se": None, "above_0": None})
                if monkey != "M":
                    for name, a, b in [("retrained - imputed", "retrained", "imputed")]:
                        point, boot, _ = joint(stats, nt, key(a), key(b), SEEDS, draws)
                        lo, hi = bootstrap.percentile_ci(boot)
                        out.append({"monkey": monkey, "variant": variant, "decoder": label, "quantity": name,
                                    "point": float(point.mean()), "joint_low": lo, "joint_high": hi, "two_se": None,
                                    "above_0": bool(lo > 0)})
            if monkey != "M" and variant == ALL:
                for label in ["Wiener", "Kalman"]:
                    key = lambda cond: (lambda s, k: (monkey, variant, label, 0, k, cond))
                    point, boot, _ = joint(stats, nt, key("retrained"), key("zeroed"), [0], list(range(h1.N_DRAWS)))
                    lo, hi = bootstrap.percentile_ci(boot)
                    out.append({"monkey": monkey, "variant": variant, "decoder": label, "quantity": "retrained - zeroed",
                                "point": float(point.mean()), "joint_low": lo, "joint_high": hi, "two_se": None,
                                "above_0": bool(lo > 0)})
    summary = pd.DataFrame(out)
    verdict = {}
    for monkey in [m for m in n_trials if m != "M"]:
        s = summary[(summary.monkey == monkey) & (summary.variant == ALL)]
        ok = all(bool(s[(s.decoder == lab) & (s.quantity == q)].above_0.iloc[0])
                 for lab in DEEP for q in ["retrained - dropout", "dropout - zeroed"])
        r13 = summary[(summary.monkey == monkey) & (summary.variant == RULE13)]
        ok13 = all(bool(r13[(r13.decoder == "GRU") & (r13.quantity == q)].above_0.iloc[0])
                   for q in ["retrained - dropout", "dropout - zeroed"])
        verdict[monkey] = {"replicates": ok, "rule13_gru_ordering_holds": ok13}
    return summary, verdict


def figure(draws_df):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import figure_style as style
    style.apply()
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4), sharey=True)
    conds = ["zeroed", "imputed", "dropout zeroed", "retrained"]
    for ax, sub in zip(axes, MONKEYS):
        g = draws_df[(draws_df.monkey == sub) & (draws_df.variant == ALL)]
        for i, label in enumerate(["Wiener", "Kalman", "GRU", "Transformer"]):
            for j, cond in enumerate(conds):
                v = g[(g.decoder == label) & (g.condition == cond)].kept
                if len(v):
                    ax.bar(i + (j - 1.5) * 0.2, v.mean(), 0.18, color=["#8a8984", "#c9c8c3", "#2a78d6", "#0b2a57"][j],
                           label=cond if i == 2 else None)
        ax.set_xticks(range(4))
        ax.set_xticklabels(["Wiener", "Kalman", "GRU", "Transformer"])
        ax.set_title(f"{sub}: 50% random unit loss")
        ax.set_ylabel("kept fraction")
    axes[0].legend(fontsize=7)
    fig.suptitle("Retraining replication (descriptive; seeds 1-3, 10 draws)", x=0.01, ha="left")
    fig.savefig(FIGURE)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-only", action="store_true")
    args = ap.parse_args()
    if args.train_only:
        start_run([])
        n = 0
        for sub in MONKEYS:
            session, d = setup(sub)
            for variant, labels in [(ALL, DEEP), (RULE13, ["GRU"])]:
                for label in labels:
                    for k in range(h1.N_DRAWS):
                        for s in SEEDS:
                            t0 = time.time()
                            _, _, trained = retrained(label, s, d, session, variant, k, allow_train=True)
                            n += 1
                            print(f"  [{n}/180] {sub} {variant[:7]} {label} draw {k} seed {s}: "
                                  f"{'trained' if trained else 'cached'} ({time.time() - t0:.0f} s)", flush=True)
        return
    start_run([DRAWS_CSV, SUMMARY_CSV, SELECTION_JSON, FIGURE])
    t0 = time.time()
    n_checked = [0]

    def check(name, got, ref, tol):
        if abs(got - ref) > tol:
            raise SystemExit(f"MISMATCH {name}: {got} vs {ref}")
        n_checked[0] += 1

    all_rows, all_stats, n_trials, selection = [], {}, {}, {}
    for sub in MONKEYS:
        rows, stats, sel, nt = score_monkey(sub, check)
        all_rows += rows
        all_stats[sub], n_trials[sub] = stats, nt
        selection.update(sel)
    rows, stats, nt = score_m(check)
    all_rows += rows
    all_stats["M"] = {(("M",) + key[1:]): v for key, v in stats.items()}
    n_trials["M"] = nt
    print(f"all references reproduced ({n_checked[0]}); {len(all_rows)} rows ({time.time() - t0:.0f} s)", flush=True)
    summary, verdict = summarize(all_stats, n_trials)
    df = pd.DataFrame(all_rows)
    df.to_csv(DRAWS_CSV, index=False)
    summary.to_csv(SUMMARY_CSV, index=False)
    SELECTION_JSON.write_text(json.dumps({"linear": selection, "verdict": verdict, "n_trials": n_trials,
                                          "references_reproduced": n_checked[0]}, indent=2, default=float) + "\n")
    figure(df)
    k = sum(v["replicates"] for v in verdict.values())
    print(f"replicates in {k} of {len(verdict)}: {verdict}")
    print(f"saved outputs ({time.time() - t0:.0f} s)")


if __name__ == "__main__":
    main()
