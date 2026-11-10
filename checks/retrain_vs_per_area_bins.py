"""Whole-array reference for the retrain run, on matching bins (DESCRIPTIVE; Willa, 2026-11-10).

The 2026-11-10 report set item 13's per-area models (results/per_area_effects.csv, "all" subset)
next to the retrain run (results/channel_loss_retrain_draws.csv). Item 13's primary metric is bins
with true speed > 10 cm/s; the retrain run scores all test bins. Item 13 also predicts over the
whole session, while the retrain run starts 500 bins before the test block; and the report divided
item 13's R² by the retrain run's all-bin clean R².

This check rescores both sets of cached models on the same footing, monkey M day 0, test block:
  - bin sets: all test bins, and test bins with true speed > 10 cm/s;
  - prediction: full session (item 13) and 500-bin warm start (channel_loss_random / retrain);
  - kept fraction = R² / the same decoder's all-unit (Experiment A) clean R², seed-matched,
    on the same bin set and prediction method.
Models: item 13's unthinned M1 (all 34 M1 units: the whole PMd array lost) and its 10 unthinned
34-unit PMd draws (M1 lost; 34 of 66 PMd units), linear decoders refit with item 13's rule-10
selection; the retrain run's retrained models at every loss fraction (all-unit pool).
Gates before anything is written:
  (1) item 13's committed unmatched means reproduce (full session, both bin sets) within 1e-4;
  (2) the retrain run's committed retrained R² reproduce (warm start, all bins) within 5e-5.
No model is trained (a cache miss raises). Read-only apart from the output JSON.
Rule 13: item 13 has no without-duplicates models (its PMd draws may include duplicate units);
stated as a gap, not computed.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "experiments"))
sys.path.insert(0, str(REPO))
import channel_loss_random as h1
import channel_loss_retrain as R
import model_cache
import per_area
import unit_sets as unit_sets_module
from common import metrics
from data import get_session, list_sessions
from decoders import causal_gaussian_smooth

OUT = REPO / "checks" / "retrain_vs_per_area_bins.json"
SEEDS = [1, 2, 3, 4, 5]


def no_training():
    raise AssertionError("cache miss: this check never trains")


def main():
    session = get_session(list_sessions().path[0])
    d = R.setup(session)
    y, train, val, test = d["y"], d["train"], d["val"], d["test"]
    speed = np.linalg.norm(y, axis=1)
    s0 = max(0, np.flatnonzero(test)[0] - h1.WARMUP_BINS)
    ts = test[s0:]
    moving = speed[test] > per_area.MOVING
    subsets = {"all": np.ones(test.sum(), bool), "moving_above_10cms": moving}

    def score(model, X):
        """{(method, subset): R²} on the test block."""
        full = model.predict(X)[test]
        warm = model.predict(X[s0:], rows=ts)
        out = {}
        for method, pred in [("full session", full), ("warm start", warm)]:
            for name, m in subsets.items():
                out[(method, name)] = metrics(y[test][m], pred[m])["r2"]
        return out

    rows = []

    def add(source, decoder, seed, unit_set, loss, draw, scores):
        for (method, subset), r2 in scores.items():
            rows.append({"source": source, "decoder": decoder, "seed": seed, "unit_set": unit_set, "loss_frac": loss,
                         "draw": draw, "method": method, "subset": subset, "r2": r2})

    # All-unit (Experiment A) clean models: the denominators.
    X = d["X"]["all units"]
    for label in R.LINEAR:
        setting = dict(h1.CONFIG[label])
        setting.pop("state", None)
        add("experiment A", label, 0, "all 100 units", 0.0, -1, score(R.make_linear(label, setting, X, d, session), X))
    for label in R.DEEP:
        for s in SEEDS:
            add("experiment A", label, s, "all 100 units", 0.0, -1, score(R.all_unit_deep(label, s, d, session, "all units"), X))
    print("denominators scored", flush=True)

    # Item 13: unthinned M1 alone and the 10 unthinned PMd draws.
    sets = unit_sets_module.unit_sets(session)
    item13 = {"M1 alone (34)": [(-1, sets["M1"], {"kind": "unthinned", "area": "M1"})]}
    item13["PMd draws (34 of 66)"] = [(j, u, {"kind": "unthinned", "area": "PMd", "draw": j})
                                      for j, u in enumerate(sets["pmd_unmatched"][:unit_sets_module.N_DRAWS])]
    for name, members in item13.items():
        for j, units, spec in members:
            F = causal_gaussian_smooth(session["spikes"][:, units], h1.SMOOTH_SD_BINS)
            for label in R.LINEAR:
                model, _, _ = per_area.fit_linear(label, F, y, train, val, session)
                add("item 13", label, 0, name, -1.0, j, score(model, F))
            for label in R.DEEP:
                for s in SEEDS:
                    decoder = h1.deep_decoder(label, s)
                    config = model_cache.cache_config(decoder, {**h1.INPUT_SPEC, "unit_set": spec}, h1.target_spec(session),
                                                      session["session"].split("_")[1], units, train, val)
                    model, _, _ = model_cache.get_or_train(label, config, no_training, h1.MODELS)
                    add("item 13", label, s, name, -1.0, j, score(model, F))
        print(f"{name} scored", flush=True)

    # Retrain run: retrained models at every fraction (all-unit pool).
    for p, (draws, seeds) in R.GRID.items():
        sel = json.loads(R.SELECTION_JSON.read_text())
        for k in draws:
            cols = R.survivors(d, "all units", p, k)
            Xs = X[:, cols]
            for label in R.LINEAR:
                setting = sel[f"all units | {label} | {p}"]["setting"]
                add("retrain", label, 0, "random survivors", p, k, score(R.make_linear(label, setting, Xs, d, session), Xs))
            for label in R.DEEP:
                for s in seeds:
                    model, _ = R.retrained_deep(label, s, d, session, "all units", p, k)
                    add("retrain", label, s, "random survivors", p, k, score(model, Xs))
        print(f"retrain loss {p} scored", flush=True)

    df = pd.DataFrame(rows)

    # Gate 1: item 13's committed unmatched means (full session).
    eff = pd.read_csv(REPO / "results" / "per_area_effects.csv")
    worst1 = 0.0
    for _, e in eff.iterrows():
        sel = df[(df.source == "item 13") & (df.decoder == e.decoder) & (df.subset == e.subset) & (df.method == "full session")]
        m1 = sel[sel.unit_set == "M1 alone (34)"].r2.mean()
        pmd = sel[sel.unit_set == "PMd draws (34 of 66)"].r2.mean()
        worst1 = max(worst1, abs(m1 - e.unmatched_m1_mean), abs(pmd - e.unmatched_pmd_mean))
    if worst1 > 1e-4:
        raise SystemExit(f"GATE 1 FAILED: item 13 means differ by {worst1:.2e}")
    # Gate 2: the retrain run's committed retrained R² (warm start, all bins).
    committed = pd.read_csv(R.DRAWS_CSV)
    committed = committed[(committed.variant == "all units") & (committed.condition == "retrained")]
    mine = df[(df.source == "retrain") & (df.method == "warm start") & (df.subset == "all")]
    merged = committed.merge(mine, on=["decoder", "seed", "loss_frac", "draw"], suffixes=("_c", "_m"))
    if len(merged) != len(committed):
        raise SystemExit(f"GATE 2 FAILED: {len(merged)} of {len(committed)} retrained rows matched")
    worst2 = float(np.max(np.abs(merged.r2_c - merged.r2_m)))
    if worst2 > 5e-5:
        raise SystemExit(f"GATE 2 FAILED: retrained R² differ by {worst2:.2e}")
    print(f"gates passed (item 13 max diff {worst1:.1e}; retrain max diff {worst2:.1e})", flush=True)

    # Kept fraction: seed-matched all-unit clean R², same method and bin set.
    den = df[df.source == "experiment A"].set_index(["decoder", "seed", "method", "subset"]).r2
    df["kept"] = [r.r2 / den[(r.decoder, r.seed, r.method, r.subset)] for r in df.itertuples()]

    summary = {}
    for (method, subset), g in df[df.source != "experiment A"].groupby(["method", "subset"]):
        block = {}
        for decoder in R.DEEP + R.LINEAR:
            dd = g[g.decoder == decoder]
            entry = {"clean_r2": float(den.xs((decoder, method, subset), level=["decoder", "method", "subset"]).mean())}
            for name in ["M1 alone (34)", "PMd draws (34 of 66)"]:
                x = dd[dd.unit_set == name]
                entry[name] = {"r2": round(float(x.r2.mean()), 4), "kept": round(float(x.kept.mean()), 4)}
            for p in R.GRID:
                x = dd[np.isclose(dd.loss_frac.astype(float), p)]
                entry[f"retrained, random {int(round(100 * p))}% lost ({int(round(100 * (1 - p)))} units left)"] = {
                    "r2": round(float(x.r2.mean()), 4), "kept": round(float(x.kept.mean()), 4)}
            block[decoder] = entry
        summary[f"{subset} | {method}"] = block
    method_gap = df.pivot_table(index=["source", "decoder", "seed", "unit_set", "loss_frac", "draw", "subset"],
                                columns="method", values="r2", dropna=False)
    gap = float(np.nanmax(np.abs(method_gap["full session"] - method_gap["warm start"])))
    OUT.write_text(json.dumps({
        "descriptive": True,
        "note": "kept = R² / same decoder's Experiment A all-unit clean R² (seed-matched), same bins and method; "
                "item 13 linear decoders re-selected by item 13's rule; retrained linear by the retrain run's per-fraction selection",
        "gates": {"item13_unmatched_means_max_abs_diff": worst1, "retrain_committed_max_abs_diff": worst2},
        "max_abs_r2_difference_full_session_vs_warm_start": gap,
        "rule13": "not computed: item 13 has no without-duplicates per-area models",
        "results": summary}, indent=2) + "\n")
    print(f"max |full session - warm start| R² difference: {gap:.4f}")
    print(f"saved {OUT.relative_to(REPO)}")


if __name__ == "__main__":
    main()
