"""Item 15: same-protocol replication on monkeys C and T. Spec (frozen 2026-11-09):
docs/specs/item15-replication-v1.md. Sessions from checks/item15_session_selection.json.

Per monkey (data.py, which loads these files unchanged; the session's own Experiment A split):
  1. Settings re-selected by Experiment A's procedure: Wiener and Kalman (pva) over Experiment
     A's grids with frozen rule 10 (per_area.fit_linear); GRU hidden {128, 256, 512} and
     Transformer d_model {32, 64, 128} with seed 0, rule 10 at the edges (double / halve while
     the gain >= 0.01 val R²). Every validation score is logged.
  2. Seeds 1-5 of GRU, GRU+dropout, Transformer, Transformer+dropout at the selected sizes
     (dropout: Experiment A's scheme, per-chunk rate ~U(0, 0.5), dead units zeroed); cached.
  3. Experiment A test block: clean R² per decoder (seed mean) with a trial-bootstrap CI.
  4. Testability floor: both linear >= 0.20 and every deep >= 0.30 clean test R² (seed mean);
     below it, H1 and the ranking are "not testable: decoding too weak" (numbers reported).
  5. H1, frozen rule (channel_loss_random's compare_clean_accuracy and compare_with_reference):
     50% zeroed random loss, the 10 draws drawn as channel_loss_random draws them, scored from
     500 bins before the test block (warm start).
  6. Ranking: blocked 5-fold CV (folds.py; masks as item 9): Wiener and Kalman at the selected
     settings with the held-out guard, GRU and Transformer seeds 1-5 with the excluded mask;
     "deep > linear" holds if both deep seed means exceed both linear in every fold.
  Rule 13: steps 2-6 repeated without duplicates (keep the highest-rate unit of each connected
  cluster of duplicate pairs, checks/unit_synchrony_item15.json), same settings, own models.
Outputs: results/replication.csv, results.csv rows (experiment "replication"); a run adds
models to the cache, so frozen rule 12's hook runs the suite.

Usage:  python experiments/replication.py            # both monkeys
        python experiments/replication.py --quick    # plumbing check: C only, tiny settings, scratch/quick
"""
import argparse
import collections
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import bootstrap
import channel_loss_random as h1
import folds as folds_module
import model_cache
import per_area
import uncertainty_bootstrap as ub
from common import QUICK_DIR, ROOT, log_result, metrics, quick_path, split_trials, start_run, verdict_prefix
from data import get_session
from decoders import KalmanDecoder, WienerDecoder, active_units, causal_gaussian_smooth
from decoders.rnn import GRUDecoder
from decoders.transformer import TransformerDecoder

OUT_CSV = ROOT / "results" / "replication.csv"
SELECTION = ROOT / "checks" / "item15_session_selection.json"
SYNCHRONY = ROOT / "checks" / "unit_synchrony_item15.json"
GRU_GRID, TRANSFORMER_GRID = [128, 256, 512], [32, 64, 128]
LINEAR_FLOOR, DEEP_FLOOR = 0.20, 0.30
SEEDS = [1, 2, 3, 4, 5]
RULE10_GAIN = 0.01


def cluster_drop(pairs, rates):
    """Units to drop: in each connected cluster of duplicate pairs keep the highest-rate unit."""
    parent = {}

    def find(u):
        while parent.setdefault(u, u) != u:
            u = parent[u]
        return u
    for a, b in pairs:
        parent[find(a)] = find(b)
    clusters = {}
    for u in list(parent):
        clusters.setdefault(find(u), []).append(u)
    drop = []
    for members in clusters.values():
        keep = max(members, key=lambda u: rates[u])
        drop += [u for u in members if u != keep]
    return sorted(drop)


def make_deep(kind, size, seed, dropout, quick):
    """As channel_loss_random.deep_decoder, with the size re-selected for this monkey."""
    size_key = "hidden" if kind == "GRU" else "d_model"
    config = {**h1.CONFIG[kind], size_key: size, **({"max_epochs": 2} if quick else {})}
    make = GRUDecoder if kind == "GRU" else TransformerDecoder
    return make(**config, unit_dropout=dropout, seed=seed)


def deep_model(kind, size, seed, dropout, features, velocity, train, val, session, keep, models_dir, quick, excluded=None):
    decoder = make_deep(kind, size, seed, dropout, quick)
    session_dir = session["session"].split("_")[1]
    config = model_cache.cache_config(decoder, h1.INPUT_SPEC, h1.target_spec(session), session_dir, keep, train, val,
                                      excluded=excluded)
    label = kind + ("+dropout" if dropout else "")
    model, _, _ = model_cache.get_or_train(label, config, lambda: decoder.fit(features, velocity, train, val, excluded),
                                           models_dir)
    return model


def select_size(kind, grid, features, velocity, train, val, session, keep, models_dir, quick):
    """Seed-0 validation R² over the grid, then rule 10 at the edges (double / halve while the
    gain >= 0.01). Returns (size, {size: val R²})."""
    scores = {}

    def score(size):
        if size not in scores:
            m = deep_model(kind, size, 0, 0.0, features, velocity, train, val, session, keep, models_dir, quick)
            scores[size] = float(m.val_r2)
        return scores[size]
    for size in grid:
        score(size)
    best = max(grid, key=lambda s: (scores[s], -s))
    for up in (True, False):
        while best == (max(scores) if up else min(scores)):
            nxt = best * 2 if up else best // 2
            if nxt < 8 or score(nxt) < scores[best] + RULE10_GAIN:
                break
            best = nxt
    return best, scores


def run_monkey(sub, path, drop_units, label, rows, settings, quick):
    t0 = time.time()
    session = get_session(path)
    velocity = session["velocity"]
    train, val, test = split_trials(session["trial_ids"])
    keep = active_units(session["spikes"], train, session["bin_size"], h1.MIN_RATE_HZ)
    keep[drop_units] = False
    features = causal_gaussian_smooth(session["spikes"][:, keep], h1.SMOOTH_SD_BINS)
    models_dir = QUICK_DIR / "models" if quick else h1.MODELS
    tag = f"{sub} ({label})"
    area_counts = collections.Counter(np.asarray(session["unit_array"])[keep])
    arrays = ", ".join(f"{n} {a}" for a, n in sorted(area_counts.items()))   # e.g. "4 M1, 53 PMd"

    def add(quantity, value, note=""):
        rows.append({"monkey": sub, "arrays": arrays, "variant": label, "quantity": quantity,
                     "value": value, "note": note})

    add("units", int(keep.sum()), f"dropped for rule 13: {drop_units}" if drop_units else "")
    # 1. Selection (main variant only; the without-duplicates variant reuses the settings).
    if settings is None:
        settings = {}
        for name in ["Wiener", "Kalman"]:
            _, setting, val_r2 = per_area.fit_linear(name, features, velocity, train, val, session)
            settings[name] = setting
            add(f"selection {name}", float(val_r2), json.dumps({k: float(v) for k, v in setting.items()}))
        for kind, grid in [("GRU", GRU_GRID[:1] if quick else GRU_GRID), ("Transformer", TRANSFORMER_GRID[:1] if quick else TRANSFORMER_GRID)]:
            size, scores = select_size(kind, grid, features, velocity, train, val, session, keep, models_dir, quick)
            settings[kind] = size
            add(f"selection {kind}", size, "val R² " + json.dumps({str(k): round(v, 4) for k, v in sorted(scores.items())}))
        print(f"  {tag}: settings {settings} ({time.time() - t0:.0f} s)")
    linear = {"Wiener": WienerDecoder(n_lags=int(settings["Wiener"]["n_lags"]), alpha=float(settings["Wiener"]["alpha"])),
              "Kalman": KalmanDecoder(state="pva", lag=int(settings["Kalman"]["lag"]), q_scale=float(settings["Kalman"]["q_scale"]),
                                      r_shrink=float(settings["Kalman"]["r_shrink"]))}

    def fit_linear_model(name, train_m, held_out=None):
        m = linear[name]
        fresh = type(m)(**({"n_lags": m.n_lags, "alpha": m.alpha} if name == "Wiener" else
                           {"state": "pva", "lag": m.lag, "q_scale": m.q_scale, "r_shrink": m.r_shrink}))
        if name == "Wiener":
            return fresh.fit(features, velocity, train_m, held_out)
        return fresh.fit(features, velocity, train_m, position=session["position"], bin_size=session["bin_size"], held_out=held_out)

    # 2-3. Seeds and the Experiment A test block.
    seeds = SEEDS[:1] if quick else SEEDS
    models = {("Wiener", 0): fit_linear_model("Wiener", train), ("Kalman", 0): fit_linear_model("Kalman", train)}
    for kind in ["GRU", "Transformer"]:
        for dropout in [0.0, h1.TRAIN_DROPOUT]:
            for s in seeds:
                models[(kind + ("+dropout" if dropout else ""), s)] = deep_model(
                    kind, settings[kind], s, dropout, features, velocity, train, val, session, keep, models_dir, quick)
    trials = ub.TestTrials(session, test)
    bins = trials.bins(np.ones(len(velocity), bool))
    counts = bootstrap.resample_counts(len(trials.ids), bootstrap.N_RESAMPLES)
    clean = {}
    for name in ["Wiener", "Kalman", "GRU", "Transformer", "GRU+dropout", "Transformer+dropout"]:
        name_seeds = [0] if name in ("Wiener", "Kalman") else seeds
        stats = [bootstrap.trial_stats(velocity, models[(name, s)].predict(features), bins) for s in name_seeds]
        point, (low, high) = bootstrap.interval(stats, counts)
        clean[name] = point
        add(f"clean test R² {name}", point, f"[{low:.3f}, {high:.3f}] (Experiment A block, {len(trials.ids)} trials)")
        for s in name_seeds:
            log_result({"experiment": "replication", "session": session["session"], "decoder": name,
                        "condition": f"clean_{label.replace(' ', '_')}", "seed": s, "split": "test",
                        **metrics(velocity[test], models[(name, s)].predict(features)[test]),
                        "params": json.dumps({"settings": {k: (v if isinstance(v, int) else {kk: float(vv) for kk, vv in v.items()})
                                                           for k, v in settings.items()}, "n_units": int(keep.sum())})})
    # 4. Testability floor.
    testable = (min(clean["Wiener"], clean["Kalman"]) >= LINEAR_FLOOR
                and min(clean[d] for d in ["GRU", "Transformer", "GRU+dropout", "Transformer+dropout"]) >= DEEP_FLOOR)
    add("testability floor", str(testable), "linear >= 0.20 and every deep >= 0.30 clean test R² (seed mean)"
        + ("" if testable else "; not testable: decoding too weak for kept-fraction ratios"))
    if not testable:
        return settings
    # 5. H1, frozen rule.
    N = features.shape[1]
    rng = np.random.default_rng(h1.DRAW_SEED)
    draws = {p: [rng.choice(N, size=int(round(p * N)), replace=False) for _ in range(h1.N_DRAWS)] for p in h1.LOSS_FRACS}[h1.H1_LOSS_FRAC]
    s0 = max(0, np.flatnonzero(test)[0] - h1.WARMUP_BINS)
    Xs, ts = features[s0:], test[s0:]
    draw_rows = []
    for (name, s), m in models.items():
        draw_rows.append({"decoder": name, "seed": s, "mode": "zeroed", "loss_frac": 0.0, "draw": 0,
                          "r2": metrics(velocity[test], m.predict(Xs, rows=ts))["r2"]})
        for k, units in enumerate(draws):
            Xd = Xs.copy()
            Xd[:, units] = 0.0
            draw_rows.append({"decoder": name, "seed": s, "mode": "zeroed", "loss_frac": h1.H1_LOSS_FRAC, "draw": k,
                              "r2": metrics(velocity[test], m.predict(Xd, rows=ts))["r2"]})
    clean_cmp = h1.compare_clean_accuracy(draw_rows)
    kept = {c["decoder"]: c for c in h1.compare_with_reference(draw_rows, h1.H1_MODE, "kept")}
    parts = {"accuracy": all(c["difference"] > c["threshold"] for c in clean_cmp),
             "plain_more_fragile": all(kept[d]["difference"] < -kept[d]["threshold"] for d in h1.H1_PLAIN),
             "dropout_not_more_fragile": all(kept[d]["difference"] > -kept[d]["threshold"] for d in h1.H1_DROPOUT)}
    for c in clean_cmp:
        add(f"H1 clean R² {c['decoder']} - Kalman", c["difference"], f"2·SE {c['threshold']:.4f}")
    for d, c in kept.items():
        add(f"H1 kept fraction {d} - Kalman", c["difference"], f"2·SE {c['threshold']:.4f}")
    add("H1 (frozen rule)", str(all(parts.values())), json.dumps(parts))
    print(f"  {tag}: H1 {all(parts.values())} ({time.time() - t0:.0f} s)")
    # 6. Ranking under blocked CV.
    per_fold = []
    for fold in folds_module.make_folds(session["trial_ids"]):
        fk = active_units(session["spikes"], fold.train, session["bin_size"], h1.MIN_RATE_HZ)
        fk[drop_units] = False
        ff = causal_gaussian_smooth(session["spikes"][:, fk], h1.SMOOTH_SD_BINS)
        r2 = {}
        for name in ["Wiener", "Kalman"]:
            m = linear[name]
            fresh = (WienerDecoder(n_lags=m.n_lags, alpha=m.alpha).fit(ff, velocity, fold.train, fold.held_out) if name == "Wiener" else
                     KalmanDecoder(state="pva", lag=m.lag, q_scale=m.q_scale, r_shrink=m.r_shrink).fit(
                         ff, velocity, fold.train, position=session["position"], bin_size=session["bin_size"], held_out=fold.held_out))
            r2[name] = metrics(velocity[fold.test], fresh.predict(ff)[fold.test])["r2"]
        for kind in ["GRU", "Transformer"]:
            vals = [metrics(velocity[fold.test], deep_model(kind, settings[kind], s, 0.0, ff, velocity, fold.train, fold.val,
                                                            session, fk, models_dir, quick, fold.excluded).predict(ff)[fold.test])["r2"]
                    for s in seeds]
            r2[kind] = float(np.mean(vals))
        per_fold.append(r2)
        add(f"blocked CV fold {fold.k} R²", "", json.dumps({k: round(v, 4) for k, v in r2.items()}))
        if quick:
            break
    holds = all(min(f["GRU"], f["Transformer"]) > max(f["Wiener"], f["Kalman"]) for f in per_fold)
    add("ranking: deep > linear in every fold", str(holds), f"{len(per_fold)} folds")
    print(f"  {tag}: ranking {holds} ({time.time() - t0:.0f} s)")
    return settings


def main(quick):
    selection = json.loads(SELECTION.read_text())
    synchrony = json.loads(SYNCHRONY.read_text())
    rows = []
    for sub in (["sub-C"] if quick else ["sub-C", "sub-T"]):
        chosen = selection[sub]["chosen"]
        path = ROOT / "data" / chosen["file"]
        session = get_session(path)
        train = split_trials(session["trial_ids"])[0]
        rates = session["spikes"][train].mean(0) / session["bin_size"]
        pairs = [p["units"] for p in synchrony[sub]["flagged_pairs"] if p["flag"] == "duplicate"]
        settings = run_monkey(sub, path, [], "all units", rows, None, quick)
        run_monkey(sub, path, cluster_drop(pairs, rates), "without duplicates (rule 13)", rows, settings, quick)
    out = quick_path(OUT_CSV) if quick else OUT_CSV
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    for r in rows:
        v = f"{r['value']:.4f}" if isinstance(r["value"], float) else str(r["value"])
        print(f"  {r['monkey']} [{r['variant'][:12]:12s}] {r['quantity']:42s} {v:>10s}  {r['note'][:150]}")
    # Spec reporting: "holds in k of n monkeys", each monkey's arrays and result listed.
    for variant in ["all units", "without duplicates (rule 13)"]:
        floor_rows = [r for r in rows if r["quantity"] == "testability floor" and r["variant"] == variant]
        floor = {r["monkey"]: r["value"] == "True" for r in floor_rows}
        arrays = {r["monkey"]: r["arrays"] for r in floor_rows}
        for q in ["H1 (frozen rule)", "ranking: deep > linear in every fold"]:
            result = {r["monkey"]: r["value"] == "True" for r in rows if r["quantity"] == q and r["variant"] == variant}
            per_monkey = [f"{m} ({arrays[m]}): " + (("holds" if result[m] else "does not hold") if floor[m]
                                                   else "not testable: decoding too weak for kept-fraction ratios")
                          for m in floor]
            print(f"  {verdict_prefix()}[{variant}] {q}: holds in {sum(result.values())} of {sum(floor.values())} "
                  f"testable monkeys; " + "; ".join(per_monkey))
    print(f"saved {out}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true", help="plumbing check: C only, tiny settings, scratch/quick")
    parser.add_argument("--allow-dirty", action="store_true", help="run on a dirty tree (quick checks only)")
    args = parser.parse_args()
    start_run([str(OUT_CSV.relative_to(ROOT))], allow_dirty=args.allow_dirty, quick=args.quick)
    main(args.quick)
