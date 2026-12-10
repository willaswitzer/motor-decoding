"""Experiment D-TC v2: H1-W (H1 with a Wiener reference) on threshold crossings, FALCON M2 held-in (monkey N).
Spec (frozen 2026-12-10): docs/specs/dtc-h1-threshold-crossings-v2.md, sha256 5c2aa6cb27fe. Offline.

DISCLOSURE (spec): v2 was designed after v1's floor failure; the Wiener reference was chosen using v1's clean
scores (Kalman 0.175 failed the floor, Wiener 0.325 passed). No channel-loss number existed for either version.

D's rule functions (experiments/channel_loss_random.py) are imported unchanged; they read the reference from the
module constant H1_REFERENCE, which this process sets to "Wiener" (D's own value, "Kalman", is never edited).

Stages (each on a clean tree; outputs committed between them):
  run1        DECIDING. 2020-10-20 Run1 with v1's settings (results/dtc_selection.json) and v1's cached models
              (models/dtc-m2-20201020-Run1; read-only, any miss stops). Per variant (all channels; without
              duplicates, channels 24 and 31 dropped): clean test R² with trial CIs; floor (Wiener >= 0.20, every
              deep >= 0.30; Kalman reported beside it); if met, D's full loss grid (zeroed and imputed; 10, 25, 50,
              75, 90% loss; 10 draws from DRAW_SEED) as descriptive rows and H1-W on zeroed 50% kept fraction vs
              Wiener; trial-bootstrap CIs (2,000 resamples, descriptive). The all-channels verdict decides.
              -> results/dtc_v2_run1.json, results/dtc_v2_run1.csv, results/dtc_v2_run1_draws.csv
  run2-train  DESCRIPTIVE. 2020-10-20 Run2: selection on its own validation split as item 15 (and v1), seeds 1-5 of
              the four deep decoders for both variants, cached in models/dtc-m2-20201020-Run2.
              -> results/dtc_v2_run2_selection.json
  run2-score  DESCRIPTIVE. Run2 scored as run1 (cache read-only), every label prefixed "descriptive".
              -> results/dtc_v2_run2.json, results/dtc_v2_run2.csv, results/dtc_v2_run2_draws.csv

Usage:  python experiments/dtc_v2.py {run1, run2-train, run2-score}
"""
import argparse
import csv
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import bootstrap
import channel_loss_random as h1
import dtc
import model_cache
import per_area
import replication
import uncertainty_bootstrap as ub
from common import ROOT, log_result, metrics, start_run, verdict_prefix
from decoders import KalmanDecoder, WienerDecoder, active_units

SPEC = ROOT / "docs" / "specs" / "dtc-h1-threshold-crossings-v2.md"
SPEC_SHA256 = "5c2aa6cb27fe34bae4219cebb5b8cb97ac36b7f2be54384efc99059b8ee07793"
REFERENCE = "Wiener"
DEEP = ["GRU", "Transformer", "GRU+dropout", "Transformer+dropout"]
LINEAR = ["Wiener", "Kalman"]
SEEDS = replication.SEEDS
VARIANTS = ["all channels", "without duplicates (rule 13)"]
CALIB = Path.home() / "falcon-challenge" / "data" / "m2" / "held_in_calib"
RUNS = {
    "Run1": {"file": dtc.FILE, "sha256": dtc.FILE_SHA256, "session_dir": dtc.SESSION_DIR, "deciding": True,
             "expected": {"bins": 15643, "channels": 96, "trials": 248, "test_trials": 37},
             "selection": ROOT / "results" / "dtc_selection.json", "out": "dtc_v2_run1"},
    "Run2": {"file": CALIB / "sub-MonkeyN-held-in-calib_ses-2020-10-20-Run2_behavior+ecephys.nwb",
             "sha256": "5a11cded250929786d2991d3059b448e30a7e5aa57afc75ff4c514797f28ee1e",   # checks/falcon_m2.sha256
             "session_dir": "dtc-m2-20201020-Run2", "deciding": False,
             "expected": {"bins": 15543, "channels": 96, "trials": 245, "test_trials": None},
             "selection": ROOT / "results" / "dtc_v2_run2_selection.json", "out": "dtc_v2_run2"},
}
N_RUN1_MODELS = 50          # v1's cache: 10 selection + 2 x 20 seeds


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def check_inputs(run):
    if sha256(SPEC) != SPEC_SHA256:
        raise SystemExit("spec sha256 is not the frozen v2's")
    if sha256(RUNS[run]["file"]) != RUNS[run]["sha256"]:
        raise SystemExit(f"{run} data file sha256 mismatch")


def load(run):
    r = RUNS[run]
    return dtc.load_session(r["file"], r["expected"], r["session_dir"])


def deep_model(kind, size, seed, dropout, features, velocity, train, val, keep, session_dir, train_fn=None):
    """D-TC's cache request (identical to v1's for Run1, so v1's models are found)."""
    decoder = replication.make_deep(kind, size, seed, dropout, quick=False)
    config = model_cache.cache_config(decoder, h1.INPUT_SPEC, dtc.TARGET_SPEC, session_dir, keep, train, val)
    label = kind + ("+dropout" if dropout else "")
    if train_fn is None:
        train_fn = lambda: decoder.fit(features, velocity, train, val)
    model, _, trained = model_cache.get_or_train(label, config, train_fn, h1.MODELS)
    return model, trained


def must_not_train():
    raise SystemExit("cache miss while scoring: every model must already be cached (v2 spec); stopping")


# ------------------------------------------------------------------ Run2 selection and training

def select_size(kind, grid, features, velocity, train, val, keep, session_dir):
    """replication.select_size (rule 10 at the grid edges), with D-TC's cache configuration."""
    scores = {}

    def score(size):
        if size not in scores:
            m, _ = deep_model(kind, size, 0, 0.0, features, velocity, train, val, keep, session_dir)
            scores[size] = float(m.val_r2)
        return scores[size]
    for size in grid:
        score(size)
    best = max(grid, key=lambda s: (scores[s], -s))
    for up in (True, False):
        while best == (max(scores) if up else min(scores)):
            nxt = best * 2 if up else best // 2
            if nxt < 8 or score(nxt) < scores[best] + replication.RULE10_GAIN:
                break
            best = nxt
    return best, scores


def run2_train():
    run = "Run2"
    r = RUNS[run]
    session = load(run)
    velocity = session["velocity"]
    drops = {"all channels": [], "without duplicates (rule 13)": dtc.duplicate_drop()}
    train, val, test, keep, features = dtc.prepare(session, [])
    print(f"  {run}: {int(keep.sum())} active channels on the training bins", flush=True)
    settings, selection = {}, {}
    for name in LINEAR:
        _, setting, val_r2 = per_area.fit_linear(name, features, velocity, train, val, session)
        settings[name] = {k: float(v) for k, v in setting.items()}
        selection[name] = {"setting": settings[name], "val_r2": float(val_r2)}
        print(f"  selected {name} (logged)", flush=True)
    for kind, grid in [("GRU", replication.GRU_GRID), ("Transformer", replication.TRANSFORMER_GRID)]:
        size, scores = select_size(kind, grid, features, velocity, train, val, keep, r["session_dir"])
        settings[kind] = int(size)
        selection[kind] = {"size": int(size), "val_r2_by_size": {str(k): v for k, v in sorted(scores.items())}}
        print(f"  selected {kind} (logged)", flush=True)
    active = active_units(session["spikes"], train, session["bin_size"], h1.MIN_RATE_HZ)
    out = {"spec_sha256": SPEC_SHA256, "run": run, "descriptive": True, "file": r["file"].name,
           "session_dir": r["session_dir"], "settings": settings, "selection": selection, "variants": {}}
    for variant in VARIANTS:
        t0 = time.time()
        train, val, test, keep, features = dtc.prepare(session, drops[variant])
        n = 0
        for kind in ["GRU", "Transformer"]:
            for dropout in [0.0, h1.TRAIN_DROPOUT]:
                for s in SEEDS:
                    deep_model(kind, settings[kind], s, dropout, features, velocity, train, val, keep, r["session_dir"])
                    n += 1
        if n != len(DEEP) * len(SEEDS):
            raise SystemExit("wrong number of deep models")
        out["variants"][variant] = {"n_channels": int(keep.sum()), "dropped": drops[variant],
                                    "dropped_among_active": [int(c) for c in drops[variant] if active[c]],
                                    "n_train_bins": int(train.sum()), "n_val_bins": int(val.sum()),
                                    "n_test_bins": int(test.sum()), "deep_models": n}
        print(f"  {variant}: {int(keep.sum())} channels, {n} deep models ready ({time.time() - t0:.0f} s)", flush=True)
    r["selection"].write_text(json.dumps(out, indent=1) + "\n")
    print(f"saved {r['selection'].relative_to(ROOT)}")


# ------------------------------------------------------------------ scoring (Run1 deciding, Run2 descriptive)

def fit_linear(settings, features, velocity, train, session):
    w, k = settings["Wiener"], settings["Kalman"]
    return {("Wiener", 0): WienerDecoder(n_lags=int(w["n_lags"]), alpha=float(w["alpha"])).fit(features, velocity, train),
            ("Kalman", 0): KalmanDecoder(state="pva", lag=int(k["lag"]), q_scale=float(k["q_scale"]),
                                         r_shrink=float(k["r_shrink"])).fit(features, velocity, train,
                                                                            position=session["position"],
                                                                            bin_size=session["bin_size"])}


def score_variant(run, session, settings, variant, drop, rows, draw_rows_out):
    r = RUNS[run]
    tag = "" if r["deciding"] else "descriptive: "
    velocity = session["velocity"]
    train, val, test, keep, features = dtc.prepare(session, drop)
    models = fit_linear(settings, features, velocity, train, session)
    n_loaded = 0
    for label in DEEP:
        kind, dropout = label.split("+")[0], (h1.TRAIN_DROPOUT if "+dropout" in label else 0.0)
        for s in SEEDS:
            models[(label, s)], trained = deep_model(kind, settings[kind], s, dropout, features, velocity, train, val,
                                                     keep, r["session_dir"], must_not_train)
            if trained:
                raise SystemExit("a model was trained while scoring; stopping")
            n_loaded += 1
    if n_loaded != len(DEEP) * len(SEEDS):
        raise SystemExit("wrong number of deep models")
    trials = ub.TestTrials(session, test)
    n_trials = len(trials.ids)
    if (r["expected"]["test_trials"] is not None and n_trials != r["expected"]["test_trials"]) or n_trials == 0:
        raise SystemExit(f"{run}: {n_trials} test trials, expected {r['expected']['test_trials']}")
    counts = bootstrap.resample_counts(n_trials, bootstrap.N_RESAMPLES)

    def add(quantity, value, note=""):
        rows.append({"run": run, "variant": variant, "quantity": quantity, "value": value, "note": note})

    res = {"n_channels": int(keep.sum()), "dropped": drop, "n_test_trials": n_trials, "deep_models_loaded": n_loaded,
           "deep_models_trained": 0}
    add("channels", int(keep.sum()), f"dropped for rule 13: {drop}" if drop else "")
    add("test trials", n_trials)
    bins = trials.bins(np.ones(len(velocity), bool))
    clean = {}
    res["clean_test_r2"] = {}
    for name in LINEAR + DEEP:
        name_seeds = [0] if name in LINEAR else SEEDS
        stats = [bootstrap.trial_stats(velocity, models[(name, s)].predict(features), bins) for s in name_seeds]
        point, (low, high) = bootstrap.interval(stats, counts)
        clean[name] = point
        res["clean_test_r2"][name] = {"r2": point, "trial_ci": [float(low), float(high)]}
        add(f"clean test R² {name}", point, f"[{low:.3f}, {high:.3f}] ({n_trials} test trials)")
        for s in name_seeds:
            log_result({"experiment": "dtc_v2", "session": r["session_dir"], "decoder": name,
                        "condition": f"clean_{variant.replace(' ', '_')}", "seed": s, "split": "test",
                        **metrics(velocity[test], models[(name, s)].predict(features)[test]),
                        "params": json.dumps({"settings": settings, "n_channels": int(keep.sum()), "run": run,
                                              "reference": REFERENCE})})
    deep_min = min(clean[d] for d in DEEP)
    testable = clean[REFERENCE] >= replication.LINEAR_FLOOR and deep_min >= replication.DEEP_FLOOR
    res["floor"] = {"reference": REFERENCE, "reference_r2": clean[REFERENCE], "deep_min": deep_min,
                    "kalman_r2_reported_beside": clean["Kalman"], "linear_floor": replication.LINEAR_FLOOR,
                    "deep_floor": replication.DEEP_FLOOR, "testable": bool(testable)}
    add("testability floor", str(testable), f"Wiener {clean[REFERENCE]:.4f} (>= 0.20), deep min {deep_min:.4f} (>= 0.30); "
        f"Kalman {clean['Kalman']:.4f} reported beside it, not in the floor")
    if not testable:
        res["verdict"] = tag + "not testable: decoding too weak for kept-fraction ratios"
        add("H1-W", res["verdict"])
        return res

    # D's full loss grid (draws as D: one rng from DRAW_SEED over LOSS_FRACS in order; warm start; x_mean imputation).
    N = features.shape[1]
    rng = np.random.default_rng(h1.DRAW_SEED)
    draws = {p: [rng.choice(N, size=int(round(p * N)), replace=False) for _ in range(h1.N_DRAWS)] for p in h1.LOSS_FRACS}
    if any(len(v) != 10 for v in draws.values()) or len(draws) != 5:
        raise SystemExit("wrong number of draws")
    s0 = max(0, np.flatnonzero(test)[0] - h1.WARMUP_BINS)
    Xs, ts = features[s0:], test[s0:]
    x_mean = features[train].mean(0)
    test_index = np.flatnonzero(test)
    where = {b: i for i, b in enumerate(test_index)}
    test_bins = [np.array([where[b] for b in tb]) for tb in bins]
    y_test = velocity[test]
    draw_rows, resampled = [], {}
    t0 = time.time()
    for (name, s), m in models.items():
        clean_pred = m.predict(Xs, rows=ts)
        clean_r2 = metrics(y_test, clean_pred)["r2"]
        for mode in h1.MODES:
            draw_rows.append({"decoder": name, "seed": s, "mode": mode, "loss_frac": 0.0, "draw": 0, "r2": clean_r2})
        for mode in h1.MODES:
            for p in h1.LOSS_FRACS:
                preds = []
                for k, units in enumerate(draws[p]):
                    Xd = Xs.copy()
                    Xd[:, units] = 0.0 if mode == "zeroed" else x_mean[units]
                    pred = m.predict(Xd, rows=ts)
                    preds.append(pred)
                    draw_rows.append({"decoder": name, "seed": s, "mode": mode, "loss_frac": p, "draw": k,
                                      "r2": metrics(y_test, pred)["r2"]})
                if mode == h1.H1_MODE and p == h1.H1_LOSS_FRAC:
                    boot_clean = bootstrap.r2_from_counts(bootstrap.trial_stats(y_test, clean_pred, test_bins), counts)
                    resampled[(name, s)] = np.mean(
                        [bootstrap.r2_from_counts(bootstrap.trial_stats(y_test, q, test_bins), counts) / boot_clean
                         for q in preds], axis=0)
        print(f"    {variant}: {name} seed {s} scored ({time.time() - t0:.0f} s)", flush=True)
    expected_rows = (2 + len(DEEP) * len(SEEDS)) * (2 + 2 * 5 * 10)
    if len(draw_rows) != expected_rows:
        raise SystemExit(f"{len(draw_rows)} draw rows, expected {expected_rows}")
    for d in draw_rows:
        draw_rows_out.append({"run": run, "variant": variant, **d})

    assert h1.H1_REFERENCE == REFERENCE
    clean_cmp = h1.compare_clean_accuracy(draw_rows)
    kept = {c["decoder"]: c for c in h1.compare_with_reference(draw_rows, h1.H1_MODE, "kept")}
    parts = {"accuracy": all(c["difference"] > c["threshold"] for c in clean_cmp),
             "plain_more_fragile": all(kept[d]["difference"] < -kept[d]["threshold"] for d in h1.H1_PLAIN),
             "dropout_not_more_fragile": all(kept[d]["difference"] > -kept[d]["threshold"] for d in h1.H1_DROPOUT)}
    print(f"  [{run} {variant}]", end="")
    h1.print_h1_verdict(draw_rows)                     # D's own verdict line, for the log (reference: Wiener)
    res["accuracy_part"] = {c["decoder"]: {"difference": c["difference"], "se": c["se"], "two_se": c["threshold"],
                                           "holds": c["difference"] > c["threshold"]} for c in clean_cmp}
    reference_boot = resampled[(REFERENCE, 0)]
    res["kept_fraction_part"] = {}
    for d in DEEP:
        diff = np.mean([resampled[(d, s)] for s in SEEDS], axis=0) - reference_boot
        low, high = bootstrap.percentile_ci(diff)
        holds = (kept[d]["difference"] < -kept[d]["threshold"]) if d in h1.H1_PLAIN else (kept[d]["difference"] > -kept[d]["threshold"])
        res["kept_fraction_part"][d] = {"difference": kept[d]["difference"], "se": kept[d]["se"],
                                        "two_se": kept[d]["threshold"], "holds": bool(holds),
                                        "trial_ci": [float(low), float(high)], "ci_includes_0": bool(low <= 0 <= high)}
    for c in clean_cmp:
        add(f"H1-W clean R² {c['decoder']} - Wiener", c["difference"], f"2·SE {c['threshold']:.4f}")
    for d in DEEP:
        k = res["kept_fraction_part"][d]
        add(f"H1-W kept fraction {d} - Wiener", k["difference"],
            f"2·SE {k['two_se']:.4f}; trial CI [{k['trial_ci'][0]:.3f}, {k['trial_ci'][1]:.3f}] (descriptive)")
    # Descriptive rows: mean kept fraction per decoder (seed mean of draw means), Kalman's included; every
    # mode x measure comparison against Wiener; mean R² per decoder, mode and loss fraction.
    res["kept_fraction_means_zeroed_50"] = {}
    for name in LINEAR + DEEP:
        per_seed = h1.measure_per_draw(draw_rows, name, h1.H1_MODE, "kept")
        res["kept_fraction_means_zeroed_50"][name] = float(np.mean([v.mean() for v in per_seed.values()]))
        add(f"descriptive: mean kept fraction {name} (zeroed 50%)", res["kept_fraction_means_zeroed_50"][name])
    res["descriptive_comparisons_vs_wiener"] = {f"{mode}/{measure}": h1.compare_with_reference(draw_rows, mode, measure)
                                                for mode in h1.MODES for measure in ["kept", "drop"]}
    grid = {}
    for name in LINEAR + DEEP:
        for mode in h1.MODES:
            for p in h1.LOSS_FRACS:
                vals = [d["r2"] for d in draw_rows if d["decoder"] == name and d["mode"] == mode and d["loss_frac"] == p]
                grid[f"{name}|{mode}|{p}"] = float(np.mean(vals))
    res["descriptive_mean_r2_grid"] = grid
    res["parts"] = parts
    res["verdict"] = tag + ("supported" if all(parts.values()) else "not supported")
    add("H1-W", res["verdict"], json.dumps(parts))
    return res


def score(run):
    r = RUNS[run]
    session = load(run)
    sel = json.loads(r["selection"].read_text())
    settings = sel["settings"]
    if run == "Run1":
        n_cached = len(list((h1.MODELS / r["session_dir"]).glob("*.pt")))
        if n_cached != N_RUN1_MODELS:
            raise SystemExit(f"{n_cached} cached Run1 models, expected {N_RUN1_MODELS}")
    drops = {"all channels": [], "without duplicates (rule 13)": dtc.duplicate_drop()}
    rows, draw_rows = [], []
    out = {"spec_sha256": SPEC_SHA256, "hypothesis": "H1-W (H1 with a Wiener reference)", "run": run,
           "deciding": r["deciding"], "file": r["file"].name, "settings": settings, "reference": REFERENCE,
           "n_resamples": bootstrap.N_RESAMPLES,
           "disclosure": "v2 was designed after v1's floor failure; the Wiener reference was chosen using v1's clean "
                         "scores (Kalman 0.175 failed, Wiener 0.325 passed); no channel-loss number existed for either version",
           "note": "trial CIs descriptive; bootstrap coverage untested at this test size", "variants": {}}
    for variant in VARIANTS:
        out["variants"][variant] = score_variant(run, session, settings, variant, drops[variant], rows, draw_rows)
    out["verdict"] = out["variants"]["all channels"]["verdict"]
    out["verdict_rule"] = ("all-channels verdict decides; the without-duplicates line is reported beside it" if r["deciding"]
                           else "descriptive line: never decides, never pooled with Run1")
    base = ROOT / "results" / r["out"]
    with open(base.with_suffix(".csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    if draw_rows:
        with open(base.parent / (base.name + "_draws.csv"), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(draw_rows[0]))
            w.writeheader()
            w.writerows(draw_rows)
    base.with_suffix(".json").write_text(json.dumps(out, indent=1) + "\n")
    print(f"{verdict_prefix()}D-TC v2 {run} written to {base.with_suffix('.json').relative_to(ROOT)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["run1", "run2-train", "run2-score"])
    args = parser.parse_args()
    h1.H1_REFERENCE = REFERENCE                  # D's rule functions read this constant at call time
    run = "Run1" if args.stage == "run1" else "Run2"
    check_inputs(run)
    if args.stage == "run2-train":
        start_run([str(RUNS["Run2"]["selection"].relative_to(ROOT))])
        run2_train()
    else:
        base = RUNS[run]["out"]
        start_run([f"results/{base}.json", f"results/{base}.csv", f"results/{base}_draws.csv"])
        score(run)
