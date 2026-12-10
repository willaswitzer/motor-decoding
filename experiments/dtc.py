"""Experiment D-TC: H1 on threshold crossings, FALCON M2 held-in (monkey N). Spec (frozen 2026-12-09):
docs/specs/dtc-h1-threshold-crossings-v1.md, sha256 b725c9fdda47. Offline. H2 is not testable (spec).

One file, 2020-10-20 Run1 (held-in calibration; the spec's count rule), loaded with FALCON's loader
(falcon_challenge.dataloaders.load_nwb, m2): 96 threshold-crossing channels, 20 ms bins starting at the
finger-velocity timestamps, labels = finger velocity (index, mrs) per bin. Finger positions (same
timestamps) feed the Kalman PVA state. Trials from the NWB trials table: a bin belongs to trial k if
start_k <= bin time < stop_k; other bins are in no split. Experiment A's split (common.split_trials).

Stages (each run on a clean tree; outputs committed between them):
  train  1. Settings re-selected on validation as item 15 (experiments/replication.py): Wiener and Kalman
            (pva) by per_area.fit_linear over Experiment A's grids with rule 10; GRU hidden {128, 256, 512},
            Transformer d_model {32, 64, 128} at seed 0 with rule 10 at the edges. Every score logged.
         2. Seeds 1-5 of GRU, GRU+dropout, Transformer, Transformer+dropout at the selected sizes, all
            channels and without duplicates (channels 24 and 31 dropped: checks/unit_synchrony_falcon_m2.json,
            committed union; same settings, own models). Cached in models/dtc-m2-20201020-Run1.
         -> results/dtc_selection.json
  score  (cache read-only; a cache miss stops) per variant:
         3. Clean test R² per decoder (seed mean) with a trial-bootstrap CI (2,000 resamples).
         4. Testability floor: both linear >= 0.20 and every deep >= 0.30; else "not testable".
         5. H1, D's frozen rule (channel_loss_random's compare_clean_accuracy, compare_with_reference;
            50% zeroed random loss, 10 draws from DRAW_SEED, 500-bin warm start, seeds 1-5).
         6. Descriptive trial-bootstrap CIs on the kept-fraction differences (as
            checks/replication_kept_fraction_cis.py; coverage untested at this test size).
         The all-channels verdict decides; the without-duplicates line is reported beside it.
         -> results/dtc.csv, results/dtc_h1.json

Usage:  python experiments/dtc.py train
        python experiments/dtc.py score
"""
import argparse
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
import model_cache
import per_area
import replication
import uncertainty_bootstrap as ub
from common import ROOT, log_result, metrics, split_trials, start_run, verdict_prefix
from decoders import KalmanDecoder, WienerDecoder, active_units, causal_gaussian_smooth

SPEC_SHA256 = "b725c9fdda47978b8f952d7fa5009d052b34e4b1b0bff9cab94e4e17953d5c71"
SPEC = ROOT / "docs" / "specs" / "dtc-h1-threshold-crossings-v1.md"
FILE = Path.home() / "falcon-challenge" / "data" / "m2" / "held_in_calib" / \
    "sub-MonkeyN-held-in-calib_ses-2020-10-20-Run1_behavior+ecephys.nwb"
FILE_SHA256 = "757cf61bdbbdad4faaf363a7c6fc570ee3b7815bfa0359cad35cab4447f2fb49"   # checks/falcon_m2.sha256
SESSION_DIR = "dtc-m2-20201020-Run1"
SYNCHRONY = ROOT / "checks" / "unit_synchrony_falcon_m2.json"
SELECTION_JSON = ROOT / "results" / "dtc_selection.json"
OUT_CSV = ROOT / "results" / "dtc.csv"
OUT_JSON = ROOT / "results" / "dtc_h1.json"
TARGET_SPEC = {"variables": ["finger_vel/index", "finger_vel/mrs"], "source": "falcon_challenge.load_nwb (m2)",
               "label_time": "bin_start"}
VARIANTS = ["all channels", "without duplicates (rule 13)"]
DEEP = ["GRU", "Transformer", "GRU+dropout", "Transformer+dropout"]
SEEDS = replication.SEEDS
EXPECTED = {"bins": 15643, "channels": 96, "trials": 248, "test_trials": 37, "seeds": 5, "draws": 10}


def check_spec():
    import hashlib
    h = hashlib.sha256(SPEC.read_bytes()).hexdigest()
    if h != SPEC_SHA256:
        raise SystemExit(f"spec sha256 {h} is not the frozen {SPEC_SHA256}")
    f = hashlib.sha256()
    with open(FILE, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            f.update(block)
    if f.hexdigest() != FILE_SHA256:
        raise SystemExit("data file sha256 mismatch")


def load_session(file=None, expected=None, session_dir=None):
    """The selected file as a session dict (the keys the D and item 15 helpers read). The arguments default to v1's
    file (Run1), counts and cache directory; D-TC v2 passes Run2's (experiments/dtc_v2.py)."""
    file = FILE if file is None else file
    expected = EXPECTED if expected is None else expected
    session_dir = SESSION_DIR if session_dir is None else session_dir
    from falcon_challenge.config import FalconTask
    from falcon_challenge.dataloaders import load_nwb
    from pynwb import NWBHDF5IO
    neural, velocity, _, eval_mask = load_nwb(str(file), dataset=FalconTask.m2)
    with NWBHDF5IO(str(file), "r", load_namespaces=True) as io:
        nwb = io.read()
        labels = [ts for ts in nwb.acquisition["finger_vel"].time_series]
        if labels != ["index", "mrs"]:
            raise SystemExit(f"finger_vel labels {labels}")
        times = nwb.acquisition["finger_vel"].get_timeseries(labels[0]).timestamps[:]
        position = []
        for label in labels:
            series = nwb.acquisition["finger_pos"].get_timeseries(label)
            if not np.array_equal(series.timestamps[:], times):
                raise SystemExit("finger_pos timestamps differ from finger_vel's")
            position.append(series.data[:])
        trials = nwb.trials.to_dataframe()
        starts, stops = trials.start_time.values, trials.stop_time.values
    spikes = np.asarray(neural, dtype=np.float32)
    if spikes.shape != (expected["bins"], expected["channels"]) or len(times) != expected["bins"]:
        raise SystemExit(f"unexpected shapes {spikes.shape}, {len(times)}")
    if len(starts) != expected["trials"]:
        raise SystemExit(f"{len(starts)} trials, expected {expected['trials']}")
    trial_ids = np.full(len(times), -1, dtype=np.int64)
    for k in range(len(starts)):
        trial_ids[(times >= starts[k]) & (times < stops[k])] = k
    trial_ids[~np.asarray(eval_mask, bool)] = -1
    return {"session": f"ses_{session_dir}", "spikes": spikes, "velocity": np.asarray(velocity, dtype=np.float32),
            "position": np.vstack(position).T.astype(np.float32), "trial_ids": trial_ids, "bin_size": 0.02,
            "unit_array": np.array(["M1"] * spikes.shape[1])}


def prepare(session, drop):
    train, val, test = split_trials(session["trial_ids"])
    keep = active_units(session["spikes"], train, session["bin_size"], h1.MIN_RATE_HZ)
    keep[drop] = False
    if keep.sum() == 0:
        raise SystemExit("no active channels")
    features = causal_gaussian_smooth(session["spikes"][:, keep], h1.SMOOTH_SD_BINS)
    return train, val, test, keep, features


def deep_model(kind, size, seed, dropout, features, velocity, train, val, keep, train_fn):
    decoder = replication.make_deep(kind, size, seed, dropout, quick=False)
    config = model_cache.cache_config(decoder, h1.INPUT_SPEC, TARGET_SPEC, SESSION_DIR, keep, train, val)
    label = kind + ("+dropout" if dropout else "")
    if train_fn is None:
        train_fn = lambda: decoder.fit(features, velocity, train, val)
    model, _, _ = model_cache.get_or_train(label, config, train_fn, h1.MODELS)
    return model


def must_not_train():
    raise SystemExit("cache miss in the score stage: every model must come from the train stage")


def select_size(kind, grid, features, velocity, train, val, keep):
    """replication.select_size, with D-TC's cache configuration."""
    scores = {}

    def score(size):
        if size not in scores:
            m = deep_model(kind, size, 0, 0.0, features, velocity, train, val, keep, None)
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


def duplicate_drop():
    sync = json.loads(SYNCHRONY.read_text())
    drop = sorted(int(c) for c in sync["dropped_channels"])
    if drop != [24, 31]:
        raise SystemExit(f"rule-13 drop list {drop} is not the frozen [24, 31]")
    return drop


def train_stage():
    session = load_session()
    velocity = session["velocity"]
    drops = {"all channels": [], "without duplicates (rule 13)": duplicate_drop()}
    out = {"spec_sha256": SPEC_SHA256, "file": FILE.name, "session_dir": SESSION_DIR, "variants": {}}
    train, val, test, keep, features = prepare(session, [])
    settings = {}
    selection = {}
    for name in ["Wiener", "Kalman"]:
        _, setting, val_r2 = per_area.fit_linear(name, features, velocity, train, val, session)
        settings[name] = {k: float(v) for k, v in setting.items()}
        selection[name] = {"setting": settings[name], "val_r2": float(val_r2)}
        print(f"  selected {name}: {settings[name]} (logged)", flush=True)
    for kind, grid in [("GRU", replication.GRU_GRID), ("Transformer", replication.TRANSFORMER_GRID)]:
        size, scores = select_size(kind, grid, features, velocity, train, val, keep)
        settings[kind] = int(size)
        selection[kind] = {"size": int(size), "val_r2_by_size": {str(k): v for k, v in sorted(scores.items())}}
        print(f"  selected {kind}: {size} (logged)", flush=True)
    out["settings"] = settings
    out["selection"] = selection
    for variant in VARIANTS:
        t0 = time.time()
        train, val, test, keep, features = prepare(session, drops[variant])
        n = 0
        for kind in ["GRU", "Transformer"]:
            for dropout in [0.0, h1.TRAIN_DROPOUT]:
                for s in SEEDS:
                    deep_model(kind, settings[kind], s, dropout, features, velocity, train, val, keep, None)
                    n += 1
        if n != len(DEEP) * len(SEEDS):
            raise SystemExit("wrong number of deep models")
        out["variants"][variant] = {"n_channels": int(keep.sum()), "dropped": drops[variant],
                                    "dropped_among_active": [int(c) for c in drops[variant]
                                                             if active_units(session["spikes"], train, session["bin_size"], h1.MIN_RATE_HZ)[c]],
                                    "n_train_bins": int(train.sum()), "n_val_bins": int(val.sum()), "n_test_bins": int(test.sum()),
                                    "deep_models": n}
        print(f"  {variant}: {keep.sum()} channels, {n} deep models ready ({time.time() - t0:.0f} s)", flush=True)
    SELECTION_JSON.write_text(json.dumps(out, indent=1) + "\n")
    print(f"saved {SELECTION_JSON.relative_to(ROOT)}")


def score_variant(session, settings, variant, drop, rows, counts_by_n):
    velocity = session["velocity"]
    train, val, test, keep, features = prepare(session, drop)
    w, k = settings["Wiener"], settings["Kalman"]
    models = {("Wiener", 0): WienerDecoder(n_lags=int(w["n_lags"]), alpha=float(w["alpha"])).fit(features, velocity, train),
              ("Kalman", 0): KalmanDecoder(state="pva", lag=int(k["lag"]), q_scale=float(k["q_scale"]),
                                           r_shrink=float(k["r_shrink"])).fit(features, velocity, train,
                                                                              position=session["position"],
                                                                              bin_size=session["bin_size"])}
    for label in DEEP:
        kind, dropout = label.split("+")[0], (h1.TRAIN_DROPOUT if "+dropout" in label else 0.0)
        for s in SEEDS:
            models[(label, s)] = deep_model(kind, settings[kind], s, dropout, features, velocity, train, val, keep,
                                            must_not_train)
    trials = ub.TestTrials(session, test)
    if len(trials.ids) != EXPECTED["test_trials"]:
        raise SystemExit(f"{len(trials.ids)} test trials, expected {EXPECTED['test_trials']}")
    counts = counts_by_n.setdefault(len(trials.ids), bootstrap.resample_counts(len(trials.ids), bootstrap.N_RESAMPLES))

    def add(quantity, value, note=""):
        rows.append({"variant": variant, "quantity": quantity, "value": value, "note": note})

    res = {"n_channels": int(keep.sum()), "dropped": drop, "n_test_trials": len(trials.ids)}
    add("channels", int(keep.sum()), f"dropped for rule 13: {drop}" if drop else "")
    # 3. Clean test R² with trial CIs.
    bins = trials.bins(np.ones(len(velocity), bool))
    clean = {}
    res["clean_test_r2"] = {}
    for name in ["Wiener", "Kalman"] + DEEP:
        name_seeds = [0] if name in ("Wiener", "Kalman") else SEEDS
        stats = [bootstrap.trial_stats(velocity, models[(name, s)].predict(features), bins) for s in name_seeds]
        point, (low, high) = bootstrap.interval(stats, counts)
        clean[name] = point
        res["clean_test_r2"][name] = {"r2": point, "trial_ci": [float(low), float(high)]}
        add(f"clean test R² {name}", point, f"[{low:.3f}, {high:.3f}] ({len(trials.ids)} test trials)")
        for s in name_seeds:
            log_result({"experiment": "dtc", "session": SESSION_DIR, "decoder": name,
                        "condition": f"clean_{variant.replace(' ', '_')}", "seed": s, "split": "test",
                        **metrics(velocity[test], models[(name, s)].predict(features)[test]),
                        "params": json.dumps({"settings": settings, "n_channels": int(keep.sum())})})
    # 4. Floor.
    linear_min = min(clean["Wiener"], clean["Kalman"])
    deep_min = min(clean[d] for d in DEEP)
    testable = linear_min >= replication.LINEAR_FLOOR and deep_min >= replication.DEEP_FLOOR
    res["floor"] = {"linear_min": linear_min, "deep_min": deep_min, "linear_floor": replication.LINEAR_FLOOR,
                    "deep_floor": replication.DEEP_FLOOR, "testable": bool(testable)}
    add("testability floor", str(testable), f"linear min {linear_min:.4f} (>= 0.20), deep min {deep_min:.4f} (>= 0.30)")
    if not testable:
        res["verdict"] = "not testable: decoding too weak for kept-fraction ratios"
        return res
    # 5. H1, D's frozen rule; draws and warm start exactly as replication.run_monkey.
    N = features.shape[1]
    rng = np.random.default_rng(h1.DRAW_SEED)
    draws = {p: [rng.choice(N, size=int(round(p * N)), replace=False) for _ in range(h1.N_DRAWS)]
             for p in h1.LOSS_FRACS}[h1.H1_LOSS_FRAC]
    if len(draws) != EXPECTED["draws"]:
        raise SystemExit("wrong number of draws")
    s0 = max(0, np.flatnonzero(test)[0] - h1.WARMUP_BINS)
    Xs, ts = features[s0:], test[s0:]
    test_index = np.flatnonzero(test)
    where = {b: i for i, b in enumerate(test_index)}
    test_bins = [np.array([where[b] for b in tb]) for tb in bins]
    y_test = velocity[test]
    draw_rows, resampled = [], {}
    for (name, s), m in models.items():
        preds = [m.predict(Xs, rows=ts)]
        for units in draws:
            Xd = Xs.copy()
            Xd[:, units] = 0.0
            preds.append(m.predict(Xd, rows=ts))
        r2 = [metrics(y_test, p)["r2"] for p in preds]
        draw_rows.append({"decoder": name, "seed": s, "mode": "zeroed", "loss_frac": 0.0, "draw": 0, "r2": r2[0]})
        for j in range(len(draws)):
            draw_rows.append({"decoder": name, "seed": s, "mode": "zeroed", "loss_frac": h1.H1_LOSS_FRAC, "draw": j,
                              "r2": r2[j + 1]})
        boot = [bootstrap.r2_from_counts(bootstrap.trial_stats(y_test, p, test_bins), counts) for p in preds]
        resampled[(name, s)] = np.mean([b / boot[0] for b in boot[1:]], axis=0)
    clean_cmp = h1.compare_clean_accuracy(draw_rows)
    kept = {c["decoder"]: c for c in h1.compare_with_reference(draw_rows, h1.H1_MODE, "kept")}
    parts = {"accuracy": all(c["difference"] > c["threshold"] for c in clean_cmp),
             "plain_more_fragile": all(kept[d]["difference"] < -kept[d]["threshold"] for d in h1.H1_PLAIN),
             "dropout_not_more_fragile": all(kept[d]["difference"] > -kept[d]["threshold"] for d in h1.H1_DROPOUT)}
    res["accuracy_part"] = {c["decoder"]: {"difference": c["difference"], "se": c["se"], "two_se": c["threshold"]}
                            for c in clean_cmp}
    kalman = resampled[("Kalman", 0)]
    res["kept_fraction"] = {}
    for d in DEEP:
        diff = np.mean([resampled[(d, s)] for s in SEEDS], axis=0) - kalman
        low, high = bootstrap.percentile_ci(diff)
        res["kept_fraction"][d] = {"difference": kept[d]["difference"], "se": kept[d]["se"], "two_se": kept[d]["threshold"],
                                   "trial_ci": [float(low), float(high)], "ci_includes_0": bool(low <= 0 <= high)}
        add(f"H1 kept fraction {d} - Kalman", kept[d]["difference"], f"2·SE {kept[d]['threshold']:.4f}; trial CI [{low:.3f}, {high:.3f}]")
    for c in clean_cmp:
        add(f"H1 clean R² {c['decoder']} - Kalman", c["difference"], f"2·SE {c['threshold']:.4f}")
    res["kept_fraction_means"] = {}
    for name in ["Kalman"] + DEEP:
        per_seed = h1.measure_per_draw(draw_rows, name, h1.H1_MODE, "kept")
        res["kept_fraction_means"][name] = float(np.mean([v.mean() for v in per_seed.values()]))
    res["parts"] = parts
    res["verdict"] = "replicated" if all(parts.values()) else "not replicated"
    add("H1 (frozen rule)", res["verdict"], json.dumps(parts))
    return res


def score_stage():
    session = load_session()
    sel = json.loads(SELECTION_JSON.read_text())
    settings = sel["settings"]
    drops = {"all channels": [], "without duplicates (rule 13)": duplicate_drop()}
    rows, counts_by_n, out = [], {}, {"spec_sha256": SPEC_SHA256, "file": FILE.name, "settings": settings,
                                      "n_resamples": bootstrap.N_RESAMPLES,
                                      "note": "trial CIs descriptive; bootstrap coverage untested at 37 trials", "variants": {}}
    for variant in VARIANTS:
        out["variants"][variant] = score_variant(session, settings, variant, drops[variant], rows, counts_by_n)
    out["verdict"] = out["variants"]["all channels"]["verdict"]
    out["verdict_rule"] = "all-channels verdict decides; the without-duplicates line is reported beside it (spec, Outcomes)"
    with open(OUT_CSV, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    OUT_JSON.write_text(json.dumps(out, indent=1) + "\n")
    print(f"{verdict_prefix()}D-TC H1 verdict written to {OUT_JSON.relative_to(ROOT)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["train", "score"])
    args = parser.parse_args()
    check_spec()
    if args.stage == "train":
        start_run([str(SELECTION_JSON.relative_to(ROOT))])
        train_stage()
    else:
        start_run([str(OUT_CSV.relative_to(ROOT)), str(OUT_JSON.relative_to(ROOT))])
        score_stage()
