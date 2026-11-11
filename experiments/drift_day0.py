"""Experiment E prep, blind (Willa, 2026-11-11): day-0 decoders on electrode-pooled inputs, scored on
day 0 only. DESCRIPTIVE; not a test of H4 or H5. The E spec (docs/specs/experiment-e-drift-v1.md) is a
draft and is not frozen; this run fixes nothing in it.

Reads exactly one session: monkey M, 2014-02-03 (frozen rule 8's day 0). The loaders are guarded so
any attempt to read another session's file raises before the file is opened, and the run prints and
records every file it opened.

Inputs (the draft's "Input space", decided by Willa: electrode-pooled):
  - each electrode's sorted units summed into one channel (192 channels, in the NWB electrodes
    table's order; the unit-to-electrode map is each unit's `unit_label`, as item 16);
  - the 0.5 Hz rate filter on day 0's training block selects the channels;
  - causal 50 ms smoothing, as Experiment A.
Decoders and selection (Experiment A's procedure, frozen rules 9 and 10, as item 15):
  - Wiener and Kalman (pva) re-selected over Experiment A's grids with rule 10 (per_area.fit_linear);
  - GRU hidden {128, 256, 512} and Transformer d_model {32, 64, 128}, seed 0 only for selection,
    rule 10 at the edges (double / halve while the gain >= 0.01 val R²); plain (no channel dropout);
  - seeds 1-5 at the selected sizes, cached under an input spec marked "pooling": "electrode", so
    they can never load for a unit-level request.
Scoring: day 0's Experiment A test block (the last 15% of trials, 28 trials): clean R² per decoder,
seed mean and SD (rule 6), trial-bootstrap 95% CI (bootstrap.interval), correlation and MAE per seed
in results.csv; the testability floor (linear >= 0.20, deep >= 0.30 clean test R², the draft's
"Not testable" rule) per decoder.
Not done here (open in the draft or not asked): the channel-dropout GRU (CHOICE B), the PC (H5)
family, the rule-13 variant.

Usage:  python experiments/drift_day0.py --train-only   # selection + seeds 1-5 (rule 12 runs the suite)
        python experiments/drift_day0.py                # score (every model must be cached)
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
import data
import electrode_loss
import model_cache
import per_area
import replication
import uncertainty_bootstrap as ub
from common import ROOT, log_result, metrics, split_trials, start_run
from decoders import KalmanDecoder, WienerDecoder, active_units, causal_gaussian_smooth

DAY0 = "ses-CO-20140203"
DAY0_PATH = data.DATA_DIR / f"sub-M_{DAY0}_behavior+ecephys.nwb"
INPUT_SPEC = {**h1.INPUT_SPEC, "pooling": "electrode"}
SEEDS = [1, 2, 3, 4, 5]
GRIDS = {"GRU": replication.GRU_GRID, "Transformer": replication.TRANSFORMER_GRID}
LINEAR_FLOOR, DEEP_FLOOR = replication.LINEAR_FLOOR, replication.DEEP_FLOOR
SELECTION_JSON = ROOT / "results" / "drift_day0_selection.json"
OUT_CSV = ROOT / "results" / "drift_day0.csv"
OPENED = []


# ---------------------------------------------------------------- day-0-only guard

def guard_day0_only():
    """Make every loader this run can reach refuse any file but day 0's, before opening it."""
    def check(path):
        name = Path(path).name
        if DAY0 not in name:
            raise RuntimeError(f"blind E prep: refusing to read {name}; only {DAY0} may be read")
        OPENED.append(name)

    get_session, load_session, labels = data.get_session, data.load_session, electrode_loss.electrode_labels

    def guarded_get_session(path, *a, **k):
        check(path)
        return get_session(path, *a, **k)

    def guarded_load_session(path, *a, **k):
        check(path)
        return load_session(path, *a, **k)

    def guarded_labels(path):
        check(path)
        return labels(path)
    data.get_session, data.load_session = guarded_get_session, guarded_load_session
    electrode_loss.electrode_labels = guarded_labels
    data.list_sessions = lambda *a, **k: (_ for _ in ()).throw(
        RuntimeError("blind E prep: list_sessions is disabled; only day 0 is read"))


# ---------------------------------------------------------------- inputs

def pool_by_electrode(spikes, unit_label, labels):
    """[T, N] unit counts -> [T, n_electrodes] counts, each electrode's units summed."""
    index = {}
    for i, lab in enumerate(labels):
        index[lab] = i
    pooled = np.zeros((spikes.shape[0], len(labels)), dtype=spikes.dtype)
    for u in range(spikes.shape[1]):
        pooled[:, index[str(unit_label[u])]] += spikes[:, u]
    return pooled


def setup():
    session = data.get_session(DAY0_PATH)
    labels = electrode_loss.electrode_labels(DAY0_PATH)
    train, val, test = split_trials(session["trial_ids"])
    pooled = pool_by_electrode(session["spikes"], session["unit_label"], labels)
    keep = active_units(pooled, train, session["bin_size"], h1.MIN_RATE_HZ)
    features = causal_gaussian_smooth(pooled[:, keep], h1.SMOOTH_SD_BINS)
    units_per = np.zeros(len(labels), int)
    for lab in session["unit_label"]:
        units_per[labels.index(str(lab))] += 1
    return {"session": session, "labels": labels, "train": train, "val": val, "test": test,
            "keep": keep, "X": features, "y": session["velocity"], "units_per_electrode": units_per}


# ---------------------------------------------------------------- decoders

def deep_model(kind, size, seed, d, allow_train):
    decoder = replication.make_deep(kind, size, seed, 0.0, False)
    config = model_cache.cache_config(decoder, INPUT_SPEC, h1.target_spec(d["session"]), DAY0, d["keep"],
                                      d["train"], d["val"])
    if allow_train:
        fit = lambda: decoder.fit(d["X"], d["y"], d["train"], d["val"])
    else:
        fit = must_not_train
    model, _, trained = model_cache.get_or_train(kind, config, fit, h1.MODELS)
    return model, trained


def must_not_train():
    raise AssertionError("cache miss: run --train-only (then the cache gate and suite) before scoring")


def select_size(kind, d, allow_train):
    """Seed-0 validation R² over the grid, then rule 10 at the edges, as replication.select_size."""
    scores = {}

    def score(size):
        if size not in scores:
            model, _ = deep_model(kind, size, 0, d, allow_train)
            scores[size] = float(model.val_r2)
        return scores[size]
    grid = GRIDS[kind]
    for size in grid:
        score(size)
    best = grid[0]
    for size in grid:
        if (scores[size], -size) > (scores[best], -best):
            best = size
    for up in (True, False):
        while True:
            edge = max(scores) if up else min(scores)
            if best != edge:
                break
            if up:
                nxt = best * 2
            else:
                nxt = best // 2
            if nxt < 8 or score(nxt) < scores[best] + replication.RULE10_GAIN:
                break
            best = nxt
    return best, scores


def linear_models(d, settings):
    s = d["session"]
    w, k = settings["Wiener"], settings["Kalman"]
    wiener = WienerDecoder(n_lags=int(w["n_lags"]), alpha=float(w["alpha"])).fit(d["X"], d["y"], d["train"])
    kalman = KalmanDecoder(state="pva", lag=int(k["lag"]), q_scale=float(k["q_scale"]),
                           r_shrink=float(k["r_shrink"])).fit(d["X"], d["y"], d["train"], position=s["position"],
                                                              bin_size=s["bin_size"])
    return {"Wiener": wiener, "Kalman": kalman}


def train_only():
    start_run([SELECTION_JSON])
    d = setup()
    selection = {"session": DAY0, "input": INPUT_SPEC, "n_channels": int(d["keep"].sum()),
                 "n_electrodes": len(d["labels"]), "linear": {}, "deep": {}}
    for name in ["Wiener", "Kalman"]:
        _, setting, val_r2 = per_area.fit_linear(name, d["X"], d["y"], d["train"], d["val"], d["session"])
        selection["linear"][name] = {"setting": {k: float(v) for k, v in setting.items()}, "val_r2": float(val_r2)}
        print(f"  {name}: {selection['linear'][name]}", flush=True)
    for kind in ["GRU", "Transformer"]:
        size, scores = select_size(kind, d, allow_train=True)
        selection["deep"][kind] = {"size": size, "val_r2": {str(k): v for k, v in sorted(scores.items())}}
        print(f"  {kind}: size {size}, val R² {selection['deep'][kind]['val_r2']}", flush=True)
        for seed in SEEDS:
            t0 = time.time()
            _, trained = deep_model(kind, size, seed, d, allow_train=True)
            print(f"    {kind} seed {seed}: {'trained' if trained else 'cached'} ({time.time() - t0:.0f} s)", flush=True)
    selection["files_opened"] = sorted(set(OPENED))
    SELECTION_JSON.write_text(json.dumps(selection, indent=2) + "\n")
    print(f"selection -> {SELECTION_JSON.relative_to(ROOT)}; files opened: {selection['files_opened']}")


def score():
    start_run([OUT_CSV])
    d = setup()
    selection = json.loads(SELECTION_JSON.read_text())
    settings = {name: selection["linear"][name]["setting"] for name in ["Wiener", "Kalman"]}
    models = {}
    for name, m in linear_models(d, settings).items():
        models[(name, 0)] = m
    for kind in ["GRU", "Transformer"]:
        size, scores = select_size(kind, d, allow_train=False)
        if size != selection["deep"][kind]["size"]:
            raise SystemExit(f"{kind}: re-derived size {size} differs from the selection file")
        for seed in SEEDS:
            models[(kind, seed)], _ = deep_model(kind, size, seed, d, allow_train=False)
    trials = ub.TestTrials(d["session"], d["test"])
    bins = trials.bins(np.ones(len(d["y"]), bool))
    counts = bootstrap.resample_counts(len(trials.ids), bootstrap.N_RESAMPLES)
    rows = []

    def add(decoder, quantity, value, note=""):
        rows.append({"decoder": decoder, "quantity": quantity, "value": value, "note": note})
    add("", "channels", int(d["keep"].sum()),
        f"of {len(d['labels'])} electrodes; {int((d['units_per_electrode'] > 0).sum())} carry a sorted unit; "
        f"0.5 Hz filter on the training block")
    add("", "test trials", len(trials.ids), "Experiment A test block (last 15%)")
    for name in ["Wiener", "Kalman", "GRU", "Transformer"]:
        name_seeds = [0] if name in ("Wiener", "Kalman") else SEEDS
        stats, per_seed = [], []
        for s in name_seeds:
            pred = models[(name, s)].predict(d["X"])
            stats.append(bootstrap.trial_stats(d["y"], pred, bins))
            m = metrics(d["y"][d["test"]], pred[d["test"]])
            per_seed.append(m["r2"])
            if name in ("Wiener", "Kalman"):
                setting = settings[name]
            else:
                setting = {"size": selection["deep"][name]["size"]}
            log_result({"experiment": "drift_day0", "session": d["session"]["session"], "decoder": name,
                        "condition": "electrode_pooled_day0", "seed": s, "split": "test", **m,
                        "params": json.dumps({"setting": setting, "n_channels": int(d["keep"].sum()),
                                              "input": INPUT_SPEC})})
        point, (low, high) = bootstrap.interval(stats, counts)
        floor = LINEAR_FLOOR if name in ("Wiener", "Kalman") else DEEP_FLOOR
        add(name, "clean test R² (seed mean)", round(point, 4), f"[{low:.3f}, {high:.3f}] trial bootstrap")
        if len(per_seed) > 1:
            add(name, "seed SD", round(float(np.std(per_seed, ddof=1)), 4), f"seeds {SEEDS}")
        if point >= floor:
            add(name, "testable (floor)", "yes", f"clean test R² >= {floor}")
        else:
            add(name, "testable (floor)", "no", f"clean test R² < {floor}: not testable for H4")
        print(f"  {name}: {point:.3f} [{low:.3f}, {high:.3f}]", flush=True)
    add("", "files opened", ", ".join(sorted(set(OPENED))), "day 0 only (guarded loaders)")
    with open(OUT_CSV, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["decoder", "quantity", "value", "note"])
        writer.writeheader()
        writer.writerows(rows)
    print(f"-> {OUT_CSV.relative_to(ROOT)}; files opened: {sorted(set(OPENED))}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-only", action="store_true")
    args = ap.parse_args()
    guard_day0_only()
    if args.train_only:
        train_only()
    else:
        score()
