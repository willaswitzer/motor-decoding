"""Experiment E-C: drift across days on monkey C, a replication of Experiment E (H4, H5).
Spec: docs/specs/experiment-e-c-v1.md (FROZEN 2026-12-08, sha256 d57bc6e08057; checked at start).

E's protocol (docs/specs/experiment-e-drift-v3.md) with monkey C's day 0 and sessions. This script imports
experiments/drift.py and reuses its functions unchanged (PCA, alignment maps, moment matching, calibration,
cached models, bootstrap, decision rules, score files). It replaces only what drift.py fixes to monkey M:
day 0 and its path, the session list and groups (windows rule, four groups), the per-array PC count (10 M1
PCs; C's day 0 records M1 only), loading a session (units on arrays day 0 lacks, C's 2016 PMd array, are
never read), the full-recalibration sessions (day 0, early and late only), and the model markers
("experiment": "drift_c_day0" for the day-0 prep's models, "drift_c" for the rest; models under
models/sub-C_<session>/).

Stages, run in this order, each from a clean tree with its outputs committed before the next:
  python experiments/drift_c.py --day0-train   # day-0 selection (C's validation block) and seeds 1-5 of the
                                               # H4 family; loaders guarded to day 0 (results/drift_c_day0_selection.json)
  python experiments/drift_c.py --day0-score   # day-0 test R² and the testability floor, day 0 only (results/drift_c_day0.csv)
  python experiments/drift_c.py --train-only   # GRU+dropout, PC Wiener and PC GRU selection and seeds, rule-13
                                               # models, full recalibration on the 9 window sessions (results/drift_c_selection.json)
  python experiments/drift_c.py                # score every included session; summary (results/drift_c_sessions.csv,
                                               # results/drift_c_summary.csv); every model must be cached
  python experiments/drift_c.py --summary-only COMMIT   # rebuild the outputs from scratch/drift_c_cache/COMMIT
  add --quick (and --allow-dirty) for a plumbing check: 3 later sessions, 1 seed, tiny models, scratch/quick.

Descriptive lines (spec, "Descriptive lines added at the freeze"; they never decide): H5 with the calibration
budget capped at 13 trials per late session (PC Wiener, CCA and Procrustes, both variants); H4 with medians
(four deciding decoders, both variants); the re-centering control (post hoc in E; PC Wiener, late group, both
variants). Every run stops if free disk space falls below 5 GiB.
"""
import argparse
import csv
import hashlib
import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np
from scipy.stats import rankdata, spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "checks"))
import bootstrap
import channel_loss_random as h1
import common
import data
import drift
import drift_day0
import per_area
import replication
from common import ROOT, log_result, metrics, quick_path, split_trials, start_run, verdict_prefix
from decoders import active_units
from e_c_session_metadata import session_metadata

SPEC = ROOT / "docs" / "specs" / "experiment-e-c-v1.md"
SPEC_SHA256 = "d57bc6e08057d666f69cf13fc605b67ce37ffca26ab83aeb10b3209ba46e6783"
DATA_DIR = ROOT / "data" / "sub-C"
DAY0 = "ses-CO-20131003"
DAY0_PATH = DATA_DIR / f"sub-C_{DAY0}_behavior+ecephys.nwb"
DAY0_DIR = "sub-C_" + DAY0
EARLY_M = (14, 32)
LATE_M = (462, 508)
MIN_WINDOW_SESSIONS = 3
MIN_REWARDED = 100
K_PCS = {"M1": 10}
CAP_TRIALS = 13
MIN_FREE_GIB = 5.0
# The spec's sessions ("Applied to monkey C"); the rules below must reproduce them or the run stops.
EXPECTED_EARLY = ["ses-CO-20131022", "ses-CO-20131023", "ses-CO-20131031", "ses-CO-20131101"]
EXPECTED_LATE = ["ses-CO-20150309", "ses-CO-20150311", "ses-CO-20150312", "ses-CO-20150313", "ses-CO-20150319"]
EXPECTED_INCLUDED = 52
EXPECTED_MIDDLE = 4
EXPECTED_BEYOND = 39
SYNC_DAY0 = ROOT / "checks" / "unit_synchrony_item15.json"
SYNC_LATER = ROOT / "checks" / "unit_synchrony_e_c.json"
PREP_JSON = ROOT / "results" / "drift_c_day0_selection.json"
DAY0_CSV = ROOT / "results" / "drift_c_day0.csv"
SELECTION_JSON = ROOT / "results" / "drift_c_selection.json"
SESSIONS_CSV = ROOT / "results" / "drift_c_sessions.csv"
SUMMARY_CSV = ROOT / "results" / "drift_c_summary.csv"
SCORE_CACHE = ROOT / "scratch" / "drift_c_cache"
VARIANTS = drift.VARIANTS
VARIANT_TAGS = drift.VARIANT_TAGS
GROUPS = ["early", "middle", "late", "beyond"]
CAPPED = f"capped at {CAP_TRIALS} trials"
RECENTERED = "re-centered (post hoc in E)"
H4_DECODERS = drift.H4_DECODERS
LINEAR = drift.LINEAR
PC_DECODERS = drift.PC_DECODERS
SEEDS = drift.SEEDS
FULL_SEEDS = drift.FULL_SEEDS
OPENED = []
GUARD = [None]


# ----------------------------------------------------------------------------- small helpers
def check_spec():
    actual = hashlib.sha256(SPEC.read_bytes()).hexdigest()
    if actual != SPEC_SHA256:
        raise SystemExit(f"{SPEC.name} sha256 {actual[:12]} is not the frozen {SPEC_SHA256[:12]}; stopping")


def check_disk():
    free = shutil.disk_usage(ROOT).free / 2 ** 30
    if free < MIN_FREE_GIB:
        raise SystemExit(f"STOP: free disk {free:.1f} GiB is below {MIN_FREE_GIB} GiB")


def prep_spec():
    spec = dict(h1.INPUT_SPEC)
    spec["pooling"] = "electrode"
    spec["subject"] = "C"
    spec["experiment"] = "drift_c_day0"
    return spec


def main_spec(**extra):
    spec = dict(h1.INPUT_SPEC)
    spec["pooling"] = "electrode"
    spec["subject"] = "C"
    spec["experiment"] = "drift_c"
    for key, value in extra.items():
        spec[key] = value
    return spec


def session_name_of(path):
    return Path(path).name.split("_")[1]


def model_dir_of(path):
    return "sub-C_" + session_name_of(path)


def out_path(path, quick):
    if quick:
        return quick_path(path)
    return path


def grid_of(kind, quick):
    if kind == "GRU":
        grid = replication.GRU_GRID
    else:
        grid = replication.TRANSFORMER_GRID
    if quick:
        return grid[:1]
    return grid


# ----------------------------------------------------------------------------- day-0 guard (prep stages)
def guard_day0_only():
    """Every loader the day-0 stages can reach refuses any file but C's day 0, before opening it."""
    def check(path):
        name = Path(path).name
        if DAY0 not in name or not name.startswith("sub-C_"):
            raise RuntimeError(f"E-C day-0 stage: refusing to read {name}; only sub-C {DAY0} may be read")
        OPENED.append(name)

    get_session = data.get_session
    load_session = data.load_session

    def guarded_get_session(path, *a, **k):
        check(path)
        return get_session(path, *a, **k)

    def guarded_load_session(path, *a, **k):
        check(path)
        return load_session(path, *a, **k)

    def refuse_list(*a, **k):
        raise RuntimeError("E-C day-0 stage: list_sessions is disabled; only day 0 is read")
    data.get_session = guarded_get_session
    data.load_session = guarded_load_session
    data.list_sessions = refuse_list
    GUARD[0] = check


def electrodes(path):
    """(labels, arrays) from the NWB electrodes table, through the day-0 guard when it is on."""
    if GUARD[0] is not None:
        GUARD[0](path)
    return drift.electrode_arrays(path)


def day0_labels():
    """Day 0's electrode labels and arrays (C: 96 M1), and the arrays day 0 records."""
    labels, arrays = electrodes(DAY0_PATH)
    day0_arrays = sorted(set(arrays.tolist()))
    return labels, arrays, day0_arrays


# ----------------------------------------------------------------------------- sessions, windows, groups
def window(bounds, days):
    """(bounds, how): M's bounds if >= 3 included sessions fall in them; otherwise the window of the same
    width starting at the first included session on or after M's lower bound (spec, "Windows")."""
    low, high = bounds
    inside = 0
    for day in days:
        if low <= day <= high:
            inside += 1
    if inside >= MIN_WINDOW_SESSIONS:
        return (low, high), "M's bounds"
    start = None
    for day in sorted(days):
        if day >= low:
            start = day
            break
    if start is None:
        return None, "no session on or after M's lower bound"
    return (start, start + (high - low)), "shifted (same width, first session on or after M's lower bound)"


def group_of(day, early, late):
    if early[0] <= day <= early[1]:
        return "early"
    if late[0] <= day <= late[1]:
        return "late"
    if day < early[0]:
        raise ValueError(f"day {day} precedes the early window")
    if day < late[0]:
        return "middle"
    return "beyond"


def session_rules(day0_arrays):
    """Included later sessions [(day, path, group)], excluded records, and the windows record. Rules read the
    NWB tables only (checks/e_c_session_metadata.session_metadata), never decoding output."""
    table = data.list_sessions(data_dir=DATA_DIR)
    paths = list(table.path)
    days_all = list(table.day)
    if session_name_of(paths[0]) != DAY0:
        raise SystemExit(f"C's first CO session is {paths[0].name}, not day 0 {DAY0}")
    first_date = table.date[0]
    included = []
    excluded = []
    for index in range(1, len(paths)):
        path = paths[index]
        day = int(days_all[index])
        record = session_metadata(path, first_date)
        if record["day"] != day:
            raise SystemExit(f"{path.name}: day {record['day']} differs from data.list_sessions' {day}")
        reasons = []
        for array in day0_arrays:
            if record["arrays"].get(array, {}).get("electrodes", 0) == 0:
                reasons.append(f"no {array} electrodes (missing array)")
        if record["rewarded_trials"] < MIN_REWARDED:
            reasons.append(f"{record['rewarded_trials']} rewarded trials < {MIN_REWARDED}")
        if not (record["has_go_cue_time"] and record["has_target_id"] and record["has_cursor_vel"]):
            reasons.append("missing go_cue_time, target_id or cursor_vel")
        if reasons:
            electrode_counts = {}
            for array, counts in record["arrays"].items():
                electrode_counts[array] = counts["electrodes"]
            excluded.append({"session": session_name_of(path), "day": day, "reason": "; ".join(reasons),
                             "electrodes": electrode_counts, "rewarded_trials": record["rewarded_trials"]})
            continue
        included.append((day, path))
    days = []
    for day, _ in included:
        days.append(day)
    early, early_how = window(EARLY_M, days)
    late, late_how = window(LATE_M, days)
    sessions = []
    counts = {"early": 0, "middle": 0, "late": 0, "beyond": 0}
    names = {"early": [], "late": []}
    for day, path in included:
        group = group_of(day, early, late)
        sessions.append((day, path, group))
        counts[group] += 1
        if group in names:
            names[group].append(session_name_of(path))
    too_few = counts["early"] < MIN_WINDOW_SESSIONS or counts["late"] < MIN_WINDOW_SESSIONS
    windows = {"early": list(early), "early_rule": early_how, "late": list(late), "late_rule": late_how,
               "counts": counts, "too_few_sessions": bool(too_few), "excluded": excluded}
    return sessions, excluded, windows, names


def check_expected(sessions, names):
    """The spec lists the sessions the rules give; any difference stops the run."""
    problems = []
    if names["early"] != EXPECTED_EARLY:
        problems.append(f"early {names['early']}")
    if names["late"] != EXPECTED_LATE:
        problems.append(f"late {names['late']}")
    if len(sessions) != EXPECTED_INCLUDED:
        problems.append(f"{len(sessions)} included")
    middle = 0
    beyond = 0
    for _, _, group in sessions:
        if group == "middle":
            middle += 1
        if group == "beyond":
            beyond += 1
    if middle != EXPECTED_MIDDLE or beyond != EXPECTED_BEYOND:
        problems.append(f"middle {middle}, beyond {beyond}")
    if problems:
        raise SystemExit(f"the rules no longer give the spec's sessions: {problems}")


# ----------------------------------------------------------------------------- one session's inputs
def load_day_c(path, labels0, day0_arrays, drop_units):
    """As drift.load_day, for monkey C: only units on arrays day 0 records are read (pooled onto day 0's
    electrodes, matched by label); units in drop_units are removed before pooling."""
    session = data.get_session(path)
    labels, arrays = electrodes(path)
    read_labels = []
    for label, array in zip(labels, arrays):
        if str(array) in day0_arrays:
            read_labels.append(label)
    if sorted(read_labels) != sorted(labels0):
        raise ValueError(f"{Path(path).name}: electrode labels of day 0's arrays differ from day 0's")
    unit_array = np.asarray(session["unit_array"]).astype(str)
    on_day0_arrays = np.isin(unit_array, day0_arrays)
    keep_units = on_day0_arrays.copy()
    keep_units[list(drop_units)] = False
    pooled = drift_day0.pool_by_electrode(session["spikes"][:, keep_units], session["unit_label"][keep_units], labels0)
    train, val, test = split_trials(session["trial_ids"])
    return {"session": session, "pooled": pooled, "train": train, "val": val, "test": test,
            "y": session["velocity"], "go": drift.go_table(session), "dropped_units": list(drop_units),
            "units_read": int(keep_units.sum()), "units_not_read": int((~on_day0_arrays).sum())}


def calibration_capped(d, cap):
    """The first min(floor(0.1 n_train), cap) training trials: (ids, bin mask, n_train)."""
    train_ids = drift.trials_in(d["session"], d["train"])
    n_cal = int(np.floor(drift.CAL_FRACTION * len(train_ids)))
    n_use = min(n_cal, cap)
    cal_ids = train_ids[:n_use]
    mask = np.isin(d["session"]["trial_ids"], cal_ids) & d["train"]
    return cal_ids, mask, len(train_ids)


def own_channel_pca_c(d, cal_mask, dims0, arrays0):
    """drift.own_channel_pca with C's per-array k (K_PCS, M1 only)."""
    own = active_units(d["pooled"], cal_mask, d["session"]["bin_size"], h1.MIN_RATE_HZ)
    X_own = drift.smooth(d["pooled"], own)
    arrays = arrays0[own]
    pca = []
    report = {}
    position = 0
    for array in K_PCS:
        idx = np.flatnonzero(arrays == array)
        k0 = dims0[position]
        position += 1
        if len(idx) == 0:
            raise ValueError(f"no own channels on {array} in the calibration bins")
        block = X_own[cal_mask][:, idx].astype(np.float64)
        mean = block.mean(0)
        rank = int(np.linalg.matrix_rank(block - mean))
        k = min(k0, len(idx), rank)
        _, _, vt = np.linalg.svd(block - mean, full_matrices=False)
        pca.append((idx, mean, vt[:k].T))
        report[array] = (int(len(idx)), int(k))
    return X_own, pca, own, report


# ----------------------------------------------------------------------------- day 0
class Day0C:
    """Day 0's channels, PCA and models for one variant (as drift.Day0, for monkey C)."""

    def __init__(self, variant, labels0, arrays0, day0_arrays, selection, allow_train, quick, rows):
        self.variant = variant
        session = data.get_session(DAY0_PATH)
        train = split_trials(session["trial_ids"])[0]
        rates = session["spikes"][train].mean(0) / session["bin_size"]
        drop = []
        if variant != "all units":
            drop = drift.cluster_drop_pairs(json.loads(SYNC_DAY0.read_text())["sub-C"], rates)
        self.d = load_day_c(DAY0_PATH, labels0, day0_arrays, drop)
        d = self.d
        self.channels = active_units(d["pooled"], d["train"], session["bin_size"], h1.MIN_RATE_HZ)
        self.channel_arrays = arrays0[self.channels]
        self.X = drift.smooth(d["pooled"], self.channels)
        self.total_rate = drift.total_rate(d)
        self.n_units = int(d["units_read"])
        self.mu0 = self.X[d["train"]].mean(0)
        self.sd0 = self.X[d["train"]].std(0)
        self.pca = drift.fit_pca(self.X, d["train"], self.channel_arrays)
        self.dims = drift.pc_dims(self.pca)
        if len(self.dims) != len(K_PCS):
            raise ValueError(f"day 0 PCA has {len(self.dims)} arrays, expected {len(K_PCS)}")
        self.Z = drift.pc_scores(self.X, self.pca)
        self.averages = drift.condition_averages(self.Z, d["go"], drift.trials_in(session, d["train"]))
        self.velocity_averages = drift.condition_averages(d["y"], d["go"], drift.trials_in(session, d["train"]))
        dedup = variant != "all units"
        seeds = drift.first(SEEDS, quick)
        duplicates = "kept"
        if dedup:
            duplicates = "dropped before pooling"
        pc_spec = main_spec(pcs=dict(zip(K_PCS, self.dims)), duplicates=duplicates)
        self.models = {}
        for name in LINEAR:
            self.models[(name, 0)] = drift.fit_linear(name, selection["linear"][name]["setting"], self.X, d)
        for kind in ["GRU", "Transformer"]:
            size = selection["deep"][kind]["size"]
            for s in seeds:
                if not dedup:
                    # The day-0 prep's models (trained by --day0-train; never trained here outside --quick).
                    self.models[(kind, s)] = drift.cached_deep(kind, kind, size, s, 0.0, prep_spec(), DAY0_DIR,
                                                               self.channels, self.X, d["y"], d["train"], d["val"],
                                                               quick, quick)
                else:
                    self.models[(kind, s)] = drift.cached_deep(kind, kind, size, s, 0.0,
                                                               main_spec(duplicates="dropped before pooling"),
                                                               DAY0_DIR, self.channels, self.X, d["y"], d["train"],
                                                               d["val"], allow_train, quick)
        if not dedup:
            for s in seeds:
                self.models[("GRU+dropout", s)] = drift.cached_deep("GRU+dropout", "GRU", selection["deep"]["GRU"]["size"],
                                                                    s, h1.TRAIN_DROPOUT, main_spec(), DAY0_DIR,
                                                                    self.channels, self.X, d["y"], d["train"], d["val"],
                                                                    allow_train, quick)
        if "pc_wiener" not in selection:
            _, setting, val_r2 = per_area.fit_linear("Wiener", self.Z, d["y"], d["train"], d["val"], session)
            selection["pc_wiener"] = {"setting": drift.float_values(setting), "val_r2": float(val_r2)}

            def score(size):
                model = drift.cached_deep("PC GRU", "GRU", size, 0, 0.0, pc_spec, DAY0_DIR, self.channels, self.Z,
                                          d["y"], d["train"], d["val"], allow_train, quick)
                return float(model.val_r2)
            size, scores = drift.select_size(score, grid_of("GRU", quick))
            recorded = {}
            for k in sorted(scores):
                recorded[str(k)] = scores[k]
            selection["pc_gru"] = {"size": size, "val_r2": recorded}
            selection["pc_dims"] = dict(zip(K_PCS, self.dims))
        self.models[("PC Wiener", 0)] = drift.fit_linear("PC Wiener", selection["pc_wiener"]["setting"], self.Z, d)
        for s in seeds:
            self.models[("PC GRU", s)] = drift.cached_deep("PC GRU", "GRU", selection["pc_gru"]["size"], s, 0.0, pc_spec,
                                                           DAY0_DIR, self.channels, self.Z, d["y"], d["train"],
                                                           d["val"], allow_train, quick)
        rows.append({"variant": variant, "session": DAY0, "day": 0, "group": "day 0", "decoder": "",
                     "condition": "channels", "value": int(self.channels.sum()),
                     "note": f"PC dims {dict(zip(K_PCS, self.dims))}; units dropped before pooling {drop}; "
                             f"sorted units read {self.n_units}; total rate {self.total_rate:.1f} Hz"})

    def inputs(self, name):
        if name.startswith("PC "):
            return self.Z
        return self.X


# ----------------------------------------------------------------------------- day-0 stages
def day0_inputs(labels0, day0_arrays):
    d = load_day_c(DAY0_PATH, labels0, day0_arrays, [])
    channels = active_units(d["pooled"], d["train"], d["session"]["bin_size"], h1.MIN_RATE_HZ)
    return d, channels, drift.smooth(d["pooled"], channels)


def day0_train(quick):
    labels0, arrays0, day0_arrays = day0_labels()
    d, channels, X = day0_inputs(labels0, day0_arrays)
    with_units = int((d["pooled"].sum(0) > 0).sum())
    selection = {"session": DAY0, "subject": "C", "spec_sha256": SPEC_SHA256[:12], "input": prep_spec(),
                 "n_channels": int(channels.sum()), "n_electrodes": len(labels0),
                 "electrodes_with_spikes": with_units, "arrays": day0_arrays, "linear": {}, "deep": {}}
    for name in LINEAR:
        _, setting, val_r2 = per_area.fit_linear(name, X, d["y"], d["train"], d["val"], d["session"])
        selection["linear"][name] = {"setting": drift.float_values(setting), "val_r2": float(val_r2)}
        print(f"  {name}: selected on validation", flush=True)
    for kind in ["GRU", "Transformer"]:
        def score(size):
            check_disk()
            model = drift.cached_deep(kind, kind, size, 0, 0.0, prep_spec(), DAY0_DIR, channels, X, d["y"],
                                      d["train"], d["val"], True, quick)
            return float(model.val_r2)
        size, scores = drift.select_size(score, grid_of(kind, quick))
        recorded = {}
        for k in sorted(scores):
            recorded[str(k)] = scores[k]
        selection["deep"][kind] = {"size": size, "val_r2": recorded}
        print(f"  {kind}: size selected", flush=True)
        for seed in drift.first(SEEDS, quick):
            check_disk()
            t0 = time.time()
            drift.cached_deep(kind, kind, size, seed, 0.0, prep_spec(), DAY0_DIR, channels, X, d["y"], d["train"],
                              d["val"], True, quick)
            print(f"    {kind} seed {seed} ready ({time.time() - t0:.0f} s)", flush=True)
    selection["files_opened"] = sorted(set(OPENED))
    path = out_path(PREP_JSON, quick)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(selection, indent=2) + "\n")
    print(f"day-0 selection -> {path}; files opened: {selection['files_opened']}", flush=True)


def day0_score(quick):
    labels0, arrays0, day0_arrays = day0_labels()
    d, channels, X = day0_inputs(labels0, day0_arrays)
    selection = json.loads(out_path(PREP_JSON, quick).read_text())
    models = {}
    for name in LINEAR:
        models[(name, 0)] = drift.fit_linear(name, selection["linear"][name]["setting"], X, d)
    for kind in ["GRU", "Transformer"]:
        def score(size):
            model = drift.cached_deep(kind, kind, size, 0, 0.0, prep_spec(), DAY0_DIR, channels, X, d["y"],
                                      d["train"], d["val"], False, quick)
            return float(model.val_r2)
        size, _ = drift.select_size(score, grid_of(kind, quick))
        if size != selection["deep"][kind]["size"]:
            raise SystemExit(f"{kind}: re-derived size {size} differs from the selection file")
        for seed in drift.first(SEEDS, quick):
            models[(kind, seed)] = drift.cached_deep(kind, kind, size, seed, 0.0, prep_spec(), DAY0_DIR, channels, X,
                                                     d["y"], d["train"], d["val"], False, quick)
    bins = drift.test_bins(d)
    counts = bootstrap.resample_counts(len(bins), bootstrap.N_RESAMPLES)
    rows = []

    def add(decoder, quantity, value, note=""):
        rows.append({"decoder": decoder, "quantity": quantity, "value": value, "note": note})
    add("", "channels", int(channels.sum()), f"of {len(labels0)} M1 electrodes; 0.5 Hz filter on the training block")
    add("", "test trials", len(bins), "Experiment A test block (last 15%)")
    for name in H4_DECODERS:
        if name in LINEAR:
            name_seeds = [0]
        else:
            name_seeds = drift.first(SEEDS, quick)
        stats = []
        per_seed = []
        for s in name_seeds:
            prediction = models[(name, s)].predict(X)
            stats.append(bootstrap.trial_stats(d["y"], prediction, bins))
            m = metrics(d["y"][d["test"]], prediction[d["test"]])
            per_seed.append(m["r2"])
            log_result({"experiment": "drift_c_day0", "session": d["session"]["session"], "decoder": name,
                        "condition": "electrode_pooled_day0", "seed": s, "split": "test", **m,
                        "params": json.dumps({"n_channels": int(channels.sum()), "input": prep_spec()})})
        point, (low, high) = bootstrap.interval(stats, counts)
        floor = replication.DEEP_FLOOR
        if name in LINEAR:
            floor = replication.LINEAR_FLOOR
        add(name, "clean test R² (seed mean)", round(point, 4), f"[{low:.3f}, {high:.3f}] trial bootstrap")
        if len(per_seed) > 1:
            add(name, "seed SD", round(float(np.std(per_seed, ddof=1)), 4), f"seeds {name_seeds}")
        if point >= floor:
            add(name, "testable (floor)", "yes", f"clean test R² >= {floor}")
        else:
            add(name, "testable (floor)", "no", f"clean test R² < {floor}: not testable for H4")
        print(f"  {name}: day-0 test R² {point:.3f} [{low:.3f}, {high:.3f}]", flush=True)
    add("", "files opened", ", ".join(sorted(set(OPENED))), "day 0 only (guarded loaders)")
    path = out_path(DAY0_CSV, quick)
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["decoder", "quantity", "value", "note"])
        writer.writeheader()
        writer.writerows(rows)
    print(f"-> {path}; files opened: {sorted(set(OPENED))}", flush=True)


# ----------------------------------------------------------------------------- later sessions
def full_recalibration_c(name, d, selection, arrays0, session_dir, allow_train, quick):
    """drift.full_recalibration for monkey C: day d's own 0.5 Hz channels, the day-0 settings and sizes; models
    marked "drift_c" under models/sub-C_<session>/."""
    session = d["session"]
    channels = active_units(d["pooled"], d["train"], session["bin_size"], h1.MIN_RATE_HZ)
    X = drift.smooth(d["pooled"], channels)
    out = {}
    if name in LINEAR:
        out[0] = drift.fit_linear(name, selection["linear"][name]["setting"], X, d)
    elif name == "PC Wiener":
        pca = drift.fit_pca(X, d["train"], arrays0[channels])
        Z = drift.pc_scores(X, pca)
        out[0] = drift.fit_linear("PC Wiener", selection["pc_wiener"]["setting"], Z, d)
        X = Z
    else:
        size = selection["deep"][name]["size"]
        for s in drift.first(FULL_SEEDS, quick):
            out[s] = drift.cached_deep(name, name, size, s, 0.0, main_spec(condition="full_recalibration"), session_dir,
                                       channels, X, d["y"], d["train"], d["val"], allow_train, quick)
    return out, X


def session_predictions_c(day0, d, group, session_dir, selection, arrays0, allow_train, quick, info):
    """As drift.session_predictions, plus (late group only) the capped-budget aligned PC Wiener and the
    re-centering control; full recalibration on the early and late groups only (spec)."""
    X = drift.smooth(d["pooled"], day0.channels)
    cal_ids, cal_mask, n_train = drift.calibration(d)
    preds = {}

    def put(name, condition, seed, prediction):
        preds.setdefault((name, condition), {})[seed] = prediction
    renorm = drift.moment_match(X, cal_mask, day0.mu0, day0.sd0)
    Z_naive = drift.pc_scores(X, day0.pca)
    X_own, pca_d, own, own_report = own_channel_pca_c(d, cal_mask, day0.dims, arrays0)
    Zd = drift.pc_scores(X_own, pca_d)
    dims_d = drift.pc_dims(pca_d)
    aligned = {}
    targets = []
    for method in ["CCA", "Procrustes"]:
        aligned[method], targets = drift.aligned_scores(Zd, d, cal_ids, day0.averages, day0.dims, dims_d, method)
    own_counts = {}
    own_dims = {}
    for array in own_report:
        own_counts[array] = own_report[array][0]
        own_dims[array] = own_report[array][1]
    info["group"] = group
    info["aligned_own_channels"] = own_counts
    info["aligned_dims"] = own_dims
    info["aligned_own_channels_not_day0"] = int((own & ~day0.channels).sum())
    info["aligned_reduced_k"] = bool(dims_d != day0.dims)
    info["n_cal"] = len(cal_ids)
    info["n_train_trials"] = n_train
    info["targets_in_calibration"] = len(targets)
    info["units_not_read"] = d["units_not_read"]
    for (name, seed), model in day0.models.items():
        if name.startswith("PC "):
            put(name, "naive", seed, model.predict(Z_naive))
            for method, Za in aligned.items():
                put(name, f"aligned ({method})", seed, model.predict(Za))
        else:
            put(name, "naive", seed, model.predict(X))
            if name in H4_DECODERS or name == "GRU+dropout":
                put(name, "re-normalized", seed, model.predict(renorm))
    if group == "late":
        cap_ids, cap_mask, _ = calibration_capped(d, CAP_TRIALS)
        X_cap, pca_cap, _, cap_report = own_channel_pca_c(d, cap_mask, day0.dims, arrays0)
        Z_cap = drift.pc_scores(X_cap, pca_cap)
        dims_cap = drift.pc_dims(pca_cap)
        model = day0.models[("PC Wiener", 0)]
        cap_targets = []
        for method in ["CCA", "Procrustes"]:
            Za, cap_targets = drift.aligned_scores(Z_cap, d, cap_ids, day0.averages, day0.dims, dims_cap, method)
            put("PC Wiener", f"aligned ({method}, {CAPPED})", 0, model.predict(Za))
        cap_dims = {}
        for array in cap_report:
            cap_dims[array] = cap_report[array][1]
        info["capped_n_cal"] = len(cap_ids)
        info["capped_targets"] = len(cap_targets)
        info["capped_dims"] = cap_dims
        put("PC Wiener", RECENTERED, 0, model.predict(drift.pc_scores(renorm, day0.pca)))
        info["recentering_zero_sd_channels"] = int((X[cal_mask].std(0) == 0).sum())
    if day0.variant == "all units" and group in ("early", "late"):
        for name in H4_DECODERS + ["PC Wiener"]:
            models, X_full = full_recalibration_c(name, d, selection, arrays0, session_dir, allow_train, quick)
            for seed, model in models.items():
                put(name, "full recalibration", seed, model.predict(X_full))
    active_d = active_units(d["pooled"], d["train"], d["session"]["bin_size"], h1.MIN_RATE_HZ)
    info["day0_channels_below_filter_on_day_d"] = int((day0.channels & ~active_d).sum())
    info["day_d_channels_unused"] = int((active_d & ~day0.channels).sum())
    info["channel_survival"] = float((day0.channels & active_d).sum() / day0.channels.sum())
    info["total_rate_vs_day0"] = drift.total_rate(d) / day0.total_rate
    info["n_sorted_units"] = int(d["units_read"])
    vel_d = drift.condition_averages(d["y"], d["go"], drift.trials_in(d["session"], d["train"]))
    a = []
    b = []
    for target in sorted(set(vel_d) & set(day0.velocity_averages)):
        a.append(vel_d[target].ravel())
        b.append(day0.velocity_averages[target].ravel())
    info["behaviour_similarity"] = float(np.corrcoef(np.concatenate(a), np.concatenate(b))[0, 1])
    return preds


# ----------------------------------------------------------------------------- main stages
def quick_sessions(sessions):
    out = []
    for wanted in ["early", "late", "beyond"]:
        for item in sessions:
            if item[2] == wanted:
                out.append(item)
                break
    return out


def run(train_only, quick):
    labels0, arrays0, day0_arrays = day0_labels()
    prep = json.loads(out_path(PREP_JSON, quick).read_text())
    if train_only or quick:
        selection = {"linear": prep["linear"], "deep": prep["deep"]}
    else:
        selection = json.loads(SELECTION_JSON.read_text())
    allow_train = train_only or quick
    sessions, excluded, windows, names = session_rules(day0_arrays)
    check_expected(sessions, names)
    print(f"sessions: {len(sessions)} included, {len(excluded)} excluded; windows early {windows['early']} "
          f"({windows['early_rule']}), late {windows['late']} ({windows['late_rule']}); counts {windows['counts']}",
          flush=True)
    if quick:
        sessions = quick_sessions(sessions)
    sync_later = json.loads(SYNC_LATER.read_text())
    t0 = time.time()
    commit = common._git_commit()
    expected = []
    for _, path, _ in sessions:
        expected.append(session_name_of(path))
    per_variant = []
    folder = None
    bins0 = None
    for variant in VARIANTS:
        check_disk()
        day0_rows = []
        day0 = Day0C(variant, labels0, arrays0, day0_arrays, selection, allow_train, quick, day0_rows)
        if variant == "all units" and (train_only or quick):
            selection["windows"] = windows
            selection["excluded_sessions"] = excluded
            path = out_path(SELECTION_JSON, quick)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(selection, indent=2) + "\n")
        print(f"[{variant}] day 0 ready ({time.time() - t0:.0f} s)", flush=True)
        stats0 = {}
        if not train_only:
            bins0 = drift.test_bins(day0.d)
            for (name, seed), model in day0.models.items():
                stats0.setdefault(name, {})[seed] = bootstrap.trial_stats(day0.d["y"], model.predict(day0.inputs(name)), bins0)
            folder = out_path(SCORE_CACHE, quick) / commit / VARIANT_TAGS[variant]
            folder.mkdir(parents=True, exist_ok=True)
            entries = []
            for name, by_seed in stats0.items():
                for seed, array in by_seed.items():
                    entries.append(([name, seed], array))
            drift.save_stats(folder / "day0", entries, {"variant": variant, "dims0": day0.dims, "n_test0": len(bins0),
                                                        "day0_rows": day0_rows, "expected_sessions": expected,
                                                        "excluded": excluded, "windows": windows, "commit": commit})
        stats = {}
        n_trials = {}
        infos = {}
        for day, path, group in sessions:
            check_disk()
            session_name = session_name_of(path)
            if train_only:
                if variant == "all units" and group in ("early", "late"):
                    d = load_day_c(path, labels0, day0_arrays, [])
                    for name in ["GRU", "Transformer"]:
                        full_recalibration_c(name, d, selection, arrays0, model_dir_of(path), allow_train, quick)
                    print(f"  [{variant}] {session_name} (+{day}, {group}): full-recalibration models ready "
                          f"({time.time() - t0:.0f} s)", flush=True)
                continue
            drop = []
            if variant != "all units":
                session = data.get_session(path)
                train = split_trials(session["trial_ids"])[0]
                rates = session["spikes"][train].mean(0) / session["bin_size"]
                drop = drift.cluster_drop_pairs(sync_later[session_name], rates)
            d = load_day_c(path, labels0, day0_arrays, drop)
            info = {"dropped_units": drop}
            preds = session_predictions_c(day0, d, group, model_dir_of(path), selection, arrays0, allow_train, quick,
                                          info)
            infos[session_name] = (day, info)
            bins = drift.test_bins(d)
            n_trials[session_name] = len(bins)
            session_stats = {}
            for key, by_seed in preds.items():
                for seed, prediction in by_seed.items():
                    session_stats.setdefault(key, {})[seed] = bootstrap.trial_stats(d["y"], prediction, bins)
                    stats.setdefault(key, {}).setdefault(session_name, {})[seed] = session_stats[key][seed]
                    m = metrics(d["y"][d["test"]], prediction[d["test"]])
                    log_result({"experiment": "drift_c", "session": d["session"]["session"], "decoder": key[0],
                                "condition": f"{key[1]} [{variant}]", "seed": seed, "split": "test", **m,
                                "params": json.dumps({"day": day, "group": group, "variant": variant})})
            drift.save_session_scores(folder, session_name, day, info, len(bins), session_stats)
            print(f"  [{variant}] {session_name} (+{day}, {group}) scored ({time.time() - t0:.0f} s)", flush=True)
        if train_only:
            continue
        per_variant.append({"variant": variant, "dims0": day0.dims, "n_test0": len(bins0), "stats0": stats0,
                            "stats": stats, "n_trials": n_trials, "infos": infos, "day0_rows": day0_rows,
                            "excluded": excluded, "windows": windows})
    if train_only:
        print(f"train-only done ({time.time() - t0:.0f} s)", flush=True)
        return
    print(f"scores saved under {out_path(SCORE_CACHE, quick) / commit}", flush=True)
    rows, summary = build_outputs(per_variant, quick)
    write_outputs(rows, summary, quick)


# ----------------------------------------------------------------------------- summary
def summarize_c(variant, dims0, n_test0, stats0, stats, n_trials, infos, windows, rows, summary, quick):
    """drift.summarize with C's four groups and the spec's added lines (descriptive; never deciding)."""
    names = list(infos)
    days = {}
    group_by = {}
    for name in names:
        days[name] = infos[name][0]
        group_by[name] = infos[name][1]["group"]
    groups = {}
    for group in GROUPS:
        groups[group] = []
    for name in names:
        groups[group_by[name]].append(name)
    for group in list(groups):
        if not groups[group]:
            del groups[group]
    n_resamples = bootstrap.N_RESAMPLES
    if quick:
        n_resamples = 200
    boot = drift.Bootstrap(groups, n_trials, n_test0, n_resamples)
    once0 = np.ones((1, n_test0))
    too_few = windows["too_few_sessions"]

    def add_summary(quantity, decoder, value, low="", high="", note=""):
        summary.append({"variant": variant, "quantity": quantity, "decoder": decoder, "value": value,
                        "ci_low": low, "ci_high": high, "note": note})

    add_summary("windows (spec rule)", "", f"early {windows['early']}; late {windows['late']}",
                note=f"early: {windows['early_rule']}; late: {windows['late_rule']}; sessions per group "
                     f"{windows['counts']}; too few sessions: {too_few}")
    day0_r2 = {}
    testable = {}
    for name in stats0:
        seeds = sorted(stats0[name])
        point, (low, high) = bootstrap.interval(drift.by_seeds(stats0[name], seeds), bootstrap.resample_counts(n_test0))
        day0_r2[name] = point
        floor = replication.DEEP_FLOOR
        if name in LINEAR:
            floor = replication.LINEAR_FLOOR
        testable[name] = point >= floor
        add_summary("day-0 test R²", name, point, low, high, f"seeds {seeds}; testable {testable[name]}")
    if variant == "all units":
        for name in H4_DECODERS + ["PC Wiener"]:
            seeds = sorted(stats0[name])
            if name not in LINEAR and name != "PC Wiener":
                kept = []
                for s in seeds:
                    if s in FULL_SEEDS:
                        kept.append(s)
                seeds = kept
            point, (low, high) = bootstrap.interval(drift.by_seeds(stats0[name], seeds), bootstrap.resample_counts(n_test0))
            add_summary("full recalibration R², day 0 (its own day-0 decoders; descriptive)", name, point, low, high,
                        f"seeds {seeds}")
    for (name, condition), by_session in stats.items():
        seeds0 = sorted(stats0[name])
        for session_name, by_seed in by_session.items():
            seeds = sorted(by_seed)
            point, (low, high) = bootstrap.interval(drift.by_seeds(by_seed, seeds),
                                                    bootstrap.resample_counts(n_trials[session_name]))
            note = f"seeds {seeds}"
            if condition in ("naive", "re-normalized") and seeds == seeds0:
                once = np.ones((1, n_trials[session_name]))
                k = drift.seed_matched_k(drift.r2_rows(drift.by_seeds(by_seed, seeds), once),
                                         drift.r2_rows(drift.by_seeds(stats0[name], seeds), once0))
                note += f"; K {float(k[0]):.4f}"
            rows.append({"variant": variant, "session": session_name, "day": days[session_name],
                         "group": group_by[session_name], "decoder": name, "condition": condition,
                         "value": point, "note": f"[{low:.3f}, {high:.3f}] {note}"})
    for session_name, (day, info) in infos.items():
        rows.append({"variant": variant, "session": session_name, "day": day, "group": group_by[session_name],
                     "decoder": "", "condition": "session info", "value": "", "note": json.dumps(info)})

    def k_values(name, condition):
        seeds = sorted(stats0[name])
        r2_0 = drift.r2_rows(drift.by_seeds(stats0[name], seeds), boot.counts0)
        point_0 = drift.r2_rows(drift.by_seeds(stats0[name], seeds), once0)[:, 0]
        point = {}
        per_seed_point = {}
        per_group = {}
        for group, members in groups.items():
            n = len(members)
            per_session = []
            for session_name in members:
                by_seed = stats[(name, condition)][session_name]
                once = np.ones((1, n_trials[session_name]))
                p = drift.r2_rows(drift.by_seeds(by_seed, seeds), once)[:, 0]
                point[session_name] = float((p / point_0).mean())
                for i, s in enumerate(seeds):
                    per_seed_point.setdefault(s, {})[session_name] = float(p[i] / point_0[i])
                r2_d = drift.r2_rows(drift.by_seeds(by_seed, seeds), boot.counts[session_name])
                r2_0_rows = np.repeat(r2_0, n, axis=1)
                per_session.append(drift.seed_matched_k(r2_d, r2_0_rows))
            per_group[group] = drift.gather(per_session, boot.draws[group])
        return point, per_group, per_seed_point

    # H4.
    holds = {}
    for name in H4_DECODERS + ["GRU+dropout"]:
        if name not in stats0:
            continue
        for condition in ["naive", "re-normalized"]:
            point, per_group, per_seed_point = k_values(name, condition)
            early = drift.values_of(point, groups["early"])
            late = drift.values_of(point, groups["late"])
            diff = float(np.mean(late) - np.mean(early))
            boot_diff = per_group["late"].mean(1) - per_group["early"].mean(1)
            low, high = bootstrap.percentile_ci(boot_diff)
            seed_diffs = []
            for s, by_session in per_seed_point.items():
                seed_diffs.append(np.mean(drift.values_of(by_session, groups["late"]))
                                  - np.mean(drift.values_of(by_session, groups["early"])))
            se = np.sqrt(np.var(late, ddof=1) / len(late) + np.var(early, ddof=1) / len(early))
            if len(seed_diffs) > 1:
                se = np.sqrt(se ** 2 + np.var(seed_diffs, ddof=1) / len(seed_diffs))
            tag = ""
            if condition != "naive":
                tag = " (re-normalized; descriptive)"
            add_summary("H4 mean K(late) - mean K(early)" + tag, name, diff, low, high,
                        f"seed-and-session 2·SE {2 * se:.4f}")
            add_summary("early-group mean K (descriptive)" + tag, name, float(np.mean(early)),
                        *bootstrap.percentile_ci(per_group["early"].mean(1)))
            add_summary("late-group mean K (descriptive)" + tag, name, float(np.mean(late)),
                        *bootstrap.percentile_ci(per_group["late"].mean(1)))
            xs = []
            ys = []
            for session_name, value in point.items():
                xs.append(np.log10(days[session_name]))
                ys.append(value)
            slope = float(np.polyfit(xs, ys, 1)[0])
            bx = []
            by = []
            for group, members in groups.items():
                logs = np.log10(drift.values_of(days, members))
                bx.append(logs[boot.draws[group]])
                by.append(per_group[group])
            bx = np.concatenate(bx, 1)
            by = np.concatenate(by, 1)
            bxc = bx - bx.mean(1, keepdims=True)
            slopes = (bxc * (by - by.mean(1, keepdims=True))).sum(1) / (bxc ** 2).sum(1)
            add_summary("slope of K on log10(days) (descriptive)" + tag, name, slope, *bootstrap.percentile_ci(slopes),
                        note=f"{len(xs)} sessions; resampled within {list(groups)}")
            if condition == "naive" and name in H4_DECODERS:
                holds[name] = high < 0
                add_summary("H4 holds for decoder", name, str(holds[name]), note=f"testable {testable[name]}")
                median_diff = float(np.median(late) - np.median(early))
                m_low, m_high = bootstrap.percentile_ci(np.median(per_group["late"], axis=1)
                                                        - np.median(per_group["early"], axis=1))
                add_summary("H4 median K(late) - median K(early) (descriptive; post hoc in E, pre-declared in E-C)",
                            name, median_diff, m_low, m_high,
                            f"same resamples as H4; CI entirely below 0: {m_high < 0}; never decides H4")
    survival = {}
    for session_name in names:
        survival[session_name] = infos[session_name][1]["channel_survival"]
    xs_log = []
    xs_surv = []
    for session_name in names:
        xs_log.append(np.log10(days[session_name]))
        xs_surv.append(survival[session_name])
    r_days_survival = float(np.corrcoef(xs_log, xs_surv)[0, 1])
    collinear = abs(r_days_survival) >= drift.COLLINEAR_R
    vif = "inf"
    if abs(r_days_survival) < 1:
        vif = f"{1 / (1 - r_days_survival ** 2):.2f}"
    note = f"VIF {vif}; {len(names)} sessions"
    if collinear:
        note += ("; |r| >= 0.7: the days and survival effects cannot be separated well with these sessions, so a "
                 "wide coefficient interval is not evidence of no effect")
    add_summary("Pearson r, log10(days) vs channel survival (descriptive)", "", r_days_survival, note=note)
    for name in H4_DECODERS + ["GRU+dropout"]:
        if name not in stats0:
            continue
        point, per_group, _ = k_values(name, "naive")
        ks = []
        ss = []
        ls = []
        bk = []
        bs = []
        bl = []
        for group, members in groups.items():
            for m in members:
                ks.append(point[m])
                ss.append(survival[m])
                ls.append(np.log10(days[m]))
            bk.append(per_group[group])
            bs.append(np.array(drift.values_of(survival, members))[boot.draws[group]])
            bl.append(np.log10(drift.values_of(days, members))[boot.draws[group]])
        bk = np.concatenate(bk, 1)
        bs = np.concatenate(bs, 1)
        bl = np.concatenate(bl, 1)
        rho = float(spearmanr(ss, ks)[0])
        rk = rankdata(bk, axis=1)
        rs = rankdata(bs, axis=1)
        rk = rk - rk.mean(1, keepdims=True)
        rs = rs - rs.mean(1, keepdims=True)
        denominator = np.sqrt((rk ** 2).sum(1) * (rs ** 2).sum(1))
        valid = denominator > 0
        rhos = (rk * rs).sum(1)[valid] / denominator[valid]
        add_summary("Spearman K(d) vs channel survival (descriptive)", name, rho, *bootstrap.percentile_ci(rhos),
                    note=f"{len(ks)} sessions; {int((~valid).sum())} resamples with tied ranks dropped")
        design = np.column_stack([np.ones(len(ks)), ls, ss])
        coef = np.linalg.lstsq(design, np.array(ks), rcond=None)[0]
        boot_coef = []
        for b in range(bk.shape[0]):
            db = np.column_stack([np.ones(bk.shape[1]), bl[b], bs[b]])
            if np.linalg.matrix_rank(db) == 3:
                boot_coef.append(np.linalg.lstsq(db, bk[b], rcond=None)[0])
        boot_coef = np.array(boot_coef)
        days_ci = (float("nan"), float("nan"))
        survival_ci = (float("nan"), float("nan"))
        if len(boot_coef) > 0:
            days_ci = bootstrap.percentile_ci(boot_coef[:, 1])
            survival_ci = bootstrap.percentile_ci(boot_coef[:, 2])
        fit_note = f"{len(boot_coef)} of {bk.shape[0]} resamples of full rank"
        add_summary("K ~ log10(days) + survival: log10(days) coefficient (descriptive)", name, float(coef[1]),
                    *days_ci, note=f"slope with channel survival held fixed; {fit_note}")
        add_summary("K ~ log10(days) + survival: survival coefficient (descriptive)", name, float(coef[2]),
                    *survival_ci, note=f"K per unit of channel survival; {fit_note}")
    verdict = drift.decide_h4(holds, testable)
    if too_few:
        verdict = "inconclusive (too few sessions)"
    hold_names = []
    fail_names = []
    for name in H4_DECODERS:
        if holds[name]:
            hold_names.append(name)
        else:
            fail_names.append(name)
    add_summary("H4 verdict", "", verdict, note=f"holds: {hold_names}; does not hold: {fail_names}")

    def recovery(late, boot_h5, name, condition, seeds, r2_0, point_0):
        """(point R, [B] resampled R, point gain, [B] gain, point drop, [B] drop) for one aligned condition."""
        n = len(late)
        gains = []
        drops = []
        gains_b = []
        drops_b = []
        for session_name in late:
            once = np.ones((1, n_trials[session_name]))
            naive = stats[(name, "naive")][session_name]
            other = stats[(name, condition)][session_name]
            r_naive = drift.r2_rows(drift.by_seeds(naive, seeds), once).mean()
            r_other = drift.r2_rows(drift.by_seeds(other, sorted(other)), once).mean()
            gains.append(r_other - r_naive)
            drops.append(point_0 - r_naive)
            rn = drift.r2_rows(drift.by_seeds(naive, seeds), boot_h5.counts[session_name]).mean(0)
            ro = drift.r2_rows(drift.by_seeds(other, sorted(other)), boot_h5.counts[session_name]).mean(0)
            gains_b.append(ro - rn)
            drops_b.append(np.repeat(r2_0, n) - rn)
        g = drift.gather(gains_b, boot_h5.draws["late"]).mean(1)
        dr = drift.gather(drops_b, boot_h5.draws["late"]).mean(1)
        return float(np.mean(gains) / np.mean(drops)), g / dr, float(np.mean(gains)), g, float(np.mean(drops)), dr

    def h5_family(late, boot_h5, tag, role, deciding):
        n = len(late)
        below = 0
        for session_name in late:
            if infos[session_name][1]["targets_in_calibration"] < drift.MIN_TARGETS:
                below += 1
        add_summary(f"late sessions with calibration covering < 6 targets{tag}", "", below, note=f"of {n}")
        for name in PC_DECODERS:
            seeds = sorted(stats0[name])
            r2_0 = drift.r2_rows(drift.by_seeds(stats0[name], seeds), boot_h5.counts0).mean(0)
            point_0 = float(drift.r2_rows(drift.by_seeds(stats0[name], seeds), once0).mean())
            boot_r = {}
            point_r = {}
            for method in ["CCA", "Procrustes"]:
                r, r_b, gain, g, drop, dr = recovery(late, boot_h5, name, f"aligned ({method})", seeds, r2_0, point_0)
                point_r[method] = r
                boot_r[method] = r_b
                r_ci = bootstrap.percentile_ci(r_b)
                drop_ci = bootstrap.percentile_ci(dr)
                add_summary(f"H5 late-group drop (day 0 - naive) [{method}]{tag}", name, drop, *drop_ci)
                add_summary(f"H5 late-group gain (aligned - naive) [{method}]{tag}", name, gain, *bootstrap.percentile_ci(g))
                n_cals = []
                for session_name in late:
                    n_cals.append(infos[session_name][1]["n_cal"])
                add_summary(f"H5 recovery R [{method}]{tag}", name, r, *r_ci, note=f"n_cal per session: {n_cals}")
                full_gap = []
                naive_points = []
                for session_name in late:
                    once = np.ones((1, n_trials[session_name]))
                    r_naive = drift.r2_rows(drift.by_seeds(stats[(name, "naive")][session_name], seeds), once).mean()
                    naive_points.append(r_naive)
                    if (name, "full recalibration") in stats and session_name in stats[(name, "full recalibration")]:
                        full = stats[(name, "full recalibration")][session_name]
                        full_gap.append(drift.r2_rows(drift.by_seeds(full, sorted(full)), once).mean() - r_naive)
                if len(full_gap) == len(late):
                    add_summary(f"recovery over the full-recalibration gap (secondary) [{method}]{tag}", name,
                                float(gain / np.mean(full_gap)))
                if name == "PC Wiener" and method == "CCA":
                    verdict_h5 = drift.decide_h5(r_ci, drop_ci, below, n)
                    if too_few:
                        verdict_h5 = "inconclusive (too few sessions)"
                    add_summary(f"H5 verdict{tag}", "", verdict_h5,
                                note=f"{role}PC Wiener, CCA; gates (feasibility, drop) checked first; late sessions: {late}")
            if deciding and name == "PC Wiener":
                capped_targets = []
                capped_n = []
                for session_name in late:
                    capped_targets.append(infos[session_name][1]["capped_targets"])
                    capped_n.append(infos[session_name][1]["capped_n_cal"])
                for method in ["CCA", "Procrustes"]:
                    r, r_b, gain, g, drop, dr = recovery(late, boot_h5, name, f"aligned ({method}, {CAPPED})", seeds,
                                                         r2_0, point_0)
                    low, high = bootstrap.percentile_ci(r_b)
                    add_summary(f"H5 recovery R [{method}, {CAPPED}] (descriptive; never decides)", name, r, low, high,
                                note=f"same resamples as H5; n_cal per session {capped_n}; targets covered "
                                     f"{capped_targets}; no feasibility gate, no verdict")
                    add_summary(f"H5 late-group gain [{method}, {CAPPED}] (descriptive)", name, gain,
                                *bootstrap.percentile_ci(g))
                r, r_b, gain, g, drop, dr = recovery(late, boot_h5, name, RECENTERED, seeds, r2_0, point_0)
                low, high = bootstrap.percentile_ci(r_b)
                zero_sd = []
                for session_name in late:
                    zero_sd.append(infos[session_name][1]["recentering_zero_sd_channels"])
                add_summary("H5 recovery R [re-centered, no alignment map] (post hoc in E; descriptive)", name, r, low,
                            high, note=f"day d moment-matched to day 0 on its calibration bins; day 0's PCA and decoder; "
                                       f"same resamples as H5; zero-SD channels per session {zero_sd}")
                add_summary("H5 late-group gain (re-centered - naive) (post hoc in E; descriptive)", name, gain,
                            *bootstrap.percentile_ci(g))
                low, high = bootstrap.percentile_ci(boot_r["CCA"] - r_b)
                add_summary("H5 R(CCA) - R(re-centered), paired (post hoc in E; descriptive)", name,
                            point_r["CCA"] - r, low, high,
                            note="paired on the same resamples; an upper bound on alignment's own contribution "
                                 "(CCA also uses day d's own channels)")

    late_all = groups["late"]
    reduced = []
    full_k = []
    for session_name in late_all:
        if infos[session_name][1]["aligned_reduced_k"]:
            reduced.append(session_name)
        else:
            full_k.append(session_name)
    notes = []
    for session_name in reduced:
        notes.append(f"{session_name} {infos[session_name][1]['aligned_dims']}")
    add_summary("late sessions aligned at reduced k (spec v3)", "", len(reduced),
                note=f"of {len(late_all)}; day 0 k {dict(zip(K_PCS, dims0))}; {notes}")
    h5_family(late_all, boot, "", "deciding: ", True)
    if reduced and full_k:
        boot_sens = drift.Bootstrap({"late": full_k}, n_trials, n_test0, n_resamples)
        h5_family(full_k, boot_sens, " (sensitivity: reduced-k late sessions excluded)", "sensitivity, not deciding: ",
                  False)


def build_outputs(per_variant, quick):
    rows = []
    summary = []
    for scores in per_variant:
        variant = scores["variant"]
        rows.extend(scores["day0_rows"])
        for record in scores["excluded"]:
            summary.append({"variant": variant, "quantity": "excluded session", "decoder": "",
                            "value": record["session"], "ci_low": "", "ci_high": "",
                            "note": f"+{record['day']}: {record['reason']}; electrodes {record['electrodes']}"})
        summarize_c(variant, scores["dims0"], scores["n_test0"], scores["stats0"], scores["stats"], scores["n_trials"],
                    scores["infos"], scores["windows"], rows, summary, quick)
    return rows, summary


def load_variant_scores_c(folder):
    scores = drift.load_variant_scores(folder)
    record0, _ = drift.load_stats(folder / "day0")
    scores["windows"] = record0["windows"]
    return scores


def summary_only(commit, quick):
    per_variant = []
    for variant in VARIANTS:
        per_variant.append(load_variant_scores_c(out_path(SCORE_CACHE, quick) / commit / VARIANT_TAGS[variant]))
    print(f"summary-only: rebuilt from {out_path(SCORE_CACHE, quick) / commit}", flush=True)
    rows, summary = build_outputs(per_variant, quick)
    write_outputs(rows, summary, quick)


def write_outputs(rows, summary, quick):
    for path, table in [(SESSIONS_CSV, rows), (SUMMARY_CSV, summary)]:
        out = out_path(path, quick)
        out.parent.mkdir(parents=True, exist_ok=True)
        with open(out, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(table[0]))
            writer.writeheader()
            writer.writerows(table)
        print(f"saved {out}", flush=True)
    for r in summary:
        if "verdict" in r["quantity"] and not quick:
            print(f"  {verdict_prefix()}[{r['variant']}] {r['quantity']}: {r['value']} ({r['note']})", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--day0-train", action="store_true")
    parser.add_argument("--day0-score", action="store_true")
    parser.add_argument("--train-only", action="store_true")
    parser.add_argument("--quick", action="store_true", help="plumbing check: 3 later sessions, 1 seed, scratch/quick")
    parser.add_argument("--allow-dirty", action="store_true", help="run on a dirty tree (quick checks only)")
    parser.add_argument("--summary-only", metavar="COMMIT", help="rebuild the outputs from scratch/drift_c_cache/COMMIT")
    args = parser.parse_args()
    check_spec()
    check_disk()
    if args.day0_train:
        guard_day0_only()
        start_run([str(PREP_JSON.relative_to(ROOT))], allow_dirty=args.allow_dirty, quick=args.quick)
        day0_train(args.quick)
    elif args.day0_score:
        guard_day0_only()
        start_run([str(DAY0_CSV.relative_to(ROOT))], allow_dirty=args.allow_dirty, quick=args.quick)
        day0_score(args.quick)
    elif args.train_only:
        start_run([str(SELECTION_JSON.relative_to(ROOT))], allow_dirty=args.allow_dirty, quick=args.quick)
        run(True, args.quick)
    elif args.summary_only:
        start_run([str(SESSIONS_CSV.relative_to(ROOT)), str(SUMMARY_CSV.relative_to(ROOT))],
                  allow_dirty=args.allow_dirty, quick=args.quick)
        summary_only(args.summary_only, args.quick)
    else:
        start_run([str(SESSIONS_CSV.relative_to(ROOT)), str(SUMMARY_CSV.relative_to(ROOT))],
                  allow_dirty=args.allow_dirty, quick=args.quick)
        run(False, args.quick)
