"""Experiment E: drift across days on monkey M (H4, H5). Spec (frozen 2026-11-11):
docs/specs/experiment-e-drift-v3.md (v2: sessions missing an
entire array that day 0 records are excluded, reported with the reason; v3: the aligned arm's day-d PCA
uses day d's own channels, with reduced k where day d's rank is short, and an H5 sensitivity line).

Input space: electrode-pooled channels (each electrode's sorted units summed; electrodes matched by
label), day 0's 0.5 Hz channel set read on every day, causal smoothing (SD 2.5 bins).
  - H4 family: Wiener, Kalman, GRU, Transformer at the prep's day-0 settings (results/drift_day0_selection.json;
    deep seeds 1-5 are the prep's cached models). Descriptive: GRU+dropout (seeds 1-5).
  - H5 family: day 0's per-array PCA (10 M1 + 15 PMd PCs) and Wiener (deciding) and GRU (reported) on the PCs.
Per later session d (its own Experiment A split; test block scored, all bins):
  naive (nothing fitted on day d); re-normalized (per-channel moment matching on the calibration bins;
  descriptive); aligned (day d's per-array PCA on day d's own channels passing 0.5 Hz on the calibration
  bins, k_d = min(day 0's k, channels, rank), and CCA / Procrustes on the first n_cal = floor(0.1 n_train)
  training trials, paired with day 0's condition averages over the go-cue window; spec v3); full recalibration
  (descriptive; seeds 1-3).
Decisions (session-level bootstrap):
  H4: per decoder, mean K(late) - mean K(early) CI below 0; supported if >= 3 of 4 decoders.
  H5: late group, R = mean(aligned - naive) / mean(day 0 - naive) on the PC Wiener with CCA; inconclusive
      gates first (feasibility; drop CI lower bound <= 0.05), then CI low >= 0.5 supported, CI high < 0.5
      not supported, else inconclusive. Sensitivity (spec v3, reported, not deciding): the same rule
      with the late sessions aligned at reduced k excluded.
Rule 13: H4 and H5 repeated with duplicate units dropped before pooling (item 15's cluster rule; day 0
from checks/unit_synchrony.json, later days from checks/unit_synchrony_e.json), own day-0 models.

Descriptive additions (Willa, logged before any cross-day result; they never change a verdict):
  per session, the fraction of day 0's channels active on day d (same 0.5 Hz rule), total spike rate
  relative to day 0 (all sorted units, training blocks) and the number of sorted units; per decoder,
  Spearman of K(d) with channel survival across sessions, and K(d) ~ log10(days) + survival (OLS),
  both with the session bootstrap; the correlation of log10(days) with survival, flagged as collinear
  at |r| >= 0.7 (then the two effects are not separable with the
  included sessions: 19 under spec v2).

Two phases, so the cache gate runs before any cross-day number is read:
  python experiments/drift.py --train-only   # every model the spec needs (rule 12 runs the suite)
  python experiments/drift.py                # score; every model must be cached
  python experiments/drift.py --quick        # plumbing check: 2 later sessions, 1 seed, tiny models, scratch/quick
  python experiments/drift.py --summary-only COMMIT   # rebuild the outputs from scratch/drift_cache/COMMIT alone
"""
import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy.stats import rankdata, spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import bootstrap
import channel_loss_random as h1
import data
import drift_day0 as prep
import model_cache
import per_area
import replication
import common
from common import QUICK_DIR, ROOT, log_result, metrics, quick_path, split_trials, start_run, verdict_prefix
from decoders import KalmanDecoder, WienerDecoder, active_units, causal_gaussian_smooth

SELECTION_JSON = ROOT / "results" / "drift_selection.json"
SESSIONS_CSV = ROOT / "results" / "drift_sessions.csv"
SUMMARY_CSV = ROOT / "results" / "drift_summary.csv"
# Per-session scores, saved as each session is scored, so the summary can be rebuilt without rescoring
# (Willa). Under scratch/ (gitignored): <commit>/<variant tag>/{day0,<session>}.{json,npz}.
SCORE_CACHE = ROOT / "scratch" / "drift_cache"
VARIANT_TAGS = {"all units": "all_units", "without duplicates (rule 13)": "rule13"}
SYNC_DAY0 = ROOT / "checks" / "unit_synchrony.json"
SYNC_LATER = ROOT / "checks" / "unit_synchrony_e.json"
DAY0 = prep.DAY0
EARLY, LATE = (14, 32), (462, 508)
SEEDS = [1, 2, 3, 4, 5]
FULL_SEEDS = [1, 2, 3]
K_PCS = {"M1": 10, "PMd": 15}
WINDOW = (-10, 40)                     # bins from the go bin, inclusive: -200 to +800 ms
CAL_FRACTION = 0.1
MIN_TARGETS = 6
DROP_FLOOR = 0.05
RECOVERY_BAR = 0.5
COLLINEAR_R = 0.7                      # descriptive flag, set before any cross-day result
VARIANTS = ["all units", "without duplicates (rule 13)"]
H4_DECODERS = ["Wiener", "Kalman", "GRU", "Transformer"]
LINEAR = ["Wiener", "Kalman"]
PC_DECODERS = ["PC Wiener", "PC GRU"]


# ----------------------------------------------------------------------------- small helpers
def by_seeds(by_seed, seeds):
    """by_seeds(by_seed, seeds), as a loop."""
    out = []
    for s in seeds:
        out.append(by_seed[s])
    return out


def values_of(mapping, keys):
    out = []
    for key in keys:
        out.append(mapping[key])
    return out


def output_path(path, quick):
    if quick:
        return quick_path(path)
    return path


def float_values(mapping):
    out = {}
    for key, value in mapping.items():
        out[key] = float(value)
    return out


def first(values, quick):
    if quick:
        return values[:1]
    return values


def group_of(day):
    if EARLY[0] <= day <= EARLY[1]:
        return "early"
    if LATE[0] <= day <= LATE[1]:
        return "late"
    return "middle"


def e_input(**extra):
    """Input spec of a model this script trains (marked "experiment": "drift" for the cache gates)."""
    spec = dict(prep.INPUT_SPEC)
    spec["experiment"] = "drift"
    for key, value in extra.items():
        spec[key] = value
    return spec


def electrode_arrays(path):
    """The 192 electrode labels and their arrays ("M1"/"PMd"), in electrodes-table order."""
    from pynwb import NWBHDF5IO
    with NWBHDF5IO(str(path), "r", load_namespaces=True) as io:
        table = io.read().electrodes.to_dataframe()
    labels = []
    arrays = []
    for label, group in zip(table["label"], table["group_name"]):
        labels.append(str(label))
        arrays.append(str(group).replace("electrode_group_", ""))
    return labels, np.array(arrays)


def cluster_drop_pairs(sync_record, rates):
    pairs = []
    for p in sync_record["flagged_pairs"]:
        if p["flag"] == "duplicate":
            pairs.append(p["units"])
    return replication.cluster_drop(pairs, rates)


def go_table(session):
    """{trial id: (go bin, target id)} for rewarded trials with a finite go-cue time."""
    bin_starts = session["t"] - session["bin_size"] / 2
    out = {}
    for trial_id in np.unique(session["trial_ids"][session["trial_ids"] >= 0]):
        row = session["trials"].loc[trial_id]
        cue = float(row["go_cue_time"])
        if not np.isfinite(cue):
            continue
        out[int(trial_id)] = (int(np.searchsorted(bin_starts, cue, side="right") - 1), int(row["target_id"]))
    return out


def trials_in(session, mask):
    ids = []
    for trial_id in np.unique(session["trial_ids"][mask]):
        ids.append(int(trial_id))
    return sorted(ids)


def window_rows(go_bin, n_bins):
    rows = np.arange(go_bin + WINDOW[0], go_bin + WINDOW[1] + 1)
    if rows[0] < 0 or rows[-1] >= n_bins:
        return None
    return rows


# ----------------------------------------------------------------------------- one session's inputs
def load_day(path, labels0, drop_units):
    """The session, its pooled channels [T, 192] (units in drop_units removed before pooling), its
    split and its go table."""
    session = data.get_session(path)
    labels, _ = electrode_arrays(path)
    if sorted(labels) != sorted(labels0):
        raise ValueError(f"{path.name}: electrode labels differ from day 0's")
    keep_units = np.ones(session["spikes"].shape[1], bool)
    keep_units[drop_units] = False
    pooled = prep.pool_by_electrode(session["spikes"][:, keep_units], session["unit_label"][keep_units], labels0)
    train, val, test = split_trials(session["trial_ids"])
    return {"session": session, "pooled": pooled, "train": train, "val": val, "test": test,
            "y": session["velocity"], "go": go_table(session), "dropped_units": list(drop_units)}


def total_rate(d):
    """Summed spike rate (Hz) of all sorted units kept, over the training block."""
    return float(d["pooled"][d["train"]].sum() / (d["train"].sum() * d["session"]["bin_size"]))


def smooth(pooled, channels):
    return causal_gaussian_smooth(pooled[:, channels], h1.SMOOTH_SD_BINS)


def calibration(d):
    """(calibration trial ids, calibration bin mask, n_train): the first floor(0.1 n_train) training trials."""
    train_ids = trials_in(d["session"], d["train"])
    n_cal = int(np.floor(CAL_FRACTION * len(train_ids)))
    cal_ids = train_ids[:n_cal]
    mask = np.isin(d["session"]["trial_ids"], cal_ids) & d["train"]
    return cal_ids, mask, len(train_ids)


# ----------------------------------------------------------------------------- PCA and alignment
def fit_pca(X, rows, channel_arrays):
    """Per-array PCA on X[rows] (centered, unscaled): [(column index, mean, loadings [c, k])], arrays in
    K_PCS order; k = min(K_PCS[array], channels on that array)."""
    pca = []
    for array, k in K_PCS.items():
        idx = np.flatnonzero(channel_arrays == array)
        if len(idx) == 0:
            continue
        k = min(k, len(idx))
        block = X[rows][:, idx].astype(np.float64)
        mean = block.mean(0)
        _, _, vt = np.linalg.svd(block - mean, full_matrices=False)
        pca.append((idx, mean, vt[:k].T))
    return pca


def pc_dims(pca):
    dims = []
    for _, _, loadings in pca:
        dims.append(loadings.shape[1])
    return dims


def pc_scores(X, pca):
    """[T, sum k] PC scores, arrays concatenated in K_PCS order."""
    parts = []
    for idx, mean, loadings in pca:
        parts.append((X[:, idx].astype(np.float64) - mean) @ loadings)
    return np.concatenate(parts, axis=1).astype(np.float32)


def own_channel_pca(d, cal_mask, dims0):
    """Spec v3: the aligned arm's day-d PCA. Day d's own pooled channels passing the 0.5 Hz filter on the
    calibration bins, per array; k_d = min(day 0's k for that array, channels, numerical rank of the
    centred calibration block). Returns (smoothed own-channel inputs [T, c], pca, own channel mask [192],
    {array: (channels, k_d)})."""
    own = active_units(d["pooled"], cal_mask, d["session"]["bin_size"], h1.MIN_RATE_HZ)
    X_own = smooth(d["pooled"], own)
    arrays = ARRAYS0[own]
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


def cca_map(L0, Ld):
    """Gallego et al.'s CCA alignment: a function z_d -> z_0-space, from paired rows L0 [n, k0] and
    Ld [n, kd], kd <= k0 (spec v3). With kd = k0 this is the frozen formula, (z_d - mean_d) Md M0^-1 + mean_0.
    With kd < k0 the day-d canonical variables fill day 0's first kd canonical directions and the other
    k0 - kd canonical variables are held at 0, their mean: (z_d - mean_d) Md [M0^-1 rows 1..kd] + mean_0."""
    kd = Ld.shape[1]
    if kd > L0.shape[1]:
        raise ValueError("day d has more aligned dimensions than day 0")
    mean0, meand = L0.mean(0), Ld.mean(0)
    q0, r0 = np.linalg.qr(L0 - mean0)
    qd, rd = np.linalg.qr(Ld - meand)
    u, _, vt = np.linalg.svd(q0.T @ qd)
    m0 = np.linalg.solve(r0, u)
    md = np.linalg.solve(rd, vt.T)
    transform = md @ np.linalg.inv(m0)[:kd]

    def apply(z):
        return (z - meand) @ transform + mean0
    return apply


def procrustes_map(L0, Ld):
    """Orthogonal Procrustes: z_d -> z_0-space, R = U V^T from svd(Ld_c^T L0_c). With kd < k0 (spec v3), R is
    the kd x k0 semi-orthogonal U V^T (V's first kd rows); with kd = k0 it is the frozen formula."""
    kd = Ld.shape[1]
    if kd > L0.shape[1]:
        raise ValueError("day d has more aligned dimensions than day 0")
    mean0, meand = L0.mean(0), Ld.mean(0)
    u, _, vt = np.linalg.svd((Ld - meand).T @ (L0 - mean0))
    rotation = u @ vt[:kd]

    def apply(z):
        return (z - meand) @ rotation + mean0
    return apply


def condition_averages(Z, go, trial_ids):
    """{target: mean of Z over the go-cue window [51, dims]} over the given trials."""
    sums, counts = {}, {}
    for trial_id in trial_ids:
        if trial_id not in go:
            continue
        go_bin, target = go[trial_id]
        rows = window_rows(go_bin, len(Z))
        if rows is None:
            continue
        if target not in sums:
            sums[target] = np.zeros((len(rows), Z.shape[1]))
            counts[target] = 0
        sums[target] += Z[rows]
        counts[target] += 1
    averages = {}
    for target in sums:
        averages[target] = sums[target] / counts[target]
    return averages


def aligned_scores(Zd, d, cal_ids, day0_averages, dims0, dims_d, method):
    """Day d's PC scores Zd [T, sum k_d] mapped into day 0's PC space [T, sum k0], array by array, from the
    calibration trials paired with day 0's condition averages. Returns (aligned [T, sum k0], targets used)."""
    L0_rows, Ld_rows = [], []
    targets = set()
    for trial_id in cal_ids:
        if trial_id not in d["go"]:
            continue
        go_bin, target = d["go"][trial_id]
        rows = window_rows(go_bin, len(Zd))
        if rows is None or target not in day0_averages:
            continue
        Ld_rows.append(Zd[rows])
        L0_rows.append(day0_averages[target])
        targets.add(target)
    L0 = np.concatenate(L0_rows).astype(np.float64)
    Ld = np.concatenate(Ld_rows).astype(np.float64)
    out = np.zeros((len(Zd), sum(dims0)), dtype=np.float64)
    start0, start_d = 0, 0
    for k0, kd in zip(dims0, dims_d):
        cols0 = slice(start0, start0 + k0)
        cols_d = slice(start_d, start_d + kd)
        if method == "CCA":
            apply = cca_map(L0[:, cols0], Ld[:, cols_d])
        else:
            apply = procrustes_map(L0[:, cols0], Ld[:, cols_d])
        out[:, cols0] = apply(Zd[:, cols_d].astype(np.float64))
        start0 += k0
        start_d += kd
    return out.astype(np.float32), sorted(targets)


def moment_match(Xd, cal_mask, mu0, sd0):
    """Re-normalized arm: x' = (x - mu_d) / sd_d * sd0 + mu0 per channel (mu_d, sd_d on the calibration
    bins); a channel with sd_d = 0 is set to mu0."""
    mu_d = Xd[cal_mask].mean(0)
    sd_d = Xd[cal_mask].std(0)
    out = np.empty_like(Xd)
    for c in range(Xd.shape[1]):
        if sd_d[c] > 0:
            out[:, c] = (Xd[:, c] - mu_d[c]) / sd_d[c] * sd0[c] + mu0[c]
        else:
            out[:, c] = mu0[c]
    return out


# ----------------------------------------------------------------------------- models
def must_not_train():
    raise AssertionError("cache miss: run --train-only (then the cache gate and suite) before scoring")


def cached_deep(label, kind, size, seed, dropout, input_spec, session_dir, keep, X, y, train, val, allow_train,
                quick):
    decoder = replication.make_deep(kind, size, seed, dropout, quick)
    config = model_cache.cache_config(decoder, input_spec, h1.target_spec({"label_time": data.LABEL_TIME}),
                                      session_dir, keep, train, val)
    if allow_train:
        def fit():
            return decoder.fit(X, y, train, val)
    else:
        fit = must_not_train
    if quick:
        directory = QUICK_DIR / "models"
    else:
        directory = h1.MODELS
    model, _, _ = model_cache.get_or_train(label, config, fit, directory)
    return model


def select_size(score, grid):
    """Seed-0 validation R² over the grid, then rule 10 at the edges (as replication.select_size)."""
    scores = {}

    def get(size):
        if size not in scores:
            scores[size] = score(size)
        return scores[size]
    for size in grid:
        get(size)
    best = grid[0]
    for size in grid:
        if (scores[size], -size) > (scores[best], -best):
            best = size
    for up in (True, False):
        while True:
            if up:
                edge = max(scores)
                nxt = best * 2
            else:
                edge = min(scores)
                nxt = best // 2
            if best != edge:
                break
            if nxt < 8 or get(nxt) < scores[best] + replication.RULE10_GAIN:
                break
            best = nxt
    return best, scores


def fit_linear(name, setting, X, d):
    s = d["session"]
    if name == "Wiener" or name == "PC Wiener":
        return WienerDecoder(n_lags=int(setting["n_lags"]), alpha=float(setting["alpha"])).fit(X, d["y"], d["train"])
    return KalmanDecoder(state="pva", lag=int(setting["lag"]), q_scale=float(setting["q_scale"]),
                         r_shrink=float(setting["r_shrink"])).fit(X, d["y"], d["train"], position=s["position"],
                                                                  bin_size=s["bin_size"])


class Day0:
    """Day 0's channels, PCA and models for one variant."""

    def __init__(self, variant, labels0, arrays0, selection, allow_train, quick, rows):
        self.variant = variant
        path = prep.DAY0_PATH
        session = data.get_session(path)
        train = split_trials(session["trial_ids"])[0]
        rates = session["spikes"][train].mean(0) / session["bin_size"]
        drop = []
        if variant != "all units":
            drop = cluster_drop_pairs(json.loads(SYNC_DAY0.read_text()), rates)
        self.d = load_day(path, labels0, drop)
        d = self.d
        self.channels = active_units(d["pooled"], d["train"], session["bin_size"], h1.MIN_RATE_HZ)
        self.channel_arrays = arrays0[self.channels]
        self.X = smooth(d["pooled"], self.channels)
        self.total_rate = total_rate(d)
        self.n_units = int(session["spikes"].shape[1] - len(drop))
        self.mu0 = self.X[d["train"]].mean(0)
        self.sd0 = self.X[d["train"]].std(0)
        self.pca = fit_pca(self.X, d["train"], self.channel_arrays)
        self.dims = pc_dims(self.pca)
        self.Z = pc_scores(self.X, self.pca)
        self.averages = condition_averages(self.Z, d["go"], trials_in(session, d["train"]))
        self.velocity_averages = condition_averages(d["y"], d["go"], trials_in(session, d["train"]))
        dedup = variant != "all units"
        seeds = first(SEEDS, quick)
        duplicates = "kept"
        if dedup:
            duplicates = "dropped before pooling"
        pc_spec = e_input(pcs=dict(zip(K_PCS, self.dims)), duplicates=duplicates)
        self.models = {}
        # H4 family. Linear: the prep's settings; deep: the prep's cached models (all units) or new ones (rule 13).
        for name in LINEAR:
            self.models[(name, 0)] = fit_linear(name, selection["linear"][name]["setting"], self.X, d)
        for kind in ["GRU", "Transformer"]:
            size = selection["deep"][kind]["size"]
            for s in seeds:
                if not dedup and not quick:
                    pd_ = {"session": session, "keep": self.channels, "X": self.X, "y": d["y"], "train": d["train"],
                           "val": d["val"]}
                    self.models[(kind, s)], _ = prep.deep_model(kind, size, s, pd_, allow_train=False)
                else:
                    self.models[(kind, s)] = cached_deep(kind, kind, size, s, 0.0, e_input(duplicates="dropped before pooling"),
                                                         DAY0, self.channels, self.X, d["y"], d["train"], d["val"],
                                                         allow_train, quick)
        if not dedup:
            for s in seeds:
                self.models[("GRU+dropout", s)] = cached_deep("GRU+dropout", "GRU", selection["deep"]["GRU"]["size"], s,
                                                              h1.TRAIN_DROPOUT, e_input(), DAY0, self.channels, self.X,
                                                              d["y"], d["train"], d["val"], allow_train, quick)
        # H5 family on the PCs.
        if "pc_wiener" not in selection:
            _, setting, val_r2 = per_area.fit_linear("Wiener", self.Z, d["y"], d["train"], d["val"], session)
            selection["pc_wiener"] = {"setting": float_values(setting), "val_r2": float(val_r2)}

            def score(size):
                model = cached_deep("PC GRU", "GRU", size, 0, 0.0, pc_spec, DAY0, self.channels, self.Z, d["y"],
                                    d["train"], d["val"], allow_train, quick)
                return float(model.val_r2)
            grid = replication.GRU_GRID
            if quick:
                grid = grid[:1]
            size, scores = select_size(score, grid)
            recorded = {}
            for k in sorted(scores):
                recorded[str(k)] = scores[k]
            selection["pc_gru"] = {"size": size, "val_r2": recorded}
            selection["pc_dims"] = dict(zip(K_PCS, self.dims))
        self.models[("PC Wiener", 0)] = fit_linear("PC Wiener", selection["pc_wiener"]["setting"], self.Z, d)
        for s in seeds:
            self.models[("PC GRU", s)] = cached_deep("PC GRU", "GRU", selection["pc_gru"]["size"], s, 0.0, pc_spec, DAY0,
                                                     self.channels, self.Z, d["y"], d["train"], d["val"], allow_train,
                                                     quick)
        rows.append({"variant": variant, "session": DAY0, "day": 0, "group": "day 0", "decoder": "",
                     "condition": "channels", "value": int(self.channels.sum()),
                     "note": f"PC dims {dict(zip(K_PCS, self.dims))}; units dropped before pooling {drop}; "
                             f"sorted units {self.n_units}; total rate {self.total_rate:.1f} Hz"})

    def inputs(self, name):
        if name.startswith("PC "):
            return self.Z
        return self.X


# ----------------------------------------------------------------------------- per-session predictions
def full_recalibration(name, d, selection, allow_train, quick):
    """The full-recalibration prediction function inputs: (model or models, X_own) on day d's own channels."""
    session = d["session"]
    channels = active_units(d["pooled"], d["train"], session["bin_size"], h1.MIN_RATE_HZ)
    X = smooth(d["pooled"], channels)
    session_dir = session["session"].split("_")[1]
    out = {}
    if name in LINEAR:
        out[0] = fit_linear(name, selection["linear"][name]["setting"], X, d)
    elif name == "PC Wiener":
        pca = fit_pca(X, d["train"], prep_arrays(channels))
        Z = pc_scores(X, pca)
        out[0] = fit_linear("PC Wiener", selection["pc_wiener"]["setting"], Z, d)
        X = Z
    else:
        size = selection["deep"][name]["size"]
        for s in first(FULL_SEEDS, quick):
            out[s] = cached_deep(name, name, size, s, 0.0, e_input(condition="full_recalibration"), session_dir,
                                 channels, X, d["y"], d["train"], d["val"], allow_train, quick)
    return out, X


ARRAYS0 = None


def prep_arrays(channels):
    return ARRAYS0[channels]


def session_predictions(day0, d, selection, allow_train, quick, info):
    """{(decoder, condition): {seed: prediction [T, 2]}} for one later session and one variant."""
    X = smooth(d["pooled"], day0.channels)
    cal_ids, cal_mask, n_train = calibration(d)
    preds = {}

    def put(name, condition, seed, prediction):
        preds.setdefault((name, condition), {})[seed] = prediction
    renorm = moment_match(X, cal_mask, day0.mu0, day0.sd0)
    Z_naive = pc_scores(X, day0.pca)
    X_own, pca_d, own, own_report = own_channel_pca(d, cal_mask, day0.dims)
    Zd = pc_scores(X_own, pca_d)
    dims_d = pc_dims(pca_d)
    aligned = {}
    for method in ["CCA", "Procrustes"]:
        aligned[method], targets = aligned_scores(Zd, d, cal_ids, day0.averages, day0.dims, dims_d, method)
    own_counts, own_dims = {}, {}
    for array in own_report:
        own_counts[array] = own_report[array][0]
        own_dims[array] = own_report[array][1]
    info["aligned_own_channels"] = own_counts
    info["aligned_dims"] = own_dims
    info["aligned_own_channels_not_day0"] = int((own & ~day0.channels).sum())
    info["aligned_reduced_k"] = bool(dims_d != day0.dims)
    info["n_cal"] = len(cal_ids)
    info["n_train_trials"] = n_train
    info["targets_in_calibration"] = len(targets)
    for (name, seed), model in day0.models.items():
        if name.startswith("PC "):
            put(name, "naive", seed, model.predict(Z_naive))
            for method, Za in aligned.items():
                put(name, f"aligned ({method})", seed, model.predict(Za))
        else:
            put(name, "naive", seed, model.predict(X))
            if name in H4_DECODERS or name == "GRU+dropout":
                put(name, "re-normalized", seed, model.predict(renorm))
    if day0.variant == "all units":
        for name in H4_DECODERS + ["PC Wiener"]:
            models, X_own = full_recalibration(name, d, selection, allow_train, quick)
            for seed, model in models.items():
                put(name, "full recalibration", seed, model.predict(X_own))
    # Channel counts and behaviour similarity.
    active_d = active_units(d["pooled"], d["train"], d["session"]["bin_size"], h1.MIN_RATE_HZ)
    info["day0_channels_below_filter_on_day_d"] = int((day0.channels & ~active_d).sum())
    info["day_d_channels_unused"] = int((active_d & ~day0.channels).sum())
    info["channel_survival"] = float((day0.channels & active_d).sum() / day0.channels.sum())
    info["total_rate_vs_day0"] = total_rate(d) / day0.total_rate
    info["n_sorted_units"] = int(d["session"]["spikes"].shape[1] - len(d["dropped_units"]))
    vel_d = condition_averages(d["y"], d["go"], trials_in(d["session"], d["train"]))
    a, b = [], []
    for target in sorted(set(vel_d) & set(day0.velocity_averages)):
        a.append(vel_d[target].ravel())
        b.append(day0.velocity_averages[target].ravel())
    info["behaviour_similarity"] = float(np.corrcoef(np.concatenate(a), np.concatenate(b))[0, 1])
    return preds


# ----------------------------------------------------------------------------- bootstrap and decisions
def test_bins(d):
    ids = trials_in(d["session"], d["test"])
    bins = []
    for trial_id in ids:
        bins.append(np.flatnonzero((d["session"]["trial_ids"] == trial_id) & d["test"]))
    return bins


def r2_rows(stats_per_seed, counts):
    """[n_seeds, n_rows] R² for each seed and resample row."""
    out = []
    for stats in stats_per_seed:
        out.append(bootstrap.r2_from_counts(stats, counts))
    return np.array(out)


def gather(per_session, draws):
    """per_session: list of [n_rows] arrays with n_rows = B * n; draws [B, n] session indices. Occurrence j
    of resample b reads row b * n + j of its drawn session (each occurrence its own trial resample)."""
    B, n = draws.shape
    rows = np.arange(B)[:, None] * n + np.arange(n)[None, :]
    out = np.empty((B, n))
    for index, values in enumerate(per_session):
        hit = draws == index
        out[hit] = values[rows[hit]]
    return out


class Bootstrap:
    """Session-level bootstrap: within each group sessions are drawn with replacement; each occurrence
    resamples its test trials; day 0's test trials are resampled once per resample."""

    def __init__(self, groups, n_trials, n_trials0, n_resamples):
        self.B = n_resamples
        rng = np.random.default_rng(bootstrap.RESAMPLE_SEED)
        self.draws = {}
        for group, members in groups.items():
            self.draws[group] = rng.integers(0, len(members), size=(self.B, len(members)))
        self.groups = groups
        self.counts = {}
        for group, members in groups.items():
            for offset, session in enumerate(members):
                self.counts[session] = bootstrap.resample_counts(n_trials[session], self.B * len(members),
                                                                 seed=bootstrap.RESAMPLE_SEED + 1 + 1000 * len(self.counts))
        self.counts0 = bootstrap.resample_counts(n_trials0, self.B, seed=bootstrap.RESAMPLE_SEED + 999)


def seed_matched_k(r2_d, r2_0):
    """Mean over seeds of R²_d / R²_0, rows aligned; r2_d [S, n], r2_0 [S, n] -> [n]."""
    return (r2_d / r2_0).mean(0)


def decide_h4(holds_by_decoder, testable):
    n_testable = 0
    n_hold = 0
    for name in H4_DECODERS:
        if testable[name]:
            n_testable += 1
            if holds_by_decoder[name]:
                n_hold += 1
    if n_testable < 3:
        return "inconclusive (too few testable decoders)"
    if n_hold >= 3:
        return "supported"
    return "not supported"


def decide_h5(r_ci, drop_ci, n_late_below_targets, n_late):
    if n_late_below_targets > n_late / 3:
        return "inconclusive (calibration budget too small to align)"
    if drop_ci[0] <= DROP_FLOOR:
        return "inconclusive (late-group drop CI lower bound <= 0.05 R²)"
    if r_ci[0] >= RECOVERY_BAR:
        return "supported"
    if r_ci[1] < RECOVERY_BAR:
        return "not supported"
    return "inconclusive (CI straddles 0.5)"


# ----------------------------------------------------------------------------- main
def array_counts(path):
    """{array: electrode count} from a session's NWB electrodes table (read-only)."""
    _, arrays = electrode_arrays(path)
    counts = {}
    for array in arrays:
        counts[str(array)] = counts.get(str(array), 0) + 1
    return counts


def later_sessions(quick):
    """([(day, path)] of the included later sessions, [excluded session records]). Spec v2: a session
    whose electrodes table lacks an entire array that day 0 records is excluded, with the reason."""
    table = data.list_sessions()
    day0_arrays = sorted(array_counts(prep.DAY0_PATH))
    out = []
    excluded = []
    for date, day, path in zip(table.date, table.day, table.path):
        if day == 0:
            continue
        counts = array_counts(path)
        missing = []
        for array in day0_arrays:
            if counts.get(array, 0) == 0:
                missing.append(array)
        if missing:
            excluded.append({"session": path.name.split("_")[1], "day": int(day), "group": group_of(int(day)),
                             "electrodes": counts, "reason": f"no {', '.join(missing)} electrodes (spec v2 rule)"})
            continue
        out.append((int(day), path))
    if quick:
        return [out[0], out[-1]], excluded
    return out, excluded


def run(train_only, quick):
    global ARRAYS0
    labels0, ARRAYS0 = electrode_arrays(prep.DAY0_PATH)
    selection_prep = json.loads(prep.SELECTION_JSON.read_text())
    if train_only or quick:
        selection = {"linear": selection_prep["linear"], "deep": selection_prep["deep"]}
    else:
        selection = json.loads(SELECTION_JSON.read_text())
    allow_train = train_only or quick
    sync_later = json.loads(SYNC_LATER.read_text())
    sessions, excluded = later_sessions(quick)
    for record in excluded:
        print(f"excluded (spec v2): {record['session']} (+{record['day']}, {record['group']}): {record['reason']}; "
              f"electrodes {record['electrodes']}", flush=True)
    t0 = time.time()
    commit = common._git_commit()
    expected = []
    for day, path in sessions:
        expected.append(path.name.split("_")[1])
    per_variant = []
    for variant in VARIANTS:
        day0_rows = []
        day0 = Day0(variant, labels0, ARRAYS0, selection, allow_train, quick, day0_rows)
        if variant == "all units" and (train_only or quick):
            selection["excluded_sessions"] = excluded
            out = output_path(SELECTION_JSON, quick)
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(json.dumps(selection, indent=2) + "\n")
        print(f"[{variant}] day 0 ready: {int(day0.channels.sum())} channels, PC dims {day0.dims} "
              f"({time.time() - t0:.0f} s)", flush=True)
        stats0 = {}
        if not train_only:
            bins0 = test_bins(day0.d)
            for (name, seed), model in day0.models.items():
                stats0.setdefault(name, {})[seed] = bootstrap.trial_stats(day0.d["y"], model.predict(day0.inputs(name)), bins0)
            folder = score_dir(commit, variant, quick)
            save_day0_scores(folder, variant, day0.dims, len(bins0), stats0, day0_rows, expected, excluded)
        stats = {}
        n_trials = {}
        infos = {}
        for day, path in sessions:
            session_name = path.name.split("_")[1]
            drop = []
            if variant != "all units":
                session = data.get_session(path)
                train = split_trials(session["trial_ids"])[0]
                rates = session["spikes"][train].mean(0) / session["bin_size"]
                drop = cluster_drop_pairs(sync_later[session_name], rates)
            d = load_day(path, labels0, drop)
            if train_only:
                # Only the full-recalibration deep models are trained per session; no prediction is made.
                if variant == "all units":
                    for name in ["GRU", "Transformer"]:
                        full_recalibration(name, d, selection, allow_train, quick)
                print(f"  [{variant}] {session_name} (+{day}): models ready ({time.time() - t0:.0f} s)", flush=True)
                continue
            info = {"dropped_units": drop}
            preds = session_predictions(day0, d, selection, allow_train, quick, info)
            infos[session_name] = (day, info)
            bins = test_bins(d)
            n_trials[session_name] = len(bins)
            session_stats = {}
            for key, by_seed in preds.items():
                for seed, prediction in by_seed.items():
                    session_stats.setdefault(key, {})[seed] = bootstrap.trial_stats(d["y"], prediction, bins)
                    stats.setdefault(key, {}).setdefault(session_name, {})[seed] = session_stats[key][seed]
                    m = metrics(d["y"][d["test"]], prediction[d["test"]])
                    log_result({"experiment": "drift", "session": d["session"]["session"], "decoder": key[0],
                                "condition": f"{key[1]} [{variant}]", "seed": seed, "split": "test", **m,
                                "params": json.dumps({"day": day, "variant": variant})})
            save_session_scores(folder, session_name, day, info, len(bins), session_stats)
            print(f"  [{variant}] {session_name} (+{day}) scored ({time.time() - t0:.0f} s)", flush=True)
        if train_only:
            continue
        per_variant.append({"variant": variant, "dims0": day0.dims, "n_test0": len(bins0), "stats0": stats0,
                            "stats": stats, "n_trials": n_trials, "infos": infos, "day0_rows": day0_rows,
                            "excluded": excluded})
    if train_only:
        print(f"train-only done ({time.time() - t0:.0f} s)")
        return
    # Every session of both variants is scored and saved before any summary step runs.
    print(f"scores saved under {output_path(SCORE_CACHE, quick) / commit}", flush=True)
    rows, summary = build_outputs(per_variant, quick)
    write_outputs(rows, summary, quick)


def summarize(variant, dims0, n_test0, stats0, stats, n_trials, infos, rows, summary, quick):
    names = list(infos)
    days = {}
    for name in names:
        days[name] = infos[name][0]
    groups = {"early": [], "middle": [], "late": []}
    for name in names:
        groups[group_of(days[name])].append(name)
    for group in list(groups):
        if not groups[group]:
            del groups[group]
    n_resamples = bootstrap.N_RESAMPLES
    if quick:
        n_resamples = 200
    boot = Bootstrap(groups, n_trials, n_test0, n_resamples)
    once0 = np.ones((1, n_test0))

    def add_summary(quantity, decoder, value, low="", high="", note=""):
        summary.append({"variant": variant, "quantity": quantity, "decoder": decoder, "value": value,
                        "ci_low": low, "ci_high": high, "note": note})

    # Day 0 reference and floor.
    day0_r2 = {}
    testable = {}
    for name in stats0:
        seeds = sorted(stats0[name])
        point, (low, high) = bootstrap.interval(by_seeds(stats0[name], seeds), bootstrap.resample_counts(once0.shape[1]))
        day0_r2[name] = point
        floor = replication.DEEP_FLOOR
        if name in LINEAR:
            floor = replication.LINEAR_FLOOR
        testable[name] = point >= floor
        add_summary("day-0 test R²", name, point, low, high, f"seeds {seeds}; testable {testable[name]}")
    # Per-session rows (point R² with trial CIs; K).
    for (name, condition), by_session in stats.items():
        seeds0 = sorted(stats0[name])
        for session_name, by_seed in by_session.items():
            seeds = sorted(by_seed)
            point, (low, high) = bootstrap.interval(by_seeds(by_seed, seeds),
                                                    bootstrap.resample_counts(n_trials[session_name]))
            note = f"seeds {seeds}"
            if condition in ("naive", "re-normalized") and seeds == seeds0:
                once = np.ones((1, n_trials[session_name]))
                k = seed_matched_k(r2_rows(by_seeds(by_seed, seeds), once), r2_rows(by_seeds(stats0[name], seeds), once0))
                note += f"; K {float(k[0]):.4f}"
            rows.append({"variant": variant, "session": session_name, "day": days[session_name],
                         "group": group_of(days[session_name]), "decoder": name, "condition": condition,
                         "value": point, "note": f"[{low:.3f}, {high:.3f}] {note}"})
    for session_name, (day, info) in infos.items():
        rows.append({"variant": variant, "session": session_name, "day": day, "group": group_of(day), "decoder": "",
                     "condition": "session info", "value": "", "note": json.dumps(info)})

    # K per session and per bootstrap occurrence.
    def k_values(name, condition):
        """({session: point K}, {group: [B, n] K per occurrence}, {seed: {session: point K}})."""
        seeds = sorted(stats0[name])
        r2_0 = r2_rows(by_seeds(stats0[name], seeds), boot.counts0)                       # [S, B]
        point_0 = r2_rows(by_seeds(stats0[name], seeds), once0)[:, 0]
        point = {}
        per_seed_point = {}
        per_group = {}
        for group, members in groups.items():
            n = len(members)
            per_session = []
            for session_name in members:
                by_seed = stats[(name, condition)][session_name]
                once = np.ones((1, n_trials[session_name]))
                p = r2_rows(by_seeds(by_seed, seeds), once)[:, 0]
                point[session_name] = float((p / point_0).mean())
                for i, s in enumerate(seeds):
                    per_seed_point.setdefault(s, {})[session_name] = float(p[i] / point_0[i])
                r2_d = r2_rows(by_seeds(by_seed, seeds), boot.counts[session_name])          # [S, B * n]
                r2_0_rows = np.repeat(r2_0, n, axis=1)                                          # row b * n + j -> b
                per_session.append(seed_matched_k(r2_d, r2_0_rows))
            per_group[group] = gather(per_session, boot.draws[group])
        return point, per_group, per_seed_point

    # H4.
    holds = {}
    for name in H4_DECODERS + ["GRU+dropout"]:
        if name not in stats0:
            continue
        for condition in ["naive", "re-normalized"]:
            point, per_group, per_seed_point = k_values(name, condition)
            early = values_of(point, groups["early"])
            late = values_of(point, groups["late"])
            diff = float(np.mean(late) - np.mean(early))
            boot_diff = per_group["late"].mean(1) - per_group["early"].mean(1)
            low, high = bootstrap.percentile_ci(boot_diff)
            seed_diffs = []
            for s, by_session in per_seed_point.items():
                seed_diffs.append(np.mean(values_of(by_session, groups["late"])) - np.mean(values_of(by_session, groups["early"])))
            se = np.sqrt(np.var(late, ddof=1) / len(late) + np.var(early, ddof=1) / len(early))
            if len(seed_diffs) > 1:
                se = np.sqrt(se ** 2 + np.var(seed_diffs, ddof=1) / len(seed_diffs))
            tag = ""
            if condition != "naive":
                tag = " (re-normalized; descriptive)"
            add_summary("H4 mean K(late) - mean K(early)" + tag, name, diff, low, high, f"seed-and-session 2·SE {2 * se:.4f}")
            add_summary("early-group mean K (descriptive)" + tag, name, float(np.mean(early)),
                        *bootstrap.percentile_ci(per_group["early"].mean(1)))
            add_summary("late-group mean K (descriptive)" + tag, name, float(np.mean(late)),
                        *bootstrap.percentile_ci(per_group["late"].mean(1)))
            # Descriptive slope of K on log10(days) over all sessions.
            xs, ys = [], []
            for session_name, value in point.items():
                xs.append(np.log10(days[session_name]))
                ys.append(value)
            slope = float(np.polyfit(xs, ys, 1)[0])
            bx, by = [], []
            for group, members in groups.items():
                logs = np.log10(values_of(days, members))
                bx.append(logs[boot.draws[group]])
                by.append(per_group[group])
            bx, by = np.concatenate(bx, 1), np.concatenate(by, 1)
            bxc = bx - bx.mean(1, keepdims=True)
            slopes = (bxc * (by - by.mean(1, keepdims=True))).sum(1) / (bxc ** 2).sum(1)
            add_summary("slope of K on log10(days) (descriptive)" + tag, name, slope, *bootstrap.percentile_ci(slopes))
            if condition == "naive" and name in H4_DECODERS:
                holds[name] = high < 0
                add_summary("H4 holds for decoder", name, str(holds[name]), note=f"testable {testable[name]}")
    # Descriptive: K(d) against channel survival (Willa, added before any cross-day result).
    survival = {}
    for session_name in names:
        survival[session_name] = infos[session_name][1]["channel_survival"]
    xs_log, xs_surv = [], []
    for session_name in names:
        xs_log.append(np.log10(days[session_name]))
        xs_surv.append(survival[session_name])
    r_days_survival = float(np.corrcoef(xs_log, xs_surv)[0, 1])
    collinear = abs(r_days_survival) >= COLLINEAR_R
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
        ks, ss, ls = [], [], []
        bk, bs, bl = [], [], []
        for group, members in groups.items():
            for m in members:
                ks.append(point[m])
                ss.append(survival[m])
                ls.append(np.log10(days[m]))
            bk.append(per_group[group])
            bs.append(np.array(values_of(survival, members))[boot.draws[group]])
            bl.append(np.log10(values_of(days, members))[boot.draws[group]])
        bk, bs, bl = np.concatenate(bk, 1), np.concatenate(bs, 1), np.concatenate(bl, 1)
        rho = float(spearmanr(ss, ks)[0])
        rk, rs = rankdata(bk, axis=1), rankdata(bs, axis=1)
        rk, rs = rk - rk.mean(1, keepdims=True), rs - rs.mean(1, keepdims=True)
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
        days_ci, survival_ci = (float("nan"), float("nan")), (float("nan"), float("nan"))
        if len(boot_coef) > 0:
            days_ci = bootstrap.percentile_ci(boot_coef[:, 1])
            survival_ci = bootstrap.percentile_ci(boot_coef[:, 2])
        fit_note = f"{len(boot_coef)} of {bk.shape[0]} resamples of full rank"
        add_summary("K ~ log10(days) + survival: log10(days) coefficient (descriptive)", name, float(coef[1]),
                    *days_ci, note=f"slope with channel survival held fixed; {fit_note}")
        add_summary("K ~ log10(days) + survival: survival coefficient (descriptive)", name, float(coef[2]),
                    *survival_ci, note=f"K per unit of channel survival; {fit_note}")
    verdict = decide_h4(holds, testable)
    hold_names, fail_names = [], []
    for name in H4_DECODERS:
        if holds[name]:
            hold_names.append(name)
        else:
            fail_names.append(name)
    add_summary("H4 verdict", "", verdict, note=f"holds: {hold_names}; does not hold: {fail_names}")

    # H5 (late group). Deciding: PC Wiener, CCA, all late sessions.
    # Sensitivity (spec v3, reported, never deciding): the same rule without the late sessions aligned at
    # reduced k (k_d below day 0's k on some array), with its own session bootstrap over the remaining sessions.
    def h5_family(late, boot_h5, tag, role):
        n = len(late)
        below = 0
        for session_name in late:
            if infos[session_name][1]["targets_in_calibration"] < MIN_TARGETS:
                below += 1
        add_summary(f"late sessions with calibration covering < 6 targets{tag}", "", below, note=f"of {n}")
        for name in PC_DECODERS:
            seeds = sorted(stats0[name])
            r2_0 = r2_rows(by_seeds(stats0[name], seeds), boot_h5.counts0).mean(0)          # [B]
            point_0 = float(r2_rows(by_seeds(stats0[name], seeds), once0).mean())
            for method in ["CCA", "Procrustes"]:
                gains, drops, gains_b, drops_b, full_gap = [], [], [], [], []
                for session_name in late:
                    once = np.ones((1, n_trials[session_name]))
                    naive = stats[(name, "naive")][session_name]
                    aligned = stats[(name, f"aligned ({method})")][session_name]
                    r_naive = r2_rows(by_seeds(naive, seeds), once).mean()
                    r_aligned = r2_rows(by_seeds(aligned, seeds), once).mean()
                    gains.append(r_aligned - r_naive)
                    drops.append(point_0 - r_naive)
                    rn = r2_rows(by_seeds(naive, seeds), boot_h5.counts[session_name]).mean(0)
                    ra = r2_rows(by_seeds(aligned, seeds), boot_h5.counts[session_name]).mean(0)
                    gains_b.append(ra - rn)
                    drops_b.append(np.repeat(r2_0, n) - rn)
                    if (name, "full recalibration") in stats:
                        full = stats[(name, "full recalibration")][session_name]
                        full_gap.append(r2_rows(by_seeds(full, sorted(full)), once).mean() - r_naive)
                g = gather(gains_b, boot_h5.draws["late"]).mean(1)
                dr = gather(drops_b, boot_h5.draws["late"]).mean(1)
                recovery = float(np.mean(gains) / np.mean(drops))
                r_ci = bootstrap.percentile_ci(g / dr)
                drop_ci = bootstrap.percentile_ci(dr)
                add_summary(f"H5 late-group drop (day 0 - naive) [{method}]{tag}", name, float(np.mean(drops)), *drop_ci)
                add_summary(f"H5 late-group gain (aligned - naive) [{method}]{tag}", name, float(np.mean(gains)),
                            *bootstrap.percentile_ci(g))
                n_cals = []
                for session_name in late:
                    n_cals.append(infos[session_name][1]["n_cal"])
                add_summary(f"H5 recovery R [{method}]{tag}", name, recovery, *r_ci, note=f"n_cal per session: {n_cals}")
                if full_gap:
                    add_summary(f"recovery over the full-recalibration gap (secondary) [{method}]{tag}", name,
                                float(np.mean(gains) / np.mean(full_gap)))
                if name == "PC Wiener" and method == "CCA":
                    add_summary(f"H5 verdict{tag}", "", decide_h5(r_ci, drop_ci, below, n),
                                note=f"{role}PC Wiener, CCA; gates (feasibility, drop) checked first; late sessions: {late}")

    late_all = groups["late"]
    reduced, full_k = [], []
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
    h5_family(late_all, boot, "", "deciding: ")
    if reduced and full_k:
        n_resamples = bootstrap.N_RESAMPLES
        if quick:
            n_resamples = 200
        boot_sens = Bootstrap({"late": full_k}, n_trials, n_test0, n_resamples)
        h5_family(full_k, boot_sens, " (sensitivity: reduced-k late sessions excluded)",
                  "sensitivity, not deciding: ")



def score_dir(commit, variant, quick):
    return output_path(SCORE_CACHE, quick) / commit / VARIANT_TAGS[variant]


def save_stats(path_stem, entries, record):
    """entries: [(key list, array)]; writes <stem>.npz (arrays a0, a1, ... in order) and <stem>.json (record
    plus the keys in the same order)."""
    arrays = {}
    keys = []
    for index, (key, array) in enumerate(entries):
        arrays[f"a{index}"] = array
        keys.append(key)
    record = dict(record)
    record["keys"] = keys
    np.savez(path_stem.with_suffix(".npz"), **arrays)
    path_stem.with_suffix(".json").write_text(json.dumps(record) + "\n")


def load_stats(path_stem):
    record = json.loads(path_stem.with_suffix(".json").read_text())
    entries = []
    with np.load(path_stem.with_suffix(".npz")) as arrays:
        for index, key in enumerate(record["keys"]):
            entries.append((key, arrays[f"a{index}"]))
    return record, entries


def save_day0_scores(folder, variant, dims0, n_test0, stats0, day0_rows, expected, excluded):
    folder.mkdir(parents=True, exist_ok=True)
    entries = []
    for name, by_seed in stats0.items():
        for seed, array in by_seed.items():
            entries.append(([name, seed], array))
    save_stats(folder / "day0", entries, {"variant": variant, "dims0": dims0, "n_test0": n_test0,
                                          "day0_rows": day0_rows, "expected_sessions": expected,
                                          "excluded": excluded, "commit": common._git_commit()})


def save_session_scores(folder, session_name, day, info, n_test, session_stats):
    entries = []
    for (name, condition), by_seed in session_stats.items():
        for seed, array in by_seed.items():
            entries.append(([name, condition, seed], array))
    save_stats(folder / session_name, entries, {"session": session_name, "day": day, "n_trials": n_test,
                                                "info": info, "commit": common._git_commit()})


def load_variant_scores(folder):
    """One variant's summary inputs from its saved files; refuses if any expected session is missing."""
    record0, entries0 = load_stats(folder / "day0")
    stats0 = {}
    for (name, seed), array in entries0:
        stats0.setdefault(name, {})[seed] = array
    stats, n_trials, infos = {}, {}, {}
    missing = []
    for session_name in record0["expected_sessions"]:
        if not (folder / f"{session_name}.json").exists():
            missing.append(session_name)
    if missing:
        raise RuntimeError(f"{folder}: no saved scores for {missing}; scoring did not finish")
    for session_name in record0["expected_sessions"]:
        record, entries = load_stats(folder / session_name)
        infos[session_name] = (record["day"], record["info"])
        n_trials[session_name] = record["n_trials"]
        for (name, condition, seed), array in entries:
            stats.setdefault((name, condition), {}).setdefault(session_name, {})[seed] = array
    return {"variant": record0["variant"], "dims0": record0["dims0"], "n_test0": record0["n_test0"],
            "stats0": stats0, "stats": stats, "n_trials": n_trials, "infos": infos,
            "day0_rows": record0["day0_rows"], "excluded": record0["excluded"]}


def build_outputs(per_variant, quick):
    """(rows, summary) from each variant's scores, in VARIANTS order (the in-memory and --summary-only paths)."""
    rows, summary = [], []
    for scores in per_variant:
        variant = scores["variant"]
        rows.extend(scores["day0_rows"])
        for record in scores["excluded"]:
            summary.append({"variant": variant, "quantity": "excluded session (spec v2)", "decoder": "",
                            "value": record["session"], "ci_low": "", "ci_high": "",
                            "note": f"+{record['day']}, {record['group']} group: {record['reason']}; "
                                    f"electrodes {record['electrodes']}"})
        summarize(variant, scores["dims0"], scores["n_test0"], scores["stats0"], scores["stats"],
                  scores["n_trials"], scores["infos"], rows, summary, quick)
    return rows, summary


def summary_only(commit, quick):
    per_variant = []
    for variant in VARIANTS:
        per_variant.append(load_variant_scores(score_dir(commit, variant, quick)))
    print(f"summary-only: rebuilt from {output_path(SCORE_CACHE, quick) / commit}", flush=True)
    rows, summary = build_outputs(per_variant, quick)
    write_outputs(rows, summary, quick)


def write_outputs(rows, summary, quick):
    for path, table in [(SESSIONS_CSV, rows), (SUMMARY_CSV, summary)]:
        out = output_path(path, quick)
        out.parent.mkdir(parents=True, exist_ok=True)
        with open(out, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(table[0]))
            writer.writeheader()
            writer.writerows(table)
        print(f"saved {out}")
    for r in summary:
        if "verdict" in r["quantity"]:
            print(f"  {verdict_prefix()}[{r['variant']}] {r['quantity']}: {r['value']} ({r['note']})")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-only", action="store_true")
    parser.add_argument("--quick", action="store_true", help="plumbing check: 2 later sessions, 1 seed, scratch/quick")
    parser.add_argument("--allow-dirty", action="store_true", help="run on a dirty tree (quick checks only)")
    parser.add_argument("--summary-only", metavar="COMMIT", help="rebuild the outputs from scratch/drift_cache/COMMIT")
    args = parser.parse_args()
    if args.train_only:
        outputs = [str(SELECTION_JSON.relative_to(ROOT))]
    else:
        outputs = [str(SESSIONS_CSV.relative_to(ROOT)), str(SUMMARY_CSV.relative_to(ROOT))]
    start_run(outputs, allow_dirty=args.allow_dirty, quick=args.quick)
    if args.summary_only:
        summary_only(args.summary_only, args.quick)
    else:
        run(args.train_only, args.quick)
