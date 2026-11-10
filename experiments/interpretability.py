"""Experiment F: what the decoders learned (descriptive; no verdicts beyond H8). Frozen spec:
docs/specs/experiment-f-interpretability-v1.md (sha256 86b79c7b4e3e). Monkey M, day 0, bin-end
labels, the Experiment A split (127 / 27 / 28 trials).

  F1 linear probes on GRU hidden states (target, position, speed, trial phase): trained GRU,
     GRU+dropout, H8's untrained GRU (seeds 1-5) and the GRU's own input as a reference.
     Ridge (position, speed) / multinomial logistic (target, phase); one regularization
     strength per probe from 10^-3..10^4 on validation trials; scored once on the 28 test
     trials. "Learned" = paired difference from the untrained control > 2·SE (SD of the 5
     paired differences / sqrt 5) AND its 95% trial-bootstrap CI excludes 0.
  F2 fixed and slow points (experiments/fixed_points.py; gate tests/test_fixed_points.py)
     under the training-mean input (zero after z-scoring): 1,000 initial states from
     training-trial trajectories plus noise (0.01 x state SD per unit).
  F3 sparse autoencoder on the transformer's final-token LayerNorm output (64-d), 8x
     expansion, L1 chosen on validation; time-boxed to 2 h; seed 1 primary.
  Rule 13: F1 and F2 headline numbers also on the 92 units without the 8 duplicate PMd units,
     with GRU and GRU+dropout retrained on them (10 models; --train-only trains them).

Usage:
  python experiments/interpretability.py --train-only   # train the 10 rule-13 GRUs (rule 12 runs the suite)
  python experiments/interpretability.py                # F1-F3 (every model must be cached)
  python experiments/interpretability.py --f2-v2        # F2 under spec v2
  python experiments/interpretability.py --figure       # the figure from committed results
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression, Ridge

import bootstrap
import channel_loss_random as h1
import fixed_points as fp
import model_cache
import template_baseline as tb
from common import ROOT, split_trials, start_run
from decoders import active_units, causal_gaussian_smooth
from decoders.rnn import GRUDecoder
from decoders.transformer import TransformerDecoder

SEEDS = [1, 2, 3, 4, 5]
GRID = [10.0 ** k for k in range(-3, 5)]
N_INITS = 1000
INIT_NOISE = 0.01
SAE_EXPANSION = 8
SAE_L1_GRID = [1e-3, 3e-3, 1e-2, 3e-2, 1e-1]
SAE_VE_FLOOR = 0.90
SAE_TIME_BOX_S = 2 * 3600
INTERPRETABLE = 0.5
MOVING = 10.0
PROBES_CSV = ROOT / "results" / "interpretability_probes.csv"
FP_CSV = ROOT / "results" / "interpretability_fixed_points.csv"
SAE_CSV = ROOT / "results" / "interpretability_sae.csv"
FIGURE = ROOT / "figures" / "interpretability.png"
SYNCHRONY_JSON = ROOT / "checks" / "unit_synchrony.json"


# ---------------------------------------------------------------- data and models

def setup(session):
    y = session["velocity"]
    train, val, test = split_trials(session["trial_ids"])
    keep = active_units(session["spikes"], train, session["bin_size"], h1.MIN_RATE_HZ)
    rates = session["spikes"][train].mean(0) / session["bin_size"]
    pairs = [p["units"] for p in json.loads(SYNCHRONY_JSON.read_text())["flagged_pairs"] if p["flag"] == "duplicate"]
    drop = sorted({min(p, key=lambda u: rates[u]) for p in pairs})
    dedup = keep.copy()
    dedup[drop] = False
    unit_set = {"kind": "all units", "deduplicated": True, "dropped_hash": model_cache.index_hash(np.array(drop)),
                "experiment": "interpretability"}
    variants = {"all units": keep, "without duplicates (rule 13)": dedup}
    X = {v: causal_gaussian_smooth(session["spikes"][:, m], h1.SMOOTH_SD_BINS) for v, m in variants.items()}
    return {"y": y, "train": train, "val": val, "test": test, "keep": variants, "X": X, "unit_set": unit_set,
            "drop": drop}


def must_not_train():
    raise AssertionError("cache miss: run --train-only first (and the cache test) before F reads any model")


def deep_model(label, seed, d, session, variant, allow_train=False):
    keep = d["keep"][variant]
    if variant == "all units":
        config = h1.deep_cache_config(label, seed, keep, d["train"], d["val"], session)
    else:
        config = model_cache.cache_config(h1.deep_decoder(label, seed), {**h1.INPUT_SPEC, "unit_set": d["unit_set"]},
                                          h1.target_spec(session), session["session"].split("_")[1], keep,
                                          d["train"], d["val"])
    fit = (lambda: h1.deep_decoder(label, seed).fit(d["X"][variant], d["y"], d["train"], d["val"])) if allow_train \
        else must_not_train
    model, _, trained = model_cache.get_or_train(label, config, fit, h1.MODELS)
    return model, trained


def gru_states(net, Xz, block=5000):
    """Hidden states [T, H] of net.gru run statefully over the whole session (as H8)."""
    out, h = [], None
    with torch.no_grad():
        for s in range(0, len(Xz), block):
            z, h = net.gru(torch.from_numpy(Xz[None, s:s + block]), h)
            out.append(z[0].numpy())
    return np.concatenate(out)


def untrained_gru(X, train, seed):
    """H8's control: same architecture and input z-scoring, random init (torch seed), no training."""
    control = GRUDecoder(**h1.CONFIG["GRU"], seed=seed)
    torch.manual_seed(seed)
    net = control._build_net(X.shape[1])
    net.eval()
    mu, sd = X[train].mean(0), X[train].std(0) + 1e-6
    return net, ((X - mu) / sd).astype(np.float32)


def all_states(session, d, variant):
    """{(model, seed): (net, states [T, H], readout or None)} plus the input reference."""
    X = d["X"][variant]
    out = {}
    for label, name in [("GRU", "trained GRU"), ("GRU+dropout", "GRU+dropout")]:
        for s in SEEDS:
            m, _ = deep_model(label, s, d, session, variant)
            m.net.eval()
            Xz = ((X - m.x_mu) / m.x_sd).astype(np.float32)
            out[(name, s)] = (m.net, gru_states(m.net, Xz), m)
    for s in SEEDS:
        net, Xz = untrained_gru(X, d["train"], s)
        out[("untrained GRU", s)] = (net, gru_states(net, Xz), None)
    mu, sd = X[d["train"]].mean(0), X[d["train"]].std(0) + 1e-6
    out[("input (reference)", 0)] = (None, ((X - mu) / sd).astype(np.float32), None)
    return out


# ---------------------------------------------------------------- labels

def labels(session, d):
    """Per-bin target (-1 where not scored), phase (0 pre-target, 1 delay, 2 reaction,
    3 movement; -1 outside trials), position, speed; and the test trials' bins."""
    T = len(d["y"])
    centers = session["t"]
    bin_starts = centers - session["bin_size"] / 2
    target = -np.ones(T, int)
    phase = -np.ones(T, int)
    for tid, trial in tb.trial_table(session).items():
        row = session["trials"].loc[tid]
        on_bin = int(np.searchsorted(bin_starts, row["target_on_time"], side="right") - 1)
        onset, _ = tb.movement_onset_bin(d["y"], trial)
        b = trial["bins"]
        phase[b] = np.select([b < on_bin, b < trial["go_bin"], b < onset], [0, 1, 2], 3)
        target[b[b >= on_bin]] = trial["target"]
    trials = tb.trial_ids_in(session, d["test"])
    trial_bins = [np.flatnonzero((session["trial_ids"] == t) & d["test"]) for t in trials]
    return {"target": target, "phase": phase, "position": session["position"],
            "speed": np.linalg.norm(d["y"], axis=1), "trial_bins": trial_bins}


# ---------------------------------------------------------------- F1 probes

def standardize(H, train):
    mu, sd = H[train].mean(0), H[train].std(0) + 1e-6
    return (H - mu) / sd


def r2(y, p):
    y, p = y.reshape(len(y), -1), p.reshape(len(p), -1)
    return float((1 - ((y - p) ** 2).sum(0) / ((y - y.mean(0)) ** 2).sum(0)).mean())


def balanced_accuracy(y, p):
    return float(np.mean([(p[y == c] == c).mean() for c in np.unique(y)]))


def fit_probe(kind, H, target, train, val):
    """Probe fit on training bins, strength chosen on validation bins. Returns (model, strength).
    Frozen rule 10: a best strength at either grid edge is extended by factors of 10 while the
    next step gains >= 0.01 on validation."""
    def fit(lam):
        if kind == "ridge":
            m = Ridge(alpha=lam).fit(H[train], target[train])
            return r2(target[val], m.predict(H[val])), m
        m = LogisticRegression(C=1 / lam, max_iter=300).fit(H[train], target[train])
        return balanced_accuracy(target[val], m.predict(H[val])), m

    scored = {lam: fit(lam) for lam in GRID}
    best = max(scored, key=lambda lam: scored[lam][0])
    for edge, factor in [(GRID[0], 0.1), (GRID[-1], 10.0)]:
        lam = best
        while lam == edge:
            nxt = lam * factor
            scored[nxt] = fit(nxt)
            if scored[nxt][0] - scored[lam][0] >= 0.01:
                best = lam = edge = nxt
            else:
                break
    return scored[best][1], best


def ba_stats(y, p, trial_bins, classes):
    """[n_trials, n_classes, 2] = (n, correct) per trial and true class."""
    s = np.zeros((len(trial_bins), len(classes), 2))
    for k, b in enumerate(trial_bins):
        for j, c in enumerate(classes):
            sel = b[y[b] == c]
            s[k, j] = (len(sel), (p[sel] == c).sum())
    return s


def ba_from_counts(stats, counts):
    pooled = np.einsum("bk,kcj->bcj", counts, stats)
    with np.errstate(invalid="ignore", divide="ignore"):
        acc = pooled[..., 1] / pooled[..., 0]
    return np.nanmean(acc, axis=1)


PROBES = {"target": ("logistic", "target"), "position": ("ridge", "position"),
          "speed": ("ridge", "speed"), "phase": ("logistic", "phase")}


def score_probe(name, H, lab, d, counts, all_counts):
    kind, key = PROBES[name]
    target = lab[key]
    scored = target >= 0 if key in ("target", "phase") else np.ones(len(target), bool)
    train, val = d["train"] & scored, d["val"] & scored
    Hs = standardize(H, d["train"])
    m, lam = fit_probe(kind, Hs, target, train, val)
    bins = [b[scored[b]] for b in lab["trial_bins"]]
    idx = np.concatenate(bins)
    pred = np.zeros(target.shape) if kind == "ridge" else -np.ones(len(target), int)
    pred[idx] = m.predict(Hs[idx])
    if kind == "ridge":
        y2 = target if target.ndim == 2 else np.stack([target, target], 1)
        p2 = pred if pred.ndim == 2 else np.stack([pred, pred], 1)
        stats = bootstrap.trial_stats(y2, p2, bins)
        return float(bootstrap.r2_from_counts(stats, all_counts)[0]), bootstrap.r2_from_counts(stats, counts), lam
    classes = np.unique(target[scored])
    stats = ba_stats(target, pred, bins, classes)
    return float(ba_from_counts(stats, all_counts)[0]), ba_from_counts(stats, counts), lam


def run_f1(session, d, lab, states_by_variant, counts):
    all_counts = np.ones((1, counts.shape[1]))
    rows, summary = [], []
    for variant, states in states_by_variant.items():
        for name in PROBES:
            values, resampled = {}, {}
            for (model, s), (_, H, _) in states.items():
                t0 = time.time()
                values[(model, s)], resampled[(model, s)], lam = score_probe(name, H.astype(np.float64), lab, d, counts,
                                                                             all_counts)
                rows.append({"variant": variant, "probe": name, "model": model, "seed": s, "value": values[(model, s)],
                             "strength": lam})
                print(f"  F1 {variant[:7]} {name:8s} {model:18s} seed {s}: {values[(model, s)]:.3f} "
                      f"(λ {lam:g}; {time.time() - t0:.0f} s)", flush=True)
            for a, b, label in [("trained GRU", "untrained GRU", True), ("GRU+dropout", "untrained GRU", True),
                                ("GRU+dropout", "trained GRU", False)]:
                diffs = np.array([values[(a, s)] - values[(b, s)] for s in SEEDS])
                se = diffs.std(ddof=1) / np.sqrt(len(SEEDS))
                boot = np.mean([resampled[(a, s)] - resampled[(b, s)] for s in SEEDS], axis=0)
                low, high = bootstrap.percentile_ci(boot)
                summary.append({"variant": variant, "probe": name, "comparison": f"{a} - {b}",
                                "difference": diffs.mean(), "two_se": 2 * se, "ci_low": low, "ci_high": high,
                                "a_mean": np.mean([values[(a, s)] for s in SEEDS]),
                                "b_mean": np.mean([values[(b, s)] for s in SEEDS]),
                                "learned": (bool(diffs.mean() > 2 * se and low > 0) if label else None)})
            ref = values[("input (reference)", 0)]
            low, high = bootstrap.percentile_ci(resampled[("input (reference)", 0)])
            summary.append({"variant": variant, "probe": name, "comparison": "input (reference)", "difference": None,
                            "two_se": None, "ci_low": low, "ci_high": high, "a_mean": ref, "b_mean": None,
                            "learned": None})
    return pd.DataFrame(rows), pd.DataFrame(summary)


# ---------------------------------------------------------------- F2 fixed points

def run_f2(session, d, states_by_variant):
    rows, spectra = [], {}
    for variant, states in states_by_variant.items():
        for (model, s), (net, H, decoder) in states.items():
            if net is None or (variant != "all units" and model == "GRU+dropout"):
                continue                                  # rule 13 line: trained and untrained GRU only
            t0 = time.time()
            step = fp.gru_step_fn(net.gru, np.zeros(net.gru.input_size))     # training-mean input = 0 in z-space
            traj = H[d["train"]].astype(np.float64)
            rng = np.random.default_rng(s)
            inits = traj[rng.choice(len(traj), N_INITS, replace=False)]
            inits = inits + rng.normal(0, 1, inits.shape) * INIT_NOISE * traj.std(0)
            scale = float(np.sqrt(((traj - traj.mean(0)) ** 2).sum(1).mean()))
            points = fp.find(step, inits, scale)
            test_states = H[d["test"]].astype(np.float64)
            centre = test_states.mean(0)
            fixed = [p for p in points if p["kind"] == "fixed"] or points
            share, nearest_desc = np.nan, None
            if fixed:
                nearest = min(fixed, key=lambda p: np.linalg.norm(p["h"] - centre))
                U = fp.slow_subspace(nearest)
                Xc = test_states - test_states.mean(0)
                share = float(((Xc @ U) ** 2).sum() / (Xc ** 2).sum()) if U.shape[1] else 0.0
                nearest_desc = fp.describe(nearest)
                spectra[(variant, model, s)] = nearest["eigenvalues"]
            for p in points:
                desc = fp.describe(p)
                vel = [np.nan, np.nan]
                if decoder is not None:
                    with torch.no_grad():
                        z = net.out(torch.tensor(p["h"], dtype=torch.float32)[None]).numpy()[0]
                    vel = list(z * decoder.y_sd + decoder.y_mu)
                rows.append({"variant": variant, "model": model, "seed": s, **desc,
                             "slow_rotation_hz": json.dumps(desc["slow_rotation_hz"]),
                             "decoded_vx": vel[0], "decoded_vy": vel[1],
                             "distance_to_test_mean": float(np.linalg.norm(p["h"] - centre)),
                             "nearest_to_test_mean": bool(nearest_desc is not None and p["h"] is nearest["h"]),
                             "slow_share_of_test_variance": share if (nearest_desc is not None and p["h"] is nearest["h"]) else np.nan})
            n_fixed = sum(p["kind"] == "fixed" for p in points)
            print(f"  F2 {variant[:7]} {model:14s} seed {s}: {n_fixed} fixed, {len(points) - n_fixed} slow; nearest "
                  f"{nearest_desc}; slow-subspace share {share:.3f} ({time.time() - t0:.0f} s)", flush=True)
    return pd.DataFrame(rows), spectra


FP_V2_CSV = ROOT / "results" / "interpretability_fixed_points_v2.csv"


def run_f2_v2(session, d, states_by_variant):
    """F2 under spec v2: search constrained to (-1, 1)^H (h = tanh z); points accepted only within
    D = the 95th percentile of validation states' distance to their nearest training-trial state. Same models and initial
    states as v1 (seed-s generator, 1,000 states, noise 0.01 x state SD)."""
    rows = []
    for variant, states in states_by_variant.items():
        for (model, s), (net, H, decoder) in states.items():
            if net is None or (variant != "all units" and model == "GRU+dropout"):
                continue
            t0 = time.time()
            step = fp.gru_step_fn(net.gru, np.zeros(net.gru.input_size))     # training-mean input = 0 in z-space
            traj = H[d["train"]].astype(np.float64)
            rng = np.random.default_rng(s)
            inits = traj[rng.choice(len(traj), N_INITS, replace=False)]
            inits = inits + rng.normal(0, 1, inits.shape) * INIT_NOISE * traj.std(0)
            scale = float(np.sqrt(((traj - traj.mean(0)) ** 2).sum(1).mean()))
            D = fp.acceptance_distance(traj, H[d["val"]].astype(np.float64))
            accepted, rejected = fp.find_bounded(step, inits, scale, trajectory=traj, max_distance=D)
            test_states = H[d["test"]].astype(np.float64)
            centre = test_states.mean(0)
            Xc = test_states - centre
            fixed = [p for p in accepted if p["kind"] == "fixed"]
            nearest = min(fixed, key=lambda p: np.linalg.norm(p["h"] - centre)) if fixed else None
            share = np.nan
            if nearest is not None:
                U = fp.slow_subspace(nearest)
                share = float(((Xc @ U) ** 2).sum() / (Xc ** 2).sum()) if U.shape[1] else 0.0
            base = {"variant": variant, "model": model, "seed": s, "trajectory_scale": scale,
                    "accept_distance": D, "first_draft_distance": fp.OLD_RELATIVE * scale}
            for p in accepted:
                desc = fp.describe(p)
                vel = [np.nan, np.nan]
                if decoder is not None and p["kind"] == "fixed":
                    with torch.no_grad():
                        z = net.out(torch.tensor(p["h"], dtype=torch.float32)[None]).numpy()[0]
                    vel = list(z * decoder.y_sd + decoder.y_mu)
                is_nearest = nearest is not None and p is nearest
                rows.append({**base, "status": "accepted", **desc, "slow_rotation_hz": json.dumps(desc["slow_rotation_hz"]),
                             "distance_to_trajectory": p["distance"], "max_abs_h": float(np.abs(p["h"]).max()),
                             "distance_to_test_mean": float(np.linalg.norm(p["h"] - centre)),
                             "decoded_vx": vel[0], "decoded_vy": vel[1], "nearest_to_test_mean": is_nearest,
                             "slow_share_of_test_variance": share if is_nearest else np.nan})
            for p in rejected:
                rows.append({**base, "status": "rejected (distance)", "kind": p["kind"], "q": p["q"],
                             "distance_to_trajectory": p["distance"], "max_abs_h": float(np.abs(p["h"]).max()),
                             "distance_to_test_mean": float(np.linalg.norm(p["h"] - centre))})
            n_fixed = len(fixed)
            print(f"  F2v2 {variant[:7]} {model:14s} seed {s}: accepted {n_fixed} fixed, {len(accepted) - n_fixed} slow; "
                  f"rejected {len(rejected)} (D {D:.3f}); nearest "
                  f"{fp.describe(nearest) if nearest is not None else None}; slow share {share:.3f} ({time.time() - t0:.0f} s)",
                  flush=True)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- F3 sparse autoencoder

def transformer_activations(decoder, X, rows):
    """Final-token LayerNorm output [n_rows, d_model] at each requested bin (what the readout sees)."""
    captured = []
    hook = decoder.net.norm.register_forward_hook(lambda mod, inp, out: captured.append(out[:, -1].detach().numpy()))
    with torch.no_grad():
        decoder.predict(X, rows=rows)
    hook.remove()
    return np.concatenate(captured)


class SAE(torch.nn.Module):
    def __init__(self, d, k):
        super().__init__()
        self.enc = torch.nn.Linear(d, k)
        self.dec = torch.nn.Linear(k, d)
        self.normalize()

    def normalize(self):
        with torch.no_grad():
            self.dec.weight /= self.dec.weight.norm(dim=0, keepdim=True) + 1e-12

    def forward(self, x):
        f = torch.relu(self.enc(x))
        return self.dec(f), f


def train_sae(A_train, l1, seed=0, epochs=40, batch=256):
    torch.manual_seed(seed)
    sae = SAE(A_train.shape[1], SAE_EXPANSION * A_train.shape[1])
    opt = torch.optim.Adam(sae.parameters(), lr=1e-3)
    data = torch.tensor(A_train, dtype=torch.float32)
    for _ in range(epochs):
        for idx in torch.randperm(len(data)).split(batch):
            x = data[idx]
            recon, f = sae(x)
            loss = ((recon - x) ** 2).mean() + l1 * f.abs().sum(1).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            sae.normalize()
    return sae


def sae_eval(sae, A):
    with torch.no_grad():
        recon, f = sae(torch.tensor(A, dtype=torch.float32))
    recon, f = recon.numpy(), f.numpy()
    ve = 1 - ((A - recon) ** 2).sum() / ((A - A.mean(0)) ** 2).sum()
    return float(ve), recon, f


def eta2(values, groups):
    total = ((values - values.mean()) ** 2).sum()
    if total == 0:
        return 0.0
    between = sum(len(v) * (v.mean() - values.mean()) ** 2 for v in (values[groups == g] for g in np.unique(groups)))
    return float(between / total)


def linear_r2(values, X):
    if values.var() == 0:
        return 0.0
    X1 = np.column_stack([X, np.ones(len(X))])
    coef, *_ = np.linalg.lstsq(X1, values, rcond=None)
    return float(1 - ((values - X1 @ coef) ** 2).sum() / ((values - values.mean()) ** 2).sum())


def interpret(f_test, f_train, lab, test_idx, y):
    """Per live feature: the share of its test-bin activation variance each task variable explains."""
    live = np.flatnonzero((f_train > 0).any(0))
    target, phase, speed = lab["target"][test_idx], lab["phase"][test_idx], lab["speed"][test_idx]
    vel = y[test_idx]
    moving = speed > MOVING
    direction = np.column_stack([np.cos(np.arctan2(vel[:, 1], vel[:, 0])), np.sin(np.arctan2(vel[:, 1], vel[:, 0]))])
    out = []
    for j in live:
        a = f_test[:, j]
        scores = {"target": eta2(a[target >= 0], target[target >= 0]), "phase": eta2(a[phase >= 0], phase[phase >= 0]),
                  "speed": linear_r2(a, speed[:, None]),
                  "direction": linear_r2(a[moving], direction[moving]) if moving.sum() > 2 else 0.0}
        best = max(scores, key=scores.get)
        out.append({"feature": int(j), "active_test_fraction": float((a > 0).mean()), **scores,
                    "best": best, "best_share": scores[best], "interpretable": scores[best] >= INTERPRETABLE})
    return out, len(live)


def sae_on(decoder, X, d, lab, label, seed, readout=True):
    rows = d["train"] | d["val"] | d["test"]
    idx = np.flatnonzero(rows)
    A = transformer_activations(decoder, X, rows)
    pos = {b: i for i, b in enumerate(idx)}
    pick = lambda m: np.array([pos[b] for b in np.flatnonzero(m)])
    tr, va, te = pick(d["train"]), pick(d["val"]), pick(d["test"])
    mu, sd = A[tr].mean(0), A[tr].std(0) + 1e-6
    Z = (A - mu) / sd
    chosen, fits = None, []
    for l1 in SAE_L1_GRID:
        sae = train_sae(Z[tr], l1, seed=seed)
        ve_val = sae_eval(sae, Z[va])[0]
        fits.append((l1, ve_val, sae))
        print(f"    SAE {label} seed {seed} L1 {l1:g}: val variance explained {ve_val:.3f}", flush=True)
    ok = [f for f in fits if f[1] >= SAE_VE_FLOOR]
    l1, ve_val, sae = max(ok, key=lambda f: f[0]) if ok else fits[0]
    ve_test, recon, f_test = sae_eval(sae, Z[te])
    _, _, f_train = sae_eval(sae, Z[tr])
    result = {"model": label, "seed": seed, "l1": l1, "val_variance_explained": ve_val, "floor_met": bool(ok),
              "test_variance_explained": ve_test, "mean_l0_test": float((f_test > 0).sum(1).mean()),
              "dead_features": int((~(f_train > 0).any(0)).sum()), "n_features": f_train.shape[1]}
    if readout:
        with torch.no_grad():
            orig = decoder.net.out(torch.tensor(A[te], dtype=torch.float32)).numpy() * decoder.y_sd + decoder.y_mu
            rec = decoder.net.out(torch.tensor(recon * sd + mu, dtype=torch.float32)).numpy() * decoder.y_sd + decoder.y_mu
        y_te = d["y"][d["test"]]
        result["test_r2_original"] = r2(y_te, orig)
        result["test_r2_reconstructed"] = r2(y_te, rec)
    feats, n_live = interpret(f_test, f_train, lab, np.flatnonzero(d["test"]), d["y"])
    result["live_features"] = n_live
    result["interpretable_features"] = int(sum(f["interpretable"] for f in feats))
    result["interpretable_by_variable"] = json.dumps(pd.Series([f["best"] for f in feats if f["interpretable"]],
                                                               dtype=str).value_counts().to_dict())
    return result, feats


def run_f3(session, d, lab):
    t_start = time.time()
    X = d["X"]["all units"]
    results, features = [], {}
    for s in SEEDS:
        if time.time() - t_start > SAE_TIME_BOX_S:
            print(f"  F3 time box reached before seed {s}")
            break
        m, _ = deep_model("Transformer", s, d, session, "all units")
        res, feats = sae_on(m, X, d, lab, "trained transformer", s)
        results.append(res)
        features[("trained transformer", s)] = feats
        if s == 1:
            control = TransformerDecoder(**h1.CONFIG["Transformer"], seed=1)
            torch.manual_seed(1)
            control.net = control._build_net(X.shape[1])
            control.x_mu, control.x_sd = X[d["train"]].mean(0), X[d["train"]].std(0) + 1e-6
            control.y_mu, control.y_sd = np.zeros(2), np.ones(2)
            res_u, feats_u = sae_on(control, X, d, lab, "untrained transformer (reference)", 1, readout=False)
            results.append(res_u)
            features[("untrained transformer (reference)", 1)] = feats_u
        print(f"  F3 seed {s}: {res['interpretable_features']} of {res['live_features']} live features interpretable "
              f"({time.time() - t_start:.0f} s)", flush=True)
    elapsed = time.time() - t_start
    for r in results:
        r["elapsed_s"] = round(elapsed)
    return pd.DataFrame(results), features


# ---------------------------------------------------------------- figure

def figure(summary, rows, spectra, sae):
    import figure_style as st
    fig, axes = st.new(3, width=11, height=3.2, gridspec_kw={"width_ratios": [1.6, 1, 1]})
    ax = axes[0]
    colors = {"trained GRU": st.color("GRU"), "GRU+dropout": st.color("GRU"), "untrained GRU": st.NEUTRAL,
              "input (reference)": st.INK_2}
    r = rows[rows.variant == "all units"]
    for i, probe in enumerate(PROBES):
        for j, model in enumerate(colors):
            v = r[(r.probe == probe) & (r.model == model)].value
            x = i + (j - 1.5) * 0.18
            ax.plot([x] * len(v), v, "o", ms=3.5, color=colors[model], mfc=st.SURFACE if model == "GRU+dropout" else colors[model],
                    mew=1.2, alpha=0.9)
    ax.set_xticks(range(len(PROBES)))
    ax.set_xticklabels(["Target\n(bal. acc.)", "Position\n(R²)", "Speed\n(R²)", "Trial phase\n(bal. acc.)"])
    ax.set_ylim(0, 1.02)
    ax.set_ylabel("Probe score on test trials")
    ax.set_title("F1: linear probes of the GRU state")
    handles = [ax.plot([], [], "o", color=colors[m], mfc=st.SURFACE if m == "GRU+dropout" else colors[m], mew=1.2)[0]
               for m in colors]
    ax.legend(handles, list(colors), loc="lower left", fontsize=7, ncol=2)
    st.panel_label(ax, "a")

    ax = axes[1]
    th = np.linspace(0, 2 * np.pi, 200)
    ax.plot(np.cos(th), np.sin(th), color=st.MUTED, lw=0.8)
    for model, c in [("untrained GRU", st.NEUTRAL), ("trained GRU", st.color("GRU"))]:
        lam = spectra.get(("all units", model, 1))
        if lam is not None:
            ax.plot(lam.real, lam.imag, "o", ms=2.5, color=c, label=model)
    ax.set_aspect("equal")
    ax.set_xlim(-1.15, 1.15)
    ax.set_ylim(-1.15, 1.15)
    ax.grid(False)
    ax.set_xlabel("Re λ")
    ax.set_ylabel("Im λ")
    ax.set_title("F2: Jacobian eigenvalues (seed 1)")
    ax.legend(loc="lower left", fontsize=7)
    st.panel_label(ax, "b")

    ax = axes[2]
    for i, (_, row) in enumerate(sae.iterrows()):
        c = st.color("Transformer") if row.model.startswith("trained") else st.NEUTRAL
        ax.bar(i, row.interpretable_features, color=c, width=0.6)
        ax.annotate(f"{row.interpretable_features}/{row.live_features}", (i, row.interpretable_features), xytext=(0, 2),
                    textcoords="offset points", ha="center", fontsize=7, color=st.INK_2)
    ax.set_xticks(range(len(sae)))
    ax.set_xticklabels([("T" if m.startswith("trained") else "U") + f"{s}" for m, s in zip(sae.model, sae.seed)], fontsize=7)
    ax.set_ylabel("Interpretable SAE features")
    ax.set_title("F3: sparse autoencoder")
    st.panel_label(ax, "c")
    st.footer(fig, "Monkey M, day 0; descriptive. (a) Each dot one seed (1-5); hollow: GRU+dropout; gray: untrained GRU driven "
                   "by the same spikes; dark: probe on the GRU's input. (b) Eigenvalues of one GRU step's Jacobian at the "
                   "fixed point nearest the test-trial state mean, under the training-mean input; circle |λ| = 1. (c) Live "
                   "features one task variable explains ≥ 50% of (test bins); T = trained transformer seed, U = untrained "
                   "reference.")
    fig.savefig(FIGURE)


def figure_v2():
    """The F figure from committed results only: F1 probes (v1 run), F2 under spec v2 (largest |λ|
    at every accepted point), F3 SAE (v1 run). Writes FIGURE."""
    import figure_style as st
    rows = pd.read_csv(PROBES_CSV)
    fp2 = pd.read_csv(FP_V2_CSV)
    sae = pd.read_csv(SAE_CSV)
    fig, axes = st.new(3, width=11, height=3.2, gridspec_kw={"width_ratios": [1.6, 1.1, 1]})
    ax = axes[0]
    colors = {"trained GRU": st.color("GRU"), "GRU+dropout": st.color("GRU"), "untrained GRU": st.NEUTRAL,
              "input (reference)": st.INK_2}
    r = rows[rows.variant == "all units"]
    for i, probe in enumerate(PROBES):
        for j, model in enumerate(colors):
            v = r[(r.probe == probe) & (r.model == model)].value
            x = i + (j - 1.5) * 0.18
            ax.plot([x] * len(v), v, "o", ms=3.5, color=colors[model],
                    mfc=st.SURFACE if model == "GRU+dropout" else colors[model], mew=1.2, alpha=0.9)
    ax.set_xticks(range(len(PROBES)))
    ax.set_xticklabels(["Target\n(bal. acc.)", "Position\n(R²)", "Speed\n(R²)", "Trial phase\n(bal. acc.)"])
    ax.set_ylim(0, 1.02)
    ax.set_ylabel("Probe score on test trials")
    ax.set_title("F1: linear probes of the GRU state")
    handles = [ax.plot([], [], "o", color=colors[m], mfc=st.SURFACE if m == "GRU+dropout" else colors[m], mew=1.2)[0]
               for m in colors]
    ax.legend(handles, list(colors), loc="lower left", fontsize=7, ncol=2)
    st.panel_label(ax, "a")

    ax = axes[1]
    a = fp2[(fp2.status == "accepted") & (fp2.variant == "all units")]
    models = ["untrained GRU", "trained GRU", "GRU+dropout"]
    rng = np.random.default_rng(0)
    for i, model in enumerate(models):
        c = colors[model]
        for s in SEEDS:
            g = a[(a.model == model) & (a.seed == s)]
            x = i + (s - 3) * 0.13
            slow = g[g.kind == "slow"]
            ax.plot(x + rng.uniform(-0.03, 0.03, len(slow)), slow.max_abs_eig, ".", ms=2.5, color=c, alpha=0.5)
            fixed = g[g.kind == "fixed"]
            ax.plot([x] * len(fixed), fixed.max_abs_eig, "D", ms=5, color=c,
                    mfc=st.SURFACE if model == "GRU+dropout" else c, mew=1.2, zorder=4)
    ax.axhline(1, color=st.MUTED, lw=0.8, ls=":")
    ax.set_xticks(range(len(models)))
    ax.set_xticklabels(["Untrained", "Trained", "GRU+dropout"])
    ax.set_ylim(0.6, 1.02)
    ax.set_ylabel("Largest |λ| of one GRU step")
    ax.set_title("F2 (v2): fixed and slow points")
    ax.legend([ax.plot([], [], "D", color=st.INK_2)[0], ax.plot([], [], ".", color=st.INK_2)[0]],
              ["fixed (q < 1e-8)", "slow (1e-8 ≤ q < 1e-4)"], loc="lower right", fontsize=7)
    st.panel_label(ax, "b")

    ax = axes[2]
    feats = pd.read_csv(SAE_CSV.with_name("interpretability_sae_features.csv"))
    order = [("trained transformer", s) for s in SEEDS] + [("untrained transformer (reference)", 1)]
    for i, (model, s) in enumerate(order):
        v = feats[(feats.model == model) & (feats.seed == s)].best_share
        c = st.color("Transformer") if model.startswith("trained") else st.NEUTRAL
        ax.plot(i + rng.uniform(-0.18, 0.18, len(v)), v, ".", ms=2.5, color=c, alpha=0.5)
        n = int((v >= INTERPRETABLE).sum())
        ax.annotate(f"{n}/{len(v)}", (i, INTERPRETABLE), xytext=(0, 4), textcoords="offset points", ha="center",
                    fontsize=7, color=st.INK_2)
    ax.axhline(INTERPRETABLE, color=st.MUTED, lw=0.8, ls=":")
    ax.set_xticks(range(len(order)))
    ax.set_xticklabels([f"T{s}" for s in SEEDS] + ["U1"], fontsize=7.5)
    ax.set_ylim(0, 0.6)
    ax.set_ylabel("Best single-variable share per feature")
    ax.set_title("F3: sparse autoencoder")
    st.panel_label(ax, "c")
    st.footer(fig, "Monkey M, day 0; descriptive. (a) Each dot one seed (1-5); hollow: GRU+dropout; gray: untrained GRU driven by "
                   "the same spikes; dark: probe on the GRU's input. Rule 13 (92 units): trained - untrained differences within "
                   "0.012 of these. (b) Spec v2: search confined to the GRU's reachable box (-1, 1)^256 at the training-mean input; "
                   "the trajectory-distance rule excluded no point (it was not binding), so only the box shaped this panel. Each "
                   "column of marks is one seed (1-5). Trained seeds 2-3 have near-fixed points (lowest q ~5e-8, just above the "
                   "1e-8 cutoff); GRU+dropout has slow points only. Rule 13: a trained-GRU fixed point in 5/5 seeds, |λ| 0.94-0.98. "
                   "(c) Each dot one live feature's largest share of activation variance explained by one task variable (test "
                   "bins); dotted: the 0.5 bar for 'interpretable'. No interpretable features at this size and sparsity (~50 of 512 "
                   "active per bin). T = trained transformer seed, U = untrained reference.")
    fig.savefig(FIGURE)


# ---------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-only", action="store_true")
    ap.add_argument("--f2-v2", action="store_true", help="F2 under spec v2 only (constrained search)")
    ap.add_argument("--figure", action="store_true", help="redraw the F figure from committed results (F2 from v2)")
    args = ap.parse_args()
    if args.figure:
        figure_v2()
        print(f"saved {FIGURE}")
        return
    from data import get_session, list_sessions
    if args.f2_v2:
        start_run([FP_V2_CSV])
        session = get_session(list_sessions().path[0])
        d = setup(session)
        states = {v: all_states(session, d, v) for v in d["keep"]}
        run_f2_v2(session, d, states).to_csv(FP_V2_CSV, index=False)
        print(f"saved {FP_V2_CSV}")
        return
    if args.train_only:
        start_run([])
        session = get_session(list_sessions().path[0])
        d = setup(session)
        print(f"dropped for rule 13: {d['drop']}; units {d['keep']['all units'].sum()} -> "
              f"{d['keep']['without duplicates (rule 13)'].sum()}")
        for label in ["GRU", "GRU+dropout"]:
            for s in SEEDS:
                t0 = time.time()
                m, trained = deep_model(label, s, d, session, "without duplicates (rule 13)", allow_train=True)
                print(f"  {label} seed {s}: {'trained' if trained else 'cached'}, val R² {m.val_r2:.3f} "
                      f"({time.time() - t0:.0f} s)", flush=True)
        return
    start_run([PROBES_CSV, FP_CSV, SAE_CSV, FIGURE, PROBES_CSV.with_name("interpretability_probes_summary.csv"),
               SAE_CSV.with_name("interpretability_sae_features.csv")])
    t_start = time.time()
    session = get_session(list_sessions().path[0])
    d = setup(session)
    lab = labels(session, d)
    counts = bootstrap.resample_counts(len(lab["trial_bins"]), bootstrap.N_RESAMPLES)
    states = {v: all_states(session, d, v) for v in d["keep"]}
    for v, st_ in states.items():
        for (model, s), (_, H, _) in st_.items():
            if model != "input (reference)":
                print(f"  states {v[:7]} {model} seed {s}: saturation {(np.abs(H) > 0.99).mean():.3f}, "
                      f"variance {H.var(0).mean():.3f}")
    rows, summary = run_f1(session, d, lab, states, counts)
    rows.to_csv(PROBES_CSV, index=False)
    summary.to_csv(PROBES_CSV.with_name("interpretability_probes_summary.csv"), index=False)
    fp_rows, spectra = run_f2(session, d, states)
    fp_rows.to_csv(FP_CSV, index=False)
    sae, feats = run_f3(session, d, lab)
    sae.to_csv(SAE_CSV, index=False)
    pd.DataFrame([{"model": m, "seed": s, **f} for (m, s), fl in feats.items() for f in fl]).to_csv(
        SAE_CSV.with_name("interpretability_sae_features.csv"), index=False)
    figure(summary, rows, spectra, sae)
    print(f"done in {(time.time() - t_start) / 60:.0f} min")


if __name__ == "__main__":
    main()
