"""Experiment B, B1 (PCA variance) and B2 (jPCA against TME surrogates). Spec (frozen
2026-11-09): docs/specs/experiment-b-dynamics-v1.md. Descriptive, no verdicts.

Day 0, bin-end labels, the 100 units passing the Experiment A training-bin filter,
Experiment A TRAINING trials only. Rates: causal 50 ms half-Gaussian smoothing of the
spike counts (Hz). Each trial is aligned to its movement onset (template_baseline.
movement_onset_bin, the oracle template's definition: first bin at or after the go bin
above 15% of the trial's peak speed after the go cue); trials whose window falls outside
the trial are dropped and counted. Condition averages over the 8 targets give D [T, N, C].
  B1: window offsets -25..+24 bins (-500 to +500 ms) around the onset bin; soft-normalized
      (range + 5 Hz, our constant) and cross-condition mean subtracted; cumulative PCA
      variance; dimensions for 50 / 80 / 90%.
  B2: window offsets -2..+7 bins (10 bins of 20 ms: -40 to +160 ms from the onset bin's
      start, the nearest 20 ms grid to the spec's -50 to +150 ms); same preprocessing;
      top 6 PCs; jPCA (R² of M and M_skew, rotational share, frequency of the top plane);
      100 TME surrogates of the preprocessed tensor, each through the identical pipeline;
      real values reported as upper-tail percentiles of the surrogate distribution.
      Validity gate (added 2026-11-09 after the first run, whose TME fit diverged or
      mismatched on rank-deficient tensors and was discarded): for each unit set, the mean
      mode second moments of N_CHECK further surrogates must match the data's within
      MAX_MOMENT_ERROR; a set that fails gets no null comparison (reported as failed).
Unit sets: all, M1, PMd; rule 13 (manifest): each also without the duplicate PMd units
(lower-rate member of each pair in checks/unit_synchrony.json).

Outputs: results/experiment_b_dynamics.csv, results/experiment_b_jpca_trajectories.csv
(the jPC-plane projection per condition and time, all units), figures/experiment_b_jpca.png.

Usage:  python experiments/experiment_b_dynamics.py
"""
import csv
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import dynamics
import template_baseline as template
from common import FIGURES, ROOT, split_trials, start_run
from data import get_session, list_sessions
from decoders import active_units, causal_gaussian_smooth

OUT_CSV = ROOT / "results" / "experiment_b_dynamics.csv"
TRAJ_CSV = ROOT / "results" / "experiment_b_jpca_trajectories.csv"
FIGURE = FIGURES / "experiment_b_jpca.png"
B1_OFFSETS = np.arange(-25, 25)
B2_OFFSETS = np.arange(-2, 8)
N_SURROGATES = 100
N_CHECK = 500
MAX_MOMENT_ERROR = 0.05
SURROGATE_SEED = 0
SMOOTH_SD_BINS = 2.5
MIN_RATE_HZ = 0.5
SYNCHRONY_JSON = ROOT / "checks" / "unit_synchrony.json"


def condition_average(rates, table, trial_ids, onsets, offsets, units):
    """D [T, N, C] mean over each target's trials of rates at onset + offsets; trials whose
    window leaves the trial are skipped. Returns (D, trials used per target)."""
    n_targets = 8
    sums = np.zeros((len(offsets), len(units), n_targets))
    counts = np.zeros(n_targets, int)
    for t in trial_ids:
        bins = onsets[t] + offsets
        if bins[0] < table[t]["bins"][0] or bins[-1] > table[t]["bins"][-1]:
            continue
        sums[:, :, table[t]["target"]] += rates[np.ix_(bins, units)]
        counts[table[t]["target"]] += 1
    return sums / counts[None, None, :], counts


def run(session):
    spikes, bin_size = session["spikes"], session["bin_size"]
    train = split_trials(session["trial_ids"])[0]
    keep = np.flatnonzero(active_units(spikes, train, bin_size, MIN_RATE_HZ))
    rates = causal_gaussian_smooth(spikes, SMOOTH_SD_BINS) / bin_size
    table = template.trial_table(session)
    train_ids = template.trial_ids_in(session, train)
    onsets, missing = {}, 0
    for t in train_ids:
        onset, found = template.movement_onset_bin(session["velocity"], table[t])
        if found:
            onsets[t] = onset
        else:
            missing += 1
    ids = sorted(onsets)
    area = np.asarray(session["unit_array"])
    unit_rates = spikes[train].mean(0) / bin_size
    duplicate_pairs = [p["units"] for p in json.loads(SYNCHRONY_JSON.read_text())["flagged_pairs"] if p["flag"] == "duplicate"]
    drop = sorted({min(p, key=lambda u: unit_rates[u]) for p in duplicate_pairs})
    sets = {"all": keep, "M1": keep[area[keep] == "M1"], "PMd": keep[area[keep] == "PMd"]}
    sets.update({f"{name} without duplicates": np.setdiff1d(units, drop) for name, units in list(sets.items())
                 if np.intersect1d(units, drop).size})
    rows = []
    rng = np.random.default_rng(SURROGATE_SEED)
    trajectories = None
    for name, units in sets.items():
        D1, counts1 = condition_average(rates, table, ids, onsets, B1_OFFSETS, units)
        curve = dynamics.pca_variance(dynamics.soft_normalize(D1))
        dims = {p: int(np.searchsorted(curve, p) + 1) for p in (0.5, 0.8, 0.9)}
        rows.append({"analysis": "B1", "unit_set": name, "n_units": len(units), "quantity": "PCs for 50/80/90% variance",
                     "value": f"{dims[0.5]}/{dims[0.8]}/{dims[0.9]}",
                     "detail": "cumulative " + " ".join(f"{v:.3f}" for v in curve[:10]) + f"; trials per target {counts1.tolist()}"})
        D2, counts2 = condition_average(rates, table, ids, onsets, B2_OFFSETS, units)
        Z = dynamics.soft_normalize(D2)
        real = dynamics.jpca(dynamics.top_pcs(Z), bin_size)
        model = dynamics.tme_fit(Z)
        targets = dynamics.mode_moments(Z)
        sums = [np.zeros_like(t) for t in targets]
        for _ in range(N_CHECK):
            for k, m in enumerate(dynamics.mode_moments(dynamics.tme_sample(model, rng))):
                sums[k] += m
        errors = [float(np.linalg.norm(a / N_CHECK - t) / np.linalg.norm(t)) for a, t in zip(sums, targets)]
        valid = max(errors) < MAX_MOMENT_ERROR
        rows.append({"analysis": "B2", "unit_set": name, "n_units": len(units), "quantity": "TME moment-match error (T/N/C)",
                     "value": "pass" if valid else "FAIL", "detail": " / ".join(f"{e:.4f}" for e in errors)})
        surrogate = [dynamics.jpca(dynamics.top_pcs(dynamics.tme_sample(model, rng)), bin_size) for _ in range(N_SURROGATES)]
        for key in ["rotational_share", "r2_full", "r2_skew"]:
            values = np.array([s[key] for s in surrogate])
            detail = (f"TME surrogates (n={N_SURROGATES}): median {np.median(values):.4f}, 95th pct "
                      f"{np.percentile(values, 95):.4f}; real exceeds {np.mean(values < real[key]) * 100:.1f}% of surrogates"
                      if valid else "no null: the TME fit failed its moment-match check")
            rows.append({"analysis": "B2", "unit_set": name, "n_units": len(units), "quantity": key, "value": f"{real[key]:.4f}",
                         "detail": detail})
        rows.append({"analysis": "B2", "unit_set": name, "n_units": len(units), "quantity": "frequency_hz",
                     "value": f"{real['frequency_hz']:.3f}", "detail": f"top jPC plane; trials per target {counts2.tolist()}"})
        if name == "all":
            X = dynamics.top_pcs(Z)
            trajectories = X @ real["plane"]                     # [C, T, 2]
        print(f"  {name}: done")

    with open(OUT_CSV, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    with open(TRAJ_CSV, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["target", "offset_bin", "jpc1", "jpc2"])
        for c in range(trajectories.shape[0]):
            for k, offset in enumerate(B2_OFFSETS):
                writer.writerow([c, int(offset), f"{trajectories[c, k, 0]:.5f}", f"{trajectories[c, k, 1]:.5f}"])
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(4.5, 4.5))
    colors = plt.cm.hsv(np.linspace(0, 1, 9))[:8]
    for c in range(trajectories.shape[0]):
        ax.plot(trajectories[c, :, 0], trajectories[c, :, 1], color=colors[c], lw=1.5)
        ax.plot(trajectories[c, 0, 0], trajectories[c, 0, 1], "o", color=colors[c], ms=3)
    ax.set_xlabel("jPC1"); ax.set_ylabel("jPC2")
    ax.set_title("jPCA, all units, -40 to +160 ms from onset\n(day 0, training trials; colour = target)", fontsize=8)
    ax.set_aspect("equal")
    FIGURE.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURE, dpi=150, bbox_inches="tight")
    print(f"DESCRIPTIVE (no verdicts). {len(ids)} training trials aligned ({missing} without an onset)")
    for row in rows:
        print(f"  {row['analysis']} {row['unit_set']:24s} {row['quantity']:28s} {row['value']:>10s}  {row['detail'][:120]}")
    print(f"saved {OUT_CSV}, {TRAJ_CSV}, {FIGURE}")


if __name__ == "__main__":
    start_run([str(OUT_CSV.relative_to(ROOT)), str(TRAJ_CSV.relative_to(ROOT)), str(FIGURE.relative_to(ROOT))])
    run(get_session(list_sessions().path[0]))
