"""Diagnostic only (2026-11-09; changes no criterion): held-out Poisson log-likelihood per bin
of the day-0 validation trials under several rate estimates, to show how the B3 check's
baseline choice matters. The spec's check compared LFADS with a centred Gaussian smoothing
that INCLUDES the scored bin's own count (that is how decode_day0.py implemented "a
smoothed-rate baseline"); the other rows remove that self-inclusion.
  - LFADS rates (each seed);
  - centred Gaussian smoothing, SD 2.5 bins, including the bin's own count (as used);
  - the same with the scored bin's own count left out (renormalized kernel);
  - per-unit, per-time-bin, per-target mean of the TRAINING trials (a PSTH: fully held out),
    unsmoothed (as first run) and SMOOTHED in time with the same centred Gaussian (SD 2.5
    bins) as the smoothing baselines: the standard PSTH estimate. The unsmoothed PSTH is
    mostly noise at 13-19 trials per target (53% of its cells are exactly zero; 19% of
    validation spikes fall in them), which is why it scored below a constant rate (debugged
    2026-11-09: alignment checked, segments start within one bin of target onset - 200 ms);
  - per-unit mean rate of the training trials (constant).

Usage:  python lfads/likelihood_baselines.py     # writes checks/lfads_likelihood_baselines.json
"""
import json
import sys
from pathlib import Path

import h5py
import numpy as np
from scipy.ndimage import convolve1d
from scipy.special import gammaln

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "experiments"))
sys.path.insert(0, str(REPO))
import template_baseline as template
from common import split_trials
from data import get_session, list_sessions

DATA, RUNS = REPO / "scratch" / "lfads_data", REPO / "scratch" / "lfads_runs"


def ll(counts, rates):
    rates = np.maximum(rates, 1e-6)
    return float((counts * np.log(rates) - rates - gammaln(counts + 1)).mean())


def kernel(sd=2.5, half=10, drop_centre=False):
    x = np.arange(-half, half + 1)
    k = np.exp(-0.5 * (x / sd) ** 2)
    if drop_centre:
        k[half] = 0.0
    return k / k.sum()


def main():
    session = get_session(list_sessions().path[0])
    train, val, _ = split_trials(session["trial_ids"])
    table = template.trial_table(session)
    targets = {s: [table[t]["target"] for t in template.trial_ids_in(session, m)] for s, m in [("train", train), ("valid", val)]}
    out = {}
    for dataset in ["day0", "day0dedup"]:
        with h5py.File(DATA / f"{dataset}.h5", "r") as f:
            tr, va = f["train_recon_data"][()], f["valid_recon_data"][()]
        psth = np.stack([tr[np.array(targets["train"]) == c].mean(0) for c in range(8)])     # [8, T, N]
        rows = {
            "centred smoothing incl. own bin (the check as run)": ll(va, convolve1d(va, kernel(), axis=1, mode="nearest")),
            "centred smoothing, own bin left out": ll(va, convolve1d(va, kernel(drop_centre=True), axis=1, mode="nearest")),
            "training PSTH per target, unsmoothed (as first run)": ll(va, psth[np.array(targets["valid"])]),
            "training PSTH per target, smoothed SD 2.5 bins (held out)": ll(va, convolve1d(psth, kernel(), axis=1, mode="nearest")[np.array(targets["valid"])]),
            "training mean rate per unit (constant)": ll(va, np.broadcast_to(tr.mean((0, 1)), va.shape)),
        }
        for seed in range(6):
            path = RUNS / f"{dataset}_seed{seed}" / f"lfads_output_{dataset}.h5"
            if path.exists():
                with h5py.File(path, "r") as f:
                    rows[f"LFADS seed {seed}"] = ll(va, f["valid_output_params"][()])
        out[dataset] = rows
        print(dataset)
        for k, v in rows.items():
            print(f"  {v:+.4f}  {k}")
    (REPO / "checks" / "lfads_likelihood_baselines.json").write_text(json.dumps(out, indent=2) + "\n")


if __name__ == "__main__":
    main()
