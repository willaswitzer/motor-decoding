"""Day-0 data for LFADS (spec docs/specs/experiment-b-dynamics-v1.md, B3). Main environment.

Segments: every rewarded trial from the first bin starting at or after target onset - 200 ms,
cut to SEG_BINS bins (94 = the shortest trial's length from that point to its end, since
lfads-torch has no padding mask; the cut is reported). Units: the 100 passing the Experiment A
training-bin filter (dataset "day0") and, for rule 13, the same without the lower-rate
member of each duplicate pair (dataset "day0dedup", 92 units). Raw 20 ms counts.
Splits: the Experiment A split (70/15/15 by trial, in time order): train / valid / test.

Writes scratch/lfads_data/<dataset>.h5 (lfads-torch keys train/valid/test _encod_data,
_recon_data) and scratch/lfads_data/day0_segments.npz (segment bin indices per split, for
the velocity readout), and prints how much of each trial's movement (> 10 cm/s) the
segments cover.

Usage:  python lfads/make_day0.py
"""
import json
import sys
from pathlib import Path

import h5py
import numpy as np

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "experiments"))
sys.path.insert(0, str(REPO))
import template_baseline as template
from common import split_trials
from data import get_session, list_sessions
from decoders import active_units

SEG_BINS = 94
OUT_DIR = REPO / "scratch" / "lfads_data"


def main():
    session = get_session(list_sessions().path[0])
    spikes, bin_size = session["spikes"], session["bin_size"]
    train, val, test = split_trials(session["trial_ids"])
    keep = np.flatnonzero(active_units(spikes, train, bin_size, 0.5))
    rates = spikes[train].mean(0) / bin_size
    pairs = [p["units"] for p in json.loads((REPO / "checks" / "unit_synchrony.json").read_text())["flagged_pairs"]
             if p["flag"] == "duplicate"]
    drop = sorted({min(p, key=lambda u: rates[u]) for p in pairs})
    table = template.trial_table(session)
    starts = session["t"] - bin_size / 2
    speed = np.linalg.norm(session["velocity"], axis=1)
    segments, coverage = {}, []
    for name, mask in [("train", train), ("valid", val), ("test", test)]:
        ids = template.trial_ids_in(session, mask)
        segs = []
        for t in ids:
            first = int(np.searchsorted(starts, session["trials"].loc[t, "target_on_time"] - 0.2, side="left"))
            seg = np.arange(first, first + SEG_BINS)
            assert seg[-1] <= table[t]["bins"][-1]
            segs.append(seg)
            moving = table[t]["bins"][speed[table[t]["bins"]] > 10]
            coverage.append(np.isin(moving, seg).mean() if len(moving) else 1.0)
        segments[name] = np.array(segs)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    np.savez(OUT_DIR / "day0_segments.npz", **segments)
    for dataset, units in [("day0", keep), ("day0dedup", np.setdiff1d(keep, drop))]:
        with h5py.File(OUT_DIR / f"{dataset}.h5", "w") as f:
            for name, segs in segments.items():
                data = spikes[segs][:, :, units].astype(np.float32)          # [trials, bins, units]
                f.create_dataset(f"{name}_encod_data", data=data)
                f.create_dataset(f"{name}_recon_data", data=data)
        print(f"{dataset}: {len(units)} units; trials {[len(s) for s in segments.values()]} (train/valid/test)")
    coverage = np.array(coverage)
    print(f"segments: {SEG_BINS} bins from target onset - 200 ms; share of each trial's > 10 cm/s bins covered: "
          f"median {np.median(coverage):.2f}, min {coverage.min():.2f}, trials fully covered {np.mean(coverage == 1):.2f}")


if __name__ == "__main__":
    main()
