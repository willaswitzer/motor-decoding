"""Unit quality (backlog, Willa 2026-11-09; bears on H3): sorting-quality fields and
zero-lag synchrony between units, to flag duplicates (one neuron sorted on two
electrodes, e.g. by cross-talk). Read-only; day 0.

Sorting-quality fields: the NWB units table is read and its columns listed (day 0 has
spike_times, electrodes and waveforms only: no isolation, SNR or quality label).

Synchrony, for every pair of the 100 units passing the Experiment A 0.5 Hz training-bin
filter (spike times from the NWB file, full session):
  - observed = number of spike pairs (one from each unit) within +/- WINDOW_S (1 ms);
  - baseline = the same count with the second train shifted by each of SHIFTS_S (+/-10,
    20, ..., 100 ms): mean and SD over the 20 shifts (keeps each train's rate and slow
    co-modulation, removes exact-time coincidence);
  - excess = observed - baseline mean; index = excess / min(n_i, n_j) (the share of the
    smaller train's spikes that are excess coincidences); z = excess / baseline SD.
Flags, FIXED BEFORE RUNNING: "duplicate" if index >= DUPLICATE_INDEX (0.2) and
z >= MIN_Z (10); "elevated" if index >= ELEVATED_INDEX (0.05) and z >= MIN_Z.
Pairs are counted by area (M1-M1, PMd-PMd, M1-PMd) and by whether the two units share an
electrode (same-electrode units are separated by the sorter on one channel, so they
cannot be cross-talk duplicates and are reported apart).

Usage:  python checks/unit_synchrony.py     # writes checks/unit_synchrony.json
"""
import collections
import itertools
import json
import sys
from pathlib import Path

import numpy as np
from pynwb import NWBHDF5IO

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "experiments"))
sys.path.insert(0, str(REPO))
from common import split_trials
from data import get_session, list_sessions
from decoders import active_units

WINDOW_S = 0.001
SHIFTS_S = [s * k / 1000 for k in range(10, 101, 10) for s in (-1, 1)]
DUPLICATE_INDEX = 0.2
ELEVATED_INDEX = 0.05
MIN_Z = 10.0
MIN_RATE_HZ = 0.5
OUT_JSON = REPO / "checks" / "unit_synchrony.json"


def coincidences(a, b, shift=0.0):
    """Number of (spike in a, spike in b) pairs with |t_a - (t_b + shift)| <= WINDOW_S;
    a and b sorted."""
    b = b + shift
    return int((np.searchsorted(b, a + WINDOW_S, side="right") - np.searchsorted(b, a - WINDOW_S, side="left")).sum())


def main():
    path = list_sessions().path[0]
    session = get_session(path)
    train = split_trials(session["trial_ids"])[0]
    keep = np.flatnonzero(active_units(session["spikes"], train, session["bin_size"], MIN_RATE_HZ))
    with NWBHDF5IO(str(path), "r") as io:
        nwb = io.read()
        columns = list(nwb.units.colnames)
        spikes = [np.sort(np.asarray(nwb.units["spike_times"][i])) for i in range(len(nwb.units))]
        electrode = [int(nwb.units["electrodes"][i].index[0]) for i in range(len(nwb.units))]
    area = np.asarray(session["unit_array"])
    pairs = []
    for i, j in itertools.combinations(keep, 2):
        observed = coincidences(spikes[i], spikes[j])
        base = np.array([coincidences(spikes[i], spikes[j], s) for s in SHIFTS_S], dtype=float)
        excess = observed - base.mean()
        index = excess / min(len(spikes[i]), len(spikes[j]))
        z = excess / max(base.std(ddof=1), 1.0)
        flag = ("duplicate" if index >= DUPLICATE_INDEX and z >= MIN_Z
                else "elevated" if index >= ELEVATED_INDEX and z >= MIN_Z else "")
        pairs.append({"units": [int(i), int(j)], "labels": [str(session["unit_label"][i]), str(session["unit_label"][j])],
                      "areas": f"{area[i]}-{area[j]}" if area[i] <= area[j] else f"{area[j]}-{area[i]}",
                      "same_electrode": electrode[i] == electrode[j], "observed": observed,
                      "baseline_mean": float(base.mean()), "excess": float(excess), "index": float(index),
                      "z": float(z), "flag": flag})
    counts = collections.Counter((p["areas"], p["same_electrode"], p["flag"] or "none") for p in pairs)
    flagged = sorted([p for p in pairs if p["flag"]], key=lambda p: -p["index"])
    result = {"session": session["session"], "units_table_columns": columns,
              "sorting_quality_fields": [c for c in columns if c not in ("spike_times", "electrodes", "waveforms")],
              "n_units_filtered": int(len(keep)), "n_pairs": len(pairs),
              "thresholds": {"window_s": WINDOW_S, "shifts_s": SHIFTS_S, "duplicate_index": DUPLICATE_INDEX,
                             "elevated_index": ELEVATED_INDEX, "min_z": MIN_Z},
              "counts_by_area_electrode_flag": {f"{a} | same electrode {s} | {f}": n for (a, s, f), n in sorted(counts.items())},
              "flagged_pairs": flagged,
              "max_index_cross_electrode": max(p["index"] for p in pairs if not p["same_electrode"])}
    OUT_JSON.write_text(json.dumps(result, indent=2) + "\n")
    print(f"units table columns: {columns}; sorting-quality fields: {result['sorting_quality_fields'] or 'none'}")
    print(f"{len(pairs)} pairs of {len(keep)} filtered units")
    for k, v in result["counts_by_area_electrode_flag"].items():
        print(f"  {k}: {v}")
    for p in flagged:
        print(f"  {p['flag']:9s} {p['labels']} {p['areas']} same electrode {p['same_electrode']}: index {p['index']:.3f}, z {p['z']:.1f}")
    print(f"max cross-electrode index {result['max_index_cross_electrode']:.3f}; saved {OUT_JSON}")


if __name__ == "__main__":
    main()
