"""Rule 13 for Experiment C (Area2_Bump, DANDI 000127): zero-lag synchrony between all 65
units to flag duplicates, run before any Experiment C analysis. Same method and thresholds
as checks/unit_synchrony.py (fixed there before its first run): spike pairs within
+/-1 ms vs the same count at 20 shifted lags (+/-10..100 ms); index = excess / smaller
train's spike count; "duplicate" if index >= 0.2 and z >= 10, "elevated" if index >= 0.05
and z >= 10. All units (no rate filter: duplicates are a property of the recording).
Spike times here are on a 1 ms grid, so the +/-1 ms window spans 3 grid points.

Usage:  python checks/unit_synchrony_area2.py     # writes checks/unit_synchrony_area2.json
"""
import collections
import itertools
import json
import sys
from pathlib import Path

import numpy as np
from pynwb import NWBHDF5IO

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "checks"))
sys.path.insert(0, str(REPO))
import area2_data
from unit_synchrony import DUPLICATE_INDEX, ELEVATED_INDEX, MIN_Z, SHIFTS_S, coincidences

OUT_JSON = REPO / "checks" / "unit_synchrony_area2.json"


def main():
    with NWBHDF5IO(str(area2_data.FILE), "r") as io:
        nwb = io.read()
        spikes = [np.sort(np.asarray(nwb.units["spike_times"][i])) for i in range(len(nwb.units))]
        electrode = [int(nwb.units["electrodes"][i].index[0]) for i in range(len(nwb.units))]
        heldout = np.asarray(nwb.units["heldout"][:], dtype=bool)
        columns = list(nwb.units.colnames)
    pairs = []
    for i, j in itertools.combinations(range(len(spikes)), 2):
        observed = coincidences(spikes[i], spikes[j])
        base = np.array([coincidences(spikes[i], spikes[j], s) for s in SHIFTS_S], dtype=float)
        excess = observed - base.mean()
        index = excess / min(len(spikes[i]), len(spikes[j]))
        z = excess / max(base.std(ddof=1), 1.0)
        flag = ("duplicate" if index >= DUPLICATE_INDEX and z >= MIN_Z
                else "elevated" if index >= ELEVATED_INDEX and z >= MIN_Z else "")
        pairs.append({"units": [i, j], "electrodes": [electrode[i], electrode[j]], "same_electrode": electrode[i] == electrode[j],
                      "heldout": [bool(heldout[i]), bool(heldout[j])], "observed": observed, "baseline_mean": float(base.mean()),
                      "index": float(index), "z": float(z), "flag": flag})
    counts = collections.Counter((p["same_electrode"], p["flag"] or "none") for p in pairs)
    flagged = sorted([p for p in pairs if p["flag"]], key=lambda p: -p["index"])
    result = {"units_table_columns": columns, "sorting_quality_fields": [c for c in columns if c not in ("spike_times", "electrodes", "heldout", "obs_intervals")],
              "n_units": len(spikes), "n_pairs": len(pairs),
              "counts_by_electrode_flag": {f"same electrode {s} | {f}": n for (s, f), n in sorted(counts.items())},
              "flagged_pairs": flagged, "max_index_cross_electrode": max(p["index"] for p in pairs if not p["same_electrode"])}
    OUT_JSON.write_text(json.dumps(result, indent=2) + "\n")
    print(f"units table columns {columns}; sorting-quality fields: {result['sorting_quality_fields'] or 'none'}")
    for k, v in result["counts_by_electrode_flag"].items():
        print(f"  {k}: {v}")
    for p in flagged:
        print(f"  {p['flag']:9s} units {p['units']} electrodes {p['electrodes']} same {p['same_electrode']}: index {p['index']:.3f}, z {p['z']:.1f}")
    print(f"max cross-electrode index {result['max_index_cross_electrode']:.3f}; saved {OUT_JSON}")


if __name__ == "__main__":
    main()
