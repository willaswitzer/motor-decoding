"""Rule 13 for Experiment E (docs/specs/experiment-e-drift-v1.md): zero-lag synchrony duplicate check
on each of monkey M's 21 center-out sessions after day 0, before any cross-day decoding (day 0's
pairs are in checks/unit_synchrony.json). Same method and thresholds as
checks/unit_synchrony.py; units = those passing the 0.5 Hz filter on the session's Experiment A
training bins (via the frozen data.py, which loads these files unchanged).

Usage:  python checks/unit_synchrony_e.py     # writes checks/unit_synchrony_e.json (~1.5 h)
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
sys.path.insert(0, str(REPO / "experiments"))
sys.path.insert(0, str(REPO))
from common import split_trials
from data import get_session, list_sessions
from decoders import active_units
from unit_synchrony import DUPLICATE_INDEX, ELEVATED_INDEX, MIN_Z, SHIFTS_S, coincidences

OUT_JSON = REPO / "checks" / "unit_synchrony_e.json"


def main():
    result = {}
    for path in list(list_sessions().path)[1:]:
        sub = path.name.split("_")[1]
        s = get_session(path)
        train = split_trials(s["trial_ids"])[0]
        keep = np.flatnonzero(active_units(s["spikes"], train, s["bin_size"], 0.5))
        with NWBHDF5IO(str(path), "r") as io:
            nwb = io.read()
            spikes = [np.sort(np.asarray(nwb.units["spike_times"][i])) for i in range(len(nwb.units))]
            electrode = [int(nwb.units["electrodes"][i].index[0]) for i in range(len(nwb.units))]
        area = np.asarray(s["unit_array"])
        flagged, counts = [], collections.Counter()
        for i, j in itertools.combinations(keep, 2):
            observed = coincidences(spikes[i], spikes[j])
            base = np.array([coincidences(spikes[i], spikes[j], sh) for sh in SHIFTS_S], dtype=float)
            excess = observed - base.mean()
            index = excess / min(len(spikes[i]), len(spikes[j]))
            z = excess / max(base.std(ddof=1), 1.0)
            flag = ("duplicate" if index >= DUPLICATE_INDEX and z >= MIN_Z else "elevated" if index >= ELEVATED_INDEX and z >= MIN_Z else "")
            counts[flag or "none"] += 1
            if flag:
                flagged.append({"units": [int(i), int(j)], "areas": [str(area[i]), str(area[j])],
                                "same_electrode": electrode[i] == electrode[j], "index": float(index), "z": float(z), "flag": flag})
        result[sub] = {"file": path.name, "n_units": int(len(keep)), "counts": dict(counts),
                       "flagged_pairs": sorted(flagged, key=lambda p: -p["index"])}
        print(f"{sub}: {len(keep)} units, {dict(counts)}")
        for p in result[sub]["flagged_pairs"]:
            print(f"    {p['flag']:9s} {p['units']} {p['areas']} same electrode {p['same_electrode']}: index {p['index']:.3f}, z {p['z']:.1f}")
    OUT_JSON.write_text(json.dumps(result, indent=2) + "\n")
    print(f"saved {OUT_JSON}")


if __name__ == "__main__":
    main()
