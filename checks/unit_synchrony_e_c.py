"""Rule 13 for Experiment E-C (docs/specs/experiment-e-c-v1.md, frozen): zero-lag synchrony duplicate check
on each of monkey C's later center-out sessions, before any cross-day decoding. Day 0's pairs (2013-10-03)
are item 15's (checks/unit_synchrony_item15.json, "sub-C"). Same method and thresholds as
checks/unit_synchrony.py and checks/unit_synchrony_e.py; units = M1 units (the only array C's day 0
records; the 2016 PMd array is never read) passing the 0.5 Hz filter on the session's Experiment A
training bins (via the frozen data.py).

The sessions are every C CO session after day 0 that the spec includes (52; the spec excludes none). The
script asserts that count before it starts and the number of sessions written before it saves.

Usage:  python checks/unit_synchrony_e_c.py     # writes checks/unit_synchrony_e_c.json (a few hours)
"""
import collections
import itertools
import json
import shutil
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

DATA = REPO / "data" / "sub-C"
DAY0 = "ses-CO-20131003"
EXPECTED_LATER = 52
ARRAYS_READ = ["M1"]
MIN_FREE_GIB = 5.0
OUT_JSON = REPO / "checks" / "unit_synchrony_e_c.json"


def check_disk():
    free = shutil.disk_usage(REPO).free / 2 ** 30
    if free < MIN_FREE_GIB:
        raise SystemExit(f"STOP: free disk {free:.1f} GiB is below {MIN_FREE_GIB} GiB")


def main():
    table = list_sessions(data_dir=DATA)
    paths = list(table.path)
    if DAY0 not in paths[0].name:
        raise SystemExit(f"first C CO session is {paths[0].name}, not day 0 {DAY0}")
    later = paths[1:]
    if len(later) != EXPECTED_LATER:
        raise SystemExit(f"expected {EXPECTED_LATER} later sessions, found {len(later)}")
    result = {}
    for path in later:
        check_disk()
        sub = path.name.split("_")[1]
        s = get_session(path)
        train = split_trials(s["trial_ids"])[0]
        area = np.asarray(s["unit_array"])
        active = active_units(s["spikes"], train, s["bin_size"], 0.5)
        keep = []
        for unit in range(len(area)):
            if active[unit] and str(area[unit]) in ARRAYS_READ:
                keep.append(unit)
        with NWBHDF5IO(str(path), "r") as io:
            nwb = io.read()
            spikes = []
            electrode = []
            for i in range(len(nwb.units)):
                spikes.append(np.sort(np.asarray(nwb.units["spike_times"][i])))
                electrode.append(int(nwb.units["electrodes"][i].index[0]))
        flagged = []
        counts = collections.Counter()
        for i, j in itertools.combinations(keep, 2):
            observed = coincidences(spikes[i], spikes[j])
            base_list = []
            for shift in SHIFTS_S:
                base_list.append(coincidences(spikes[i], spikes[j], shift))
            base = np.array(base_list, dtype=float)
            excess = observed - base.mean()
            index = excess / min(len(spikes[i]), len(spikes[j]))
            z = excess / max(base.std(ddof=1), 1.0)
            flag = ""
            if index >= DUPLICATE_INDEX and z >= MIN_Z:
                flag = "duplicate"
            elif index >= ELEVATED_INDEX and z >= MIN_Z:
                flag = "elevated"
            if flag:
                counts[flag] += 1
                flagged.append({"units": [int(i), int(j)], "areas": [str(area[i]), str(area[j])],
                                "same_electrode": electrode[i] == electrode[j], "index": float(index),
                                "z": float(z), "flag": flag})
            else:
                counts["none"] += 1
        flagged.sort(key=lambda p: -p["index"])
        result[sub] = {"file": path.name, "arrays_read": ARRAYS_READ, "n_units": int(len(keep)),
                       "n_units_not_read": int(np.sum(~np.isin(area, ARRAYS_READ))), "counts": dict(counts),
                       "flagged_pairs": flagged}
        print(f"{sub}: {len(keep)} units, {dict(counts)}", flush=True)
    if len(result) != EXPECTED_LATER:
        raise SystemExit(f"wrote {len(result)} sessions, expected {EXPECTED_LATER}")
    OUT_JSON.write_text(json.dumps(result, indent=2) + "\n")
    print(f"saved {OUT_JSON} ({len(result)} sessions)")


if __name__ == "__main__":
    main()
