"""Rule 13 for FALCON M2 (spec docs/specs/falcon-m2-v1.md, "Rule 13"): zero-lag synchrony between the 96
threshold-crossing channels of the 7 held-in calibration files, by checks/unit_synchrony.py's method and its
thresholds, fixed there before any run (1 ms window; baseline from 20 shifts of +/-10..100 ms; "duplicate" if
index >= 0.2 and z >= 10, "elevated" if index >= 0.05 and z >= 10). Read before any FALCON training.

  - Per file: channels with at least 0.5 Hz in that file (spike times from the NWB units table; duration from
    the file's binned length at 20 ms) are paired; each pair is flagged in that file.
  - Pairs flagged "duplicate" in any file (the conservative union) form clusters; in each cluster the channel
    with the highest rate over all 7 files is kept and the others are dropped (item 15's rule).

Usage:  python checks/unit_synchrony_falcon_m2.py [--out PATH]     # default checks/unit_synchrony_falcon_m2.json
"""
import argparse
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
import falcon_m2_lib as lib                                        # noqa: E402
from unit_synchrony import (DUPLICATE_INDEX, ELEVATED_INDEX, MIN_RATE_HZ, MIN_Z, SHIFTS_S,  # noqa: E402
                            WINDOW_S, coincidences)

OUT_JSON = REPO / "checks" / "unit_synchrony_falcon_m2.json"
BIN_S = 0.02


def spike_trains(path):
    with NWBHDF5IO(str(path), "r", load_namespaces=True) as io:
        nwb = io.read()
        trains = []
        for i in range(len(nwb.units)):
            trains.append(np.sort(np.asarray(nwb.units["spike_times"][i], dtype=np.float64)))
    return trains


def pair_flag(index, z):
    if index >= DUPLICATE_INDEX and z >= MIN_Z:
        return "duplicate"
    if index >= ELEVATED_INDEX and z >= MIN_Z:
        return "elevated"
    return ""


def clusters_drop(pairs, rates):
    graph = collections.defaultdict(set)
    for a, b in pairs:
        graph[a].add(b)
        graph[b].add(a)
    seen, drop, clusters = set(), [], []
    for start in sorted(graph):
        if start in seen:
            continue
        cluster, queue = [], [start]
        seen.add(start)
        while queue:
            u = queue.pop()
            cluster.append(u)
            for v in sorted(graph[u] - seen):
                seen.add(v)
                queue.append(v)
        top = cluster[0]
        for u in cluster:
            if rates[u] > rates[top]:
                top = u
        for u in cluster:
            if u != top:
                drop.append(int(u))
        members = []
        for u in cluster:
            members.append(int(u))
        clusters.append({"channels": sorted(members), "kept": int(top)})
    return sorted(drop), clusters


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default=str(OUT_JSON))
    out_json = Path(parser.parse_args().out)
    paths = lib.list_files("held_in_calib")
    totals = np.zeros(96)
    duration_total = 0.0
    per_file = []
    duplicate_pairs = set()
    n_pairs_checked = 0
    for path in paths:
        record = lib.load_file(path)
        duration = len(record["y"]) * BIN_S
        trains = spike_trains(path)
        if len(trains) != 96:
            raise RuntimeError(f"{path.name}: {len(trains)} channels, expected 96")
        rates = np.zeros(96)
        for ch in range(96):
            rates[ch] = len(trains[ch]) / duration
            totals[ch] = totals[ch] + len(trains[ch])
        duration_total = duration_total + duration
        active = []
        for ch in range(96):
            if rates[ch] >= MIN_RATE_HZ:
                active.append(ch)
        flagged = []
        counts = collections.Counter()
        for i, j in itertools.combinations(active, 2):
            observed = coincidences(trains[i], trains[j])
            base = []
            for s in SHIFTS_S:
                base.append(coincidences(trains[i], trains[j], s))
            base = np.asarray(base, dtype=float)
            excess = observed - base.mean()
            index = excess / min(len(trains[i]), len(trains[j]))
            z = excess / max(base.std(ddof=1), 1.0)
            flag = pair_flag(index, z)
            counts[flag or "none"] += 1
            n_pairs_checked = n_pairs_checked + 1
            if flag:
                flagged.append({"channels": [int(i), int(j)], "index": float(index), "z": float(z), "flag": flag})
            if flag == "duplicate":
                duplicate_pairs.add((int(i), int(j)))
        per_file.append({"tag": record["tag"], "n_active": len(active), "n_pairs": len(active) * (len(active) - 1) // 2,
                         "counts": dict(counts), "flagged": flagged})
        print(f"PROGRESS {record['tag']}: {len(active)} active channels checked")
    expected_pairs = 0
    for entry in per_file:
        expected_pairs = expected_pairs + entry["n_pairs"]
    if n_pairs_checked != expected_pairs or n_pairs_checked == 0:
        raise RuntimeError(f"checked {n_pairs_checked} pairs, expected {expected_pairs}")
    overall_rates = totals / duration_total
    drop, clusters = clusters_drop(sorted(duplicate_pairs), overall_rates)
    pair_list = []
    for pair in sorted(duplicate_pairs):
        pair_list.append(list(pair))
    result = {"files": len(per_file), "pairs_checked": n_pairs_checked,
              "thresholds": {"window_s": WINDOW_S, "shifts_s": SHIFTS_S, "duplicate_index": DUPLICATE_INDEX,
                             "elevated_index": ELEVATED_INDEX, "min_z": MIN_Z, "min_rate_hz": MIN_RATE_HZ},
              "rule": "union over files of pairs flagged duplicate; per cluster keep the highest overall rate",
              "duplicate_pairs": pair_list, "clusters": clusters,
              "dropped_channels": drop, "per_file": per_file}
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(result, indent=2) + "\n")
    print(f"{len(per_file)} files, {n_pairs_checked} pairs checked; {len(duplicate_pairs)} duplicate pairs; "
          f"{len(drop)} channels dropped; saved {out_json}")


if __name__ == "__main__":
    main()
