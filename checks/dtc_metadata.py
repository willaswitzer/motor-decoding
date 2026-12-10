"""D-TC metadata (Willa, 2026-12-09; before the D-TC spec is frozen): counts and table fields only.

Reads FALCON M2's HELD-IN files only (7 calibration, 7 minival; monkey N). Never opens a held-out
file or any EvalAI data. No decoding, no channel-loss computation, no kinematic values.

Steps:
  1. sha256 of the 14 held-in files against checks/falcon_m2.sha256 (the manifest's held-out lines are
     skipped, not hashed); expects 14 of 14.
  2. Per file (h5py, NWB fields): bins (eval_mask length, 20 ms), eval_mask-true bins, trials (trials
     table rows; the table has no outcome column), trial-table columns, channels (units table rows) and
     their electrode mapping, channels with at least 0.5 Hz over the file (D's MIN_RATE_HZ; a count),
     behaviour series names, and the electrodes table's group_name, location and x/y/z (as stored).

    python checks/dtc_metadata.py      -> checks/dtc_metadata.json
"""
import collections
import hashlib
import json
import sys
from pathlib import Path

import h5py
import numpy as np

REPO = Path(__file__).resolve().parent.parent
M2_ROOT = Path.home() / "falcon-challenge" / "data" / "m2"
MANIFEST = REPO / "checks" / "falcon_m2.sha256"
OUT = REPO / "checks" / "dtc_metadata.json"
HELD_IN_DIRS = ("held_in_calib", "minival")
EXPECTED_FILES = 14
BIN_S = 0.02
MIN_RATE_HZ = 0.5


def text(x):
    if isinstance(x, bytes):
        return x.decode()
    return str(x)


def held_in_manifest():
    rows = []
    for line in MANIFEST.read_text().splitlines():
        if not line.strip():
            continue
        digest, rel = line.split(None, 1)
        rel = rel.strip()
        if rel.split("/")[0] in HELD_IN_DIRS:
            rows.append((digest, rel))
    return rows


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def describe(path):
    with h5py.File(path, "r") as f:
        mask = f["acquisition/eval_mask/data"][()]
        n_bins = int(len(mask))
        duration = n_bins * BIN_S
        trials = f["intervals/trials"]
        idx = f["units/spike_times_index"][()].astype(np.int64)
        counts = np.diff(np.concatenate([[0], idx]))
        unit_electrodes = f["units/electrodes"][()].tolist()
        el = f["general/extracellular_ephys/electrodes"]
        groups = [text(g) for g in el["group_name"][()]]
        locations = [text(g) for g in el["location"][()]]
        xyz = {}
        for k in ("x", "y", "z"):
            v = el[k][()]
            xyz[k] = {"n_unique": int(len(np.unique(v[~np.isnan(v)]))), "all_nan": bool(np.all(np.isnan(v)))}
        behaviour = []
        for series in ("finger_vel", "finger_pos"):
            for name in f[f"acquisition/{series}"]:
                behaviour.append(f"{series}/{name}")
        return {
            "n_bins": n_bins, "duration_s": round(duration, 2), "n_eval_mask_true": int(mask.sum()),
            "n_trials": int(len(trials["id"])), "trial_columns": sorted(k for k in trials.keys()),
            "n_channels": int(len(counts)),
            "units_one_per_electrode": bool(len(set(unit_electrodes)) == len(unit_electrodes) == len(groups)),
            "n_channels_ge_0_5_hz": int(np.sum(counts / duration >= MIN_RATE_HZ)),
            "behaviour_series": behaviour,
            "electrode_group_names": dict(collections.Counter(groups)),
            "electrode_locations": dict(collections.Counter(locations)),
            "electrode_xyz": xyz,
            "subject_id": text(f["general/subject/subject_id"][()]),
            "session_description": text(f["session_description"][()]),
        }


def main():
    rows = held_in_manifest()
    if len(rows) != EXPECTED_FILES:
        sys.exit(f"manifest lists {len(rows)} held-in files, expected {EXPECTED_FILES}")
    files = []
    n_ok = 0
    for digest, rel in rows:
        path = M2_ROOT / rel
        ok = sha256(path) == digest
        n_ok += int(ok)
        entry = {"file": rel, "split": rel.split("/")[0], "sha256_ok": ok}
        name = Path(rel).name
        entry["date"] = name.split("_ses-")[1][:10]
        entry["run"] = name.split("_ses-")[1].split("-Run")[1].split("_")[0]
        entry.update(describe(path))
        files.append(entry)
        print(f"{rel}: sha256 {'ok' if ok else 'MISMATCH'}", flush=True)
    print(f"checked {n_ok} of {len(rows)} held-in files (expected {EXPECTED_FILES})")
    res = {"check": "D-TC metadata (FALCON M2 held-in files only; counts and fields; no decoding)",
           "expected_files": EXPECTED_FILES, "files_checked": len(rows), "sha256_ok": n_ok, "files": files}
    OUT.write_text(json.dumps(res, indent=1) + "\n")
    if n_ok != EXPECTED_FILES:
        sys.exit(1)


if __name__ == "__main__":
    main()
