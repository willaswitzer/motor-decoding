"""Experiment E-C (Experiment E's replication on monkey C): session metadata only.

Two steps, run in order from a clean tree:

  python checks/e_c_session_metadata.py download
      Lists monkey C's center-out (CO) assets in DANDI 000688 version 0.250122.1735, asserts there
      are EXPECTED_SESSIONS of them, writes their published SHA-256 to checks/e_c_sessions.sha256
      (shasum format, paths relative to data/sub-C), and downloads every file not yet on disk
      (streamed to a .part file, renamed when complete). Then verify with
          python checks/verify_checksums.py checks/e_c_sessions.sha256 data/sub-C --expected 53

  python checks/e_c_session_metadata.py metadata
      Reads each file's trial, electrode and unit tables (never spike times, never behaviour
      values) and writes checks/e_c_session_metadata.json and checks/e_c_session_metadata.md.

Per session: date; days since C's first CO session; rewarded trials (result == "R"); Experiment A's
training-block size round(0.70 n) and H5's budget n_cal = floor(0.10 n_train) (as
checks/e_calibration_budget.py); targets among rewarded trials and among the first n_cal of them;
per array (electrode group): electrodes in the table, sorted units (each unit assigned to its first
electrode, as data.py), and electrodes carrying at least one sorted unit; whether electrode labels
are unique across the file; device and electrode-group descriptions and a hash of each array's sorted electrode labels (to detect a
replaced array or relabelled electrodes); whether the trial table has go_cue_time and target_id and the behaviour
module has cursor_vel. No spike counts, no firing rates, no 0.5 Hz filter, no decoding.
"""
import hashlib
import json
import math
import re
import ssl
import sys
import urllib.parse
import urllib.request
from datetime import date
from pathlib import Path

import certifi
import numpy as np
from pynwb import NWBHDF5IO

REPO = Path(__file__).resolve().parent.parent
DATA = REPO / "data" / "sub-C"
VERSION_API = "https://api.dandiarchive.org/api/dandisets/000688/versions/0.250122.1735"
EXPECTED_SESSIONS = 53
MANIFEST = REPO / "checks" / "e_c_sessions.sha256"
OUT_JSON = REPO / "checks" / "e_c_session_metadata.json"
OUT_MD = REPO / "checks" / "e_c_session_metadata.md"
CTX = ssl.create_default_context(cafile=certifi.where())
CO_NAME = re.compile(r"^sub-C/(sub-C_ses-CO-(\d{8})_behavior\+ecephys\.nwb)$")


def get(url):
    return json.load(urllib.request.urlopen(url, context=CTX, timeout=120))


def co_assets():
    """[(file name, date string, asset record)] for monkey C's CO sessions, sorted by date."""
    query = urllib.parse.urlencode({"path": "sub-C/", "page_size": 200, "metadata": "false"})
    url = f"{VERSION_API}/assets/?{query}"
    found = []
    while url:
        page = get(url)
        for asset in page["results"]:
            match = CO_NAME.match(asset["path"])
            if match is not None:
                found.append((match.group(1), match.group(2), asset))
        url = page.get("next")
    found.sort(key=lambda item: item[1])
    if len(found) != EXPECTED_SESSIONS:
        raise SystemExit(f"expected {EXPECTED_SESSIONS} CO assets for sub-C, found {len(found)}")
    return found


def published_sha256(asset):
    record = get(f"{VERSION_API}/assets/{asset['asset_id']}/")
    digest = record.get("digest", {}).get("dandi:sha2-256")
    if digest is None:
        raise SystemExit(f"no published sha256 for {asset['path']}")
    return digest


def download_one(asset, dest):
    part = dest.with_name(dest.name + ".part")
    url = f"https://api.dandiarchive.org/api/assets/{asset['asset_id']}/download/"
    with urllib.request.urlopen(url, context=CTX, timeout=600) as response, open(part, "wb") as handle:
        while True:
            chunk = response.read(1 << 20)
            if not chunk:
                break
            handle.write(chunk)
    if part.stat().st_size != asset["size"]:
        raise SystemExit(f"{dest.name}: downloaded {part.stat().st_size} bytes, expected {asset['size']}")
    part.rename(dest)


def step_download():
    assets = co_assets()
    lines = []
    for name, _, asset in assets:
        lines.append(f"{published_sha256(asset)}  {name}")
    MANIFEST.write_text("\n".join(lines) + "\n")
    print(f"manifest: {len(lines)} published digests -> {MANIFEST.relative_to(REPO)}", flush=True)
    DATA.mkdir(parents=True, exist_ok=True)
    fetched = 0
    present = 0
    for name, _, asset in assets:
        dest = DATA / name
        if dest.exists():
            present = present + 1
            continue
        print(f"downloading {name} ({asset['size'] / 1e6:.1f} MB)", flush=True)
        download_one(asset, dest)
        fetched = fetched + 1
    print(f"downloaded {fetched}, already present {present}, total {fetched + present}", flush=True)
    if fetched + present != EXPECTED_SESSIONS:
        raise SystemExit("file count differs from the expected session count")


def first_electrodes(units):
    """Electrode-table row of each unit's first electrode (as data.py)."""
    index_column = units["electrodes"]
    raw = np.asarray(index_column.target.data[:])
    ends = np.asarray(index_column.data[:])
    starts = np.concatenate([[0], ends[:-1]])
    return raw[starts]


def session_metadata(path, day0):
    stamp = re.search(r"ses-CO-(\d{8})", path.name).group(1)
    when = date(int(stamp[:4]), int(stamp[4:6]), int(stamp[6:]))
    with NWBHDF5IO(str(path), "r") as io:
        nwb = io.read()
        trials = nwb.trials.to_dataframe()
        electrodes = nwb.electrodes.to_dataframe()
        units = nwb.units
        n_units = len(units)
        unit_rows = np.array([], dtype=int)
        if n_units > 0:
            unit_rows = first_electrodes(units)
        devices = {}
        for name, device in nwb.devices.items():
            devices[str(name)] = str(device.description)
        groups = {}
        for name, group in nwb.electrode_groups.items():
            groups[str(name)] = {"description": str(group.description), "location": str(group.location),
                                 "device": str(group.device.name)}
        has_cursor_vel = False
        if "behavior" in nwb.processing:
            module = nwb.processing["behavior"]
            if "Velocity" in module.data_interfaces:
                if "cursor_vel" in module["Velocity"].time_series:
                    has_cursor_vel = True
    arrays = []
    for group in electrodes["group_name"]:
        arrays.append(str(group).replace("electrode_group_", ""))
    labels = []
    for label in electrodes["label"]:
        labels.append(str(label))
    labels_by_array = {}
    for array, label in zip(arrays, labels):
        if array not in labels_by_array:
            labels_by_array[array] = []
        labels_by_array[array].append(label)
    label_sets = {}
    for array in sorted(labels_by_array):
        joined = "\n".join(sorted(labels_by_array[array]))
        label_sets[array] = hashlib.sha256(joined.encode()).hexdigest()[:12]
    per_array = {}
    for array in sorted(set(arrays)):
        per_array[array] = {"electrodes": 0, "units": 0, "electrodes_with_units": 0}
    for array in arrays:
        per_array[array]["electrodes"] += 1
    rows_with_units = set()
    for row in unit_rows:
        per_array[arrays[int(row)]]["units"] += 1
        rows_with_units.add(int(row))
    for row in rows_with_units:
        per_array[arrays[row]]["electrodes_with_units"] += 1
    rewarded = trials[trials["result"] == "R"]
    n_rewarded = len(rewarded)
    n_train = int(round(0.70 * n_rewarded))
    n_cal = math.floor(0.10 * n_train)
    targets_session = 0
    targets_calibration = 0
    if "target_id" in trials.columns:
        targets_session = int(rewarded["target_id"].nunique())
        targets_calibration = int(rewarded["target_id"].iloc[:n_cal].nunique())
    return {
        "session": stamp,
        "date": when.isoformat(),
        "day": (when - day0).days,
        "file": path.name,
        "trials_total": int(len(trials)),
        "rewarded_trials": n_rewarded,
        "n_train": n_train,
        "n_cal": n_cal,
        "targets_in_session": targets_session,
        "targets_in_calibration": targets_calibration,
        "units_total": int(n_units),
        "arrays": per_array,
        "electrode_labels_unique": len(set(labels)) == len(labels),
        "electrode_label_set_sha256": label_sets,
        "devices": devices,
        "electrode_groups": groups,
        "has_go_cue_time": "go_cue_time" in trials.columns,
        "has_target_id": "target_id" in trials.columns,
        "has_cursor_vel": has_cursor_vel,
    }


def table_markdown(rows):
    array_names = set()
    for row in rows:
        for array in row["arrays"]:
            array_names.add(array)
    array_names = sorted(array_names)
    header = ["date", "day", "rewarded", "n_train", "n_cal", "targets (cal/session)", "units"]
    for array in array_names:
        header.append(f"{array} electrodes")
        header.append(f"{array} units")
        header.append(f"{array} electrodes with units")
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    for row in rows:
        cells = [row["date"], str(row["day"]), str(row["rewarded_trials"]), str(row["n_train"]),
                 str(row["n_cal"]), f"{row['targets_in_calibration']}/{row['targets_in_session']}",
                 str(row["units_total"])]
        for array in array_names:
            counts = row["arrays"].get(array)
            if counts is None:
                cells.extend(["0", "0", "0"])
            else:
                cells.extend([str(counts["electrodes"]), str(counts["units"]),
                              str(counts["electrodes_with_units"])])
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def hardware_markdown(rows):
    """Each distinct set of devices and electrode groups, with the first and last session showing it."""
    seen = []
    spans = {}
    for row in rows:
        key = json.dumps({"devices": row["devices"], "electrode_groups": row["electrode_groups"],
                          "electrode_label_set_sha256": row["electrode_label_set_sha256"]}, sort_keys=True)
        if key not in spans:
            seen.append(key)
            spans[key] = [row["date"], row["date"], 0]
        spans[key][1] = row["date"]
        spans[key][2] += 1
    lines = ["", "## Devices, electrode groups and electrode-label sets (distinct sets)", ""]
    for key in seen:
        first, last, count = spans[key]
        lines.append(f"- {count} sessions, {first} to {last}: `{key}`")
    return "\n".join(lines) + "\n"


def step_metadata():
    paths = sorted(DATA.glob("sub-C_ses-CO-*_behavior+ecephys.nwb"))
    if len(paths) != EXPECTED_SESSIONS:
        raise SystemExit(f"expected {EXPECTED_SESSIONS} CO files in {DATA}, found {len(paths)}")
    first = re.search(r"ses-CO-(\d{8})", paths[0].name).group(1)
    day0 = date(int(first[:4]), int(first[4:6]), int(first[6:]))
    rows = []
    for path in paths:
        row = session_metadata(path, day0)
        rows.append(row)
        print(f"{row['session']}: read", flush=True)
    if len(rows) != EXPECTED_SESSIONS:
        raise SystemExit("row count differs from the expected session count")
    record = {"dandiset": "000688", "version": "0.250122.1735", "subject": "sub-C", "task": "CO",
              "first_session": day0.isoformat(), "n_sessions": len(rows), "sessions": rows}
    OUT_JSON.write_text(json.dumps(record, indent=1) + "\n")
    OUT_MD.write_text("# Monkey C center-out sessions (DANDI 000688 0.250122.1735): metadata only\n\n"
                      "Generated by `checks/e_c_session_metadata.py metadata`. Day = days since "
                      f"{day0.isoformat()}. Units are all sorted units in the file (no rate filter), "
                      "each on its first electrode. n_train = round(0.70 x rewarded); n_cal = "
                      "floor(0.10 x n_train).\n\n" + table_markdown(rows) + hardware_markdown(rows))
    print(f"wrote {len(rows)} sessions -> {OUT_JSON.relative_to(REPO)}, {OUT_MD.relative_to(REPO)}", flush=True)


def main():
    if len(sys.argv) != 2:
        raise SystemExit("usage: e_c_session_metadata.py download|metadata")
    if sys.argv[1] == "download":
        step_download()
    elif sys.argv[1] == "metadata":
        step_metadata()
    else:
        raise SystemExit("usage: e_c_session_metadata.py download|metadata")


if __name__ == "__main__":
    main()
