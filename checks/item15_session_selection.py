"""Item 15, step 1: choose one session per monkey (C, J, T) by the rule fixed 2026-11-09 BEFORE
any metadata was read, verify each downloaded file against DANDI 000688 version 0.250122.1735's
published SHA-256, and record metadata only (no neural analysis).

Session rule (Willa): per monkey, the earliest CO session with >= MIN_TRIALS rewarded trials
AND >= MIN_UNITS units after the 0.5 Hz filter; if it fails, the next CO session, and so on;
skipped sessions are recorded with the reason. Sessions are downloaded one at a time, only when
the rule reaches them. Criteria are computed from the raw NWB (independent of any loader):
  - rewarded trials: trials with result "R";
  - units after the filter: units whose spike rate over the trial intervals of the first 70%
    of rewarded trials (Experiment A's training split, by time) is >= 0.5 Hz.
Metadata recorded for each chosen session: arrays and banks with unit counts, behaviour series
(names, descriptions: cursor or hand?), trial columns, spike-time grid; and whether the frozen
data.py loads the file unchanged (schema check).

Usage:  python checks/item15_session_selection.py     # writes checks/item15_session_selection.json
"""
import collections
import hashlib
import json
import ssl
import sys
import urllib.request
from pathlib import Path

import certifi
import numpy as np
from pynwb import NWBHDF5IO

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

API = "https://api.dandiarchive.org/api/dandisets/000688/versions/0.250122.1735"
SUBJECTS = ["sub-C", "sub-J", "sub-T"]
MIN_TRIALS, MIN_UNITS, MIN_RATE_HZ = 150, 50, 0.5
OUT_JSON = REPO / "checks" / "item15_session_selection.json"
CTX = ssl.create_default_context(cafile=certifi.where())


def get(url):
    return json.load(urllib.request.urlopen(url, context=CTX, timeout=60))


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def download(asset, dest):
    dest.parent.mkdir(parents=True, exist_ok=True)
    if not dest.exists():
        with urllib.request.urlopen(f"https://api.dandiarchive.org/api/assets/{asset['asset_id']}/download/",
                                    context=CTX, timeout=600) as r, open(dest, "wb") as f:
            while chunk := r.read(1 << 20):
                f.write(chunk)
    published = get(f"{API}/assets/{asset['asset_id']}/").get("digest", {}).get("dandi:sha2-256")
    local = sha256(dest)
    return local, published


def criteria_and_metadata(path):
    with NWBHDF5IO(str(path), "r") as io:
        nwb = io.read()
        trials = nwb.trials.to_dataframe()
        units = nwb.units
        spikes = [np.asarray(units["spike_times"][i]) for i in range(len(units))]
        electrodes = nwb.electrodes.to_dataframe()
        first = [int(units["electrodes"][i].index[0]) for i in range(len(units))]
        groups = [str(electrodes.loc[e, "group_name"]) for e in first]
        banks = [str(electrodes.loc[e, "bank"]) if "bank" in electrodes.columns else "?" for e in first]
        behaviour = {}
        for mname, module in nwb.processing.items():
            for iname, iface in module.data_interfaces.items():
                series = getattr(iface, "spatial_series", None) or getattr(iface, "time_series", None) or {}
                for sname, s in series.items():
                    behaviour[f"{mname}/{iname}/{sname}"] = s.description
        trial_columns = list(nwb.trials.colnames)
    rewarded = trials[trials.result == "R"].sort_values("start_time")
    train = rewarded.iloc[: int(round(0.7 * len(rewarded)))]
    duration = float((train.stop_time - train.start_time).sum())
    rates = []
    for st in spikes:
        n = sum(int(((st >= a) & (st < b)).sum()) for a, b in zip(train.start_time, train.stop_time))
        rates.append(n / duration if duration > 0 else 0.0)
    rates = np.array(rates)
    kept = rates >= MIN_RATE_HZ
    all_spikes = np.unique(np.concatenate(spikes)) if spikes else np.array([])
    diffs = np.diff(all_spikes)
    return {
        "rewarded_trials": int(len(rewarded)), "units_total": int(len(spikes)), "units_after_filter": int(kept.sum()),
        "units_by_array_after_filter": dict(collections.Counter(g for g, k in zip(groups, kept) if k)),
        "units_by_array_bank_after_filter": dict(collections.Counter(f"{g} {b}" for g, b, k in zip(groups, banks, kept) if k)),
        "behaviour_series": behaviour, "trial_columns": trial_columns,
        "has_delay_and_go_cue": "go_cue_time" in trial_columns and "target_on_time" in trial_columns,
        "spike_time_grid_s": float(diffs[diffs > 0].min()) if len(diffs) else None,
    }


def main():
    assets = []
    url = f"{API}/assets/?page_size=200"
    while url:
        page = get(url)
        assets += page["results"]
        url = page["next"]
    result = {}
    for sub in SUBJECTS:
        co = sorted([a for a in assets if a["path"].startswith(sub + "/") and "_ses-CO-" in a["path"]], key=lambda a: a["path"])
        record = {"skipped": [], "chosen": None}
        for asset in co:
            dest = REPO / "data" / asset["path"]
            local, published = download(asset, dest)
            entry = {"file": asset["path"], "sha256": local, "published_sha256": published, "checksum_match": local == published}
            if local != published:
                record["skipped"].append({**entry, "reason": "checksum mismatch"})
                continue
            info = criteria_and_metadata(dest)
            entry.update(info)
            if info["rewarded_trials"] < MIN_TRIALS or info["units_after_filter"] < MIN_UNITS:
                reasons = []
                if info["rewarded_trials"] < MIN_TRIALS:
                    reasons.append(f"{info['rewarded_trials']} rewarded trials < {MIN_TRIALS}")
                if info["units_after_filter"] < MIN_UNITS:
                    reasons.append(f"{info['units_after_filter']} units after the filter < {MIN_UNITS}")
                record["skipped"].append({"file": asset["path"], "checksum_match": True, "reason": "; ".join(reasons),
                                          "rewarded_trials": info["rewarded_trials"], "units_after_filter": info["units_after_filter"]})
                continue
            try:
                from data import get_session
                s = get_session(dest)
                entry["data_py_loads_unchanged"] = True
                entry["data_py_shapes"] = {"spikes": list(s["spikes"].shape), "rewarded_trials_binned": int(len(np.unique(s["trial_ids"][s["trial_ids"] >= 0])))}
            except Exception as error:
                entry["data_py_loads_unchanged"] = False
                entry["data_py_error"] = repr(error)[:300]
            record["chosen"] = entry
            break
        result[sub] = record
        chosen = record["chosen"]
        print(f"{sub}: skipped {len(record['skipped'])}; chosen {chosen['file'] if chosen else None}")
        for sk in record["skipped"]:
            print(f"    skipped {sk['file']}: {sk['reason']}")
        if chosen:
            print(f"    trials {chosen['rewarded_trials']}, units {chosen['units_after_filter']}/{chosen['units_total']}, "
                  f"arrays {chosen['units_by_array_after_filter']}, delay+go {chosen['has_delay_and_go_cue']}, "
                  f"data.py loads unchanged: {chosen['data_py_loads_unchanged']}, checksum {chosen['checksum_match']}")
            print(f"    behaviour: {chosen['behaviour_series']}")
    OUT_JSON.write_text(json.dumps(result, indent=2, default=str) + "\n")
    print(f"saved {OUT_JSON}")


if __name__ == "__main__":
    main()
