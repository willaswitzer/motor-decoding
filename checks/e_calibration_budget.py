"""Experiment E draft: H5's calibration budget per session (audit M2, "calibration budget"), read-only.

For each monkey M center-out session: rewarded trials (from the raw NWB trial table), the training
block size under the Experiment A split (round(0.70 n), as `common.split_trials`), H5's budget
n_cal = floor(0.10 × n_train), and how many of the 8 targets the first n_cal training trials cover
(the draft's feasibility rule needs at least 6). Approximate: `split_trials` counts rewarded trials
that fall inside the binned span, which can be a trial or two fewer than the raw table. No decoder,
no cross-day number.

Usage:  python checks/e_calibration_budget.py     # writes checks/e_calibration_budget.json
"""
import json
import math
import re
from pathlib import Path

from pynwb import NWBHDF5IO

REPO = Path(__file__).resolve().parent.parent
DATA = REPO / "data" / "sub-M"
OUT = REPO / "checks" / "e_calibration_budget.json"


def main():
    rows = []
    for path in sorted(DATA.glob("*_ses-CO-*_behavior+ecephys.nwb")):
        with NWBHDF5IO(str(path), "r") as io:
            trials = io.read().trials.to_dataframe()
        rewarded = trials[trials.result == "R"]
        n = len(rewarded)
        n_train = int(round(0.70 * n))
        n_cal = math.floor(0.10 * n_train)
        targets = rewarded.target_id.iloc[:n_cal]
        rows.append({"session": re.search(r"ses-CO-(\d{8})", path.name).group(1), "n_rewarded": n,
                     "n_train": n_train, "n_cal": n_cal,
                     "targets_in_calibration": int(targets.nunique()),
                     "targets_in_session": int(rewarded.target_id.nunique())})
        r = rows[-1]
        print(f"{r['session']}: {n} rewarded, train {n_train}, n_cal {n_cal}, "
              f"targets covered {r['targets_in_calibration']} of {r['targets_in_session']}", flush=True)
    OUT.write_text(json.dumps(rows, indent=2) + "\n")
    print(f"-> {OUT.relative_to(REPO)}")


if __name__ == "__main__":
    main()
