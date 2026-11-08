"""Shared pieces for every experiment: trial splits, metrics, and the results log.

Keeping these in one place means every experiment uses the same split rule and the same
R² definition, which is what makes numbers comparable across figures.
"""
import csv
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))   # so experiments can `import data` and `from decoders import ...`

RESULTS = ROOT / "results.csv"
FIGURES = ROOT / "figures"


def split_trials(trial_ids, frac=(0.70, 0.15, 0.15)):
    """Split rewarded trials 70/15/15 in time order. Returns boolean masks over bins."""
    tids = np.unique(trial_ids[trial_ids >= 0])
    n_tr = int(round(frac[0] * len(tids)))
    n_va = int(round(frac[1] * len(tids)))
    groups = tids[:n_tr], tids[n_tr:n_tr + n_va], tids[n_tr + n_va:]
    return tuple(np.isin(trial_ids, g) for g in groups)


def metrics(y_true, y_pred):
    """R² per axis and averaged, Pearson r per axis, mean absolute error (cm/s)."""
    sse = ((y_true - y_pred) ** 2).sum(0)
    sst = ((y_true - y_true.mean(0)) ** 2).sum(0)
    r2 = 1 - sse / sst
    r = [np.corrcoef(y_true[:, k], y_pred[:, k])[0, 1] for k in range(2)]
    return {
        "r2": float(r2.mean()), "r2_x": float(r2[0]), "r2_y": float(r2[1]),
        "corr_x": float(r[0]), "corr_y": float(r[1]),
        "mae_cm_s": float(np.abs(y_true - y_pred).mean()),
    }


def _git_commit():
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT,
                                       stderr=subprocess.DEVNULL).decode().strip()
    except Exception:
        return "nogit"


FIELDS = ["timestamp", "commit", "experiment", "session", "decoder", "condition", "seed",
          "split", "r2", "r2_x", "r2_y", "corr_x", "corr_y", "mae_cm_s", "latency_us", "params"]


def log_result(row):
    """Append one row to results.csv (header written on first use)."""
    row = {"timestamp": datetime.now().isoformat(timespec="seconds"), "commit": _git_commit(),
           **row}
    new = not RESULTS.exists()
    with open(RESULTS, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS, extrasaction="ignore")
        if new:
            w.writeheader()
        w.writerow(row)
