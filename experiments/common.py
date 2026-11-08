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
# --quick smoke tests write every output here (rows, draws, verdict CSVs, figures), so a
# smoke test can never enter results.csv, results/ or figures/. scratch/ is gitignored.
QUICK_DIR = ROOT / "scratch" / "quick"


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


# Files the current run is allowed to change (repo-relative), set by start_run. Any other
# change to the working tree while rows are logged marks those rows "-dirty".
_run_outputs = set()


def _dirty_paths(allowed):
    """Repo-relative paths that git reports as modified or untracked, minus `allowed`."""
    status = subprocess.check_output(["git", "status", "--porcelain"], cwd=ROOT,
                                     stderr=subprocess.DEVNULL).decode()
    dirty = []
    for line in status.splitlines():
        # Porcelain lines are "XY path" (or "XY old -> new" for a rename).
        path = line[3:].split(" -> ")[-1]
        if path not in allowed:
            dirty.append(path)
    return dirty


# True once start_run(quick=True) has been called; verdict lines are then prefixed.
_quick_run = [False]


def verdict_prefix():
    """'QUICK RUN: NOT A RESULT ' in a --quick run, else ''; printed before every verdict."""
    if _quick_run[0]:
        return "QUICK RUN: NOT A RESULT "
    else:
        return ""


def quick_path(path):
    """Where a --quick run writes the output that a full run writes to `path`."""
    return QUICK_DIR / Path(path).name


def start_run(outputs, allow_dirty=False, quick=False):
    """
    Call once at the start of every run that logs results (full or --quick).
    outputs: paths (absolute or repo-relative) the run itself writes; results.csv is
        always included. These may change during the run without marking rows dirty.
    allow_dirty: the explicit override for quick checks. Without it, a run refuses to
        start unless the working tree is fully clean, results.csv included, so a run can
        never start on top of uncommitted code or leftover uncommitted rows.
    quick: route log_result rows to scratch/quick/quick_results.csv instead of
        results.csv (the script routes its other outputs with quick_path).
    """
    global RESULTS
    _quick_run[0] = quick
    if quick:
        QUICK_DIR.mkdir(parents=True, exist_ok=True)
        RESULTS = QUICK_DIR / "quick_results.csv"
        print(f"  quick run: every output goes to {QUICK_DIR}")
    dirty = _dirty_paths(set())
    if len(dirty) > 0:
        if allow_dirty:
            print(f"  WARNING: dirty tree ({len(dirty)} paths); rows will carry '-dirty'")
        else:
            raise SystemExit("refusing to start: the working tree is not clean "
                             f"(commit first, or pass --allow-dirty for a quick check): {dirty}")
    _run_outputs.clear()
    _run_outputs.add("results.csv")
    for path in outputs:
        _run_outputs.add(str(Path(path).resolve().relative_to(ROOT)))


def _git_commit():
    """Short HEAD hash, with '-dirty' if anything besides this run's outputs has changed."""
    try:
        commit = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT,
                                         stderr=subprocess.DEVNULL).decode().strip()
    except Exception:
        return "nogit"
    if len(_dirty_paths(_run_outputs)) > 0:
        return commit + "-dirty"
    else:
        return commit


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
