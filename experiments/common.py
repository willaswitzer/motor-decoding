"""Shared pieces for every experiment: trial splits, metrics, and the results log.

Keeping these in one place means every experiment uses the same split rule and the same
R² definition, which is what makes numbers comparable across figures.
"""
import atexit
import csv
import json
import os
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
    # -uall lists each untracked file, so an output in a new folder matches its declared path.
    status = subprocess.check_output(["git", "status", "--porcelain", "--untracked-files=all"], cwd=ROOT,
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


# Frozen rule 12, made mechanical (2026-11-08): models a run adds to the real cache
# (models/), recorded by model_cache.save_model; at exit, a non-quick run that added any
# runs the full test suite and fails loudly if it does not pass.
CACHE_DIR = ROOT / "models"
SUITE_COMMAND = [sys.executable, "-m", "pytest", str(ROOT / "tests"), "-q"]
SUITE_FAILED_MARKER = ROOT / "scratch" / "rule12_suite_failed.txt"
_cache_additions = []
_hook_registered = [False]
_run_head = [None]        # HEAD when start_run was called; commit_run_outputs requires it unchanged
_run_crashed = [False]    # set by the excepthook start_run installs; a crashed run's outputs are never committed


def _record_crash(kind, value, tb, _previous=sys.excepthook):
    _run_crashed[0] = True
    _previous(kind, value, tb)


def record_cache_addition(path):
    """Called by model_cache.save_model; counts only files under the real cache."""
    path = Path(path).resolve()
    if path.is_relative_to(CACHE_DIR.resolve()):
        _cache_additions.append(path)


def _run_suite():
    return subprocess.run(SUITE_COMMAND, cwd=ROOT).returncode


def _git(*args):
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True)


def commit_run_outputs():
    """Before the rule-12 suite (Willa, 2026-12-10): commit this run's own declared outputs
    (start_run's `outputs` plus results.csv) that are dirty, so the suite runs on a clean
    tree. Commits only when HEAD is still the commit the run started from, nothing outside
    the run's outputs is dirty, nothing was staged, and the run did not end with an uncaught
    exception; otherwise it commits nothing and
    prints why (the suite still runs, and its log records the dirty paths). The pre-commit
    hook runs as usual. Returns the new commit's short hash, or None."""
    changed = [p for p in _dirty_paths(set()) if p in _run_outputs]
    if len(changed) == 0:
        return None
    reasons = []
    if _run_crashed[0]:
        reasons.append("the run ended with an uncaught exception")
    head = _git("rev-parse", "--short", "HEAD").stdout.strip()
    if head != _run_head[0]:
        reasons.append(f"HEAD moved during the run ({_run_head[0]} -> {head}); another session may be writing")
    others = _dirty_paths(_run_outputs)
    if len(others) > 0:
        reasons.append(f"paths outside this run's outputs are dirty: {others}")
    staged = _git("diff", "--cached", "--name-only").stdout.split()
    if len(staged) > 0:
        reasons.append(f"files were already staged: {staged}")
    if len(reasons) > 0:
        print("RULE 12: NOT committing this run's outputs before the suite: " + "; ".join(reasons))
        return None
    if _git("add", "--", *changed).returncode != 0:
        print(f"RULE 12: NOT committing: git add failed for {changed}")
        return None
    staged = sorted(_git("diff", "--cached", "--name-only").stdout.split())
    if staged != sorted(changed):
        print(f"RULE 12: NOT committing: staged {staged}, expected {sorted(changed)}")
        _git("reset", "-q", "--", *staged)
        return None
    script = Path(sys.argv[0]).name if sys.argv and sys.argv[0] else "run"
    message = (f"Run outputs committed by the rule-12 hook before the full suite "
               f"({script} {' '.join(sys.argv[1:])} at {head}): " + ", ".join(sorted(changed)))
    result = _git("commit", "-q", "-m", message)
    if result.returncode != 0:
        print("RULE 12: NOT committing: git commit failed (pre-commit hook?):\n" + result.stdout + result.stderr)
        _git("reset", "-q", "--", *changed)
        return None
    commit = _git("rev-parse", "--short", "HEAD").stdout.strip()
    print(f"RULE 12: committed this run's outputs as {commit} before the suite: {sorted(changed)}")
    return commit


def suite_after_cache_growth():
    """Exit hook (registered by start_run): if this non-quick run added models to the
    cache, commit the run's own outputs (commit_run_outputs), then run the full suite; on
    failure print a banner, write SUITE_FAILED_MARKER and exit 1."""
    if _quick_run[0] or len(_cache_additions) == 0:
        return
    commit_run_outputs()
    print(f"\nRULE 12: this run added {len(_cache_additions)} models to {CACHE_DIR}; running the full suite")
    code = _run_suite()
    if code != 0:
        banner = (f"RULE 12 FAILED: the full suite did not pass after this run added "
                  f"{len(_cache_additions)} models (pytest exit {code}). Do not use this run's results "
                  f"until the suite passes.")
        print("\n" + "!" * 88 + "\n" + banner + "\n" + "!" * 88)
        SUITE_FAILED_MARKER.parent.mkdir(parents=True, exist_ok=True)
        SUITE_FAILED_MARKER.write_text(banner + "\n" + "\n".join(map(str, _cache_additions)) + "\n")
        os._exit(1)
    print("RULE 12: full suite passed")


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
    if not _hook_registered[0]:
        atexit.register(suite_after_cache_growth)
        sys.excepthook = _record_crash
        _hook_registered[0] = True
    _run_head[0] = _git("rev-parse", "--short", "HEAD").stdout.strip()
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


def current_label_time():
    """The label regime data.py produces: data.LABEL_TIME, or "bin_center" for a data.py
    that predates the constant (kinematics sampled at bin centers)."""
    import data
    return getattr(data, "LABEL_TIME", "bin_center")


def row_label_time(row):
    """A results row's label regime: params["label_time"], or "bin_center" for rows logged
    before the regime was recorded (all of them were bin-center)."""
    if row.get("params"):
        params = json.loads(row["params"])
        if "label_time" in params:
            return params["label_time"]
    return "bin_center"


def read_results(path=None):
    """
    Rows of results.csv (or `path`) as dicts. Refuses to return rows from more than one
    label regime, or rows from a regime other than the one data.py now produces, so no
    comparison or figure can mix bin-center and bin-end numbers.
    """
    if path is None:
        path = RESULTS
    rows = []
    if Path(path).exists():
        with open(path) as f:
            for row in csv.DictReader(f):
                rows.append(row)
    regimes = set()
    for row in rows:
        regimes.add(row_label_time(row))
    if len(regimes) > 1:
        raise ValueError(f"{path} mixes label regimes {sorted(regimes)}; refusing to read")
    if len(regimes) == 1 and regimes != {current_label_time()}:
        raise ValueError(f"{path} holds {sorted(regimes)} rows but data.py now produces "
                         f"{current_label_time()} labels; refusing to read")
    return rows


def log_result(row):
    """Append one row to results.csv (header written on first use). The label regime is
    recorded in params, so rows from different regimes can always be told apart."""
    params = {}
    if row.get("params"):
        params = json.loads(row["params"])
    params["label_time"] = current_label_time()
    row = {"timestamp": datetime.now().isoformat(timespec="seconds"), "commit": _git_commit(),
           **row, "params": json.dumps(params)}
    new = not RESULTS.exists()
    with open(RESULTS, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS, extrasaction="ignore")
        if new:
            w.writeheader()
        w.writerow(row)
