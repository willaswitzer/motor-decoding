"""Full-suite logs (Willa, 2026-11-10): every full-suite pytest run writes a timestamped log to
scratch/suite-logs/ with the git HEAD, the dirty paths, the counts and, for every failing or
erroring test, its node id and full report. Wired in by the repo-root conftest.py, so it applies to
manual runs and to the rule-12 suite (common.suite_after_cache_growth) alike.

A run is "full" when it selects the whole suite: every positional argument is the repo root or the
tests/ directory (or there is none), and there is no -k, -m, --lf, --ff/--sw, --deselect, --ignore,
--ignore-glob, -x or --maxfail (audit 2026-11-11, L2: a run ignoring 43 of 44 test files was logged as full).
The log also records how many tests the run collected, so a short run is visible next to its counts.
"""
import subprocess
import time
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
LOG_DIR = REPO / "scratch" / "suite-logs"


def is_full_suite(args, rootdir, keyword="", markexpr="", last_failed=False, deselect=None, stepwise=False,
                  ignore=None, ignore_glob=None, maxfail=0):
    root = Path(rootdir).resolve()
    allowed = {root, root / "tests"}
    for a in args:
        if Path(a.split("::")[0]).resolve() not in allowed or "::" in a:
            return False
    return not (keyword or markexpr or last_failed or deselect or stepwise or ignore or ignore_glob or maxfail)


def git(*cmd):
    try:
        return subprocess.run(["git", *cmd], cwd=REPO, capture_output=True, text=True, timeout=30).stdout.strip()
    except Exception as e:                                   # a log must still be written
        return f"(git failed: {e})"


def write_log(counts, failures, exitstatus, duration_s, log_dir=LOG_DIR, now=None, collected=None):
    """counts: {outcome: n}; failures: [(nodeid, outcome, report text)]. Returns the log path."""
    now = now or time.localtime()
    log_dir = Path(log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d-%H%M%S", now)
    path = log_dir / f"suite-{stamp}.log"
    n = 1
    while path.exists():
        path = log_dir / f"suite-{stamp}-{n}.log"
        n += 1
    dirty = git("status", "--porcelain")
    lines = [f"full suite run {time.strftime('%Y-%m-%d %H:%M:%S', now)}",
             f"HEAD {git('rev-parse', '--short', 'HEAD')}",
             f"dirty paths: {dirty.splitlines() if dirty else 'none (clean tree)'}",
             f"exit status {exitstatus}; duration {duration_s:.0f} s",
             "counts: " + ", ".join(f"{k} {v}" for k, v in sorted(counts.items()))
             + (f" (of {collected} collected)" if collected is not None else ""),
             f"FAILING ({len(failures)}): " + (", ".join(nodeid for nodeid, _, _ in failures) or "none"), ""]
    for nodeid, outcome, text in failures:
        lines += [f"===== {outcome.upper()}: {nodeid}", text, ""]
    path.write_text("\n".join(lines) + "\n")
    return path
