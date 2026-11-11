"""Repo-root pytest hooks: every full-suite run writes a log to scratch/suite-logs/ (checks/suite_log.py)."""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "checks"))
import suite_log

pytest_plugins = ["pytester"]           # tests/test_suite_log.py parses real pytest options
_start = [time.time()]


def pytest_sessionstart(session):
    _start[0] = time.time()


def pytest_sessionfinish(session, exitstatus):
    opt = session.config.option
    if not suite_log.is_full_suite(session.config.args, session.config.rootpath,
                                   keyword=getattr(opt, "keyword", ""), markexpr=getattr(opt, "markexpr", ""),
                                   last_failed=getattr(opt, "lf", False) or getattr(opt, "failedfirst", False),
                                   deselect=getattr(opt, "deselect", None),
                                   stepwise=getattr(opt, "stepwise", False),
                                   ignore=getattr(opt, "ignore", None), ignore_glob=getattr(opt, "ignore_glob", None),
                                   maxfail=getattr(opt, "maxfail", 0)):
        return
    reporter = session.config.pluginmanager.get_plugin("terminalreporter")
    stats = reporter.stats if reporter else {}
    counts = {k: len(v) for k, v in stats.items() if k in ("passed", "failed", "error", "skipped", "xfailed", "xpassed")}
    failures = [(r.nodeid, k, getattr(r, "longreprtext", str(getattr(r, "longrepr", ""))))
                for k in ("failed", "error") for r in stats.get(k, [])]
    path = suite_log.write_log(counts, failures, int(exitstatus), time.time() - _start[0],
                               collected=getattr(session, "testscollected", None))
    print(f"\nsuite log: {path.relative_to(suite_log.REPO)}"
          + (f"  FAILING: {', '.join(n for n, _, _ in failures)}" if failures else ""))
