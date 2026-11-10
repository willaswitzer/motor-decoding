"""The full-suite log (checks/suite_log.py, wired in by conftest.py): which runs count as full, and
that a log names every failing test."""
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "checks"))
import suite_log


def test_full_suite_detection():
    root = REPO
    assert suite_log.is_full_suite([], root)
    assert suite_log.is_full_suite([str(root)], root)
    assert suite_log.is_full_suite([str(root / "tests")], root)
    assert not suite_log.is_full_suite([str(root / "tests" / "test_folds.py")], root)
    assert not suite_log.is_full_suite([str(root / "tests") + "::x"], root)
    assert not suite_log.is_full_suite([], root, keyword="ledger")
    assert not suite_log.is_full_suite([], root, markexpr="slow")
    assert not suite_log.is_full_suite([], root, last_failed=True)
    assert not suite_log.is_full_suite([], root, deselect=["tests/test_folds.py::t"])
    assert not suite_log.is_full_suite([], root, stepwise=True)


def test_log_names_every_failure_and_the_tree_state(tmp_path):
    failures = [("tests/test_a.py::test_x", "failed", "AssertionError: boom"),
                ("tests/test_b.py::test_y", "error", "fixture error")]
    path = suite_log.write_log({"passed": 5, "failed": 1, "error": 1}, failures, 1, 12.0, log_dir=tmp_path,
                               now=time.localtime(0))
    text = path.read_text()
    assert "FAILING (2): tests/test_a.py::test_x, tests/test_b.py::test_y" in text
    assert "AssertionError: boom" in text and "fixture error" in text
    assert "HEAD " in text and "dirty paths:" in text and "exit status 1" in text
    # A second log in the same second does not overwrite the first.
    again = suite_log.write_log({"passed": 7}, [], 0, 1.0, log_dir=tmp_path, now=time.localtime(0))
    assert again != path and path.read_text() == text
    assert "FAILING (0): none" in again.read_text()
