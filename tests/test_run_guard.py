"""Gates for the clean-tree guard (experiments/common.py: start_run, _git_commit).

A run must refuse to start on a dirty working tree (results.csv included), the explicit
override must mark its rows "-dirty", and during a run only the run's own declared
outputs may change without marking rows "-dirty". Each test runs in a throwaway git
repository, so the real repo is never dirtied.

Usage:  python -m pytest tests/test_run_guard.py -v -s
"""
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "experiments"))
sys.path.insert(0, str(REPO))
import common


def git(directory, *args):
    """Run git in `directory` with a fixed identity (the throwaway repo has none)."""
    command = ["git", "-c", "user.name=test", "-c", "user.email=test@example.com"]
    return subprocess.check_output(command + list(args), cwd=directory).decode().strip()


@pytest.fixture
def repo(tmp_path, monkeypatch):
    """A committed throwaway repo with code, results.csv and a figures/ output, and
    common pointed at it. Yields the repo path."""
    (tmp_path / "experiment.py").write_text("print('code')\n")
    (tmp_path / "results.csv").write_text("commit,r2\n")
    (tmp_path / "figures").mkdir()
    (tmp_path / "figures" / "plot.png").write_text("old figure\n")
    git(tmp_path, "init", "-q")
    git(tmp_path, "add", ".")
    git(tmp_path, "commit", "-q", "-m", "initial")
    monkeypatch.setattr(common, "ROOT", tmp_path)
    monkeypatch.setattr(common, "_run_outputs", set())
    yield tmp_path


def short_head(repo):
    return git(repo, "rev-parse", "--short", "HEAD")


def test_clean_tree_starts_and_rows_carry_the_plain_hash(repo):
    common.start_run([repo / "figures" / "plot.png"])
    row_hash = common._git_commit()
    print(f"\nclean start: row hash {row_hash}")
    assert row_hash == short_head(repo)


def test_modified_code_refuses_to_start(repo):
    (repo / "experiment.py").write_text("print('changed code')\n")
    with pytest.raises(SystemExit, match="refusing to start"):
        common.start_run([repo / "figures" / "plot.png"])


def test_leftover_uncommitted_rows_refuse_to_start(repo):
    # results.csv is a run output, but a run may not start on top of uncommitted rows.
    with open(repo / "results.csv", "a") as f:
        f.write("abc1234,0.5\n")
    with pytest.raises(SystemExit, match="refusing to start"):
        common.start_run([repo / "figures" / "plot.png"])


def test_override_starts_and_marks_rows_dirty(repo):
    (repo / "experiment.py").write_text("print('changed code')\n")
    common.start_run([repo / "figures" / "plot.png"], allow_dirty=True)
    row_hash = common._git_commit()
    print(f"\noverride on a dirty tree: row hash {row_hash}")
    assert row_hash == short_head(repo) + "-dirty"


def test_declared_outputs_may_change_during_a_run(repo):
    common.start_run([repo / "figures" / "plot.png"])
    # The run writes its rows and its figure.
    with open(repo / "results.csv", "a") as f:
        f.write("abc1234,0.5\n")
    (repo / "figures" / "plot.png").write_text("new figure\n")
    row_hash = common._git_commit()
    print(f"\nafter writing results.csv and the declared figure: row hash {row_hash}")
    assert row_hash == short_head(repo)


def test_undeclared_changes_during_a_run_mark_rows_dirty(repo):
    common.start_run([repo / "figures" / "plot.png"])
    (repo / "experiment.py").write_text("print('edited mid-run')\n")
    edited_hash = common._git_commit()
    (repo / "experiment.py").write_text("print('code')\n")
    (repo / "new_file.py").write_text("print('untracked')\n")
    untracked_hash = common._git_commit()
    print(f"\ncode edited mid-run: {edited_hash}; untracked file added mid-run: {untracked_hash}")
    assert edited_hash == short_head(repo) + "-dirty"
    assert untracked_hash == short_head(repo) + "-dirty"


def test_tracked_file_deleted_mid_run_marks_rows_dirty(repo):
    common.start_run([repo / "figures" / "plot.png"])
    (repo / "experiment.py").unlink()
    row_hash = common._git_commit()
    print(f"\ntracked file deleted mid-run: row hash {row_hash}")
    assert row_hash == short_head(repo) + "-dirty"
