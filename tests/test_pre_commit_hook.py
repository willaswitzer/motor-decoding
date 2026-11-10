"""The pre-commit hook (.githooks/pre-commit) blocks a commit with a broken decision-log entry,
even when the commit command is piped, and lets a clean commit through. Runs in a throwaway
local clone of the committed repo; the real repository is not touched.
"""
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
BROKEN = ("\n## 2026-11-09 — Deliberately broken entry\n- **Decision:** Fields out of order.\n"
          "- **Rationale:** Missing Alternatives.\n- **Reference:** None.\n- **Revisit if:** Never.\n")

pytestmark = pytest.mark.skipif(shutil.which("git") is None, reason="git not available")


@pytest.fixture
def clone(tmp_path):
    path = tmp_path / "clone"
    subprocess.run(["git", "clone", "-q", str(REPO), str(path)], check=True)
    hook = REPO / ".githooks" / "pre-commit"
    (path / ".githooks").mkdir(exist_ok=True)
    shutil.copy(hook, path / ".githooks" / "pre-commit")         # the working-tree hook under test
    os.chmod(path / ".githooks" / "pre-commit", 0o755)
    for args in (["config", "core.hooksPath", ".githooks"], ["config", "user.email", "test@example.com"],
                 ["config", "user.name", "hook test"]):
        subprocess.run(["git", *args], cwd=path, check=True)
    return path


def commit(path, shell_suffix=""):
    env = {**os.environ, "PRECOMMIT_PYTHON": sys.executable}
    return subprocess.run(f"git commit -q -m test {shell_suffix}", shell=True, cwd=path, env=env,
                          capture_output=True, text=True)


def head(path):
    return subprocess.run(["git", "rev-parse", "HEAD"], cwd=path, capture_output=True, text=True).stdout


def test_broken_entry_is_blocked_even_through_a_pipe(clone):
    log = clone / "docs" / "decision-log.md"
    log.write_text(log.read_text() + BROKEN)
    subprocess.run(["git", "add", "docs/decision-log.md"], cwd=clone, check=True)
    before = head(clone)
    result = commit(clone, "2>&1 | tail -1")        # the pipe that hid the lint before
    assert head(clone) == before, "the broken entry was committed"
    assert "decision-log lint FAILED" in result.stdout


def test_clean_commit_passes(clone):
    note = clone / "docs" / "hook-test.md"
    note.write_text("hook test\n")
    subprocess.run(["git", "add", "docs/hook-test.md"], cwd=clone, check=True)
    before = head(clone)
    result = commit(clone)
    assert result.returncode == 0, result.stderr
    assert head(clone) != before
