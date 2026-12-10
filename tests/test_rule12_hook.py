"""Frozen rule 12, mechanical: after a non-quick run that added models to the real cache,
the exit hook registered by start_run runs the full suite and fails loudly (exit 1, a
banner, scratch/rule12_suite_failed.txt) if it does not pass. The suite itself is
replaced by a stub here (running it inside itself would recurse).

Usage:  python -m pytest tests/test_rule12_hook.py -v
"""
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "experiments"))
import common
import model_cache


class Exited(Exception):
    pass


@pytest.fixture
def hook(monkeypatch, tmp_path):
    calls = []
    monkeypatch.setattr(common, "_cache_additions", [])
    monkeypatch.setattr(common, "_quick_run", [False])
    monkeypatch.setattr(common, "SUITE_FAILED_MARKER", tmp_path / "marker.txt")
    monkeypatch.setattr(common.os, "_exit", lambda code: (_ for _ in ()).throw(Exited(code)))
    monkeypatch.setattr(common, "commit_run_outputs", lambda: calls.append("commit") and None)
    return calls


def test_save_model_records_only_real_cache_paths(hook, tmp_path):
    common.record_cache_addition(tmp_path / "GRU_x.pt")
    assert common._cache_additions == []
    common.record_cache_addition(common.CACHE_DIR / "ses-x" / "GRU_x.pt")
    assert len(common._cache_additions) == 1


def test_save_model_calls_the_recorder(hook, monkeypatch, tmp_path):
    seen = []
    monkeypatch.setattr(common, "record_cache_addition", lambda path: seen.append(path))
    model_cache.save_model({"weights": 1}, {"seed": 0}, tmp_path / "m" / "GRU_k.pt")
    assert seen == [tmp_path / "m" / "GRU_k.pt"]


def test_no_additions_or_quick_run_skips_the_suite(hook, monkeypatch):
    monkeypatch.setattr(common, "_run_suite", lambda: hook.append("ran") or 0)
    common.suite_after_cache_growth()
    common._cache_additions.append(common.CACHE_DIR / "a.pt")
    common._quick_run[0] = True
    common.suite_after_cache_growth()
    assert hook == []


def test_additions_run_the_suite_and_pass_quietly(hook, monkeypatch):
    monkeypatch.setattr(common, "_run_suite", lambda: hook.append("ran") or 0)
    common._cache_additions.append(common.CACHE_DIR / "a.pt")
    common.suite_after_cache_growth()
    assert hook == ["commit", "ran"] and not common.SUITE_FAILED_MARKER.exists()   # outputs committed first


def test_failing_suite_exits_1_with_a_marker(hook, monkeypatch, capsys):
    monkeypatch.setattr(common, "_run_suite", lambda: 1)
    common._cache_additions.append(common.CACHE_DIR / "a.pt")
    with pytest.raises(Exited) as exited:
        common.suite_after_cache_growth()
    assert exited.value.args[0] == 1
    assert "RULE 12 FAILED" in capsys.readouterr().out
    assert "RULE 12 FAILED" in common.SUITE_FAILED_MARKER.read_text()


def test_start_run_registers_the_hook_once(monkeypatch):
    registered = []
    monkeypatch.setattr(common.atexit, "register", lambda f: registered.append(f))
    monkeypatch.setattr(common, "_hook_registered", [False])
    monkeypatch.setattr(common, "_dirty_paths", lambda ignore: set())
    monkeypatch.setattr(common, "_quick_run", [False])
    common.start_run([])
    common.start_run([])
    assert registered == [common.suite_after_cache_growth]


class Inner:
    """Stands in for a class defined in a training script run as __main__."""
    pass


class Holder:
    def __init__(self, inner):
        self.inner = inner


def test_save_model_refuses_a_main_class(tmp_path):
    outer = type("ScriptDecoder", (), {"__module__": "__main__"})()
    with pytest.raises(ValueError, match="__main__"):
        model_cache.save_model(outer, {"seed": 0}, tmp_path / "m" / "GRU_k.pt")
    assert not (tmp_path / "m" / "GRU_k.pt").exists()


def test_save_model_refuses_a_nested_main_class_and_writes_nothing(monkeypatch, tmp_path):
    # The held object's class is findable as __main__.Inner, so torch.save succeeds; the scan must refuse it.
    monkeypatch.setattr(Inner, "__module__", "__main__")
    monkeypatch.setattr(sys.modules["__main__"], "Inner", Inner, raising=False)
    with pytest.raises(ValueError, match="Inner"):
        model_cache.save_model(Holder(Inner()), {"seed": 0}, tmp_path / "m" / "GRU_k.pt")
    assert list((tmp_path / "m").iterdir()) == []                 # no model, no sidecar, no staging dir


def test_save_model_writes_an_importable_model_under_its_name(monkeypatch, tmp_path):
    monkeypatch.setattr(common, "record_cache_addition", lambda path: None)
    model_cache.save_model(Holder(None), {"seed": 0}, tmp_path / "m" / "GRU_k.pt")
    assert sorted(p.name for p in (tmp_path / "m").iterdir()) == ["GRU_k.json", "GRU_k.pt"]
    assert model_cache.main_class_references(tmp_path / "m" / "GRU_k.pt") == []
    import zipfile
    assert zipfile.ZipFile(tmp_path / "m" / "GRU_k.pt").namelist()[0].startswith("GRU_k/")   # archive named as before


# The hook commits the run's own outputs before the suite (Willa, 2026-12-10, after D-TC v1
# and v2 both ran the rule-12 suite with an uncommitted selection file). Exercised on a
# throwaway git repo: common.ROOT is pointed at it, so the real repo is never touched.
import subprocess


def _git(repo, *args):
    return subprocess.run(["git", *args], cwd=repo, capture_output=True, text=True, check=True).stdout


@pytest.fixture
def repo(monkeypatch, tmp_path):
    root = tmp_path / "repo"
    (root / "results").mkdir(parents=True)
    _git(root, "init", "-q")
    _git(root, "config", "user.email", "test@example.invalid")
    _git(root, "config", "user.name", "test")
    _git(root, "config", "core.hooksPath", "/dev/null")
    (root / "results.csv").write_text("header\n")
    (root / "code.py").write_text("x = 1\n")
    _git(root, "add", ".")
    _git(root, "commit", "-q", "-m", "start")
    monkeypatch.setattr(common, "ROOT", root)
    monkeypatch.setattr(common, "_hook_registered", [True])
    monkeypatch.setattr(common, "_run_outputs", set())
    monkeypatch.setattr(common, "_run_head", [None])
    monkeypatch.setattr(common, "_run_crashed", [False])
    monkeypatch.setattr(common, "_cache_additions", [common.CACHE_DIR / "a.pt"])
    monkeypatch.setattr(common, "_quick_run", [False])
    monkeypatch.setattr(common, "SUITE_FAILED_MARKER", tmp_path / "marker.txt")
    common.start_run([root / "results" / "selection.json"])
    return root


def _status_when_suite_runs(monkeypatch, repo):
    seen = []
    monkeypatch.setattr(common, "_run_suite", lambda: seen.append(_git(repo, "status", "--porcelain", "--untracked-files=all")) or 0)
    common.suite_after_cache_growth()
    assert len(seen) == 1
    return seen[0]


def test_selection_output_is_committed_before_the_suite(monkeypatch, repo):
    (repo / "results" / "selection.json").write_text("{}\n")
    status = _status_when_suite_runs(monkeypatch, repo)
    assert status == ""                                                 # suite ran on a clean tree
    assert _git(repo, "rev-list", "--count", "HEAD").strip() == "2"
    files = _git(repo, "show", "--name-only", "--format=", "HEAD").split()
    assert files == ["results/selection.json"]
    assert "rule-12 hook" in _git(repo, "log", "-1", "--format=%s")


def test_results_rows_are_committed_with_the_selection(monkeypatch, repo):
    (repo / "results" / "selection.json").write_text("{}\n")
    (repo / "results.csv").write_text("header\nrow\n")
    assert _status_when_suite_runs(monkeypatch, repo) == ""
    files = sorted(_git(repo, "show", "--name-only", "--format=", "HEAD").split())
    assert files == ["results.csv", "results/selection.json"]


def test_other_dirty_path_blocks_the_commit_but_the_suite_runs(monkeypatch, repo, capsys):
    (repo / "results" / "selection.json").write_text("{}\n")
    (repo / "code.py").write_text("x = 2\n")
    status = _status_when_suite_runs(monkeypatch, repo)
    assert "results/selection.json" in status and "code.py" in status
    assert _git(repo, "rev-list", "--count", "HEAD").strip() == "1"
    assert _git(repo, "diff", "--cached", "--name-only") == ""          # nothing left staged
    assert "NOT committing" in capsys.readouterr().out


def test_moved_head_blocks_the_commit(monkeypatch, repo, capsys):
    (repo / "other.txt").write_text("from another session\n")
    _git(repo, "add", "other.txt")
    _git(repo, "commit", "-q", "-m", "another session")
    (repo / "results" / "selection.json").write_text("{}\n")
    _status_when_suite_runs(monkeypatch, repo)
    assert _git(repo, "rev-list", "--count", "HEAD").strip() == "2"
    assert "HEAD moved" in capsys.readouterr().out


def test_failing_pre_commit_hook_leaves_nothing_staged(monkeypatch, repo, capsys):
    hooks = repo.parent / "hooks"                                       # outside the repo
    hooks.mkdir()
    (hooks / "pre-commit").write_text("#!/bin/sh\nexit 1\n")
    (hooks / "pre-commit").chmod(0o755)
    _git(repo, "config", "core.hooksPath", str(hooks))
    (repo / "results" / "selection.json").write_text("{}\n")
    _status_when_suite_runs(monkeypatch, repo)
    assert _git(repo, "rev-list", "--count", "HEAD").strip() == "1"
    assert _git(repo, "diff", "--cached", "--name-only") == ""
    assert "git commit failed" in capsys.readouterr().out


def test_no_cache_growth_commits_nothing(monkeypatch, repo):
    monkeypatch.setattr(common, "_cache_additions", [])
    (repo / "results" / "selection.json").write_text("{}\n")
    common.suite_after_cache_growth()
    assert _git(repo, "rev-list", "--count", "HEAD").strip() == "1"


def test_training_stages_declare_their_selection_as_an_output():
    # The stages that train (and so trigger the suite) must declare their selection file,
    # or the hook cannot commit it: checked in the source of the scripts with a train stage.
    for script, name in [("dtc_v2.py", 'RUNS["Run2"]["selection"]'), ("dtc.py", "SELECTION_JSON")]:
        source = (REPO / "experiments" / script).read_text()
        assert f"start_run([str({name}.relative_to(ROOT))])" in source, script


def test_crashed_run_commits_nothing(monkeypatch, repo, capsys):
    (repo / "results" / "selection.json").write_text("{}\n")
    monkeypatch.setattr(common._record_crash, "__defaults__", (lambda *a: None,))   # no traceback printer
    common._record_crash(RuntimeError, RuntimeError("boom"), None)
    _status_when_suite_runs(monkeypatch, repo)
    assert _git(repo, "rev-list", "--count", "HEAD").strip() == "1"
    assert "uncaught exception" in capsys.readouterr().out
