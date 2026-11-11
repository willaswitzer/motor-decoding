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
    assert hook == ["ran"] and not common.SUITE_FAILED_MARKER.exists()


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
