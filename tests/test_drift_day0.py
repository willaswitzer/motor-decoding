"""Experiment E prep (experiments/drift_day0.py): electrode pooling and the day-0-only guard."""
import sys
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "experiments"))
sys.path.insert(0, str(REPO))
import data
import drift_day0 as E
import electrode_loss


def test_pool_by_electrode_sums_units_on_each_electrode():
    spikes = np.array([[1, 2, 3, 4], [0, 1, 0, 5]], dtype=np.float32)
    labels = ["e0", "e1", "e2"]
    pooled = E.pool_by_electrode(spikes, np.array(["e2", "e0", "e2", "e0"]), labels)
    assert pooled.tolist() == [[6, 0, 4], [6, 0, 0]]                   # e1 has no unit: a zero channel


def test_guard_refuses_every_other_session_before_opening(monkeypatch):
    for module, name in [(data, "get_session"), (data, "load_session"), (data, "list_sessions"),
                         (electrode_loss, "electrode_labels")]:
        monkeypatch.setattr(module, name, getattr(module, name))     # restored after the test
    E.guard_day0_only()
    other = data.DATA_DIR / "sub-M_ses-CO-20150626_behavior+ecephys.nwb"
    for call in [data.get_session, data.load_session, electrode_loss.electrode_labels]:
        with pytest.raises(RuntimeError, match="blind E prep"):
            call(other)
    with pytest.raises(RuntimeError, match="list_sessions is disabled"):
        data.list_sessions()
    assert other.name not in E.OPENED


def test_pooled_cache_key_differs_from_unit_level():
    assert E.INPUT_SPEC["pooling"] == "electrode" and set(E.INPUT_SPEC) - {"pooling"} == set(E.h1.INPUT_SPEC)
