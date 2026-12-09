"""Cache gate for Experiment E-C's day-0 prep (experiments/drift_c.py --day0-train; spec
docs/specs/experiment-e-c-v1.md): monkey C's day 0 (2013-10-03), models marked "experiment": "drift_c_day0".

Requests are rebuilt here independently of drift_c.py: M1 units only (C's day 0 records only M1), pooled per
electrode with np.add.at over the NWB electrodes table's labels; the 0.5 Hz filter on the Experiment A
training block; sizes from results/drift_c_day0_selection.json. Checked both ways:
  - seed 0 at every scored size and seeds 1-5 at the selected size, for GRU and Transformer, are cached and
    load, and each seed-0 model's stored val_r2 equals the recorded selection score;
  - every cached model marked "drift_c_day0" is one of those requests.
Read-only.  Usage:  python -m pytest tests/test_drift_c_day0_cache.py -v -s
"""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "experiments"))
sys.path.insert(0, str(REPO))
import channel_loss_random as h1
import model_cache
from common import split_trials
from data import get_session
from decoders import active_units
from decoders.rnn import GRUDecoder
from decoders.transformer import TransformerDecoder

PREP = REPO / "results" / "drift_c_day0_selection.json"
DAY0_PATH = REPO / "data" / "sub-C" / "sub-C_ses-CO-20131003_behavior+ecephys.nwb"
DAY0_DIR = "sub-C_ses-CO-20131003"
SPEC = {"smooth_sd_bins": 2.5, "min_rate_hz": 0.5, "pooling": "electrode", "subject": "C",
        "experiment": "drift_c_day0"}

pytestmark = pytest.mark.skipif(not PREP.exists(), reason="E-C's day-0 prep has not been trained")


def m1_channels(path, session, drop):
    from pynwb import NWBHDF5IO
    with NWBHDF5IO(str(path), "r", load_namespaces=True) as io:
        electrodes = io.read().electrodes.to_dataframe()
    labels = []
    for label, group in zip(electrodes["label"], electrodes["group_name"]):
        if str(group).endswith("M1"):
            labels.append(str(label))
    units = []
    for u in range(session["spikes"].shape[1]):
        if str(session["unit_array"][u]) == "M1" and u not in drop:
            units.append(u)
    columns = []
    for u in units:
        columns.append(labels.index(str(session["unit_label"][u])))
    column = np.array(columns, dtype=int)
    pooled = np.zeros((session["spikes"].shape[0], len(labels)))
    np.add.at(pooled.T, column, session["spikes"][:, units].T)
    train, val, _ = split_trials(session["trial_ids"])
    return active_units(pooled, train, session["bin_size"], h1.MIN_RATE_HZ), train, val


def make(kind, size, seed):
    if kind == "GRU":
        return GRUDecoder(**{**h1.CONFIG["GRU"], "hidden": size}, unit_dropout=0.0, seed=seed)
    return TransformerDecoder(**{**h1.CONFIG["Transformer"], "d_model": size}, unit_dropout=0.0, seed=seed)


@pytest.fixture(scope="module")
def expected():
    prep = json.loads(PREP.read_text())
    session = get_session(DAY0_PATH)
    keep, train, val = m1_channels(DAY0_PATH, session, [])
    assert int(keep.sum()) == prep["n_channels"]
    out = {}
    for kind in ["GRU", "Transformer"]:
        for size in prep["deep"][kind]["val_r2"]:
            req = model_cache.cache_config(make(kind, int(size), 0), SPEC, h1.target_spec(session), DAY0_DIR, keep,
                                           train, val)
            out[(kind, model_cache.cache_key(req))] = (req, f"selection {kind} {size}", prep["deep"][kind]["val_r2"][size])
        chosen = int(prep["deep"][kind]["size"])
        for seed in [1, 2, 3, 4, 5]:
            req = model_cache.cache_config(make(kind, chosen, seed), SPEC, h1.target_spec(session), DAY0_DIR, keep,
                                           train, val)
            out[(kind, model_cache.cache_key(req))] = (req, f"{kind} seed {seed}", None)
    return out


def test_every_needed_day0_model_is_cached_and_loads(expected):
    for (label, key), (request, what, val_r2) in expected.items():
        path = model_cache.model_path(h1.MODELS, label, request)
        assert path.exists(), f"missing: {what}"
        model = model_cache.load_model(path, request)
        if val_r2 is not None:
            assert abs(float(model.val_r2) - float(val_r2)) <= 1e-9, what
    assert len(expected) > 0
    print(f"\n{len(expected)} E-C day-0 models cached and loaded")


def test_every_drift_c_day0_model_is_requested(expected):
    wanted = set()
    for (label, key) in expected:
        wanted.add(f"{label}_{key}.json")
    cached = set()
    for sidecar in h1.MODELS.glob("*/*.json"):
        if json.loads(sidecar.read_text())["config"]["input"].get("experiment") == "drift_c_day0":
            assert sidecar.parent.name == DAY0_DIR, sidecar
            cached.add(sidecar.name)
    assert cached == wanted, (sorted(cached - wanted)[:5], sorted(wanted - cached)[:5])
