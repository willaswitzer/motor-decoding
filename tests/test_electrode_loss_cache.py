"""Cache gate for item 16, electrode-level loss (experiments/electrode_loss.py; spec
docs/specs/electrode-loss-v1.md), run before any of its numbers is read.

Requests are rebuilt here, independently of the experiment script: monkey M day 0, the
Experiment A split and 0.5 Hz filter (100 units); the NWB file's 192 electrodes; electrode draws
round(f x 192) per draw, 10 per fraction, from default_rng(1616) consumed fraction by fraction;
units on a lost electrode lost; matched controls of the same count from default_rng(1617) in the
same order. Retrained models at 50% only: electrode and matched-unit draws 0-9, GRU and
Transformer, seeds 1-3 (120 models). Checked both ways:
  - every requested model is cached and loads;
  - every cached day-0 model of this experiment is one of the requests (no extras).
Read-only. Skipped only before the experiment has started.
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
from data import get_session, list_sessions
from decoders import active_units

SESSION_DIR = h1.MODELS / "ses-CO-20140203"
FRACS = [0.1, 0.25, 0.5, 0.75, 0.9]


def is_ours(sidecar):
    return json.loads(sidecar.read_text())["config"]["input"].get("unit_set", {}).get("experiment") == "electrode_loss"


OURS = [p for p in SESSION_DIR.glob("*.json") if is_ours(p)] if SESSION_DIR.exists() else []
pytestmark = pytest.mark.skipif(not OURS and not (REPO / "results" / "electrode_loss_draws.csv").exists(),
                                reason="the electrode-loss experiment has not started")


@pytest.fixture(scope="module")
def requests():
    from pynwb import NWBHDF5IO
    path = list_sessions().path[0]
    session = get_session(path)
    train, val, _ = split_trials(session["trial_ids"])
    pool = np.flatnonzero(active_units(session["spikes"], train, session["bin_size"], h1.MIN_RATE_HZ))
    with NWBHDF5IO(str(path), "r", load_namespaces=True) as io:
        labels = [str(x) for x in io.read().electrodes.to_dataframe()["label"]]
    assert len(labels) == 192 and len(pool) == 100
    elec = np.array([labels.index(str(session["unit_label"][u])) for u in pool])
    rng_e, rng_m = np.random.default_rng(1616), np.random.default_rng(1617)
    lost = {"electrode": {}, "matched unit": {}}
    for f in FRACS:
        lost["electrode"][f] = [np.flatnonzero(np.isin(elec, rng_e.choice(192, size=int(round(f * 192)), replace=False)))
                                for _ in range(10)]
    for f in FRACS:
        lost["matched unit"][f] = [rng_m.choice(100, size=len(x), replace=False) for x in lost["electrode"][f]]
    out = {}
    for loss in lost:
        for k in range(10):
            units = pool[np.setdiff1d(np.arange(100), lost[loss][0.5][k])]
            spec = {"kind": "surviving units", "loss": loss, "loss_frac": 0.5, "draw": k, "experiment": "electrode_loss"}
            for s in [1, 2, 3]:
                for label in ["GRU", "Transformer"]:
                    out[(loss, label, k, s)] = model_cache.cache_config(
                        h1.deep_decoder(label, s), {**h1.INPUT_SPEC, "unit_set": spec}, h1.target_spec(session),
                        "ses-CO-20140203", units, train, val)
    assert len(out) == 120
    return out


def test_every_requested_model_is_cached_and_loads(requests):
    for key, config in requests.items():
        path = model_cache.model_path(h1.MODELS, key[1], config)
        assert path.exists(), f"missing {key}: {path.name}"
        model_cache.load_model(path, config)


def test_no_extra_models_of_this_experiment(requests):
    wanted = {model_cache.model_path(h1.MODELS, key[1], c).with_suffix(".json").name for key, c in requests.items()}
    found = {p.name for p in OURS}
    assert found == wanted, f"extra: {sorted(found - wanted)[:5]}; missing: {sorted(wanted - found)[:5]}"
