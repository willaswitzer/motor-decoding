"""Cache gate for Experiment E's blind day-0 prep (experiments/drift_day0.py): the electrode-pooled
day-0 models in models/ses-CO-20140203.

Requests are rebuilt here independently of drift_day0.py: the 192 electrode channels pooled from
day 0's units with np.add.at, the 0.5 Hz filter on the Experiment A training block, sizes from
results/drift_day0_selection.json. Checked both ways:
  - every model the prep needs is cached and loads: seed 0 at every size in each selection's
    val R² record, seeds 1-5 at the selected size, for GRU and Transformer;
  - each recorded selection val R² equals its seed-0 model's stored val_r2;
  - every cached model whose input spec says "pooling": "electrode" is one of those requests, except
    Experiment E's own models (marked "experiment": "drift"; tests/test_drift_cache.py).
Read-only: nothing is written to models/.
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
import electrode_loss
import model_cache
from common import split_trials
from data import DATA_DIR, get_session
from decoders import active_units
from decoders.rnn import GRUDecoder
from decoders.transformer import TransformerDecoder

SELECTION = REPO / "results" / "drift_day0_selection.json"
DAY0 = "ses-CO-20140203"
SEEDS = [1, 2, 3, 4, 5]
pytestmark = pytest.mark.skipif(not SELECTION.exists(), reason="E day-0 prep has not been run")


@pytest.fixture(scope="module")
def requests():
    path = DATA_DIR / f"sub-M_{DAY0}_behavior+ecephys.nwb"
    session = get_session(path)
    labels = electrode_loss.electrode_labels(path)
    column = np.array([labels.index(str(lab)) for lab in session["unit_label"]])
    pooled = np.zeros((session["spikes"].shape[0], len(labels)))
    np.add.at(pooled.T, column, session["spikes"].T)
    train, val, _ = split_trials(session["trial_ids"])
    keep = active_units(pooled, train, session["bin_size"], 0.5)
    selection = json.loads(SELECTION.read_text())
    assert selection["n_channels"] == int(keep.sum())
    input_spec = {"smooth_sd_bins": 2.5, "min_rate_hz": 0.5, "pooling": "electrode"}
    out = []
    for kind, make, size_key in [("GRU", GRUDecoder, "hidden"), ("Transformer", TransformerDecoder, "d_model")]:
        record = selection["deep"][kind]
        jobs = [(int(size), 0, float(v)) for size, v in record["val_r2"].items()]
        jobs += [(int(record["size"]), s, None) for s in SEEDS]
        for size, seed, val_r2 in jobs:
            decoder = make(**{**h1.CONFIG[kind], size_key: size}, unit_dropout=0.0, seed=seed)
            config = model_cache.cache_config(decoder, input_spec, h1.target_spec(session), DAY0, keep, train, val)
            out.append((kind, size, seed, val_r2, config, model_cache.model_path(h1.MODELS, kind, config)))
    return out


def test_every_needed_model_is_cached_and_loads(requests):
    assert len(requests) >= 16
    for kind, size, seed, val_r2, config, path in requests:
        assert path.exists(), f"missing {kind} size {size} seed {seed}"
        model = model_cache.load_model(path, config)
        if val_r2 is not None:
            assert float(model.val_r2) == val_r2, f"{kind} size {size}: logged {val_r2}, stored {model.val_r2}"


def test_every_pooled_model_is_requested(requests):
    wanted = {path.name for *_, path in requests}
    cached = set()
    for sidecar in (h1.MODELS / DAY0).glob("*.json"):
        spec = json.loads(sidecar.read_text())["config"]["input"]
        if spec.get("pooling") == "electrode" and spec.get("experiment") != "drift":   # E's own: test_drift_cache.py
            cached.add(sidecar.with_suffix(".pt").name)
    assert cached == wanted
