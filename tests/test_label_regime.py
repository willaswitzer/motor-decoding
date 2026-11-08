"""Gates for the label regime (when velocity/position are sampled within a bin).

Bin-center labels let each bin use up to 10 ms of spikes after its labeled time
(decision log, item 31); bin-end labels do not. The two regimes must never mix: every
logged row records its regime, results readers refuse mixed or stale regimes, and a
bin-center model can never load for a bin-end request.

Usage:  python -m pytest tests/test_label_regime.py -v -s
"""
import csv
import json
import sys
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "experiments"))
sys.path.insert(0, str(REPO))
import channel_loss_random as experiment
import common
import model_cache
from decoders.rnn import GRUDecoder

INPUT_SPEC = {"smooth_sd_bins": 2.5, "min_rate_hz": 0.5}


def write_rows(path, label_times):
    """A results file with one row per label regime given (None = no params, as in rows
    logged before the regime was recorded)."""
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=common.FIELDS)
        writer.writeheader()
        for index, label_time in enumerate(label_times):
            params = ""
            if label_time is not None:
                params = json.dumps({"label_time": label_time})
            writer.writerow({"experiment": "test", "decoder": "GRU", "seed": index, "r2": 0.5,
                             "params": params})


def test_target_spec_names_every_regime_but_bin_center():
    assert experiment.target_spec({}) == {"variables": ["vx", "vy"]}
    assert experiment.target_spec({"label_time": "bin_center"}) == {"variables": ["vx", "vy"]}
    assert experiment.target_spec({"label_time": "bin_end"}) == {"variables": ["vx", "vy"], "label_time": "bin_end"}


def test_bin_center_model_never_loads_for_a_bin_end_request(tmp_path):
    rng = np.random.default_rng(1)
    spikes = rng.poisson(1.0, size=(1500, 12)).astype(np.float32)
    velocity = rng.normal(size=(1500, 2)).astype(np.float32)
    train = np.zeros(1500, bool)
    train[:1000] = True
    val = np.zeros(1500, bool)
    val[1000:1250] = True
    decoder = GRUDecoder(hidden=8, max_epochs=1, seed=1)
    center = model_cache.cache_config(decoder, INPUT_SPEC, experiment.target_spec({"label_time": "bin_center"}),
                                      "ses-test", np.arange(12), train, val)
    end = model_cache.cache_config(decoder, INPUT_SPEC, experiment.target_spec({"label_time": "bin_end"}),
                                   "ses-test", np.arange(12), train, val)
    print(f"\nbin-center key {model_cache.cache_key(center)}, bin-end key {model_cache.cache_key(end)}")
    assert model_cache.cache_key(center) != model_cache.cache_key(end)

    model, path, trained = model_cache.get_or_train("GRU", center, lambda: decoder.fit(spikes, velocity, train, val), tmp_path)
    with pytest.raises(ValueError, match="refusing to load"):
        model_cache.load_model(path, end)


def test_logged_rows_record_the_label_regime(tmp_path, monkeypatch):
    monkeypatch.setattr(common, "RESULTS", tmp_path / "results.csv")
    common.log_result({"experiment": "test", "decoder": "GRU", "r2": 0.5, "params": json.dumps({"n_draws": 10})})
    common.log_result({"experiment": "test", "decoder": "GRU", "r2": 0.5})
    with open(tmp_path / "results.csv") as f:
        rows = list(csv.DictReader(f))
    for row in rows:
        print(f"\nlogged params: {row['params']}")
        assert json.loads(row["params"])["label_time"] == common.current_label_time()
    assert json.loads(rows[0]["params"])["n_draws"] == 10


def test_reader_refuses_mixed_regimes(tmp_path):
    path = tmp_path / "results.csv"
    write_rows(path, [None, "bin_end"])
    with pytest.raises(ValueError, match="mixes label regimes"):
        common.read_results(path)


def test_reader_refuses_rows_from_another_regime_than_data_py(tmp_path, monkeypatch):
    path = tmp_path / "results.csv"
    write_rows(path, [None, "bin_center"])
    monkeypatch.setattr(common, "current_label_time", lambda: "bin_end")
    with pytest.raises(ValueError, match="now produces bin_end"):
        common.read_results(path)


def test_reader_accepts_a_single_current_regime(tmp_path, monkeypatch):
    path = tmp_path / "results.csv"
    write_rows(path, ["bin_end", "bin_end"])
    monkeypatch.setattr(common, "current_label_time", lambda: "bin_end")
    assert len(common.read_results(path)) == 2
