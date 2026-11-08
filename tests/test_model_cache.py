"""Gates for the model cache (experiments/model_cache.py): a cached model is never loaded
for a run that asks for a different one.

Every field that changes the trained model must change the key (so a different
configuration trains its own model), the stored configuration is checked again at load,
and a decoder-source change is refused unless docs/source-overrides.json accepts it.

Usage:  python -m pytest tests/test_model_cache.py -v -s
"""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

# The tests import the experiments' modules and the decoders package from the repo.
REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "experiments"))
sys.path.insert(0, str(REPO))
import model_cache
from decoders.rnn import GRUDecoder

SEED = 1
N_BINS = 1500
N_UNITS = 12
INPUT_SPEC = {"smooth_sd_bins": 2.5, "min_rate_hz": 0.5}
TARGET_SPEC = {"variables": ["vx", "vy"]}
SIX_OUTPUTS = {"variables": ["px", "py", "vx", "vy", "ax", "ay"]}
SESSION = "ses-test"


def make_masks():
    """Train on the first 1000 bins, validate on the next 250."""
    train = np.zeros(N_BINS, bool)
    train[:1000] = True
    val = np.zeros(N_BINS, bool)
    val[1000:1250] = True
    return train, val


def make_data():
    rng = np.random.default_rng(SEED)
    spikes = rng.poisson(1.0, size=(N_BINS, N_UNITS)).astype(np.float32)
    velocity = rng.normal(size=(N_BINS, 2)).astype(np.float32)
    return spikes, velocity


def key_for(decoder=None, input_spec=INPUT_SPEC, target_spec=TARGET_SPEC,
            kept_units=None, train=None, val=None):
    """Cache key with every field at its default unless overridden."""
    if decoder is None:
        decoder = GRUDecoder(hidden=8, unit_dropout=0.5, seed=SEED)
    if kept_units is None:
        kept_units = np.arange(N_UNITS)
    default_train, default_val = make_masks()
    if train is None:
        train = default_train
    if val is None:
        val = default_val
    config = model_cache.cache_config(decoder, input_spec, target_spec, SESSION, kept_units,
                                      train, val)
    return model_cache.cache_key(config)


def test_every_model_changing_field_changes_the_key():
    base = key_for()
    train, val = make_masks()
    train_ten_percent = train.copy()
    train_ten_percent[100:] = False
    other_val_fold = np.zeros(N_BINS, bool)
    other_val_fold[1250:] = True

    changed = {
        "dropout rate 0.25": key_for(decoder=GRUDecoder(hidden=8, unit_dropout=0.25, seed=SEED)),
        "hidden size 16": key_for(decoder=GRUDecoder(hidden=16, unit_dropout=0.5, seed=SEED)),
        "seed 2": key_for(decoder=GRUDecoder(hidden=8, unit_dropout=0.5, seed=2)),
        "max epochs 10": key_for(decoder=GRUDecoder(hidden=8, unit_dropout=0.5, seed=SEED, max_epochs=10)),
        "raw input": key_for(input_spec=dict(INPUT_SPEC, smooth_sd_bins=0)),
        "6-output target": key_for(target_spec=SIX_OUTPUTS),
        "different units": key_for(kept_units=np.arange(1, N_UNITS + 1)),
        "different train mask": key_for(train=train_ten_percent),
        "different val mask": key_for(val=other_val_fold),
    }
    print()
    for name, key in changed.items():
        print(f"{name}: key {key} (base {base})")
        assert key != base, name


def test_same_selection_gives_the_same_key():
    train, val = make_masks()
    assert key_for() == key_for()
    # A mask and its index form describe the same training data.
    assert key_for(train=np.flatnonzero(train)) == key_for()


def test_source_fingerprint_is_not_in_the_key():
    decoder = GRUDecoder(hidden=8, unit_dropout=0.5, seed=SEED)
    train, val = make_masks()
    config = model_cache.cache_config(decoder, INPUT_SPEC, TARGET_SPEC, SESSION,
                                      np.arange(N_UNITS), train, val)
    assert model_cache.cache_key(dict(config, source="othersource0")) == model_cache.cache_key(config)


@pytest.fixture
def cached_model(tmp_path):
    """One small model trained and cached in a temp directory: (config, path, tmp_path)."""
    spikes, velocity = make_data()
    train, val = make_masks()
    decoder = GRUDecoder(hidden=8, max_epochs=1, unit_dropout=0.5, seed=SEED)
    config = model_cache.cache_config(decoder, INPUT_SPEC, TARGET_SPEC, SESSION,
                                      np.arange(N_UNITS), train, val)

    def train_model():
        return decoder.fit(spikes, velocity, train, val)

    model, path, trained = model_cache.get_or_train("GRU+dropout", config, train_model, tmp_path)
    assert trained
    return config, path, tmp_path


def test_cache_hit_does_not_train(cached_model):
    config, path, directory = cached_model

    def must_not_train():
        raise AssertionError("a cache hit must not train")

    model, hit_path, trained = model_cache.get_or_train("GRU+dropout", config, must_not_train, directory)
    sidecar = json.loads(path.with_suffix(".json").read_text())
    print(f"\nhit: {hit_path.name}; sidecar torch {sidecar['torch']}, numpy {sidecar['numpy']}")
    assert not trained
    assert hit_path == path


def test_mismatched_config_raises_instead_of_loading(cached_model):
    config, path, directory = cached_model
    train, val = make_masks()
    other = model_cache.cache_config(GRUDecoder(hidden=8, max_epochs=1, unit_dropout=0.25, seed=SEED),
                                     INPUT_SPEC, TARGET_SPEC, SESSION, np.arange(N_UNITS), train, val)
    with pytest.raises(ValueError, match="refusing to load"):
        model_cache.load_model(path, other)


def test_source_change_needs_a_logged_override(cached_model):
    config, path, directory = cached_model
    new_source = dict(config, source="newsource000")
    ledger = directory / "overrides.json"

    with pytest.raises(ValueError, match="trained under decoder source"):
        model_cache.load_model(path, new_source, ledger)

    ledger.write_text(json.dumps([{"from_source": config["source"], "to_source": "newsource000",
                                   "reason": "test", "evidence": "test"}]))
    model_cache.load_model(path, new_source, ledger)


def test_sidecar_without_model_file_raises_instead_of_retraining(cached_model):
    config, path, directory = cached_model
    path.unlink()

    def must_not_train():
        raise AssertionError("a broken cache entry must not be retrained over")

    with pytest.raises(ValueError, match="has no model file"):
        model_cache.get_or_train("GRU+dropout", config, must_not_train, directory)


def test_model_file_without_sidecar_raises_instead_of_loading(cached_model):
    config, path, directory = cached_model
    path.with_suffix(".json").unlink()

    def must_not_train():
        raise AssertionError("a broken cache entry must not be retrained over")

    with pytest.raises(ValueError, match="has no sidecar"):
        model_cache.get_or_train("GRU+dropout", config, must_not_train, directory)
