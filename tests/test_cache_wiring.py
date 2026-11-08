"""Gates for the cache wiring: the experiments' get_model requests exactly the migrated
models, and a request that differs from a stored model is refused.

Uses the real model cache (models/ses-CO-20140203) and day 0 prepared exactly as
channel_loss_random.run prepares it. Read-only: nothing is written to models/.

Usage:  python -m pytest tests/test_cache_wiring.py -v -s
"""
import json
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "experiments"))
sys.path.insert(0, str(REPO))
import channel_loss_random as experiment
import model_cache
from common import split_trials
from data import get_session, list_sessions
from decoders import active_units

SESSION_DIR = "ses-CO-20140203"


@pytest.fixture(scope="module")
def day0():
    """(session, keep, train, val) for day 0, as channel_loss_random.run builds them."""
    session = get_session(list_sessions().path[0])
    train, val, test = split_trials(session["trial_ids"])
    keep = active_units(session["spikes"], train, session["bin_size"], experiment.MIN_RATE_HZ)
    return session, keep, train, val


def migrated_sidecars():
    return sorted((experiment.MODELS / SESSION_DIR).glob("*.json"))


def test_every_cached_model_is_the_one_its_experiment_requests(day0):
    """For every cached model: the configuration its experiment would request now (decoder
    settings from CONFIG, seed, kept units, train/val masks, target spec from the session's
    label regime, and the input spec it was trained on: smoothed for channel_loss_random,
    raw for raw_input_sensitivity) has the stored key and path, and the model loads."""
    session, keep, train, val = day0
    sidecars = migrated_sidecars()
    by_input_and_source = {}
    for sidecar_path in sidecars:
        stored = json.loads(sidecar_path.read_text())
        label = sidecar_path.stem.rsplit("_", 1)[0]
        seed = stored["config"]["seed"]
        input_spec = stored["config"]["input"]
        requested = model_cache.cache_config(experiment.deep_decoder(label, seed), input_spec,
                                             experiment.target_spec(session), SESSION_DIR, keep, train, val)
        if input_spec == experiment.INPUT_SPEC:
            # The smoothed models are what get_model itself requests.
            assert requested == experiment.deep_cache_config(label, seed, keep, train, val, session)

        assert model_cache.cache_key(requested) == stored["key"], sidecar_path.name
        assert model_cache.model_path(experiment.MODELS, label, requested) == sidecar_path.with_suffix(".pt")
        model_cache.load_model(sidecar_path.with_suffix(".pt"), requested)
        group = (f"smooth_sd_bins {input_spec['smooth_sd_bins']}", stored["config"]["source"])
        by_input_and_source[group] = by_input_and_source.get(group, 0) + 1
    print(f"\ncached models matched and loaded: {len(sidecars)}; by input and trained source: {by_input_and_source}")
    assert len(sidecars) > 0


def test_request_that_differs_from_the_stored_model_raises(day0):
    session, keep, train, val = day0
    plain_request = experiment.deep_cache_config("GRU", 1, keep, train, val, session)
    plain_path = model_cache.model_path(experiment.MODELS, "GRU", plain_request)
    # The dropout-trained GRU's request, pointed at the plain GRU's file.
    dropout_request = experiment.deep_cache_config("GRU+dropout", 1, keep, train, val, session)
    with pytest.raises(ValueError, match="refusing to load"):
        model_cache.load_model(plain_path, dropout_request)
