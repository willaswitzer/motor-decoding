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
N_MIGRATED_MODELS = 24          # 4 deep decoders x seeds 0-5


@pytest.fixture(scope="module")
def day0():
    """(session, keep, train, val) for day 0, as channel_loss_random.run builds them."""
    session = get_session(list_sessions().path[0])
    train, val, test = split_trials(session["trial_ids"])
    keep = active_units(session["spikes"], train, session["bin_size"], experiment.MIN_RATE_HZ)
    return session, keep, train, val


def migrated_sidecars():
    return sorted((experiment.MODELS / SESSION_DIR).glob("*.json"))


def test_get_model_requests_every_migrated_model(day0):
    session, keep, train, val = day0
    sidecars = migrated_sidecars()
    by_source = {}
    for sidecar_path in sidecars:
        stored = json.loads(sidecar_path.read_text())
        label = sidecar_path.stem.rsplit("_", 1)[0]
        seed = stored["config"]["seed"]
        requested = experiment.deep_cache_config(label, seed, keep, train, val, session)

        # Same key, so get_model finds this file; and the stored model loads.
        assert model_cache.cache_key(requested) == stored["key"], sidecar_path.name
        assert model_cache.model_path(experiment.MODELS, label, requested) == sidecar_path.with_suffix(".pt")
        model_cache.load_model(sidecar_path.with_suffix(".pt"), requested)
        source = stored["config"]["source"]
        by_source[source] = by_source.get(source, 0) + 1
    print(f"\nmigrated models matched and loaded: {len(sidecars)}; by trained source: {by_source}")
    assert len(sidecars) == N_MIGRATED_MODELS


def test_request_that_differs_from_the_stored_model_raises(day0):
    session, keep, train, val = day0
    plain_request = experiment.deep_cache_config("GRU", 1, keep, train, val, session)
    plain_path = model_cache.model_path(experiment.MODELS, "GRU", plain_request)
    # The dropout-trained GRU's request, pointed at the plain GRU's file.
    dropout_request = experiment.deep_cache_config("GRU+dropout", 1, keep, train, val, session)
    with pytest.raises(ValueError, match="refusing to load"):
        model_cache.load_model(plain_path, dropout_request)
