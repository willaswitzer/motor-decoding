"""Cache gate for item 12, the dropout sweep (experiments/dropout_sweep.py; spec
docs/specs/dropout-sweep-v1.md), run before any of its numbers is read.

Requests are rebuilt here, independently of the experiment script: monkey M day 0, the Experiment A
split and 0.5 Hz filter (100 units), and the 92 units without the lower-rate member of each
duplicate pair (checks/unit_synchrony.json); GRU at hidden 256 with channel dropout 0.25 / 0.75 /
0.9, and corruption-augmented training (AugmentedGRUDecoder, max rate 0.5); seeds 1-5; unit set
{"kind": "all units", "experiment": "dropout_sweep"} (+ deduplicated, dropped_hash). 40 models.
  - the script's requests equal these (runs before training);
  - every requested model is cached and loads; no cached model of this experiment is extra
    (skipped only before the experiment has started).
Read-only.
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
from corruption_training import AugmentedGRUDecoder
from data import get_session, list_sessions
from decoders import active_units
from decoders.rnn import GRUDecoder

SESSION_DIR = h1.MODELS / "ses-CO-20140203"
LABELS = {"GRU+dropout0.25": 0.25, "GRU+dropout0.75": 0.75, "GRU+dropout0.9": 0.9, "GRU+augmented": None}


def is_ours(sidecar):
    return json.loads(sidecar.read_text())["config"]["input"].get("unit_set", {}).get("experiment") == "dropout_sweep"


OURS = [p for p in SESSION_DIR.glob("*.json") if is_ours(p)] if SESSION_DIR.exists() else []
started = pytest.mark.skipif(not OURS and not (REPO / "results" / "dropout_sweep_draws.csv").exists(),
                             reason="the dropout sweep has not started")


def decoder(label, seed):
    if LABELS[label] is None:
        return AugmentedGRUDecoder(max_rate=0.5, hidden=256, seed=seed)
    return GRUDecoder(hidden=256, unit_dropout=LABELS[label], seed=seed)


@pytest.fixture(scope="module")
def built():
    session = get_session(list_sessions().path[0])
    train, val, _ = split_trials(session["trial_ids"])
    keep = active_units(session["spikes"], train, session["bin_size"], 0.5)
    rates = session["spikes"][train].mean(0) / session["bin_size"]
    pairs = [q["units"] for q in json.loads((REPO / "checks" / "unit_synchrony.json").read_text())["flagged_pairs"]
             if q["flag"] == "duplicate"]
    drop = np.array(sorted({min(q, key=lambda u: rates[u]) for q in pairs}))
    dedup = keep.copy()
    dedup[drop] = False
    assert keep.sum() == 100 and dedup.sum() == 92
    pools = {"all units": (np.flatnonzero(keep), {"kind": "all units", "experiment": "dropout_sweep"}),
             "without duplicates (rule 13)": (np.flatnonzero(dedup),
                                              {"kind": "all units", "experiment": "dropout_sweep", "deduplicated": True,
                                               "dropped_hash": model_cache.index_hash(drop)})}
    out = {}
    for variant, (units, spec) in pools.items():
        for label in LABELS:
            for s in [1, 2, 3, 4, 5]:
                out[(variant, label, s)] = model_cache.cache_config(
                    decoder(label, s), {"smooth_sd_bins": 2.5, "min_rate_hz": 0.5, "unit_set": spec},
                    {"variables": ["vx", "vy"], "label_time": session["label_time"]}, "ses-CO-20140203",
                    units, train, val)
    assert len(out) == 40
    return session, out


def test_script_requests_equal_the_rebuilt_ones(built):
    import channel_loss_retrain as R
    import dropout_sweep
    session, rebuilt = built
    assert dropout_sweep.requests(R.setup(session), session) == rebuilt


@started
def test_every_requested_model_is_cached_and_loads(built):
    for key, config in built[1].items():
        path = model_cache.model_path(h1.MODELS, key[1], config)
        assert path.exists(), f"missing {key}: {path.name}"
        model_cache.load_model(path, config)


@started
def test_no_extra_models_of_this_experiment(built):
    wanted = {model_cache.model_path(h1.MODELS, key[1], c).with_suffix(".json").name for key, c in built[1].items()}
    found = {p.name for p in OURS}
    assert found == wanted, f"extra: {sorted(found - wanted)[:5]}; missing: {sorted(wanted - found)[:5]}"
