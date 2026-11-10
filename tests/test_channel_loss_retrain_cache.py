"""Cache gate for the retrain-on-surviving-units experiment (experiments/channel_loss_retrain.py;
spec docs/specs/channel-loss-retrain-v1.md), run before any of its numbers is read.

Requests are rebuilt here, independently of the experiment script: monkey M day 0, the
Experiment A split and 0.5 Hz filter; draws from channel_loss_random's DRAW_SEED sequence over
the 100 units (and, for rule 13, over the 92 units without the lower-rate member of each
duplicate pair); grid c (50%: draws 0-9 x seeds 1-5; 10/25/75/90%: draws 0-2 x seeds 1-3; GRU and
Transformer; rule 13: 50% only, GRU). Checked both ways:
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
GRID = {0.5: (range(10), [1, 2, 3, 4, 5]), 0.1: (range(3), [1, 2, 3]), 0.25: (range(3), [1, 2, 3]),
        0.75: (range(3), [1, 2, 3]), 0.9: (range(3), [1, 2, 3])}


def is_ours(sidecar):
    return json.loads(sidecar.read_text())["config"]["input"].get("unit_set", {}).get("experiment") == "channel_loss_retrain"


OURS = [p for p in SESSION_DIR.glob("*.json") if is_ours(p)] if SESSION_DIR.exists() else []
pytestmark = pytest.mark.skipif(not OURS and not (REPO / "results" / "channel_loss_retrain_draws.csv").exists(),
                                reason="the retrain experiment has not started")


@pytest.fixture(scope="module")
def requests():
    session = get_session(list_sessions().path[0])
    train, val, _ = split_trials(session["trial_ids"])
    keep = active_units(session["spikes"], train, session["bin_size"], h1.MIN_RATE_HZ)
    rates = session["spikes"][train].mean(0) / session["bin_size"]
    pairs = [p["units"] for p in json.loads((REPO / "checks" / "unit_synchrony.json").read_text())["flagged_pairs"]
             if p["flag"] == "duplicate"]
    drop = sorted({min(p, key=lambda u: rates[u]) for p in pairs})
    pools = {"all": np.flatnonzero(keep), "dedup": np.setdiff1d(np.flatnonzero(keep), drop)}
    assert len(pools["all"]) == 100 and len(pools["dedup"]) == 92
    out = {}
    for variant, pool in pools.items():
        rng = np.random.default_rng(h1.DRAW_SEED)
        draws = {p: [rng.choice(len(pool), size=int(round(p * len(pool))), replace=False) for _ in range(h1.N_DRAWS)]
                 for p in h1.LOSS_FRACS}
        for p, (ks, seeds) in GRID.items():
            if variant == "dedup" and p != 0.5:
                continue
            for k in ks:
                units = pool[np.setdiff1d(np.arange(len(pool)), draws[p][k])]
                spec = {"kind": "surviving units", "loss_frac": p, "draw": k, "experiment": "channel_loss_retrain"}
                if variant == "dedup":
                    spec.update({"deduplicated": True, "dropped_hash": model_cache.index_hash(np.array(drop))})
                for s in seeds:
                    for label in (["GRU", "Transformer"] if variant == "all" else ["GRU"]):
                        out[(variant, label, p, k, s)] = model_cache.cache_config(
                            h1.deep_decoder(label, s), {**h1.INPUT_SPEC, "unit_set": spec}, h1.target_spec(session),
                            "ses-CO-20140203", units, train, val)
    assert len(out) == 100 + 72 + 50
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
