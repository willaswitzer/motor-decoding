"""Cache gate for the retrain replication on monkeys C and T (experiments/replication_retrain.py;
spec docs/specs/replication-retrain-v1.md), run before any of its numbers is read.

Requests are rebuilt here, independently of the experiment script: item 15's sessions
(checks/item15_session_selection.json), each session's Experiment A split and 0.5 Hz filter; for
rule 13, every unit but the highest training-rate one in each connected cluster of duplicate pairs
(checks/unit_synchrony_item15.json); item 15's selected sizes (results/replication.csv); draws
default_rng(1234) consumed fraction by fraction (0.1, 0.25, 0.5, 0.75, 0.9; 10 each), the 50% draws
used; survivors = the pool minus the draw. Models: all units GRU and Transformer, rule 13 GRU only,
draws 0-9, seeds 1-3 (180). Checked: the script's requests equal these (runs before training);
every request is cached and loads; no cached model of this experiment is extra (skipped only
before the experiment has started). Read-only.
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
import model_cache
from common import split_trials
from data import get_session
from decoders import active_units
from decoders.rnn import GRUDecoder
from decoders.transformer import TransformerDecoder

MODELS = REPO / "models"
SESSIONS = {"sub-C": "ses-CO-20131003", "sub-T": "ses-CO-20130821"}
FRACS = [0.1, 0.25, 0.5, 0.75, 0.9]


def is_ours(sidecar):
    return json.loads(sidecar.read_text())["config"]["input"].get("unit_set", {}).get("experiment") == "replication_retrain"


OURS = [p for s in SESSIONS.values() if (MODELS / s).exists() for p in (MODELS / s).glob("*.json") if is_ours(p)]
started = pytest.mark.skipif(not OURS and not (REPO / "results" / "replication_retrain_draws.csv").exists(),
                             reason="the retrain replication has not started")


def drop_units(pairs, rates):
    groups = []
    for a, b in pairs:
        hit = [g for g in groups if a in g or b in g]
        merged = set([a, b]).union(*hit) if hit else {a, b}
        groups = [g for g in groups if g not in hit] + [merged]
    return sorted(u for g in groups for u in g if u != max(g, key=lambda x: rates[x]))


@pytest.fixture(scope="module")
def rebuilt():
    selection = json.loads((REPO / "checks" / "item15_session_selection.json").read_text())
    synchrony = json.loads((REPO / "checks" / "unit_synchrony_item15.json").read_text())
    with open(REPO / "results" / "replication.csv") as f:
        rep_rows = list(csv.DictReader(f))
    out = {}
    for sub, session_dir in SESSIONS.items():
        session = get_session(REPO / "data" / selection[sub]["chosen"]["file"])
        train, val, _ = split_trials(session["trial_ids"])
        keep = active_units(session["spikes"], train, session["bin_size"], 0.5)
        rates = session["spikes"][train].mean(0) / session["bin_size"]
        drop = drop_units([p["units"] for p in synchrony[sub]["flagged_pairs"] if p["flag"] == "duplicate"], rates)
        dedup = keep.copy()
        dedup[drop] = False
        sizes = {k: int(float(r["value"])) for r in rep_rows for k in ["GRU", "Transformer"]
                 if r["monkey"] == sub and r["variant"] == "all units" and r["quantity"] == f"selection {k}"}
        target = {"variables": ["vx", "vy"], "label_time": session["label_time"]}
        for variant, mask, labels in [("all units", keep, ["GRU", "Transformer"]),
                                      ("without duplicates (rule 13)", dedup, ["GRU"])]:
            pool = np.flatnonzero(mask)
            rng = np.random.default_rng(1234)
            draws = {f: [rng.choice(len(pool), size=int(round(f * len(pool))), replace=False) for _ in range(10)] for f in FRACS}
            for k in range(10):
                units = pool[np.setdiff1d(np.arange(len(pool)), draws[0.5][k])]
                spec = {"kind": "surviving units", "loss_frac": 0.5, "draw": k, "experiment": "replication_retrain",
                        "monkey": sub}
                if variant != "all units":
                    spec.update({"deduplicated": True, "dropped_hash": model_cache.index_hash(np.array(drop))})
                for label in labels:
                    for s in [1, 2, 3]:
                        decoder = (GRUDecoder(hidden=sizes["GRU"], unit_dropout=0.0, seed=s) if label == "GRU" else
                                   TransformerDecoder(d_model=sizes["Transformer"], max_epochs=100, unit_dropout=0.0, seed=s))
                        out[(sub, variant, label, k, s)] = model_cache.cache_config(
                            decoder, {"smooth_sd_bins": 2.5, "min_rate_hz": 0.5, "unit_set": spec}, target, session_dir,
                            units, train, val)
    assert len(out) == 180
    return out


def test_script_requests_equal_the_rebuilt_ones(rebuilt):
    import replication_retrain
    assert replication_retrain.requests() == rebuilt


@started
def test_every_requested_model_is_cached_and_loads(rebuilt):
    for key, config in rebuilt.items():
        path = model_cache.model_path(MODELS, key[2], config)
        assert path.exists(), f"missing {key}: {path.name}"
        model_cache.load_model(path, config)


@started
def test_no_extra_models_of_this_experiment(rebuilt):
    wanted = {model_cache.model_path(MODELS, key[2], c).with_suffix(".json") for key, c in rebuilt.items()}
    found = set(OURS)
    assert found == wanted, f"extra: {sorted(found - wanted)[:5]}; missing: {sorted(wanted - found)[:5]}"
