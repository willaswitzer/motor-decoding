"""Cache gate for Experiment F (experiments/interpretability.py), run before any F number is
read (CLAUDE.md; manifest rule 12 covers the suite after training).

Requests are rebuilt here, independently of the experiment script: monkey M day 0, the
Experiment A split, the 0.5 Hz filter; rule 13 drops the lower-rate member of each duplicate
pair in checks/unit_synchrony.json (92 of 100 units). Checked both ways:
  - every model F needs is cached and loads: GRU, GRU+dropout and Transformer seeds 1-5 on all
    units (Experiment A / channel_loss_random's models), and GRU and GRU+dropout seeds 1-5 on
    the 92 deduplicated units (F's rule-13 models);
  - every cached day-0 model marked as F's deduplicated set is one of those 10 (no extras).
Read-only. Skipped only before F has started (no F model cached and no F result written).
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

SEEDS = [1, 2, 3, 4, 5]
SESSION_DIR = h1.MODELS / "ses-CO-20140203"


def is_f_dedup(sidecar):
    unit_set = json.loads(sidecar.read_text())["config"]["input"].get("unit_set", {})
    return unit_set.get("experiment") == "interpretability"


F_SIDECARS = [p for p in SESSION_DIR.glob("*.json") if is_f_dedup(p)] if SESSION_DIR.exists() else []
pytestmark = pytest.mark.skipif(not F_SIDECARS and not (REPO / "results" / "interpretability_probes.csv").exists(),
                                reason="Experiment F has not started")


@pytest.fixture(scope="module")
def requests():
    session = get_session(list_sessions().path[0])
    train, val, _ = split_trials(session["trial_ids"])
    keep = active_units(session["spikes"], train, session["bin_size"], h1.MIN_RATE_HZ)
    rates = session["spikes"][train].mean(0) / session["bin_size"]
    pairs = [p["units"] for p in json.loads((REPO / "checks" / "unit_synchrony.json").read_text())["flagged_pairs"]
             if p["flag"] == "duplicate"]
    drop = sorted({min(p, key=lambda u: rates[u]) for p in pairs})
    dedup = keep.copy()
    dedup[drop] = False
    assert keep.sum() == 100 and dedup.sum() == 92
    unit_set = {"kind": "all units", "deduplicated": True, "dropped_hash": model_cache.index_hash(np.array(drop)),
                "experiment": "interpretability"}
    session_dir = session["session"].split("_")[1]
    out = {}
    for label in ["GRU", "GRU+dropout", "Transformer"]:
        for s in SEEDS:
            out[("all", label, s)] = h1.deep_cache_config(label, s, keep, train, val, session)
    for label in ["GRU", "GRU+dropout"]:
        for s in SEEDS:
            out[("dedup", label, s)] = model_cache.cache_config(
                h1.deep_decoder(label, s), {**h1.INPUT_SPEC, "unit_set": unit_set}, h1.target_spec(session),
                session_dir, dedup, train, val)
    return out


def test_every_needed_model_is_cached_and_loads(requests):
    for (variant, label, s), config in requests.items():
        path = model_cache.model_path(h1.MODELS, label, config)
        assert path.exists(), f"missing {variant} {label} seed {s}: {path.name}"
        model_cache.load_model(path, config)


def test_no_extra_f_models(requests):
    wanted = {model_cache.model_path(h1.MODELS, label, c).with_suffix(".json").name
              for (variant, label, _), c in requests.items() if variant == "dedup"}
    found = {p.name for p in F_SIDECARS}
    assert found == wanted, f"extra: {sorted(found - wanted)}; missing: {sorted(wanted - found)}"
