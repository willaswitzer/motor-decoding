"""Cache gate for the item 10 MLP control (experiments/mlp_control.py; spec docs/specs/mlp-control-v1.md).

Requests are rebuilt here, independently: monkey M day 0, the Experiment A split, the 0.5 Hz filter
(100 units) and the 92 units without the lower-rate member of each duplicate pair; MLPDecoder at the
widths in the committed selection file (seed 0 at every scored width, all units) and seeds 1-5 at the
selected width (all units and rule 13); unit set {"kind": "all units", "experiment": "mlp_control"}
(+ deduplicated, dropped_hash). Checked: the script's requests equal these; every request is cached
and loads; no cached MLP of this experiment is extra. Skipped until the training run has written
its selection file.
"""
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
from data import get_session, list_sessions
from decoders import active_units
from mlp_control import MLPDecoder

MODELS = REPO / "models"
SESSION_DIR = MODELS / "ses-CO-20140203"
SELECTION = REPO / "results" / "mlp_control_selection.json"
pytestmark = pytest.mark.skipif(not SELECTION.exists(), reason="the MLP control has not been trained")


def ours():
    return [p for p in SESSION_DIR.glob("MLP_*.json")
            if json.loads(p.read_text())["config"]["input"].get("unit_set", {}).get("experiment") == "mlp_control"]


@pytest.fixture(scope="module")
def rebuilt():
    sel = json.loads(SELECTION.read_text())
    session = get_session(list_sessions().path[0])
    train, val, _ = split_trials(session["trial_ids"])
    keep = active_units(session["spikes"], train, session["bin_size"], 0.5)
    rates = session["spikes"][train].mean(0) / session["bin_size"]
    pairs = [q["units"] for q in json.loads((REPO / "checks" / "unit_synchrony.json").read_text())["flagged_pairs"]
             if q["flag"] == "duplicate"]
    drop = np.array(sorted({min(q, key=lambda u: rates[u]) for q in pairs}))
    dedup = keep.copy()
    dedup[drop] = False
    target = {"variables": ["vx", "vy"], "label_time": session["label_time"]}
    specs = {"all units": (np.flatnonzero(keep), {"kind": "all units", "experiment": "mlp_control"}),
             "without duplicates (rule 13)": (np.flatnonzero(dedup), {"kind": "all units", "experiment": "mlp_control",
                                                                      "deduplicated": True,
                                                                      "dropped_hash": model_cache.index_hash(drop)})}

    def req(h, s, variant):
        units, spec = specs[variant]
        return model_cache.cache_config(MLPDecoder(hidden=h, seed=s), {"smooth_sd_bins": 2.5, "min_rate_hz": 0.5,
                                                                       "unit_set": spec},
                                        target, "ses-CO-20140203", units, train, val)
    out = {("all units", h, 0): req(h, 0, "all units") for h in sel["scored"]}
    for variant in specs:
        for s in [1, 2, 3, 4, 5]:
            out[(variant, sel["hidden"], s)] = req(sel["hidden"], s, variant)
    return out, sel, session


def test_script_requests_equal_the_rebuilt_ones(rebuilt):
    import channel_loss_retrain as R
    import mlp_control
    out, sel, session = rebuilt
    assert mlp_control.requests(R.setup(session), session, sel) == out


def test_every_request_is_cached_and_loads(rebuilt):
    for key, config in rebuilt[0].items():
        path = model_cache.model_path(MODELS, "MLP", config)
        assert path.exists(), f"missing {key}"
        model_cache.load_model(path, config)


def test_no_extra_mlp_models(rebuilt):
    wanted = {model_cache.model_path(MODELS, "MLP", c).with_suffix(".json") for c in rebuilt[0].values()}
    assert set(ours()) == wanted
