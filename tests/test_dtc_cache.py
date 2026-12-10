"""Cache gate for Experiment D-TC (experiments/dtc.py; spec docs/specs/dtc-h1-threshold-crossings-v1.md):
the models in models/dtc-m2-20201020-Run1.

Requests are rebuilt here, not taken from dtc.py's own request code: the kept channels are the 0.5 Hz
filter on the Experiment A training bins (common.split_trials) minus, for the without-duplicates run,
the channels listed in checks/unit_synchrony_falcon_m2.json ("dropped_channels"); decoder sizes come
from results/dtc_selection.json. Only the session loader is shared with dtc.py. Checked both ways:
  - every cached model is one D-TC requests (key, path, and it loads);
  - every model the spec needs is cached: seed-0 selection models at every scored size (all channels),
    and per variant seeds 1-5 of GRU, GRU+dropout, Transformer and Transformer+dropout (2 x 20 = 40);
  - each logged selection validation R² equals its seed-0 model's stored val_r2.
D-TC v2 (experiments/dtc_v2.py) adds Run2's models (descriptive line) in models/dtc-m2-20201020-Run2, checked
the same way from results/dtc_v2_run2_selection.json (skipped until Run2 has been trained); v2 adds no Run1 model.
Read-only: nothing is written to models/.

Usage:  python -m pytest tests/test_dtc_cache.py -v -s
"""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "experiments"))
sys.path.insert(0, str(REPO))

SELECTION = REPO / "results" / "dtc_selection.json"
SESSION_DIR = "dtc-m2-20201020-Run1"
TARGET_SPEC = {"variables": ["finger_vel/index", "finger_vel/mrs"], "source": "falcon_challenge.load_nwb (m2)",
               "label_time": "bin_start"}
SEEDS = [1, 2, 3, 4, 5]
EXPECTED_PER_VARIANT = 20

RUN2 = {"selection": REPO / "results" / "dtc_v2_run2_selection.json", "session_dir": "dtc-m2-20201020-Run2",
        "file": Path.home() / "falcon-challenge" / "data" / "m2" / "held_in_calib"
                / "sub-MonkeyN-held-in-calib_ses-2020-10-20-Run2_behavior+ecephys.nwb",
        "expected": {"bins": 15543, "channels": 96, "trials": 245}}

pytestmark = pytest.mark.skipif(not SELECTION.exists(), reason="D-TC has not been run")


def requests(run=None):
    import channel_loss_random as h1
    import dtc
    import model_cache
    from common import split_trials
    from decoders import active_units
    from decoders.rnn import GRUDecoder
    from decoders.transformer import TransformerDecoder

    selection_path, session_dir = SELECTION, SESSION_DIR
    if run == "Run2":
        selection_path, session_dir = RUN2["selection"], RUN2["session_dir"]
    sel = json.loads(selection_path.read_text())
    session = dtc.load_session() if run is None else dtc.load_session(RUN2["file"], RUN2["expected"], session_dir)
    train, val, _ = split_trials(session["trial_ids"])
    base = active_units(session["spikes"], train, session["bin_size"], h1.MIN_RATE_HZ)
    drop = json.loads((REPO / "checks" / "unit_synchrony_falcon_m2.json").read_text())["dropped_channels"]

    def config(kind, size, seed, dropout, keep):
        settings = {**h1.CONFIG[kind], ("hidden" if kind == "GRU" else "d_model"): size}
        make = GRUDecoder if kind == "GRU" else TransformerDecoder
        decoder = make(**settings, unit_dropout=dropout, seed=seed)
        label = kind + ("+dropout" if dropout else "")
        cfg = model_cache.cache_config(decoder, h1.INPUT_SPEC, TARGET_SPEC, session_dir, keep, train, val)
        return label, cfg

    out = {"selection": [], "all channels": [], "without duplicates (rule 13)": []}
    for kind in ["GRU", "Transformer"]:
        for size in sel["selection"][kind]["val_r2_by_size"]:
            out["selection"].append((kind, int(size), config(kind, int(size), 0, 0.0, base)))
    for variant in ["all channels", "without duplicates (rule 13)"]:
        keep = base.copy()
        if variant != "all channels":
            keep[drop] = False
        for kind in ["GRU", "Transformer"]:
            for dropout in [0.0, h1.TRAIN_DROPOUT]:
                for s in SEEDS:
                    out[variant].append(config(kind, sel["settings"][kind], s, dropout, keep))
    return sel, out


def both_ways(run=None):
    import channel_loss_random as h1
    import model_cache
    sel, req = requests(run)
    session_dir = SESSION_DIR if run is None else RUN2["session_dir"]
    directory = h1.MODELS
    wanted = {}
    for kind, size, (label, cfg) in req["selection"]:
        wanted[model_cache.model_path(directory, label, cfg)] = (label, cfg)
    for variant in ["all channels", "without duplicates (rule 13)"]:
        assert len(req[variant]) == EXPECTED_PER_VARIANT
        for label, cfg in req[variant]:
            wanted[model_cache.model_path(directory, label, cfg)] = (label, cfg)
    cached = sorted((directory / session_dir).glob("*.pt"))
    assert len(cached) > 0, "no D-TC models cached"
    for path in cached:
        assert path in wanted, f"cached model not requested by D-TC: {path.name}"
    n_loaded = 0
    for path, (label, cfg) in wanted.items():
        assert path.exists(), f"requested model missing: {path.name}"
        model, _, trained = model_cache.get_or_train(label, cfg, lambda: pytest.fail("cache miss"), directory)
        assert not trained
        n_loaded += 1
    assert n_loaded == len(wanted) == len(cached)
    print(f"D-TC cache {session_dir}: {len(cached)} cached, {len(wanted)} requested, {n_loaded} loaded")
    return len(cached)


def test_dtc_cache_both_ways():
    assert both_ways() == 50          # v1's Run1 models; D-TC v2 adds none


@pytest.mark.skipif(not RUN2["selection"].exists(), reason="D-TC v2 Run2 has not been trained")
def test_dtc_v2_run2_cache_both_ways():
    assert both_ways("Run2") > 40


@pytest.mark.parametrize("run", [None, "Run2"])
def test_dtc_selection_scores_match_models(run):
    import channel_loss_random as h1
    import model_cache
    if run == "Run2" and not RUN2["selection"].exists():
        pytest.skip("D-TC v2 Run2 has not been trained")
    sel, req = requests(run)
    n = 0
    for kind, size, (label, cfg) in req["selection"]:
        model, _, _ = model_cache.get_or_train(label, cfg, lambda: pytest.fail("cache miss"), h1.MODELS)
        logged = sel["selection"][kind]["val_r2_by_size"][str(size)]
        assert float(model.val_r2) == pytest.approx(logged, abs=0, rel=0), f"{kind} {size}"
        n += 1
    assert n == len(req["selection"]) > 0
