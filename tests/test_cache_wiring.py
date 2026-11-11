"""Gates for the cache wiring: the experiments' get_model requests exactly the migrated
models, and a request that differs from a stored model is refused. Blocked-CV fold
models (experiments/blocked_cv.py; their sidecars carry an excluded-mask hash) are
matched to their fold's request instead: that fold's unit filter, train, validation and
excluded masks. Per-area models (experiments/per_area.py; their input spec names a
"unit_set") are matched to a request rebuilt here from experiments/unit_sets.py: the
set's units and spec (area, draw, thinning seed, pairs hash) on the Experiment A masks.
Experiment F's rule-13 models (unit set marked "interpretability") are matched to all filtered
units minus the lower-rate member of each duplicate pair; the retrain-on-survivors models (unit set
marked "channel_loss_retrain") to the survivors of channel_loss_random's draw; item 16's retrained
models (unit set marked "electrode_loss") to the survivors of the electrode draw or its matched
unit draw; item 12's models (unit set marked "dropout_sweep") to their channel-dropout rate or
corruption-augmented training on all units or the 92 without duplicates. Experiment E's blind day-0
models (input spec "pooling": "electrode") are matched to electrode-pooled channels rebuilt here, at a
size from results/drift_day0_selection.json (tests/test_drift_day0_cache.py checks them in full).

Uses the real model cache (models/ses-CO-20140203) and day 0 prepared exactly as
channel_loss_random.run prepares it. Read-only: nothing is written to models/.

Usage:  python -m pytest tests/test_cache_wiring.py -v -s
"""
import json
import sys
from pathlib import Path

import numpy as np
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


def per_area_request(label, seed, stored, session, train, val):
    """The per_area request for a unit-set model, rebuilt independently of per_area.py."""
    import unit_sets as unit_sets_module
    sets = unit_sets_module.unit_sets(session)
    spec = stored["config"]["input"]["unit_set"]
    if spec.get("experiment") == "electrode_loss":
        # experiments/electrode_loss.py: survivors of electrode draw k (all units on round(f x 192)
        # lost electrodes, default_rng(1616)) or of its matched unit draw (default_rng(1617)).
        from pynwb import NWBHDF5IO
        pool = np.flatnonzero(active_units(session["spikes"], train, session["bin_size"], experiment.MIN_RATE_HZ))
        with NWBHDF5IO(str(list_sessions().path[0]), "r", load_namespaces=True) as io:
            labels = [str(x) for x in io.read().electrodes.to_dataframe()["label"]]
        elec = np.array([labels.index(str(session["unit_label"][u])) for u in pool])
        rng_e, rng_m = np.random.default_rng(1616), np.random.default_rng(1617)
        fracs = experiment.LOSS_FRACS
        by_electrode = {f: [np.flatnonzero(np.isin(elec, rng_e.choice(len(labels), size=int(round(f * len(labels))),
                                                                        replace=False))) for _ in range(10)] for f in fracs}
        matched = {f: [rng_m.choice(len(pool), size=len(x), replace=False) for x in by_electrode[f]] for f in fracs}
        lost = (by_electrode if spec["loss"] == "electrode" else matched)[spec["loss_frac"]][spec["draw"]]
        units = pool[np.setdiff1d(np.arange(len(pool)), lost)]
        rebuilt = {"kind": "surviving units", "loss": spec["loss"], "loss_frac": spec["loss_frac"], "draw": spec["draw"],
                   "experiment": "electrode_loss"}
    elif spec.get("experiment") == "channel_loss_retrain":
        # experiments/channel_loss_retrain.py: the survivors of channel_loss_random's draw k at loss
        # fraction p, over the 100 filtered units (or the 92 without duplicates, rule 13).
        pool = np.flatnonzero(active_units(session["spikes"], train, session["bin_size"], experiment.MIN_RATE_HZ))
        rebuilt = {"kind": "surviving units", "loss_frac": spec["loss_frac"], "draw": spec["draw"],
                   "experiment": "channel_loss_retrain"}
        if spec.get("deduplicated"):
            pairs = [q["units"] for q in json.loads((REPO / "checks" / "unit_synchrony.json").read_text())["flagged_pairs"]
                     if q["flag"] == "duplicate"]
            rates = sets["rates"]
            drop = np.array(sorted({min(q, key=lambda u: rates[u]) for q in pairs}))
            pool = np.setdiff1d(pool, drop)
            rebuilt.update({"deduplicated": True, "dropped_hash": model_cache.index_hash(drop)})
        rng = np.random.default_rng(experiment.DRAW_SEED)
        draws = {f: [rng.choice(len(pool), size=int(round(f * len(pool))), replace=False) for _ in range(experiment.N_DRAWS)]
                 for f in experiment.LOSS_FRACS}
        units = pool[np.setdiff1d(np.arange(len(pool)), draws[spec["loss_frac"]][spec["draw"]])]
    elif spec.get("experiment") == "interpretability":
        # experiments/interpretability.py (Experiment F, rule 13): every filtered unit except the
        # lower-rate member of each duplicate pair (checks/unit_synchrony.json): 92 of 100.
        pairs = [q["units"] for q in json.loads((REPO / "checks" / "unit_synchrony.json").read_text())["flagged_pairs"]
                 if q["flag"] == "duplicate"]
        rates = sets["rates"]
        drop = np.array(sorted({min(q, key=lambda u: rates[u]) for q in pairs}))
        units = active_units(session["spikes"], train, session["bin_size"], experiment.MIN_RATE_HZ)
        units[drop] = False
        rebuilt = {"kind": "all units", "deduplicated": True, "dropped_hash": model_cache.index_hash(drop),
                   "experiment": "interpretability"}
    elif spec["kind"] == "thinned":
        j = spec["draw"]
        pairs = sets["pairs"][j]
        units = pairs[:, 0] if spec["area"] == "M1" else pairs[:, 1]
        rebuilt = {"kind": "thinned", "area": spec["area"], "draw": j,
                   "thinning_seed": unit_sets_module.thinning_seed(j),
                   "pairs_hash": model_cache.index_hash(pairs.ravel())}
    elif spec["area"] == "M1":
        units, rebuilt = sets["M1"], {"kind": "unthinned", "area": "M1"}
    elif spec.get("deduplicated"):
        # experiments/duplicate_sensitivity.py: unmatched draws from the PMd pool without the
        # lower-rate member of each duplicate pair (checks/unit_synchrony.json).
        import json as json_module
        pairs = [q["units"] for q in json_module.loads((REPO / "checks" / "unit_synchrony.json").read_text())["flagged_pairs"]
                 if q["flag"] == "duplicate"]
        rates = sets["rates"]
        drop = np.array(sorted({min(q, key=lambda u: rates[u]) for q in pairs}))
        _, pmd, _ = unit_sets_module.experiment_a_units(session)
        j = spec["draw"]
        units = unit_sets_module.unmatched_draws(np.setdiff1d(pmd, drop))[j]
        rebuilt = {"kind": "unthinned", "area": "PMd", "draw": j, "deduplicated": True,
                   "dropped_hash": model_cache.index_hash(drop)}
    else:
        j = spec["draw"]
        units, rebuilt = sets["pmd_unmatched"][j], {"kind": "unthinned", "area": "PMd", "draw": j}
    input_spec = {**experiment.INPUT_SPEC, "unit_set": rebuilt}
    return model_cache.cache_config(experiment.deep_decoder(label, seed), input_spec,
                                    experiment.target_spec(session), SESSION_DIR, units, train, val)


def mlp_control_request(seed, stored, session, train, val):
    """Item 10's MLP request, rebuilt independently of mlp_control.py: MLPDecoder at the stored width
    (its width is a selection outcome, read from the sidecar), on all filtered units or on those
    minus the lower-rate member of each duplicate pair."""
    from mlp_control import MLPDecoder
    decoder = MLPDecoder(hidden=stored["config"]["params"]["hidden"], seed=seed)
    units = active_units(session["spikes"], train, session["bin_size"], experiment.MIN_RATE_HZ)
    rebuilt = {"kind": "all units", "experiment": "mlp_control"}
    if stored["config"]["input"]["unit_set"].get("deduplicated"):
        pairs = [q["units"] for q in json.loads((REPO / "checks" / "unit_synchrony.json").read_text())["flagged_pairs"]
                 if q["flag"] == "duplicate"]
        rates_hz = session["spikes"][train].mean(0) / session["bin_size"]
        drop = np.array(sorted({min(q, key=lambda u: rates_hz[u]) for q in pairs}))
        units[drop] = False
        rebuilt.update({"deduplicated": True, "dropped_hash": model_cache.index_hash(drop)})
    return model_cache.cache_config(decoder, {**experiment.INPUT_SPEC, "unit_set": rebuilt},
                                    experiment.target_spec(session), SESSION_DIR, units, train, val)


def dropout_sweep_request(label, seed, stored, session, train, val):
    """Item 12's request, rebuilt independently of dropout_sweep.py: GRU (hidden 256) with channel
    dropout 0.25 / 0.75 / 0.9, or corruption-augmented training (max rate 0.5), on all filtered
    units or on those minus the lower-rate member of each duplicate pair."""
    from corruption_training import AugmentedGRUDecoder
    from decoders.rnn import GRUDecoder
    rates = {"GRU+dropout0.25": 0.25, "GRU+dropout0.75": 0.75, "GRU+dropout0.9": 0.9}
    decoder = (AugmentedGRUDecoder(max_rate=0.5, hidden=256, seed=seed) if label == "GRU+augmented"
               else GRUDecoder(hidden=256, unit_dropout=rates[label], seed=seed))
    units = active_units(session["spikes"], train, session["bin_size"], experiment.MIN_RATE_HZ)
    rebuilt = {"kind": "all units", "experiment": "dropout_sweep"}
    if stored["config"]["input"]["unit_set"].get("deduplicated"):
        pairs = [q["units"] for q in json.loads((REPO / "checks" / "unit_synchrony.json").read_text())["flagged_pairs"]
                 if q["flag"] == "duplicate"]
        rates_hz = session["spikes"][train].mean(0) / session["bin_size"]
        drop = np.array(sorted({min(q, key=lambda u: rates_hz[u]) for q in pairs}))
        units[drop] = False
        rebuilt.update({"deduplicated": True, "dropped_hash": model_cache.index_hash(drop)})
    return model_cache.cache_config(decoder, {**experiment.INPUT_SPEC, "unit_set": rebuilt},
                                    experiment.target_spec(session), SESSION_DIR, units, train, val)


def drift_day0_request(label, seed, stored, session, train, val):
    """Experiment E prep's request, rebuilt independently of drift_day0.py: the day-0 units summed per
    electrode (np.add.at), the 0.5 Hz filter on the training block, plain GRU or Transformer at a size
    the selection file records (seed 0: any scored size; seeds 1-5: the selected size)."""
    from pynwb import NWBHDF5IO
    from decoders.rnn import GRUDecoder
    from decoders.transformer import TransformerDecoder
    with NWBHDF5IO(str(list_sessions().path[0]), "r", load_namespaces=True) as io:
        labels = [str(x) for x in io.read().electrodes.to_dataframe()["label"]]
    column = np.array([labels.index(str(lab)) for lab in session["unit_label"]])
    pooled = np.zeros((session["spikes"].shape[0], len(labels)))
    np.add.at(pooled.T, column, session["spikes"].T)
    channels = active_units(pooled, train, session["bin_size"], experiment.MIN_RATE_HZ)
    record = json.loads((REPO / "results" / "drift_day0_selection.json").read_text())["deep"][label]
    size_key = "hidden" if label == "GRU" else "d_model"
    size = int(stored["config"]["params"][size_key])
    assert (str(size) in record["val_r2"]) if seed == 0 else (size == int(record["size"]))
    make = GRUDecoder if label == "GRU" else TransformerDecoder
    decoder = make(**{**experiment.CONFIG[label], size_key: size}, unit_dropout=0.0, seed=seed)
    return model_cache.cache_config(decoder, {**experiment.INPUT_SPEC, "pooling": "electrode"},
                                    experiment.target_spec(session), SESSION_DIR, channels, train, val)


def fold_request(label, seed, stored, session):
    """The blocked_cv request for a fold model: the fold whose train mask the sidecar names."""
    import folds as folds_module
    for fold in folds_module.make_folds(session["trial_ids"]):
        if model_cache.index_hash(fold.train) != stored["config"]["train_bins_hash"]:
            continue
        keep = active_units(session["spikes"], fold.train, session["bin_size"], experiment.MIN_RATE_HZ)
        return model_cache.cache_config(experiment.deep_decoder(label, seed), experiment.INPUT_SPEC,
                                        experiment.target_spec(session), SESSION_DIR, keep,
                                        fold.train, fold.val, excluded=fold.excluded)
    raise AssertionError(f"no blocked-CV fold has the train mask of {label} seed {seed}")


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
        if input_spec.get("experiment") == "drift":
            continue                          # Experiment E's own models: tests/test_drift_cache.py
        if "excluded_bins_hash" in stored["config"]:
            requested = fold_request(label, seed, stored, session)
        elif input_spec.get("unit_set", {}).get("experiment") == "mlp_control":
            requested = mlp_control_request(seed, stored, session, train, val)
        elif input_spec.get("unit_set", {}).get("experiment") == "dropout_sweep":
            requested = dropout_sweep_request(label, seed, stored, session, train, val)
        elif input_spec.get("pooling") == "electrode":
            requested = drift_day0_request(label, seed, stored, session, train, val)
        elif "unit_set" in input_spec:
            requested = per_area_request(label, seed, stored, session, train, val)
        else:
            requested = model_cache.cache_config(experiment.deep_decoder(label, seed), input_spec,
                                                 experiment.target_spec(session), SESSION_DIR, keep, train, val)
        if input_spec == experiment.INPUT_SPEC and "excluded_bins_hash" not in stored["config"]:   # Experiment A
            # The smoothed models are what get_model itself requests.
            assert requested == experiment.deep_cache_config(label, seed, keep, train, val, session)

        assert model_cache.cache_key(requested) == stored["key"], sidecar_path.name
        assert model_cache.model_path(experiment.MODELS, label, requested) == sidecar_path.with_suffix(".pt")
        model_cache.load_model(sidecar_path.with_suffix(".pt"), requested)
        group = (f"smooth_sd_bins {input_spec['smooth_sd_bins']}", stored["config"]["source"],
                 "blocked CV fold" if "excluded_bins_hash" in stored["config"]
                 else ("per-area unit set" if "unit_set" in input_spec
                       else ("electrode-pooled (E prep)" if input_spec.get("pooling") else "Experiment A split")))
        by_input_and_source[group] = by_input_and_source.get(group, 0) + 1
    # An empty cache (e.g. right after an archive) is a valid state: the round-trip test
    # below checks the wiring regardless, and frozen rule 12 reruns this suite after every
    # run that adds models, which makes this check non-empty again.
    print(f"\ncached models matched and loaded: {len(sidecars)}; by input and trained source: {by_input_and_source}")


def test_request_that_differs_from_the_stored_model_raises(day0, tmp_path, monkeypatch):
    """A plain GRU cached by the real get_model in a temporary cache; the GRU+dropout
    request pointed at that file must be refused. Does not depend on the real cache."""
    session, keep, train, val = day0
    from decoders import causal_gaussian_smooth
    features = causal_gaussian_smooth(session["spikes"][:, keep], experiment.SMOOTH_SD_BINS)
    monkeypatch.setattr(experiment, "MODELS", tmp_path)
    experiment.get_model("GRU", 1, features, session["velocity"], train, val, session, keep)
    plain_request = experiment.deep_cache_config("GRU", 1, keep, train, val, session)
    plain_path = model_cache.model_path(tmp_path, "GRU", plain_request)
    # The dropout-trained GRU's request, pointed at the plain GRU's file.
    dropout_request = experiment.deep_cache_config("GRU+dropout", 1, keep, train, val, session)
    with pytest.raises(ValueError, match="refusing to load"):
        model_cache.load_model(plain_path, dropout_request)


def test_get_model_round_trip_trains_once_then_loads(day0, tmp_path, monkeypatch):
    """The real get_model on day 0 (GRU at CONFIG settings, seed 1) with an empty temporary
    cache: the first call trains and caches; the second loads without training, and the
    file's key is the one deep_cache_config requests. Meaningful whether or not the real
    cache is empty."""
    session, keep, train, val = day0
    from decoders import causal_gaussian_smooth
    features = causal_gaussian_smooth(session["spikes"][:, keep], experiment.SMOOTH_SD_BINS)
    monkeypatch.setattr(experiment, "MODELS", tmp_path)

    first = experiment.get_model("GRU", 1, features, session["velocity"], train, val, session, keep)
    requested = experiment.deep_cache_config("GRU", 1, keep, train, val, session)
    path = model_cache.model_path(tmp_path, "GRU", requested)
    assert path.exists() and path.with_suffix(".json").exists()

    def must_not_train():
        raise AssertionError("second call must load from the cache")

    second, hit_path, trained = model_cache.get_or_train("GRU", requested, must_not_train, tmp_path)
    stored = json.loads(path.with_suffix(".json").read_text())
    print(f"\nround trip: {path.name}; label regime in target spec: {stored['config']['target']}")
    assert not trained and hit_path == path
    assert stored["key"] == model_cache.cache_key(requested)
    assert stored["config"]["target"] == experiment.target_spec(session)
