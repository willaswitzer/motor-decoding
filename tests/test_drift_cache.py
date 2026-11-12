"""Cache gate for Experiment E (experiments/drift.py; spec docs/specs/experiment-e-drift-v3.md): every
model the script trains. Its input spec carries "experiment": "drift". The prep's day-0 models are
gated by tests/test_drift_day0_cache.py.

Requests are rebuilt here independently of drift.py and drift_day0.py:
  - electrode pooling with np.add.at over the NWB electrodes table's labels;
  - the duplicate drop as a BFS over the duplicate pairs (keep the highest training rate);
  - the 0.5 Hz filter on each session's Experiment A training block;
  - the PC dims as min(10 M1 / 15 PMd, channels per array);
  - sizes from results/drift_day0_selection.json and results/drift_selection.json.
Checked both ways:
  - every model the spec needs is cached and loads:
    - day 0: GRU+dropout seeds 1-5; PC GRU seed 0 at each scored size and seeds 1-5 at the selected size;
      rule 13: GRU and Transformer seeds 1-5 and PC GRU seeds 1-5;
    - each included later session: full-recalibration GRU and Transformer seeds 1-3 (spec v2: a session
      whose electrodes table lacks an array day 0 has is excluded, rebuilt here from the raw tables);
  - every cached model marked "experiment": "drift" is one of those requests;
  - each recorded PC GRU selection val R² equals its seed-0 model's stored val_r2.
Read-only.

Usage:  python -m pytest tests/test_drift_cache.py -v -s
"""
import collections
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
from decoders.rnn import GRUDecoder
from decoders.transformer import TransformerDecoder

SELECTION = REPO / "results" / "drift_selection.json"
PREP = REPO / "results" / "drift_day0_selection.json"
DAY0 = "ses-CO-20140203"
BASE = {"smooth_sd_bins": 2.5, "min_rate_hz": 0.5, "pooling": "electrode", "experiment": "drift"}
K = {"M1": 10, "PMd": 15}

pytestmark = pytest.mark.skipif(not SELECTION.exists(), reason="Experiment E has not been trained")


def table(path):
    from pynwb import NWBHDF5IO
    with NWBHDF5IO(str(path), "r", load_namespaces=True) as io:
        electrodes = io.read().electrodes.to_dataframe()
    return [str(x) for x in electrodes["label"]], np.array([str(g).split("_")[-1] for g in electrodes["group_name"]])


def drop_of(pairs, rates):
    graph = collections.defaultdict(set)
    for a, b in pairs:
        graph[a].add(b)
        graph[b].add(a)
    seen, drop = set(), []
    for start in graph:
        if start in seen:
            continue
        cluster, queue = [], [start]
        seen.add(start)
        while queue:
            u = queue.pop()
            cluster.append(u)
            for v in graph[u] - seen:
                seen.add(v)
                queue.append(v)
        top = max(cluster, key=lambda u: rates[u])
        drop += [u for u in cluster if u != top]
    return sorted(drop)


def channels_of(session, labels, drop):
    units = np.setdiff1d(np.arange(session["spikes"].shape[1]), drop)
    column = np.array([labels.index(str(session["unit_label"][u])) for u in units], dtype=int)
    pooled = np.zeros((session["spikes"].shape[0], len(labels)))
    np.add.at(pooled.T, column, session["spikes"][:, units].T)
    train, val, _ = split_trials(session["trial_ids"])
    return active_units(pooled, train, session["bin_size"], h1.MIN_RATE_HZ), train, val


def gru(size, seed, dropout=0.0):
    return GRUDecoder(**{**h1.CONFIG["GRU"], "hidden": size}, unit_dropout=dropout, seed=seed)


def make(kind, size, seed):
    if kind == "GRU":
        return gru(size, seed)
    return TransformerDecoder(**{**h1.CONFIG["Transformer"], "d_model": size}, unit_dropout=0.0, seed=seed)


@pytest.fixture(scope="module")
def expected():
    prep = json.loads(PREP.read_text())
    selection = json.loads(SELECTION.read_text())
    sizes = {kind: int(prep["deep"][kind]["size"]) for kind in ["GRU", "Transformer"]}
    pc_size = int(selection["pc_gru"]["size"])
    sessions = list_sessions()
    day0_path = sessions.path[0]
    labels, arrays = table(day0_path)
    out = {}

    def add(label, decoder, spec, session_dir, keep, train, val, what):
        session = get_session(day0_path)
        req = model_cache.cache_config(decoder, spec, h1.target_spec(session), session_dir, keep, train, val)
        out[(session_dir, label, model_cache.cache_key(req))] = (req, what)

    s0 = get_session(day0_path)
    train0 = split_trials(s0["trial_ids"])[0]
    rates0 = s0["spikes"][train0].mean(0) / s0["bin_size"]
    pairs0 = [p["units"] for p in json.loads((REPO / "checks" / "unit_synchrony.json").read_text())["flagged_pairs"]
              if p["flag"] == "duplicate"]
    for variant, drop in [("all units", []), ("rule 13", drop_of(pairs0, rates0))]:
        keep, train, val = channels_of(s0, labels, drop)
        dims = {a: min(k, int((arrays[keep] == a).sum())) for a, k in K.items()}
        dup = "dropped before pooling" if drop else "kept"
        pc_spec = {**BASE, "pcs": dims, "duplicates": dup}
        if not drop:
            for seed in [1, 2, 3, 4, 5]:
                add("GRU+dropout", gru(sizes["GRU"], seed, h1.TRAIN_DROPOUT), BASE, DAY0, keep, train, val,
                    f"day 0 GRU+dropout seed {seed}")
            for size in selection["pc_gru"]["val_r2"]:
                add("PC GRU", gru(int(size), 0), pc_spec, DAY0, keep, train, val, f"selection PC GRU {size}")
        else:
            for kind in ["GRU", "Transformer"]:
                for seed in [1, 2, 3, 4, 5]:
                    add(kind, make(kind, sizes[kind], seed), {**BASE, "duplicates": dup}, DAY0, keep, train, val,
                        f"rule 13 {kind} seed {seed}")
        for seed in [1, 2, 3, 4, 5]:
            add("PC GRU", gru(pc_size, seed), pc_spec, DAY0, keep, train, val, f"{variant} PC GRU seed {seed}")
    day0_arrays = set(arrays)
    excluded = []
    for path in list(sessions.path)[1:]:
        session_dir = path.name.split("_")[1]
        if not day0_arrays <= set(table(path)[1]):
            excluded.append(session_dir)
            continue
        keep, train, val = channels_of(get_session(path), labels, [])
        for kind in ["GRU", "Transformer"]:
            for seed in [1, 2, 3]:
                add(kind, make(kind, sizes[kind], seed), {**BASE, "condition": "full_recalibration"}, session_dir,
                    keep, train, val, f"{session_dir} full recalibration {kind} seed {seed}")
    assert excluded == [record["session"] for record in selection["excluded_sessions"]], excluded
    return out, selection


def test_every_needed_drift_model_is_cached_and_loads(expected):
    out, selection = expected
    for (session_dir, label, key), (request, what) in out.items():
        path = model_cache.model_path(h1.MODELS, label, request)
        assert path.exists(), f"missing: {what}"
        model = model_cache.load_model(path, request)
        if what.startswith("selection PC GRU"):
            size = what.split()[-1]
            assert abs(float(model.val_r2) - float(selection["pc_gru"]["val_r2"][size])) <= 1e-9, what
    print(f"\n{len(out)} Experiment E models cached and loaded")


def test_every_drift_model_is_requested(expected):
    out, _ = expected
    wanted = set()
    for (session_dir, label, key) in out:
        wanted.add((session_dir, f"{label}_{key}.json"))
    cached = set()
    for sidecar in h1.MODELS.glob("*/*.json"):
        if json.loads(sidecar.read_text())["config"]["input"].get("experiment") == "drift":
            cached.add((sidecar.parent.name, sidecar.name))
    assert cached == wanted, (sorted(cached - wanted)[:5], sorted(wanted - cached)[:5])
