"""Cache gate for item 15 (experiments/replication.py): the replication models in
models/ses-CO-20131003 (monkey C) and models/ses-CO-20130821 (monkey T).

Requests are rebuilt here, independently of replication.py: the kept units from the 0.5 Hz
filter (Experiment A split, or each blocked-CV fold's training bins) minus, for the
without-duplicates run, every unit but the highest training-rate one in each connected
cluster of duplicate pairs (checks/unit_synchrony_item15.json); decoder sizes from the
selection rows of results/replication.csv. Checked both ways:
  - every cached model is one the replication requests (key, path, and it loads);
  - every model the spec needs is cached: seed-0 selection models at each scored size
    (all units), and per run (all units, without duplicates) seeds 1-5 of GRU, GRU+dropout,
    Transformer and Transformer+dropout at the selected sizes plus GRU and Transformer
    seeds 1-5 in each of the 5 blocked-CV folds;
  - each logged selection validation R² equals its seed-0 model's stored val_r2.
Models of the retrain replication (unit set marked "replication_retrain") are left to
tests/test_replication_retrain_cache.py.
Read-only: nothing is written to models/.

Usage:  python -m pytest tests/test_replication_cache.py -v -s
"""
import collections
import csv
import json
import sys
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "experiments"))
sys.path.insert(0, str(REPO))
import channel_loss_random as h1
import folds as folds_module
import model_cache
from common import split_trials
from data import get_session
from decoders import active_units
from decoders.rnn import GRUDecoder
from decoders.transformer import TransformerDecoder

RESULTS = REPO / "results" / "replication.csv"
SESSIONS = {"sub-C": "ses-CO-20131003", "sub-T": "ses-CO-20130821"}
VARIANTS = ["all units", "without duplicates (rule 13)"]
SEEDS = [1, 2, 3, 4, 5]

pytestmark = pytest.mark.skipif(not RESULTS.exists(), reason="item 15 has not been run")


def duplicate_drop(sub, rates):
    """All but the highest-rate unit of each connected cluster of duplicate pairs (BFS)."""
    sync = json.loads((REPO / "checks" / "unit_synchrony_item15.json").read_text())[sub]
    graph = collections.defaultdict(set)
    for p in sync["flagged_pairs"]:
        if p["flag"] == "duplicate":
            a, b = p["units"]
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


def decoder(label, size, seed):
    """channel_loss_random.deep_decoder with the size this monkey selected."""
    base = label.split("+")[0]
    dropout = h1.TRAIN_DROPOUT if label.endswith("+dropout") else 0.0
    key = "hidden" if base == "GRU" else "d_model"
    make = GRUDecoder if base == "GRU" else TransformerDecoder
    return make(**{**h1.CONFIG[base], key: size}, unit_dropout=dropout, seed=seed)


def selection(sub):
    """({kind: selected size}, {kind: {size: logged val R²}}) from results/replication.csv."""
    sizes, scored = {}, {}
    with open(RESULTS) as f:
        for r in csv.DictReader(f):
            if r["monkey"] == sub and r["variant"] == "all units" and r["quantity"] in ("selection GRU", "selection Transformer"):
                kind = r["quantity"].split()[1]
                sizes[kind] = int(r["value"])
                scored[kind] = {int(k): v for k, v in json.loads(r["note"].removeprefix("val R² ")).items()}
    return sizes, scored


def expected_requests(sub):
    """{(label, key): (request, description)} for every model the replication needs."""
    session = get_session(REPO / "data" / sub / f"{sub}_{SESSIONS[sub]}_behavior+ecephys.nwb")
    target = h1.target_spec(session)
    train, val, _ = split_trials(session["trial_ids"])
    rates = session["spikes"][train].mean(0) / session["bin_size"]
    drop = duplicate_drop(sub, rates)
    sizes, scored = selection(sub)
    out = {}

    def add(label, size, seed, keep, tr, va, excluded, what):
        req = model_cache.cache_config(decoder(label, size, seed), h1.INPUT_SPEC, target, SESSIONS[sub],
                                       keep, tr, va, excluded=excluded)
        out[(label, model_cache.cache_key(req))] = (req, what)

    base_keep = active_units(session["spikes"], train, session["bin_size"], h1.MIN_RATE_HZ)
    for kind, sizes_scored in scored.items():
        for size in sizes_scored:
            add(kind, size, 0, base_keep, train, val, None, f"selection {kind} {size}")
    all_folds = folds_module.make_folds(session["trial_ids"])
    for variant in VARIANTS:
        removed = drop if variant != "all units" else []
        keep = base_keep.copy()
        keep[removed] = False
        for label in ["GRU", "GRU+dropout", "Transformer", "Transformer+dropout"]:
            for s in SEEDS:
                add(label, sizes[label.split("+")[0]], s, keep, train, val, None, f"{variant} {label} seed {s}")
        for fold in all_folds:
            fk = active_units(session["spikes"], fold.train, session["bin_size"], h1.MIN_RATE_HZ)
            fk[removed] = False
            for label in ["GRU", "Transformer"]:
                for s in SEEDS:
                    add(label, sizes[label], s, fk, fold.train, fold.val, fold.excluded,
                        f"{variant} fold {fold.k} {label} seed {s}")
    return out, scored, drop


@pytest.mark.parametrize("sub", list(SESSIONS))
def test_replication_cache_matches_the_requests_both_ways(sub):
    expected, scored, drop = expected_requests(sub)
    directory = h1.MODELS / SESSIONS[sub]
    cached = {}
    for sidecar in sorted(directory.glob("*.json")):
        stored = json.loads(sidecar.read_text())
        if stored["config"]["input"].get("unit_set", {}).get("experiment") == "replication_retrain":
            continue                          # the retrain replication's models: tests/test_replication_retrain_cache.py
        cached[(sidecar.stem.rsplit("_", 1)[0], stored["key"])] = sidecar
    unexpected = sorted(set(cached) - set(expected))
    missing = sorted(expected[k][1] for k in set(expected) - set(cached))
    assert not unexpected, f"{sub}: cached models no replication request names: {unexpected[:5]}"
    assert not missing, f"{sub}: models the spec needs but the cache lacks: {missing[:5]}"
    for (label, key), (request, what) in expected.items():
        path = cached[(label, key)].with_suffix(".pt")
        assert model_cache.model_path(h1.MODELS, label, request) == path, what
        model = model_cache.load_model(path, request)
        if what.startswith("selection"):
            kind, size = what.split()[1], int(what.split()[2])
            assert abs(float(model.val_r2) - scored[kind][size]) <= 5e-5, (what, model.val_r2, scored[kind][size])
    print(f"\n{sub}: {len(expected)} replication models matched both ways and loaded; rule-13 drop {drop}")
