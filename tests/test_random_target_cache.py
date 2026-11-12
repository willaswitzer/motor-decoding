"""Cache gate for item 28 (experiments/random_target.py; spec docs/specs/item28-random-target-v3.md):
the models in models/ses-RT-<day> for monkey M's 6 random-target sessions.

Requests are rebuilt here, independently of random_target.py and replication.py: the kept units
from the 0.5 Hz filter (Experiment A split, or each blocked-CV fold's training bins) minus, for
the without-duplicates run, every unit but the highest training-rate one in each connected cluster
of duplicate pairs (checks/unit_synchrony_rt.json); decoder sizes from the selection rows of
results/random_target.csv. Checked both ways:
  - every cached model in those directories is one item 28 requests (key, path, and it loads);
  - every model the spec needs is cached: seed-0 selection models at each scored size (all units),
    and per run (all units, without duplicates) GRU and Transformer seeds 1-5, GRU+dropout and
    Transformer+dropout seeds 1-3, plus GRU and Transformer seeds 1-5 (spec v3) in each of the 5 blocked-CV
    folds, for every session that passed the testability floor in that run;
  - each logged selection validation R² equals its seed-0 model's stored val_r2.
Read-only: nothing is written to models/.

Usage:  python -m pytest tests/test_random_target_cache.py -v -s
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

RESULTS = REPO / "results" / "random_target.csv"
DAYS = ["20140114", "20140115", "20140116", "20140214", "20140221", "20140224"]
VARIANTS = ["all units", "without duplicates (rule 13)"]
SEEDS = {"GRU": [1, 2, 3, 4, 5], "Transformer": [1, 2, 3, 4, 5], "GRU+dropout": [1, 2, 3],
         "Transformer+dropout": [1, 2, 3]}

CV_SEEDS = [1, 2, 3, 4, 5]

pytestmark = pytest.mark.skipif(not RESULTS.exists(), reason="item 28 has not been run")


def duplicate_drop(day, rates):
    """All but the highest-rate unit of each connected cluster of duplicate pairs (BFS)."""
    sync = json.loads((REPO / "checks" / "unit_synchrony_rt.json").read_text())[f"ses-RT-{day}"]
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
        for u in cluster:
            if u != top:
                drop.append(u)
    return sorted(drop)


def decoder(label, size, seed):
    base = label.split("+")[0]
    dropout = h1.TRAIN_DROPOUT if label.endswith("+dropout") else 0.0
    key = "hidden" if base == "GRU" else "d_model"
    make = GRUDecoder if base == "GRU" else TransformerDecoder
    return make(**{**h1.CONFIG[base], key: size}, unit_dropout=dropout, seed=seed)


def logged(day):
    """(sizes {kind: size}, scored {kind: {size: val R²}}, testable {variant: bool}) from the results."""
    sizes, scored, testable = {}, {}, {}
    with open(RESULTS) as f:
        for r in csv.DictReader(f):
            if r["session"] != f"ses-RT-{day}":
                continue
            if r["variant"] == "all units" and r["quantity"] in ("selection GRU", "selection Transformer"):
                kind = r["quantity"].split()[1]
                sizes[kind] = int(r["value"])
                scored[kind] = {int(k): v for k, v in json.loads(r["note"].removeprefix("val R² ")).items()}
            if r["quantity"] == "testability floor":
                testable[r["variant"]] = r["value"] == "True"
    return sizes, scored, testable


def expected_requests(day):
    session = get_session(REPO / "data" / "sub-M" / f"sub-M_ses-RT-{day}_behavior+ecephys.nwb")
    session_dir = f"ses-RT-{day}"
    target = h1.target_spec(session)
    train, val, _ = split_trials(session["trial_ids"])
    rates = session["spikes"][train].mean(0) / session["bin_size"]
    drop = duplicate_drop(day, rates)
    sizes, scored, testable = logged(day)
    out = {}

    def add(label, size, seed, keep, tr, va, excluded, what):
        req = model_cache.cache_config(decoder(label, size, seed), h1.INPUT_SPEC, target, session_dir,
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
        for label, seeds in SEEDS.items():
            for s in seeds:
                add(label, sizes[label.split("+")[0]], s, keep, train, val, None, f"{variant} {label} seed {s}")
        if not testable[variant]:
            continue
        for fold in all_folds:
            fk = active_units(session["spikes"], fold.train, session["bin_size"], h1.MIN_RATE_HZ)
            fk[removed] = False
            for label in ["GRU", "Transformer"]:
                for s in CV_SEEDS:
                    add(label, sizes[label], s, fk, fold.train, fold.val, fold.excluded,
                        f"{variant} fold {fold.k} {label} seed {s}")
    return out, scored, drop


@pytest.mark.parametrize("day", DAYS)
def test_random_target_cache_matches_the_requests_both_ways(day):
    expected, scored, drop = expected_requests(day)
    directory = h1.MODELS / f"ses-RT-{day}"
    cached = {}
    for sidecar in sorted(directory.glob("*.json")):
        stored = json.loads(sidecar.read_text())
        cached[(sidecar.stem.rsplit("_", 1)[0], stored["key"])] = sidecar
    unexpected = sorted(set(cached) - set(expected))
    missing = sorted(expected[k][1] for k in set(expected) - set(cached))
    assert not unexpected, f"RT {day}: cached models no item 28 request names: {unexpected[:5]}"
    assert not missing, f"RT {day}: models the spec needs but the cache lacks: {missing[:5]}"
    for (label, key), (request, what) in expected.items():
        path = cached[(label, key)].with_suffix(".pt")
        assert model_cache.model_path(h1.MODELS, label, request) == path, what
        model = model_cache.load_model(path, request)
        if what.startswith("selection"):
            kind, size = what.split()[1], int(what.split()[2])
            assert abs(float(model.val_r2) - scored[kind][size]) <= 5e-5, (what, model.val_r2, scored[kind][size])
    print(f"\nRT {day}: {len(expected)} item 28 models matched both ways and loaded; rule-13 drop {drop}")
