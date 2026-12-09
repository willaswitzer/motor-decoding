"""Cache gate for Experiment E-C (experiments/drift_c.py --train-only; spec docs/specs/experiment-e-c-v1.md,
frozen): every model the script trains after the day-0 prep, marked "experiment": "drift_c". The prep's models
are gated by tests/test_drift_c_day0_cache.py.

Requests are rebuilt here independently of drift_c.py:
  - M1 units only, pooled per electrode with np.add.at over the NWB electrodes table's M1 labels;
  - the duplicate drop as a BFS over item 15's day-0 pairs (keep the highest training rate);
  - the 0.5 Hz filter on each session's Experiment A training block; PC dims min(10, M1 channels);
  - the windows from the session dates (M's 14-32 kept with >= 3 sessions; otherwise the same width from the
    first session on or after M's lower bound; same for 462-508), checked against the spec's lists;
  - sizes from results/drift_c_day0_selection.json and results/drift_c_selection.json.
Checked both ways:
  - day 0: GRU+dropout seeds 1-5; PC GRU seed 0 at each scored size and seeds 1-5 at the selected size; rule 13:
    GRU and Transformer seeds 1-5 and PC GRU seeds 1-5;
  - each early- and late-window session: full-recalibration GRU and Transformer seeds 1-3 (and no other
    session: the spec limits full recalibration to day 0, the early and the late windows);
  - every cached model marked "drift_c" is one of those requests;
  - each recorded PC GRU selection val R² equals its seed-0 model's stored val_r2.
Read-only.  Usage:  python -m pytest tests/test_drift_c_cache.py -v -s
"""
import collections
import json
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "experiments"))
sys.path.insert(0, str(REPO / "tests"))
sys.path.insert(0, str(REPO))
import channel_loss_random as h1
import model_cache
from common import split_trials
from data import get_session, list_sessions
from decoders.rnn import GRUDecoder
from test_drift_c_day0_cache import DAY0_DIR, DAY0_PATH, PREP, m1_channels, make

SELECTION = REPO / "results" / "drift_c_selection.json"
BASE = {"smooth_sd_bins": 2.5, "min_rate_hz": 0.5, "pooling": "electrode", "subject": "C", "experiment": "drift_c"}
EARLY = ["ses-CO-20131022", "ses-CO-20131023", "ses-CO-20131031", "ses-CO-20131101"]
LATE = ["ses-CO-20150309", "ses-CO-20150311", "ses-CO-20150312", "ses-CO-20150313", "ses-CO-20150319"]

pytestmark = pytest.mark.skipif(not SELECTION.exists(), reason="E-C has not been trained")


def drop_of(pairs, rates):
    graph = collections.defaultdict(set)
    for a, b in pairs:
        graph[a].add(b)
        graph[b].add(a)
    seen = set()
    drop = []
    for start in graph:
        if start in seen:
            continue
        cluster = []
        queue = [start]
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


def gru(size, seed, dropout=0.0):
    return GRUDecoder(**{**h1.CONFIG["GRU"], "hidden": size}, unit_dropout=dropout, seed=seed)


def window_sessions(table):
    """Early and late window sessions from the dates alone (the spec's windows rule)."""
    days = list(table.day)[1:]
    names = []
    for path in list(table.path)[1:]:
        names.append(path.name.split("_")[1])
    out = {}
    for group, (low, high) in [("early", (14, 32)), ("late", (462, 508))]:
        inside = 0
        for d in days:
            if low <= d <= high:
                inside += 1
        if inside < 3:
            start = None
            for d in sorted(days):
                if d >= low:
                    start = d
                    break
            high = start + (high - low)
            low = start
        members = []
        for n, d in zip(names, days):
            if low <= d <= high:
                members.append(n)
        out[group] = members
    return out


@pytest.fixture(scope="module")
def expected():
    prep = json.loads(PREP.read_text())
    selection = json.loads(SELECTION.read_text())
    sizes = {}
    for kind in ["GRU", "Transformer"]:
        sizes[kind] = int(prep["deep"][kind]["size"])
    pc_size = int(selection["pc_gru"]["size"])
    out = {}

    def add(label, decoder, spec, session_dir, session, keep, train, val, what):
        req = model_cache.cache_config(decoder, spec, h1.target_spec(session), session_dir, keep, train, val)
        out[(session_dir, label, model_cache.cache_key(req))] = (req, what)

    s0 = get_session(DAY0_PATH)
    train0 = split_trials(s0["trial_ids"])[0]
    rates0 = s0["spikes"][train0].mean(0) / s0["bin_size"]
    pairs0 = []
    for p in json.loads((REPO / "checks" / "unit_synchrony_item15.json").read_text())["sub-C"]["flagged_pairs"]:
        if p["flag"] == "duplicate":
            pairs0.append(p["units"])
    for variant, drop in [("all units", []), ("rule 13", drop_of(pairs0, rates0))]:
        keep, train, val = m1_channels(DAY0_PATH, s0, drop)
        dims = {"M1": min(10, int(keep.sum()))}
        dup = "kept"
        if drop:
            dup = "dropped before pooling"
        pc_spec = {**BASE, "pcs": dims, "duplicates": dup}
        if variant == "all units":
            for seed in [1, 2, 3, 4, 5]:
                add("GRU+dropout", gru(sizes["GRU"], seed, h1.TRAIN_DROPOUT), BASE, DAY0_DIR, s0, keep, train, val,
                    f"day 0 GRU+dropout seed {seed}")
            for size in selection["pc_gru"]["val_r2"]:
                add("PC GRU", gru(int(size), 0), pc_spec, DAY0_DIR, s0, keep, train, val, f"selection PC GRU {size}")
        else:
            for kind in ["GRU", "Transformer"]:
                for seed in [1, 2, 3, 4, 5]:
                    add(kind, make(kind, sizes[kind], seed), {**BASE, "duplicates": "dropped before pooling"}, DAY0_DIR,
                        s0, keep, train, val, f"rule 13 {kind} seed {seed}")
        for seed in [1, 2, 3, 4, 5]:
            add("PC GRU", gru(pc_size, seed), pc_spec, DAY0_DIR, s0, keep, train, val, f"{variant} PC GRU seed {seed}")
    table = list_sessions(data_dir=REPO / "data" / "sub-C")
    windows = window_sessions(table)
    assert windows["early"] == EARLY and windows["late"] == LATE, windows
    paths = {}
    for p in table.path:
        paths[p.name.split("_")[1]] = p
    for name in EARLY + LATE:
        session = get_session(paths[name])
        keep, train, val = m1_channels(paths[name], session, [])
        for kind in ["GRU", "Transformer"]:
            for seed in [1, 2, 3]:
                add(kind, make(kind, sizes[kind], seed), {**BASE, "condition": "full_recalibration"}, "sub-C_" + name,
                    session, keep, train, val, f"{name} full recalibration {kind} seed {seed}")
    return out, selection


def test_every_needed_drift_c_model_is_cached_and_loads(expected):
    out, selection = expected
    for (session_dir, label, key), (request, what) in out.items():
        path = model_cache.model_path(h1.MODELS, label, request)
        assert path.exists(), f"missing: {what}"
        model = model_cache.load_model(path, request)
        if what.startswith("selection PC GRU"):
            size = what.split()[-1]
            assert abs(float(model.val_r2) - float(selection["pc_gru"]["val_r2"][size])) <= 1e-9, what
    # 5 GRU+dropout + PC GRU selection + 2 x 5 PC GRU + 10 rule-13 + 9 sessions x 2 x 3 full recalibration
    assert len(out) == 5 + len(selection["pc_gru"]["val_r2"]) + 10 + 10 + 54, len(out)
    print(f"\n{len(out)} E-C models cached and loaded")


def test_every_drift_c_model_is_requested(expected):
    out, _ = expected
    wanted = set()
    for (session_dir, label, key) in out:
        wanted.add((session_dir, f"{label}_{key}.json"))
    cached = set()
    for sidecar in h1.MODELS.glob("*/*.json"):
        if json.loads(sidecar.read_text())["config"]["input"].get("experiment") == "drift_c":
            cached.add((sidecar.parent.name, sidecar.name))
    assert cached == wanted, (sorted(cached - wanted)[:5], sorted(wanted - cached)[:5])
