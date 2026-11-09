"""Known-answer test for the rule-13 cluster rule in experiments/replication.py.

Usage:  python -m pytest tests/test_replication.py -v
"""
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "experiments"))
import replication


def test_cluster_rule_keeps_the_highest_rate_unit_per_cluster():
    rates = {1: 5.0, 2: 9.0, 3: 1.0, 4: 2.0, 7: 3.0, 8: 4.0}
    pairs = [(1, 2), (2, 3), (1, 3), (7, 8)]           # cluster {1, 2, 3} and pair {7, 8}
    assert replication.cluster_drop(pairs, rates) == [1, 3, 7]


def test_cluster_rule_equals_the_pair_rule_for_disjoint_pairs():
    rates = {1: 5.0, 2: 9.0, 3: 1.0, 4: 2.0}
    assert replication.cluster_drop([(1, 2), (3, 4)], rates) == [1, 3]


def _select(monkeypatch, table):
    """select_size with seed-0 validation scores replaced by a fixed table (no training)."""
    import types
    monkeypatch.setattr(replication, "deep_model", lambda kind, size, *a, **k: types.SimpleNamespace(val_r2=table[size]))
    return replication.select_size("GRU", [128, 256, 512], *[None] * 7, quick=False)


def test_grid_edge_extension_repeats_while_the_gain_is_at_least_0_01(monkeypatch):
    # Up: 1024 wins by 0.02 (new edge), 2048 by 0.015 (new edge), 4096 gains 0.005: stop at 2048.
    best, scored = _select(monkeypatch, {128: .3, 256: .4, 512: .5, 1024: .52, 2048: .535, 4096: .54})
    assert best == 2048 and 4096 in scored
    # Down: 64 wins by 0.02, 32 by 0.01 (counts), 16 gains 0.005: stop at 32.
    best, scored = _select(monkeypatch, {128: .5, 256: .4, 512: .3, 64: .52, 32: .53, 16: .535})
    assert best == 32 and 16 in scored


def test_grid_edge_extension_stops_after_one_failed_step_and_not_at_interior(monkeypatch):
    best, scored = _select(monkeypatch, {128: .3, 256: .4, 512: .5, 1024: .504})
    assert best == 512 and 2048 not in scored
    best, scored = _select(monkeypatch, {128: .3, 256: .5, 512: .4})
    assert best == 256 and set(scored) == {128, 256, 512}
