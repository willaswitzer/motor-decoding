"""Tests for item 13 (experiments/per_area.py): the rule-10 selector, the effect signs and
the cache keys of the unit sets. No decoder is trained.

Usage:  python -m pytest tests/test_per_area.py -v
"""
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "experiments"))
sys.path.insert(0, str(REPO))
import channel_loss_random as channel_loss
import model_cache
import per_area


def test_rule10_interior_best_is_not_extended(monkeypatch):
    """a's best (2) is interior; b's best (0.0) is at an edge with no allowed step."""
    grid = {"a": [1, 2, 3], "b": [0.0, 0.5]}
    score = lambda p: -(p["a"] - 2) ** 2 + (0.1 if p["b"] == 0.0 else 0.0)
    monkeypatch.setitem(per_area.STEP, "a", lambda v, up: v + 1 if up else v - 1)
    monkeypatch.setitem(per_area.STEP, "b", lambda v, up: None)
    best, _, scores = per_area.select_with_rule10(grid, score)
    assert best == {"a": 2, "b": 0.0} and len(scores) == 6     # only the grid was scored


def test_rule10_extends_while_the_gain_is_at_least_0_01():
    grid = {"alpha": [1e2, 1e3, 1e4]}
    values = {1e2: 0.1, 1e3: 0.2, 1e4: 0.3, 1e5: 0.35, 1e6: 0.355, 1e7: 0.5}
    best, best_score, scores = per_area.select_with_rule10(grid, lambda p: values[p["alpha"]])
    assert best["alpha"] == 1e5 and np.isclose(best_score, 0.35)   # 1e6 gains 0.005: stop
    assert 1e7 not in [k[0] for k in scores]


def test_rule10_respects_bounds():
    # r_shrink at its top edge 0.5 steps to 0.75 and 1.0, never beyond 1.
    grid = {"r_shrink": [0.0, 0.5]}
    best, _, scores = per_area.select_with_rule10(grid, lambda p: p["r_shrink"])
    assert best["r_shrink"] == 1.0 and max(k[0] for k in scores) == 1.0
    # lag at its lower edge 0 cannot step below 0.
    grid = {"lag": [0, 2]}
    best, _, scores = per_area.select_with_rule10(grid, lambda p: -p["lag"])
    assert best["lag"] == 0 and min(k[0] for k in scores) == 0


def test_effect_signs_are_m1_minus_pmd():
    m1 = np.array([[0.8, 0.8, 0.8]])
    pmd = np.array([[0.5, 0.6, 0.7]])
    effect, se = per_area.thinned_effect(m1, pmd)
    assert np.isclose(effect, 0.2) and np.isclose(se, np.sqrt(0.01 / 3))
    effect, se = per_area.unmatched_effect(pmd, np.array([0.8]))
    assert np.isclose(effect, 0.2) and np.isclose(se, np.sqrt(0.01 / 3))


def test_unit_set_cache_keys_are_distinct():
    """Same units, train and val masks; only the set spec differs (area, draw, thinning):
    every key differs, and none equals the Experiment A key for those units."""
    T = 100
    train = np.zeros(T, bool); train[:70] = True
    val = np.zeros(T, bool); val[70:85] = True
    units = np.arange(34)
    decoder = channel_loss.deep_decoder("GRU", 1)
    target = {"variables": ["vx", "vy"], "label_time": "bin_end"}

    def key(set_spec):
        spec = dict(channel_loss.INPUT_SPEC) if set_spec is None else {**channel_loss.INPUT_SPEC, "unit_set": set_spec}
        return model_cache.cache_key(model_cache.cache_config(decoder, spec, target, "s", units, train, val, source="x"))

    specs = [None, {"kind": "unthinned", "area": "M1"},
             {"kind": "thinned", "area": "M1", "draw": 0, "thinning_seed": 2000, "pairs_hash": "a"},
             {"kind": "thinned", "area": "M1", "draw": 1, "thinning_seed": 2001, "pairs_hash": "b"},
             {"kind": "thinned", "area": "PMd", "draw": 0, "thinning_seed": 2000, "pairs_hash": "a"}]
    keys = [key(s) for s in specs]
    assert len(set(keys)) == len(keys)
