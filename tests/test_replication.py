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
