"""Known-answer tests for item 16's draw logic (experiments/electrode_loss.py; spec
docs/specs/electrode-loss-v1.md), on a toy array where the answer is known by hand, plus mutants
the tests must catch."""
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "experiments"))
sys.path.insert(0, str(REPO))
import electrode_loss as E

# Toy pool: 6 units on 8 electrodes. Electrode 0 carries units 0, 1, 2; electrode 3 carries 3, 4;
# electrode 5 carries unit 5; electrodes 1, 2, 4, 6, 7 carry none.
ELEC = np.array([0, 0, 0, 3, 3, 5])


def lost_rule_holds(fn):
    """Every unit on a lost electrode is lost, and no other unit, for every subset of electrodes."""
    for mask in range(1 << 8):
        lost = np.array([e for e in range(8) if mask >> e & 1])
        want = [u for u in range(len(ELEC)) if ELEC[u] in set(lost.tolist())]
        if list(fn(ELEC, lost)) != want:
            return False
    return True


def test_every_unit_on_a_lost_electrode_is_lost_and_no_other():
    assert E.lost_by_electrode(ELEC, np.array([0])).tolist() == [0, 1, 2]
    assert E.lost_by_electrode(ELEC, np.array([3, 7])).tolist() == [3, 4]
    assert lost_rule_holds(E.lost_by_electrode)


def test_mutant_one_unit_per_electrode_is_caught():
    def mutant(elec_of_unit, lost):
        _, first = np.unique(elec_of_unit, return_index=True)
        return sorted(int(i) for i in first if elec_of_unit[i] in set(lost.tolist()))
    assert not lost_rule_holds(mutant)


def covers_whole_pool(draws, n_electrodes):
    drawn = np.concatenate([x for f in E.FRACS for x in draws[f]])
    return set(drawn.tolist()) == set(range(n_electrodes))


def test_electrode_draws_use_the_whole_pool_and_reproduce():
    a, b = E.electrode_draws(192), E.electrode_draws(192)
    for f in E.FRACS:
        assert len(a[f]) == E.N_DRAWS
        for x, y in zip(a[f], b[f]):
            assert np.array_equal(x, y) and len(x) == round(f * 192) and len(set(x.tolist())) == len(x)
    assert covers_whole_pool(a, 192)          # empty electrodes are drawn too (Willa's choice 1)
    assert covers_whole_pool(E.electrode_draws(8), 8)


def test_mutant_pool_restricted_to_unit_electrodes_is_caught():
    carrying = np.unique(ELEC)
    rng = np.random.default_rng(E.ELECTRODE_DRAW_SEED)
    mutant = {f: [np.sort(rng.choice(carrying, size=min(int(round(f * 8)), len(carrying)), replace=False))
                  for _ in range(E.N_DRAWS)] for f in E.FRACS}
    assert not covers_whole_pool(mutant, 8)


def test_matched_control_has_the_same_counts_and_reproduces():
    loss, _ = E.loss_sets(ELEC, 8, E.MATCHED_DRAW_SEED)
    again, _ = E.loss_sets(ELEC, 8, E.MATCHED_DRAW_SEED)
    for f in E.FRACS:
        for k in range(E.N_DRAWS):
            assert len(loss["matched unit"][f][k]) == len(loss["electrode"][f][k])
            assert np.array_equal(loss["matched unit"][f][k], again["matched unit"][f][k])
            assert len(set(loss["matched unit"][f][k])) == len(loss["matched unit"][f][k])


def test_rule13_reuses_the_electrode_draws():
    dedup = ELEC[[0, 2, 3, 5]]          # drop units 1 and 4
    full, e_full = E.loss_sets(ELEC, 8, E.MATCHED_DRAW_SEED)
    sub, e_sub = E.loss_sets(dedup, 8, [E.MATCHED_DRAW_SEED, 13])
    for f in E.FRACS:
        for k in range(E.N_DRAWS):
            assert np.array_equal(e_full[f][k], e_sub[f][k])
            kept_ids = np.array([0, 2, 3, 5])
            lost_full = set(full["electrode"][f][k].tolist())
            assert set(kept_ids[sub["electrode"][f][k]].tolist()) == lost_full & set(kept_ids.tolist())


def test_per_electrode_counts():
    assert E.per_electrode_counts(8, ELEC) == {0: 5, 1: 1, 2: 1, 3: 1}
