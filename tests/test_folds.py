"""Fold-construction tests for blocked CV (spec docs/specs/uncertainty-and-blocked-cv-v1.md,
Part B and code precondition 2), on the real day-0 trial layout (no decoder is trained).

Checks: the test folds partition the trials into contiguous time blocks; train,
validation and test never overlap; validation is the 27 trials next to the test fold;
no training or validation bin lies within PURGE_BINS after a block that is not its own;
no training chunk (GRU 100 bins, Transformer 50) contains an excluded bin; no Wiener or
Kalman training row reaches held-out data (lag window plus smoothing). A mutant with no
purge must fail the reach check.

Usage:  python -m pytest tests/test_folds.py -v -s
"""
import sys
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "experiments"))
sys.path.insert(0, str(REPO))
import folds as folds_module
from data import get_session, list_sessions
from decoders.linear import rows_reaching
from decoders.rnn import chunk_starts

WIENER_LAGS = 40
KALMAN_LAG = 2


@pytest.fixture(scope="module")
def trial_ids():
    return get_session(list_sessions().path[0])["trial_ids"]


def test_test_folds_partition_the_trials_in_time_order(trial_ids):
    trials = folds_module.trial_order(trial_ids)
    folds = folds_module.make_folds(trial_ids)
    stacked = np.concatenate([f.test_trials for f in folds])
    print(f"\nfold sizes {[len(f.test_trials) for f in folds]}; val sizes {[len(f.val_trials) for f in folds]}")
    assert np.array_equal(stacked, trials)                           # every trial once, in order
    for f in folds:
        index = np.searchsorted(trials, f.test_trials)
        assert np.all(np.diff(index) == 1)                           # contiguous


def test_masks_disjoint_and_validation_next_to_test(trial_ids):
    trials = folds_module.trial_order(trial_ids)
    n_val = int(round(folds_module.VAL_FRACTION * len(trials)))
    for f in folds_module.make_folds(trial_ids):
        assert not (f.train & f.val).any() and not (f.train & f.test).any() and not (f.val & f.test).any()
        assert len(f.val_trials) == n_val
        test_index, val_index = np.searchsorted(trials, f.test_trials), np.searchsorted(trials, f.val_trials)
        if f.k == 1:
            assert val_index[0] == test_index[-1] + 1
        else:
            assert val_index[-1] == test_index[0] - 1
        assert np.all(np.diff(val_index) == 1)
        assert f.test.sum() == np.isin(trial_ids, f.test_trials).sum()  # test never purged


def test_purge(trial_ids):
    P = folds_module.PURGE_BINS
    for f in folds_module.make_folds(trial_ids):
        test_span = folds_module.span(trial_ids, f.test_trials)
        val_span = folds_module.span(trial_ids, f.val_trials)
        for stop in [s for _, s in folds_module.runs(test_span)] + [s for _, s in folds_module.runs(val_span)]:
            assert not f.train[stop:stop + P].any()
        for _, stop in folds_module.runs(test_span):
            assert not f.val[stop:stop + P].any()
        for _, stop in folds_module.runs(~(test_span | val_span)):
            assert not f.val[stop:stop + P].any()


@pytest.mark.parametrize("chunk", [100, 50])
def test_no_training_chunk_contains_an_excluded_bin(trial_ids, chunk):
    held = []
    for f in folds_module.make_folds(trial_ids):
        starts = chunk_starts(f.train, chunk, 10, f.excluded)
        hits = sum(f.excluded[s:s + chunk].any() for s in starts)
        assert hits == 0 and len(starts) > 0
        test_stop = np.flatnonzero(f.test)[-1]
        held.append(int((starts > test_stop).sum()))
    print(f"\nchunk {chunk}: starts after the test fold per fold {held}")
    assert all(n > 0 for n in held[:-1])                 # training after the test fold is used


def test_linear_training_rows_never_reach_held_out_data(trial_ids):
    for f in folds_module.make_folds(trial_ids):
        assert len(rows_reaching(f.held_out, f.train, -(WIENER_LAGS - 1), 0)) == 0
        assert len(rows_reaching(f.held_out, f.train, -KALMAN_LAG, -KALMAN_LAG)) == 0
        assert len(rows_reaching(f.held_out, f.train, -1, 1)) == 0
        # Raw spikes: lag window plus the smoothing kernel never reaches a held-out span.
        spans = folds_module.span(trial_ids, f.test_trials) | folds_module.span(trial_ids, f.val_trials)
        reach = WIENER_LAGS - 1 + folds_module.SMOOTH_REACH_BINS
        assert len(rows_reaching(spans, f.train, -reach, 0)) == 0


def test_mutant_without_purge_fails_the_reach_check(trial_ids, monkeypatch):
    monkeypatch.setattr(folds_module, "PURGE_BINS", 0)
    reached = sum(len(rows_reaching(f.held_out, f.train, -(WIENER_LAGS - 1), 0))
                  for f in folds_module.make_folds(trial_ids))
    print(f"\nno purge: {reached} Wiener training rows reach held-out data")
    assert reached > 0
