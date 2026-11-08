"""Blocked 5-fold CV folds (backlog item 9; also H6's folds). Spec:
docs/specs/uncertainty-and-blocked-cv-v1.md, Part B (frozen 2026-11-08).

  - The rewarded trials, in time order, are cut into N_FOLDS contiguous blocks
    (np.array_split: 37, 37, 36, 36, 36 trials on day 0).
  - Test fold k: validation (early stopping only) is the N_VAL trials (15% of all) just
    before fold k; for fold 1, just after it. Training: every other trial.
  - Masks are over bins and, like common.split_trials, hold trial bins only.
  - A block's SPAN runs from its first trial's first bin to its last trial's last bin, so
    inter-trial gaps inside a held-out block count as held out.
  - Purge: training and validation bins less than PURGE_BINS (1.2 s) after the end of
    any block that is not their own are dropped (training segments, the validation block
    and the test block are the blocks). Test bins are never dropped.
  - excluded (for decoders.rnn.chunk_starts): the validation and test spans plus every
    purged bin, so no training chunk contains one.
  - held_out (for the Wiener and Kalman guards): the validation and test spans plus
    SMOOTH_REACH_BINS after each, i.e. the bins whose smoothed features carry held-out
    spikes.
"""
from dataclasses import dataclass

import numpy as np

N_FOLDS = 5
VAL_FRACTION = 0.15
PURGE_BINS = 60            # 1.2 s: Transformer window 50 bins + smoothing kernel 10 bins
SMOOTH_REACH_BINS = 10     # causal half-Gaussian kernel length (4 SD of 2.5 bins)


@dataclass
class Fold:
    k: int                 # 1-based fold number
    test_trials: np.ndarray
    val_trials: np.ndarray
    train_trials: np.ndarray
    train: np.ndarray      # [T] bool
    val: np.ndarray        # [T] bool
    test: np.ndarray       # [T] bool
    excluded: np.ndarray   # [T] bool
    held_out: np.ndarray   # [T] bool


def trial_order(trial_ids):
    """Rewarded trial ids in time order (trial_ids >= 0 mark rewarded-trial bins)."""
    return np.unique(trial_ids[trial_ids >= 0])


def span(trial_ids, trials):
    """[T] bool: from the first bin of the first trial to the last bin of the last trial."""
    bins = np.flatnonzero(np.isin(trial_ids, trials))
    out = np.zeros(len(trial_ids), bool)
    out[bins[0]:bins[-1] + 1] = True
    return out


def runs(mask):
    """(start, stop) of each contiguous run of True in mask (stop exclusive)."""
    padded = np.concatenate([[False], mask, [False]])
    edges = np.flatnonzero(padded[1:] != padded[:-1])
    return list(zip(edges[::2], edges[1::2]))


def after(mask, n_bins):
    """[T] bool: the n_bins bins after the end of each run of mask."""
    out = np.zeros(len(mask), bool)
    for _, stop in runs(mask):
        out[stop:stop + n_bins] = True
    return out


def make_folds(trial_ids, n_folds=N_FOLDS):
    """The n_folds Fold objects for a session's trial_ids [T]."""
    trials = trial_order(trial_ids)
    blocks = np.array_split(np.arange(len(trials)), n_folds)
    n_val = int(round(VAL_FRACTION * len(trials)))
    folds = []
    for k, block in enumerate(blocks, start=1):
        if k == 1:
            val_index = np.arange(block[-1] + 1, block[-1] + 1 + n_val)
        else:
            val_index = np.arange(block[0] - n_val, block[0])
        test_trials, val_trials = trials[block], trials[val_index]
        train_trials = np.setdiff1d(trials, np.concatenate([test_trials, val_trials]))

        test_span, val_span = span(trial_ids, test_trials), span(trial_ids, val_trials)
        held_spans = test_span | val_span
        train_region = ~held_spans                     # training segments (with gaps)
        # Purge: training bins after the validation or test block; validation bins after
        # a training segment or the test block.
        purge_train = after(test_span, PURGE_BINS) | after(val_span, PURGE_BINS)
        purge_val = after(test_span, PURGE_BINS) | after(train_region, PURGE_BINS)
        train = np.isin(trial_ids, train_trials) & ~purge_train
        val = np.isin(trial_ids, val_trials) & ~purge_val
        test = np.isin(trial_ids, test_trials)

        excluded = held_spans | (purge_train & train_region)
        held_out = held_spans | after(test_span, SMOOTH_REACH_BINS) | after(val_span, SMOOTH_REACH_BINS)
        folds.append(Fold(k, test_trials, val_trials, train_trials, train, val, test, excluded, held_out))
    return folds
