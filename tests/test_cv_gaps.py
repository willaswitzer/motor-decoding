"""Gap tests for blocked CV (spec docs/specs/uncertainty-and-blocked-cv-v1.md, code
precondition 1): no training input may be built from an excluded bin (validation, test or
purged) when training lies on both sides of a held-out block.

Every test uses a synthetic session with a GAP: training bins on both sides of an excluded
block. The held-out block's inputs (and, for Kalman, its kinematics) are NaN, so any
training input built from them turns the fit's weights NaN: "finite weights" is the
evidence that nothing reached the block. Each test also runs a MUTANT (the unfixed
function, or the guard switched off) and requires it to fail, so the test is shown to
detect the leak it is about.

Usage:  python -m pytest tests/test_cv_gaps.py -v -s
"""
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
import decoders.linear as linear
import decoders.rnn as rnn
from decoders import KalmanDecoder, WienerDecoder
from decoders.linear import rows_reaching, transition_pairs
from decoders.rnn import MIN_LOSS_BINS, GRUDecoder, chunk_starts
from decoders.transformer import TransformerDecoder

T = 1200
N_UNITS = 8
PURGE = 60                      # bins (1.2 s), the spec's purge
VAL = slice(100, 250)           # validation block (before the test block)
TEST = slice(500, 700)          # held-out block with training on both sides


SMOOTH_REACH = 10               # bins after a block whose smoothed features carry its spikes
GAP = 12                        # bins with no trial before each block (real data: >= 12)


def masks(purged=True):
    """train, val, excluded, held_out [T].
    excluded (for chunk_starts) = validation + test + the purge after each block.
    held_out (for the Wiener and Kalman guards) = validation + test + the smoothing
    kernel's reach after each block: the bins whose features carry held-out data.
    Training = every bin not excluded, except bins 0-9 and the GAP bins before each block
    (no trial there, as in the real data); unpurged: the same without the purge."""
    val = np.zeros(T, bool)
    val[VAL] = True
    test = np.zeros(T, bool)
    test[TEST] = True
    held_out = val | test
    held_out[VAL.stop:VAL.stop + SMOOTH_REACH] = True
    held_out[TEST.stop:TEST.stop + SMOOTH_REACH] = True
    excluded = val | test
    excluded[VAL.stop:VAL.stop + PURGE] = True
    excluded[TEST.stop:TEST.stop + PURGE] = True
    if purged:
        train = ~excluded
    else:
        train = ~(val | test)
    train[:10] = False
    train[VAL.start - GAP:VAL.start] = False
    train[TEST.start - GAP:TEST.start] = False
    return train, val, excluded, held_out


def session(rng):
    """Synthetic features X [T, N] and velocity y [T, 2]; X is NaN on the test block."""
    y = np.cumsum(rng.normal(size=(T, 2)), 0) * 0.1
    X = (y @ rng.normal(size=(2, N_UNITS)) + rng.normal(size=(T, N_UNITS))).astype(np.float32)
    X[TEST] = np.nan
    return X, y.astype(np.float32)


def chunk_starts_unfixed(train, chunk, burn_in):
    """MUTANT: chunk_starts as it was before the fix (git 4849656), verbatim logic."""
    last_train_bin = np.flatnonzero(train)[-1]
    starts = np.arange(0, last_train_bin - chunk + 2)
    running_count = np.concatenate([[0], np.cumsum(train)])
    n_loss_bins = running_count[starts + chunk] - running_count[starts + burn_in]
    return starts[n_loss_bins >= MIN_LOSS_BINS]


def chunks_hitting(starts, chunk, excluded):
    """How many chunks [s, s + chunk) contain an excluded bin."""
    return int(sum(excluded[s:s + chunk].any() for s in starts))


# ----------------------------------------------------------------------- chunk_starts
@pytest.mark.parametrize("chunk", [100, 50])          # GRU chunk, Transformer window
def test_no_chunk_contains_an_excluded_bin(chunk):
    train, _, excluded, _ = masks()
    fixed = chunk_starts(train, chunk, 10, excluded)
    unfixed = chunk_starts_unfixed(train, chunk, 10)
    after = fixed[fixed > TEST.stop]
    print(f"\nchunk {chunk}: fixed {len(fixed)} starts, {chunks_hitting(fixed, chunk, excluded)} "
          f"hit excluded; unfixed {len(unfixed)} starts, "
          f"{chunks_hitting(unfixed, chunk, excluded)} hit excluded; "
          f"fixed starts after the test block: {len(after)}")
    assert chunks_hitting(fixed, chunk, excluded) == 0
    assert chunks_hitting(unfixed, chunk, excluded) > 0      # the mutant leaks
    assert len(after) > 0                                     # training after the block is used


def test_chunk_starts_unchanged_when_training_comes_first():
    """Experiment A layout (training, then validation, then test): the fix changes nothing."""
    rng = np.random.default_rng(0)
    train = np.zeros(T, bool)
    train[:800] = rng.random(800) > 0.1             # training trials with inter-trial gaps
    excluded = np.zeros(T, bool)
    excluded[820:] = True
    for chunk in [100, 50]:
        assert np.array_equal(chunk_starts(train, chunk, 10, excluded),
                              chunk_starts_unfixed(train, chunk, 10))
        assert np.array_equal(chunk_starts(train, chunk, 10, None),
                              chunk_starts_unfixed(train, chunk, 10))


@pytest.mark.parametrize("make", [
    # 8 epochs x 8 chunks: about 14% of the unfixed starts cross the NaN block, so 64
    # draws all missing it has probability about 6e-5 (the seed is fixed).
    lambda: GRUDecoder(hidden=16, max_epochs=8, patience=8, seed=0),
    lambda: TransformerDecoder(d_model=16, n_heads=2, max_epochs=8, patience=8, seed=0),
], ids=["GRU", "Transformer"])
def test_deep_fit_never_reads_the_test_block(make, monkeypatch):
    """End to end: the test block's inputs are NaN. A spy on the training loss records
    whether any training chunk's prediction is NaN anywhere (a NaN input poisons its own
    output and, through the state or attention, every later one in the chunk); it then
    returns a finite loss so training carries on."""
    rng = np.random.default_rng(1)
    X, y = session(rng)
    train, val, excluded, _ = masks()
    real_loss = rnn.chunk_loss

    def run(starts_function):
        seen = []

        def spy(prediction, target, weight):
            seen.append(bool(torch.isnan(prediction).any()))
            return real_loss(torch.nan_to_num(prediction), target, weight)

        monkeypatch.setattr(rnn, "chunk_loss", spy)
        monkeypatch.setattr(rnn, "chunk_starts", starts_function)
        model = make().fit(X, y, train, val, excluded)
        finite = all(bool(torch.isfinite(p).all()) for p in model.net.state_dict().values())
        return sum(seen), len(seen), finite

    fixed_nan, n_batches, fixed_finite = run(chunk_starts)
    mutant_nan, _, _ = run(lambda tr, c, b, ex=None: chunk_starts_unfixed(tr, c, b))
    print(f"\n{make().__class__.__name__}: fixed {fixed_nan}/{n_batches} batches saw a test-block "
          f"input (weights finite {fixed_finite}); mutant {mutant_nan} batches")
    assert fixed_nan == 0 and fixed_finite
    assert mutant_nan > 0                                     # the mutant leaks


# Constructed layout (deterministic): training bins 0-19, a held-out block 20-119, training
# bins 120-159. Both chunk lengths (100, 50) exceed the 20 bins before the block and the 40
# after it, so every chunk the unfixed rule can start crosses the block: the unfixed
# function fails every time, whatever is drawn.
CROSS_T, CROSS_BLOCK = 160, slice(20, 120)


def crossing_layout():
    train = np.ones(CROSS_T, bool)
    train[CROSS_BLOCK] = False
    held_out = ~train
    return train, held_out


@pytest.mark.parametrize("chunk", [100, 50])
def test_constructed_layout_every_unfixed_chunk_crosses(chunk):
    train, held_out = crossing_layout()
    unfixed = chunk_starts_unfixed(train, chunk, 10)
    fixed = chunk_starts(train, chunk, 10, held_out)
    print(f"\nconstructed, chunk {chunk}: unfixed {len(unfixed)} starts, "
          f"{chunks_hitting(unfixed, chunk, held_out)} cross; fixed {len(fixed)} starts")
    assert len(unfixed) > 0
    assert chunks_hitting(unfixed, chunk, held_out) == len(unfixed)   # every one crosses
    assert len(fixed) == 0              # no legal chunk: the fixed rule offers none


class _Stop(Exception):
    pass


@pytest.mark.parametrize("make", [
    lambda: GRUDecoder(hidden=16, max_epochs=5, seed=0),
    lambda: TransformerDecoder(d_model=16, n_heads=2, max_epochs=5, seed=0),
], ids=["GRU", "Transformer"])
def test_constructed_layout_mutant_fit_reads_the_block_in_every_batch(make, monkeypatch):
    """End to end on the constructed layout: with the unfixed chunk_starts, every training
    batch's prediction is NaN (the block's inputs are NaN). The layout's 60 training bins
    give one one-chunk batch per epoch; the spy records 5 batches (5 epochs), then stops
    the fit before it would restore a best epoch (there is none: validation is NaN)."""
    rng = np.random.default_rng(4)
    y = (np.cumsum(rng.normal(size=(CROSS_T, 2)), 0) * 0.1).astype(np.float32)
    X = (y @ rng.normal(size=(2, N_UNITS)) + rng.normal(size=(CROSS_T, N_UNITS))).astype(np.float32)
    X[CROSS_BLOCK] = np.nan
    train, held_out = crossing_layout()
    seen = []

    def spy(prediction, target, weight):
        seen.append(bool(torch.isnan(prediction).any()))
        if len(seen) == 5:
            raise _Stop
        return rnn.chunk_loss.__wrapped__(torch.nan_to_num(prediction), target, weight)

    spy.__wrapped__ = rnn.chunk_loss
    monkeypatch.setattr(rnn, "chunk_loss", spy)
    monkeypatch.setattr(rnn, "chunk_starts", lambda tr, c, b, ex=None: chunk_starts_unfixed(tr, c, b))
    with pytest.raises(_Stop):
        make().fit(X, y, train, held_out, held_out)
    print(f"\n{make().__class__.__name__}, mutant on the constructed layout: NaN in {sum(seen)}/{len(seen)} batches")
    assert all(seen)


# ------------------------------------------------------------------ Wiener lag stacking
def test_wiener_lag_window_never_reaches_an_excluded_bin(monkeypatch):
    rng = np.random.default_rng(2)
    X, y = session(rng)
    train, _, _, held_out = masks()
    n_lags = 40
    assert len(rows_reaching(held_out, train, -(n_lags - 1), 0)) == 0      # the purge suffices
    model = WienerDecoder(n_lags=n_lags, alpha=10.0).fit(X, y, train, held_out)
    assert np.isfinite(model.W).all()
    # Unpurged mask: training rows right after the test block -> the guard raises.
    train_unpurged, _, _, _ = masks(purged=False)
    with pytest.raises(ValueError, match="lag window"):
        WienerDecoder(n_lags=n_lags, alpha=10.0).fit(X, y, train_unpurged, held_out)
    # Mutant: guard off -> the lag stack reads the NaN block.
    monkeypatch.setattr(linear, "check_reach", lambda *a, **k: None)
    mutant = WienerDecoder(n_lags=n_lags, alpha=10.0).fit(X, y, train_unpurged, held_out)
    print(f"\nWiener: purged fit finite; unpurged raises; mutant W finite {np.isfinite(mutant.W).all()}")
    assert not np.isfinite(mutant.W).all()


# ------------------------------------------------- Kalman pairs, lag and acceleration
def test_transition_pairs_never_span_a_gap():
    train, _, _, _ = masks()
    pair = transition_pairs(train)
    t = np.flatnonzero(pair)
    assert train[t].all() and train[t + 1].all()
    mutant = train[1:] | train[:-1]                  # MUTANT: one end in training suffices
    tm = np.flatnonzero(mutant)
    assert not (train[tm].all() and train[tm + 1].all())


def test_kalman_never_reads_an_excluded_bin(monkeypatch):
    """Neural input (lag) and kinematics (acceleration finite difference, transition
    pairs) are NaN on the test block; finite A and H mean no training row used them."""
    rng = np.random.default_rng(3)
    X, y = session(rng)
    y[TEST] = np.nan
    position = np.cumsum(np.nan_to_num(y), 0) * 0.02
    position[TEST] = np.nan
    train, _, _, held_out = masks()
    model = KalmanDecoder(state="pva", lag=2, q_scale=0.1, r_shrink=0.5).fit(
        X, y, train, position=position, held_out=held_out)
    assert np.isfinite(model.A).all() and np.isfinite(model.H).all()

    # Training bins adjacent to the test block on both sides (no purge, no gap).
    train_adjacent = np.ones(T, bool)
    train_adjacent[TEST] = False
    train_adjacent[:10] = False
    test_only = np.zeros(T, bool)
    test_only[TEST] = True
    with pytest.raises(ValueError):
        KalmanDecoder(state="pva", lag=2).fit(X, y, train_adjacent, position=position,
                                              held_out=test_only)
    # Mutant: guard off -> the delayed input and the finite difference read the NaN block.
    monkeypatch.setattr(linear, "check_reach", lambda *a, **k: None)
    # The NaN rows either make the fit's least squares fail outright or give NaN weights;
    # both show that a training row read the held-out block.
    try:
        mutant = KalmanDecoder(state="pva", lag=2).fit(X, y, train_adjacent, position=position,
                                                       held_out=test_only)
        mutant_failed = not (np.isfinite(mutant.A).all() and np.isfinite(mutant.H).all())
    except np.linalg.LinAlgError:
        mutant_failed = True
    print(f"\nKalman: purged fit finite; adjacent raises; mutant reads the block: {mutant_failed}")
    assert mutant_failed


def test_guards_silent_on_the_experiment_a_layout():
    """Training first, then validation and test after an inter-trial gap: no guard fires."""
    train = np.zeros(T, bool)
    train[10:800] = True
    held_out = np.zeros(T, bool)
    held_out[813:] = True                            # >= 12-bin gap, as between real trials
    assert len(rows_reaching(held_out, train, -39, 0)) == 0
    assert len(rows_reaching(held_out, train, -1, 1)) == 0
