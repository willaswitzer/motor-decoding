"""Gates for corruption-augmented training (experiments/corruption_training.py; spec
docs/specs/dropout-sweep-v1.md): bit identity with the existing training paths, known answers for
the per-chunk corruption, and mutants the tests must catch."""
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "experiments"))
sys.path.insert(0, str(REPO))
import channel_corruption as C
import channel_loss_random as h1
import corruption_training as A
from decoders import causal_gaussian_smooth
from decoders.rnn import GRUDecoder, silence_units

L = A.KERNEL_HISTORY
RNG = np.random.default_rng(3)
T, N = 3000, 12
COUNTS = RNG.poisson(np.linspace(0.05, 1.5, N), size=(T, N)).astype(np.int64)
X = causal_gaussian_smooth(COUNTS, h1.SMOOTH_SD_BINS)
TRAIN = np.zeros(T, bool); TRAIN[:2100] = True
VAL = np.zeros(T, bool); VAL[2100:2550] = True
Y = np.stack([np.convolve(COUNTS[:, :6].sum(1), np.ones(5) / 5, "same"),
              np.convolve(COUNTS[:, 6:].sum(1), np.ones(5) / 5, "same")], 1).astype(np.float32)
SIGMA, Q99 = C.unit_stats(COUNTS, X, TRAIN)
SMALL = dict(hidden=16, max_epochs=2, patience=5, batch=16)


def states_equal(a, b):
    sa, sb = a.net.state_dict(), b.net.state_dict()
    return sa.keys() == sb.keys() and all(torch.equal(sa[k], sb[k]) for k in sa)


def test_rate_zero_trains_bit_identically_to_the_plain_gru():
    plain = GRUDecoder(**SMALL, seed=4).fit(X, Y, TRAIN, VAL)
    aug = A.AugmentedGRUDecoder(max_rate=0.0, **SMALL, seed=4).fit(X, Y, TRAIN, VAL, counts=COUNTS)
    assert states_equal(plain, aug)


def test_zeroing_only_trains_bit_identically_to_channel_dropout():
    dropout = GRUDecoder(**SMALL, unit_dropout=0.5, seed=4).fit(X, Y, TRAIN, VAL)
    aug = A.AugmentedGRUDecoder(max_rate=0.5, types=("zeroing",), **SMALL, seed=4).fit(X, Y, TRAIN, VAL, counts=COUNTS)
    assert states_equal(dropout, aug)
    # Mutant: a different mix is not identical (the test can fail).
    mixed = A.AugmentedGRUDecoder(max_rate=0.5, **SMALL, seed=4).fit(X, Y, TRAIN, VAL, counts=COUNTS)
    assert not states_equal(dropout, mixed)


def fitted_stats():
    d = A.AugmentedGRUDecoder(max_rate=0.5, **SMALL, seed=1)
    d.x_mu, d.x_sd = X[TRAIN].mean(0), X[TRAIN].std(0) + 1e-6
    return d


def batch(starts, chunk=100):
    idx = torch.from_numpy(np.array(starts)).long()[:, None] + torch.arange(chunk)
    d = fitted_stats()
    Xz = torch.from_numpy(((X - d.x_mu) / d.x_sd).astype(np.float32))
    return d, idx, Xz[idx]


PAD = np.vstack([np.zeros((L, N), COUNTS.dtype), COUNTS])


def test_zeroing_only_augment_equals_silence_units():
    d, idx, xb = batch([3, 400, 900, 1500])
    d.types = ("zeroing",)
    zero_z = torch.from_numpy((-d.x_mu / d.x_sd).astype(np.float32))
    torch.manual_seed(7)
    want, _ = silence_units(xb, zero_z, 0.5)
    torch.manual_seed(7)
    got = d.augment(xb, idx, PAD, zero_z, SIGMA, Q99, np.random.default_rng(0))
    assert torch.equal(got, want)


def test_rate_zero_augment_leaves_the_batch_clean():
    d, idx, xb = batch([3, 400])
    d.max_rate = 0.0
    zero_z = torch.from_numpy((-d.x_mu / d.x_sd).astype(np.float32))
    assert torch.equal(d.augment(xb, idx, PAD, zero_z, SIGMA, Q99, np.random.default_rng(0)), xb)


@pytest.mark.parametrize("start", [3, 1200])
def test_chunk_corruption_matches_whole_session_item17(start):
    """Deterministic types: the chunk computation equals item 17 on the whole session, sliced."""
    units = np.array([1, 4, 9])
    window = PAD[start:start + L + 100]
    for kind, level in [("gain", 2.0), ("gain", 0.5), ("stuck high", None)]:
        got = A.corrupt_chunk(window, units, [kind] * 3, [level] * 3, SIGMA, Q99, np.random.default_rng(0),
                              n_pad=max(0, L - start))
        whole, _ = C.corrupt_counts(COUNTS, units, kind, level, SIGMA, Q99, np.random.default_rng(0), (0, T - 1))
        want = causal_gaussian_smooth(whole[:, units], h1.SMOOTH_SD_BINS)[start:start + 100]
        assert np.allclose(got, want, atol=1e-6), (kind, level)


def test_noise_is_added_to_counts_then_clipped_then_smoothed():
    units = np.array([0, 5])
    window = PAD[500:500 + L + 100]
    got = A.corrupt_chunk(window, units, ["gaussian"] * 2, [2.0] * 2, SIGMA, Q99, np.random.default_rng(11))
    noise = np.random.default_rng(11).normal(0.0, 1.0, size=(len(window), 2)) * (2.0 * SIGMA[units])
    clipped = np.maximum(window[:, units] + noise, 0.0)
    assert np.array_equal(got, causal_gaussian_smooth(clipped, h1.SMOOTH_SD_BINS)[L:])
    assert (got >= 0).all()                                            # clipping holds
    # Mutant: noise added after smoothing.
    mutant = causal_gaussian_smooth(window[:, units], h1.SMOOTH_SD_BINS)[L:] + noise[L:]
    assert not np.allclose(got, mutant)
    # Mutant: no clipping (sparse unit 0 goes negative).
    assert (causal_gaussian_smooth(window[:, units] + noise, h1.SMOOTH_SD_BINS)[L:] < 0).any()


def test_augment_z_scores_with_clean_training_stats_and_holds_type_per_chunk(monkeypatch):
    d, idx, xb = batch([800])
    d.types = ("gain",)
    monkeypatch.setattr(A, "LEVELS", {**A.LEVELS, "gain": [2.0]})
    monkeypatch.setattr(A, "sample_mask", lambda b, n, r: torch.ones(b, 1, n, dtype=torch.bool))
    zero_z = torch.from_numpy((-d.x_mu / d.x_sd).astype(np.float32))
    got = d.augment(xb, idx, PAD, zero_z, SIGMA, Q99, np.random.default_rng(0)).numpy()[0]
    smoothed = causal_gaussian_smooth(2.0 * PAD[800:800 + L + 100], h1.SMOOTH_SD_BINS)[L:]
    want = (smoothed - d.x_mu) / d.x_sd
    assert np.allclose(got, want, atol=1e-5)                           # one type for the whole chunk
    # Mutant: z-scored with the corrupted statistics.
    mutant = (smoothed - smoothed.mean(0)) / (smoothed.std(0) + 1e-6)
    assert not np.allclose(got, mutant, atol=1e-3)


def test_cross_talk_is_held_out():
    assert "cross-talk" not in A.TYPES
    d = A.AugmentedGRUDecoder()
    assert "cross-talk" not in d.params()["train_corruption"]["types"]
    # Mutant: a mix that allows cross-talk changes the cache identity.
    m = A.AugmentedGRUDecoder(types=A.TYPES + ("cross-talk",))
    assert m.params() != d.params()


def test_params_name_the_scheme_and_source():
    p = A.AugmentedGRUDecoder(hidden=256, seed=1).params()
    assert p["unit_dropout"] == 0.0 and p["train_corruption"]["max_rate"] == 0.5
    assert p["train_corruption"]["source_sha"] == A.source_sha()
