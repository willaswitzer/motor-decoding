"""Verification gates for the deep decoders (decoders/rnn.py, decoders/transformer.py).

Run before any real training run after a change to model, loss or data-pipeline code
(the /ml-engineer gates). Everything uses small synthetic Poisson spike counts, so the
file runs in seconds without loading NWB data.

This file starts with the channel-dropout spec (docstring of decoders/rnn.py): a dead unit
reads zero raw spikes, i.e. -mean/sd after z-scoring; survivors are not rescaled; a unit
is dead for a whole chunk; the per-chunk loss rate is drawn from U(0, max_rate).

Usage:  python -m pytest tests/test_rnn_gates.py -v -s
"""
import sys
from pathlib import Path

import numpy as np
import torch

# The tests import the decoders package from the repo root.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from decoders import rnn
from decoders.rnn import GRUDecoder, silence_units

SEED = 0
N_CHUNKS = 2000          # enough chunks that the mean dead fraction is within ~0.005
CHUNK_BINS = 5
N_UNITS = 200            # enough units that one chunk's dead fraction pins down its rate
MAX_RATE = 0.5           # the rate the channel-loss experiments train with
MEAN_RATE_TOLERANCE = 0.02
# Spread of per-chunk dead fractions: about 0.14 if each chunk draws its own rate from
# U(0, 0.5), but only about 0.03 if every chunk used one fixed rate of 0.25.
MIN_SPREAD_OF_CHUNK_FRACTIONS = 0.1


def make_zscored_batch():
    """
    Synthetic z-scored batch, built the way GRUDecoder.fit builds its inputs.
    Returns (batch [N_CHUNKS, CHUNK_BINS, N_UNITS], dead_value [N_UNITS]), where
    dead_value is each unit's z-score of zero raw spikes.
    """
    rng = np.random.default_rng(SEED)
    firing_means = rng.uniform(0.2, 3.0, size=N_UNITS)
    raw_counts = rng.poisson(firing_means, size=(N_CHUNKS, CHUNK_BINS, N_UNITS))
    unit_mean = raw_counts.reshape(-1, N_UNITS).mean(0)
    unit_sd = raw_counts.reshape(-1, N_UNITS).std(0) + 1e-6
    batch = torch.from_numpy(((raw_counts - unit_mean) / unit_sd).astype(np.float32))
    dead_value = torch.from_numpy((-unit_mean / unit_sd).astype(np.float32))
    return batch, dead_value


def test_silenced_units_read_zero_raw_spikes_and_survivors_are_untouched():
    torch.manual_seed(SEED)
    batch, dead_value = make_zscored_batch()
    silenced, dead = silence_units(batch, dead_value, MAX_RATE)

    # The mask is per chunk and per unit, with a time axis of 1: a dead unit stays dead.
    assert dead.shape == (N_CHUNKS, 1, N_UNITS)
    assert silenced.shape == batch.shape
    dead_every_bin = dead.expand_as(batch)

    # Dead units read -mean/sd, which is nonzero for every unit here. Writing 0 in z-space
    # would be mean-imputation (the other failure mode) and fails this check.
    expected_dead_readings = dead_value.expand_as(batch)[dead_every_bin]
    dead_readings = silenced[dead_every_bin]
    n_dead_readings = int(dead_every_bin.sum())
    print(f"\ndead readings checked: {n_dead_readings}")
    print(f"dead value range (-mu/sd): {float(dead_value.min()):.4f} to {float(dead_value.max()):.4f}")
    print(f"max |dead reading - (-mu/sd)|: {float((dead_readings - expected_dead_readings).abs().max())}")
    print(f"dead readings equal to 0: {int((dead_readings == 0).sum())}")
    assert bool((dead_value != 0).all())
    assert torch.equal(dead_readings, expected_dead_readings)

    # Whole-chunk check on the output itself: for every (chunk, unit) marked dead, all
    # CHUNK_BINS bins hold the dead value, not just some of them.
    dead_value_every_bin = dead_value.expand_as(batch)
    bins_at_dead_value = (silenced == dead_value_every_bin).sum(dim=1)     # [N_CHUNKS, N_UNITS]
    dead_pairs = dead[:, 0, :]
    n_dead_pairs = int(dead_pairs.sum())
    n_partly_dead = int((bins_at_dead_value[dead_pairs] != CHUNK_BINS).sum())
    print(f"dead (chunk, unit) pairs: {n_dead_pairs}; dead for fewer than all {CHUNK_BINS} bins: {n_partly_dead}")
    assert n_partly_dead == 0

    # Live units pass through exactly: no 1/(1-r) rescaling.
    n_live_changed = int((silenced[~dead_every_bin] != batch[~dead_every_bin]).sum())
    print(f"live readings changed: {n_live_changed}")
    assert torch.equal(silenced[~dead_every_bin], batch[~dead_every_bin])


def test_loss_rate_is_drawn_per_chunk_from_uniform():
    torch.manual_seed(SEED)
    batch, dead_value = make_zscored_batch()
    _, dead = silence_units(batch, dead_value, MAX_RATE)

    # Overall dead fraction: dead (chunk, unit) pairs over all chunk x unit pairs.
    n_dead_pairs = int(dead.sum())
    n_pairs = N_CHUNKS * N_UNITS
    mean_fraction = n_dead_pairs / n_pairs
    print(f"\nmean dead fraction: {n_dead_pairs} / {n_pairs} = {mean_fraction:.4f} (expected {MAX_RATE / 2})")

    # Fraction of units dead in each chunk; their spread shows the rate varies by chunk.
    chunk_fractions = dead.float().mean(dim=(1, 2))
    spread = float(chunk_fractions.std())
    print(f"spread of per-chunk fractions: {spread:.4f} (U(0, 0.5) rate gives about 0.14)")

    # E[r] for r ~ U(0, max_rate) is max_rate / 2.
    assert abs(mean_fraction - MAX_RATE / 2) < MEAN_RATE_TOLERANCE
    # A wide spread means each chunk drew its own rate, not one shared rate.
    assert spread > MIN_SPREAD_OF_CHUNK_FRACTIONS
    # No chunk can lose more than max_rate of its units by much (binomial noise only).
    assert float(chunk_fractions.max()) < MAX_RATE + 0.15


def test_zero_max_rate_silences_nothing():
    torch.manual_seed(SEED)
    batch, dead_value = make_zscored_batch()
    silenced, dead = silence_units(batch, dead_value, 0.0)
    n_changed = int((silenced != batch).sum())
    print(f"\nmax_rate=0: dead units {int(dead.sum())}, readings changed {n_changed}")
    assert not bool(dead.any())
    assert torch.equal(silenced, batch)


def test_fit_passes_the_zero_spike_zscore_as_the_dead_value(monkeypatch):
    """Wiring check: GRUDecoder.fit hands silence_units the z-score of zero raw spikes,
    computed from training bins only."""
    rng = np.random.default_rng(SEED)
    n_bins = 1500
    n_units = 12
    spikes = rng.poisson(1.0, size=(n_bins, n_units)).astype(np.float32)
    velocity = rng.normal(size=(n_bins, 2)).astype(np.float32)
    train = np.zeros(n_bins, bool)
    train[:1000] = True
    val = np.zeros(n_bins, bool)
    val[1000:1250] = True

    # Record every dead_value fit passes in, then call the real function.
    seen_dead_values = []
    real_silence_units = rnn.silence_units

    def recording_silence_units(batch, dead_value, max_rate):
        seen_dead_values.append(dead_value.clone())
        return real_silence_units(batch, dead_value, max_rate)

    monkeypatch.setattr(rnn, "silence_units", recording_silence_units)
    decoder = GRUDecoder(hidden=8, max_epochs=1, unit_dropout=MAX_RATE, seed=SEED)
    decoder.fit(spikes, velocity, train, val)

    # Zero raw spikes, z-scored with the training-bin mean and SD that fit itself uses.
    train_mean = spikes[train].mean(0)
    train_sd = spikes[train].std(0) + 1e-6
    expected = torch.from_numpy(((0.0 - train_mean) / train_sd).astype(np.float32))
    assert len(seen_dead_values) > 0
    for dead_value in seen_dead_values:
        assert torch.allclose(dead_value, expected, atol=1e-6)
        assert bool((dead_value != 0).all())
