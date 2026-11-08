"""Verification gates for the deep decoders (decoders/rnn.py, decoders/transformer.py).

Run before any real training run after a change to model, loss or data-pipeline code
(the /ml-engineer gates). Everything uses small synthetic Poisson spike counts, so the
file runs in seconds without loading NWB data.

Gates in this file:
  - Channel-dropout spec (docstring of decoders/rnn.py): a dead unit reads zero raw spikes,
    i.e. -mean/sd after z-scoring; survivors are not rescaled; a unit is dead for a whole
    chunk; the per-chunk loss rate is drawn from U(0, max_rate).
  - Eval-mode hygiene: predicting twice gives identical output; the block size and the
    rows argument only change float rounding (BLAS blocking depends on matrix shape).
  - Causality: changing the spikes at bin t changes no prediction before the first bin
    the decoder is meant to see it (t, or t + lag for the Kalman filter), and does change
    that bin; for all four decoders, on smoothed and on raw inputs.

Usage:  python -m pytest tests/test_rnn_gates.py -v -s
"""
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

# The tests import the decoders package from the repo root.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from decoders import KalmanDecoder, WienerDecoder, causal_gaussian_smooth, rnn
from decoders.rnn import GRUDecoder, silence_units
from decoders.transformer import TransformerDecoder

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


# ----------------------------------------------------------------------------- prediction
PREDICT_BINS = 12000           # more than one 5000-bin GRU block, so blocks really split
PREDICT_UNITS = 20
BIN_SIZE = 0.02
SMOOTH_SD_BINS = 2.5           # 50 ms at 20 ms bins, as in the experiments
PERTURB_BIN = 7000             # inside the second GRU block
PERTURB_SPIKES = 5.0
BLOCK_TOLERANCE = 1e-4         # float32 rounding from shape-dependent BLAS blocking
# Linear decoders at the settings Experiment A selected (params column of results.csv).
WIENER_LAGS = 40
WIENER_ALPHA = 1e5
KALMAN_LAG = 2
DEEP_DECODERS = ["GRU", "Transformer"]
ALL_DECODERS = ["GRU", "Transformer", "Wiener", "Kalman"]
INPUT_KINDS = ["smoothed", "raw"]
# First bin whose prediction may depend on a spike at bin t: t itself, except that the
# Kalman filter delays the neural data by KALMAN_LAG bins.
FIRST_AFFECTED_OFFSET = {"GRU": 0, "Transformer": 0, "Wiener": 0, "Kalman": KALMAN_LAG}


def make_features(raw_spikes, input_kind):
    """Decoder input from raw counts [T, N]: causally smoothed, or raw bins (sd 0)."""
    if input_kind == "smoothed":
        return causal_gaussian_smooth(raw_spikes, SMOOTH_SD_BINS)
    else:
        return causal_gaussian_smooth(raw_spikes, 0)


def make_predict_session():
    """Synthetic session: Poisson counts [PREDICT_BINS, PREDICT_UNITS], velocity [T, 2]
    driven by the units, position [T, 2] (integrated velocity, for the Kalman state), and
    train/val masks over the first 10000 bins."""
    rng = np.random.default_rng(SEED)
    raw_spikes = rng.poisson(0.8, size=(PREDICT_BINS, PREDICT_UNITS)).astype(np.float32)
    velocity = np.stack([raw_spikes[:, :10].sum(1), raw_spikes[:, 10:].sum(1)], axis=1)
    velocity = velocity - velocity.mean(0)
    position = np.cumsum(velocity, axis=0) * BIN_SIZE
    train = np.zeros(PREDICT_BINS, bool)
    train[:8000] = True
    val = np.zeros(PREDICT_BINS, bool)
    val[8000:10000] = True
    return raw_spikes, velocity, position, train, val


def fit_decoder(decoder_name, features, velocity, position, train, val):
    """A fitted decoder of each kind. The deep ones are small and trained for one epoch,
    which is enough to give non-trivial weights."""
    if decoder_name == "GRU":
        return GRUDecoder(hidden=8, max_epochs=1, seed=SEED).fit(features, velocity, train, val)
    elif decoder_name == "Transformer":
        decoder = TransformerDecoder(d_model=16, n_layers=1, n_heads=2, max_epochs=1, seed=SEED)
        return decoder.fit(features, velocity, train, val)
    elif decoder_name == "Wiener":
        return WienerDecoder(n_lags=WIENER_LAGS, alpha=WIENER_ALPHA).fit(features, velocity, train)
    else:
        decoder = KalmanDecoder(lag=KALMAN_LAG, q_scale=0.1, r_shrink=0.5, state="pva")
        return decoder.fit(features, velocity, train, position=position, bin_size=BIN_SIZE)


@pytest.fixture(scope="module")
def fitted():
    """{(decoder name, input kind): (decoder, raw spikes)}, each decoder fitted once."""
    raw_spikes, velocity, position, train, val = make_predict_session()
    decoders = {}
    for decoder_name in ALL_DECODERS:
        for input_kind in INPUT_KINDS:
            features = make_features(raw_spikes, input_kind)
            decoder = fit_decoder(decoder_name, features, velocity, position, train, val)
            decoders[(decoder_name, input_kind)] = (decoder, raw_spikes)
    return decoders


@pytest.mark.parametrize("input_kind", INPUT_KINDS)
@pytest.mark.parametrize("decoder_name", DEEP_DECODERS)
def test_predict_twice_is_identical(fitted, decoder_name, input_kind):
    decoder, raw_spikes = fitted[(decoder_name, input_kind)]
    features = make_features(raw_spikes, input_kind)
    first = decoder.predict(features)
    second = decoder.predict(features)
    print(f"\n{decoder_name}, {input_kind}: max |first - second| = {float(np.abs(first - second).max())}")
    assert first.shape == (PREDICT_BINS, 2)
    assert np.array_equal(first, second)
    # predict leaves the network in eval mode (no dropout active at test time).
    assert not decoder.net.training


@pytest.mark.parametrize("decoder_name", DEEP_DECODERS)
def test_block_size_changes_only_rounding(fitted, decoder_name):
    decoder, raw_spikes = fitted[(decoder_name, "smoothed")]
    features = make_features(raw_spikes, "smoothed")
    # Default blocks (GRU: 5000 bins carrying the hidden state; transformer: 2000 windows
    # per batch) against the whole session in one block.
    default_blocks = decoder.predict(features)
    one_block = decoder.predict(features, block=PREDICT_BINS)
    block_difference = float(np.abs(default_blocks - one_block).max())
    print(f"\n{decoder_name}: max |default blocks - one block| = {block_difference:.2e}")
    assert block_difference < BLOCK_TOLERANCE


@pytest.mark.parametrize("decoder_name", ALL_DECODERS)
def test_rows_match_the_full_run_sliced(fitted, decoder_name):
    """Validation and test scoring call predict(rows=...); the transformer and Wiener build
    only the requested rows, so this is a separate code path from the full run."""
    decoder, raw_spikes = fitted[(decoder_name, "smoothed")]
    features = make_features(raw_spikes, "smoothed")
    full_run = decoder.predict(features)
    rows = np.zeros(PREDICT_BINS, bool)
    rows[PERTURB_BIN:PERTURB_BIN + 1500] = True
    rows_only = decoder.predict(features, rows=rows)
    rows_difference = float(np.abs(rows_only - full_run[rows]).max())
    print(f"\n{decoder_name}: max |rows only - full run sliced| = {rows_difference:.2e}")
    assert rows_only.shape == (int(rows.sum()), 2)
    assert rows_difference < BLOCK_TOLERANCE


@pytest.mark.parametrize("input_kind", INPUT_KINDS)
@pytest.mark.parametrize("decoder_name", ALL_DECODERS)
def test_future_spikes_do_not_change_past_predictions(fitted, decoder_name, input_kind):
    decoder, raw_spikes = fitted[(decoder_name, input_kind)]
    first_affected = PERTURB_BIN + FIRST_AFFECTED_OFFSET[decoder_name]

    # Add spikes to every unit at one bin of the RAW counts, then rebuild the features,
    # so the check covers the smoothing step as well as the decoder.
    perturbed_spikes = raw_spikes.copy()
    perturbed_spikes[PERTURB_BIN] += PERTURB_SPIKES
    original = decoder.predict(make_features(raw_spikes, input_kind))
    perturbed = decoder.predict(make_features(perturbed_spikes, input_kind))

    change_before = float(np.abs(perturbed[:first_affected] - original[:first_affected]).max())
    change_at = float(np.abs(perturbed[first_affected] - original[first_affected]).max())
    print(f"\n{decoder_name}, {input_kind}: spike at bin {PERTURB_BIN}; max change before bin "
          f"{first_affected} = {change_before}; at bin {first_affected} = {change_at:.4f}")
    # Same shapes, so exact equality: any change before the first affected bin is a leak
    # (or, for the Kalman filter, a lag shorter than KALMAN_LAG).
    assert np.array_equal(perturbed[:first_affected], original[:first_affected])
    # The spike must reach the decoder exactly at the first affected bin (a lag longer
    # than intended fails here), or the check above proves nothing.
    assert change_at > 0
