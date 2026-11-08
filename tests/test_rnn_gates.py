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
  - Training wiring: chunk_loss known answer and the shapes fit passes it; an untrained
    model's loss matches 2 + E|prediction|^2; chunks never reach past the last training bin; same-seed
    fits are identical; test-period inputs and labels (set to NaN) cannot reach training,
    normalization or early stopping.
  - Overfit one batch: on a fixed batch of raw-bin chunks, the training loss of a small
    GRU and transformer falls to near 0, so gradients flow through the raw-count path.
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
from decoders.rnn import MIN_LOSS_BINS, GRUDecoder, chunk_loss, chunk_starts, silence_units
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


# ----------------------------------------------------------------------------- training wiring
# Untrained loss = E|target|^2 + E|prediction|^2 - 2 E[prediction . target]. With z-scored
# velocity the first term is 2 (variance 1 on each of 2 axes). A randomly initialized
# readout does not output 0 (its bias alone is up to +-1/sqrt(hidden)), so the expected
# total is 2 + E|prediction|^2, with a small cross term since the untrained output
# carries no learned signal.
TARGET_ONLY_EXPECTED = 2.0
TARGET_ONLY_TOLERANCE = 0.1    # sampling noise of 2000 chunks only
INITIAL_LOSS_TOLERANCE = 0.3   # allows the cross term
N_LOSS_CHUNKS = 2000           # chunks averaged for the untrained-model loss
WIRING_EPOCHS = 3              # enough epochs for early stopping to compare histories
DROPOUT_SETTINGS = [0.0, MAX_RATE]


def make_wiring_decoder(decoder_name, unit_dropout):
    """Small deep decoders for the training-wiring gates."""
    if decoder_name == "GRU":
        return GRUDecoder(hidden=8, max_epochs=WIRING_EPOCHS, unit_dropout=unit_dropout, seed=SEED)
    else:
        return TransformerDecoder(d_model=16, n_layers=1, n_heads=2, max_epochs=WIRING_EPOCHS,
                                  unit_dropout=unit_dropout, seed=SEED)


def test_chunk_loss_known_answer_and_fit_shapes(monkeypatch):
    # Hand-computed case: 3 chunks of 2 bins, prediction 0, so each bin's loss is the
    # squared target summed over the 2 axes; weight 0 marks burn-in and gap bins.
    #   chunk 0: bins (1,0) w0, (2,0) w1   -> 4
    #   chunk 1: bins (0,1) w1, (0,3) w1   -> 1 + 9
    #   chunk 2: bins (1,1) w1, (5,5) w0   -> 2
    #   loss = (4 + 10 + 2) / 4 weighted bins = 4
    target = torch.tensor([[[1.0, 0.0], [2.0, 0.0]],
                           [[0.0, 1.0], [0.0, 3.0]],
                           [[1.0, 1.0], [5.0, 5.0]]])
    weight = torch.tensor([[0.0, 1.0], [1.0, 1.0], [1.0, 0.0]])
    loss = float(chunk_loss(torch.zeros_like(target), target, weight))
    print(f"\nchunk_loss known answer: {loss:.6f} (expected 4.000000)")
    assert abs(loss - 4.0) < 1e-6

    # Shape gate: the tensors fit actually passes in. A [B, T, 1] weight would broadcast
    # the loss into a [B, T, T] all-pairs average without any error.
    seen_shapes = []
    real_chunk_loss = rnn.chunk_loss

    def recording_chunk_loss(prediction, target, weight):
        seen_shapes.append((tuple(prediction.shape), tuple(target.shape), tuple(weight.shape)))
        return real_chunk_loss(prediction, target, weight)

    monkeypatch.setattr(rnn, "chunk_loss", recording_chunk_loss)
    raw_spikes, velocity, position, train, val = make_predict_session()
    decoder = GRUDecoder(hidden=8, max_epochs=1, seed=SEED)
    decoder.fit(make_features(raw_spikes, "smoothed"), velocity, train, val)
    prediction_shape, target_shape, weight_shape = seen_shapes[0]
    print(f"shapes fit passes: prediction {prediction_shape}, target {target_shape}, weight {weight_shape}")
    for shapes in seen_shapes:
        prediction_shape, target_shape, weight_shape = shapes
        assert len(prediction_shape) == 3 and prediction_shape[2] == 2
        assert target_shape == prediction_shape
        assert weight_shape == prediction_shape[:2]


def test_untrained_model_loss_matches_its_derivation():
    """The loss of an untrained model over many chunks, using fit's normalization (training
    bins only) and fit's chunk rule; averaging many chunks removes the noise of one batch
    of autocorrelated velocity. Two checks: with prediction 0 the loss is 2 (normalization
    and weighting are right), and the untrained total is 2 + E|prediction|^2 (the loss is
    scaled correctly for what the model actually outputs)."""
    raw_spikes, velocity, position, train, val = make_predict_session()
    features = make_features(raw_spikes, "smoothed")
    decoder = GRUDecoder(hidden=8, seed=SEED)

    # z-score inputs and targets with training-bin statistics, as fit does.
    features_z = (features - features[train].mean(0)) / (features[train].std(0) + 1e-6)
    velocity_z = (velocity - velocity[train].mean(0)) / (velocity[train].std(0) + 1e-6)

    torch.manual_seed(SEED)
    net = decoder._build_net(features.shape[1])
    net.eval()
    rng = np.random.default_rng(SEED)
    starts = rng.choice(chunk_starts(train, decoder.chunk, decoder.burn_in), size=N_LOSS_CHUNKS)
    bin_index = starts[:, None] + np.arange(decoder.chunk)                # [chunks, T]
    inputs = torch.from_numpy(features_z[bin_index].astype(np.float32))
    targets = torch.from_numpy(velocity_z[bin_index].astype(np.float32))
    weights = torch.from_numpy(train[bin_index].astype(np.float32))
    weights[:, :decoder.burn_in] = 0
    with torch.no_grad():
        prediction, _ = net(inputs)
        target_only = float(chunk_loss(torch.zeros_like(targets), targets, weights))
        prediction_energy = float(chunk_loss(prediction, torch.zeros_like(prediction), weights))
        total = float(chunk_loss(prediction, targets, weights))
    expected_total = TARGET_ONLY_EXPECTED + prediction_energy
    print(f"\ntarget-only loss (prediction 0): {target_only:.4f} (expected {TARGET_ONLY_EXPECTED})")
    print(f"untrained output energy E|prediction|^2: {prediction_energy:.4f}")
    print(f"untrained total: {total:.4f} (expected 2 + E|prediction|^2 = {expected_total:.4f})")
    assert abs(target_only - TARGET_ONLY_EXPECTED) < TARGET_ONLY_TOLERANCE
    assert abs(total - expected_total) < INITIAL_LOSS_TOLERANCE


def test_chunks_stay_inside_training_bins():
    # A training mask with gaps (inter-trial bins), followed by validation and test.
    n_bins = 3000
    train = np.zeros(n_bins, bool)
    for trial_start in range(0, 2000, 250):
        train[trial_start:trial_start + 200] = True
    chunk = 100
    burn_in = 10
    starts = chunk_starts(train, chunk, burn_in)
    last_train_bin = np.flatnonzero(train)[-1]

    last_chunk_bin = starts + chunk - 1
    loss_bins = []
    for start in starts:
        loss_bins.append(int(train[start + burn_in:start + chunk].sum()))
    print(f"\nstarts: {len(starts)}; latest chunk end {int(last_chunk_bin.max())} "
          f"(last training bin {last_train_bin}); fewest loss bins {min(loss_bins)}")
    assert len(starts) > 0
    assert int(last_chunk_bin.max()) <= last_train_bin
    assert min(loss_bins) >= MIN_LOSS_BINS


@pytest.mark.parametrize("unit_dropout", DROPOUT_SETTINGS)
@pytest.mark.parametrize("decoder_name", DEEP_DECODERS)
def test_same_seed_fits_are_identical(decoder_name, unit_dropout):
    raw_spikes, velocity, position, train, val = make_predict_session()
    features = make_features(raw_spikes, "smoothed")
    first = make_wiring_decoder(decoder_name, unit_dropout).fit(features, velocity, train, val)
    second = make_wiring_decoder(decoder_name, unit_dropout).fit(features, velocity, train, val)
    n_equal = 0
    first_state = first.net.state_dict()
    second_state = second.net.state_dict()
    for key in first_state:
        if torch.equal(first_state[key], second_state[key]):
            n_equal += 1
    print(f"\n{decoder_name}, dropout {unit_dropout}: {n_equal}/{len(first_state)} tensors identical; "
          f"val R² histories {first.history} vs {second.history}")
    assert n_equal == len(first_state)
    assert first.history == second.history


@pytest.mark.parametrize("unit_dropout", DROPOUT_SETTINGS)
@pytest.mark.parametrize("decoder_name", DEEP_DECODERS)
def test_test_period_data_cannot_reach_training(decoder_name, unit_dropout):
    """Set inputs and velocity on test bins to NaN. Training only uses training bins, and
    validation prediction is causal and ends before the test period, so the weights and
    the val R² history must be bit-identical to a normal fit. Any test-period value
    reaching the loss, normalization or early stopping would change them or make NaN."""
    raw_spikes, velocity, position, train, val = make_predict_session()
    features = make_features(raw_spikes, "smoothed")
    test = ~(train | val)
    assert np.flatnonzero(test)[0] > np.flatnonzero(val)[-1]

    features_masked = features.copy()
    features_masked[test] = np.nan
    velocity_masked = velocity.copy()
    velocity_masked[test] = np.nan

    normal = make_wiring_decoder(decoder_name, unit_dropout).fit(features, velocity, train, val)
    masked = make_wiring_decoder(decoder_name, unit_dropout).fit(features_masked, velocity_masked,
                                                                 train, val)
    n_equal = 0
    normal_state = normal.net.state_dict()
    masked_state = masked.net.state_dict()
    for key in normal_state:
        if torch.equal(normal_state[key], masked_state[key]):
            n_equal += 1
    print(f"\n{decoder_name}, dropout {unit_dropout}: {n_equal}/{len(normal_state)} tensors identical "
          f"with test bins set to NaN; val R² histories equal: {normal.history == masked.history}")
    assert n_equal == len(normal_state)
    assert normal.history == masked.history

    # Normalization statistics come from training bins only.
    assert np.array_equal(masked.x_mu, features[train].mean(0))
    assert np.array_equal(masked.x_sd, features[train].std(0) + 1e-6)
    assert np.array_equal(masked.y_mu, velocity[train].mean(0))
    assert np.array_equal(masked.y_sd, velocity[train].std(0) + 1e-6)


# ----------------------------------------------------------------------------- overfit one batch
OVERFIT_CHUNKS = 8
OVERFIT_STEPS = 1500
OVERFIT_LR = 1e-2
OVERFIT_FINAL_LOSS = 0.05      # vs about 2.3 untrained


def make_overfit_decoder(decoder_name):
    """Decoders with dropout and weight decay off, so nothing stops memorization."""
    if decoder_name == "GRU":
        return GRUDecoder(hidden=64, dropout=0.0, seed=SEED)
    else:
        return TransformerDecoder(d_model=32, n_layers=1, n_heads=2, dropout=0.0, seed=SEED)


@pytest.mark.parametrize("decoder_name", DEEP_DECODERS)
def test_overfit_one_raw_bin_batch(decoder_name):
    raw_spikes, velocity, position, train, val = make_predict_session()
    features = make_features(raw_spikes, "raw")
    decoder = make_overfit_decoder(decoder_name)

    # One fixed batch, built the way fit builds batches: training-bin z-scoring, chunks
    # from chunk_starts, burn-in bins weighted 0.
    features_z = (features - features[train].mean(0)) / (features[train].std(0) + 1e-6)
    velocity_z = (velocity - velocity[train].mean(0)) / (velocity[train].std(0) + 1e-6)
    rng = np.random.default_rng(SEED)
    starts = rng.choice(chunk_starts(train, decoder.chunk, decoder.burn_in), size=OVERFIT_CHUNKS,
                        replace=False)
    bin_index = starts[:, None] + np.arange(decoder.chunk)
    inputs = torch.from_numpy(features_z[bin_index].astype(np.float32))
    targets = torch.from_numpy(velocity_z[bin_index].astype(np.float32))
    weights = torch.from_numpy(train[bin_index].astype(np.float32))
    weights[:, :decoder.burn_in] = 0

    torch.manual_seed(SEED)
    net = decoder._build_net(features.shape[1])
    optimizer = torch.optim.AdamW(net.parameters(), lr=OVERFIT_LR, weight_decay=0.0)
    net.train()
    losses = []
    for step in range(OVERFIT_STEPS):
        prediction, _ = net(inputs)
        loss = chunk_loss(prediction, targets, weights)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        losses.append(loss.item())
    print(f"\n{decoder_name}, raw bins, {OVERFIT_CHUNKS} chunks: loss {losses[0]:.3f} at step 0, "
          f"{losses[OVERFIT_STEPS // 2]:.4f} at step {OVERFIT_STEPS // 2}, {losses[-1]:.4f} at step {OVERFIT_STEPS}")
    assert losses[-1] < OVERFIT_FINAL_LOSS


# ----------------------------------------------------------------------------- transformer forward causality
FORWARD_WINDOW = 50
FORWARD_PERTURB_POSITION = 30


@pytest.mark.parametrize("mode", ["eval", "train"])
def test_transformer_forward_is_causal_within_a_window(mode):
    """The training path: fit puts the loss on every position of a chunk, so the network's
    forward pass itself must be causal. Perturbing the input at position p must leave every
    output before p unchanged (exactly), and change position p. predict() reads only the last
    position of a window, so the predict-level causality tests cannot see a missing mask."""
    from decoders.transformer import _TNet
    torch.manual_seed(SEED)
    net = _TNet(n_in=PREDICT_UNITS, d_model=16, n_layers=2, n_heads=2, window=FORWARD_WINDOW, dropout=0.0)
    if mode == "eval":
        net.eval()
    else:
        net.train()
    inputs = torch.randn(3, FORWARD_WINDOW, PREDICT_UNITS)
    perturbed = inputs.clone()
    perturbed[:, FORWARD_PERTURB_POSITION] += 3.0
    with torch.no_grad():
        original, _ = net(inputs)
        changed, _ = net(perturbed)
    change_before = float((changed[:, :FORWARD_PERTURB_POSITION] - original[:, :FORWARD_PERTURB_POSITION]).abs().max())
    change_at = float((changed[:, FORWARD_PERTURB_POSITION] - original[:, FORWARD_PERTURB_POSITION]).abs().max())
    print(f"\n_TNet forward ({mode}): max change before position {FORWARD_PERTURB_POSITION} = {change_before}; at = {change_at:.4f}")
    assert change_before == 0.0
    assert change_at > 0
