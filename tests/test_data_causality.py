"""Causality gate on the real data pipeline (frozen rule 11): day 0 through data.py.

  1. The session is in the bin-end label regime.
  2. The labels are sampled at bin ends, read from the labels themselves: position and
     velocity equal the raw NWB series interpolated at each bin's end edge, not its center.
     Re-counting raw spike times reproduces data.py's counts, and no counted spike falls
     after its bin's label time.
  3. Real spikes perturbed at bin t, run through data.py's arrays, causal smoothing and a
     decoder (Wiener; a small one-epoch GRU), change no prediction before bin t and do
     change bin t.

Usage:  python -m pytest tests/test_data_causality.py -v -s
"""
import sys
from pathlib import Path

import numpy as np
import pytest
from pynwb import NWBHDF5IO

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "experiments"))
sys.path.insert(0, str(REPO))
import channel_loss_random as experiment
from common import split_trials
from data import get_session, list_sessions
from decoders import WienerDecoder, active_units, causal_gaussian_smooth
from decoders.rnn import GRUDecoder

PERTURB_SPIKES = 5.0


@pytest.fixture(scope="module")
def day0():
    path = list_sessions().path[0]
    return path, get_session(path)


def test_session_is_in_the_bin_end_regime(day0):
    path, session = day0
    print(f"\nlabel time: {session['label_time']}")
    assert session["label_time"] == "bin_end"


LABEL_TOLERANCE = 1e-5       # float32 storage of labels (observed max ~4e-7)
MIN_CENTER_GAP = 0.1         # cm or cm/s: bin-center sampling must be clearly different


def raw_series(path, kind):
    """(timestamps, values [T_raw, 2]) of the raw NWB cursor position or velocity."""
    with NWBHDF5IO(str(path), "r") as io:
        nwb = io.read()
        if kind == "position":
            series = nwb.processing["behavior"]["Position"].spatial_series["cursor_pos"]
        else:
            series = nwb.processing["behavior"]["Velocity"].time_series["cursor_vel"]
        return np.asarray(series.timestamps[:]), np.asarray(series.data[:], dtype=np.float64)


def sample_at(times, timestamps, values):
    """Linear interpolation of a raw series at the given times, finite samples only."""
    finite = np.all(np.isfinite(values), axis=1)
    columns = []
    for axis in range(2):
        columns.append(np.interp(times, timestamps[finite], values[finite, axis]))
    return np.stack(columns, axis=1)


@pytest.mark.parametrize("kind", ["position", "velocity"])
def test_labels_are_sampled_at_bin_ends(day0, kind):
    """Reads WHERE the labels were sampled: the session's labels must equal the raw NWB
    series interpolated at each bin's end edge, for every bin, and must differ clearly from
    the series at bin centers (so a regression to bin-center labels fails here)."""
    path, session = day0
    bin_size = session["bin_size"]
    timestamps, values = raw_series(path, kind)
    labels = session[kind]
    at_end = sample_at(session["t"] + bin_size / 2, timestamps, values)
    at_center = sample_at(session["t"], timestamps, values)
    end_gap = float(np.abs(labels - at_end).max())
    center_gap = float(np.abs(labels - at_center).max())
    print(f"\n{kind}: max |label - raw at bin end| {end_gap:.3g}; max |label - raw at bin center| {center_gap:.3g}")
    assert end_gap < LABEL_TOLERANCE
    assert center_gap > MIN_CENTER_GAP


def test_no_counted_spike_falls_after_its_bins_label_time(day0):
    """Spike counts are reproduced from raw spike times over [start, end) bins, and every
    counted spike precedes its bin's label time. The label time is the bin end, which
    test_labels_are_sampled_at_bin_ends verifies from the labels themselves."""
    path, session = day0
    bin_size = session["bin_size"]
    edges = np.concatenate([session["t"] - bin_size / 2, [session["t"][-1] + bin_size / 2]])
    label_times = edges[1:]
    with NWBHDF5IO(str(path), "r") as io:
        units = io.read().units
        n_units = len(units)
        recounted = []
        latest_spike_in_bin_after_label = -np.inf
        for unit in range(n_units):
            spike_times = np.asarray(units["spike_times"][unit])
            recounted.append(np.histogram(spike_times, edges)[0])
            # For each counted spike, how far past its bin's label time it lies (must be < 0).
            in_range = spike_times[(spike_times >= edges[0]) & (spike_times < edges[-1])]
            bins = np.searchsorted(edges, in_range, side="right") - 1
            if len(in_range) > 0:
                latest_spike_in_bin_after_label = max(latest_spike_in_bin_after_label,
                                                      float((in_range - label_times[bins]).max()))
    recounted = np.stack(recounted, axis=1).astype(np.float32)
    print(f"\nspike counts reproduced: {np.array_equal(recounted, session['spikes'])}; "
          f"latest counted spike relative to its bin's label time: {latest_spike_in_bin_after_label * 1000:.6f} ms")
    assert np.array_equal(recounted, session["spikes"])
    assert latest_spike_in_bin_after_label < 0.0


def make_models(session):
    """Wiener at its Experiment A settings and a small one-epoch GRU, on day-0 features."""
    train, val, test = split_trials(session["trial_ids"])
    keep = active_units(session["spikes"], train, session["bin_size"], experiment.MIN_RATE_HZ)
    raw = session["spikes"][:, keep]
    features = causal_gaussian_smooth(raw, experiment.SMOOTH_SD_BINS)
    models = {"Wiener": WienerDecoder(**experiment.CONFIG["Wiener"]).fit(features, session["velocity"], train),
              "GRU (small, 1 epoch)": GRUDecoder(hidden=16, max_epochs=1, seed=1).fit(
                  features, session["velocity"], train, val)}
    return models, raw, test


def test_real_spikes_perturbed_at_bin_t_change_no_earlier_prediction(day0):
    """Compared against a repeated prediction of the unperturbed input: the change before
    bin t under perturbation must not exceed the repeat-to-repeat difference (so it is
    exactly 0 wherever the decoder's prediction is exactly repeatable), and bin t itself
    must change."""
    path, session = day0
    models, raw, test = make_models(session)
    perturb_bin = int(np.flatnonzero(test)[len(np.flatnonzero(test)) // 2])
    perturbed = raw.copy()
    perturbed[perturb_bin] += PERTURB_SPIKES
    original_features = causal_gaussian_smooth(raw, experiment.SMOOTH_SD_BINS)
    repeat_features = causal_gaussian_smooth(raw.copy(), experiment.SMOOTH_SD_BINS)
    perturbed_features = causal_gaussian_smooth(perturbed, experiment.SMOOTH_SD_BINS)
    print()
    for name, model in models.items():
        original = model.predict(original_features)
        repeat = model.predict(repeat_features)
        changed = model.predict(perturbed_features)
        repeat_noise = float(np.abs(repeat[:perturb_bin] - original[:perturb_bin]).max())
        change_before = float(np.abs(changed[:perturb_bin] - original[:perturb_bin]).max())
        change_at = float(np.abs(changed[perturb_bin] - original[perturb_bin]).max())
        print(f"{name}: spike at bin {perturb_bin}; repeat-to-repeat max diff before = {repeat_noise}; "
              f"max change before = {change_before}; at = {change_at:.4f}")
        assert change_before <= repeat_noise
        assert change_at > 0
