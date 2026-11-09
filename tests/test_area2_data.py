"""Known-answer and causality tests for area2_data.py (Experiment C loader), against the raw
NWB file read independently here (not through the loader).

Usage:  python -m pytest tests/test_area2_data.py -v -s
"""
import sys
from pathlib import Path

import numpy as np
import pytest
from pynwb import NWBHDF5IO

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
import area2_data


@pytest.fixture(scope="module")
def raw():
    with NWBHDF5IO(str(area2_data.FILE), "r") as io:
        nwb = io.read()
        series = nwb.processing["behavior"]["hand_vel"]
        t0, rate = float(series.starting_time), float(series.rate)
        vel = np.asarray(series.data[:], dtype=np.float64)
        pos = np.asarray(nwb.processing["behavior"]["hand_pos"].data[:], dtype=np.float64)
        spikes = [np.asarray(nwb.units["spike_times"][i]) for i in range(len(nwb.units))]
        trials = nwb.trials.to_dataframe()
    return {"t0": t0, "rate": rate, "vel": vel, "pos": pos, "spikes": spikes, "trials": trials}


@pytest.fixture(scope="module")
def session():
    return area2_data.get_session()


def raw_at(raw, times, values):
    """Raw 1 kHz series at the given times (linear interpolation between samples)."""
    sample_t = raw["t0"] + np.arange(len(values)) / raw["rate"]
    return np.stack([np.interp(times, sample_t, values[:, k]) for k in range(2)], axis=1)


def test_labels_are_raw_hand_kinematics_at_bin_ends(session, raw):
    rng = np.random.default_rng(0)
    speed = np.linalg.norm(np.nan_to_num(session["velocity"]), axis=1)
    moving = np.flatnonzero(session["valid"] & (speed > 10))
    bins = rng.choice(moving, 300, replace=False)
    ends = session["t"][bins] + session["bin_size"] / 2
    centres = session["t"][bins]
    for key, values in [("velocity", raw["vel"]), ("position", raw["pos"])]:
        at_end = np.abs(session[key][bins] - raw_at(raw, ends, values)).max()
        at_centre = np.abs(session[key][bins] - raw_at(raw, centres, values)).max()
        print(f"\n{key}: max |label - raw at bin end| {at_end:.2e}; vs raw at bin centre {at_centre:.3f}")
        assert at_end < 1e-3
        assert at_centre > 100 * at_end
    assert session["label_time"] == "bin_end" and session["kinematics"] == "hand"


def test_spike_counts_are_half_open_bins_ending_at_the_label_time(session, raw):
    """Recount from raw spike times in integer milliseconds from the behaviour start: bin b
    holds spikes with ms index in [20 b, 20 b + 20). A spike exactly at a bin's end (its label
    time) belongs to the NEXT bin, so no counted spike is at or after the label time. Spikes
    exactly on an edge are common here (1 ms spike grid), so they are checked explicitly."""
    ms_per_bin = int(round(session["bin_size"] * 1000))
    on_edge_checked = 0
    for unit, st in enumerate(raw["spikes"]):
        index = np.round((st - raw["t0"]) * 1000).astype(np.int64)
        bins = index // ms_per_bin
        bins = bins[(bins >= 0) & (bins < len(session["t"]))]
        expected = np.bincount(bins, minlength=len(session["t"]))
        assert np.array_equal(session["spikes"][:, unit].astype(np.int64), expected)
        on_edge_checked += int(((index % ms_per_bin) == 0).sum())
    print(f"\nall units recounted exactly; {on_edge_checked} spikes exactly on a bin edge (counted in the later bin)")


def test_float_histogram_mutant_is_caught(session, raw):
    """MUTANT: counting with floating-point edges (np.histogram, as a naive loader would)
    disagrees with the integer-ms counts for some bins, so the recount test above detects it."""
    edges = raw["t0"] + np.arange(len(session["t"]) + 1) * session["bin_size"]
    mismatches = sum(int((np.histogram(st, edges)[0] != session["spikes"][:, u]).sum()) for u, st in enumerate(raw["spikes"]))
    print(f"\nfloat-histogram mutant: {mismatches} bin counts differ")
    assert mismatches > 0


def test_no_label_crosses_a_gap(session, raw):
    """Every valid bin covers only finite raw samples through its end; every invalid bin
    covers at least one non-finite sample; invalid bins have NaN labels and no trial id."""
    finite = np.all(np.isfinite(raw["vel"]), axis=1) & np.all(np.isfinite(raw["pos"]), axis=1)
    sample_t = raw["t0"] + np.arange(len(finite)) / raw["rate"]
    half = session["bin_size"] / 2
    starts = np.searchsorted(sample_t, session["t"] - half, side="left")
    ends = np.minimum(np.searchsorted(sample_t, session["t"] + half, side="right"), len(finite) - 1)
    covered_ok = np.array([finite[a:b + 1].all() for a, b in zip(starts, ends)])
    assert np.array_equal(covered_ok, session["valid"])
    assert np.all(np.isnan(session["velocity"][~session["valid"]]))
    assert np.all(session["trial_ids"][~session["valid"]] == -1)
    print(f"\n{(~session['valid']).sum()} invalid bins; non-finite raw samples {(~finite).sum()}")


def test_trial_membership(session, raw):
    trials = raw["trials"]
    ids = np.unique(session["trial_ids"][session["trial_ids"] >= 0])
    allowed = trials[(trials.result == "R") & trials.split.isin(area2_data.USED_SPLITS)].index
    assert set(ids) <= set(allowed)
    assert len(ids) == len(allowed)
    for t in ids[:50]:
        r = trials.loc[t]
        t_bins = session["t"][session["trial_ids"] == t]
        assert t_bins.min() >= r.start_time and t_bins.max() < r.stop_time
