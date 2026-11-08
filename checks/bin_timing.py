"""Item 31 measurement: test R² with kinematics sampled at bin centers (current data.py)
vs at bin ends (no spikes after the labeled time), for the four Experiment A decoders.

data.py counts spikes over [bin start, bin end) but samples velocity and position at the
bin center, so a bin's prediction uses spikes up to 10 ms after the labeled time. Here
the raw 100 Hz cursor velocity and position are re-sampled at bin ends from the NWB file
(read-only), and each decoder is fit and scored on both label timings with everything
else fixed: kept units, smoothing, splits, test bins, Experiment A settings, seed 1 for
the deep decoders (seed 0 is the selection seed). Center-label deep models come from the
model cache; end-label deep models are trained directly and never cached. data.py is not
changed.

Usage:  python checks/bin_timing.py
"""
import sys
from pathlib import Path

import numpy as np
from pynwb import NWBHDF5IO

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "experiments"))
sys.path.insert(0, str(REPO))
import channel_loss_random as experiment
from common import metrics, split_trials
from data import get_session, list_sessions
from decoders import KalmanDecoder, WienerDecoder, active_units, causal_gaussian_smooth

SEED = 1
DEEP = ["GRU", "Transformer"]

path = list_sessions().path[0]
session = get_session(path)
bin_size = session["bin_size"]
centers = session["t"]
assert np.allclose(np.diff(centers), bin_size)

# Re-sample the raw 100 Hz kinematics, as data.py does, at bin centers and at bin ends.
with NWBHDF5IO(str(path), "r") as io:
    nwb = io.read()
    velocity_series = nwb.processing["behavior"]["Velocity"].time_series["cursor_vel"]
    velocity_times = np.asarray(velocity_series.timestamps[:])
    raw_velocity = np.asarray(velocity_series.data[:], dtype=np.float64)
    position_series = nwb.processing["behavior"]["Position"].spatial_series["cursor_pos"]
    position_times = np.asarray(position_series.timestamps[:])
    raw_position = np.asarray(position_series.data[:], dtype=np.float64)


def sample(times, series_times, series):
    finite = np.all(np.isfinite(series), axis=1)
    columns = []
    for axis in range(2):
        columns.append(np.interp(times, series_times[finite], series[finite, axis]))
    return np.stack(columns, axis=1).astype(np.float32)


labels = {
    "center": (sample(centers, velocity_times, raw_velocity), sample(centers, position_times, raw_position)),
    "end": (sample(centers + bin_size / 2, velocity_times, raw_velocity),
            sample(centers + bin_size / 2, position_times, raw_position)),
}
# The session's own labels must match one of the two samplings (bin ends up to float
# rounding: data.py takes them from the bin edges, this script from centers + bin/2).
if session.get("label_time", "bin_center") == "bin_center":
    assert np.array_equal(labels["center"][0], session["velocity"])
    assert np.array_equal(labels["center"][1], session["position"])
else:
    assert np.allclose(labels["end"][0], session["velocity"], atol=1e-6)
    assert np.allclose(labels["end"][1], session["position"], atol=1e-6)

train, val, test = split_trials(session["trial_ids"])
keep = active_units(session["spikes"], train, bin_size, experiment.MIN_RATE_HZ)
features = causal_gaussian_smooth(session["spikes"][:, keep], experiment.SMOOTH_SD_BINS)

results = {}
for timing, (velocity, position) in labels.items():
    for name in ["Wiener", "Kalman"] + DEEP:
        if name == "Wiener":
            model = WienerDecoder(**experiment.CONFIG["Wiener"]).fit(features, velocity, train)
        elif name == "Kalman":
            model = KalmanDecoder(**experiment.CONFIG["Kalman"]).fit(features, velocity, train, position=position,
                                                                     bin_size=bin_size)
        elif timing == "center":
            model = experiment.get_model(name, SEED, features, velocity, train, val, session, keep)
        else:
            model = experiment.deep_decoder(name, SEED).fit(features, velocity, train, val)
        scores = {}
        for split_name, mask in [("val", val), ("test", test)]:
            scores[split_name] = metrics(velocity[mask], model.predict(features, rows=mask))["r2"]
        results[(name, timing)] = scores

print(f"{'decoder':12s} {'test center':>11s} {'test end':>9s} {'change':>8s} | {'val center':>10s} {'val end':>8s} {'change':>8s}")
for name in ["Wiener", "Kalman"] + DEEP:
    center = results[(name, "center")]
    end = results[(name, "end")]
    print(f"{name:12s} {center['test']:11.4f} {end['test']:9.4f} {end['test'] - center['test']:+8.4f} | "
          f"{center['val']:10.4f} {end['val']:8.4f} {end['val'] - center['val']:+8.4f}")
for timing in ["center", "end"]:
    ranking = sorted(["Wiener", "Kalman"] + DEEP, key=lambda name: -results[(name, timing)]["test"])
    print(f"test ranking, {timing} labels: {' > '.join(ranking)}")
