"""Known limit of the frozen data.py (rule 11; Willa 2026-11-09): spikes that sit on a bin edge
are assigned by floating-point rounding. Descriptive only, nothing in data.py or the results
changes. Day 0 is recounted with integer-NANOSECOND spike times (bin = floor((t_ns - t0_ns) /
20 ms_ns), so an edge spike always goes to the later bin, as area2_data.py does) and the
Experiment A Wiener filter's clean test R² is refit on the recounted spikes, next to the
committed value.

Usage:  python checks/edge_spike_recount.py     # writes checks/edge_spike_recount.json
"""
import json
import sys
from pathlib import Path

import numpy as np
from pynwb import NWBHDF5IO

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "experiments"))
sys.path.insert(0, str(REPO))
import channel_loss_random as channel_loss
from common import metrics, split_trials
from data import get_session, list_sessions
from decoders import WienerDecoder, active_units, causal_gaussian_smooth

OUT_JSON = REPO / "checks" / "edge_spike_recount.json"


def wiener_r2(session, spikes):
    train, val, test = split_trials(session["trial_ids"])
    keep = active_units(session["spikes"], train, session["bin_size"], channel_loss.MIN_RATE_HZ)
    features = causal_gaussian_smooth(spikes[:, keep], channel_loss.SMOOTH_SD_BINS)
    model = WienerDecoder(**channel_loss.CONFIG["Wiener"]).fit(features, session["velocity"], train)
    return metrics(session["velocity"][test], model.predict(features, rows=test))["r2"]


def main():
    path = list_sessions().path[0]
    session = get_session(path)
    t0 = session["t"][0] - session["bin_size"] / 2              # first edge, as data.py builds it
    bin_ns = int(round(session["bin_size"] * 1e9))
    t0_ns = int(round(t0 * 1e9))
    with NWBHDF5IO(str(path), "r") as io:
        nwb = io.read()
        spike_times = [np.asarray(nwb.units["spike_times"][i]) for i in range(len(nwb.units))]
    n_bins = len(session["t"])
    recount = np.zeros_like(session["spikes"])
    on_edge = 0
    for u, st in enumerate(spike_times):
        offset = np.round(st * 1e9).astype(np.int64) - t0_ns
        on_edge += int(((offset % bin_ns) == 0).sum())
        b = offset // bin_ns
        b = b[(b >= 0) & (b < n_bins)]
        recount[:, u] = np.bincount(b, minlength=n_bins)
    changed = recount != session["spikes"]
    result = {"spikes_exactly_on_an_edge_ns": on_edge, "bin_counts_changed": int(changed.sum()),
              "bins_with_any_change": int(changed.any(1).sum()), "n_bins": n_bins,
              "wiener_clean_test_r2_committed_counts": wiener_r2(session, session["spikes"]),
              "wiener_clean_test_r2_integer_ns_counts": wiener_r2(session, recount)}
    result["wiener_r2_change"] = result["wiener_clean_test_r2_integer_ns_counts"] - result["wiener_clean_test_r2_committed_counts"]
    OUT_JSON.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
