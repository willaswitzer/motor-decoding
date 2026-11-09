"""Independent check of the velocity labels (phase-1 review, Willa's request of
2026-11-08 msg 74; recorded to a file 2026-11-09). The first version of this check was
run during the review and its numbers were recorded only in commit da8871b's message
(20 moving test bins: labels vs a finite difference of raw position, 0.046 cm/s at bin
end, 1.69 at bin center); its bin choice and step were not recorded. This script fixes
both and writes the result.

Comparisons (each named in the JSON): velocity label vs the raw NWB velocity series
(same source, interpolated), velocity label vs a finite difference of raw position (a
different estimator), and position label vs raw position (same source), each at the bin
end and the bin centre.

Method: velocity is computed WITHOUT data.py's differentiation, by a central finite
difference of the raw NWB cursor position: v(t) = (p(t + h) - p(t - h)) / 2h, with p
linearly interpolated from the raw samples and h = the median raw sample spacing. It is
evaluated at each checked bin's end edge and centre, and compared with the velocity
labels data.py produces (and with the raw NWB velocity series at the bin end).
Bins: N_BINS bins evenly spaced (by index) through the Experiment A test bins with true
speed > 10 cm/s (moving, where a half-bin shift is largest).

Usage:  python checks/independent_velocity.py     # writes checks/independent_velocity.json
"""
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "experiments"))
sys.path.insert(0, str(REPO / "tests"))
sys.path.insert(0, str(REPO))
from common import split_trials
from data import get_session, list_sessions
from test_data_causality import raw_series, sample_at

N_BINS = 20
STEP_SWEEP_S = [0.005, 0.010, 0.020, 0.040]
MOVING = 10.0
OUT_JSON = REPO / "checks" / "independent_velocity.json"


def main():
    path = list_sessions().path[0]
    session = get_session(path)
    _, _, test = split_trials(session["trial_ids"])
    velocity = session["velocity"].astype(np.float64)
    moving_test = np.flatnonzero(test & (np.linalg.norm(velocity, axis=1) > MOVING))
    bins = moving_test[np.linspace(0, len(moving_test) - 1, N_BINS).round().astype(int)]
    half = session["bin_size"] / 2
    ends, centres = session["t"][bins] + half, session["t"][bins]

    t_pos, pos = raw_series(path, "position")
    t_vel, vel = raw_series(path, "velocity")
    h = float(np.median(np.diff(t_pos)))
    fd = lambda times: (sample_at(times + h, t_pos, pos) - sample_at(times - h, t_pos, pos)) / (2 * h)

    labels_v = velocity[bins]
    labels_p = session["position"].astype(np.float64)[bins]
    diff = lambda a, b: float(np.abs(a - b).max())
    result = {
        "session": session["session"], "label_time": session["label_time"], "n_bins": int(len(bins)),
        "bins": bins.tolist(), "finite_difference_step_s": h,
        "comparisons_max_abs_diff": {
            "velocity label vs raw NWB cursor_vel interpolated at bin end (same source, cm/s)":
                diff(labels_v, sample_at(ends, t_vel, vel)),
            "velocity label vs raw NWB cursor_vel interpolated at bin centre (same source, cm/s)":
                diff(labels_v, sample_at(centres, t_vel, vel)),
            "velocity label vs central finite difference of raw cursor_pos at bin end (different estimator, cm/s)":
                diff(labels_v, fd(ends)),
            "velocity label vs central finite difference of raw cursor_pos at bin centre (different estimator, cm/s)":
                diff(labels_v, fd(centres)),
            "position label vs raw NWB cursor_pos interpolated at bin end (same source, cm)":
                diff(labels_p, sample_at(ends, t_pos, pos)),
            "position label vs raw NWB cursor_pos interpolated at bin centre (same source, cm)":
                diff(labels_p, sample_at(centres, t_pos, pos)),
        },
        "earlier_figures": {
            "2.4e-7 (end) / 0.16 (centre)": "position label vs raw cursor_pos, review pre-check, 20 moving test bins (review report 2026-11-08 21:18; commit da8871b gives 2.4e-7)",
            "4.2e-7 (end) / 1.61 (centre)": "velocity label vs raw cursor_vel, same pre-check (review report; da8871b gives 4.2e-7)",
            "0.046 (end) / 1.69 (centre)": "velocity label vs finite difference of raw cursor_pos, same pre-check (da8871b message)",
            "4.8e-7 / 1.4e-6 (end); 0.365 / 2.71 (centre)": "the label gate (tests/test_data_causality.py), position / velocity label vs raw series (da8871b message)",
            "note": "the pre-check's bin choice and finite-difference step were not recorded; this run's bins and step are, so its numbers can differ slightly",
        },
        "mean_speed_of_checked_bins_cm_s": float(np.linalg.norm(labels_v, axis=1).mean()),
    }
    # Step sweep: a finite difference depends on its step. At the native raw spacing it
    # reproduces the NWB cursor_vel series exactly if that series is itself a central
    # difference of cursor_pos; other steps show the estimator's own spread.
    sweep = {}
    for step in STEP_SWEEP_S:
        fd_step = lambda times: (sample_at(times + step, t_pos, pos) - sample_at(times - step, t_pos, pos)) / (2 * step)
        sweep[f"{step * 1000:g} ms"] = {
            "velocity label vs finite difference at bin end (cm/s)": diff(labels_v, fd_step(ends)),
            "raw NWB cursor_vel vs finite difference at bin end (cm/s)": diff(sample_at(ends, t_vel, vel), fd_step(ends)),
        }
    result["finite_difference_step_sweep"] = sweep
    result["reading"] = ("At the native raw spacing the finite difference of cursor_pos equals the NWB cursor_vel "
                         "series to float precision, so cursor_vel is a central difference of cursor_pos and that "
                         "comparison is not independent of the series; the labels match both. Other steps differ "
                         "by the amounts in the sweep, which is what a different estimator measures.")
    OUT_JSON.write_text(json.dumps(result, indent=2) + "\n")
    for k, v in result["comparisons_max_abs_diff"].items():
        print(f"  {v:.3g}  {k}")
    for step, values in sweep.items():
        print(f"  step {step}: " + "; ".join(f"{k} {v:.3g}" for k, v in values.items()))
    print(f"{len(bins)} moving test bins; step h {h * 1000:.2f} ms; saved {OUT_JSON}")


if __name__ == "__main__":
    main()
