"""Descriptive (Willa, 2026-11-09): does the velocity target's centring matter? The dataset's
cursor_vel is a central difference over +/-10 ms (checks/independent_velocity.json), so the
bin-end label at t uses cursor position at t + 10 ms. Inputs are strictly causal; only the
target is centred. Here the target is replaced by a BACKWARD difference,
v_back(t) = (p(t) - p(t - 10 ms)) / 10 ms at each bin end (raw NWB cursor_pos, linearly
interpolated), which uses no position after t. Wiener and Kalman are refit at Experiment A's
settings (no re-selection) on the new target and scored on the Experiment A test block,
next to the central-difference (current label) numbers from the same code.

Kalman's state needs position and acceleration: position is the bin-end label as before
(unchanged); acceleration is built from the target velocity by kinematic_state, as always.
No deep decoder is retrained; nothing is cached.

Usage:  python checks/backward_difference_labels.py     # writes checks/backward_difference_labels.json
"""
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "experiments"))
sys.path.insert(0, str(REPO / "tests"))
sys.path.insert(0, str(REPO))
import channel_loss_random as channel_loss
from common import metrics, split_trials
from data import get_session, list_sessions
from decoders import KalmanDecoder, WienerDecoder, active_units, causal_gaussian_smooth
from test_data_causality import raw_series, sample_at

STEP_S = 0.010
MOVING = 10.0
OUT_JSON = REPO / "checks" / "backward_difference_labels.json"


def main():
    path = list_sessions().path[0]
    session = get_session(path)
    train, val, test = split_trials(session["trial_ids"])
    keep = active_units(session["spikes"], train, session["bin_size"], channel_loss.MIN_RATE_HZ)
    features = causal_gaussian_smooth(session["spikes"][:, keep], channel_loss.SMOOTH_SD_BINS)
    central = session["velocity"].astype(np.float32)
    ends = session["t"] + session["bin_size"] / 2
    t_pos, pos = raw_series(path, "position")
    backward = ((sample_at(ends, t_pos, pos) - sample_at(ends - STEP_S, t_pos, pos)) / STEP_S).astype(np.float32)

    moving = test & (np.linalg.norm(central, axis=1) > MOVING)
    result = {"session": session["session"], "label_time": session["label_time"], "step_s": STEP_S,
              "label_agreement_r2_backward_vs_central": {
                  "test_all": metrics(central[test], backward[test])["r2"],
                  "test_moving_above_10cms": metrics(central[moving], backward[moving])["r2"]},
              "test_r2": {}}
    for label_name, target in [("central (current label)", central), ("backward", backward)]:
        moving_t = test & (np.linalg.norm(target, axis=1) > MOVING)
        wiener = WienerDecoder(**channel_loss.CONFIG["Wiener"]).fit(features, target, train)
        kalman = KalmanDecoder(**channel_loss.CONFIG["Kalman"]).fit(features, target, train, position=session["position"],
                                                                   bin_size=session["bin_size"])
        for decoder_name, model in [("Wiener", wiener), ("Kalman", kalman)]:
            prediction = model.predict(features)
            result["test_r2"][f"{decoder_name}, {label_name}"] = {
                "all": metrics(target[test], prediction[test])["r2"],
                "moving_above_10cms (true speed of this target)": metrics(target[moving_t], prediction[moving_t])["r2"]}
    OUT_JSON.write_text(json.dumps(result, indent=2) + "\n")
    print(f"backward vs central label agreement (R²): {result['label_agreement_r2_backward_vs_central']}")
    for k, v in result["test_r2"].items():
        print(f"  {k:32s} test R² all {v['all']:.4f}, > 10 cm/s {v['moving_above_10cms (true speed of this target)']:.4f}")
    print(f"saved {OUT_JSON}")


if __name__ == "__main__":
    main()
