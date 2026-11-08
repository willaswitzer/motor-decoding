"""Calibrate the coverage gate's G3 to the real trial-to-trial heterogeneity
(checks/gate_heterogeneity.json; training and validation trials only). Simulated data
only; nothing real is read here except that JSON.

G3 has G2's structure with peak-speed log-SD set to the measured value, and grid-searches
four error parameters so that, on
sets of 27 simulated trials (the number of validation trials measured), the mean error
statistics match the real ones:
    rho (lag-1 AR(1) correlation)   -> real within-trial lag-1 autocorrelation
    offset_share                    -> real offset share
    scale_log_sd (per-trial scale)  -> real log-SD of per-trial error mean square
    speed_share                     -> (shapes all three; real errors are larger in reaches)
The first grid (speed_share 0.5; rho 0.97-0.99, offset 0-0.15, scale 0.2-0.7) put the best
point on three edges (rho 0.97, offset 0, scale 0.2) and matched the spread but not the
lag-1 autocorrelation (0.951 vs 0.975); it was extended ONCE (as frozen rule 10 does for
hyperparameter grids): lower rho and scale, and speed_share free.
Distance = sum over the three statistics of ((simulated - real) / real)². The best grid
point is printed and written; it is then copied into checks/bootstrap_coverage.py as G3
(by hand, committed before the gate is rerun).

Usage:  python checks/gate_g3_calibration.py      # writes checks/gate_g3_calibration.json
"""
import itertools
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "experiments"))
sys.path.insert(0, str(REPO / "checks"))
import bootstrap_coverage as gate
from gate_heterogeneity import error_statistics

N_SETS = 100
RHO_GRID = [0.8, 0.9, 0.93, 0.95, 0.97, 0.98, 0.99]
OFFSET_GRID = [0.0, 0.05, 0.1]
SCALE_GRID = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6]
SPEED_SHARE_GRID = [0.5, 0.75, 0.9]
KEYS = ["lag1_autocorrelation", "offset_share", "log_sd_error_mean_square"]


def main():
    real = json.loads((REPO / "checks" / "gate_heterogeneity.json").read_text())["real"]
    n_trials = real["n_val_trials"]
    results = []
    for speed_share, rho, offset_share, scale_log_sd in itertools.product(
            SPEED_SHARE_GRID, RHO_GRID, OFFSET_GRID, SCALE_GRID):
        params = {"speed_share": speed_share, "rho": rho, "offset_share": offset_share,
                  "scale_log_sd": scale_log_sd, "peak_log_sd": real["peak_speed_log_sd"]}
        rng = np.random.default_rng([gate.SEED, 200])          # same stream at every grid point
        error_sd, rms_speed = gate.calibrated(rng, params)
        collected = []
        for _ in range(N_SETS):
            velocity = gate.simulate_velocity(rng, n_trials, params["peak_log_sd"])
            collected.append(error_statistics(list(gate.simulate_error(rng, velocity, error_sd, params, rms_speed))))
        simulated = {k: float(np.mean([c[k] for c in collected])) for k in KEYS}
        distance = float(sum(((simulated[k] - real[k]) / real[k]) ** 2 for k in KEYS))
        results.append({"params": params, "simulated": simulated, "distance": distance})
    best = min(results, key=lambda r: r["distance"])
    out = {"real": {k: real[k] for k in KEYS}, "n_trials": n_trials, "n_sets": N_SETS,
           "best": best, "grid": results}
    (REPO / "checks" / "gate_g3_calibration.json").write_text(json.dumps(out, indent=2) + "\n")
    print("real:      " + ", ".join(f"{k} {real[k]:.3f}" for k in KEYS))
    print("best G3:   " + ", ".join(f"{k} {best['simulated'][k]:.3f}" for k in KEYS)
          + f"  (distance {best['distance']:.4f})")
    print(f"params: {best['params']}")


if __name__ == "__main__":
    main()
