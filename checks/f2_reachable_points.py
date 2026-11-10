"""POST HOC, descriptive (2026-11-09; the frozen F2 numbers in
results/interpretability_fixed_points.csv are not changed): which F2 fixed and slow points a
GRU could ever reach.

A GRU state is a convex combination of the previous state and a tanh output, so a state
that starts in [-1, 1]^H stays there. The frozen F2 search is unconstrained, and at large |h|
the update gate saturates (F(h) ~ h), so q can vanish at states no input could produce. This
check reruns the same deterministic search (same initial states, seeds and settings as
experiments/interpretability.py), stops if any model's point count differs from the committed
CSV, and splits every point by whether it lies inside the reachable box (max |h_i| <= 1).
For the in-box points: counts, stability, slow modes, rotation frequencies, decoded velocity,
and the slow-subspace share for the in-box fixed point nearest the test-state mean.

Usage:  python checks/f2_reachable_points.py   # writes checks/f2_reachable_points.json
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "experiments"))
sys.path.insert(0, str(REPO))
import fixed_points as fp
import interpretability as F
from data import get_session, list_sessions

OUT = REPO / "checks" / "f2_reachable_points.json"


def main():
    committed = pd.read_csv(REPO / "results" / "interpretability_fixed_points.csv")
    session = get_session(list_sessions().path[0])
    d = F.setup(session)
    out = {"note": "post hoc, descriptive; frozen F2 numbers unchanged", "models": []}
    for variant in d["keep"]:
        states = F.all_states(session, d, variant)
        for (model, s), (net, H, decoder) in states.items():
            if net is None or (variant != "all units" and model == "GRU+dropout"):
                continue
            step = fp.gru_step_fn(net.gru, np.zeros(net.gru.input_size))
            traj = H[d["train"]].astype(np.float64)
            rng = np.random.default_rng(s)
            inits = traj[rng.choice(len(traj), F.N_INITS, replace=False)]
            inits = inits + rng.normal(0, 1, inits.shape) * F.INIT_NOISE * traj.std(0)
            scale = float(np.sqrt(((traj - traj.mean(0)) ** 2).sum(1).mean()))
            points = fp.find(step, inits, scale)
            n_committed = int(((committed.variant == variant) & (committed.model == model) & (committed.seed == s)).sum())
            if n_committed != len(points):
                raise SystemExit(f"MISMATCH {variant} {model} seed {s}: {len(points)} points vs {n_committed} committed")
            test_states = H[d["test"]].astype(np.float64)
            centre = test_states.mean(0)
            inside = [p for p in points if np.abs(p["h"]).max() <= 1.0]
            fixed_in = [p for p in inside if p["kind"] == "fixed"]
            row = {"variant": variant, "model": model, "seed": s, "n_points": len(points),
                   "n_fixed": sum(p["kind"] == "fixed" for p in points), "n_inside_box": len(inside),
                   "n_fixed_inside_box": len(fixed_in),
                   "max_abs_h_median_all": float(np.median([np.abs(p["h"]).max() for p in points]))}
            if fixed_in:
                descs = [fp.describe(p) for p in fixed_in]
                nearest = min(fixed_in, key=lambda p: np.linalg.norm(p["h"] - centre))
                U = fp.slow_subspace(nearest)
                Xc = test_states - test_states.mean(0)
                vel = [None, None]
                if decoder is not None:
                    with torch.no_grad():
                        z = net.out(torch.tensor(nearest["h"], dtype=torch.float32)[None]).numpy()[0]
                    vel = [float(v) for v in z * decoder.y_sd + decoder.y_mu]
                spread = np.array([p["h"] for p in fixed_in])
                row.update({
                    "inside_fixed_stable_fraction": float(np.mean([x["stable"] for x in descs])),
                    "inside_fixed_slow_modes_median": float(np.median([x["n_slow_modes"] for x in descs])),
                    "inside_fixed_rotation_hz": sorted({f for x in descs for f in x["slow_rotation_hz"]}),
                    "inside_fixed_rms_spread_over_trajectory_scale": float(
                        np.sqrt(((spread - spread.mean(0)) ** 2).sum(1).mean()) / scale) if len(fixed_in) > 1 else 0.0,
                    "nearest_inside": {**fp.describe(nearest), "distance_to_test_mean": float(np.linalg.norm(nearest["h"] - centre)),
                                       "decoded_velocity": vel,
                                       "slow_share_of_test_variance": float(((Xc @ U) ** 2).sum() / (Xc ** 2).sum()) if U.shape[1] else 0.0},
                })
            out["models"].append(row)
            print(f"  {variant[:7]} {model:14s} seed {s}: {len(points)} points ({row['n_fixed']} fixed); inside box "
                  f"{len(inside)} ({len(fixed_in)} fixed); nearest inside {row.get('nearest_inside')}", flush=True)
    OUT.write_text(json.dumps(out, indent=2, default=float) + "\n")
    print(f"all point counts reproduced; saved {OUT}")


if __name__ == "__main__":
    main()
