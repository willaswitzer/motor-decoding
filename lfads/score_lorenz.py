"""LFADS known-answer test score (spec docs/specs/experiment-b-dynamics-v1.md, B3): do the
inferred factors recover the true Lorenz states? Runs in the MAIN environment (numpy, h5py).

Recovery = R² of the true Lorenz states (x, y, z) predicted by a linear map (least squares
with intercept) from the posterior-mean factors: the map is fit on the TRAINING trials and
scored on the HELD-OUT trials, then averaged over the 3 states. PASS if R² >= PASS_R2 (0.8,
fixed in the spec before running). Also reported, as the overfitting check: the training
and validation reconstruction losses at the kept checkpoint (from the CSV log), and a
reference: the same linear map from causally smoothed spike counts (what LFADS should beat).

Usage:  python lfads/score_lorenz.py [seed]     # writes checks/lfads_lorenz_known_answer.json
"""
import csv
import json
import sys
from pathlib import Path

import h5py
import numpy as np

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
from decoders import causal_gaussian_smooth

PASS_R2 = 0.8
OUT_JSON = REPO / "checks" / "lfads_lorenz_known_answer.json"


def r2_linear(train_x, train_y, test_x, test_y):
    """Mean over output columns of held-out R² of least squares with intercept."""
    A = np.c_[train_x, np.ones(len(train_x))]
    coef, *_ = np.linalg.lstsq(A, train_y, rcond=None)
    pred = np.c_[test_x, np.ones(len(test_x))] @ coef
    ss_res = ((test_y - pred) ** 2).sum(0)
    ss_tot = ((test_y - test_y.mean(0)) ** 2).sum(0)
    return float((1 - ss_res / ss_tot).mean()), (1 - ss_res / ss_tot).tolist()


def main():
    seed = int(sys.argv[1]) if len(sys.argv) > 1 else 0
    run_dir = REPO / "scratch" / "lfads_runs" / f"lorenz_seed{seed}"
    with h5py.File(run_dir / "lfads_output_lorenz.h5", "r") as f:
        factors = {s: f[f"{s}_factors"][()] for s in ["train", "valid"]}
        latents = {s: f[f"{s}_latents"][()] for s in ["train", "valid"]}
        spikes = {s: f[f"{s}_recon_data"][()] for s in ["train", "valid"]}
    flat = lambda a: a.reshape(-1, a.shape[-1])
    r2, per_state = r2_linear(flat(factors["train"]), flat(latents["train"]), flat(factors["valid"]), flat(latents["valid"]))
    smooth = {s: np.stack([causal_gaussian_smooth(trial, 2.5) for trial in spikes[s]]) for s in spikes}
    r2_smooth, _ = r2_linear(flat(smooth["train"]), flat(latents["train"]), flat(smooth["valid"]), flat(latents["valid"]))

    rows = list(csv.DictReader(open(run_dir / "csv_logs" / "metrics.csv")))
    epochs = [r for r in rows if r.get("valid/recon_smth")]
    best = min(epochs, key=lambda r: float(r["valid/recon_smth"]))
    train_recon = [float(r["train/recon"]) for r in rows if r.get("train/recon") and r["epoch"] == best["epoch"]]
    result = {"seed": seed, "pass_threshold": PASS_R2, "recovery_r2_heldout": r2, "recovery_r2_per_state": per_state,
              "passed": r2 >= PASS_R2, "reference_r2_smoothed_spikes": r2_smooth,
              "epochs_run": int(max(float(r["epoch"]) for r in rows)) + 1,
              "kept_epoch": int(float(best["epoch"])),
              "valid_recon_at_kept": float(best["valid/recon"]) if best.get("valid/recon") else None,
              "train_recon_at_kept": train_recon[0] if train_recon else None,
              "n_train_trials": int(len(factors["train"])), "n_valid_trials": int(len(factors["valid"]))}
    OUT_JSON.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
