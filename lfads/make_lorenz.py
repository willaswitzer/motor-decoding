"""Synthetic Lorenz spikes for the LFADS known-answer test (spec
docs/specs/experiment-b-dynamics-v1.md, B3), after Pandarinath et al. 2018 Methods 2.2
(docs/library.md L12b): sigma 10, rho 28, beta 8/3, Euler integration with dt 0.006;
65 conditions (random initial states) x 20 trials; N_NEURONS neurons whose rates are an
exponential of random linear read-outs of the (standardized) Lorenz states, baseline
BASELINE_HZ; Poisson spikes; 80/20 train / held-out split within each condition
(16 / 4 trials). Dynamics sped up 4x (every 4th Euler step is one 20 ms bin), as they did.

Writes scratch/lfads_data/lorenz.h5 with lfads-torch's keys (train/valid _encod_data,
_recon_data) plus the true states (train/valid _latents) for scoring recovery.

Usage:  python lfads/make_lorenz.py
"""
from pathlib import Path

import h5py
import numpy as np

SEED = 0
N_CONDITIONS, N_TRIALS, N_TRAIN = 65, 20, 16
N_NEURONS = 30
N_BINS = 50
BIN_S = 0.02
BASELINE_HZ = 5.0
GAIN = 1.0
DT, SPEEDUP, BURN_IN = 0.006, 4, 1000
SIGMA, RHO, BETA = 10.0, 28.0, 8.0 / 3.0
OUT = Path(__file__).resolve().parent.parent / "scratch" / "lfads_data" / "lorenz.h5"


def lorenz(state, steps):
    out = np.zeros((steps, 3))
    x = state.copy()
    for t in range(steps):
        dx = np.array([SIGMA * (x[1] - x[0]), x[0] * (RHO - x[2]) - x[1], x[0] * x[1] - BETA * x[2]])
        x = x + DT * dx
        out[t] = x
    return out


def main():
    rng = np.random.default_rng(SEED)
    latents = []
    for _ in range(N_CONDITIONS):
        start = lorenz(rng.normal(0, 10, 3) + [0, 0, 25], BURN_IN)[-1]
        latents.append(lorenz(start, N_BINS * SPEEDUP)[::SPEEDUP])
    latents = np.array(latents)                                   # [C, T, 3]
    z = (latents - latents.mean((0, 1))) / latents.std((0, 1))
    W = rng.normal(0, 1 / np.sqrt(3), (3, N_NEURONS))
    rates = BASELINE_HZ * np.exp(GAIN * z @ W)                    # [C, T, N] Hz
    data = {"train": [], "valid": []}
    states = {"train": [], "valid": []}
    for c in range(N_CONDITIONS):
        for k in range(N_TRIALS):
            split = "train" if k < N_TRAIN else "valid"
            data[split].append(rng.poisson(rates[c] * BIN_S))
            states[split].append(latents[c])
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(OUT, "w") as f:
        for split in ["train", "valid"]:
            spikes = np.array(data[split], dtype=np.float32)
            f.create_dataset(f"{split}_encod_data", data=spikes)
            f.create_dataset(f"{split}_recon_data", data=spikes)
            f.create_dataset(f"{split}_latents", data=np.array(states[split], dtype=np.float32))
    print(f"{N_CONDITIONS * N_TRIALS} trials ({N_CONDITIONS * N_TRAIN} train), {N_NEURONS} neurons, {N_BINS} bins; "
          f"mean rate {np.mean(data['train']) / BIN_S:.2f} Hz; saved {OUT}")


if __name__ == "__main__":
    main()
