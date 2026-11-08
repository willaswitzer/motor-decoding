"""Retrain proof: do the cached seed-1 deep models come from 581bf36's code?

Runs 581bf36's own code (a git worktree): its decoders, its preprocessing and its
get_model, with the model cache pointed at an empty temp directory so nothing is loaded.
Retrains seed 1 of GRU, GRU+dropout, Transformer and Transformer+dropout, then compares
every weight tensor, the normalization statistics, the val R² history and the chosen
epoch with the cached files in the main repo, bit for bit.

Usage: python retrain_proof.py <worktree at 581bf36> <main repo> <out.json>
"""
import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

WORKTREE = Path(sys.argv[1]).resolve()
MAIN_REPO = Path(sys.argv[2]).resolve()
OUT_JSON = Path(sys.argv[3])
SEED = 1
THREADS = 4          # the default on this machine; the original training ran on the default
LABELS = ["GRU", "GRU+dropout", "Transformer", "Transformer+dropout"]
SESSION_DIR = "ses-CO-20140203"

# 581bf36's code first on the path, so decoders, data and the experiment module are its own.
sys.path.insert(0, str(WORKTREE / "experiments"))
sys.path.insert(0, str(WORKTREE))
torch.set_num_threads(THREADS)

import exp_d_channel_loss as old_experiment            # 581bf36's experiment script
import decoders.rnn as old_rnn
from common import split_trials
from data import get_session, list_sessions
from decoders import active_units, causal_gaussian_smooth

assert Path(old_rnn.__file__).resolve().is_relative_to(WORKTREE), old_rnn.__file__
assert Path(old_experiment.__file__).resolve().is_relative_to(WORKTREE), old_experiment.__file__

# Preprocessing exactly as 581bf36's run(): training-bin unit selection, causal smoothing.
session = get_session(list_sessions().path[0])
velocity = session["velocity"]
train, val, test = split_trials(session["trial_ids"])
keep = active_units(session["spikes"], train, session["bin_size"], old_experiment.MIN_RATE_HZ)
features = causal_gaussian_smooth(session["spikes"][:, keep], old_experiment.SMOOTH_SD_BINS)

results = {"torch": torch.__version__, "numpy": np.__version__,
           "threads": torch.get_num_threads(), "seed": SEED, "code": "581bf36",
           "n_units": int(features.shape[1]), "models": {}}
with tempfile.TemporaryDirectory() as empty_cache:
    old_experiment.MODELS = Path(empty_cache)
    for label in LABELS:
        retrained = old_experiment.get_model(label, SEED, features, velocity, train, val, session)
        cached = torch.load(MAIN_REPO / "models" / SESSION_DIR / f"{label}_seed{SEED}.pt",
                            weights_only=False)

        retrained_state = retrained.net.state_dict()
        cached_state = cached.net.state_dict()
        n_equal = 0
        differing = []
        for key in cached_state:
            if torch.equal(retrained_state[key], cached_state[key]):
                n_equal += 1
            else:
                differing.append(key)
        normalization_equal = True
        for name in ["x_mu", "x_sd", "y_mu", "y_sd"]:
            if not np.array_equal(getattr(retrained, name), getattr(cached, name)):
                normalization_equal = False
        results["models"][label] = {
            "tensors_equal": n_equal, "tensors_total": len(cached_state),
            "differing_tensors": differing,
            "normalization_equal": normalization_equal,
            "history_equal": retrained.history == cached.history,
            "epochs_run": [retrained.epochs_run, cached.epochs_run],
            "val_r2": [retrained.val_r2, cached.val_r2],
        }
        print(label, results["models"][label])

OUT_JSON.write_text(json.dumps(results, indent=2))
print("saved", OUT_JSON)
