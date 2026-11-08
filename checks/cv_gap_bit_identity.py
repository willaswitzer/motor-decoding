"""Bit-identity of the blocked-CV gap fixes on the Experiment A split (spec
docs/specs/uncertainty-and-blocked-cv-v1.md, code precondition 1).

The fixes: chunk_starts takes an `excluded` mask (no training chunk may contain one of
its bins); WienerDecoder and KalmanDecoder fits take a `held_out` mask and raise if a
training row's lag window or acceleration finite difference reaches one; Kalman's
transition pairs moved into transition_pairs(). On the Experiment A split (training
first, then validation, then test) none of this may change anything. Held out =
excluded = every bin from the first validation bin to the session end.

Checks, on day 0 with bin-end labels:
  1. chunk_starts with the mask equals the unfixed rule (tests/test_cv_gaps.py) for the
     GRU chunk (100) and the Transformer window (50).
  2. Wiener and Kalman at the kept settings: the guards do not fire, and every fitted
     array (Wiener W; Kalman A, Q, H, R, K) is exactly equal with and without the mask.
  3. The cached Experiment A deep models of seed 1 (GRU, GRU+dropout, Transformer,
     Transformer+dropout), retrained with the new code and the mask in this plain process
     (torch threads THREADS, as in checks/retrain_proof.py): every state_dict tensor,
     the normalization statistics, the val R² history and the chosen epoch equal the
     cached file's, bit for bit.

Usage:  python checks/cv_gap_bit_identity.py      # writes checks/cv_gap_bit_identity.json
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "experiments"))
sys.path.insert(0, str(REPO / "tests"))
sys.path.insert(0, str(REPO))
THREADS = 4
torch.set_num_threads(THREADS)

import channel_loss_random as channel_loss
import model_cache
from common import split_trials
from data import get_session, list_sessions
from decoders import KalmanDecoder, WienerDecoder, active_units, causal_gaussian_smooth
from decoders.rnn import chunk_starts
from test_cv_gaps import chunk_starts_unfixed

SEED = 1
LABELS = ["GRU", "GRU+dropout", "Transformer", "Transformer+dropout"]
OUT_JSON = REPO / "checks" / "cv_gap_bit_identity.json"

session = get_session(list_sessions().path[0])
velocity = session["velocity"]
train, val, test = split_trials(session["trial_ids"])
keep = active_units(session["spikes"], train, session["bin_size"], channel_loss.MIN_RATE_HZ)
features = causal_gaussian_smooth(session["spikes"][:, keep], channel_loss.SMOOTH_SD_BINS)
held_out = np.arange(len(velocity)) >= np.flatnonzero(val)[0]
result = {"label_time": session["label_time"], "torch": torch.__version__,
          "threads": torch.get_num_threads(), "seed": SEED}

# 1. chunk_starts.
result["chunk_starts_equal"] = {}
for chunk in [100, 50]:
    equal = bool(np.array_equal(chunk_starts(train, chunk, 10, held_out),
                                chunk_starts_unfixed(train, chunk, 10)))
    result["chunk_starts_equal"][str(chunk)] = equal
    print(f"1. chunk_starts, chunk {chunk}: equal to the unfixed rule: {equal}")

# 2. Wiener and Kalman.
wiener = [WienerDecoder(**channel_loss.CONFIG["Wiener"]).fit(features, velocity, train, mask)
          for mask in [None, held_out]]
kalman = [KalmanDecoder(**channel_loss.CONFIG["Kalman"]).fit(
              features, velocity, train, position=session["position"],
              bin_size=session["bin_size"], held_out=mask) for mask in [None, held_out]]
result["linear_equal"] = {"Wiener W": bool(np.array_equal(wiener[0].W, wiener[1].W))}
for name in ["A", "Q", "H", "R", "K"]:
    result["linear_equal"][f"Kalman {name}"] = bool(np.array_equal(getattr(kalman[0], name),
                                                                   getattr(kalman[1], name)))
print(f"2. linear fits equal with and without the mask (guards silent): {result['linear_equal']}")

# 3. Deep models of seed 1 against the cache.
result["models"] = {}
for label in LABELS:
    config = channel_loss.deep_cache_config(label, SEED, keep, train, val, session)
    path = model_cache.model_path(channel_loss.MODELS, label, config)
    cached = torch.load(path, weights_only=False)
    retrained = channel_loss.deep_decoder(label, SEED).fit(features, velocity, train, val, held_out)
    cached_state, retrained_state = cached.net.state_dict(), retrained.net.state_dict()
    differing = [key for key in cached_state if not torch.equal(cached_state[key], retrained_state[key])]
    normalization_equal = all(np.array_equal(getattr(cached, name), getattr(retrained, name))
                              for name in ["x_mu", "x_sd", "y_mu", "y_sd"])
    entry = {"cache_file": path.name, "tensors_equal": len(cached_state) - len(differing),
             "tensors_total": len(cached_state), "differing_tensors": differing,
             "normalization_equal": normalization_equal,
             "history_equal": cached.history == retrained.history,
             "epochs_run": [cached.epochs_run, retrained.epochs_run]}
    result["models"][label] = entry
    print(f"3. {label}: {entry['tensors_equal']}/{entry['tensors_total']} tensors equal, "
          f"normalization {normalization_equal}, history {entry['history_equal']}, "
          f"epochs {entry['epochs_run']} ({path.name})")

passed = (all(result["chunk_starts_equal"].values()) and all(result["linear_equal"].values())
          and all(m["tensors_equal"] == m["tensors_total"] and m["normalization_equal"]
                  and m["history_equal"] for m in result["models"].values()))
result["passed"] = passed
OUT_JSON.write_text(json.dumps(result, indent=2) + "\n")
print(f"PASSED: {passed}; saved {OUT_JSON}")
