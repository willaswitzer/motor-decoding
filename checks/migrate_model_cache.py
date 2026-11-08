"""One-off migration of the old label+seed model cache to the configuration-keyed cache.

Old files: models/ses-CO-20140203/<label>_seed<s>.pt (24 files: 4 deep decoders x seeds
0-5). For each file:
  1. Build its configuration from the saved model's own settings (params(), training
     settings, seed) plus the day-0 input spec, target spec, kept units and train/val
     masks, and check it equals the configuration get_model in channel_loss_random.py
     will request (same key, so the migrated file is the one the experiments load).
  2. Record the decoder source it was actually trained under: 581bf36's decoders for
     seeds 0-4 (trained before 581bf36 was committed; seed-1 retrain proof in the decision
     log), the current decoders for seed 5 (trained at 6a986b6; decoders unchanged since).
  3. Save it under its hashed name with a sidecar, reload it through load_model with the
     configuration get_model requests (the 581bf36 -> current override in
     docs/source-overrides.json lets seeds 0-4 load), and require identical weights and
     identical predictions on the full day-0 session.
  4. Move the old file to scratch/models_old/ (removed only after both experiment reruns
     reproduce their committed rows from the migrated cache).

Usage:  python checks/migrate_model_cache.py <worktree at 581bf36>
"""
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "experiments"))
sys.path.insert(0, str(REPO))
import channel_loss_random as experiment
import model_cache
from common import split_trials
from data import get_session, list_sessions
from decoders import active_units, causal_gaussian_smooth

WORKTREE_581 = Path(sys.argv[1]).resolve()
SESSION_DIR = "ses-CO-20140203"
OLD_DIR = REPO / "models" / SESSION_DIR
MOVED_DIR = REPO / "scratch" / "models_old"
SUMMARY_JSON = REPO / "checks" / "model_cache_migration.json"
LABELS = ["GRU", "GRU+dropout", "Transformer", "Transformer+dropout"]
OLDER_SEEDS = [0, 1, 2, 3, 4]       # trained 21:39-22:19 on 2026-11-07, 581bf36's code
NEWER_SEEDS = [5]                   # trained in the structured rerun at 6a986b6
THREADS = 4

torch.set_num_threads(THREADS)
source_581 = model_cache.source_fingerprint(WORKTREE_581 / "decoders")
source_current = model_cache.source_fingerprint()

# The override for the 20 older models, written before any of them is loaded.
ledger = []
if model_cache.OVERRIDES_JSON.exists():
    ledger = json.loads(model_cache.OVERRIDES_JSON.read_text())
override = {
    "from_source": source_581, "to_source": source_current,
    "from_code": "581bf36 decoders/", "to_code": "decoders/ since 9b07da5 (unchanged at 6a986b6)",
    "reason": "Refactors proven bit-identical: silence_units (bcf3492) and chunk_starts/chunk_loss "
              "(9b07da5); same-seed fits give bit-identical weights to the original code.",
    "evidence": ["decision log 2026-11-07: silence_units refactor bit-identical (bcf3492)",
                 "decision log 2026-11-07: chunk_starts/chunk_loss refactor bit-identical (9b07da5)",
                 "decision log 2026-11-08: 581bf36's code reproduces the cached seed-1 models (2c6b216)"],
    "applies_to": "the 20 deep models of seeds 0-4 in models/ses-CO-20140203, migrated 2026-11-08",
}
already = False
for entry in ledger:
    if entry["from_source"] == source_581 and entry["to_source"] == source_current:
        already = True
if not already:
    ledger.append(override)
    model_cache.OVERRIDES_JSON.write_text(json.dumps(ledger, indent=2) + "\n")

# Day-0 data exactly as channel_loss_random.run prepares it.
session = get_session(list_sessions().path[0])
velocity = session["velocity"]
train, val, test = split_trials(session["trial_ids"])
keep = active_units(session["spikes"], train, session["bin_size"], experiment.MIN_RATE_HZ)
features = causal_gaussian_smooth(session["spikes"][:, keep], experiment.SMOOTH_SD_BINS)

summary = {"source_581bf36": source_581, "source_current": source_current,
           "torch": torch.__version__, "numpy": np.__version__, "threads": THREADS, "models": {}}
MOVED_DIR.mkdir(parents=True, exist_ok=True)
for label in LABELS:
    for seed in OLDER_SEEDS + NEWER_SEEDS:
        old_path = OLD_DIR / f"{label}_seed{seed}.pt"
        old_model = torch.load(old_path, weights_only=False)
        if seed in OLDER_SEEDS:
            trained_source = source_581
        else:
            trained_source = source_current

        # 1. The old model's own settings must give the configuration get_model requests.
        stored_config = model_cache.cache_config(old_model, experiment.INPUT_SPEC, experiment.target_spec(session),
                                                 SESSION_DIR, keep, train, val, source=trained_source)
        requested_config = experiment.deep_cache_config(label, seed, keep, train, val, session)
        same_key = model_cache.cache_key(stored_config) == model_cache.cache_key(requested_config)
        assert same_key, f"{label} seed {seed}: stored settings do not match get_model's request"
        assert old_model.seed == seed, f"{label} seed {seed}: file name and model seed disagree"

        # 2-3. Save under the hashed name; reload exactly as get_model will.
        new_path = model_cache.model_path(experiment.MODELS, label, requested_config)
        model_cache.save_model(old_model, stored_config, new_path)
        reloaded = model_cache.load_model(new_path, requested_config)

        old_state = old_model.net.state_dict()
        new_state = reloaded.net.state_dict()
        n_equal = 0
        for key in old_state:
            if torch.equal(old_state[key], new_state[key]):
                n_equal += 1
        old_prediction = old_model.predict(features)
        new_prediction = reloaded.predict(features)
        predictions_equal = bool(np.array_equal(old_prediction, new_prediction))
        assert n_equal == len(old_state) and predictions_equal, f"{label} seed {seed} changed"

        # 4. Keep the old file until both reruns reproduce their rows.
        shutil.move(str(old_path), str(MOVED_DIR / old_path.name))
        result = {"new_file": new_path.name, "trained_source": trained_source, "same_key": same_key,
                  "tensors_equal": n_equal, "tensors_total": len(old_state),
                  "predictions_equal": predictions_equal, "prediction_bins": int(len(new_prediction))}
        summary["models"][f"{label} seed {seed}"] = result
        print(f"{label:20s} seed {seed}: {result}")

SUMMARY_JSON.write_text(json.dumps(summary, indent=2) + "\n")
print("saved", SUMMARY_JSON)
