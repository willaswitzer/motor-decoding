"""Why is test R² above validation R² for every decoder? (phase-1 review, question 3;
descriptive, no verdict, nothing written to results.csv)

Compares the validation block (trials 70-85% of the session) with the test block (85-100%)
on day 0, bin-end labels:
  - behavior: velocity variance, mean speed on trial bins, mean peak speed per trial,
    trials per target, fraction of bins before the go bin and moving (> 10 cm/s);
  - the no-neural templates (fair, oracle), built from training trials and scored on each
    block: if they also rise on test, the test block is easier;
  - every Experiment A decoder's R², on all bins and on moving bins, per block (Wiener and
    Kalman refit; GRU and Transformer seeds 1-5 from the cache, nothing trained).

Usage:  python checks/split_difficulty.py     # writes checks/split_difficulty.json
"""
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "experiments"))
sys.path.insert(0, str(REPO))
import channel_loss_random as channel_loss
import decoder_movement_residual as analysis
import template_baseline as template
from common import metrics, split_trials
from data import get_session, list_sessions
from decoders import active_units, causal_gaussian_smooth

MOVING = 10.0
OUT_JSON = REPO / "checks" / "split_difficulty.json"

session = get_session(list_sessions().path[0])
velocity = session["velocity"]
train, val, test = split_trials(session["trial_ids"])
keep = active_units(session["spikes"], train, session["bin_size"], channel_loss.MIN_RATE_HZ)
features = causal_gaussian_smooth(session["spikes"][:, keep], channel_loss.SMOOTH_SD_BINS)
speed = np.linalg.norm(velocity, axis=1)
table = template.trial_table(session)
train_ids = template.trial_ids_in(session, train)
blocks = {"val": val, "test": test}
result = {"label_time": session["label_time"], "blocks": {}}

# Behavior per block.
for name, mask in blocks.items():
    ids = template.trial_ids_in(session, mask)
    post_go = mask & analysis.post_go_mask(table, ids, len(velocity))
    peaks = []
    targets = {}
    for trial_id in ids:
        peaks.append(float(speed[table[trial_id]["bins"]].max()))
        target = table[trial_id]["target"]
        targets[target] = targets.get(target, 0) + 1
    result["blocks"][name] = {
        "trials": len(ids), "bins": int(mask.sum()),
        "velocity_variance_per_axis": [float(v) for v in velocity[mask].var(0)],
        "mean_speed": float(speed[mask].mean()), "mean_peak_speed_per_trial": float(np.mean(peaks)),
        "trials_per_target": {str(k): v for k, v in sorted(targets.items())},
        "fraction_pre_go": float((mask & ~post_go).sum() / mask.sum()),
        "fraction_moving": float((mask & (speed > MOVING)).sum() / mask.sum()),
        "r2": {},
    }

# No-neural templates from training trials, scored on each block.
for variant, label in template.VARIANTS.items():
    aligned, _ = template.alignment_bins(table, velocity, variant)
    templates = template.build_templates(velocity, table, aligned, train_ids)
    if variant == "fair":
        zero_before_go = True
    else:
        zero_before_go = False
    for name, mask in blocks.items():
        ids = template.trial_ids_in(session, mask)
        prediction = template.predict(templates, table, aligned, ids, len(velocity), zero_before_go)
        moving = mask & (speed > MOVING)
        result["blocks"][name]["r2"][label] = {"all": metrics(velocity[mask], prediction[mask])["r2"],
                                               "moving": metrics(velocity[moving], prediction[moving])["r2"]}

# Decoders (seeds 1-5 averaged for the deep ones).
predictions = analysis.decoder_predictions(session, features, velocity, train, val, keep)
for name, mask in blocks.items():
    moving = mask & (speed > MOVING)
    collected = {}
    for (decoder, seed), prediction in predictions.items():
        entry = collected.setdefault(decoder, {"all": [], "moving": []})
        entry["all"].append(metrics(velocity[mask], prediction[mask])["r2"])
        entry["moving"].append(metrics(velocity[moving], prediction[moving])["r2"])
    for decoder, values in collected.items():
        result["blocks"][name]["r2"][decoder] = {"all": float(np.mean(values["all"])),
                                                 "moving": float(np.mean(values["moving"]))}

OUT_JSON.write_text(json.dumps(result, indent=2) + "\n")
val_block, test_block = result["blocks"]["val"], result["blocks"]["test"]
print(f"DESCRIPTIVE. label time {session['label_time']}")
for key in ["trials", "bins", "mean_speed", "mean_peak_speed_per_trial", "fraction_pre_go", "fraction_moving"]:
    print(f"  {key:28s} val {val_block[key]:.3f}   test {test_block[key]:.3f}")
print(f"  {'velocity variance (x, y)':28s} val {val_block['velocity_variance_per_axis']}   test {test_block['velocity_variance_per_axis']}")
print(f"  trials per target            val {val_block['trials_per_target']}")
print(f"                               test {test_block['trials_per_target']}")
print(f"  {'R² (all / moving)':28s} {'val':>16s} {'test':>16s} {'test - val':>18s}")
for label in val_block["r2"]:
    v, t = val_block["r2"][label], test_block["r2"][label]
    print(f"  {label:28s} {v['all']:7.3f} / {v['moving']:6.3f} {t['all']:7.3f} / {t['moving']:6.3f} "
          f"{t['all'] - v['all']:+8.3f} / {t['moving'] - v['moving']:+7.3f}")
print(f"saved {OUT_JSON}")
