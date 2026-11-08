"""POST HOC, DESCRIPTIVE (no verdicts): splits requested on 2026-11-08 after the item 26 and
item 33 results were seen (decision log, item 33 Finding).

  1. Residual R² on moving AND post-go bins (true speed > 10 and > 5 cm/s, from the go bin
     on), against the item-33 reference T (oracle template, zero before the go bin).
  2. Post-go absolute R² for each decoder, next to the fair and oracle templates.
  3. Residual correlation per axis: corr(yhat - T, v - T) on post-go bins and on moving AND
     post-go bins. Positive = the decoder captures trial-specific deviations from the
     average reach even where timing errors lower R².

Same models (Wiener, Kalman; GRU and Transformer seeds 1-5 from the cache), test bins,
label regime and reference as experiments/decoder_movement_residual.py. Output:
results/post_hoc_post_go_splits.csv (every row marked post_hoc); nothing goes to
results.csv.

Usage:  python checks/post_hoc_post_go_splits.py
"""
import csv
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

OUT_CSV = REPO / "results" / "post_hoc_post_go_splits.csv"

session = get_session(list_sessions().path[0])
velocity = session["velocity"]
train, val, test = split_trials(session["trial_ids"])
keep = active_units(session["spikes"], train, session["bin_size"], channel_loss.MIN_RATE_HZ)
features = causal_gaussian_smooth(session["spikes"][:, keep], channel_loss.SMOOTH_SD_BINS)
table = template.trial_table(session)
train_ids = template.trial_ids_in(session, train)
test_ids = template.trial_ids_in(session, test)
post_go = test & analysis.post_go_mask(table, test_ids, len(velocity))
speed = np.linalg.norm(velocity, axis=1)
masks = {"post_go": post_go}
for threshold in analysis.MOVING_SPEEDS:
    masks[f"moving_above_{int(threshold)}cms_post_go"] = post_go & (speed > threshold)
reference, n_fallbacks = analysis.oracle_reference(table, velocity, train_ids, test_ids)

# Template predictions for split 2: fair (zero before go) and oracle (unzeroed, as committed).
template_predictions = {}
for variant, name in template.VARIANTS.items():
    aligned, _ = template.alignment_bins(table, velocity, variant)
    templates = template.build_templates(velocity, table, aligned, train_ids)
    if variant == "fair":
        zero_before_go = True
    else:
        zero_before_go = False
    template_predictions[name] = template.predict(templates, table, aligned, test_ids, len(velocity), zero_before_go)

predictions = analysis.decoder_predictions(session, features, velocity, train, val, keep)

rows = []
for (decoder, seed), prediction in predictions.items():
    residual_truth = velocity - reference
    residual_prediction = prediction - reference
    for subset, mask in masks.items():
        record = {"post_hoc": True, "decoder": decoder, "seed": seed, "subset": subset, "n_bins": int(mask.sum())}
        record["residual_r2"] = metrics(residual_truth[mask], residual_prediction[mask])["r2"]
        for axis, axis_name in enumerate(["x", "y"]):
            record[f"residual_corr_{axis_name}"] = float(np.corrcoef(residual_prediction[mask, axis],
                                                                     residual_truth[mask, axis])[0, 1])
        record["absolute_r2"] = metrics(velocity[mask], prediction[mask])["r2"]
        rows.append(record)
for name, prediction in template_predictions.items():
    for subset, mask in masks.items():
        rows.append({"post_hoc": True, "decoder": name, "seed": 0, "subset": subset, "n_bins": int(mask.sum()),
                     "absolute_r2": metrics(velocity[mask], prediction[mask])["r2"]})

with open(OUT_CSV, "w", newline="") as f:
    fields = ["post_hoc", "decoder", "seed", "subset", "n_bins", "absolute_r2", "residual_r2",
              "residual_corr_x", "residual_corr_y"]
    writer = csv.DictWriter(f, fieldnames=fields)
    writer.writeheader()
    writer.writerows(rows)

print(f"POST HOC, DESCRIPTIVE (no verdicts). label time {session['label_time']}; onset fallbacks {n_fallbacks}")
bin_counts = []
for subset, mask in masks.items():
    bin_counts.append(f"{subset} {int(mask.sum())}")
print("bins: " + ", ".join(bin_counts))
for subset in masks:
    print(f"\n{subset}: mean ± SD over seeds 1-5 (one fit for Wiener, Kalman, templates)")
    print(f"  {'decoder':26s} {'absolute R²':>16s} {'residual R²':>16s} {'resid corr x':>16s} {'resid corr y':>16s}")
    for decoder in ["Template (fair, go cue)", "Template (oracle, onset)", "Wiener", "Kalman", "GRU", "Transformer"]:
        cells = []
        for column in ["absolute_r2", "residual_r2", "residual_corr_x", "residual_corr_y"]:
            values = []
            for row in rows:
                if row["decoder"] == decoder and row["subset"] == subset and column in row:
                    values.append(row[column])
            if len(values) == 0:
                cells.append(f"{'—':>16s}")
            elif len(values) == 1:
                cells.append(f"{values[0]:16.4f}")
            else:
                cells.append(f"{np.mean(values):8.4f} ± {np.std(values, ddof=1):.4f}")
        print(f"  {decoder:26s} " + " ".join(cells))
print(f"\nsaved {OUT_CSV}")
