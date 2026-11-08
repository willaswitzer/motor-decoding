"""Item 27 diagnostic (descriptive, no rows logged): why does the oracle template score below
the fair template over the full trial?

Hypothesis: the oracle predicts template values at every pre-onset offset, including the
long, variable pre-go periods (1.4-34 s on day 0), where movements are not aligned to
onset; the fair template predicts zero before the go bin. This script rebuilds both
templates with experiments/template_baseline.py's own functions and scores them
separately on test bins before the go bin and from the go bin on.

Usage:  python checks/template_pre_go_diagnostic.py
"""
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "experiments"))
sys.path.insert(0, str(REPO))
import template_baseline as template
from common import metrics, split_trials
from data import get_session, list_sessions

session = get_session(list_sessions().path[0])
velocity = session["velocity"]
train, val, test = split_trials(session["trial_ids"])
table = template.trial_table(session)
train_ids = template.trial_ids_in(session, train)
test_ids = template.trial_ids_in(session, test)

# Test bins before the go bin of their trial, and from the go bin on.
before_go = np.zeros(len(velocity), bool)
for trial_id in test_ids:
    trial = table[trial_id]
    before_go[trial["bins"][trial["bins"] < trial["go_bin"]]] = True
from_go = test & ~before_go
print(f"label time {session['label_time']}; test bins {int(test.sum())}: before go {int(before_go.sum())}, "
      f"from go {int(from_go.sum())}")
true_speed = np.linalg.norm(velocity, axis=1)
print(f"true mean speed: before go {true_speed[before_go].mean():.2f} cm/s, from go {true_speed[from_go].mean():.2f} cm/s")

for variant, name in template.VARIANTS.items():
    aligned, n_fallbacks = template.alignment_bins(table, velocity, variant)
    templates = template.build_templates(velocity, table, aligned, train_ids)
    if variant == "fair":
        zero_before_go = True
    else:
        zero_before_go = False
    prediction = template.predict(templates, table, aligned, test_ids, len(velocity), zero_before_go)
    predicted_speed = np.linalg.norm(prediction, axis=1)
    parts = []
    for part_name, mask in [("all test", test), ("before go", before_go), ("from go", from_go)]:
        parts.append(f"{part_name} R² {metrics(velocity[mask], prediction[mask])['r2']:.4f}")
    print(f"{name}: " + "; ".join(parts) + f"; mean predicted speed before go {predicted_speed[before_go].mean():.2f} cm/s")
