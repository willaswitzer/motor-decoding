"""Bin-center (results/archive_bin_center.csv) vs bin-end (results.csv) numbers, per seed.

Old values come from the archived bin-center rows: Experiment A clean test R² (seeds 1-4
for deep decoders; Wiener and Kalman one fit) and channel_loss_random (clean, 50% zeroed,
50% imputed; seeds 1-5, commit 5e23796). New values come from results.csv (bin-end).

Usage:  python checks/compare_label_regimes.py
"""
import csv
import json
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
OLD_CHANNEL_LOSS_COMMIT = "5e23796"


def load(path):
    with open(path) as f:
        return list(csv.DictReader(f))


def table(rows, experiment, conditions, commit=None):
    """{(decoder, seed, condition): r2} for one experiment (latest row per key)."""
    out = {}
    for row in rows:
        if row["experiment"] != experiment or row["condition"] not in conditions:
            continue
        if commit is not None and row["commit"] != commit:
            continue
        out[(row["decoder"], int(row["seed"]), row["condition"])] = float(row["r2"])
    return out


old_rows = load(REPO / "results" / "archive_bin_center.csv")
new_rows = load(REPO / "results.csv")
regimes = set()
for row in new_rows:
    regimes.add(json.loads(row["params"])["label_time"])
print(f"new rows: {len(new_rows)}, label regimes {sorted(regimes)}; archived rows: {len(old_rows)}")

print("\nExperiment A, clean test R² (old = bin-center A rows; seed 5 had no A row)")
old_a = table(old_rows, "baselines", ["clean"])
new_a = table(new_rows, "baselines", ["clean"])
print(f"  {'decoder':12s} {'seed':>4s} {'old':>7s} {'new':>7s} {'change':>8s}")
for key in sorted(new_a):
    decoder, seed, condition = key
    old = old_a.get(key)
    if old is None:
        print(f"  {decoder:12s} {seed:4d} {'—':>7s} {new_a[key]:7.4f}")
    else:
        print(f"  {decoder:12s} {seed:4d} {old:7.4f} {new_a[key]:7.4f} {new_a[key] - old:+8.4f}")

conditions = ["zeroed_loss0.00", "zeroed_loss0.50", "imputed_loss0.50"]
old_random = table(old_rows, "channel_loss_random", conditions, commit=OLD_CHANNEL_LOSS_COMMIT)
new_random = table(new_rows, "channel_loss_random", conditions)
for condition in conditions:
    print(f"\nchannel_loss_random, {condition}: per seed, old (bin-center, {OLD_CHANNEL_LOSS_COMMIT}) vs new (bin-end)")
    decoders = []
    for decoder, seed, cond in sorted(new_random):
        if cond == condition and decoder not in decoders:
            decoders.append(decoder)
    for decoder in decoders:
        old_values = []
        new_values = []
        cells = []
        for seed in [0, 1, 2, 3, 4, 5]:
            key = (decoder, seed, condition)
            if key in new_random and key in old_random:
                old_values.append(old_random[key])
                new_values.append(new_random[key])
                cells.append(f"s{seed} {old_random[key]:.4f}->{new_random[key]:.4f}")
        mean_change = float(np.mean(np.array(new_values) - np.array(old_values)))
        print(f"  {decoder:20s} mean change {mean_change:+.4f} | " + "; ".join(cells))
