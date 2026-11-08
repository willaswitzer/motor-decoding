"""POST HOC sensitivity check for H2 (requested 2026-11-08 after the audit, after H2 results):
a DISJOINT same-array control.

The pre-registered H2 control (primary, unchanged) draws random units from the bank's own
array, which can include the bank's own units (audit: mean overlap 2.0-10.8 units per
draw), pulling the effect toward 0. Here the control draws from the array MINUS the bank.
Same protocol otherwise: 10 draws per bank shared across decoders and seeds, the same
scoring as channel_loss_structured.py (zeroed and imputed modes; prediction from
WARMUP_BINS before the first test bin), the same effect, SE and 2 SE screen
(channel_loss_structured.bank_effects) and the same verdict rule
(count_supporting_decoders), applied descriptively. Day 0, bin-end labels; models from the
cache (nothing trained). Structured-loss R² is recomputed here and checked against the
committed draws (results/channel_loss_structured_draws.csv).

Output: results/h2_disjoint_control_post_hoc.csv (every row marked post_hoc); nothing goes
to results.csv.

Usage:  python checks/h2_disjoint_control_post_hoc.py
"""
import csv
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "experiments"))
sys.path.insert(0, str(REPO))
import baselines_figures
import channel_loss_random as channel_loss
import channel_loss_structured as structured
from common import metrics, split_trials
from data import get_session, list_sessions
from decoders import KalmanDecoder, WienerDecoder, active_units, causal_gaussian_smooth

DISJOINT_DRAW_SEED = 4322      # the pre-registered same-array draws used 4321
OUT_CSV = REPO / "results" / "h2_disjoint_control_post_hoc.csv"

session = get_session(list_sessions().path[0])
velocity = session["velocity"]
train, val, test = split_trials(session["trial_ids"])
keep = active_units(session["spikes"], train, session["bin_size"], channel_loss.MIN_RATE_HZ)
features = causal_gaussian_smooth(session["spikes"][:, keep], channel_loss.SMOOTH_SD_BINS)
unit_array = np.asarray(session["unit_array"])[keep]
conditions = structured.conditions(unit_array, np.asarray(session["unit_bank"])[keep])

# Disjoint pools and draws: same array, bank excluded.
rng = np.random.default_rng(DISJOINT_DRAW_SEED)
disjoint_draws = {}
print("POST HOC (no verdict is adopted). Disjoint same-array pools:")
for name, units in conditions.items():
    if not name.startswith("bank"):
        continue
    same_array = np.flatnonzero(unit_array == unit_array[units[0]])
    pool = np.setdiff1d(same_array, units)
    print(f"  {name}: bank {len(units)} units, array {len(same_array)}, disjoint pool {len(pool)}")
    draws = []
    for _ in range(structured.N_DRAWS):
        draws.append(rng.choice(pool, size=len(units), replace=False))
    disjoint_draws[name] = draws

# Scoring exactly as channel_loss_structured.run.
start = max(0, np.flatnonzero(test)[0] - channel_loss.WARMUP_BINS)
features_scored, velocity_scored, test_scored = features[start:], velocity[start:], test[start:]
training_mean = features[train].mean(0)


def score(model, units, mode):
    lossy = features_scored.copy()
    if mode == "zeroed":
        lossy[:, units] = 0.0
    else:
        lossy[:, units] = training_mean[units]
    return metrics(velocity_scored[test_scored], model.predict(lossy, rows=test_scored))["r2"]


def fitted_models():
    """[(decoder, seed, model)]: Wiener and Kalman refit; deep models from the cache only."""
    models = [("Wiener", 0, WienerDecoder(**channel_loss.CONFIG["Wiener"]).fit(features, velocity, train)),
              ("Kalman", 0, KalmanDecoder(**channel_loss.CONFIG["Kalman"]).fit(
                  features, velocity, train, position=session["position"], bin_size=session["bin_size"]))]
    for label in ["GRU", "GRU+dropout", "Transformer", "Transformer+dropout"]:
        for seed in structured.REPORTED_SEEDS:
            models.append((label, seed, baselines_figures.cached_deep_model(
                label, seed, features, velocity, train, val, session, keep)))
    return models


# Committed structured R² (bin-end run) for the reproduction check.
committed = {}
with open(REPO / "results" / "channel_loss_structured_draws.csv") as f:
    for row in csv.DictReader(f):
        if row["kind"] == "structured":
            committed[(row["decoder"], int(row["seed"]), row["mode"], row["condition"])] = float(row["r2"])

rows = []
max_reproduction_gap = 0.0
for decoder, seed, model in fitted_models():
    for mode in structured.MODES:
        for name in disjoint_draws:
            structured_r2 = score(model, conditions[name], mode)
            max_reproduction_gap = max(max_reproduction_gap, abs(structured_r2 - committed[(decoder, seed, mode, name)]))
            rows.append({"decoder": decoder, "seed": seed, "mode": mode, "condition": name,
                         "kind": "structured", "draw": 0, "r2": structured_r2})
            for draw_index, units in enumerate(disjoint_draws[name]):
                rows.append({"decoder": decoder, "seed": seed, "mode": mode, "condition": name,
                             "kind": "disjoint", "draw": draw_index, "r2": score(model, units, mode)})
    print(f"  {decoder} seed {seed} done")
print(f"structured R² reproduces the committed draws: max |diff| {max_reproduction_gap:.2e}")

all_effects = []
for mode in structured.MODES:
    effects = structured.bank_effects(rows, mode, "disjoint")
    structured.print_bank_effects(effects, mode, "POST HOC disjoint same-array control (array minus bank)")
    if mode == structured.H2_MODE:
        n_supporting, n_decoders = structured.count_supporting_decoders(effects)
        print(f"  POST HOC, descriptive: {n_supporting}/{n_decoders} decoders with at least "
              f"{structured.MIN_POSITIVE_BANKS} positive banks (the H2 rule would need {structured.MIN_SUPPORTING_DECODERS}); "
              f"the pre-registered verdict stands on the primary control")
    for effect in effects:
        all_effects.append(dict(effect, post_hoc=True))

with open(OUT_CSV, "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=list(all_effects[0]))
    writer.writeheader()
    writer.writerows(all_effects)
print(f"saved {OUT_CSV}")
