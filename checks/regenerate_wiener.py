"""Fresh-clone reproduction target: regenerate one Experiment A number from scratch, the
Wiener filter's clean test R² on day 0 (Experiment A settings, bin-end labels), and compare
it with the committed results.csv "baselines" row. Deterministic (ridge regression), so it
must match to the row's 4 decimals. Used by checks/fresh_clone_test.sh.

Usage:  python checks/regenerate_wiener.py     # prints a JSON line
"""
import csv
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "experiments"))
sys.path.insert(0, str(REPO))
import channel_loss_random as channel_loss
from common import metrics, split_trials
from data import get_session, list_sessions
from decoders import WienerDecoder, active_units, causal_gaussian_smooth

session = get_session(list_sessions().path[0])
train, val, test = split_trials(session["trial_ids"])
keep = active_units(session["spikes"], train, session["bin_size"], channel_loss.MIN_RATE_HZ)
features = causal_gaussian_smooth(session["spikes"][:, keep], channel_loss.SMOOTH_SD_BINS)
model = WienerDecoder(**channel_loss.CONFIG["Wiener"]).fit(features, session["velocity"], train)
r2 = metrics(session["velocity"][test], model.predict(features, rows=test))["r2"]
committed = [float(r["r2"]) for r in csv.DictReader(open(REPO / "results.csv"))
             if r["experiment"] == "baselines" and r["decoder"] == "Wiener" and r["condition"] == "clean"]
print(json.dumps({"wiener_clean_test_r2": r2, "committed": committed, "label_time": session["label_time"],
                  "match_4dp": len(committed) == 1 and round(r2, 4) == committed[0]}))
