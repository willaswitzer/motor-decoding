"""D-TC known answer (spec docs/specs/dtc-h1-threshold-crossings-v1.md, frozen b725c9fdda47): D's H1 rule
functions, imported unchanged from experiments/channel_loss_random.py, must reproduce D's committed H1 rows.

Input: D's committed per-draw rows (results/channel_loss_random_draws.csv, f919cce). The comparisons are
recomputed exactly as channel_loss_random.summarize builds them (compare_clean_accuracy, then
compare_with_reference for each mode x measure) and checked field by field against D's committed
results/channel_loss_random_h1.csv. Expects 18 of 18 rows identical; any mismatch exits 1 (D-TC stops).

    python checks/dtc_known_answer.py      -> checks/dtc_known_answer.json
"""
import csv
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "experiments"))
sys.path.insert(0, str(REPO))
import channel_loss_random as h1                                   # noqa: E402

DRAWS = REPO / "results" / "channel_loss_random_draws.csv"
COMMITTED = REPO / "results" / "channel_loss_random_h1.csv"
OUT = REPO / "checks" / "dtc_known_answer.json"
EXPECTED_ROWS = 18
FIELDS = ["mode", "measure", "decoder", "n_seeds", "n_draws", "difference", "se", "threshold"]


def main():
    with open(DRAWS) as f:
        rows = list(csv.DictReader(f))
    recomputed = h1.compare_clean_accuracy(rows)
    for mode in h1.MODES:
        for measure in ["kept", "drop"]:
            recomputed += h1.compare_with_reference(rows, mode, measure)
    with open(COMMITTED) as f:
        committed = list(csv.DictReader(f))
    n_same = 0
    mismatches = []
    for k in range(max(len(recomputed), len(committed))):
        a = recomputed[k] if k < len(recomputed) else None
        b = committed[k] if k < len(committed) else None
        same = a is not None and b is not None and all(str(a[field]) == b[field] for field in FIELDS)
        if same:
            n_same += 1
        else:
            mismatches.append({"row": k, "recomputed": a, "committed": b})
    ok = len(committed) == EXPECTED_ROWS and len(recomputed) == EXPECTED_ROWS and n_same == EXPECTED_ROWS
    res = {"check": "D-TC known answer: D's H1 rule functions reproduce D's committed H1 rows",
           "draws_rows": len(rows), "expected_rows": EXPECTED_ROWS, "committed_rows": len(committed),
           "recomputed_rows": len(recomputed), "identical": n_same, "pass": ok, "mismatches": mismatches}
    OUT.write_text(json.dumps(res, indent=1) + "\n")
    print(f"checked {len(committed)} committed H1 rows: {n_same} identical (expected {EXPECTED_ROWS}); pass {ok}")
    if not ok:
        sys.exit(1)


if __name__ == "__main__":
    main()
