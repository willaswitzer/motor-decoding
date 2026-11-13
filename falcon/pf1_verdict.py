"""P-F1's verdict from the FALCON M2 test results (spec falcon-m2-v1, frozen rule; arm (d) descriptive, v3).

    python falcon/pf1_verdict.py   (reads results/falcon_m2_test.json; writes results/falcon_m2_pf1.json and
                                    results/falcon_m2_submissions.csv)

Rule (v1, Willa 2026-11-12), on the leaderboard's held-out R2 mean: steps b - a and c - b.
  supported: both steps >= 0.01;
  "same order, below the meaningful gap": both > 0 and at least one < 0.01;
  not supported: either step <= 0.
Arm (d) is reported beside the arms, never in the verdict. The submissions CSV has one row per submission, all
reported, in order: the minival attempts (from the decision log and results/falcon_m2_minival_arms.json) and the
test submissions.
"""
import csv
import json
import sys
from pathlib import Path

GAP = 0.01
PF1_ARMS = ["a", "b", "c"]

# minival attempts before v4 (decision log 2026-11-12 and 2026-11-13); none produced an arm score
EARLY_MINIVAL = [
    {"submission": 589635, "arm": "sample", "status": "failed", "note": "numpy 2 pickle (spec v1 image)"},
    {"submission": 589688, "arm": "sample", "status": "finished", "held_in_r2_mean": 0.09218829246305733,
     "held_in_r2_std": 0.0355233572995262, "normalized_latency": 0.1055987958974112, "note": "step 1 passed"},
    {"submission": 589690, "arm": "a", "status": "failed", "note": "auto phase chose test (withdrawn design)"},
    {"submission": 589691, "arm": "b", "status": "failed", "note": "auto phase chose test (withdrawn design)"},
    {"submission": 589692, "arm": "c", "status": "failed", "note": "auto phase chose test (withdrawn design)"},
    {"submission": 589699, "arm": "d", "status": "failed", "note": "auto phase chose test (withdrawn design)"},
]


# test submissions besides the counted one per arm (decision log 2026-11-13)
FAILED_TEST = [
    {"submission": 589774, "arm": "c", "status": "failed, later rescored by EvalAI",
     "digest": "sha256:6af78681884f978eb99b42ccf6d76aa3660093cee7ad84c1707b60f9323510ab",
     "held_in_r2_mean": 0.507540265885908, "held_in_r2_std": 0.03864617928701997,
     "held_out_r2_mean": 0.32426431380821086, "held_out_r2_std": 0.08125647171846621,
     "normalized_latency": 0.011601683961914147,
     "note": "marked failed with an empty result (22:50Z), re-run by EvalAI and scored (23:01Z) after the "
             "resubmission was decided; predictions identical to 589775 on 13 of 13 files; not the counted entry"},
]


def verdict(r2):
    """r2: {"a": held-out R2 mean, "b": ..., "c": ...}. Returns (verdict string, step b-a, step c-b)."""
    step_ba = r2["b"] - r2["a"]
    step_cb = r2["c"] - r2["b"]
    if step_ba <= 0 or step_cb <= 0:
        return "not supported", step_ba, step_cb
    if step_ba >= GAP and step_cb >= GAP:
        return "supported", step_ba, step_cb
    return "same order, below the meaningful gap", step_ba, step_cb


def split_metrics(result):
    """The one metrics dict in an EvalAI result ({"test_split_m2": {...}} or a list of such dicts)."""
    if isinstance(result, list):
        if len(result) != 1:
            raise ValueError(f"result list has {len(result)} entries, expected 1")
        result = result[0]
    if len(result) != 1:
        raise ValueError(f"result has {len(result)} splits, expected 1: {sorted(result)}")
    for key in result:
        return key, result[key]


def metrics_row(rec):
    """One arm's test record -> its reported numbers (all None when it has no score)."""
    row = {"submission": rec["submission"], "status": rec["status"], "split": None, "held_out_r2_mean": None,
           "held_out_r2_std": None, "held_in_r2_mean": None, "held_in_r2_std": None, "normalized_latency": None,
           "all_metrics": None}
    if rec["result"] is None:
        return row
    split, m = split_metrics(rec["result"])
    row["split"] = split
    row["held_out_r2_mean"] = m["Held Out R2 Mean"]
    row["held_out_r2_std"] = m["Held Out R2 Std."]
    row["held_in_r2_mean"] = m.get("Held In R2 Mean")
    row["held_in_r2_std"] = m.get("Held In R2 Std.")
    row["normalized_latency"] = m.get("Normalized Latency")
    row["all_metrics"] = m
    return row


def pf1(arms):
    """The verdict, or "not evaluable" when a P-F1 arm has no score (Willa, 2026-11-13: after (c)'s one allowed
    resubmission, no further attempts)."""
    missing = []
    for arm in PF1_ARMS:
        if arms[arm]["held_out_r2_mean"] is None:
            missing.append(arm)
    if missing:
        return f"not evaluable (no test score for arm {', '.join(missing)})", None, None
    r2 = {}
    for arm in PF1_ARMS:
        r2[arm] = arms[arm]["held_out_r2_mean"]
    return verdict(r2)


def main():
    tests = json.loads(Path("results/falcon_m2_test.json").read_text())
    arms = {}
    for arm in ["a", "b", "c", "d"]:
        if arm not in tests:
            raise SystemExit(f"arm {arm}: no test submission recorded")
        arms[arm] = metrics_row(tests[arm])
    v, step_ba, step_cb = pf1(arms)
    out = {"rule": "v1: supported if b-a >= 0.01 and c-b >= 0.01; same order below the gap if both > 0; "
                   "not supported if either <= 0", "verdict": v, "step_b_minus_a": step_ba,
           "step_c_minus_b": step_cb, "arms": arms, "arm_d_descriptive": True,
           "failed_test_attempts": FAILED_TEST,
           "rule13": "without duplicates: not scored on test (one submission per arm); held-in CV and minival lines given"}
    Path("results/falcon_m2_pf1.json").write_text(json.dumps(out, indent=1, sort_keys=True) + "\n")

    rows = []
    for e in EARLY_MINIVAL:
        rows.append({"phase": "minival", **e})
    minival = json.loads(Path("results/falcon_m2_minival_arms.json").read_text())
    for arm in ["a", "b", "c", "d"]:
        x = minival[arm]
        rows.append({"phase": "minival", "submission": x["submission"], "arm": arm, "status": x["status"],
                     "held_in_r2_mean": x["remote"]["Held In R2 Mean"], "held_in_r2_std": x["remote"]["Held In R2 Std."],
                     "normalized_latency": x["remote"]["Normalized Latency"], "digest": x["pushed_digest"],
                     "note": "v4 minival tag; remote = native to 3 dp"})
    for e in FAILED_TEST:
        rows.append({"phase": "test", **e})
    for arm in ["a", "b", "c", "d"]:
        x = arms[arm]
        note = "P-F1 arm"
        if arm == "c":
            note = "P-F1 arm; the one allowed resubmission after 589774 failed before a score"
        if arm == "d":
            note = "stretch arm, descriptive (v3)"
        rows.append({"phase": "test", "submission": x["submission"], "arm": arm, "status": x["status"],
                     "held_in_r2_mean": x["held_in_r2_mean"], "held_in_r2_std": x["held_in_r2_std"],
                     "held_out_r2_mean": x["held_out_r2_mean"], "held_out_r2_std": x["held_out_r2_std"],
                     "normalized_latency": x["normalized_latency"], "digest": tests[arm]["pushed_digest"],
                     "note": note})
    fields = ["phase", "submission", "arm", "status", "held_in_r2_mean", "held_in_r2_std", "held_out_r2_mean",
              "held_out_r2_std", "normalized_latency", "digest", "note"]
    with open("results/falcon_m2_submissions.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for row in rows:
            w.writerow(row)
    print(f"P-F1: {v} (b - a {step_ba}, c - b {step_cb}); {len(rows)} submission rows written")
    if len(rows) != 15:
        print(f"expected 15 submission rows, wrote {len(rows)}")
        sys.exit(1)


if __name__ == "__main__":
    main()
