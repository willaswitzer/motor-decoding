"""Wait for FALCON M2 arm minival submissions, keep them private, and check remote = native (spec falcon-m2-v4).

Run with the EvalAI CLI's Python (scratch/evalai-cli/venv/bin/python), from the repo root:
    python falcon/poll_minival.py --out results/falcon_m2_minival_arms.json ARM:SUBMISSION_ID:PUSH_LOG ...

For each submission: wait (up to --limit-s) until it finishes or fails; set it private if it reads public; read the
remote Held In R2 and compare it with the native local score (results/falcon_m2_minival.json for a-c, seed 1 all channels,
results/falcon_m2_arm_d.json for d) to 3 decimals; record the pushed digest from its push log. Writes one record
per arm into --out (keeping other arms) and exits 1 unless every given arm passes. Counts what it checked.
"""
import argparse
import json
import re
import sys
import time
from pathlib import Path

import requests
from evalai.utils.common import get_request_header
from evalai.utils.requests import get_host_url
from evalai.utils.submissions import submission_details_request

CHALLENGE = 2319
MINIVAL_PHASE = 4598
DONE = ["finished", "failed", "cancelled"]


def status(sid):
    return submission_details_request(sid).json()


def native_score(arm):
    if arm == "d":
        return json.loads(Path("results/falcon_m2_arm_d.json").read_text())["minival"]["held_in_r2_mean"]
    found = []
    for run in json.loads(Path("results/falcon_m2_minival.json").read_text())["runs"]:
        if run["arm"] == arm and run["variant"] == "all" and run["seed"] == 1:   # the exported model
            found.append(run["held_in_r2_mean"])
    if len(found) != 1:
        raise SystemExit(f"arm {arm}: {len(found)} native rows, expected 1")
    return found[0]


def pushed_digest(log):
    found = re.findall(r"digest: (sha256:[0-9a-f]{64})", Path(log).read_text())
    if len(found) == 0:
        raise SystemExit(f"{log}: no pushed digest")
    return found[-1]


def make_private(sid):
    if status(sid).get("is_public"):
        url = f"{get_host_url()}/api/jobs/challenge/{CHALLENGE}/challenge_phase/{MINIVAL_PHASE}/submission/{sid}"
        requests.patch(url, headers=get_request_header(), json={"is_public": False}, timeout=60)
    return status(sid).get("is_public")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit-s", type=int, default=7200)
    ap.add_argument("items", nargs="+")
    a = ap.parse_args()
    jobs = []
    for item in a.items:
        arm, sid, log = item.split(":", 2)
        jobs.append((arm, int(sid), log))
    print(f"checking {len(jobs)} submissions", flush=True)
    for arm, sid, log in jobs:
        print(f"arm {arm}: submission {sid}, private now: {make_private(sid) is False}", flush=True)

    t_end = time.time() + a.limit_s
    while time.time() < t_end:
        n_done = 0
        for arm, sid, log in jobs:
            if status(sid).get("status") in DONE:
                n_done = n_done + 1
        print(f"{time.strftime('%H:%M:%S')} done {n_done} of {len(jobs)}", flush=True)
        if n_done == len(jobs):
            break
        time.sleep(60)

    out = Path(a.out)
    records = {}
    if out.exists():
        records = json.loads(out.read_text())
    n_pass = 0
    for arm, sid, log in jobs:
        d = status(sid)
        rec = {"submission": sid, "status": d.get("status"), "pushed_digest": pushed_digest(log),
               "native_held_in_r2": native_score(arm), "is_public": make_private(sid)}
        rec["remote_held_in_r2"] = None
        if d.get("status") == "finished" and d.get("submission_result_file"):
            result = json.loads(requests.get(d["submission_result_file"], timeout=60).text)
            rec["remote"] = result["minival_split_m2"]
            rec["remote_held_in_r2"] = rec["remote"]["Held In R2 Mean"]
        if d.get("status") == "failed" and d.get("stderr_file"):
            rec["stderr_tail"] = requests.get(d["stderr_file"], timeout=60).text[-800:]
        rec["equal_3dp"] = False
        if rec["remote_held_in_r2"] is not None:
            rec["equal_3dp"] = round(rec["remote_held_in_r2"], 3) == round(rec["native_held_in_r2"], 3)
            rec["difference"] = rec["remote_held_in_r2"] - rec["native_held_in_r2"]
        rec["passed"] = rec["equal_3dp"] and rec["is_public"] is False
        if rec["passed"]:
            n_pass = n_pass + 1
        records[arm] = rec
        print(json.dumps({"arm": arm, **rec}, indent=1), flush=True)
    out.write_text(json.dumps(records, indent=1, sort_keys=True) + "\n")
    print(f"passed {n_pass} of {len(jobs)}", flush=True)
    if n_pass != len(jobs) or len(jobs) == 0:
        sys.exit(1)


if __name__ == "__main__":
    main()
