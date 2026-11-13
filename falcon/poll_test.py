"""Wait for FALCON M2 test-phase submissions, keep them private, and record them (spec falcon-m2-v1 to v4).

Run with the EvalAI CLI's Python (scratch/evalai-cli/venv/bin/python), from the repo root:
    python falcon/poll_test.py --out results/falcon_m2_test.json ARM:SUBMISSION_ID:PUSH_LOG ...

For each submission: set it private if it reads public; wait (up to --limit-s) until it finishes or fails; record the
raw result, the pushed digest (from its push log) and whether it equals the test tag's ID recorded in
results/falcon_m2_phase_tags.json, and its visibility. Writes one record per arm into --out (keeping other arms).
It reads no verdict: falcon/pf1_verdict.py does. Exits 1 unless every given submission finished, is private and
pushed the recorded digest. Counts what it checked.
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
TEST_PHASE = 4599
DONE = ["finished", "failed", "cancelled"]


def status(sid):
    return submission_details_request(sid).json()


def pushed_digest(log):
    found = re.findall(r"digest: (sha256:[0-9a-f]{64})", Path(log).read_text())
    if len(found) == 0:
        raise SystemExit(f"{log}: no pushed digest")
    return found[-1]


def make_private(sid):
    if status(sid).get("is_public"):
        url = f"{get_host_url()}/api/jobs/challenge/{CHALLENGE}/challenge_phase/{TEST_PHASE}/submission/{sid}"
        requests.patch(url, headers=get_request_header(), json={"is_public": False}, timeout=60)
    return status(sid).get("is_public")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit-s", type=int, default=21600)
    ap.add_argument("items", nargs="+")
    a = ap.parse_args()
    tags = json.loads(Path("results/falcon_m2_phase_tags.json").read_text())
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
        time.sleep(120)

    out = Path(a.out)
    records = {}
    if out.exists():
        records = json.loads(out.read_text())
    n_ok = 0
    for arm, sid, log in jobs:
        d = status(sid)
        rec = {"submission": sid, "phase": TEST_PHASE, "status": d.get("status"),
               "submitted_at": d.get("submitted_at"), "pushed_digest": pushed_digest(log),
               "recorded_test_id": tags[arm]["test_id"], "is_public": make_private(sid), "result": None}
        rec["digest_matches"] = rec["pushed_digest"] == rec["recorded_test_id"]
        if d.get("status") == "finished" and d.get("submission_result_file"):
            rec["result"] = json.loads(requests.get(d["submission_result_file"], timeout=60).text)
        if d.get("status") == "failed" and d.get("stderr_file"):
            rec["stderr_tail"] = requests.get(d["stderr_file"], timeout=60).text[-800:]
        if rec["result"] is not None and rec["is_public"] is False and rec["digest_matches"]:
            n_ok = n_ok + 1
        records[arm] = rec
        print(f"arm {arm}: submission {sid} {rec['status']}, private {rec['is_public'] is False}, "
              f"digest matches {rec['digest_matches']}", flush=True)
    out.write_text(json.dumps(records, indent=1, sort_keys=True) + "\n")
    print(f"recorded {n_ok} of {len(jobs)} complete", flush=True)
    if n_ok != len(jobs) or len(jobs) == 0:
        sys.exit(1)


if __name__ == "__main__":
    main()
