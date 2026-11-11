"""Readability batch B, step 5 (audit 2026-11-11 plan): compare a cache re-score of channel_loss_random
and channel_loss_structured, run with the batch-B code in a throwaway clone, against the committed outputs.

The clone ran both scripts with `--allow-dirty` (dirty only by a patch that makes a cache miss raise,
so nothing trained, and by its data symlink), with `models/` a farm of per-file symlinks to the real
cache. Compared:
  - byte identity (SHA-256) of results/channel_loss_random_draws.csv, channel_loss_random_h1.csv,
    channel_loss_structured_draws.csv and channel_loss_structured_h2.csv against this repo's HEAD;
  - the clone's newly appended results.csv rows for each experiment against the committed rows, on
    every column except timestamp and commit, with exact string equality, in order.
Figures are not compared (PNG metadata differs).

Usage:  python checks/batch_b_rescore.py <clone dir>     # writes checks/batch_b_rescore.json; exit 1 on any difference
"""
import csv
import hashlib
import io
import json
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
OUT = REPO / "checks" / "batch_b_rescore.json"
CSVS = ["results/channel_loss_random_draws.csv", "results/channel_loss_random_h1.csv",
        "results/channel_loss_structured_draws.csv", "results/channel_loss_structured_h2.csv"]
EXPERIMENTS = ["channel_loss_random", "channel_loss_structured"]
IGNORED = {"timestamp", "commit"}


def committed_bytes(rel):
    return subprocess.run(["git", "show", f"HEAD:{rel}"], cwd=REPO, capture_output=True, check=True).stdout


def rows_of(text, experiment):
    out = []
    for row in csv.DictReader(io.StringIO(text)):
        if row["experiment"] == experiment:
            kept = {}
            for key, value in row.items():
                if key not in IGNORED:
                    kept[key] = value
            out.append(kept)
    return out


def main(clone):
    result = {"clone_head": subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=clone, capture_output=True,
                                           text=True).stdout.strip(),
              "repo_head": subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=REPO, capture_output=True,
                                          text=True).stdout.strip(),
              "csv": {}, "results_rows": {}}
    ok = True
    for rel in CSVS:
        committed = hashlib.sha256(committed_bytes(rel)).hexdigest()
        rescored = hashlib.sha256((clone / rel).read_bytes()).hexdigest()
        same = committed == rescored
        ok = ok and same
        result["csv"][rel] = {"committed_sha256": committed[:16], "rescored_sha256": rescored[:16], "identical": same}
        print(f"{rel}: {'byte-identical' if same else 'DIFFERENT'}")
    committed_text = committed_bytes("results.csv").decode()
    clone_text = (clone / "results.csv").read_text()
    clone_commit_rows = list(csv.DictReader(io.StringIO(clone_text)))
    for experiment in EXPERIMENTS:
        committed = rows_of(committed_text, experiment)
        appended = []
        for row in clone_commit_rows:
            if row["experiment"] == experiment and row["commit"].endswith("-dirty"):
                kept = {}
                for key, value in row.items():
                    if key not in IGNORED:
                        kept[key] = value
                appended.append(kept)
        n_equal = 0
        for a, b in zip(committed, appended):
            if a == b:
                n_equal += 1
        same = len(committed) == len(appended) == n_equal
        ok = ok and same
        result["results_rows"][experiment] = {"committed": len(committed), "rescored": len(appended),
                                              "equal": n_equal, "identical": same}
        print(f"results.csv {experiment}: {n_equal} of {len(committed)} committed rows equal "
              f"({len(appended)} re-scored)")
    result["all_identical"] = ok
    OUT.write_text(json.dumps(result, indent=2) + "\n")
    print(f"all identical: {ok} -> {OUT.relative_to(REPO)}")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve())
