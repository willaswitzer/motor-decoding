"""E-C deviation 1 evidence: rebuild E's outputs and diff them cell by cell against the committed files.

The E-C spec (frozen d57bc6e08057, run order step 3) required `experiments/drift.py --summary-only ad81f9a`
to rebuild E's committed outputs byte for byte before scoring. On 2026-12-09 it did not: drift_summary.csv
differed in 51 least-squares cells. This check regenerates the rebuild, records every differing cell, and
restores the committed bytes of both results files, so the tree is unchanged apart from this check's outputs.

Expected counts, stated before this run (from the 2026-12-09 rebuild): drift_summary.csv 160 data rows (161 lines with the header),
51 differing cells; drift_sessions.csv byte-identical. Any other count fails.

Writes checks/e_rebuild_diff.csv (one row per differing cell) and checks/e_rebuild_diff.json (summary).
"""
import csv
import hashlib
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SUMMARY = "results/drift_summary.csv"
SESSIONS = "results/drift_sessions.csv"
COMMIT = "ad81f9a"
EXPECTED_ROWS = 160  # data rows; the file has 161 lines with the header (the 2026-12-09 count of 161 included it)
EXPECTED_CELLS = 51
OUT_CSV = ROOT / "checks" / "e_rebuild_diff.csv"
OUT_JSON = ROOT / "checks" / "e_rebuild_diff.json"


def git(*args):
    return subprocess.run(["git", *args], cwd=ROOT, check=True, capture_output=True).stdout


def sha(data):
    return hashlib.sha256(data).hexdigest()


def parse(data):
    return list(csv.reader(data.decode("utf-8").splitlines()))


def main():
    status = git("status", "--porcelain").decode()
    if status.strip():
        sys.exit(f"tree not clean:\n{status}")
    head = git("rev-parse", "--short", "HEAD").decode().strip()
    committed = {}
    for path in [SUMMARY, SESSIONS]:
        committed[path] = git("show", f"HEAD:{path}")
    last_writer = git("log", "-1", "--format=%h", "--", SUMMARY).decode().strip()

    result = subprocess.run([sys.executable, "experiments/drift.py", "--summary-only", COMMIT], cwd=ROOT)
    rebuilt = {}
    for path in [SUMMARY, SESSIONS]:
        rebuilt[path] = (ROOT / path).read_bytes()
    # Restore the committed bytes before any assertion can stop the script.
    for path in [SUMMARY, SESSIONS]:
        (ROOT / path).write_bytes(committed[path])
    if result.returncode != 0:
        sys.exit(f"drift.py --summary-only exited {result.returncode}")

    sessions_identical = rebuilt[SESSIONS] == committed[SESSIONS]
    rows_a = parse(committed[SUMMARY])
    rows_b = parse(rebuilt[SUMMARY])
    if len(rows_a) != len(rows_b):
        sys.exit(f"row counts differ: committed {len(rows_a)}, rebuilt {len(rows_b)}")
    header = rows_a[0]
    n_rows = len(rows_a) - 1
    cells = []
    quantities = []
    max_rel = 0.0
    n_compared = 0
    for i in range(1, len(rows_a)):
        ra = rows_a[i]
        rb = rows_b[i]
        if len(ra) != len(rb):
            sys.exit(f"row {i}: column counts differ")
        for j in range(len(ra)):
            n_compared += 1
            if ra[j] == rb[j]:
                continue
            a = float(ra[j])
            b = float(rb[j])
            rel = abs(a - b) / abs(a)
            if rel > max_rel:
                max_rel = rel
            if ra[1] not in quantities:
                quantities.append(ra[1])
            cells.append({"row": i, "variant": ra[0], "quantity": ra[1], "decoder": ra[2], "column": header[j],
                          "committed": ra[j], "rebuilt": rb[j], "abs_diff": abs(a - b), "rel_diff": rel})

    verdict_rows_identical = True
    for i in range(1, len(rows_a)):
        name = rows_a[i][1]
        if name.startswith("H4") or name.startswith("H5"):
            if rows_a[i] != rows_b[i]:
                verdict_rows_identical = False

    with open(OUT_CSV, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["row", "variant", "quantity", "decoder", "column", "committed",
                                               "rebuilt", "abs_diff", "rel_diff"])
        writer.writeheader()
        writer.writerows(cells)
    summary = {
        "purpose": "E-C deviation 1: E's --summary-only rebuild vs the committed outputs, cell by cell",
        "head": head, "rebuild_from_scores_of": COMMIT, "summary_last_written_by": last_writer,
        "drift_summary_rows": n_rows, "cells_compared": n_compared, "cells_differing": len(cells),
        "quantities_differing": quantities, "max_relative_diff": max_rel,
        "all_H4_H5_rows_byte_identical": verdict_rows_identical,
        "drift_sessions_byte_identical": sessions_identical,
        "sha256": {"committed_summary": sha(committed[SUMMARY]), "rebuilt_summary": sha(rebuilt[SUMMARY]),
                   "committed_sessions": sha(committed[SESSIONS]), "rebuilt_sessions": sha(rebuilt[SESSIONS])},
        "expected": {"drift_summary_rows": EXPECTED_ROWS, "cells_differing": EXPECTED_CELLS},
    }
    OUT_JSON.write_text(json.dumps(summary, indent=2) + "\n")
    print(f"rows {n_rows}, cells compared {n_compared}, differing {len(cells)}, max rel {max_rel:.2e}, "
          f"H4/H5 rows identical {verdict_rows_identical}, sessions identical {sessions_identical}")

    if n_rows != EXPECTED_ROWS or n_compared == 0:
        sys.exit(f"expected {EXPECTED_ROWS} rows, got {n_rows}")
    if len(cells) != EXPECTED_CELLS:
        sys.exit(f"expected {EXPECTED_CELLS} differing cells, got {len(cells)}")
    if not sessions_identical:
        sys.exit("drift_sessions.csv is not byte-identical")
    if not verdict_rows_identical:
        sys.exit("an H4/H5 row differs")
    leftover = git("status", "--porcelain", "--", SUMMARY, SESSIONS).decode()
    if leftover.strip():
        sys.exit(f"results files not restored:\n{leftover}")
    print(f"saved {OUT_CSV.relative_to(ROOT)} and {OUT_JSON.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
