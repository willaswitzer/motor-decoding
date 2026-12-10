"""Trace every number in paper/main.tex and paper/abstract-arxiv.txt to a source document (claims-check helper).

    .venv/bin/python paper/trace_numbers.py --expected N

Extracts each numeric token from main.tex (comments stripped), drops its sign, and looks for the
same digits as a whole token in each source, in the order listed below; the first source that
contains it is recorded. Writes paper/trace_numbers.csv (line, token, source or UNTRACED).
A token is "traced" if it occurs in a source; whether it is used in the same sense there is the
manual part of the check (paper/claims-check.md). Fails if the number of tokens checked is 0
or differs from --expected.
"""
import argparse
import csv
import re
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
SIM = Path.home() / "closed-loop-sim"

SOURCES = [
    ("claims v26", REPO / "docs/specs/phase1-claims-wording-v26.md"),
    ("claims v25", REPO / "docs/specs/phase1-claims-wording-v25.md"),
    ("claims v24", REPO / "docs/specs/phase1-claims-wording-v24.md"),
    ("claims v23", REPO / "docs/specs/phase1-claims-wording-v23.md"),
    ("claims v22", REPO / "docs/specs/phase1-claims-wording-v22.md"),
    ("claims v21", REPO / "docs/specs/phase1-claims-wording-v21.md"),
    ("claims ledger", REPO / "docs/claims-ledger.md"),
    ("spec E v3", REPO / "docs/specs/experiment-e-drift-v3.md"),
    ("E report 2026-11-11c", REPO / "docs/overnight-report-2026-11-11c.md"),
    ("spec E-C v1", REPO / "docs/specs/experiment-e-c-v1.md"),
    ("spec FALCON v1", REPO / "docs/specs/falcon-m2-v1.md"),
    ("spec FALCON v3", REPO / "docs/specs/falcon-m2-v3.md"),
    ("results/falcon_m2_submissions.csv", REPO / "results/falcon_m2_submissions.csv"),
    ("results/falcon_m2_selection.json", REPO / "results/falcon_m2_selection.json"),
    ("spec J v1", SIM / "docs/specs/experiment-j-v1.md"),
    ("spec J-S v2", SIM / "docs/specs/experiment-js-v2.md"),
    ("deviations-j.md", SIM / "docs/deviations-j.md"),
    ("J figures.md", SIM / "results/figures/figures.md"),
    ("J decision log", SIM / "docs/decision-log.md"),
    ("motor-decoding decision log", REPO / "docs/decision-log.md"),
    ("J day-508 gate json", SIM / "checks/encoding_known_answer_day508.json"),
    ("J day-0 gate json", SIM / "checks/encoding_known_answer.json"),
    ("paper/refs.bib", REPO / "paper/refs.bib"),
]

NUMBER = re.compile(r"(?<![\w.])(\d+(?:\.\d+)?)(?![\w])")


def strip_comments(line):
    out = []
    i = 0
    while i < len(line):
        if line[i] == "%" and (i == 0 or line[i - 1] != "\\"):
            break
        out.append(line[i])
        i = i + 1
    return "".join(out)


def tokens_of_tex(path, is_tex=True):
    found = []
    number = 0
    for raw in path.read_text(encoding="utf-8").splitlines():
        number = number + 1
        line = raw
        if is_tex:
            line = strip_comments(raw)
        # drop LaTeX length/arguments that are layout, not content
        line = re.sub(r"\\(includegraphics|usepackage|documentclass|captionsetup|setcounter)(\[[^\]]*\])?\{[^}]*\}", " ", line)
        line = re.sub(r"\[width=[^\]]*\]", " ", line)
        line = re.sub(r"p\{[0-9.]+cm\}", " ", line)
        line = re.sub(r"\\(ref|label|cite|citep)\{[^}]*\}", " ", line)
        for match in NUMBER.finditer(line):
            found.append((number, match.group(1)))
    return found


def load_sources():
    texts = []
    for name, path in SOURCES:
        if not path.is_file():
            raise SystemExit(f"missing source: {path}")
        texts.append((name, path.read_text(encoding="utf-8")))
    return texts


def find(token, texts):
    pattern = re.compile(r"(?<![\d.])" + re.escape(token) + r"(?![\d])")
    for name, text in texts:
        if pattern.search(text):
            return name
    return "UNTRACED"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--expected", type=int, required=True)
    args = parser.parse_args()
    texts = load_sources()
    # the plain-text abstract has no LaTeX comments: '%' there is a percent sign
    files = [("main.tex", True), ("abstract-arxiv.txt", False)]
    rows = []
    untraced = 0
    for name, is_tex in files:
        for line, token in tokens_of_tex(REPO / "paper" / name, is_tex):
            source = find(token, texts)
            if source == "UNTRACED":
                untraced = untraced + 1
            rows.append((name, line, token, source))
    with open(REPO / "paper/trace_numbers.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["file", "line", "token", "source"])
        for row in rows:
            writer.writerow(row)
    print(f"checked {len(rows)} numeric tokens in main.tex and abstract-arxiv.txt against {len(texts)} sources; untraced {untraced}")
    if len(rows) == 0 or len(rows) != args.expected:
        print(f"FAIL: expected {args.expected} tokens, checked {len(rows)}")
        sys.exit(1)


if __name__ == "__main__":
    main()
