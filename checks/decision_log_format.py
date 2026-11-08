"""Format lint for docs/decision-log.md (research-standards §4; decision log 2026-11-08,
"Decision-log format: field length enforced; long definitions go in frozen spec files").

Checks every entry:
  - a heading "## YYYY-MM-DD — <title>";
  - the five fields in order: Decision, Alternatives, Rationale, Reference, Revisit if
    (dated note lines such as "Note (...)" or "Reference note (...)" may follow);
  - every cited spec file: a citation is `docs/specs/<name>-vN.md` (sha256 <hex>), the file
    must exist, be versioned (-vN.md), and its current SHA-256 must start with the recorded
    hex (spec files are frozen once cited; a change is a new -vN+1 file plus a new entry).
And, for entries AFTER the enforcement entry (ENFORCEMENT_TITLE), at most MAX_SENTENCES
sentences per field. Earlier entries over the limit are reported, not failed: they are the
historical deviation recorded in the enforcement entry.

Usage:  python checks/decision_log_format.py [path]     # exit 1 on any failure
"""
import hashlib
import re
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
FIELDS = ["Decision", "Alternatives", "Rationale", "Reference", "Revisit if"]
MAX_SENTENCES = 3
ENFORCEMENT_TITLE = "Decision-log format: field length enforced; long definitions go in frozen spec files"
HEADING = re.compile(r"^## (\d{4}-\d{2}-\d{2}) — (.+)$")
FIELD_LINE = re.compile(r"^- \*\*([^*]+?):\*\* ?(.*)$")
SPEC_CITATION = re.compile(r"`(docs/specs/[^`]+)` \(sha256 ([0-9a-f]{8,64})\)")
# Abbreviations whose period does not end a sentence.
ABBREVIATIONS = ["e.g.", "i.e.", "vs.", "et al.", "approx.", "cf.", "Fig.", "Eq.", "No."]


def count_sentences(text):
    """Sentences in a field: split after '.', '!' or '?' followed by a space and an
    uppercase letter, a digit, a backtick or an opening bracket; decimals and common
    abbreviations do not split."""
    cleaned = text
    for abbreviation in ABBREVIATIONS:
        cleaned = cleaned.replace(abbreviation, abbreviation.replace(".", ""))
    parts = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9`(\[\"*~])", cleaned.strip())
    count = 0
    for part in parts:
        if part.strip():
            count += 1
    return count


def parse_entries(text):
    """[(heading line number, date, title, [(field name, field text)])] in file order."""
    entries = []
    current = None
    for number, line in enumerate(text.splitlines(), start=1):
        heading = HEADING.match(line)
        if heading:
            current = (number, heading.group(1), heading.group(2), [])
            entries.append(current)
            continue
        if line.startswith("## "):
            entries.append((number, None, line[3:], []))
            current = entries[-1]
            continue
        field = FIELD_LINE.match(line)
        if field and current is not None:
            current[3].append((field.group(1), field.group(2)))
    return entries


def check(path):
    """(failures, warnings): lists of strings."""
    text = Path(path).read_text()
    failures = []
    warnings = []
    enforced = False
    for number, date, title, fields in parse_entries(text):
        where = f"line {number} ({title[:70]})"
        if date is None:
            failures.append(f"{where}: heading is not '## YYYY-MM-DD — title'")
            continue
        names = []
        for name, _ in fields:
            names.append(name)
        main = []
        for name in names:
            if name in FIELDS:
                main.append(name)
        if main != FIELDS:
            failures.append(f"{where}: fields {main}, expected {FIELDS} in order")
        for name, value in fields:
            for spec_path, recorded in SPEC_CITATION.findall(value):
                spec_file = REPO / spec_path
                if not re.search(r"-v\d+\.md$", spec_path):
                    failures.append(f"{where}: cited spec {spec_path} is not versioned (-vN.md)")
                if not spec_file.exists():
                    failures.append(f"{where}: cited spec {spec_path} does not exist")
                    continue
                actual = hashlib.sha256(spec_file.read_bytes()).hexdigest()
                if not actual.startswith(recorded):
                    failures.append(f"{where}: spec {spec_path} changed since cited "
                                    f"(recorded {recorded}, now {actual[:len(recorded)]})")
            if name in FIELDS:
                sentences = count_sentences(value)
                if sentences > MAX_SENTENCES:
                    message = f"{where}: {name} has {sentences} sentences (max {MAX_SENTENCES})"
                    if enforced:
                        failures.append(message)
                    else:
                        warnings.append(message)
        if title == ENFORCEMENT_TITLE:
            enforced = True
    return failures, warnings


if __name__ == "__main__":
    log_path = REPO / "docs" / "decision-log.md"
    if len(sys.argv) > 1:
        log_path = Path(sys.argv[1])
    failures, warnings = check(log_path)
    print(f"historical entries over the sentence limit (reported, not failed): {len(warnings)}")
    for message in failures:
        print(f"FAIL {message}")
    print(f"failures: {len(failures)}")
    sys.exit(1 if failures else 0)
