"""Gates for checks/decision_log_format.py: the real log passes, and each rule fails when
broken (decision log 2026-11-08, "Decision-log format: field length enforced; long
definitions go in frozen spec files").

Usage:  python -m pytest tests/test_decision_log_format.py -v -s
"""
import hashlib
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "checks"))
import decision_log_format as lint

ENFORCE = (f"## 2026-11-08 — {lint.ENFORCEMENT_TITLE}\n- **Decision:** On.\n- **Alternatives:** None.\n"
           "- **Rationale:** Short.\n- **Reference:** None.\n- **Revisit if:** Never.\n")


def entry(title, decision="One sentence.", date="2026-11-08", fields=None):
    if fields is None:
        fields = [("Decision", decision), ("Alternatives", "None."), ("Rationale", "Short."),
                  ("Reference", "None."), ("Revisit if", "Never.")]
    lines = [f"## {date} — {title}"]
    for name, value in fields:
        lines.append(f"- **{name}:** {value}")
    return "\n".join(lines) + "\n"


def run(tmp_path, text):
    path = tmp_path / "log.md"
    path.write_text("# Log\n\n" + text)
    return lint.check(path)


def test_the_real_decision_log_passes():
    failures, warnings = lint.check(REPO / "docs" / "decision-log.md")
    print(f"\nreal log: {len(failures)} failures, {len(warnings)} historical over-length fields reported")
    assert failures == []


def test_long_field_is_reported_before_enforcement_and_fails_after(tmp_path):
    long_decision = "One. Two. Three. Four."
    failures, warnings = run(tmp_path, entry("Old", long_decision) + "\n" + ENFORCE + "\n" + entry("New", long_decision))
    assert len(warnings) == 1 and "Old" in warnings[0]
    assert len(failures) == 1 and "New" in failures[0]


def test_decimals_and_abbreviations_do_not_split_sentences():
    assert lint.count_sentences("R² 0.515 vs. 0.429, e.g. Kalman. Second sentence. Third, et al. here.") == 3


def test_missing_or_misordered_field_fails(tmp_path):
    fields = [("Decision", "x."), ("Rationale", "y."), ("Alternatives", "z."), ("Reference", "r."), ("Revisit if", "v.")]
    failures, _ = run(tmp_path, entry("Bad order", fields=fields))
    assert len(failures) == 1 and "expected" in failures[0]


def test_spec_citation_hash_mismatch_and_unversioned_fail(tmp_path, monkeypatch):
    monkeypatch.setattr(lint, "REPO", tmp_path)
    (tmp_path / "docs" / "specs").mkdir(parents=True)
    spec = tmp_path / "docs" / "specs" / "rule-v1.md"
    spec.write_text("rule text\n")
    digest = hashlib.sha256(spec.read_bytes()).hexdigest()[:12]
    good = entry("Cites", f"See `docs/specs/rule-v1.md` (sha256 {digest}).")
    failures, _ = run(tmp_path, good)
    assert failures == []
    spec.write_text("rule text, edited\n")
    failures, _ = run(tmp_path, good)
    assert len(failures) == 1 and "changed since cited" in failures[0]
    (tmp_path / "docs" / "specs" / "rule.md").write_text("x\n")
    failures, _ = run(tmp_path, entry("Unversioned", "See `docs/specs/rule.md` (sha256 deadbeef).") )
    assert any("not versioned" in f for f in failures)
