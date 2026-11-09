"""The claims ledger is generated and current: built from the latest frozen claims spec
(matching its SHA-256), and identical to what checks/build_claims_ledger.py produces now.

Usage:  python -m pytest tests/test_claims_ledger.py -v
"""
import re
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "checks"))
import build_claims_ledger as builder


def test_ledger_is_built_from_the_latest_claims_spec():
    text = builder.OUT.read_text()
    m = re.search(r"from `docs/specs/(phase1-claims-wording-v(\d+)\.md)` \(sha256 ([0-9a-f]{12})\)", text)
    assert m, "ledger header does not name its claims spec"
    versions = builder.claims_versions()
    latest_n = max(versions)
    assert int(m.group(2)) == latest_n, f"ledger built from v{m.group(2)}, latest claims spec is v{latest_n}"
    assert m.group(3) == builder.sha(versions[latest_n]), "claims spec changed since the ledger was built"


def test_ledger_matches_the_generator():
    assert builder.OUT.read_text() == builder.build(), "ledger out of date or hand-edited: rerun checks/build_claims_ledger.py"
