"""The claims ledger is generated and current: built from the latest frozen claims spec
(matching its SHA-256), and identical to what checks/build_claims_ledger.py produces now.

Usage:  python -m pytest tests/test_claims_ledger.py -v
"""
import re

import pytest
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


def test_every_claim_row_names_an_existing_spec_file():
    named = [v[1] for v in builder.STATUS.values() if v[1]]
    assert len(named) > 0
    for name in named:
        assert name.endswith(".md") and (builder.SPECS / name).is_file(), name


def test_claim_rows_are_pinned_not_newest_in_family(tmp_path, monkeypatch):
    """A newer version in a spec family (e.g. D-TC v2 for H1-W) leaves a claim pinned to v1 citing v1."""
    (tmp_path / "fam-v1.md").write_text("v1\n")
    (tmp_path / "fam-v2.md").write_text("v2\n")
    monkeypatch.setattr(builder, "SPECS", tmp_path)
    assert builder.claim_spec("fam-v1.md").name == "fam-v1.md"
    with pytest.raises(SystemExit):
        builder.claim_spec("fam-v3.md")


def test_dtc_v1_row_cites_v1():
    assert builder.STATUS["H1 on threshold crossings (Experiment D-TC; not testable)"][1] == "dtc-h1-threshold-crossings-v1.md"


def test_h1w_row_cites_dtc_v2():
    # H1-W has its own row, pinned to D-TC v2, while D-TC v1's row keeps citing v1 (Willa, 2026-12-10).
    key = "H1-W, H1 with a Wiener reference, on threshold crossings (Experiment D-TC v2; supported on Run1)"
    assert builder.STATUS[key][1] == "dtc-h1-threshold-crossings-v2.md"
    assert "dtc-h1-threshold-crossings-v2.md" not in builder.FROZEN_WITHOUT_CLAIM
