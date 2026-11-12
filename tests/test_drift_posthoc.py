"""Experiment E post hoc checks (experiments/drift_posthoc.py; Willa, 2026-11-12). h5_recentering on synthetic
scores: it reproduces drift.summarize's frozen CCA and Procrustes recovery R (its own check_equal), a control
equal to an alignment arm gives the same R and a paired difference of exactly 0, and damaged inputs are
refused. Synthetic scores come from test_drift_summary_only.synthetic_variant."""
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "experiments"))
sys.path.insert(0, str(REPO / "tests"))
sys.path.insert(0, str(REPO))
import drift
import drift_posthoc
from test_drift_summary_only import synthetic_variant


def frozen_from(scores):
    """{(variant, quantity, decoder): (value, ci_low, ci_high)} from drift's own summary of these scores, with
    the full resample count, as results/drift_summary.csv holds them."""
    _, summary = drift.build_outputs([scores], quick=False)
    frozen = {}
    for row in summary:
        frozen[(row["variant"], row["quantity"], row["decoder"])] = (row["value"], row["ci_low"], row["ci_high"])
    return frozen


def late_arm(scores, condition):
    late = drift_posthoc.session_groups(scores["infos"])["late"]
    out = {}
    for session_name in late:
        out[session_name] = scores["stats"][("PC Wiener", condition)][session_name]
    return out


def rows_by_quantity(rows):
    out = {}
    for row in rows:
        out[row["quantity"]] = row
    return out


def test_h5_recentering_reproduces_the_frozen_arms_and_pairs_exactly():
    scores = synthetic_variant("all units", 0)
    frozen = frozen_from(scores)
    recentered = {drift_posthoc.RECENTERED: late_arm(scores, "aligned (CCA)"),
                  drift_posthoc.SPIKE_SILENT: late_arm(scores, "aligned (Procrustes)")}
    rows = []
    drift_posthoc.h5_recentering(scores, recentered, frozen, rows)
    found = rows_by_quantity(rows)
    assert len(rows) == 8
    control = found[f"H5 recovery R [{drift_posthoc.RECENTERED}, no alignment map] (post hoc)"]
    cca = frozen[("all units", "H5 recovery R [CCA]", "PC Wiener")]
    assert abs(control["value"] - cca[0]) < 1e-12
    assert abs(control["ci_low"] - cca[1]) < 1e-12 and abs(control["ci_high"] - cca[2]) < 1e-12
    pairs = [("CCA", drift_posthoc.RECENTERED), ("Procrustes", drift_posthoc.SPIKE_SILENT)]
    for arm, name in pairs:
        diff = found[f"H5 R({arm}) - R({name}), paired (post hoc)"]
        assert diff["value"] == 0.0
        assert diff["ci_low"] == 0.0 and diff["ci_high"] == 0.0


def test_h5_recentering_refuses_scores_that_do_not_reproduce_the_frozen_summary():
    scores = synthetic_variant("all units", 0)
    frozen = frozen_from(scores)
    late = drift_posthoc.session_groups(scores["infos"])["late"]
    # One late session's CCA scores replaced by its naive scores (a uniform rescaling would leave R² unchanged).
    naive = scores["stats"][("PC Wiener", "naive")][late[0]][0]
    scores["stats"][("PC Wiener", "aligned (CCA)")][late[0]][0] = naive.copy()
    recentered = {drift_posthoc.RECENTERED: late_arm(scores, "naive"),
                  drift_posthoc.SPIKE_SILENT: late_arm(scores, "naive")}
    try:
        drift_posthoc.h5_recentering(scores, recentered, frozen, [])
    except SystemExit as error:
        assert "reproduction failed" in str(error)
    else:
        raise AssertionError("damaged CCA scores were accepted")
