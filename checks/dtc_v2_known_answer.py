"""D-TC v2 known answer (spec docs/specs/dtc-h1-threshold-crossings-v2.md, frozen 5c2aa6cb27fe), on D's committed
per-draw rows (results/channel_loss_random_draws.csv):

  (a) Kalman (D's own reference): D's rule functions, imported unchanged with H1_REFERENCE left at "Kalman",
      reproduce D's committed H1 rows (results/channel_loss_random_h1.csv) field by field: 18 of 18 expected.
  (b) Wiener: with H1_REFERENCE set to "Wiener" (as experiments/dtc_v2.py sets it), D's functions give the same
      18 comparisons (clean accuracy for the 2 plain decoders; kept and drop in both modes for the 4 deep
      decoders) as an independent re-implementation of D's documented formulas with Wiener subtracted:
      18 of 18 identical expected. Only counts and agreement are written, not the Wiener-referenced values
      (they are not a D-TC result and are not reported).

Exit 1 on any failure (D-TC v2 stops).

    python checks/dtc_v2_known_answer.py      -> checks/dtc_v2_known_answer.json
"""
import csv
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "experiments"))
sys.path.insert(0, str(REPO))
import channel_loss_random as h1                                   # noqa: E402

DRAWS = REPO / "results" / "channel_loss_random_draws.csv"
COMMITTED = REPO / "results" / "channel_loss_random_h1.csv"
OUT = REPO / "checks" / "dtc_v2_known_answer.json"
EXPECTED = 18
FIELDS = ["mode", "measure", "decoder", "n_seeds", "n_draws", "difference", "se", "threshold"]


def d_rows(rows):
    out = h1.compare_clean_accuracy(rows)
    for mode in h1.MODES:
        for measure in ["kept", "drop"]:
            out += h1.compare_with_reference(rows, mode, measure)
    return out


def independent(rows, reference):
    """D's documented formulas, written out again (not calling D's comparison functions)."""
    clean, lossy = {}, {}
    for r in rows:
        key = (r["decoder"], r["mode"], int(r["seed"]))
        p = float(r["loss_frac"])
        if p == 0.0:
            clean[key] = float(r["r2"])
        elif abs(p - 0.5) < 1e-9:
            lossy.setdefault(key, {})[int(r["draw"])] = float(r["r2"])

    def measure(decoder, mode, measure_name):
        out = {}
        for (d, m, s), by_draw in lossy.items():
            if d == decoder and m == mode:
                vals = np.array([by_draw[k] for k in sorted(by_draw)])
                out[s] = vals / clean[(d, m, s)] if measure_name == "kept" else clean[(d, m, s)] - vals
        return out

    result = []
    ref_clean = [v for (d, m, s), v in clean.items() if d == reference and m == "zeroed"][0]
    for decoder in ["GRU", "Transformer"]:
        diffs = [v - ref_clean for (d, m, s), v in sorted(clean.items()) if d == decoder and m == "zeroed"]
        se = float(np.sqrt(np.var(diffs, ddof=1) / len(diffs)))
        result.append({"mode": "clean", "measure": "r2", "decoder": decoder, "n_seeds": len(diffs), "n_draws": 1,
                       "difference": round(float(np.mean(diffs)), 4), "se": round(se, 4), "threshold": round(2.0 * se, 4)})
    for mode in ["zeroed", "imputed"]:
        for measure_name in ["kept", "drop"]:
            ref = list(measure(reference, mode, measure_name).values())[0]
            for decoder in ["GRU", "Transformer", "GRU+dropout", "Transformer+dropout"]:
                per_seed = measure(decoder, mode, measure_name)
                paired = [per_seed[s] - ref for s in sorted(per_seed)]
                d_s = [p.mean() for p in paired]
                var_draws = float(np.mean([p.var(ddof=1) for p in paired]))
                se = float(np.sqrt(var_draws / len(ref) + np.var(d_s, ddof=1) / len(d_s)))
                result.append({"mode": mode, "measure": measure_name, "decoder": decoder, "n_seeds": len(d_s),
                               "n_draws": len(ref), "difference": round(float(np.mean(d_s)), 4), "se": round(se, 4),
                               "threshold": round(2.0 * se, 4)})
    return result


def main():
    with open(DRAWS) as f:
        rows = list(csv.DictReader(f))
    with open(COMMITTED) as f:
        committed = list(csv.DictReader(f))
    if h1.H1_REFERENCE != "Kalman":
        raise SystemExit("D's reference constant is not 'Kalman' at import")
    kalman = d_rows(rows)
    same_a = sum(1 for a, b in zip(kalman, committed) if all(str(a[k]) == b[k] for k in FIELDS))
    ok_a = len(committed) == len(kalman) == EXPECTED and same_a == EXPECTED
    h1.H1_REFERENCE = "Wiener"
    wiener = d_rows(rows)
    h1.H1_REFERENCE = "Kalman"
    mine = independent(rows, "Wiener")
    same_b = sum(1 for a, b in zip(wiener, mine) if all(a[k] == b[k] for k in FIELDS))
    ok_b = len(wiener) == len(mine) == EXPECTED and same_b == EXPECTED
    # The independent version must also reproduce D's committed Kalman rows, or it is not a check of anything.
    mine_k = independent(rows, "Kalman")
    same_c = sum(1 for a, b in zip(mine_k, committed) if all(str(a[k]) == b[k] for k in FIELDS))
    ok_c = len(mine_k) == EXPECTED and same_c == EXPECTED
    res = {"check": "D-TC v2 known answer", "draws_rows": len(rows),
           "a_kalman_vs_committed": {"expected": EXPECTED, "identical": same_a, "pass": ok_a},
           "b_wiener_d_functions_vs_independent": {"expected": EXPECTED, "identical": same_b, "pass": ok_b},
           "c_independent_kalman_vs_committed": {"expected": EXPECTED, "identical": same_c, "pass": ok_c},
           "pass": ok_a and ok_b and ok_c,
           "note": "Wiener-referenced values on monkey M are not written: a code check, not a result"}
    OUT.write_text(json.dumps(res, indent=1) + "\n")
    print(f"(a) Kalman vs committed: {same_a} of {EXPECTED}; (b) Wiener, D's functions vs independent: {same_b} of "
          f"{EXPECTED}; (c) independent Kalman vs committed: {same_c} of {EXPECTED}; pass {res['pass']}")
    if not res["pass"]:
        sys.exit(1)


if __name__ == "__main__":
    main()
