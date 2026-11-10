"""Item 16 follow-up: joint trial x draw bootstrap for electrode - matched unit loss at 50%.
POST HOC and DESCRIPTIVE (Willa, 2026-11-10). No verdict; H1 and H2 are not re-decided.

The frozen spec (docs/specs/electrode-loss-v1.md) reported electrode - matched differences with
2·SE and, at 50%, a trial-only bootstrap CI, but did not say which interval decides the
comparison. The report then read the comparison with 2·SE after seeing both. That choice was made
after the results, so this check reports all three intervals side by side:
  1. trial only: the 28 test trials resampled, draws and seeds fixed (the committed trial CI);
  2. 2·SE: draws and seeds, no trial resampling (the committed SE formula);
  3. joint: test trials AND the 10 draws resampled together, as for the H2 bounds
     (experiments/uncertainty_bootstrap.py, part 3): one draw resample (10 with replacement) per
     trial resample, shared by every seed, decoder, condition and variant; electrode draw k and
     its matched control k move together (they are paired); seeds are averaged, not resampled.

Difference = R²(electrode loss) - R²(matched unit loss). Positive: electrode loss hurts LESS.

Gates, before any interval is written (stop on failure):
  (a) every per-draw R² at 50% reproduces results/electrode_loss_draws.csv within 1e-6;
  (b) every point difference and 2·SE reproduces results/electrode_loss_summary.csv within 1e-9;
  (c) every committed trial CI reproduces within 6e-5 (stored to 4 decimals).
No model is trained (a cache miss raises). Linear retrained decoders use the committed settings in
results/electrode_loss_selection.json; gate (a) checks them. Read-only apart from the output JSON.

Usage:  python checks/electrode_loss_joint_ci.py     # writes checks/electrode_loss_joint_ci.json
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "experiments"))
sys.path.insert(0, str(REPO))
import bootstrap
import channel_loss_random as h1
import channel_loss_retrain as R
import electrode_loss as E
from common import start_run
from data import get_session, list_sessions

OUT_JSON = REPO / "checks" / "electrode_loss_joint_ci.json"
COVERAGE_JSON = REPO / "checks" / "bootstrap_coverage.json"
DRAW_RESAMPLE_SEED = bootstrap.RESAMPLE_SEED + 2      # as the H2 bounds
R2_TOL, POINT_TOL, CI_TOL = 1e-6, 1e-9, 6e-5
F = E.HEADLINE
CONDS = ["silenced zeroed", "silenced imputed", "dropout zeroed", "retrained"]


def committed_r2(draws, variant, loss, decoder, seed, k, cond):
    row = draws[(draws.variant == variant) & (draws.loss == loss) & (draws.decoder == decoder) & (draws.seed == seed)
                & (draws.loss_frac == F) & (draws.draw == k) & (draws.condition == cond)]
    if len(row) != 1:
        raise SystemExit(f"no unique committed row: {variant} {loss} {decoder} {seed} {k} {cond} ({len(row)})")
    return float(row.r2.iloc[0])


def score_headline(session, d, draws):
    """stats[(variant, loss, decoder, seed, draw, cond)] = per-trial stats, every R² checked against the CSV."""
    score = R.Scorer(session, d)
    selection = json.loads(E.SELECTION_JSON.read_text())
    stats, n_checked = {}, 0

    def keep(variant, loss, decoder, seed, k, cond, r2, st):
        nonlocal n_checked
        ref = committed_r2(draws, variant, loss, decoder, seed, k, cond)
        if abs(r2 - ref) > R2_TOL:
            raise SystemExit(f"MISMATCH R² {variant} {loss} {decoder} seed {seed} draw {k} {cond}: {r2} vs {ref}")
        stats[(variant, loss, decoder, seed, k, cond)] = st
        n_checked += 1

    for variant in [E.ALL, E.RULE13]:
        X = d["X"][variant]
        models = {}
        for label in R.LINEAR:
            setting = dict(h1.CONFIG[label])
            setting.pop("state", None)
            models[(label, 0)] = R.make_linear(label, setting, X, d, session)
        deep = ["GRU", "GRU+dropout", "Transformer", "Transformer+dropout"] if variant == E.ALL else ["GRU", "GRU+dropout"]
        for label in deep:
            for s in E.SEEDS:
                models[(label, s)] = R.all_unit_deep(label, s, d, session, variant)
        for loss in E.LOSSES:
            for k in range(E.N_DRAWS):
                lost = d["loss"][variant][loss][F][k]
                for (label, s), m in models.items():
                    for mode in (["zeroed"] if "+dropout" in label else ["zeroed", "imputed"]):
                        r2, st = score(m, R.silenced(X, lost, mode, d["train"]))
                        cond = "dropout zeroed" if "+dropout" in label else f"silenced {mode}"
                        keep(variant, loss, label.split("+")[0], s, k, cond, r2, st)
        print(f"  {variant[:7]}: silenced and dropout scored ({n_checked} R² reproduced)", flush=True)
        if variant != E.ALL:
            continue
        for loss in E.LOSSES:
            for k in range(E.N_DRAWS):
                cols = E.survivors(d, E.ALL, loss, F, k)
                for label in R.LINEAR:
                    m = R.make_linear(label, selection[f"{loss} | {label} | {F}"]["setting"], X[:, cols], d, session)
                    keep(E.ALL, loss, label, 0, k, "retrained", *score(m, X[:, cols]))
                for label in R.DEEP:
                    for s in E.RETRAIN_SEEDS:
                        m, _ = E.retrained_deep(label, s, d, session, loss, k)       # cache miss raises
                        keep(E.ALL, loss, label, s, k, "retrained", *score(m, X[:, cols]))
        print(f"  retrained scored ({n_checked} R² reproduced)", flush=True)
    return stats, n_checked


def intervals(stats, counts, draw_resample, variant, decoder, cond, seeds):
    """Per seed and draw, electrode - matched R² for every trial resample: diff [S, K, B]."""
    once = np.ones((1, counts.shape[1]))
    diff, point = [], []
    for s in seeds:
        per_draw, per_draw_once = [], []
        for k in range(E.N_DRAWS):
            a, b = stats[(variant, "electrode", decoder, s, k, cond)], stats[(variant, "matched unit", decoder, s, k, cond)]
            per_draw.append(bootstrap.r2_from_counts(a, counts) - bootstrap.r2_from_counts(b, counts))
            per_draw_once.append(bootstrap.r2_from_counts(a, once)[0] - bootstrap.r2_from_counts(b, once)[0])
        diff.append(per_draw)
        point.append(per_draw_once)
    diff = np.array(diff)                                                     # [S, K, B]
    trial_only = bootstrap.percentile_ci(diff.mean((0, 1)))
    B = counts.shape[0]
    joint_effects = diff[:, draw_resample, np.arange(B)[:, None]].mean((0, 2))   # [S, B, K] -> [B]
    joint = bootstrap.percentile_ci(joint_effects)
    return float(np.mean(point)), trial_only, joint


def main():
    start_run([OUT_JSON])
    t0 = time.time()
    path = list_sessions().path[0]
    session = get_session(path)
    d = E.setup(session, path)
    draws = pd.read_csv(E.DRAWS_CSV)
    summary = pd.read_csv(E.SUMMARY_CSV)
    stats, n_checked = score_headline(session, d, draws)

    n_trials = len(R.Scorer(session, d).bins)
    counts = bootstrap.resample_counts(n_trials, bootstrap.N_RESAMPLES)       # as electrode_loss.py
    draw_resample = np.random.default_rng(DRAW_RESAMPLE_SEED).integers(0, E.N_DRAWS, size=(bootstrap.N_RESAMPLES, E.N_DRAWS))

    rows = []
    for variant in [E.ALL, E.RULE13]:
        decoders = ["Wiener", "Kalman", "GRU", "Transformer"] if variant == E.ALL else ["Wiener", "Kalman", "GRU"]
        for decoder in decoders:
            linear = decoder in R.LINEAR
            srow = summary[(summary.variant == variant) & (summary.decoder == decoder) & (summary.loss_frac == F)].iloc[0]
            g = draws[(draws.variant == variant) & (draws.decoder == decoder) & (draws.loss_frac == F)]
            for cond in CONDS:
                if (variant, "electrode", decoder, 0 if linear else 1, 0, cond) not in stats:
                    continue
                seeds = [0] if linear else (E.RETRAIN_SEEDS if cond == "retrained" else E.SEEDS)
                point, trial_only, joint = intervals(stats, counts, draw_resample, variant, decoder, cond, seeds)
                diff, se = E.paired_diff(E.series(g, "electrode", cond, seeds), E.series(g, "matched unit", cond, seeds))
                key = f"electrode - matched {cond}"
                committed_ci = json.loads(srow[f"{key} trial CI"])
                checks = [("point vs CSV draws", point, diff, 1e-5), ("point vs summary", diff, srow[key], POINT_TOL),
                          ("2se vs summary", 2 * se, srow[f"{key} 2se"], POINT_TOL),
                          ("trial CI low", trial_only[0], committed_ci[0], CI_TOL),
                          ("trial CI high", trial_only[1], committed_ci[1], CI_TOL)]
                for name, got, ref, tol in checks:
                    if abs(got - ref) > tol:
                        raise SystemExit(f"MISMATCH {name}: {variant} {decoder} {cond}: {got} vs {ref}")
                excl = {"trial_only": not (trial_only[0] <= 0 <= trial_only[1]),
                        "two_se": abs(diff) > 2 * se,
                        "joint": not (joint[0] <= 0 <= joint[1])}
                rows.append({"variant": variant, "decoder": decoder, "condition": cond, "seeds": seeds,
                             "point": diff, "trial_only_ci": list(trial_only),
                             "two_se_interval": [diff - 2 * se, diff + 2 * se], "two_se": 2 * se,
                             "joint_ci": list(joint), "excludes_zero": excl,
                             "direction": "electrode loss hurts less" if diff > 0 else "electrode loss hurts more"})
    coverage = json.loads(COVERAGE_JSON.read_text())["coverage_reported"]
    out = {
        "label": "POST HOC, DESCRIPTIVE. The interval used to read electrode vs matched unit loss was chosen after "
                 "the results (the spec fixed none); all three are reported. No verdict.",
        "difference": "R²(electrode loss) - R²(matched unit loss) at 50% of electrodes lost; positive = electrode loss hurts less",
        "joint_method": "test trials and the 10 paired draws resampled together (as the H2 bounds); one draw resample "
                        "per trial resample, shared across seeds, decoders, conditions and variants; seeds averaged",
        "n_resamples": bootstrap.N_RESAMPLES, "trial_resample_seed": bootstrap.RESAMPLE_SEED,
        "draw_resample_seed": DRAW_RESAMPLE_SEED, "n_test_trials": n_trials,
        "trial_coverage_gate": coverage,
        "gates": {"per_draw_r2_reproduced": n_checked, "points_2se_trial_cis_reproduced": len(rows)},
        "rows": rows,
    }
    OUT_JSON.write_text(json.dumps(out, indent=2) + "\n")
    print(f"\nall gates passed: {n_checked} per-draw R², {len(rows)} points / 2·SE / trial CIs")
    print(f"{'variant':8s} {'decoder':12s} {'condition':17s} {'diff':>7s}  {'trial only':18s} {'2·SE':18s} {'joint':18s}")
    for r in rows:
        fmt = lambda iv: f"[{iv[0]:+.3f}, {iv[1]:+.3f}]"
        flag = "".join("*" if r["excludes_zero"][x] else "." for x in ["trial_only", "two_se", "joint"])
        print(f"{r['variant'][:7]:8s} {r['decoder']:12s} {r['condition']:17s} {r['point']:+.3f}  {fmt(r['trial_only_ci']):18s} "
              f"{fmt(r['two_se_interval']):18s} {fmt(r['joint_ci']):18s} {flag}")
    print(f"saved {OUT_JSON} ({time.time() - t0:.0f} s)")


if __name__ == "__main__":
    main()
