"""Item 17 follow-up: does damage track the mean shift or the added variance? POST HOC, DESCRIPTIVE
(Willa, 2026-11-10). No verdict; nothing is re-decided.

For each of the 14 corruption conditions at 50% (all units; rule 13 as a second line), the decoder's
input perturbation on the corrupted units is e = corrupted - clean smoothed input, over the scored
window (500-bin warm start + test block), rebuilt with the committed corruption code
(experiments/channel_corruption.py) on the same draws and seeds. Per unit, in training-scale z units
(the unit's training mean and SD of its smoothed input):
  |mean shift| = |mean_t e| / SD_train            (absolute, so drift signs do not cancel)
  added variance = var_t e / SD_train^2
Each is averaged over the corrupted units and the 10 draws, giving one value per condition.

Against each decoder's kept fraction (mean over draws and seeds; results/channel_corruption_draws.csv):
  primary: Spearman correlation over the 14 conditions;
  secondary: Pearson; partial Spearman of each predictor controlling for the other (rank residuals);
             and the Spearman correlation between the two predictors.
95% CIs: 2,000 bootstrap resamples of the 14 conditions (percentile; resamples where a correlation is
undefined are dropped and counted). These definitions were fixed before any correlation was computed.

Gate: every rebuilt corrupted input is scored with the Experiment A-settings Wiener decoder, and its
R² must reproduce results/channel_corruption_draws.csv within 1e-6 (stop otherwise).

Usage:  python checks/corruption_mean_shift.py     # writes checks/corruption_mean_shift.json
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats as sps

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "experiments"))
sys.path.insert(0, str(REPO))
import channel_corruption as C
import channel_loss_retrain as R
from common import start_run
from data import get_session, list_sessions

OUT_JSON = REPO / "checks" / "corruption_mean_shift.json"
N_BOOT, BOOT_SEED = 2000, 0
F = C.HEADLINE


def perturbation_stats(session, d, variant, committed):
    counts = session["spikes"][:, d["pools"][variant]]
    X = d["X"][variant]
    sigma, q99 = C.unit_stats(counts, X, d["train"])
    sd_train = X[d["train"]].std(0)
    score = R.Scorer(session, d)
    window = (score.s0, int(np.flatnonzero(d["test"])[-1]))
    scored = slice(score.s0, None)
    setting = dict(C.h1.CONFIG["Wiener"])
    setting.pop("state", None)
    wiener = R.make_linear("Wiener", setting, X, d, session)
    out, n_checked = {}, 0
    for kind, level in C.COMBOS:
        shift, var = [], []
        for k in range(10):
            cols = C.corrupted_units(d, variant, F, k)
            corrupted, _ = C.corrupt_counts(counts, cols, kind, level, sigma, q99, C.combo_rng(variant, F, k, kind, level), window)
            Xc = C.corrupted_input(counts, X, cols, corrupted)
            ref = committed[(kind, level, k)]
            r2 = score(wiener, Xc)[0]
            if abs(r2 - ref) > 1e-6:
                raise SystemExit(f"MISMATCH rebuilt input {variant} {kind} {level} draw {k}: Wiener R² {r2} vs {ref}")
            n_checked += 1
            e = (Xc[scored][:, cols] - X[scored][:, cols]).astype(np.float64)
            shift.append(np.mean(np.abs(e.mean(0)) / sd_train[cols]))
            var.append(np.mean(e.var(0) / sd_train[cols] ** 2))
        out[(kind, level)] = (float(np.mean(shift)), float(np.mean(var)))
    return out, n_checked


def rank_residual(y, x):
    ry, rx = sps.rankdata(y), sps.rankdata(x)
    slope, intercept = np.polyfit(rx, ry, 1)
    return ry - (slope * rx + intercept)


def correlations(shift, var, kept):
    def stat(idx):
        s, v, k = shift[idx], var[idx], kept[idx]
        if min(len(np.unique(s)), len(np.unique(v)), len(np.unique(k))) < 3:
            return None
        return {"spearman_shift": sps.spearmanr(s, k)[0], "spearman_var": sps.spearmanr(v, k)[0],
                "pearson_shift": sps.pearsonr(s, k)[0], "pearson_var": sps.pearsonr(v, k)[0],
                "partial_spearman_shift": np.corrcoef(rank_residual(s, v), rank_residual(k, v))[0, 1],
                "partial_spearman_var": np.corrcoef(rank_residual(v, s), rank_residual(k, s))[0, 1],
                "spearman_shift_vs_var": sps.spearmanr(s, v)[0]}
    n = len(kept)
    point = stat(np.arange(n))
    rng = np.random.default_rng(BOOT_SEED)
    boots, dropped = [], 0
    for _ in range(N_BOOT):
        r = stat(rng.integers(0, n, n))
        if r is None or any(not np.isfinite(x) for x in r.values()):
            dropped += 1
            continue
        boots.append(r)
    res = {}
    for key, val in point.items():
        b = np.array([r[key] for r in boots])
        res[key] = {"point": float(val), "ci": [float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))]}
    res["bootstrap_dropped"] = dropped
    return res


def main():
    start_run([OUT_JSON])
    t0 = time.time()
    session = get_session(list_sessions().path[0])
    d = R.setup(session)
    draws = pd.read_csv(C.DRAWS_CSV)
    out = {"label": "POST HOC, DESCRIPTIVE (Willa, 2026-11-10); no verdict",
           "definitions": __doc__.split("Usage:")[0].strip(), "n_conditions": len(C.COMBOS), "variants": {}}
    for variant in C.VARIANTS:
        g = draws[(draws.variant == variant) & (draws.loss_frac == F) & (draws.condition == "corrupted")]
        w = g[g.decoder == "Wiener"]
        committed = {(r.corruption, None if pd.isna(r.level) else float(r.level), int(r.draw)): float(r.r2) for r in w.itertuples()}
        pert, n_checked = perturbation_stats(session, d, variant, committed)
        print(f"  {variant[:7]}: {n_checked} rebuilt inputs reproduced the committed Wiener R²", flush=True)
        conditions = [{"corruption": kind, "level": level, "abs_mean_shift_z": pert[(kind, level)][0],
                       "added_variance_z2": pert[(kind, level)][1]} for kind, level in C.COMBOS]
        decoders = {}
        for label in sorted(g.decoder.unique()):
            h = g[g.decoder == label]
            kept = np.array([h[(h.corruption == kind) & ((h.level == level) if level is not None else h.level.isna())].kept.mean()
                             for kind, level in C.COMBOS])
            for c, k in zip(conditions, kept):
                c[f"kept {label}"] = float(k)
            shift = np.array([c["abs_mean_shift_z"] for c in conditions])
            var = np.array([c["added_variance_z2"] for c in conditions])
            decoders[label] = correlations(shift, var, kept)
        out["variants"][variant] = {"conditions": conditions, "correlations": decoders, "gate_inputs_reproduced": n_checked}
        print(f"\n{variant}")
        for c in conditions:
            print(f"  {c['corruption']:11s} {str(c['level']):5s} |shift| {c['abs_mean_shift_z']:6.2f} z   added var {c['added_variance_z2']:7.2f} z²")
        print(f"  {'decoder':20s} {'Spearman |shift|':24s} {'Spearman var':24s} {'partial |shift|':24s} {'partial var':24s} shift~var")
        for label, r in decoders.items():
            f = lambda key: f"{r[key]['point']:+.2f} [{r[key]['ci'][0]:+.2f}, {r[key]['ci'][1]:+.2f}]"
            print(f"  {label:20s} {f('spearman_shift'):24s} {f('spearman_var'):24s} {f('partial_spearman_shift'):24s} "
                  f"{f('partial_spearman_var'):24s} {r['spearman_shift_vs_var']['point']:+.2f}  (Pearson |shift| "
                  f"{f('pearson_shift')}, var {f('pearson_var')}; dropped {r['bootstrap_dropped']})")
    OUT_JSON.write_text(json.dumps(out, indent=2) + "\n")
    print(f"saved {OUT_JSON} ({time.time() - t0:.0f} s)")


if __name__ == "__main__":
    main()
