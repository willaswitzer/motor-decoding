"""Items 22, 23, 37: decoder output lag, hold jitter and gain (descriptive).
Frozen spec: docs/specs/output-behavior-v1.md. Cached models only; Wiener and Kalman refit.

Scorings: Experiment A's test block (28 trials, full-session prediction) and blocked CV (182 trials,
each by its held-out fold model). Decoders: Wiener, Kalman, GRU, Transformer, GRU+dropout,
Transformer+dropout (seeds 1-5). Measures, each with a 95% trial-bootstrap CI:
  (a) lag ℓ in [-25, 25] bins maximizing the within-trial correlation of decoded(t + ℓ) with true(t),
      per axis (positive = decoder lags);
  (b) RMS decoded speed on pre-go bins with true speed < 2 cm/s, next to the true RMS;
  (c) OLS slope of decoded on true velocity per axis on bins with true speed > 10 cm/s.

Usage:  python experiments/output_behavior.py
"""
import time

import numpy as np
import pandas as pd

import blocked_cv
import blocked_cv_bootstrap as bcb
import bootstrap
import channel_loss_random as h1
import channel_loss_retrain as R
import decoder_movement_residual as analysis
import folds as folds_module
import interpretability as F
import template_baseline as template
import uncertainty_bootstrap as ub
from common import ROOT, metrics, split_trials, start_run
from decoders import KalmanDecoder, WienerDecoder, active_units, causal_gaussian_smooth

MAX_LAG = 25
STILL, MOVING = 2.0, 10.0
SEEDS = [1, 2, 3, 4, 5]
LABELS = ["Wiener", "Kalman", "GRU", "Transformer", "GRU+dropout", "Transformer+dropout"]
OUT_CSV = ROOT / "results" / "output_behavior.csv"
CURVES_CSV = ROOT / "results" / "output_behavior_lag_curves.csv"
FIGURE = ROOT / "figures" / "output_behavior.png"


# ---------------------------------------------------------------- measures (tested)

def lag_sums(y_true, y_pred, trial_bins, max_lag=MAX_LAG):
    """Per trial and lag, the sufficient sums for a within-trial Pearson correlation of
    y_pred[t + ℓ] with y_true[t], per axis: [n_trials, n_lags, 2 axes, 6] =
    (n, Σx, Σy, Σx², Σy², Σxy) with x = true, y = decoded."""
    lags = np.arange(-max_lag, max_lag + 1)
    out = np.zeros((len(trial_bins), len(lags), 2, 6))
    for i, b in enumerate(trial_bins):
        b = np.asarray(b)
        for j, ell in enumerate(lags):
            if ell >= 0:
                xt, yp = y_true[b[:len(b) - ell]], y_pred[b[ell:]]
            else:
                xt, yp = y_true[b[-ell:]], y_pred[b[:len(b) + ell]]
            if len(xt) == 0:
                continue
            xt, yp = xt.astype(np.float64), yp.astype(np.float64)
            out[i, j, :, 0] = len(xt)
            out[i, j, :, 1], out[i, j, :, 2] = xt.sum(0), yp.sum(0)
            out[i, j, :, 3], out[i, j, :, 4] = (xt ** 2).sum(0), (yp ** 2).sum(0)
            out[i, j, :, 5] = (xt * yp).sum(0)
    return out


def corr_from_sums(s):
    """s [..., 6] pooled sums -> Pearson r."""
    n, sx, sy, sxx, syy, sxy = np.moveaxis(s, -1, 0)
    cov = sxy - sx * sy / n
    return cov / np.sqrt((sxx - sx ** 2 / n) * (syy - sy ** 2 / n))


def lag_of(curve):
    """curve [..., n_lags] -> lag (bins) at the max."""
    return curve.argmax(-1) - MAX_LAG


def reg_sums(y_true, y_pred, trial_bins):
    """Per trial, per axis: (n, Σx, Σy, Σx², Σxy) with x = true, y = decoded (decoded ON true)."""
    out = np.zeros((len(trial_bins), 2, 5))
    for i, b in enumerate(trial_bins):
        b = np.asarray(b)
        if len(b) == 0:
            continue
        x, y = y_true[b].astype(np.float64), y_pred[b].astype(np.float64)
        out[i, :, 0] = len(b)
        out[i, :, 1], out[i, :, 2], out[i, :, 3], out[i, :, 4] = x.sum(0), y.sum(0), (x ** 2).sum(0), (x * y).sum(0)
    return out


def slope_from_sums(s):
    n, sx, sy, sxx, sxy = np.moveaxis(s, -1, 0)
    return (sxy - sx * sy / n) / (sxx - sx ** 2 / n)


def rms_sums(y, trial_bins):
    """Per trial: (n, Σ||y||²)."""
    out = np.zeros((len(trial_bins), 2))
    for i, b in enumerate(trial_bins):
        b = np.asarray(b)
        out[i] = [len(b), float((y[b].astype(np.float64) ** 2).sum())] if len(b) else [0, 0]
    return out


# ---------------------------------------------------------------- predictions

def test_block_predictions(session, variant_units=None):
    """{label: [prediction per seed]}, trials, masks for the Experiment A test block."""
    velocity = session["velocity"]
    train, val, test = split_trials(session["trial_ids"])
    keep = active_units(session["spikes"], train, session["bin_size"], h1.MIN_RATE_HZ)
    features = causal_gaussian_smooth(session["spikes"][:, keep], h1.SMOOTH_SD_BINS)
    fitted = ub.models(session, features, velocity, train, val, keep)
    trials = ub.TestTrials(session, test)
    all_bins = trials.bins(np.ones(len(velocity), bool))
    preds = {}
    for label in LABELS:
        seeds = [0] if label in ("Wiener", "Kalman") else SEEDS
        preds[label] = [fitted[(label, s)].predict(features) for s in seeds]
        for s, p in zip(seeds, preds[label]):
            if label.endswith("+dropout"):
                ref = ub.committed_r2(ROOT / "results" / "channel_loss_random_draws.csv", decoder=label, seed=s,
                                      mode="zeroed", loss_frac=0.0, draw=0)
                ub.check(f"test {label} seed {s}", ub.pooled_r2(velocity, p, all_bins), ref, 2e-4)
            else:
                ub.check(f"test {label} seed {s}", ub.pooled_r2(velocity, p, all_bins),
                         ub.committed_r2(ROOT / "results.csv", experiment="baselines", decoder=label, condition="clean",
                                         seed=s), ub.REPRODUCE_TOL)
    return preds, trials, test


def rule13_predictions(session):
    d = R.setup(session)
    X = d["X"][R.RULE13]
    preds = {}
    for label in ["Wiener", "Kalman"]:
        setting = dict(h1.CONFIG[label])
        setting.pop("state", None)
        preds[label] = [R.make_linear(label, setting, X, d, session).predict(X)]
    for label in ["GRU", "GRU+dropout"]:
        preds[label] = [R.all_unit_deep(label, s, d, session, R.RULE13).predict(X) for s in SEEDS]
    # Reproduction: clean R² against the retrain run's rule-13 rows (warm start there, so within 2e-4).
    committed = pd.read_csv(R.DRAWS_CSV)
    trials = ub.TestTrials(session, d["test"])
    all_bins = trials.bins(np.ones(len(d["y"]), bool))
    for label, plist in preds.items():
        seeds = [0] if label in ("Wiener", "Kalman") else SEEDS
        cond = "dropout zeroed" if label.endswith("+dropout") else "silenced zeroed"
        for s, p in zip(seeds, plist):
            ref = committed[(committed.variant == R.RULE13) & (committed.decoder == label.split("+")[0])
                            & (committed.seed == s) & (committed.condition == cond)].clean_r2.unique()
            ub.check(f"rule 13 {label} seed {s}", ub.pooled_r2(d["y"], p, all_bins), float(ref[0]), 2e-4)
    return preds


def blocked_cv_predictions(session):
    velocity = session["velocity"]
    folds = folds_module.make_folds(session["trial_ids"])
    pooled = {label: [np.zeros_like(velocity, dtype=np.float32) for _ in ([0] if label in ("Wiener", "Kalman") else SEEDS)]
              for label in LABELS}
    h1cv = pd.read_csv(ROOT / "results" / "h1_blocked_cv_draws.csv")
    all_test = np.zeros(len(velocity), bool)
    for fold in folds:
        keep = active_units(session["spikes"], fold.train, session["bin_size"], h1.MIN_RATE_HZ)
        features = causal_gaussian_smooth(session["spikes"][:, keep], h1.SMOOTH_SD_BINS)
        fold_preds = {"Wiener": [WienerDecoder(**h1.CONFIG["Wiener"]).fit(features, velocity, fold.train, fold.held_out)
                                 .predict(features)],
                      "Kalman": [KalmanDecoder(**h1.CONFIG["Kalman"]).fit(
                          features, velocity, fold.train, position=session["position"], bin_size=session["bin_size"],
                          held_out=fold.held_out).predict(features)]}
        for label in ["GRU", "Transformer", "GRU+dropout", "Transformer+dropout"]:
            fold_preds[label] = [bcb.load_deep(label, s, fold, keep, session).predict(features) for s in SEEDS]
        for label, plist in fold_preds.items():
            seeds = [0] if label in ("Wiener", "Kalman") else SEEDS
            for s, p in zip(seeds, plist):
                r2 = metrics(velocity[fold.test], p[fold.test])["r2"]
                if label.endswith("+dropout"):
                    ref = h1cv[(h1cv.fold.astype(str) == str(fold.k)) & (h1cv.decoder == label) & (h1cv.seed == s) & (h1cv.loss_frac == 0.0)].r2
                    ub.check(f"cv fold {fold.k} {label} seed {s}", r2, float(ref.iloc[0]), 2e-4)
                else:
                    ub.check(f"cv fold {fold.k} {label} seed {s}", r2,
                             ub.committed_r2(ROOT / "results.csv", experiment="blocked_cv", decoder=label,
                                             condition=f"fold{fold.k}_all", seed=s), ub.REPRODUCE_TOL)
            for s_i, p in enumerate(plist):
                pooled[label][s_i][fold.test] = p[fold.test]
        all_test |= fold.test
    return pooled, ub.TestTrials(session, all_test), all_test


# ---------------------------------------------------------------- summarise

def summarize(scoring, preds, trials, test, session, counts):
    velocity = session["velocity"]
    speed = np.linalg.norm(velocity, axis=1)
    table = template.trial_table(session)
    post_go = analysis.post_go_mask(table, trials.ids, len(velocity))
    in_trial = np.zeros(len(velocity), bool)
    for b in trials.bins(np.ones(len(velocity), bool)):
        in_trial[np.asarray(b)] = True
    all_bins = trials.bins(np.ones(len(velocity), bool))
    hold_bins = trials.bins(in_trial & ~post_go & (speed < STILL))
    move_bins = trials.bins(speed > MOVING)
    move_post_bins = trials.bins(post_go & (speed > MOVING))
    rows, curves = [], []
    once = np.ones((1, counts.shape[1]))
    true_rms = rms_sums(velocity, hold_bins)

    def ci(per_resample):
        lo, hi = bootstrap.percentile_ci(per_resample)
        return lo, hi

    def pooled(sums, c):
        return np.einsum("bk,k...->b...", c, sums)

    for label, plist in preds.items():
        L = [lag_sums(velocity, p, all_bins) for p in plist]                         # per seed
        curve = np.mean([corr_from_sums(pooled(l, once))[0] for l in L], axis=0)   # [lags, axes]
        curve_b = np.mean([corr_from_sums(pooled(l, counts)) for l in L], axis=0)  # [B, lags, axes]
        for ax, name in enumerate(["vx", "vy"]):
            lag = int(lag_of(curve[:, ax]))
            lo, hi = ci(lag_of(curve_b[:, :, ax]).astype(float))
            rows.append({"scoring": scoring, "decoder": label, "measure": f"lag_bins_{name}", "value": lag,
                         "ci_low": lo, "ci_high": hi, "n_seeds": len(plist),
                         "note": f"peak r {curve[lag + MAX_LAG, ax]:.3f}; r at lag 0 {curve[MAX_LAG, ax]:.3f}"})
            for j, ell in enumerate(range(-MAX_LAG, MAX_LAG + 1)):
                curves.append({"scoring": scoring, "decoder": label, "axis": name, "lag": ell, "r": curve[j, ax]})
        H = [rms_sums(p, hold_bins) for p in plist]
        val = np.mean([np.sqrt(pooled(h, once)[0, 1] / pooled(h, once)[0, 0]) for h in H])
        boot = np.mean([np.sqrt(pooled(h, counts)[:, 1] / pooled(h, counts)[:, 0]) for h in H], axis=0)
        lo, hi = ci(boot)
        t_once = np.sqrt(pooled(true_rms, once)[0, 1] / pooled(true_rms, once)[0, 0])
        rows.append({"scoring": scoring, "decoder": label, "measure": "hold_rms_decoded_speed", "value": float(val),
                     "ci_low": lo, "ci_high": hi, "n_seeds": len(plist),
                     "note": f"true RMS {t_once:.3f} cm/s on {int(pooled(true_rms, once)[0, 0])} hold bins; ratio {val / t_once:.2f}"})
        for subset, bins in [("moving", move_bins), ("post_go_moving", move_post_bins)]:
            G = [reg_sums(velocity, p, bins) for p in plist]
            for ax, name in enumerate(["vx", "vy"]):
                val = float(np.mean([slope_from_sums(pooled(g, once))[0, ax] for g in G]))
                boot = np.mean([slope_from_sums(pooled(g, counts))[:, ax] for g in G], axis=0)
                lo, hi = ci(boot)
                rows.append({"scoring": scoring, "decoder": label, "measure": f"gain_{subset}_{name}", "value": val,
                             "ci_low": lo, "ci_high": hi, "n_seeds": len(plist), "note": "slope of decoded on true"})
    t_val = float(np.sqrt(pooled(true_rms, once)[0, 1] / pooled(true_rms, once)[0, 0]))
    lo, hi = ci(np.sqrt(pooled(true_rms, counts)[:, 1] / pooled(true_rms, counts)[:, 0]))
    rows.append({"scoring": scoring, "decoder": "true velocity", "measure": "hold_rms_true_speed", "value": t_val,
                 "ci_low": lo, "ci_high": hi, "n_seeds": 0, "note": ""})
    return rows, curves


def figure(df, curves):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import figure_style as style
    style.apply()
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.4))
    c = curves[(curves.scoring == "blocked CV") & (curves.axis == "vx")]
    for label in LABELS:
        g = c[c.decoder == label]
        axes[0].plot(g.lag * 20, g.r, label=label, color=style.color(label.split("+")[0]),
                     ls="--" if "+dropout" in label else "-", lw=1.3)
    axes[0].axvline(0, color=style.MUTED, lw=0.8)
    axes[0].set_xlabel("lag of decoded behind true (ms)")
    axes[0].set_ylabel("correlation, vx (blocked CV)")
    axes[0].set_title("Output lag")
    axes[0].legend(fontsize=6)
    for ax, measure, title in [(axes[1], "hold_rms_decoded_speed", "Hold jitter (RMS speed, cm/s)"),
                               (axes[2], "gain_moving_vx", "Gain, vx (decoded on true, > 10 cm/s)")]:
        for i, scoring in enumerate(["test block", "blocked CV"]):
            g = df[(df.scoring == scoring) & (df.measure == measure)].set_index("decoder").reindex(LABELS)
            x = np.arange(len(LABELS)) + (i - 0.5) * 0.3
            ax.errorbar(x, g.value, yerr=[g.value - g.ci_low, g.ci_high - g.value], fmt="o", ms=4,
                        label=scoring, color=["#2a78d6", "#8a8984"][i])
        if measure.startswith("hold"):
            t = df[(df.scoring == "blocked CV") & (df.measure == "hold_rms_true_speed")].value.iloc[0]
            ax.axhline(t, color="k", lw=0.8, ls=":", label="true RMS (blocked CV)")
        else:
            ax.axhline(1.0, color="k", lw=0.8, ls=":")
        ax.set_xticks(range(len(LABELS)))
        ax.set_xticklabels(LABELS, rotation=40, ha="right", fontsize=7)
        ax.set_title(title)
        ax.legend(fontsize=6)
    fig.suptitle("Output behaviour (monkey M, day 0; descriptive)", x=0.01, ha="left")
    fig.savefig(FIGURE)


def main():
    start_run([OUT_CSV, CURVES_CSV, FIGURE])
    t0 = time.time()
    from data import get_session, list_sessions
    session = get_session(list_sessions().path[0])
    rows, curves = [], []
    preds, trials, test = test_block_predictions(session)
    counts = bootstrap.resample_counts(len(trials.ids), bootstrap.N_RESAMPLES)
    r, c = summarize("test block", preds, trials, test, session, counts)
    rows += r
    curves += c
    r, c = summarize("test block, rule 13 (92 units)", rule13_predictions(session), trials, test, session, counts)
    rows += r
    curves += c
    print(f"  test block done ({time.time() - t0:.0f} s)", flush=True)
    pooled, cv_trials, cv_test = blocked_cv_predictions(session)
    counts_cv = bootstrap.resample_counts(len(cv_trials.ids), bootstrap.N_RESAMPLES)
    r, c = summarize("blocked CV", pooled, cv_trials, cv_test, session, counts_cv)
    rows += r
    curves += c
    print(f"  blocked CV done; all reproduction checks passed ({time.time() - t0:.0f} s)", flush=True)
    df, cdf = pd.DataFrame(rows), pd.DataFrame(curves)
    df.to_csv(OUT_CSV, index=False)
    cdf.to_csv(CURVES_CSV, index=False)
    figure(df, cdf)
    print(f"saved outputs ({time.time() - t0:.0f} s)")


if __name__ == "__main__":
    main()
