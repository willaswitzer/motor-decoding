"""B3 readout (spec docs/specs/experiment-b-dynamics-v1.md): cursor velocity from LFADS
factors, next to the same readout from smoothed rates; plus the overfitting check.
Main environment. Descriptive; LFADS inference is non-causal (the encoder sees the whole
segment), so this describes latent structure and is not compared with causal decoders.

For each dataset (day0, day0dedup: rule 13) and seed:
  - ridge regression (alpha over 10^-3..10^3 on the VALIDATION trials' segment bins, frozen
    rule 10 at the edges) from the posterior-mean factors to cursor velocity; test R² on the
    test trials' segment bins (all, and true speed > 10 cm/s), with a 28-trial bootstrap CI;
  - reference: the same ridge on centred-Gaussian-smoothed rates (SD 2.5 bins, both
    directions, within each segment: the same non-causal footing);
  - overfitting check: train vs valid reconstruction at the kept checkpoint (CSV log), and
    the held-out (valid) Poisson log-likelihood per bin of LFADS rates vs the STRONGEST VALID
    held-out baseline (decision log 2026-11-09, a bug fix): the best, by its own likelihood,
    of the training mean rate per unit, centred smoothing with the scored bin left out, and
    the time-smoothed training PSTH per target. (The first run compared with centred
    smoothing that included the scored bin, which sees its own target; all fits "failed"
    that invalid check, recorded in the decision log.) A run that does not beat the
    baseline FAILS and its factors are not used. Seed 0 is the validation check only (rule 9).
    Readouts that pass are labelled "after a baseline correction".
  - both readouts (factors and smoothed rates) are scored on the same test bins: the test
    trials' segment bins only.

Usage:  python lfads/decode_day0.py     # writes results/experiment_b_lfads.csv
"""
import csv
import sys
from pathlib import Path

import h5py
import numpy as np
from scipy.ndimage import convolve1d, gaussian_filter1d
from scipy.special import gammaln

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "experiments"))
sys.path.insert(0, str(REPO))
import bootstrap
import template_baseline as template
from common import split_trials
from common import metrics
from data import get_session, list_sessions

ALPHAS = [10.0 ** k for k in range(-3, 4)]
OUT_CSV = REPO / "results" / "experiment_b_lfads.csv"
RUNS = REPO / "scratch" / "lfads_runs"
DATA = REPO / "scratch" / "lfads_data"


def ridge_fit(X, y, alpha):
    mu, ymu = X.mean(0), y.mean(0)
    Xc = X - mu
    W = np.linalg.solve(Xc.T @ Xc + alpha * np.eye(X.shape[1]), Xc.T @ (y - ymu))
    return lambda Z: (Z - mu) @ W + ymu


def select_ridge(Xtr, ytr, Xva, yva):
    """Alpha by validation R² with frozen rule 10 (extend x10 at an edge while it gains >= 0.01)."""
    score = lambda a: metrics(yva, ridge_fit(Xtr, ytr, a)(Xva))["r2"]
    scores = {a: score(a) for a in ALPHAS}
    best = max(scores, key=scores.get)
    for edge, step in [(ALPHAS[0], 0.1), (ALPHAS[-1], 10.0)]:
        while best == edge:
            nxt = edge * step
            scores[nxt] = score(nxt)
            if scores[nxt] >= scores[best] + 0.01:
                best = edge = nxt
            else:
                break
    return ridge_fit(Xtr, ytr, best), best


def poisson_ll(counts, rates):
    rates = np.maximum(rates, 1e-6)
    return float((counts * np.log(rates) - rates - gammaln(counts + 1)).mean())


def main():
    session = get_session(list_sessions().path[0])
    velocity = session["velocity"]
    train_mask, val_mask, _ = split_trials(session["trial_ids"])
    table = template.trial_table(session)
    targets = {s: np.array([table[t]["target"] for t in template.trial_ids_in(session, m)])
               for s, m in [("train", train_mask), ("valid", val_mask)]}
    x = np.arange(-10, 11)
    gauss = np.exp(-0.5 * (x / 2.5) ** 2)
    left_out = gauss.copy(); left_out[10] = 0.0
    segs = np.load(DATA / "day0_segments.npz")
    rows = []
    for dataset in ["day0", "day0dedup"]:
        with h5py.File(DATA / f"{dataset}.h5", "r") as f:
            spikes = {s: f[f"{s}_recon_data"][()] for s in ["train", "valid", "test"]}
        smooth = {s: gaussian_filter1d(spikes[s], 2.5, axis=1, mode="nearest") for s in spikes}
        vel = {s: velocity[segs[s]] for s in spikes}                       # [trials, bins, 2]
        flat = lambda a: a.reshape(-1, a.shape[-1])
        test_trials = len(spikes["test"])
        trial_bins = [np.arange(k * segs["test"].shape[1], (k + 1) * segs["test"].shape[1]) for k in range(test_trials)]
        y_test = flat(vel["test"])
        moving = np.linalg.norm(y_test, axis=1) > 10
        resamples = bootstrap.resample_counts(test_trials, bootstrap.N_RESAMPLES)

        def score(pred, label, extra):
            stats = bootstrap.trial_stats(y_test, pred, trial_bins)
            low, high = bootstrap.percentile_ci(bootstrap.r2_from_counts(stats, resamples))
            rows.append({"dataset": dataset, "readout": label, "test_r2_all": metrics(y_test, pred)["r2"],
                         "test_r2_moving": metrics(y_test[moving], pred[moving])["r2"],
                         "trial_ci_all": f"[{low:.3f}, {high:.3f}]", **extra})

        tr, va = spikes["train"], spikes["valid"]
        psth = np.stack([tr[targets["train"] == c].mean(0) for c in range(8)])
        valid_baselines = {
            "training mean rate per unit": poisson_ll(va, np.broadcast_to(tr.mean((0, 1)), va.shape)),
            "centred smoothing, own bin left out": poisson_ll(va, convolve1d(va, left_out / left_out.sum(), axis=1, mode="nearest")),
            "training PSTH per target, smoothed": poisson_ll(va, convolve1d(psth, gauss / gauss.sum(), axis=1, mode="nearest")[targets["valid"]]),
        }
        baseline_name = max(valid_baselines, key=valid_baselines.get)
        baseline_ll = valid_baselines[baseline_name]
        model, alpha = select_ridge(flat(smooth["train"]), flat(vel["train"]), flat(smooth["valid"]), flat(vel["valid"]))
        score(model(flat(smooth["test"])), "smoothed rates (centred, reference)", {"seed": "", "alpha": alpha,
              "valid_ll_lfads": "", "valid_ll_baseline": baseline_ll, "baseline": baseline_name, "passes_ll_check": ""})
        for seed in range(0, 6):
            run = RUNS / f"{dataset}_seed{seed}"
            out = run / f"lfads_output_{dataset}.h5"
            if not out.exists():
                continue
            with h5py.File(out, "r") as f:
                factors = {s: f[f"{s}_factors"][()] for s in ["train", "valid", "test"]}
                rates_valid = f["valid_output_params"][()]
            # Posterior sampling saves output_params as per-bin RATES [trials, bins, units]
            # (the predict path applies the reconstruction's compute_means; checked on the
            # files: all positive, mean equal to the data's), not the log-rates the training
            # loss works with.
            ll_lfads = poisson_ll(spikes["valid"], rates_valid)
            passes = ll_lfads > baseline_ll
            log = list(csv.DictReader(open(run / "csv_logs" / "metrics.csv")))
            best = min([r for r in log if r.get("valid/recon_smth")], key=lambda r: float(r["valid/recon_smth"]))
            train_recon = [float(r["train/recon"]) for r in log if r.get("train/recon") and r["epoch"] == best["epoch"]]
            extra = {"seed": seed, "valid_ll_lfads": ll_lfads, "valid_ll_baseline": baseline_ll, "baseline": baseline_name,
                     "passes_ll_check": passes,
                     "kept_epoch": int(float(best["epoch"])), "valid_recon": float(best["valid/recon"]),
                     "train_recon": train_recon[0] if train_recon else ""}
            if not passes:
                rows.append({"dataset": dataset, "readout": "LFADS factors: FAILED the held-out likelihood check (not used)", **extra})
                continue
            model, alpha = select_ridge(flat(factors["train"]), flat(vel["train"]), flat(factors["valid"]), flat(vel["valid"]))
            score(model(flat(factors["test"])), "LFADS factors, after a baseline correction"
                  + (" (seed 0: validation check only)" if seed == 0 else ""),
                  {**extra, "alpha": alpha})
    fields = sorted({k for r in rows for k in r}, key=lambda k: list(rows[0]).index(k) if k in rows[0] else 99)
    with open(OUT_CSV, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    for r in rows:
        print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()})
    print(f"saved {OUT_CSV}")


if __name__ == "__main__":
    main()
