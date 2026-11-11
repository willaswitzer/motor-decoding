"""Dropout mechanism: does channel dropout spread reliance across input units? (descriptive)
Frozen spec: docs/specs/dropout-mechanism-v1.md. Cached models only (the impulse test's 70 GRUs).

Per unit u: s_u = mean over test-trial bins of ||dŷ_t / dc_u|| (cm/s per z), where c_u is a constant
offset on unit u's z-scored input from the warm-start window on (central difference, ε = 0.01).
Concentration: participation ratio PR = (Σ s)² / Σ s² and the top-10 share. Prediction (fixed before
any number): channel-dropout GRUs have a higher PR than the plain GRU, rising with the rate.

Usage:  python experiments/dropout_mechanism.py
"""
import json
import math
import time

import numpy as np
import pandas as pd
import torch
from scipy import stats as sps

import bootstrap
import channel_loss_retrain as R
import dropout_sweep as S
import impulse_response as I
import uncertainty_bootstrap as ub
from common import ROOT, start_run

EPS, EPS_CHECK, LIN_TOL = 0.01, 0.003, 0.02
SEEDS = [1, 2, 3, 4, 5]
RATES = I.RATES
LABELS = I.LABELS
TRAINED = [l for l in LABELS if l != "untrained GRU"]
BLOCK = 1000
OUT_TOL = 1e-4

SENS_CSV = ROOT / "results" / "dropout_mechanism_sensitivity.csv"
SUMMARY_CSV = ROOT / "results" / "dropout_mechanism_summary.csv"
DECISION_JSON = ROOT / "results" / "dropout_mechanism_decision.json"
FIGURE = ROOT / "figures" / "dropout_mechanism.png"


# ---------------------------------------------------------------- core (tested)

def participation_ratio(s):
    s = np.asarray(s, dtype=np.float64)
    return float(s.sum(-1) ** 2 / (s ** 2).sum(-1)) if s.ndim == 1 else s.sum(-1) ** 2 / (s ** 2).sum(-1)


def top_share(s, k=10):
    s = np.sort(np.asarray(s, dtype=np.float64), axis=-1)[..., ::-1]
    return s[..., :k].sum(-1) / s.sum(-1)


def per_trial_sums(dnorm, trial_of_bin):
    """dnorm [N, L] per-bin sensitivity norms; trial_of_bin [L] trial index or -1 (not scored).
    Returns (sums [N, n_trials], counts [n_trials]) so s_u = sums.sum(1) / counts.sum()."""
    n_trials = int(trial_of_bin.max()) + 1
    sums = np.zeros((dnorm.shape[0], n_trials))
    counts = np.zeros(n_trials)
    for k in range(n_trials):
        m = trial_of_bin == k
        sums[:, k] = dnorm[:, m].sum(1)
        counts[k] = m.sum()
    return sums, counts


def offset_sensitivity(seq_run, x, h0, eps, scale):
    """seq_run(x [L, N], offs [B, 1, N], h0 [B, Hd]) -> y [B, L, k] for inputs x + offs (built block by
    block, so the offset batch is never materialized over all bins). x [L, N] clean z inputs; h0 [Hd].
    Returns (dnorm [N, L] = ||(y(+ε e_u) − y(−ε e_u)) / 2ε|| per bin, y_clean [L, k]);
    `scale` [k] converts the output to cm/s (ones for z units)."""
    L, N = x.shape
    offs = torch.zeros(2 * N + 1, 1, N)
    offs[torch.arange(N), 0, torch.arange(N)] = eps
    offs[N + torch.arange(N), 0, torch.arange(N)] = -eps
    y = seq_run(x, offs, h0[None].repeat(2 * N + 1, 1)) * scale    # one unit offset per row, all bins
    d = (y[:N] - y[N:2 * N]) / (2 * eps)                         # [N, L, k]
    return d.norm(dim=-1).numpy(), y[-1].numpy()


def gru_seq_run(net):
    def run(x, offs, h0):
        out, h = [], h0[None].contiguous()
        with torch.no_grad():
            for s in range(0, x.shape[0], BLOCK):
                z, h = net.gru(x[None, s:s + BLOCK] + offs, h)
                out.append(net.out(z))
        return torch.cat(out, 1)
    return run


def functional_step(net):
    """The GRU step as an explicit function (PyTorch's GRU equations), for autograd over x."""
    W_ih, W_hh = net.gru.weight_ih_l0, net.gru.weight_hh_l0
    b_ih, b_hh = net.gru.bias_ih_l0, net.gru.bias_hh_l0
    W_o, b_o = net.out.weight, net.out.bias

    def f(x, h):
        gi, gh = W_ih @ x + b_ih, W_hh @ h + b_hh
        H = h.shape[0]
        r = torch.sigmoid(gi[:H] + gh[:H])
        z = torch.sigmoid(gi[H:2 * H] + gh[H:2 * H])
        n = torch.tanh(gi[2 * H:] + r * gh[2 * H:])
        return W_o @ ((1 - z) * n + z * h) + b_o
    return f


# ---------------------------------------------------------------- per model

def measure_model(label, seed, d, session, variant, s0, end, trial_of_bin, eps=EPS):
    step, readout, Xz, net, m = I.load_model(label, seed, d, session, variant)
    states = I.F.gru_states(net, Xz)
    scale = torch.from_numpy(m.y_sd.astype(np.float32)) if m is not None else torch.ones(2)
    x = torch.from_numpy(Xz[s0:end + 1])
    h0 = torch.from_numpy(states[s0 - 1])
    dnorm, y_clean = offset_sensitivity(gru_seq_run(net), x, h0, eps, scale)
    # Reproduction gate: the clean batched row equals the model's own prediction path.
    if m is not None:
        pred = m.predict(d["X"][variant])[s0:end + 1]
        err = float(np.abs(y_clean + m.y_mu - pred).max())
    else:
        with torch.no_grad():
            err = float(np.abs(y_clean - net.out(torch.from_numpy(states[s0:end + 1])).numpy()).max())
    if err > OUT_TOL:
        raise SystemExit(f"REPRODUCTION FAILED {variant} {label} seed {seed}: {err}")
    sums, counts = per_trial_sums(dnorm, trial_of_bin)
    # Instantaneous sensitivity: ||dŷ_t / dx_{u,t}|| at each scored bin, via the functional step.
    f = functional_step(net)
    bins = np.flatnonzero(trial_of_bin >= 0) + s0
    hs = torch.from_numpy(states[bins - 1])
    xs = torch.from_numpy(Xz[bins])
    with torch.no_grad():
        f_err = float((torch.func.vmap(f)(xs[:200], hs[:200]) -
                       net.out(torch.from_numpy(states[bins[:200]]))).abs().max())
    if f_err > 1e-5:
        raise SystemExit(f"FUNCTIONAL STEP MISMATCH {variant} {label} seed {seed}: {f_err}")
    J = torch.cat([torch.func.vmap(torch.func.jacrev(f, argnums=0))(xs[i:i + 500], hs[i:i + 500]).detach()
                   for i in range(0, len(bins), 500)])                     # [bins, 2, N]
    inst = (J * scale[None, :, None]).norm(dim=1).numpy().T                 # [N, bins]
    inst_sums, _ = per_trial_sums(inst, trial_of_bin[trial_of_bin >= 0])
    dead = np.abs(-((m.x_mu / m.x_sd) if m is not None else
                    (d["X"][variant][d["train"]].mean(0) / (d["X"][variant][d["train"]].std(0) + 1e-6))))
    return {"sums": sums, "counts": counts, "inst_sums": inst_sums, "dead": dead, "repro_err": err, "step_err": f_err}


def decide(boot_pr, point_pr):
    res = {"part_A": {}}
    for label, rate in RATES.items():
        if label == "GRU":
            continue
        diffs = np.array([point_pr[label][s] - point_pr["GRU"][s] for s in SEEDS])
        boot = np.mean([boot_pr[label][s] - boot_pr["GRU"][s] for s in SEEDS], axis=0)
        lo, hi = bootstrap.percentile_ci(boot)
        se = diffs.std(ddof=1) / math.sqrt(len(diffs))
        res["part_A"][label] = {"rate": rate, "paired_diffs": diffs.tolist(), "mean_diff": float(diffs.mean()),
                                "two_se": float(2 * se), "trial_ci": [lo, hi],
                                "passes": bool(diffs.mean() > 2 * se and lo > 0)}
    x = np.array(list(RATES.values()))
    labels = list(RATES)
    seed_mean = np.array([np.mean([point_pr[l][s] for s in SEEDS]) for l in labels])
    boot_means = np.stack([np.mean([boot_pr[l][s] for s in SEEDS], axis=0) for l in labels])
    lo, hi = bootstrap.percentile_ci(np.polyfit(x, boot_means, 1)[0])
    seed_slopes = np.array([np.polyfit(x, [point_pr[l][s] for l in labels], 1)[0] for s in SEEDS])
    se_b = seed_slopes.std(ddof=1) / math.sqrt(len(seed_slopes))
    res["part_B"] = {"slope_pr_per_unit_rate": float(np.polyfit(x, seed_mean, 1)[0]), "trial_ci": [lo, hi],
                     "seed_slopes": seed_slopes.tolist(), "mean_seed_slope": float(seed_slopes.mean()),
                     "two_se": float(2 * se_b), "passes": bool(lo > 0 and seed_slopes.mean() > 2 * se_b)}
    a_all = all(v["passes"] for v in res["part_A"].values())
    a_any = any(v["passes"] for v in res["part_A"].values())
    b = res["part_B"]["passes"]
    res["reading"] = "supported" if (a_all and b) else "partly supported" if (a_any or b) else "not supported"
    return res


def spearman_ci(x, y, n_boot=bootstrap.N_RESAMPLES, seed=0):
    x, y = np.asarray(x), np.asarray(y)
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n_boot):
        i = rng.integers(0, len(x), len(x))
        if len(np.unique(x[i])) > 2 and len(np.unique(y[i])) > 2:
            vals.append(sps.spearmanr(x[i], y[i])[0])
    lo, hi = bootstrap.percentile_ci(np.array(vals))
    return float(sps.spearmanr(x, y)[0]), [lo, hi], n_boot - len(vals)


def main():
    start_run([SENS_CSV, SUMMARY_CSV, DECISION_JSON, FIGURE])
    t0 = time.time()
    from data import get_session, list_sessions
    session = get_session(list_sessions().path[0])
    d = R.setup(session)
    score = R.Scorer(session, d)
    s0, end = score.s0, int(np.flatnonzero(d["test"])[-1])
    trials = ub.TestTrials(session, d["test"])
    trial_of_bin = np.full(end + 1 - s0, -1)
    for k, b in enumerate(trials.bins(np.ones(len(d["y"]), bool))):
        trial_of_bin[np.asarray(b) - s0] = k
    n_trials = int(trial_of_bin.max()) + 1
    counts_b = bootstrap.resample_counts(n_trials, bootstrap.N_RESAMPLES)
    kept = pd.read_csv(S.DRAWS_CSV)
    kept = kept[(kept.condition == "zeroed") & (kept.loss_frac == 0.5)].groupby(["variant", "decoder", "seed"]).kept.mean()
    sens_rows, summary_rows, decisions = [], [], {}
    for variant in [S.ALL, S.RULE13]:
        point_pr, boot_pr, link = {}, {}, []
        for label in LABELS:
            for s in SEEDS:
                t1 = time.time()
                r = measure_model(label, s, d, session, variant, s0, end, trial_of_bin)
                if s == 1:                                         # linearity gate
                    r2 = measure_model(label, s, d, session, variant, s0, end, trial_of_bin, eps=EPS_CHECK)
                    a, b = r["sums"].sum(1), r2["sums"].sum(1)
                    rel = float(np.median(np.abs(a - b) / np.abs(a)))
                    if rel > LIN_TOL:
                        raise SystemExit(f"LINEARITY GATE FAILED {variant} {label}: median rel diff {rel}")
                s_u = r["sums"].sum(1) / r["counts"].sum()
                inst_u = r["inst_sums"].sum(1) / r["counts"].sum()
                dead_u = s_u * r["dead"]
                boot_s = (counts_b @ r["sums"].T) / (counts_b @ r["counts"])[:, None]      # [B, N]
                boot = participation_ratio(boot_s)
                pr = participation_ratio(s_u)
                point_pr.setdefault(label, {})[s] = pr
                boot_pr.setdefault(label, {})[s] = boot
                k = kept.get((variant, label, s)) if label != "untrained GRU" else None
                if k is not None:
                    link.append((label, s, pr, float(top_share(s_u)), float(k)))
                summary_rows.append({
                    "variant": variant, "model": label, "seed": s, "n_units": len(s_u),
                    "pr": pr, "pr_over_n": pr / len(s_u), "pr_trial_ci": json.dumps(bootstrap.percentile_ci(boot)),
                    "top10_share": float(top_share(s_u)),
                    "pr_instantaneous": participation_ratio(inst_u), "top10_instantaneous": float(top_share(inst_u)),
                    "pr_dead_weighted": participation_ratio(dead_u), "top10_dead_weighted": float(top_share(dead_u)),
                    "mean_sensitivity": float(s_u.mean()), "kept_50_zeroed": k,
                    "reproduction_err": r["repro_err"], "functional_step_err": r["step_err"]})
                sens_rows += [{"variant": variant, "model": label, "seed": s, "unit": int(u), "s_offset": float(s_u[i]),
                               "s_instantaneous": float(inst_u[i]), "s_dead_weighted": float(dead_u[i])}
                              for i, u in enumerate(d["pools"][variant])]
                print(f"  {variant[:7]} {label:16s} seed {s}: done ({time.time() - t1:.0f} s)", flush=True)
        dec = decide(boot_pr, point_pr)
        _, _, pr_vals, top_vals, kept_vals = zip(*link)
        dec["link_pr_vs_kept"] = dict(zip(["spearman", "ci", "dropped"], spearman_ci(pr_vals, kept_vals)))
        dec["link_top10_vs_kept"] = dict(zip(["spearman", "ci", "dropped"], spearman_ci(top_vals, kept_vals)))
        dec["n_link_points"] = len(link)
        dec["point_pr"] = point_pr
        decisions[variant] = dec
        print(f"  {variant}: reading {dec['reading']}", flush=True)
    out = {"deciding_variant": S.ALL, "reading": decisions[S.ALL]["reading"],
           "rule13_reading": decisions[S.RULE13]["reading"], "eps": EPS, "n_trials": n_trials, "variants": decisions}
    pd.DataFrame(sens_rows).to_csv(SENS_CSV, index=False)
    pd.DataFrame(summary_rows).to_csv(SUMMARY_CSV, index=False)
    DECISION_JSON.write_text(json.dumps(out, indent=2, default=float) + "\n")
    figure(pd.DataFrame(summary_rows), pd.DataFrame(sens_rows))
    print(f"saved outputs ({time.time() - t0:.0f} s)")


def figure(summary, sens):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import figure_style as style
    style.apply()
    colors = dict(zip(LABELS, ["#8a8984", "#9cc3ef", "#2a78d6", "#1a4f99", "#0b2a57", "#eb6834", "#c9c8c3"]))
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.6))
    s = summary[summary.variant == S.ALL]
    for i, label in enumerate(LABELS):
        v = s[s.model == label]
        axes[0].scatter(np.full(len(v), i) + np.linspace(-0.15, 0.15, len(v)), v.pr_over_n, color=colors[label], s=18)
    axes[0].set_xticks(range(len(LABELS)))
    axes[0].set_xticklabels(LABELS, rotation=45, ha="right", fontsize=7)
    axes[0].set_ylabel("participation ratio / N")
    axes[0].set_title("Spread of reliance across units")
    g = sens[(sens.variant == S.ALL) & (sens.seed == 1)]
    for label in LABELS:
        v = np.sort(g[g.model == label].s_offset.values)[::-1]
        axes[1].plot(np.arange(1, len(v) + 1), v / v.sum(), color=colors[label], label=label, lw=1.3)
    axes[1].set_xscale("log")
    axes[1].set_xlabel("unit rank")
    axes[1].set_ylabel("share of total sensitivity (seed 1)")
    axes[1].set_title("Sensitivity by unit rank")
    axes[1].legend(fontsize=6)
    t = s[s.model != "untrained GRU"]
    for label in TRAINED:
        v = t[t.model == label]
        axes[2].scatter(v.pr_over_n, v.kept_50_zeroed, color=colors[label], s=18, label=label)
    axes[2].set_xlabel("participation ratio / N")
    axes[2].set_ylabel("kept fraction, 50% zeroed")
    axes[2].set_title("Spread vs robustness (descriptive)")
    fig.suptitle("Dropout mechanism (monkey M, day 0; descriptive)", x=0.01, ha="left")
    fig.savefig(FIGURE)


if __name__ == "__main__":
    main()
