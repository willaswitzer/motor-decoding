"""Dropout-integration impulse-response test (descriptive). Frozen spec: docs/specs/impulse-response-v1.md.

A one-bin +1 z pulse on each unit in turn, at 25/50/75% of each test trial (points whose 1,500-bin
horizon fits before the session ends), tracking ||Δh|| and ||Δy|| against the clean run. τ10 = the
first τ after the mean output-difference curve's peak at which it falls below 10% of the peak
(right-censored at H, entering arithmetic as H). Prediction (fixed before any number): channel-dropout
GRUs decay more slowly than the plain GRU, more so at higher rates. Cached models only.

Usage:  python experiments/impulse_response.py
"""
import json
import math
import time

import numpy as np
import pandas as pd
import torch

import bootstrap
import channel_loss_retrain as R
import dropout_sweep as S
import interpretability as F
import uncertainty_bootstrap as ub
from common import ROOT, start_run

H = 1500
FRACS = (0.25, 0.5, 0.75)
PULSE, SMALL_PULSE, THRESH = 1.0, 0.1, 0.1
SEEDS = [1, 2, 3, 4, 5]
RATES = {"GRU": 0.0, "GRU+dropout0.25": 0.25, "GRU+dropout": 0.5, "GRU+dropout0.75": 0.75, "GRU+dropout0.9": 0.9}
LABELS = list(RATES) + ["GRU+augmented", "untrained GRU"]
F2_NAME = {"GRU": "trained GRU", "GRU+dropout": "GRU+dropout", "untrained GRU": "untrained GRU"}
STATE_TOL, OUT_TOL = 1e-5, 1e-4

CURVES_CSV = ROOT / "results" / "impulse_response_curves.csv"
SUMMARY_CSV = ROOT / "results" / "impulse_response_summary.csv"
DECISION_JSON = ROOT / "results" / "impulse_response_decision.json"
FIGURE = ROOT / "figures" / "impulse_response.png"


# ---------------------------------------------------------------- measurement core (tested)

def injection_points(trial_bins, n_bins, horizon=H, fracs=FRACS):
    """[(trial index, t0)] at the given fractions of each trial, kept only if t0 + horizon < n_bins."""
    pts = []
    for i, b in enumerate(trial_bins):
        for f in fracs:
            t0 = int(b[int(f * (len(b) - 1))])
            if t0 + horizon < n_bins:
                pts.append((i, t0))
    return pts


def response_curves(step, readout, h0, x_seq, pulse=PULSE):
    """Mean-over-units difference curves for a one-bin pulse on each unit in turn.
    step(x [B, N], h [B, Hd]) -> h; readout(h) -> y [B, k]; h0 [P, Hd] state before the pulse bin;
    x_seq [P, T + 1, N] clean inputs from the pulse bin on. Returns (dh [P, T + 1], dy [P, T + 1],
    y_clean [P, T + 1, k], h_clean_last [P, Hd])."""
    P, T1, N = x_seq.shape
    unit = torch.arange(N).repeat(P)                          # perturbed unit of each batch row
    row = torch.arange(P * N)
    hc, hp = h0.clone(), h0.repeat_interleave(N, 0)
    dh, dy, yc_all = torch.zeros(P, T1), torch.zeros(P, T1), []
    with torch.no_grad():
        for t in range(T1):
            xc = x_seq[:, t]
            xp = xc.repeat_interleave(N, 0)
            if t == 0:
                xp = xp.clone()
                xp[row, unit] += pulse                       # one unit per row, this bin only
            hc, hp = step(xc, hc), step(xp, hp)
            yc, yp = readout(hc), readout(hp)
            dh[:, t] = (hp - hc.repeat_interleave(N, 0)).norm(dim=1).view(P, N).mean(1)
            dy[:, t] = (yp - yc.repeat_interleave(N, 0)).norm(dim=1).view(P, N).mean(1)
            yc_all.append(yc)
    return dh.numpy(), dy.numpy(), torch.stack(yc_all, 1).numpy(), hc


def decay_time(curves, frac=THRESH):
    """curves [..., T + 1]. τ = first index at or after the peak where the curve < frac × peak;
    censored (returned as T, the horizon) if none. Returns (tau, censored) arrays."""
    curves = np.asarray(curves, dtype=np.float64)
    T = curves.shape[-1] - 1
    peak_idx = curves.argmax(-1)
    peak = np.take_along_axis(curves, peak_idx[..., None], -1)
    if np.any(peak <= 0):
        raise ValueError("a response curve has no positive peak (clean compared with clean?)")
    after = np.arange(curves.shape[-1]) >= peak_idx[..., None]
    below = (curves < frac * peak) & after
    found = below.any(-1)
    tau = np.where(found, below.argmax(-1), T)
    return tau, ~found


def integrated_time(curves):
    curves = np.asarray(curves, dtype=np.float64)
    return curves.sum(-1) / curves.max(-1)


def implied_tau10(lam, frac=THRESH):
    """τ10 of a single mode |λ|^τ: ln(1/frac) / (−ln |λ|)."""
    lam = abs(lam)
    return math.inf if lam >= 1 else math.log(1 / frac) / (-math.log(lam))


# ---------------------------------------------------------------- models

def load_model(label, seed, d, session, variant):
    """(step, readout, Xz, net, decoder or None)."""
    X = d["X"][variant]
    if label == "untrained GRU":
        net, Xz = F.untrained_gru(X, d["train"], seed)
        m = None
    else:
        m = S.get_model(label, seed, d, session, variant)[0]
        net, Xz = m.net, ((X - m.x_mu) / m.x_sd).astype(np.float32)
    net.eval()

    def step(x, h):
        return net.gru(x[:, None, :], h[None])[1][0]

    def readout(h):
        return net.out(h)
    return step, readout, Xz, net, m


def jacobian_radius(net, h, x):
    """Spectral radius of ∂h'/∂h at (h, x) for one GRU step."""
    f = lambda hh: net.gru(x[None, None, :], hh[None, None, :])[1][0, 0]
    J = torch.autograd.functional.jacobian(f, h, vectorize=True)
    return float(np.abs(np.linalg.eigvals(J.numpy().astype(np.float64))).max())


# ---------------------------------------------------------------- run

def measure(session, d, variant, pts):
    out = {}
    for label in LABELS:
        for s in SEEDS:
            t_start = time.time()
            step, readout, Xz, net, m = load_model(label, s, d, session, variant)
            states = F.gru_states(net, Xz)
            t0s = np.array([t for _, t in pts])
            h0 = torch.from_numpy(states[t0s - 1])
            x_seq = torch.from_numpy(np.stack([Xz[t:t + H + 1] for t in t0s]))
            dh, dy, yc, h_last = response_curves(step, readout, h0, x_seq, PULSE)
            # Reproduction gate: the step path's clean run equals the model's own prediction path.
            state_err = float(np.abs(h_last.numpy() - states[t0s + H]).max())
            if m is not None:
                pred = m.predict(d["X"][variant])
                y_cm = yc * m.y_sd + m.y_mu
                out_err = float(max(np.abs(y_cm[i] - pred[t:t + H + 1]).max() for i, t in enumerate(t0s)))
            else:
                with torch.no_grad():
                    ref = net.out(torch.from_numpy(states)).numpy()
                out_err = float(max(np.abs(yc[i] - ref[t:t + H + 1]).max() for i, t in enumerate(t0s)))
            if state_err > STATE_TOL or out_err > OUT_TOL:
                raise SystemExit(f"REPRODUCTION FAILED {variant} {label} seed {s}: state {state_err}, output {out_err}")
            # Jacobian spectral radius at each injection point, (h_t0, x_t0+1).
            radii = [jacobian_radius(net, torch.from_numpy(states[t]), torch.from_numpy(Xz[t + 1])) for t in t0s]
            small = None
            if s == 1:                                     # linearity check, seed 1 only
                small = response_curves(step, readout, h0, x_seq, SMALL_PULSE)[1]
            peak_cm = float(dy.mean(0).max() * np.linalg.norm(m.y_sd)) if m is not None else None
            out[(label, s)] = {"dh": dh, "dy": dy, "dy_small": small, "radii": radii, "state_err": state_err,
                               "out_err": out_err, "peak_cm_s": peak_cm}
            print(f"  {variant[:7]} {label:16s} seed {s}: τ10 {decay_time(dy.mean(0))[0]} "
                  f"(state err {state_err:.1e}, out err {out_err:.1e}; {time.time() - t_start:.0f} s)", flush=True)
    return out


def f2_lambda(f2, variant, label, seed):
    name = F2_NAME.get(label)
    if name is None:
        return None
    g = f2[(f2.variant == variant) & (f2.model == name) & (f2.seed == seed) & (f2.status == "accepted")]
    if len(g) == 0:
        return None
    fixed = g[g.nearest_to_test_mean == True]                 # noqa: E712
    row = fixed.iloc[0] if len(fixed) else g.loc[g.distance_to_test_mean.idxmin()]
    return float(row.max_abs_eig), str(row.kind)


def decide(boot_tau, point_tau, censored):
    """Parts A and B (spec). boot_tau[label][seed] -> [B]; point_tau[label][seed] -> τ10 (lower bound if censored)."""
    res = {"part_A": {}, "plain_censored_seeds": int(sum(censored["GRU"][s] for s in SEEDS))}
    for label, rate in RATES.items():
        if label == "GRU":
            continue
        diffs = np.array([point_tau[label][s] - point_tau["GRU"][s] for s in SEEDS], dtype=float)
        boot = np.mean([boot_tau[label][s] - boot_tau["GRU"][s] for s in SEEDS], axis=0)
        lo, hi = bootstrap.percentile_ci(boot)
        se = diffs.std(ddof=1) / math.sqrt(len(diffs))
        res["part_A"][label] = {"rate": rate, "paired_diffs": diffs.tolist(), "mean_diff": float(diffs.mean()),
                                "two_se": float(2 * se), "trial_ci": [lo, hi],
                                "censored_dropout_seeds": int(sum(censored[label][s] for s in SEEDS)),
                                "passes": bool(lo > 0 and diffs.mean() > 2 * se)}
    x = np.array(list(RATES.values()))
    labels = list(RATES)
    seed_mean = np.array([np.mean([point_tau[l][s] for s in SEEDS]) for l in labels])
    slope = float(np.polyfit(x, seed_mean, 1)[0])
    boot_means = np.stack([np.mean([boot_tau[l][s] for s in SEEDS], axis=0) for l in labels])     # [5, B]
    boot_slopes = np.polyfit(x, boot_means, 1)[0]
    lo, hi = bootstrap.percentile_ci(boot_slopes)
    seed_slopes = np.array([np.polyfit(x, [point_tau[l][s] for l in labels], 1)[0] for s in SEEDS])
    se_b = seed_slopes.std(ddof=1) / math.sqrt(len(seed_slopes))
    res["part_B"] = {"slope_bins_per_unit_rate": slope, "trial_ci": [lo, hi], "seed_slopes": seed_slopes.tolist(),
                     "mean_seed_slope": float(seed_slopes.mean()), "two_se": float(2 * se_b),
                     "passes": bool(lo > 0 and seed_slopes.mean() > 2 * se_b)}
    a_all = all(v["passes"] for v in res["part_A"].values())
    a_any = any(v["passes"] for v in res["part_A"].values())
    b = res["part_B"]["passes"]
    if res["plain_censored_seeds"] >= 2:
        reading = "inconclusive"
    elif a_all and b:
        reading = "supported"
    elif a_any or b:
        reading = "partly supported"
    else:
        reading = "not supported"
    res["part_A_holds"], res["reading"] = a_all, reading
    return res


def main():
    start_run([CURVES_CSV, SUMMARY_CSV, DECISION_JSON, FIGURE])
    t0 = time.time()
    from data import get_session, list_sessions
    session = get_session(list_sessions().path[0])
    d = R.setup(session)
    trials = ub.TestTrials(session, d["test"])
    trial_bins = trials.bins(np.ones(len(d["y"]), bool))
    pts = injection_points(trial_bins, len(d["y"]))
    trial_of = np.array([i for i, _ in pts])
    used_trials = np.unique(trial_of)
    print(f"{len(pts)} injection points from {len(used_trials)} of {len(trial_bins)} test trials", flush=True)
    counts = bootstrap.resample_counts(len(used_trials), bootstrap.N_RESAMPLES)              # [B, trials]
    weights = counts[:, np.searchsorted(used_trials, trial_of)]                                # [B, P]
    f2 = pd.read_csv(ROOT / "results" / "interpretability_fixed_points_v2.csv")
    curve_rows, summary_rows, decisions = [], [], {}
    for variant in [S.ALL, S.RULE13]:
        res = measure(session, d, variant, pts)
        point_tau, censored, boot_tau = {}, {}, {}
        for (label, s), r in res.items():
            mean_dy, mean_dh = r["dy"].mean(0), r["dh"].mean(0)
            tau, cens = decay_time(mean_dy)
            tau_h, cens_h = decay_time(mean_dh)
            tau50, cens50 = decay_time(mean_dy, 0.5)
            bcurves = (weights @ r["dy"]) / weights.sum(1, keepdims=True)
            btau, _ = decay_time(bcurves)
            point_tau.setdefault(label, {})[s] = int(tau)
            censored.setdefault(label, {})[s] = bool(cens)
            boot_tau.setdefault(label, {})[s] = btau.astype(float)
            lam = f2_lambda(f2, variant, label, s)
            radius = float(np.median(r["radii"]))
            small_tau = small_cens = None
            if r["dy_small"] is not None:
                small_tau, small_cens = decay_time(r["dy_small"].mean(0))
            summary_rows.append({
                "variant": variant, "model": label, "seed": s, "n_points": len(pts),
                "tau10_output": int(tau), "tau10_output_censored": bool(cens),
                "tau10_output_trial_ci": json.dumps(bootstrap.percentile_ci(btau)),
                "tau10_state": int(tau_h), "tau10_state_censored": bool(cens_h),
                "tau50_output": int(tau50), "tau50_output_censored": bool(cens50),
                "integrated_time_output": float(integrated_time(mean_dy)),
                "peak_output_z": float(mean_dy.max()), "peak_output_cm_s_approx": r["peak_cm_s"],
                "peak_state": float(mean_dh.max()),
                "tau10_output_small_pulse": None if small_tau is None else int(small_tau),
                "tau10_output_small_pulse_censored": None if small_cens is None else bool(small_cens),
                "f2_max_abs_eig": None if lam is None else lam[0], "f2_point_kind": None if lam is None else lam[1],
                "f2_timescale_bins": None if lam is None else (1 / (1 - lam[0]) if lam[0] < 1 else math.inf),
                "f2_implied_tau10": None if lam is None else implied_tau10(lam[0]),
                "jacobian_radius_median": radius,
                "jacobian_radius_q25": float(np.percentile(r["radii"], 25)),
                "jacobian_radius_q75": float(np.percentile(r["radii"], 75)),
                "jacobian_implied_tau10": implied_tau10(radius),
                "reproduction_state_err": r["state_err"], "reproduction_output_err": r["out_err"]})
            for tt in range(0, H + 1):
                if tt <= 100 or tt % 10 == 0:
                    curve_rows.append({"variant": variant, "model": label, "seed": s, "tau": tt,
                                       "mean_dy": float(mean_dy[tt]), "mean_dh": float(mean_dh[tt])})
        decisions[variant] = decide(boot_tau, point_tau, censored)
        decisions[variant]["point_tau10"] = point_tau
        decisions[variant]["censored"] = censored
        print(f"  {variant}: reading {decisions[variant]['reading']}", flush=True)
    out = {"deciding_variant": S.ALL, "reading": decisions[S.ALL]["reading"],
           "rule13_reading": decisions[S.RULE13]["reading"], "n_points": len(pts),
           "n_trials_used": int(len(used_trials)), "horizon": H, "variants": decisions}
    pd.DataFrame(curve_rows).to_csv(CURVES_CSV, index=False)
    pd.DataFrame(summary_rows).to_csv(SUMMARY_CSV, index=False)
    DECISION_JSON.write_text(json.dumps(out, indent=2, default=float) + "\n")
    figure(pd.DataFrame(curve_rows), pd.DataFrame(summary_rows))
    print(f"saved outputs ({time.time() - t0:.0f} s)")


def figure(curves, summary):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import figure_style as style
    style.apply()
    colors = dict(zip(LABELS, ["#8a8984", "#9cc3ef", "#2a78d6", "#1a4f99", "#0b2a57", "#eb6834", "#c9c8c3"]))
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.6))
    g = curves[curves.variant == S.ALL]
    for label in LABELS:
        h = g[g.model == label]
        m = h.groupby("tau").mean_dy.mean()
        axes[0].plot(m.index, m.values / m.values.max(), color=colors[label], label=label, lw=1.4)
        m = h.groupby("tau").mean_dh.mean()
        axes[1].plot(m.index, m.values / m.values.max(), color=colors[label], lw=1.4)
    for ax, name in [(axes[0], "output"), (axes[1], "hidden state")]:
        ax.axhline(THRESH, color=style.MUTED, lw=0.8, ls="--")
        ax.set_xscale("symlog", linthresh=10)
        ax.set_xlabel("bins after the pulse (20 ms)")
        ax.set_ylabel(f"mean |Δ {name}| / peak")
        ax.set_title(f"Impulse response: {name}")
    axes[0].legend(fontsize=6)
    s = summary[summary.variant == S.ALL]
    for i, label in enumerate(LABELS):
        v = s[s.model == label]
        axes[2].scatter(np.full(len(v), i) + np.linspace(-0.15, 0.15, len(v)), v.tau10_output, color=colors[label], s=18,
                        marker="o")
        cens = v[v.tau10_output_censored]
        axes[2].scatter(np.full(len(cens), i), cens.tau10_output, color="k", marker="^", s=20)
    axes[2].set_xticks(range(len(LABELS)))
    axes[2].set_xticklabels(LABELS, rotation=45, ha="right", fontsize=7)
    axes[2].set_yscale("log")
    axes[2].set_ylabel("τ10, output (bins; ▲ censored)")
    axes[2].set_title("Decay time per seed")
    fig.suptitle("Impulse response (monkey M, day 0; descriptive)", x=0.01, ha="left")
    fig.savefig(FIGURE)


if __name__ == "__main__":
    main()
