"""Figures 1-4 for the write-up, drawn only from committed results files (nothing is trained
or re-scored; no verdicts). Shared style: experiments/figure_style.py.

  Figure 1 (A, decoders): monkey M whole-session R² (blocked CV, trial CIs) and per-fold R²
            on M, C and T.                   results/blocked_cv_bootstrap.csv, blocked_cv_summary.csv, replication.csv
  Figure 2 (B, dynamics): cumulative PCA variance, jPCA rotational share vs TME surrogates,
            target decoding over time.        results/experiment_b_dynamics.csv, experiment_b_timecourse.csv
  Figure 3 (C, area 2): bump vs reach classification and the reach-to-bump transfer.
                                              results/experiment_c_area2.csv
  Figure 4 (D, channel loss): kept fraction vs random zeroed loss (monkey M) and H1's
            kept-fraction differences vs Kalman on M, C and T.
                                              results/channel_loss_random_draws.csv, channel_loss_random_h1.csv, replication.csv

Usage:  python experiments/paper_figures.py [--out DIR]     # default figures/
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

import figure_style as st

REPO = Path(__file__).resolve().parent.parent
RES = REPO / "results"
DECODERS = ["GRU", "Transformer", "Wiener", "Kalman"]
TEMPLATE = "Template (fair, go cue)"


def replication_folds(monkey, variant="all units"):
    d = pd.read_csv(RES / "replication.csv")
    d = d[(d.monkey == monkey) & (d.variant == variant) & d.quantity.str.startswith("blocked CV fold")]
    return {int(q.split()[3]): json.loads(n) for q, n in zip(d.quantity, d.note)}


def fold_lines(ax, folds, title):
    x = sorted(folds)
    ends = []
    for name in DECODERS:
        y = [folds[f][name] for f in x]
        ax.plot(x, y, "-o", color=st.color(name), ms=4, zorder=3)
        ends.append((name, x[-1], y[-1]))
    st.end_labels(ax, ends, gap=0.045)
    ax.set_xticks(x)
    ax.set_xlim(0.7, 5.3 + 1.1)
    ax.set_xlabel("Blocked-CV fold")
    ax.set_title(title)


def figure1(out):
    fig, axes = st.new(4, width=10, height=2.8, gridspec_kw={"width_ratios": [1.25, 1, 1, 1]})
    b = pd.read_csv(RES / "blocked_cv_bootstrap.csv")
    b = b[b.quantity == "r2"]
    ax = axes[0]
    names = DECODERS + [TEMPLATE]
    for g, subset in enumerate(["all", "moving_above_10cms"]):
        for i, name in enumerate(names):
            r = b[(b.name == name) & (b.subset == subset)].iloc[0]
            x = g * 6 + i
            st.dot_ci(ax, x, r.point, r.ci_low, r.ci_high, st.color(name) if name != TEMPLATE else st.NEUTRAL)
    ax.set_xticks([2, 8])
    ax.set_xticklabels(["All bins", "Speed > 10 cm/s"])
    ax.set_ylim(0.15, 0.9)
    ax.set_ylabel("Test R² (whole session)")
    ax.set_title("Monkey M: blocked CV, 182 trials")
    handles = [ax.plot([], [], "o", color=st.color(n))[0] for n in DECODERS] + [ax.plot([], [], "o", color=st.NEUTRAL)[0]]
    ax.legend(handles, DECODERS + ["Task template"], loc="lower left", ncol=1, fontsize=7, handletextpad=0.2)
    st.panel_label(ax, "a")

    s = pd.read_csv(RES / "blocked_cv_summary.csv")
    s = s[(s.fold != "pooled") & (s.subset == "all")]
    m_folds = {int(f): g.groupby("decoder").r2.mean().to_dict() for f, g in s.groupby("fold")}
    for ax, folds, title, letter in [(axes[1], m_folds, "Monkey M (100 units: M1 + PMd)", "b"),
                                     (axes[2], replication_folds("sub-C"), "Monkey C (68 M1)", "c"),
                                     (axes[3], replication_folds("sub-T"), "Monkey T (4 M1, 53 PMd)", "d")]:
        fold_lines(ax, folds, title)
        ax.set_ylim(0.2, 0.85)
        st.panel_label(ax, letter)
    axes[1].set_ylabel("Test R² (seed mean)")
    st.footer(fig, "Offline decoding of cursor velocity, one session per monkey. (a) Points: pooled R² over every rewarded trial, "
              "each scored by the fold model that held it out; bars: 95% trial-bootstrap CI (conditional on the fold models). "
              "(b-d) Deep decoders: mean of seeds 1-5. Both deep decoders beat both linear decoders in every fold on all three "
              "monkeys; without duplicate units (rule 13) the same holds in every fold (C 59 units, T 53).")
    fig.tight_layout(w_pad=2.2)
    fig.savefig(out / "fig1_decoders.png")


def cumulative(detail):
    return [float(v) for v in detail.split(";")[0].replace("cumulative", "").split()]


def figure2(out):
    fig, axes = st.new(3, width=10, height=2.8, gridspec_kw={"width_ratios": [1, 1.1, 1.6]})
    d = pd.read_csv(RES / "experiment_b_dynamics.csv")
    ax = axes[0]
    ends = []
    for unit_set, label in [("all", "All units"), ("M1", "M1"), ("PMd", "PMd")]:
        r = d[(d.analysis == "B1") & (d.unit_set == unit_set)].iloc[0]
        y = cumulative(r.detail)
        ax.plot(range(1, 11), y, "-o", ms=3.5, color=st.AREA[unit_set])
        ends.append((f"{label} ({r.n_units})", 10, y[-1]))
    st.end_labels(ax, ends, gap=0.06)
    ax.set_xlim(0.5, 13.8)
    ax.set_ylim(0, 1)
    ax.set_xticks([1, 5, 10])
    ax.set_xlabel("Principal components")
    ax.set_ylabel("Cumulative variance explained")
    ax.set_title("Dimensionality")
    st.panel_label(ax, "a")

    ax = axes[1]
    sets = [("all", "All", "all"), ("M1", "M1", "M1"), ("PMd", "PMd", "PMd"), ("PMd without duplicates", "PMd\nno dup.", "PMd")]
    for i, (unit_set, label, area) in enumerate(sets):
        r = d[(d.analysis == "B2") & (d.unit_set == unit_set) & (d.quantity == "rotational_share")].iloc[0]
        med = float(r.detail.split("median ")[1].split(",")[0])
        p95 = float(r.detail.split("95th pct ")[1].split(";")[0])
        pct = r.detail.split("exceeds ")[1].split("%")[0]
        ax.plot([i, i], [med, p95], color=st.NEUTRAL, lw=6, solid_capstyle="butt", alpha=0.45, zorder=2)
        ax.plot([i - 0.18, i + 0.18], [med, med], color=st.NEUTRAL, lw=1.2, zorder=2)
        ax.plot([i], [float(r.value)], "o", ms=6.5, color=st.AREA[area], zorder=3)
        ax.annotate(f"{float(pct):.0f}%", (i, float(r.value)), xytext=(0, 7), textcoords="offset points", ha="center",
                    fontsize=7, color=st.INK_2)
    ax.set_xticks(range(len(sets)))
    ax.set_xticklabels([s[1] for s in sets])
    ax.set_ylim(0.3, 1.0)
    ax.set_ylabel("Rotational share (jPCA)")
    ax.set_title("Rotations vs TME surrogates")
    st.panel_label(ax, "b")

    t = pd.read_csv(RES / "experiment_b_timecourse.csv")
    t = t[t.alignment == "target_onset"]
    ax = axes[2]
    lines = [("all units", "All units", st.AREA["all"], "-"),
             ("M1 at equal rate (thinned in window)", "M1, equal rate", st.AREA["M1"], "-"),
             ("PMd at equal rate (thinned in window)", "PMd, equal rate", st.AREA["PMd"], "-"),
             ("cursor-velocity control", "Cursor-velocity control", st.NEUTRAL, "--")]
    ends = []
    for unit_set, label, c, ls in lines:
        g = t[t.unit_set == unit_set].sort_values("window_start_ms")
        x = g.window_start_ms + 50          # window centre (100 ms windows)
        if unit_set == "all units":
            ax.fill_between(x, g.ci_low, g.ci_high, color=c, alpha=0.15, lw=0)
        ax.plot(x, g.accuracy, ls, color=c, lw=1.8)
        ends.append((label, x.iloc[-1], g.accuracy.iloc[-1]))
    st.end_labels(ax, ends, gap=0.035)
    xmax = t.window_start_ms.max() + 50
    chance = t.chance.iloc[0]
    ax.axhline(chance, color=st.MUTED, lw=0.8, ls=":")
    ax.annotate("chance", (xmax + 10, chance), xytext=(5, 0), textcoords="offset points", va="center",
                fontsize=7, color=st.MUTED)
    ax.axvline(0, color=st.MUTED, lw=0.8)
    ax.set_xlim(t.window_start_ms.min() + 30, xmax + 330)
    ax.set_xlabel("Time from target onset (ms, window centre)")
    ax.set_ylabel("Target decoding accuracy")
    ax.set_title("Target information during the delay")
    st.panel_label(ax, "c")
    st.footer(fig, "Monkey M, day 0, condition-averaged training trials (a, b) or every rewarded trial (c). (b) Points: real data; "
                   "gray bar: TME surrogate median to 95th percentile (100 surrogates); label: share of surrogates the real value "
                   "exceeds. Rule 13: PMd 0.54 (70%) with all units vs 0.63 (95%) without duplicates; all units 0.86 either way. "
                   "(c) 100 ms windows, logistic decoding; band: 95% trial-bootstrap CI for all units. Descriptive, no verdicts.")
    fig.tight_layout(w_pad=2.2)
    fig.savefig(out / "fig2_dynamics.png")


def figure3(out):
    fig, axes = st.new(2, width=7.6, height=2.8, gridspec_kw={"width_ratios": [1.3, 1]})
    d = pd.read_csv(RES / "experiment_c_area2.csv")
    d = d[d.part.isin(["1", "2"])].assign(value=lambda f: pd.to_numeric(f.value, errors="coerce"))
    row = lambda text: d[d.quantity == text].iloc[0]
    ax = axes[0]
    measures = [("neural [onset, +100 ms)", "Neural,\nafter onset", st.AREA["all"]),
                ("context control: neural [onset - 100 ms, onset)", "Neural,\nbefore onset", st.INK_2),
                ("kinematic control [onset, +100 ms)", "Kinematics\nonly", st.NEUTRAL)]
    for i, (m, label, c) in enumerate(measures):
        for j, (prefix, marker) in enumerate([("all trials", "o"), ("kinematics-matched", "D")]):
            r = row(f"{prefix}: {m} balanced accuracy")
            x = i + (j - 0.5) * 0.3
            ax.plot([x, x], [r.ci_low, r.ci_high], color=c, lw=1.6, solid_capstyle="round")
            ax.plot([x], [r.value], marker, ms=5.5, color=c)
    ax.axhline(0.5, color=st.MUTED, lw=0.8, ls=":")
    ax.annotate("chance", (2.35, 0.5), xytext=(0, 3), textcoords="offset points", fontsize=7, color=st.MUTED, ha="right")
    ax.set_xticks(range(3))
    ax.set_xticklabels([m[1] for m in measures])
    ax.set_ylim(0.4, 1.02)
    ax.set_ylabel("Bump vs reach, balanced accuracy")
    ax.set_title("Part 1: classifying bumps from reaches")
    ax.legend([ax.plot([], [], "o", color=st.INK_2)[0], ax.plot([], [], "D", color=st.INK_2)[0]],
              ["All trials (364)", "Kinematics-matched (39 pairs)"], loc="lower left", fontsize=7)
    st.panel_label(ax, "a")

    ax = axes[1]
    w_rr = row("Wiener (trained on reaches) R² on held-out reaches")
    w_rb = row("Wiener (trained on reaches) R² on bumps")
    g_rr = row("GRU (secondary, seeds 1-5) R² on held-out reaches")
    g_rb = row("GRU (secondary, seeds 1-5) R² on bumps")
    b_bb = row("bump-trained reference: Wiener R² on held-out bumps")
    st.dot_ci(ax, 0 - 0.12, w_rr.value, w_rr.ci_low, w_rr.ci_high, st.color("Wiener"))
    st.dot_ci(ax, 1 - 0.12, w_rb.value, w_rb.ci_low, w_rb.ci_high, st.color("Wiener"))
    ax.plot([0.12], [g_rr.value], "o", ms=6, color=st.color("GRU"))
    ax.plot([1.12], [g_rb.value], "o", ms=6, color=st.color("GRU"))
    ax.plot([2 - 0.12], [b_bb.value], "o", ms=6, color=st.color("Wiener"))
    ax.axhline(0, color=st.MUTED, lw=0.8)
    ax.set_xticks(range(3))
    ax.set_xticklabels(["Reach-trained\non reaches", "Reach-trained\non bumps", "Bump-trained\non bumps"])
    ax.set_ylim(-0.85, 1.0)
    ax.set_xlim(-0.5, 2.5)
    ax.set_ylabel("Hand-velocity R²")
    ax.set_title("Part 2: transfer to bumps")
    ax.legend([ax.plot([], [], "o", color=st.color("Wiener"))[0], ax.plot([], [], "o", color=st.color("GRU"))[0]],
              ["Wiener", "GRU (seeds 1-5)"], loc="lower left", fontsize=7)
    st.panel_label(ax, "b")
    st.footer(fig, "Area 2 (DANDI 000127, monkey Han, one session; hand kinematics). Bars: 95% trial-bootstrap CIs. Activity before "
                   "movement onset already separates bumps from reaches, so Part 1 is confounded by task context. No duplicate "
                   "units in this dataset (rule 13 lines equal).")
    fig.tight_layout(w_pad=2.5)
    fig.savefig(out / "fig3_area2.png")


def figure4(out):
    fig, axes = st.new(2, width=8.6, height=3.0, gridspec_kw={"width_ratios": [1.15, 1]})
    d = pd.read_csv(RES / "channel_loss_random_draws.csv")
    d = d[d["mode"] == "zeroed"]
    ax = axes[0]
    order = ["GRU", "GRU+dropout", "Transformer", "Transformer+dropout", "Wiener", "Kalman"]
    for name in order:
        g = d[d.decoder == name]
        clean = g[g.loss_frac == 0].set_index("seed").r2
        g = g.assign(kept=g.r2 / g.seed.map(clean))
        per_seed = g.groupby(["loss_frac", "seed"]).kept.mean().groupby("loss_frac")
        x, y, sd = per_seed.mean().index, per_seed.mean().values, per_seed.std().fillna(0).values
        c = st.color(name)
        ax.fill_between(x, y - sd, y + sd, color=c, alpha=0.12, lw=0)
        ax.plot(x, y, "--" if st.is_dropout(name) else "-", color=c, marker="o", ms=4,
                mfc=st.SURFACE if st.is_dropout(name) else c, mew=1.4)
    ends = {n: None for n in order}
    for name in order:
        g = d[d.decoder == name]
        clean = g[g.loss_frac == 0].set_index("seed").r2
        ends[name] = (g[g.loss_frac == 0.9].r2 / g[g.loss_frac == 0.9].seed.map(clean)).mean()
    # spread end labels so they do not collide
    ys = sorted(ends.items(), key=lambda kv: kv[1])
    placed = []
    for name, y in ys:
        y_lab = max(y, placed[-1] + 0.055) if placed else y
        placed.append(y_lab)
        ax.annotate(name, (0.9, y), xytext=(0.93, y_lab), textcoords="data", va="center", fontsize=7.5, color=st.INK_2)
    ax.axvline(0.5, color=st.MUTED, lw=0.8, ls=":")
    ax.set_xlim(-0.03, 1.22)
    ax.set_xticks([0, 0.25, 0.5, 0.75, 0.9])
    ax.set_xticklabels(["0", "25", "50", "75", "90"])
    ax.set_xlabel("Units silently zeroed (%)")
    ax.set_ylabel("Kept fraction of clean R²")
    ax.set_title("Monkey M: random silent loss")
    st.panel_label(ax, "a")

    ax = axes[1]
    h = pd.read_csv(RES / "channel_loss_random_h1.csv")
    h = h[(h["mode"] == "zeroed") & (h.measure == "kept")].set_index("decoder")
    r = pd.read_csv(RES / "replication.csv")
    deep = ["GRU", "Transformer", "GRU+dropout", "Transformer+dropout"]
    for k, (monkey, label) in enumerate([("M", "M"), ("sub-C", "C"), ("sub-T", "T")]):
        for i, name in enumerate(deep):
            variants = [("all units", "o")] if monkey == "M" else [("all units", "o"), ("without duplicates (rule 13)", "s")]
            for j, (variant, marker) in enumerate(variants):
                if monkey == "M":
                    diff, two_se = h.loc[name, "difference"], h.loc[name, "threshold"]
                else:
                    q = r[(r.monkey == monkey) & (r.variant == variant) & (r.quantity == f"H1 kept fraction {name} - Kalman")].iloc[0]
                    diff, two_se = float(q.value), float(q.note.split()[-1])
                x = k * 5 + i + (0 if monkey == "M" else (j - 0.5) * 0.36)
                c = st.color(name)
                ax.plot([x, x], [diff - two_se, diff + two_se], color=c, lw=1.5, solid_capstyle="round")
                ax.plot([x], [diff], marker, ms=5, color=c, mfc=st.SURFACE if st.is_dropout(name) else c, mew=1.4)
    ax.axhline(0, color=st.MUTED, lw=0.8)
    ax.set_xticks([1.5, 6.5, 11.5])
    ax.set_xticklabels(["Monkey M\n(100 units)", "Monkey C\n(68 M1)", "Monkey T\n(4 M1, 53 PMd)"])
    ax.set_ylabel("Kept fraction minus Kalman's\n(50% zeroed)")
    ax.set_title("H1 on three monkeys")
    handles = [ax.plot([], [], "o", color=st.color("GRU"))[0], ax.plot([], [], "o", color=st.color("Transformer"))[0],
               ax.plot([], [], "o", color=st.color("GRU"), mfc=st.SURFACE, mew=1.4)[0],
               ax.plot([], [], "o", color=st.color("Transformer"), mfc=st.SURFACE, mew=1.4)[0],
               ax.plot([], [], "s", color=st.INK_2)[0]]
    ax.legend(handles, ["GRU", "Transformer", "GRU+dropout", "Transformer+dropout", "without duplicates"],
              loc="upper left", fontsize=6.8, ncol=2, handletextpad=0.2, columnspacing=0.8)
    ax.set_ylim(-0.6, 0.75)
    st.panel_label(ax, "b")
    st.footer(fig, "Offline; sorted units set to zero without the decoder being told. (a) Seeds 1-5 (deep) and 10 random draws per "
                   "loss level; line: mean, band: ±1 SD over seeds; dashed/hollow: channel-dropout training. (b) Bars: the frozen "
                   "H1 rule's 2·SE (seeds and draws), not test-trial CIs; below 0 = more fragile than Kalman. Monkey M keeps all "
                   "units (Phase 1); C and T also without duplicates (squares).")
    fig.tight_layout(w_pad=2.5)
    fig.savefig(out / "fig4_channel_loss.png")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, default=REPO / "figures")
    out = p.parse_args().out
    out.mkdir(parents=True, exist_ok=True)
    for f in (figure1, figure2, figure3, figure4):
        f(out)
    print(f"wrote 4 figures to {out}")


if __name__ == "__main__":
    main()
