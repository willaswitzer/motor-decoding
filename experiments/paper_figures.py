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


def fold_lines(ax, folds, title, template=None):
    x = sorted(folds)
    ends = []
    for name in DECODERS:
        y = [folds[f][name] for f in x]
        ax.plot(x, y, "-o", color=st.color(name), ms=4, zorder=3)
        ends.append((name, x[-1], y[-1]))
    if template is not None:
        y = [template[f] for f in x]
        ax.plot(x, y, "--", color=st.NEUTRAL, lw=1.6, zorder=2)
        ends.append(("Template", x[-1], y[-1]))
    else:
        ax.text(0.03, 0.03, "Template: not computed", transform=ax.transAxes, fontsize=7, color=st.MUTED)
    st.end_labels(ax, ends, gap=0.045)
    ax.set_xticks(x)
    ax.set_xlim(0.7, 5.3 + 1.1)
    ax.set_xlabel("Blocked-CV fold")
    ax.set_title(title)


def figure1(out):
    st.apply()
    fig = st.plt.figure(figsize=(10, 5.9))
    gs = fig.add_gridspec(2, 4, width_ratios=[1.25, 1, 1, 1], height_ratios=[1, 0.95], hspace=0.5, wspace=0.42)
    axes = [fig.add_subplot(gs[0, i]) for i in range(4)]
    b = pd.read_csv(RES / "blocked_cv_bootstrap.csv")
    b = b[b.quantity == "r2"]
    ax = axes[0]
    names = DECODERS + [TEMPLATE]
    for g, subset in enumerate(["all", "moving_above_10cms"]):
        for i, name in enumerate(names):
            r = b[(b.name == name) & (b.subset == subset)].iloc[0]
            x = g * 6 + i
            c = st.color(name) if name != TEMPLATE else st.NEUTRAL
            ax.plot([x - 0.22, x + 0.22], [r.ci_low] * 2, color=c, lw=1.2)
            ax.plot([x - 0.22, x + 0.22], [r.ci_high] * 2, color=c, lw=1.2)
            ax.plot([x, x], [r.ci_low, r.ci_high], color=c, lw=1.2)
            ax.plot([x], [r.point], "o", ms=3.2, color=c, zorder=4)
    widths = (b.ci_high - b.ci_low)
    ax.set_xticks([2, 8])
    ax.set_xticklabels(["All bins", "Speed > 10 cm/s"])
    ax.set_ylim(0.15, 0.9)
    ax.set_ylabel("Test R² (whole session)")
    ax.set_title("Monkey M: blocked CV, 182 trials")
    handles = [ax.plot([], [], "o", color=st.color(n))[0] for n in DECODERS] + [ax.plot([], [], "o", color=st.NEUTRAL)[0]]
    ax.legend(handles, DECODERS + ["Task template"], loc="lower right", ncol=1, fontsize=7, handletextpad=0.2)
    st.panel_label(ax, "a")

    s = pd.read_csv(RES / "blocked_cv_summary.csv")
    s = s[(s.fold != "pooled") & (s.subset == "all")]
    m_folds = {int(f): g.groupby("decoder").r2.mean().to_dict() for f, g in s.groupby("fold")}
    m_template = {f: v[TEMPLATE] for f, v in m_folds.items()}
    for ax, folds, title, letter, template in [(axes[1], m_folds, "Monkey M (34 M1, 66 PMd)", "b", m_template),
                                               (axes[2], replication_folds("sub-C"), "Monkey C (68 M1)", "c", None),
                                               (axes[3], replication_folds("sub-T"), "Monkey T (4 M1, 53 PMd)", "d", None)]:
        fold_lines(ax, folds, title, template)
        ax.set_ylim(0.2, 0.85)
        st.panel_label(ax, letter)
    axes[1].set_ylabel("Test R² (seed mean)")

    ex = pd.read_csv(RES / "example_trial.csv")
    meta = json.loads((RES / "example_trial.json").read_text())
    pre = json.loads((REPO / "checks" / "pre_target_movement.json").read_text())
    pb, pe = pre["test_block"], pre["example_trial"]
    for k, comp in enumerate(["vx", "vy"]):
        ax = fig.add_subplot(gs[1, 2 * k:2 * k + 2])
        for name in reversed(DECODERS):
            ax.plot(ex.time_s, ex[f"{name}_{comp}"], color=st.color(name), lw=1.4)
        ax.plot(ex.time_s, ex[f"true_{comp}"], color=st.INK, lw=2.2, zorder=5)
        for ev, label in [("target_on_s", "target"), ("go_cue_s", "go")]:
            ax.axvline(meta[ev], color=st.MUTED, lw=0.8, ls=":")
            ax.annotate(label, (meta[ev], 1), xycoords=("data", "axes fraction"), xytext=(2, -2),
                        textcoords="offset points", va="top", fontsize=7, color=st.MUTED)
        ax.axhline(0, color=st.GRID, lw=0.8, zorder=0)
        ax.set_xlabel("Time in trial (s)")
        ax.set_ylabel(f"{'x' if comp == 'vx' else 'y'} velocity (cm/s)")
        ax.set_title(f"Example test trial {meta['chosen_trial']}: {'x' if comp == 'vx' else 'y'} velocity")
        st.panel_label(ax, "ef"[k])
        if k == 1:
            r2 = meta["chosen_trial_r2"]
            handles = [ax.plot([], [], color=st.INK, lw=2.2)[0]] + [ax.plot([], [], color=st.color(n), lw=1.4)[0] for n in DECODERS]
            ax.legend(handles, ["True"] + [f"{n} (R² {r2[n]:.2f})" for n in DECODERS], loc="upper left", fontsize=7)
    st.footer(fig, "Offline decoding of cursor velocity, one session per monkey. (a) Points: pooled R² over every rewarded trial, "
              "each scored by the fold model that held it out; capped bars: 95% trial-bootstrap CI (conditional on the fold "
              f"models; widths {widths.min():.2f}-{widths.max():.2f}). (b-d) Deep decoders: mean of seeds 1-5; gray dashed: the "
              "no-neural task template (computed for monkey M only). Both deep decoders beat both linear decoders in every fold on "
              "all three monkeys; without duplicate units (rule 13) the same holds in every fold (C 59 units, T 53). (e, f) Monkey "
              f"M, Experiment A test block: the trial whose seed-mean GRU R² is closest to the median of the {meta['n_test_trials']} "
              f"test trials (rule fixed in advance; median {meta['median_gru_r2']:.2f}); deep traces are the mean of seeds 1-5; R² is "
              "over this trial's bins. The movement before target onset is the cursor returning to the centre from the "
              f"previous trial's target (trial {pe['previous_rewarded_trial']} ended at the left target; trial {pe['trial']} starts "
              f"{abs(pe['start_position_cm'][0]):.1f} cm left of centre). Such pre-target movement is scored in the all-bins R²: on "
              f"the test block, {pb['of_which_before_go_cue']} of the {pb['bins_above_10cms']} bins above 10 cm/s "
              f"({pb['fraction_before_go_cue']:.0%}) precede the go cue, and all {pb['of_those_also_before_target_onset']} of "
              "them precede target onset (checks/pre_target_movement.json).")
    fig.savefig(out / "fig1_decoders.png")


def cumulative(detail):
    return [float(v) for v in detail.split(";")[0].replace("cumulative", "").split()]


def figure2(out):
    st.apply()
    fig = st.plt.figure(figsize=(10, 3.2))
    gs = fig.add_gridspec(2, 3, width_ratios=[1, 1.1, 1.6], height_ratios=[4, 1.1], hspace=0.12, wspace=0.42)
    axes = [fig.add_subplot(gs[:, 0]), fig.add_subplot(gs[:, 1]), fig.add_subplot(gs[0, 2])]
    strip = fig.add_subplot(gs[1, 2], sharex=axes[2])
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
    handles = []
    for unit_set, label, c, ls in lines:
        g = t[t.unit_set == unit_set].sort_values("window_start_ms")
        x = g.window_start_ms + 50          # window centre (100 ms windows)
        if unit_set == "all units":
            ax.fill_between(x, g.ci_low, g.ci_high, color=c, alpha=0.15, lw=0)
        handles.append(ax.plot(x, g.accuracy, ls, color=c, lw=1.8, label=label)[0])
    chance = t.chance.iloc[0]
    handles.append(ax.axhline(chance, color=st.MUTED, lw=0.8, ls=":", label="Chance (1/8)"))
    ax.axvline(0, color=st.MUTED, lw=0.8)
    xs = t.window_start_ms + 50
    ax.set_xlim(xs.min() - 10, xs.max() + 10)
    ax.legend(handles=handles, loc="upper left", bbox_to_anchor=(1.01, 1.0), fontsize=7, handlelength=1.8)
    ax.set_ylabel("Target decoding accuracy")
    ax.set_title("Target information during the delay")
    ax.tick_params(labelbottom=False)
    st.panel_label(ax, "c")
    g = t[t.unit_set == "all units"].sort_values("window_start_ms")
    strip.bar(g.window_start_ms + 50, g.n_trials, width=40, color=st.NEUTRAL, alpha=0.7)
    strip.set_ylim(0, 200)
    strip.set_yticks([0, 100, 200])
    strip.set_ylabel("Trials", fontsize=7.5)
    strip.axvline(0, color=st.MUTED, lw=0.8)
    strip.set_xlabel("Time from target onset (ms, window centre)")
    strip.grid(axis="y", color=st.GRID, lw=0.5)
    st.footer(fig, "Monkey M, day 0, condition-averaged training trials (a, b) or every rewarded trial (c). (b) Points: real data; "
                   "gray bar: TME surrogate median to 95th percentile (100 surrogates); label: share of surrogates the real value "
                   "exceeds. Rule 13: PMd 0.54 (70%) with all units vs 0.63 (95%) without duplicates; all units 0.86 either way. "
                   "(c) 100 ms windows, logistic decoding; band: 95% trial-bootstrap CI for all units. Lower strip: trials per window; a window "
                   "counts only if it ends before the go cue, so trials with short delays drop out after +400 ms (182 to 89) and the "
                   "band widens. Descriptive, no verdicts.")
    fig.savefig(out / "fig2_dynamics.png")


def figure3(out):
    fig, axes = st.new(3, width=11, height=2.9, gridspec_kw={"width_ratios": [1.3, 1, 1.15]})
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
    ax.set_xticklabels(["Reach-trained\non reaches", "Reach-trained\non bumps", "Bump-trained\non bumps"], fontsize=7.3)
    ax.set_ylim(-0.85, 1.0)
    ax.set_xlim(-0.5, 2.5)
    ax.set_ylabel("Hand-velocity R²")
    ax.set_title("Part 2: transfer to bumps")
    ax.legend([ax.plot([], [], "o", color=st.color("Wiener"))[0], ax.plot([], [], "o", color=st.color("GRU"))[0]],
              ["Wiener", "GRU (seeds 1-5)"], loc="upper right", fontsize=7)
    st.panel_label(ax, "b")

    ax = axes[2]
    pc = json.loads((REPO / "checks" / "h7_paired_comparisons.json").read_text())
    rows = [("a_nested_kinematics_plus_neural_vs_kinematics_all_trials", "Kinematics + neural\nminus kinematics (364)"),
            ("b_post_vs_pre_onset_neural_all_trials", "Neural after minus\nbefore onset (364)"),
            ("b_post_vs_pre_onset_neural_matched", "Neural after minus before\nonset, matched (78)")]
    for i, (key, label) in enumerate(rows):
        r = pc[key]
        y = len(rows) - 1 - i
        ax.plot(r["ci"], [y, y], color=st.AREA["all"], lw=1.6, solid_capstyle="round")
        ax.plot([r["difference"]], [y], "o", ms=6, color=st.AREA["all"])
        ax.annotate(f"+{r['difference']:.2f} [{r['ci'][0]:.2f}, {r['ci'][1]:.2f}]", (r["ci"][1], y), xytext=(5, 0),
                    textcoords="offset points", va="center", fontsize=7, color=st.INK_2)
    ax.axvline(0, color=st.MUTED, lw=0.8)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([r[1] for r in reversed(rows)], fontsize=7.5)
    ax.set_ylim(-0.6, len(rows) - 0.4)
    ax.set_xlim(-0.05, 0.55)
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", color=st.GRID, lw=0.6)
    ax.set_xlabel("Difference in balanced accuracy")
    ax.set_title("Paired comparisons (post hoc)")
    st.panel_label(ax, "c")
    st.footer(fig, "Area 2 (DANDI 000127, monkey Han, one session; hand kinematics). Bars: 95% trial-bootstrap CIs. Activity before "
                   "movement onset already separates bumps from reaches, so Part 1 is confounded by task context. No duplicate "
                   "units in this dataset (rule 13 lines equal). (c) Post hoc, descriptive: paired on the same trials; 95% "
                   "trial-bootstrap CIs. Part of Part 1 goes beyond both kinematics and task context.")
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
    ci_m = json.loads((REPO / "checks" / "h1_kept_fraction_trial_cis_m.json").read_text())["decoders"]
    ci_ct = json.loads((REPO / "checks" / "replication_kept_fraction_cis.json").read_text())["monkeys"]
    deep = ["GRU", "Transformer", "GRU+dropout", "Transformer+dropout"]
    for k, (monkey, label) in enumerate([("M", "M"), ("sub-C", "C"), ("sub-T", "T")]):
        for i, name in enumerate(deep):
            variants = [("all units", "o")] if monkey == "M" else [("all units", "o"), ("without duplicates (rule 13)", "s")]
            for j, (variant, marker) in enumerate(variants):
                if monkey == "M":
                    diff, two_se = h.loc[name, "difference"], h.loc[name, "threshold"]
                    low, high = ci_m[name]["trial_ci"]
                else:
                    q = r[(r.monkey == monkey) & (r.variant == variant) & (r.quantity == f"H1 kept fraction {name} - Kalman")].iloc[0]
                    diff, two_se = float(q.value), float(q.note.split()[-1])
                    low, high = ci_ct[monkey][variant][name]["trial_ci"]
                x = k * 5 + i + (0 if monkey == "M" else (j - 0.5) * 0.36)
                c = st.color(name)
                ax.plot([x, x], [diff - two_se, diff + two_se], color=c, lw=3.6, alpha=0.35, solid_capstyle="butt")
                ax.plot([x, x], [low, high], color=c, lw=1.1, solid_capstyle="butt")
                ax.plot([x], [diff], marker, ms=5, color=c, mfc=st.SURFACE if st.is_dropout(name) else c, mew=1.4)
    ax.axhline(0, color=st.MUTED, lw=0.8)
    ax.set_xticks([1.5, 6.5, 11.5])
    ax.set_xticklabels(["Monkey M\n(34 M1, 66 PMd)", "Monkey C\n(68 M1)", "Monkey T\n(4 M1, 53 PMd)"])
    ax.set_ylabel("Kept fraction minus Kalman's\n(50% zeroed)")
    ax.set_title("H1 on three monkeys")
    handles = [ax.plot([], [], "o", color=st.color("GRU"))[0], ax.plot([], [], "o", color=st.color("Transformer"))[0],
               ax.plot([], [], "o", color=st.color("GRU"), mfc=st.SURFACE, mew=1.4)[0],
               ax.plot([], [], "o", color=st.color("Transformer"), mfc=st.SURFACE, mew=1.4)[0],
               ax.plot([], [], "s", color=st.INK_2)[0],
               ax.plot([], [], color=st.INK_2, lw=3.6, alpha=0.35)[0], ax.plot([], [], color=st.INK_2, lw=1.1)[0]]
    ax.legend(handles, ["GRU", "Transformer", "GRU+dropout", "Transformer+dropout", "without duplicates",
                        "±2·SE (rule)", "trial CI"],
              loc="upper left", fontsize=6.8, ncol=2, handletextpad=0.6, columnspacing=1.0, handlelength=1.6)
    ax.set_ylim(-0.6, 0.95)
    st.panel_label(ax, "b")
    st.footer(fig, "Offline; sorted units set to zero without the decoder being told. (a) Seeds 1-5 (deep) and 10 random draws per "
                   "loss level; line: mean, band: ±1 SD over seeds; dashed/hollow: channel-dropout training. (b) Thick, faint "
                   "bars: the frozen H1 rule's ±2·SE (seeds and draws); thin bars: 95% test-trial bootstrap CI (models and draws "
                   "fixed; M 28 trials, C and T 24). They measure different uncertainty; below 0 = more fragile than Kalman. Monkey M keeps all "
                   "units (Phase 1); C and T also without duplicates (squares).")
    fig.tight_layout(w_pad=2.5)
    fig.savefig(out / "fig4_channel_loss.png")


def figure4_robustness_draft(out):
    """DRAFT for Willa's review (2026-11-11): Fig 4 with the robustness group, from committed results only.
    (a) random silent loss (as the accepted Fig 4a); (b) retraining at 50%, monkey M; (c) the share of
    the zeroed→retrained gap closed by channel dropout on M, C, T; (d) electrode vs matched unit loss;
    (e) the worst undetected corruptions at 50%; (f) the channel-dropout rate trade-off (GRU)."""
    import matplotlib.pyplot as plt
    st.apply()
    fig, axs = plt.subplots(2, 3, figsize=(12.6, 7.2))
    axes = axs.ravel()
    # (a) as the accepted panel a
    d = pd.read_csv(RES / "channel_loss_random_draws.csv")
    d = d[d["mode"] == "zeroed"]
    ax = axes[0]
    order = ["GRU", "GRU+dropout", "Transformer", "Transformer+dropout", "Wiener", "Kalman"]
    ends = []
    for name in order:
        g = d[d.decoder == name]
        clean = g[g.loss_frac == 0].set_index("seed").r2
        g = g.assign(kept=g.r2 / g.seed.map(clean))
        m = g.groupby("loss_frac").kept.mean()
        ax.plot(m.index, m.values, "--" if st.is_dropout(name) else "-", color=st.color(name), marker="o", ms=3.5,
                mfc=st.SURFACE if st.is_dropout(name) else st.color(name), mew=1.3, lw=1.6)
        ends.append((name, m.values[-1]))
    placed = []
    for name, y in sorted(ends, key=lambda kv: kv[1]):
        y_lab = max(y, placed[-1] + 0.075) if placed else y
        placed.append(y_lab)
        ax.annotate(name, (0.9, y), xytext=(0.93, y_lab), fontsize=6.8, color=st.INK_2, va="center")
    ax.axvline(0.5, color=st.MUTED, lw=0.8, ls=":")
    ax.set_xlim(-0.03, 1.32)
    ax.set_xticks([0, 0.25, 0.5, 0.75, 0.9])
    ax.set_xticklabels(["0", "25", "50", "75", "90"])
    ax.set_xlabel("Units silently zeroed (%)")
    ax.set_ylabel("Kept fraction of clean R²")
    ax.set_title("Random silent unit loss (M)")
    st.panel_label(ax, "a")
    # (b) retraining at 50%, monkey M
    ax = axes[1]
    r = pd.read_csv(RES / "channel_loss_retrain_draws.csv")
    r = r[(r.variant == "all units") & (r.loss_frac == 0.5)]
    conds = [("silenced zeroed", "zeroed"), ("silenced imputed", "imputed"), ("dropout zeroed", "dropout-trained"),
             ("retrained", "retrained")]
    for i, name in enumerate(DECODERS):
        for j, (cond, _) in enumerate(conds):
            v = r[(r.decoder == name) & (r.condition == cond)].kept
            if len(v) == 0:
                continue
            x = i + (j - 1.5) * 0.19
            ax.plot([x], [v.mean()], ["o", "o", "s", "D"][j], ms=5.5, color=st.color(name),
                    mfc=[st.color(name), st.SURFACE, st.SURFACE, st.color(name)][j], mew=1.4,
                    alpha=[0.45, 1, 1, 1][j])
    ax.set_xticks(range(4))
    ax.set_xticklabels(DECODERS)
    ax.set_ylim(0, 1.0)
    ax.set_ylabel("Kept fraction at 50% loss")
    ax.set_title("Retraining on survivors (M, 50%)")
    hs = [ax.plot([], [], m, color=st.INK_2, mfc=f, alpha=a, mew=1.4)[0]
          for m, f, a in [("o", st.INK_2, 0.45), ("o", st.SURFACE, 1), ("s", st.SURFACE, 1), ("D", st.INK_2, 1)]]
    ax.legend(hs, ["zeroed (faint)", "imputed", "dropout-trained (deep only)", "retrained"], fontsize=6.5, loc="lower left")
    st.panel_label(ax, "b")
    # (c) gap closed by dropout on three monkeys
    ax = axes[2]
    s = pd.read_csv(RES / "replication_retrain_summary.csv")
    s = s[s.quantity == "gap closed by dropout"]
    for k, (monkey, label) in enumerate([("M", "M (post hoc)"), ("sub-C", "C"), ("sub-T", "T")]):
        for i, name in enumerate(["GRU", "Transformer"]):
            for j, variant in enumerate(["all units", "without duplicates (rule 13)"]):
                q = s[(s.monkey == monkey) & (s.decoder == name) & (s.variant == variant)]
                if len(q) == 0 or pd.isna(q.point.iloc[0]):
                    continue
                x = k * 3 + i + (0.22 if j else 0)
                st.dot_ci(ax, x, q.point.iloc[0], q.joint_low.iloc[0], q.joint_high.iloc[0], st.color(name), size=5)
                if j:
                    ax.plot([x], [q.point.iloc[0]], "s", ms=5, color=st.color(name))
    ax.set_xticks([0.5, 3.5, 6.5])
    ax.set_xticklabels(["Monkey M\n(recomputed, post hoc)", "Monkey C\n(M1 only)", "Monkey T\n(mostly PMd)"], fontsize=7)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Share of the zeroed-to-retrained gap\nclosed by channel dropout")
    ax.set_title("Retraining comparison on 3 monkeys")
    hs = [ax.plot([], [], "o", color=st.color("GRU"))[0], ax.plot([], [], "o", color=st.color("Transformer"))[0],
          ax.plot([], [], "s", color=st.INK_2)[0]]
    ax.legend(hs, ["GRU", "Transformer", "GRU without duplicates"], fontsize=6.5, loc="lower right")
    st.panel_label(ax, "c")
    # (d) electrode vs matched unit loss
    ax = axes[3]
    e = pd.read_csv(RES / "electrode_loss_draws.csv")
    e = e[e.variant == "all units"]
    d_ends = []
    for name, cond in [("GRU", "silenced zeroed"), ("GRU", "dropout zeroed"), ("Kalman", "silenced zeroed")]:
        for loss, ls in [("electrode", "-"), ("matched unit", ":")]:
            g = e[(e.decoder == name) & (e.condition == cond) & (e.loss == loss)].groupby("loss_frac").kept.mean()
            hollow = cond == "dropout zeroed"
            ax.plot(g.index, g.values, ls, color=st.color(name), marker="o", ms=3.2, lw=1.5,
                    mfc=st.SURFACE if hollow else st.color(name))
        d_ends.append((name + ("+dropout" if cond == "dropout zeroed" else ""), g.values[-1]))
    placed = []
    for lab, y in sorted(d_ends, key=lambda kv: kv[1]):
        y_lab = max(y, placed[-1] + 0.075) if placed else y
        placed.append(y_lab)
        ax.annotate(lab, (0.9, y), xytext=(0.93, y_lab), fontsize=6.8, color=st.INK_2, va="center")
    ax.set_xlim(-0.03, 1.25)
    ax.set_xticks([0.1, 0.25, 0.5, 0.75, 0.9])
    ax.set_xticklabels(["10", "25", "50", "75", "90"])
    ax.set_xlabel("Lost (%): electrodes (solid) or the same number of units (dotted)")
    ax.set_ylabel("Kept fraction of clean R²")
    ax.set_title("Electrode vs matched unit loss (M)")
    st.panel_label(ax, "d")
    # (e) worst undetected corruptions at 50%
    ax = axes[4]
    c = pd.read_csv(RES / "channel_corruption_draws.csv")
    c = c[(c.variant == "all units") & (c.loss_frac == 0.5)]
    names = ["Wiener", "Kalman", "GRU", "Transformer", "GRU+dropout", "Transformer+dropout"]
    rows = [("zeroed", "none", None, "o", True), ("corrupted", "stuck high", None, "v", False),
            ("corrupted", "poisson", 2.0, "^", False), ("corrupted", "gaussian", 0.5, "s", True)]
    for i, name in enumerate(names):
        for j, (cond, kind, level, marker, hollow) in enumerate(rows):
            g = c[(c.decoder == name) & (c.condition == cond) & (c.corruption == kind)]
            g = g[g.level.isna()] if level is None else g[g.level == level]
            x = i + (j - 1.5) * 0.17
            ax.plot([x], [g.kept.mean()], marker, ms=5.5, color=st.color(name), mfc=st.SURFACE if hollow else st.color(name),
                    mew=1.3)
    ax.axhline(0, color=st.MUTED, lw=0.8)
    ax.set_xticks(range(len(names)))
    ax.set_xticklabels(["Wiener", "Kalman", "GRU", "Transf.", "GRU\n+dropout", "Transf.\n+dropout"], fontsize=7)
    ax.set_ylabel("Kept fraction at 50% of units")
    ax.set_title("Undetected corruptions (M, 50%)")
    hs = [ax.plot([], [], m, color=st.INK_2, mfc=st.SURFACE if h else st.INK_2, mew=1.3)[0] for _, _, _, m, h in rows]
    ax.legend(hs, ["zeroed (reference)", "stuck high", "Poisson noise 2σ", "noise 0.5σ (mild)"], fontsize=6.5,
              loc="lower right")
    st.panel_label(ax, "e")
    # (f) channel-dropout rate trade-off (GRU)
    ax = axes[5]
    cl = pd.read_csv(RES / "dropout_sweep_clean.csv")
    cl = cl[cl.variant == "all units"].set_index("decoder")
    sw = pd.read_csv(RES / "dropout_sweep_draws.csv")
    sw = sw[(sw.variant == "all units") & (sw.condition == "zeroed")]
    labels = {"GRU": "plain", "GRU+dropout0.25": "0.25", "GRU+dropout": "0.5", "GRU+dropout0.75": "0.75",
              "GRU+dropout0.9": "0.9", "GRU+augmented": "corruption-\naugmented"}
    for name, lab in labels.items():
        x = cl.loc[name, "clean_r2"]
        for f, marker in [(0.5, "o"), (0.9, "s")]:
            y = sw[(sw.decoder == name) & (sw.loss_frac == f)].r2.mean()
            hollow = name in ("GRU", "GRU+augmented")
            col = st.NEUTRAL if name == "GRU+augmented" else st.color("GRU")
            ax.plot([x], [y], marker, ms=5.5, color=col, mfc=st.SURFACE if hollow else col, mew=1.3)
            if f == 0.5:
                left = name == "GRU+augmented"
                ax.annotate(lab, (x, y), xytext=(-5 if left else 4, 0), textcoords="offset points", fontsize=6.5,
                            color=st.INK_2, va="center", ha="right" if left else "left")
    ax.set_xlabel("Clean test R² (seed mean)")
    ax.set_ylabel("R² under zeroed loss")
    ax.set_title("Channel-dropout rate trade-off (GRU, M)")
    hs = [ax.plot([], [], "o", color=st.INK_2)[0], ax.plot([], [], "s", color=st.INK_2)[0]]
    ax.legend(hs, ["50% of units lost", "90% lost"], fontsize=6.5, loc="center left")
    st.panel_label(ax, "f")
    st.footer(fig, "DRAFT for review. Offline; one session per monkey; sorted units. (a) seeds 1-5, 10 draws; dashed/hollow: "
                   "channel-dropout training. (b) means over draws and seeds (retrained: deep seeds 1-5 at 50%). (c) joint "
                   "trial x draw 95% intervals, seeds 1-3; monkey M recomputed post hoc. (d) electrode loss (solid) and the "
                   "same number of units lost at random (dotted): curves overlap. (e) stuck high and Poisson 2σ are the "
                   "worst corruptions; a mild noise level shown for contrast. (f) points are seed means; clean costs are "
                   "not resolved from 0 (trial CIs in results/dropout_sweep_clean.csv).")
    fig.tight_layout(h_pad=2.2, w_pad=2.0)
    fig.savefig(out / "fig4_robustness_draft.png")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, default=REPO / "figures")
    p.add_argument("--draft-fig4", action="store_true", help="draw only the robustness-group Fig 4 draft")
    args = p.parse_args()
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    if args.draft_fig4:
        figure4_robustness_draft(out)
        print(f"wrote {out / 'fig4_robustness_draft.png'}")
        return
    for f in (figure1, figure2, figure3, figure4):
        f(out)
    print(f"wrote 4 figures to {out}")


if __name__ == "__main__":
    main()
