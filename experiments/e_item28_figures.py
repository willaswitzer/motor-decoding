"""Figures for Experiment E (H4, H5) and item 28, drawn from committed results only (no model is loaded).

  figures/drift_k_by_day.png       (a) K(d) = naive R² / day-0 R² against days elapsed, the 4 deciding decoders;
                                   each later session's seed-mean K (results/drift_sessions.csv), and the frozen
                                   early- and late-group mean K with their bootstrap 95% CIs
                                   (results/drift_summary.csv). The middle group is descriptive only.
  figures/drift_h5_recovery.png    (b) H5 group recovery R with 95% CIs: CCA (deciding), Procrustes (reported), and the
                                   re-centering control (POST HOC, results/drift_posthoc.csv); the 0.5 bar;
                                   without duplicates (rule 13) as hollow markers.
  figures/random_target.png        (c) item 28 (descriptive): per RT session, test R² of the four decoders (deep
                                   vs linear; blocked-CV ranking in the title), and the oracle-template margins
                                   (decoder - oracle; the oracle uses the reach endpoint), all test trials.

Usage:  python experiments/e_item28_figures.py
"""
import csv
import json
import re
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "experiments"))
import figure_style as fs                    # noqa: E402

RESULTS = REPO / "results"
FIGURES = REPO / "figures"
DECIDING = ["Wiener", "Kalman", "GRU", "Transformer"]
ALL = "all units"
NODUP = "without duplicates (rule 13)"


def rows(name):
    out = []
    with open(RESULTS / name) as f:
        for row in csv.DictReader(f):
            out.append(row)
    return out


def find(table, variant, quantity, decoder=None):
    for row in table:
        if row["variant"] != variant or row["quantity"] != quantity:
            continue
        if decoder is not None and row.get("decoder") != decoder:
            continue
        return row
    raise KeyError((variant, quantity, decoder))


def ci_of(row):
    return float(row["value"]), float(row["ci_low"]), float(row["ci_high"])


def k_of(note):
    m = re.search(r"K (-?[0-9.]+)", note)
    if m is None:
        raise ValueError(f"no K in note: {note}")
    return float(m.group(1))


# ------------------------------------------------------------------ (a) K by day
def figure_k_by_day():
    sessions = rows("drift_sessions.csv")
    summary = rows("drift_summary.csv")
    fig, axes = fs.new(4, width=10.0, height=2.9, sharey=True)
    count = 0
    for i in range(len(DECIDING)):
        dec = DECIDING[i]
        ax = axes[i]
        c = fs.color(dec)
        days, ks, groups = [], [], []
        for row in sessions:
            if row["variant"] == ALL and row["decoder"] == dec and row["condition"] == "naive":
                days.append(float(row["day"]))
                ks.append(k_of(row["note"]))
                groups.append(row["group"])
        count = count + len(days)
        for d, k, g in zip(days, ks, groups):
            if g == "middle":
                ax.plot([d], [k], "o", ms=4, color=c, mfc=fs.SURFACE, mec=c, mew=1.2, zorder=3)
            else:
                ax.plot([d], [k], "o", ms=4, color=c, alpha=0.75, zorder=3)
        for name, lo_day, hi_day in (("early", 14, 32), ("late", 462, 508)):
            v, lo, hi = ci_of(find(summary, ALL, f"{name}-group mean K (descriptive)", dec))
            ax.axvspan(lo_day - 4, hi_day + 4, color=fs.GRID, alpha=0.6, zorder=0, lw=0)
            mid = 0.5 * (lo_day + hi_day)
            ax.plot([mid, mid], [lo, hi], color=fs.INK, lw=1.6, zorder=4)
            ax.plot([lo_day, hi_day], [v, v], color=fs.INK, lw=1.6, zorder=4)
        diff, dlo, dhi = ci_of(find(summary, ALL, "H4 mean K(late) - mean K(early)", dec))
        nd, ndlo, ndhi = ci_of(find(summary, NODUP, "H4 mean K(late) - mean K(early)", dec))
        ax.axhline(1.0, color=fs.NEUTRAL, lw=0.8, ls=":", zorder=1)
        ax.axhline(0.0, color=fs.NEUTRAL, lw=0.8, zorder=1)
        ax.set_title(dec)
        ax.set_ylim(-4.6, 1.3)                    # room below the lowest K (-3.48) for the H4 lines
        ax.text(0.03, 0.02, f"late - early {diff:+.2f} [{dlo:+.2f}, {dhi:+.2f}]\nwithout duplicates {nd:+.2f} [{ndlo:+.2f}, {ndhi:+.2f}]",
                transform=ax.transAxes, fontsize=6.8, color=fs.INK_2, va="bottom", ha="left")
        ax.set_xlabel("days since day 0")
        if i == 0:
            ax.set_ylabel("K(d) = naive R² / day-0 R²")
        fs.panel_label(ax, "abcd"[i])
    if count != 4 * 19:
        raise RuntimeError(f"expected 19 later sessions per decoder (76 points), drew {count}")
    fs.footer(fig, "Experiment E, monkey M, electrode-pooled channels, naive arm (no recalibration). Dots: each later session's K "
                   "(seed mean for GRU and Transformer); hollow: middle group (days 143-303, descriptive only). Black bars: "
                   "early (days 14-32) and late (462-508) group mean K with the frozen session-level bootstrap 95% CI (shaded "
                   "spans: the groups). Per-session CIs on K are not stored. H4 supported, 4 of 4 decoders; without duplicates "
                   "4 of 4. Dotted line: K = 1 (no drop).")
    path = FIGURES / "drift_k_by_day.png"
    fig.savefig(path)
    return path


# ------------------------------------------------------------------ (b) H5 recovery
def figure_h5():
    summary = rows("drift_summary.csv")
    posthoc = rows("drift_posthoc.csv")
    arms = [("CCA\n(deciding)", summary, "H5 recovery R [CCA]", fs.DECODER["Wiener"]),
            ("Procrustes\n(reported)", summary, "H5 recovery R [Procrustes]", fs.DECODER["Kalman"]),
            ("re-centering control\n(POST HOC)", posthoc, "H5 recovery R [re-centered, no alignment map] (post hoc)", fs.NEUTRAL)]
    fig, ax = fs.new(1, width=4.6, height=3.0)
    labels = []
    for i in range(len(arms)):
        name, table, quantity, c = arms[i]
        v, lo, hi = ci_of(find(table, ALL, quantity))
        nv, nlo, nhi = ci_of(find(table, NODUP, quantity))
        fs.dot_ci(ax, i - 0.12, v, lo, hi, c)
        fs.dot_ci(ax, i + 0.12, nv, nlo, nhi, c, hollow=True)
        ax.annotate(f"{v:.2f}", (i - 0.12, hi), xytext=(0, 3), textcoords="offset points", ha="center", fontsize=7)
        labels.append(name)
    ax.axhline(0.5, color=fs.INK, lw=1.0, ls="--", zorder=1)
    ax.text(2.45, 0.5, "0.5 bar", fontsize=7, color=fs.INK_2, va="bottom", ha="right")
    ax.axhline(0.0, color=fs.NEUTRAL, lw=0.8, zorder=1)
    ax.set_xticks([0, 1, 2])
    ax.set_xticklabels(labels)
    ax.set_xlim(-0.5, 2.5)
    ax.set_ylabel("recovery R = mean gain / mean drop\n(late group, PC Wiener)")
    ax.set_title("H5: inconclusive (CCA CI straddles 0.5)")
    fs.footer(fig, "Filled: all units; hollow: without duplicates (rule 13). Bootstrap 95% CIs (sessions within group, then "
                   "trials). The re-centering control (moment-matching day d's channels to day 0's on the calibration bins, "
                   "no alignment map) is post hoc, added after the verdicts; it does not re-decide H5. CCA - re-centered, "
                   "paired: +0.10 [-0.002, +0.22].")
    path = FIGURES / "drift_h5_recovery.png"
    fig.savefig(path)
    return path


# ------------------------------------------------------------------ (c) item 28
def rt_value(table, session, quantity):
    for row in table:
        if row["session"] == session and row["variant"] == ALL and row["quantity"] == quantity:
            m = re.match(r"\[(-?[0-9.]+), (-?[0-9.]+)\]", row["note"])
            if m is None:
                raise ValueError(f"no CI in {row}")
            return float(row["value"]), float(m.group(1)), float(m.group(2))
    raise KeyError((session, quantity))


def figure_item28():
    table = rows("random_target.csv")
    sessions = []
    for row in table:
        if row["quantity"] == "units" and row["variant"] == ALL and row["session"] not in sessions:
            sessions.append(row["session"])
    if len(sessions) != 6:
        raise RuntimeError(f"expected 6 RT sessions, found {len(sessions)}")
    holds = 0
    for s in sessions:
        for row in table:
            if row["session"] == s and row["variant"] == ALL and row["quantity"] == "ranking: deep > linear in every fold":
                if row["value"] == "True":
                    holds = holds + 1
    fig, axes = fs.new(2, width=10.0, height=3.2)
    fig.subplots_adjust(wspace=0.3)
    offsets = {"Wiener": -0.24, "Kalman": -0.08, "GRU": 0.08, "Transformer": 0.24}
    for j in range(len(sessions)):
        s = sessions[j]
        for dec in DECIDING:
            v, lo, hi = rt_value(table, s, f"test R² {dec} [all test trials]")
            fs.dot_ci(axes[0], j + offsets[dec], v, lo, hi, fs.color(dec), size=4, lw=1.2)
            v, lo, hi = rt_value(table, s, f"oracle margin (i; uses the reach endpoint) {dec} [all test trials]")
            fs.dot_ci(axes[1], j + offsets[dec], v, lo, hi, fs.color(dec), size=4, lw=1.2)
    short = []
    for s in sessions:
        short.append(s.replace("ses-RT-", "")[:4] + "-" + s.replace("ses-RT-", "")[4:6] + "-" + s.replace("ses-RT-", "")[6:])
    for ax in axes:
        ax.set_xticks(range(len(sessions)))
        ax.set_xticklabels(short, rotation=30, ha="right")
    axes[0].set_ylabel("test R² (all test trials)")
    axes[0].set_title(f"Deep vs linear (deep > linear in every\nblocked-CV fold: {holds} of 6 sessions)")
    axes[1].axhline(0.0, color=fs.INK, lw=0.9)
    axes[1].set_ylabel("decoder R² - oracle-template R²")
    axes[1].set_title("Margin over the oracle template\n(the oracle uses the reach endpoint)")
    handles = []
    import matplotlib.lines as mlines
    for dec in DECIDING:
        handles.append(mlines.Line2D([], [], color=fs.color(dec), marker="o", lw=0, label=dec))
    axes[0].legend(handles=handles, loc="lower left", ncol=2)
    fs.panel_label(axes[0], "a")
    fs.panel_label(axes[1], "b")
    fig.text(0.01, -0.12, "Item 28, DESCRIPTIVE (no verdict): monkey M, 6 random-target sessions; trial-bootstrap 95% CIs; deep "
                   "decoders are seed means (seeds 1-5). The speed-profile template (iii) scores R² near 0 on RT sessions, so "
                   "'beats task structure' is uninformative and not shown. Without duplicates (rule 13): ranking 6 of 6; "
                   "oracle margins as here except Transformer on go-cue trials (2014-02-21 CI above 0).",
             fontsize=7, color=fs.MUTED, ha="left", va="top", wrap=True)
    path = FIGURES / "random_target.png"
    fig.savefig(path)
    return path


def main():
    FIGURES.mkdir(exist_ok=True)
    made = [figure_k_by_day(), figure_h5(), figure_item28()]
    if len(made) != 3:
        raise RuntimeError("expected 3 figures")
    for path in made:
        print(path.relative_to(REPO))


if __name__ == "__main__":
    main()
