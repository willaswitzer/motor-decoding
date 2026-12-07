"""Paper figures (drift thread). Run from the repo root on a clean tree:

    .venv/bin/python paper/figures/make_figures.py

Writes into paper/figures/:
  fig1_schematic.png        new: the three settings and the simulator pipeline (no data)
  fig2_drift_k_by_day.png   copied unchanged from figures/drift_k_by_day.png
  fig3_drift_h5_recovery.png copied unchanged from figures/drift_h5_recovery.png
  fig4_falcon_m2_test.png   new: FALCON M2 test held-out R2 by arm, from results/falcon_m2_submissions.csv
  fig5_h11a.png             copied unchanged from ~/closed-loop-sim/results/figures/fig_h11a.png
  fig6_h11b.png             copied unchanged from ~/closed-loop-sim/results/figures/fig_h11b.png
  SOURCES.sha256            sha256 of every copied source (verify with checks/verify_checksums.py)

Fig 4 plots the four counted test submissions as recorded (no number is computed; the labels
print the CSV values rounded to 3 decimals). The closed-loop-sim repo is only read.
"""
import csv
import hashlib
import shutil
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "experiments"))
import figure_style as fs  # noqa: E402

OUT = REPO / "paper" / "figures"
SIM = Path.home() / "closed-loop-sim"

COPIES = [
    (REPO / "figures" / "drift_k_by_day.png", "fig2_drift_k_by_day.png"),
    (REPO / "figures" / "drift_h5_recovery.png", "fig3_drift_h5_recovery.png"),
    (SIM / "results" / "figures" / "fig_h11a.png", "fig5_h11a.png"),
    (SIM / "results" / "figures" / "fig_h11b.png", "fig6_h11b.png"),
]

# The counted test entry per arm (claims v20: arm (c)'s counted entry is 589775, not 589774).
COUNTED_TEST = {"589772": "a", "589773": "b", "589775": "c", "589776": "d"}
ARM_LABEL = {
    "a": "(a) static GRU",
    "b": "(b) online\nnormalization",
    "c": "(c) per-day\nfine-tune",
    "d": "(d) stretch arm\n(descriptive)",
}


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def copy_figures():
    lines = []
    for src, name in COPIES:
        if not src.is_file():
            raise SystemExit(f"missing source figure: {src}")
        dst = OUT / name
        shutil.copyfile(src, dst)
        digest = sha256(src)
        if sha256(dst) != digest:
            raise SystemExit(f"copy differs from source: {name}")
        lines.append(f"{digest}  {name}")
    if len(lines) != 4:
        raise SystemExit(f"expected 4 copied figures, got {len(lines)}")
    (OUT / "SOURCES.sha256").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"copied 4 of 4 figures")


def read_counted_test_rows():
    rows = {}
    with open(REPO / "results" / "falcon_m2_submissions.csv", newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row["phase"] != "test":
                continue
            if row["submission"] not in COUNTED_TEST:
                continue
            arm = COUNTED_TEST[row["submission"]]
            if row["arm"] != arm:
                raise SystemExit(f"submission {row['submission']} is arm {row['arm']}, expected {arm}")
            if row["status"] != "finished":
                raise SystemExit(f"submission {row['submission']} status {row['status']}")
            rows[arm] = row
    if len(rows) != 4:
        raise SystemExit(f"expected 4 counted test rows, got {len(rows)}")
    return rows


def fig4_falcon():
    rows = read_counted_test_rows()
    fig, ax = fs.new(1, width=5.2, height=2.9)
    arms = ["a", "b", "c", "d"]
    gru_color = fs.DECODER["GRU"]
    x = 0
    for arm in arms:
        value = float(rows[arm]["held_out_r2_mean"])
        sd = float(rows[arm]["held_out_r2_std"])
        if arm == "d":
            ax.bar(x, value, width=0.62, color=fs.SURFACE, edgecolor=fs.NEUTRAL, hatch="////",
                   linewidth=1.2, zorder=3)
        else:
            ax.bar(x, value, width=0.62, color=gru_color, edgecolor=gru_color, linewidth=1.2, zorder=3)
        ax.text(x, value + 0.012, f"{value:.3f}", ha="center", va="bottom", fontsize=8, color=fs.INK)
        ax.text(x, -0.035, f"SD {sd:.3f}", ha="center", va="top", fontsize=7, color=fs.MUTED)
        x = x + 1
    ax.axvline(2.5, color=fs.MUTED, lw=0.8, ls=":", zorder=2)
    ax.text(1.0, 0.50, "P-F1 arms (one submission each)", ha="center", fontsize=7.5, color=fs.INK_2)
    ax.text(3.0, 0.50, "not part of P-F1", ha="center", fontsize=7.5, color=fs.INK_2)
    ax.set_xticks([0, 1, 2, 3])
    labels = []
    for arm in arms:
        labels.append(ARM_LABEL[arm])
    ax.set_xticklabels(labels)
    ax.tick_params(axis="x", pad=14)
    ax.set_ylim(0, 0.53)
    ax.set_xlim(-0.6, 3.6)
    ax.set_ylabel("held-out R² (FALCON M2 test)")
    ax.axhline(0, color=fs.MUTED, lw=0.6)
    # The caption in paper/main.tex carries the notes (one submission per arm; SD is across sessions).
    fig.savefig(OUT / "fig4_falcon_m2_test.png")
    plt.close(fig)
    print("wrote fig4_falcon_m2_test.png (4 of 4 arms)")


def box(ax, x, y, w, h, text, face, edge, fontsize=7.5, weight="normal"):
    patch = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.06",
                           facecolor=face, edgecolor=edge, linewidth=1.0)
    ax.add_patch(patch)
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fontsize, color=fs.INK,
            fontweight=weight, wrap=True)


def arrow(ax, start, end, color=None, style="-|>", ls="-", rad=0.0):
    if color is None:
        color = fs.INK_2
    a = FancyArrowPatch(start, end, arrowstyle=style, mutation_scale=9, color=color, linewidth=1.1,
                        linestyle=ls, connectionstyle=f"arc3,rad={rad}")
    ax.add_patch(a)


def fig1_schematic():
    fs.apply()
    fig = plt.figure(figsize=(7.2, 3.9))
    light = "#f1f0ec"
    gru_tint = "#e3eefb"
    sim_tint = "#fbe9e0"

    # Top: the three settings.
    top = fig.add_axes([0.0, 0.47, 1.0, 0.53])
    top.set_xlim(0, 3)
    top.set_ylim(0, 1)
    top.axis("off")
    settings = [
        ("Experiment E (offline)",
         "Monkey M, DANDI 000688\nrecorded spikes, electrode-pooled\n\nday-0 decoder applied to\n19 later sessions (days 14–508)\n\narms: naive, re-normalized,\nCCA / Procrustes aligned,\nfull recalibration",
         light),
        ("FALCON M2 (benchmark)",
         "Monkey N, DANDI 000953\n96 threshold-crossing channels\n\nheld-out sessions scored by\nthe benchmark server (hidden labels)\n\narms: (a) static, (b) online norm.,\n(c) per-day fine-tune; (d) descriptive",
         gru_tint),
        ("Experiment J (closed-loop simulator)",
         "SIMULATED neural activity\n(encoding model fit to monkey M)\none participant (the author)\n\nH11a: fixed vs adaptive Kalman,\nrecording days 0 and 508\nH11b: offline R² vs closed loop",
         sim_tint),
    ]
    i = 0
    for title, body, face in settings:
        x0 = i + 0.05
        top.text(x0 + 0.45, 0.93, title, ha="center", va="center", fontsize=8.5, fontweight="bold",
                 color=fs.INK)
        box(top, x0, 0.05, 0.9, 0.8, body, face, fs.MUTED, fontsize=7.8)
        i = i + 1
    top.text(0.01, 0.99, "a", fontsize=11, fontweight="bold", va="top")

    # Bottom: the simulator pipeline (one 20 ms tick).
    bot = fig.add_axes([0.0, 0.0, 1.0, 0.44])
    bot.set_xlim(0, 10)
    bot.set_ylim(0, 1)
    bot.axis("off")
    bot.text(0.01, 0.99, "b", fontsize=11, fontweight="bold", va="top", transform=bot.transAxes)
    bot.text(5.0, 0.95, "Experiment J simulator: one 20 ms tick", ha="center", fontsize=8.5,
             fontweight="bold", color=fs.INK)
    stages = [
        ("webcam\n(≈30 fps)", light),
        ("hand landmarks\nto hand velocity", light),
        ("encoding model\n(day d; fit to\nmonkey M)", sim_tint),
        ("synthetic\nspike counts", sim_tint),
        ("decoder\n(Wiener / Kalman\n/ GRU)", gru_tint),
        ("cursor\non screen", light),
    ]
    w = 1.35
    gap = (10 - 0.3 - 6 * w) / 5
    y = 0.42
    h = 0.36
    centers = []
    k = 0
    for text, face in stages:
        x0 = 0.15 + k * (w + gap)
        box(bot, x0, y, w, h, text, face, fs.MUTED, fontsize=7.2)
        centers.append((x0, x0 + w))
        k = k + 1
    k = 0
    while k < 5:
        arrow(bot, (centers[k][1] + 0.02, y + h / 2), (centers[k + 1][0] - 0.02, y + h / 2))
        k = k + 1
    # Visual feedback loop: the participant sees the cursor and moves the hand.
    arrow(bot, ((centers[5][0] + centers[5][1]) / 2, y - 0.02), ((centers[0][0] + centers[0][1]) / 2, y - 0.02),
          color=fs.INK_2, ls="--", rad=-0.10)
    bot.text(5.0, -0.02, "participant sees the cursor and corrects with the hand (closed loop)",
             ha="center", fontsize=7.2, color=fs.INK_2)
    fig.savefig(OUT / "fig1_schematic.png")
    plt.close(fig)
    print("wrote fig1_schematic.png")


def main():
    global OUT
    # --out DIR: draft runs outside the repo (layout checks); the committed figures use the default.
    if len(sys.argv) == 3 and sys.argv[1] == "--out":
        OUT = Path(sys.argv[2])
    elif len(sys.argv) != 1:
        raise SystemExit("usage: make_figures.py [--out DIR]")
    OUT.mkdir(parents=True, exist_ok=True)
    copy_figures()
    fig4_falcon()
    fig1_schematic()


if __name__ == "__main__":
    main()
