"""Shared style for the paper figures (Figures 1-4). One place for colors, fonts and marks.

Colors follow the entity, in every figure: each decoder keeps its hue; a dropout-trained
variant shares its parent's hue with a hollow marker / dashed line. Palettes are the
dataviz reference categorical slots, validated (light surface): decoders slots 1-4 on the
adjacent pairlist; brain areas slots 5-7 on all pairs. Several hues sit below 3:1 contrast
on white, so lines carry direct labels.
"""
import matplotlib as mpl
import matplotlib.pyplot as plt

SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK_2 = "#52514e"
MUTED = "#8a8984"
GRID = "#e6e5e1"
NEUTRAL = "#9a9993"          # template, controls, chance

DECODER = {"GRU": "#2a78d6", "Transformer": "#eb6834", "Wiener": "#1baf7a", "Kalman": "#eda100"}
AREA = {"M1": "#e87ba4", "PMd": "#008300", "all": "#6250d6"}


def color(decoder):
    return DECODER.get(decoder.split("+")[0], NEUTRAL)


def is_dropout(decoder):
    return decoder.endswith("+dropout")


def apply():
    mpl.rcParams.update({
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
        "font.family": "sans-serif", "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
        "font.size": 8.5, "axes.titlesize": 9, "axes.titleweight": "bold", "axes.titlelocation": "left",
        "axes.labelsize": 8.5, "axes.labelcolor": INK_2, "text.color": INK,
        "xtick.color": INK_2, "ytick.color": INK_2, "xtick.labelsize": 8, "ytick.labelsize": 8,
        "axes.edgecolor": MUTED, "axes.linewidth": 0.6, "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "axes.grid.axis": "y", "grid.color": GRID, "grid.linewidth": 0.6,
        "lines.linewidth": 2, "lines.markersize": 5, "legend.frameon": False, "legend.fontsize": 8,
        "savefig.dpi": 200, "savefig.bbox": "tight",
    })


def panel_label(ax, letter):
    ax.text(-0.14, 1.06, letter, transform=ax.transAxes, fontsize=11, fontweight="bold", va="bottom")


def footer(fig, text):
    fig.text(0.01, -0.02, text, fontsize=7, color=MUTED, ha="left", va="top", wrap=True)


def dot_ci(ax, x, point, low, high, c, hollow=False, size=6, lw=1.6, zorder=3):
    ax.plot([x, x], [low, high], color=c, lw=lw, solid_capstyle="round", zorder=zorder)
    ax.plot([x], [point], "o", ms=size, color=c, mfc=SURFACE if hollow else c, mec=c, mew=1.6,
            zorder=zorder + 1)


def new(ncols, width=7.2, height=2.6, **kw):
    apply()
    return plt.subplots(1, ncols, figsize=(width, height), **kw)


def end_labels(ax, items, gap, x_offset_pts=5):
    """Direct labels at line ends, nudged apart vertically so none overlap.
    items: [(label, x, y)]; gap: minimum vertical spacing in data units."""
    items = sorted(items, key=lambda t: t[2])
    placed = []
    for label, x, y in items:
        y_lab = max(y, placed[-1] + gap) if placed else y
        placed.append(y_lab)
        ax.annotate(label, (x, y_lab), xytext=(x_offset_pts, 0), textcoords="offset points", va="center",
                    fontsize=7.5, color=INK_2, annotation_clip=False)
