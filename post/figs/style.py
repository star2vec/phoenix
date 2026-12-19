"""Shared style for the post figures in post/figs/.

Same palette as paper/figs/style.py (the dataviz reference palette's first two
categorical slots, a neutral grey for controls and references, the blue ordinal
ramp for ordered groups). Every figure is 8 inches wide at 200 dpi, so 1600 px,
with fonts sized to stay readable when the image is shown 800 px wide.
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
OUT = REPO / "post" / "figs"
SEEDS = ("seed0", "seed1", "seed2", "seed3")

BLUE, ORANGE = "#2a78d6", "#eb6834"
GREY, GREY_LIGHT = "#8a8986", "#c9c8c3"
INK, INK_2 = "#0b0b0b", "#52514e"
RAMP = ["#86b6ef", "#3987e5", "#1c5cab", "#0d366b"]  # ordinal, light to dark

WIDTH, DPI = 8.0, 200


def setup():
    plt.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": ["Arial", "DejaVu Sans"],
        "font.size": 11, "axes.labelsize": 11, "xtick.labelsize": 10.5, "ytick.labelsize": 10.5,
        "legend.fontsize": 10.5, "legend.frameon": False,
        "axes.edgecolor": GREY, "axes.linewidth": 0.8, "axes.labelcolor": INK,
        "text.color": INK, "xtick.color": INK_2, "ytick.color": INK_2,
        "xtick.major.width": 0.8, "ytick.major.width": 0.8, "xtick.major.size": 3.5, "ytick.major.size": 3.5,
        "axes.spines.top": False, "axes.spines.right": False,
        "lines.linewidth": 1.8, "lines.markersize": 6,
        "figure.facecolor": "white", "savefig.facecolor": "white", "figure.dpi": DPI,
    })


def load(rel):
    return json.load(open(REPO / rel))


def panel_label(ax, text):
    """A short name above the panel's top-left corner."""
    ax.set_title(text, loc="left", fontsize=11, color=INK, pad=8, fontweight="bold")


def ref_line(ax, y=None, x=None, label=None):
    """A hairline reference (chance, zero), optionally named at its right end."""
    if y is not None:
        ax.axhline(y, color=GREY_LIGHT, lw=1.0, zorder=0)
        if label:
            ax.text(1.0, y, " " + label, transform=ax.get_yaxis_transform(), fontsize=10, color=INK_2, va="center", ha="left")
    if x is not None:
        ax.axvline(x, color=GREY_LIGHT, lw=1.0, zorder=0)


def err(p):
    """Bootstrap interval of a {point, lo, hi} entry as matplotlib's two-sided error."""
    return [[p["point"] - p["lo"]], [p["hi"] - p["point"]]]


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    out = OUT / name
    fig.savefig(out, dpi=DPI)  # no tight box: the width stays exactly WIDTH * DPI pixels
    print(f"wrote {out}")
