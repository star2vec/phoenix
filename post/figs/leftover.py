#!/usr/bin/env python3
"""leftover.png: what still gets the answer right once the path's edges are hidden.

Read in results/leftover_top_answer.json (written by
scripts/leftover_top_answer.py from results/seed<s>/masking_leftover_n100.json),
over the graphs the unedited model answers correctly by top answer (371 over
the four trained models, test graphs 0-99). "Still correct" is also the top
answer (the definition of src/phoenix/switched.py).
Left: the share still answered correctly with a matched number of other edges
hidden (the control), with the path's edges hidden, and with the path's edges
plus every incoming edge of both candidates hidden; "hidden" means no later
position can attend to them, in either layer. Pooled over the trained models with a
95 percent bootstrap interval, each trained model as a small grey dot. Right: the part
above chance (0.5) of the middle column, split into three shares.

    .venv/bin/python post/figs/leftover.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import style as S  # noqa: E402

CELLS = (("s_offpath_matched", "as many other\nedges hidden\n(control)", S.GREY),
         ("s_iso", "the path's\nedges\nhidden", S.BLUE),
         ("s_1", "the path's and\nthe candidates'\nedges hidden", S.BLUE))
SHARES = (("E", "the incoming edges of\nthe two candidates"),
          ("N", "which candidate has the\nhigher label number"),
          ("U", "neither of the two"))


def main():
    S.setup()
    e10 = S.load("results/leftover_top_answer.json")
    P = e10["pooled"]["all"]
    per_seed = [e10["seeds"][run]["all"] for run in S.SEEDS]
    pts = round(100 * (P["s_iso"]["point"] - 0.5))  # how far "the path's edges hidden" sits above chance, pooled

    fig, (a, b) = S.plt.subplots(1, 2, figsize=(S.WIDTH, 4.3), layout="constrained", gridspec_kw={"width_ratios": [1.3, 1]})
    for i, (k, _, c) in enumerate(CELLS):
        a.scatter([i - 0.22 + 0.05 * j for j in range(4)], [100 * s[k]["point"] for s in per_seed], s=22, color=S.GREY_LIGHT,
                  edgecolors="none", zorder=2, label="each trained model" if i == 0 else None)
        p = P[k]
        a.errorbar(i + 0.1, 100 * p["point"], yerr=[[100 * (p["point"] - p["lo"])], [100 * (p["hi"] - p["point"])]], fmt="o", ms=7.5,
                   color=c, ecolor=c, elinewidth=1.6, zorder=3, label="all four pooled" if i == 1 else None)
        a.text(i + 0.2, 100 * p["point"], f"{100 * p['point']:.0f}%", fontsize=10.5, color=S.INK_2, ha="left", va="center")
    S.ref_line(a, y=50)
    a.text(-0.45, 50.8, "chance", fontsize=10, color=S.INK_2, va="bottom", ha="left")
    top = 100 * P["s_iso"]["point"]  # a bracket from chance up to "the path's edges hidden": the part the right panel splits
    a.plot([0.66, 0.62, 0.62, 0.66], [50, 50, top, top], color=S.INK_2, lw=1.0, zorder=2)
    a.text(0.57, (50 + top) / 2, f"{pts} points\nabove\nchance", fontsize=10, color=S.INK_2, ha="right", va="center")
    a.set_xticks(range(len(CELLS)), [lab for _, lab, _ in CELLS])
    a.set_xlim(-0.5, len(CELLS) - 0.4)
    a.set_ylim(40, 102)
    a.set_yticks(range(40, 101, 10), [f"{v}%" for v in range(40, 101, 10)])
    a.set_ylabel("share of graphs still answered correctly")
    a.legend(loc="upper right", handletextpad=0.3, borderaxespad=0.0, bbox_to_anchor=(1.0, 0.93))
    S.panel_label(a, "Hiding edges from attention")

    for i, (k, _) in enumerate(SHARES):
        y = len(SHARES) - 1 - i
        b.scatter([s[k]["point"] for s in per_seed], [y - 0.2] * 4, s=22, color=S.GREY_LIGHT, edgecolors="none", zorder=2)
        p = P[k]
        b.errorbar(p["point"], y, xerr=S.err(p), fmt="o", ms=7.5, color=S.BLUE, ecolor=S.BLUE, elinewidth=1.6, zorder=3)
        b.text(p["point"], y + 0.16, f"{p['point']:.2f}", fontsize=10.5, color=S.INK_2, ha="center", va="bottom")
    S.ref_line(b, x=0)
    b.set_yticks(range(len(SHARES)), [lab for _, lab in SHARES][::-1])
    b.set_ylim(-0.6, len(SHARES) - 0.4)
    b.set_xlim(-0.12, 1.05)
    b.set_xlabel(f"share of those {pts} points")
    b.spines["left"].set_visible(False)
    b.tick_params(axis="y", length=0)
    b.set_title(f"What explains the {pts} points above chance", loc="right", fontsize=11, fontweight="bold", pad=8)
    S.save(fig, "leftover.png")


if __name__ == "__main__":
    main()
