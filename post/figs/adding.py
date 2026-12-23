#!/usr/bin/env python3
"""adding.png: add a node the search has not reached to a thought; the answer follows it.

The mirror of removal.png. At the step before last, the direction of a node
is added to the thought, the thought's length is kept, and the model goes on.
x: the added vector's length as a share of the thought's length. y: the
share of answers that switched (the unedited model's top answer is the right
candidate and the edited model's top answer is the other candidate;
src/phoenix/switched.py). Four lines: an unreached node that leads to the
other candidate, an unreached node that leads to neither candidate, a node
the search has already reached, and a random direction of the same length.
Left: the directions layer-2 attention uses to find the node's outgoing
edges. Right: the node's input embedding. Small points are the four trained
models, the line is their mean. Shares are over the graphs the unedited model
answers correctly (225-229 of 241 test graphs per model; 162-168 of 176 for
the reached node).
The shaded band is the size a real reached node has in the thought (the
range over the four models of the per-graph median).

Reads results/addition_switch_summary_correct.json (written by
scripts/addition_seeds_table.py --correct from results/seed<s>/addition_pool.json).

    .venv/bin/python post/figs/adding.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import style as S  # noqa: E402

GROUP = "Step before last"
STRENGTHS = ("0.1", "0.2", "0.4", "0.8")
LINES = (("decoy_side", "node leading to the other candidate", S.BLUE, "o", "-"),
         ("neutral", "node leading to neither candidate", S.ORANGE, "s", "-"),
         ("reached", "node already reached", S.INK_2, "^", "--"),
         ("random_matched", "random direction", S.GREY, "D", ":"))
PANELS = (("qk", "Added in the attention directions"), ("input_embedding", "Added in the input embedding directions"))
JITTER = (0.955, 0.985, 1.015, 1.045)  # one x offset per trained model, multiplicative on the log axis


def main():
    S.setup()
    D = S.load("results/addition_switch_summary_correct.json")["seeds"]
    fig, axes = S.plt.subplots(1, 2, figsize=(S.WIDTH, 4.9), sharey=True, layout="constrained")
    xs = [float(s) for s in STRENGTHS]
    for ax, (basis, title) in zip(axes, PANELS):
        nat = [D[run]["natural_share"][f"pen/{basis}"]["median"] for run in S.SEEDS]
        ax.axvspan(min(nat), max(nat), color=S.GREY_LIGHT, alpha=0.45, lw=0, zorder=0)
        left = basis == "qk"
        ax.text(min(nat) * 0.96 if left else max(nat) * 1.04, 97, "size of a\nreal node", fontsize=10, color=S.INK_2,
                ha="right" if left else "left", va="top", linespacing=1.15)
        for node, label, color, marker, ls in LINES[::-1]:
            per_seed = [[100 * D[run][GROUP][f"{basis}/{s}"][node]["switched"]["point"] for s in STRENGTHS] for run in S.SEEDS]
            mean = [sum(v) / len(v) for v in zip(*per_seed)]
            for j, ys in enumerate(per_seed):
                ax.scatter([x * JITTER[j] for x in xs], ys, s=13, color=color, alpha=0.55, lw=0, zorder=3)
            ax.plot(xs, mean, color=color, ls=ls, marker=marker, ms=6.5, markeredgecolor="white", markeredgewidth=0.9,
                    label=label, zorder=4)
        ax.set_xscale("log")
        ax.set_xticks(xs, STRENGTHS)
        ax.minorticks_off()
        ax.set_xlim(0.085, 0.95)
        ax.set_ylim(-3, 100)
        ax.set_yticks(range(0, 101, 20), [f"{v}%" for v in range(0, 101, 20)])
        ax.set_xlabel("length of what is added,\nas a share of the thought's length")
        S.panel_label(ax, title)
    axes[0].set_ylabel("share of answers that switched\nto the other candidate")
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h[::-1], lab[::-1], loc="outside upper center", ncol=2, handlelength=2.4, columnspacing=2.5, labelspacing=0.35)
    axes[0].text(0.03, 0.96, "small points: each trained model\nlines: their mean", transform=axes[0].transAxes,
                 fontsize=10, color=S.INK_2, va="top", linespacing=1.25)
    for node, *_ in LINES:
        for basis, _ in PANELS:
            print(f"{basis:16s} {node:15s} " + "  ".join(
                f"{s}: " + "/".join(f"{100 * D[run][GROUP][f'{basis}/{s}'][node]['switched']['point']:.1f}" for run in S.SEEDS)
                + f" (n {'/'.join(str(D[run][GROUP][f'{basis}/{s}'][node]['n']) for run in S.SEEDS)})" for s in STRENGTHS))
    S.save(fig, "adding.png")


if __name__ == "__main__":
    main()
