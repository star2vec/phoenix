#!/usr/bin/env python3
"""wave.png: each thought points at the nodes the search has just reached.

Mean inner product between thought i and each node's input embedding, by node
group, on the unseen test graphs, one panel per seed
(results/seed<s>/evaluation_ser0.json, readout_by_step). The file has no
random control; the "further away or unreachable" group is the reference.

    .venv/bin/python post/figs/wave.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import style as S  # noqa: E402

GROUPS = (("NotReachable", "further away, or not reachable at all", "o"),
          ("Reachable", "within i steps of the start", "s"),
          ("Frontier", "exactly i steps from the start", "^"),
          ("Optimal", "exactly i steps from the start and on a path to the answer", "D"))


def main():
    S.setup()
    fig, axes = S.plt.subplots(1, 4, figsize=(S.WIDTH, 4.0), sharey=True, layout="constrained")
    for ax, run in zip(axes, S.SEEDS):
        ro = S.load(f"results/{run}/evaluation_ser0.json")["readout_by_step"]
        steps = sorted(ro, key=int)
        for (key, label, m), c in zip(GROUPS, S.RAMP):
            ax.plot([int(k) for k in steps], [ro[k][key]["mean"] for k in steps], marker=m, color=c, label=label)
        S.ref_line(ax, y=0)
        S.panel_label(ax, f"seed {run[-1]}")
        ax.set_xticks([int(k) for k in steps])
        ax.set_xlim(0.7, 4.3)
        ax.set_xlabel("thought number i")
    axes[0].set_ylabel("mean inner product of thought i\nwith a node's embedding")
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h[::-1], lab[::-1], loc="outside upper left", ncols=1, title="Nodes, grouped by where they are in the graph",
               title_fontsize=11, alignment="left")
    S.save(fig, "wave.png")


if __name__ == "__main__":
    main()
