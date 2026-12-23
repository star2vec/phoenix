#!/usr/bin/env python3
"""wave.png: each thought points at the nodes the search has just reached.

Mean inner product between thought i and each node's input embedding, by node
group, on all 419 unseen test graphs (answered correctly or not), one panel
per trained model (results/seed<s>/evaluation_ser0.json, readout_by_step).
The four groups, by a node's distance from the start (its BFS depth d):

  further away (possibly not reachable at all)   d > i, or unreachable  (file: NotReachable)
  reached at an earlier step                     d < i                  (derived, see below)
  just reached                                   d = i                  (file: Frontier)
  just reached and on a path to the answer       d = i and on a path    (file: Optimal, a subset of Frontier)

The file stores d <= i (Reachable) and d = i (Frontier) with their means and
counts; the d < i mean is (mean_R * n_R - mean_F * n_F) / (n_R - n_F). The
file's means are rounded to three decimals, so the derived mean carries an
error below 0.001 * (n_R + n_F) / (n_R - n_F). At thought 1 this group is the
start node alone. Thought 4 exists only on four-step graphs. The file has no
random control; the "further away" group is the reference.

    .venv/bin/python post/figs/wave.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import style as S  # noqa: E402

GROUPS = (("NotReachable", "further away (possibly not reachable at all)", "o"),
          ("Earlier", "reached at an earlier step", "s"),
          ("Frontier", "just reached", "^"),
          ("Optimal", "just reached and on a path to the answer", "D"))


def groups(row):
    R, F = row["Reachable"], row["Frontier"]
    earlier = {"n": R["n"] - F["n"], "mean": (R["mean"] * R["n"] - F["mean"] * F["n"]) / (R["n"] - F["n"]),
               "max_rounding_error": 0.0005 * (R["n"] + F["n"]) / (R["n"] - F["n"])}
    return {**row, "Earlier": earlier}


def main():
    S.setup()
    fig, axes = S.plt.subplots(1, 4, figsize=(S.WIDTH, 4.0), sharey=True, layout="constrained")
    for j, (ax, run) in enumerate(zip(axes, S.SEEDS)):
        ro = S.load(f"results/{run}/evaluation_ser0.json")["readout_by_step"]
        steps = sorted(ro, key=int)
        rows = {k: groups(ro[k]) for k in steps}
        for (key, label, m), c in zip(GROUPS, S.RAMP):
            ax.plot([int(k) for k in steps], [rows[k][key]["mean"] for k in steps], marker=m, color=c, label=label)
        print(f"model {j + 1}: " + "  ".join(f"thought {k}: " + ", ".join(
            f"{key} {rows[k][key]['mean']:.2f} (n {rows[k][key]['n']})" for key, _, _ in GROUPS) for k in steps))
        print("   largest rounding error of the derived group: "
              f"{max(rows[k]['Earlier']['max_rounding_error'] for k in steps):.4f}")
        S.ref_line(ax, y=0)
        ax.set_xticks([int(k) for k in steps])
        ax.set_xlim(0.7, 4.3)
        ax.set_xlabel("thought number")
    axes[0].set_ylabel("mean inner product of the thought\nwith a node's embedding")
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h[::-1], lab[::-1], loc="outside upper left", ncols=1, title="Nodes, grouped by when the search reaches them",
               title_fontsize=11, alignment="left")
    fig.text(0.99, 0.985, "one panel per trained model", ha="right", va="top", fontsize=10, color=S.INK_2)
    S.save(fig, "wave.png")


if __name__ == "__main__":
    main()
