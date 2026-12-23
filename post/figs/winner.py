#!/usr/bin/env python3
"""winner.png: when does the thought say which of the two candidates wins?

The readout of thought i: the share of graphs on which the correct candidate's
input embedding has a larger inner product with the thought than the other
candidate's (results/seed<s>/winner_probe_test.json, by_K, separation,
input_embedding, key frac_target_higher). All 419 unseen test graphs, answered
correctly or not, the same graphs as wave.png. Graphs that need three steps and
graphs that need four are drawn separately, because pooled by thought number
the third thought would mix last thoughts with next-to-last ones. Four trained
models, one line each. Nothing is fit, so there is no fitted-probe control;
the reference is 50 percent, a tie between the two candidates.

    .venv/bin/python post/figs/winner.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import style as S  # noqa: E402


WORDS = {"3": "three", "4": "four"}


def main():
    S.setup()
    data = [S.load(f"results/{run}/winner_probe_test.json") for run in S.SEEDS]
    assert all(d["eval_split"] == "test" for d in data)
    fig, axes = S.plt.subplots(1, 2, figsize=(S.WIDTH, 4.0), sharey=True, layout="constrained", gridspec_kw={"width_ratios": [3, 4]})
    for ax, K in zip(axes, ("3", "4")):
        for j, d in enumerate(data):
            sep = d["by_K"][K]["separation"]["input_embedding"]
            ks = sorted(sep, key=int)
            ys = [100 * sep[k]["frac_target_higher"]["point"] for k in ks]
            print(f"{K}-step graphs, model {j + 1}: " + "  ".join(f"thought {k} {y:.1f}% (n {sep[k]['n']})" for k, y in zip(ks, ys)))
            ax.plot([int(k) for k in ks], ys, color=S.BLUE, lw=1.5, marker="o", ms=5.5, markeredgecolor="white", markeredgewidth=0.8)
        S.ref_line(ax, y=50, label="a tie" if K == "4" else None)
        ax.set_ylim(20, 102)
        ax.set_yticks(range(20, 101, 20), [f"{v}%" for v in range(20, 101, 20)])
        ax.set_xlim(0.7, int(K) + 0.3)
        ax.set_xticks(range(1, int(K) + 1), [str(i) if i < int(K) else f"{i}\n(last)" for i in range(1, int(K) + 1)])
        ax.set_xlabel("thought number")
        n = {d["by_K"][K]["n_eval"] for d in data}
        assert len(n) == 1
        S.panel_label(ax, f"graphs with {WORDS[K]} thoughts\n({n.pop()} unseen)")
    axes[0].set_ylabel("share of graphs where the thought is\ncloser to the correct candidate")
    axes[0].text(0.04, 0.93, "each line is one trained model", transform=axes[0].transAxes, fontsize=10, color=S.INK_2)
    S.save(fig, "winner.png")


if __name__ == "__main__":
    main()
