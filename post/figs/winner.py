#!/usr/bin/env python3
"""winner.png: when does the thought say which of the two candidates wins?

A linear probe is fit on training graphs to read the correct candidate off
thought i, and scored on the unseen test graphs: AUC for the correct
candidate against the other one (results/seed<s>/winner_probe_test.json,
by_K, learned_probe, key auc, all test graphs). Graphs that need three steps
and graphs that need four are drawn separately, because pooled by thought
number the third thought would mix last thoughts with next-to-last ones.
Four seeds. The file has no random control; chance is 0.5. The fine-tuned
GPT-2 checkpoints have no test-graph probe file and are not drawn.

    .venv/bin/python post/figs/winner.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import style as S  # noqa: E402


def main():
    S.setup()
    data = [S.load(f"results/{run}/winner_probe_test.json") for run in S.SEEDS]
    assert all(d["eval_split"] == "test" for d in data)
    fig, axes = S.plt.subplots(1, 2, figsize=(S.WIDTH, 4.0), sharey=True, layout="constrained", gridspec_kw={"width_ratios": [3, 4]})
    for ax, K in zip(axes, ("3", "4")):
        for d in data:
            lp = d["by_K"][K]["learned_probe"]
            ks = sorted(lp, key=int)
            ax.plot([int(k) for k in ks], [lp[k]["auc"] for k in ks], color=S.BLUE, lw=1.5, marker="o", ms=5.5,
                    markeredgecolor="white", markeredgewidth=0.8)
        S.ref_line(ax, y=0.5, label="chance" if K == "4" else None)
        ax.set_ylim(0.4, 1.02)
        ax.set_xlim(0.7, int(K) + 0.3)
        ax.set_xticks(range(1, int(K) + 1), [str(i) if i < int(K) else f"{i}\n(last)" for i in range(1, int(K) + 1)])
        ax.set_xlabel("thought number")
        S.panel_label(ax, f"{K}-step graphs ({data[0]['by_K'][K]['n_eval']} unseen)")
    axes[0].set_ylabel("a linear probe on the thought picks\nthe correct candidate (AUC)")
    axes[0].text(0.04, 0.93, "each line is one seed", transform=axes[0].transAxes, fontsize=10, color=S.INK_2)
    S.save(fig, "winner.png")


if __name__ == "__main__":
    main()
