#!/usr/bin/env python3
"""removal.png: take away what the thought uses to find the answer's edge; most answers stay.

Four trained models, test graphs 0-99 each, kept when the unedited model
answers correctly by top answer (91, 96, 94, 90 graphs;
results/seed<s>/winner_margin_n100.json, which reruns the every-step
all-heads removal of counterfactuals_n100.json: identical per graph on seeds
0 and 1, and adds seeds 2 and 3 and the attention under the random control).
The removed directions are the attention directions: those layer-2 attention
uses to find a node's outgoing edges. Left: mean layer-2 attention from the
last search step onto the answer-path edge, summed over the eight heads,
unedited, after removing random directions of the same size, and after the
removal. Right: the share of those graphs whose answer switched (the
unedited model's top answer is the right candidate and the edited model's top
answer is the other candidate; src/phoenix/switched.py, the same count as
adding.png), removal next to the random control. Both panels are computed
from the file's per-graph rows. Bars are 95 percent bootstrap intervals over graphs.

    .venv/bin/python post/figs/removal.py [output name, default removal.png]
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import style as S  # noqa: E402

sys.path.insert(0, str(S.REPO / "src" / "phoenix"))
import numpy as np  # noqa: E402
from stats import bootstrap  # noqa: E402
from switched import candidates, switched  # noqa: E402

CONDS = (("none", "unedited\nmodel", S.INK_2), ("random", "random\ndirections\nremoved (control)", S.GREY),
         ("removal", "attention\ndirections\nremoved", S.BLUE))


def main():
    S.setup()
    files = [S.load(f"results/{run}/winner_margin_n100.json") for run in S.SEEDS]
    rows = [[r for r in f["rows"] if r["baseline"]["argmax"] == candidates(r["gi"])[0]] for f in files]
    fig, (a, b) = S.plt.subplots(1, 2, figsize=(S.WIDTH, 4.3), layout="constrained", gridspec_kw={"width_ratios": [1, 1.15]})

    for j, rs in enumerate(rows):
        at = {k: bootstrap([r["cells"][k]["attn_path_last"] for r in rs], stat=np.mean) for k, _, _ in CONDS}
        print(f"model {j + 1}: {len(rs)} graphs answered correctly; attention " + ", ".join(f"{k} {at[k]['point']:.2f}" for k, _, _ in CONDS))
        xs = [i - 0.12 + 0.08 * j for i in range(len(CONDS))]
        a.plot(xs, [at[k]["point"] for k, _, _ in CONDS], color=S.GREY_LIGHT, lw=1.0, zorder=1)
        for x, (k, _, c) in zip(xs, CONDS):
            a.errorbar(x, at[k]["point"], yerr=S.err(at[k]), fmt="o", ms=6, color=c, ecolor=c, elinewidth=1.4, zorder=3)
    a.set_xticks(range(len(CONDS)), [lab for _, lab, _ in CONDS])
    a.set_xlim(-0.5, len(CONDS) - 0.5)
    a.set_ylim(0, 3.0)
    a.set_ylabel("attention onto the edge that\nleads to the answer (sum over 8 heads)")
    a.text(0.03, 0.04, "each line is one trained model", transform=a.transAxes, fontsize=10, color=S.INK_2)
    S.panel_label(a, "The attention empties")

    for j, rs in enumerate(rows):
        for dx, key, c in ((-0.14, "random", S.GREY), (0.14, "removal", S.BLUE)):
            p = bootstrap([switched(r, r["cells"][key]) for r in rs], stat=np.mean)
            print(f"model {j + 1} {key}: switched {100 * p['point']:.1f}% [{100 * p['lo']:.1f}, {100 * p['hi']:.1f}] of {len(rs)}")
            b.errorbar(j + dx, 100 * p["point"], yerr=[[100 * (p["point"] - p["lo"])], [100 * (p["hi"] - p["point"])]],
                       fmt="o", ms=7, color=c, ecolor=c, elinewidth=1.6, zorder=3)
            b.text(j + dx + 0.09, 100 * p["point"] + 1.5, f"{100 * p['point']:.0f}%", fontsize=10, color=S.INK_2, ha="left", va="bottom")
    b.scatter([], [], s=45, color=S.BLUE, label="attention directions removed")
    b.scatter([], [], s=45, color=S.GREY, label="random directions removed (control)")
    b.legend(loc="upper left", handletextpad=0.3, borderaxespad=0.2)
    b.set_xticks(range(4), [""] * 4)
    b.tick_params(axis="x", length=0)
    b.set_xlabel("the four trained models")
    b.set_xlim(-0.5, 3.6)
    b.set_ylim(-3, 100)
    b.set_yticks(range(0, 101, 20), [f"{v}%" for v in range(0, 101, 20)])
    b.set_ylabel("share of answers that switched")
    S.panel_label(b, "Most answers stay")
    S.save(fig, sys.argv[1] if len(sys.argv) > 1 else "removal.png")


if __name__ == "__main__":
    main()
