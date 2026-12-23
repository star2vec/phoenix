#!/usr/bin/env python3
"""heads.png: when the edge list is shuffled, does attention follow the edges or stay put?

One dot per attention head, read at the thought positions during the search:
how well its attention over the edges matches the unshuffled run edge for edge
(x) and place for place (y), thoughts held fixed. The four trained models,
test graphs 0-99, all graphs (results/seed<s>/heads_n100.json, query class
intermediate_latent; the same driver, mode and graphs on all four), and
the two public fine-tuned GPT-2 checkpoints in grey
(results/gpt2_*/cells_n100.json, head_scores_search_latent). Only heads with
at least --mass-cut of their attention on edges are drawn (protects "this head
reads edges"; a head that barely looks at edges has no meaningful score).
No random control exists in these files.

    .venv/bin/python post/figs/heads.py [--mass-cut 0.5]
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import style as S  # noqa: E402

RUNS = ("seed0", "seed1", "seed2", "seed3")
GPT2 = ("gpt2_dilgren", "gpt2_aswal")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mass-cut", type=float, default=0.5)
    args = ap.parse_args()
    S.setup()
    fig = S.plt.figure(figsize=(S.WIDTH, 5.4))
    ax = fig.add_axes([0.105, 0.145, 0.5, 4.0 / 5.4])  # a 4-inch square, the legend to its right
    fig.text(0.015, 0.975, "The edge list was reordered. Each dot shows whether one head's attention\nmoved with the edges or stayed in place.",
             fontsize=12, fontweight="bold", va="top", ha="left", linespacing=1.3)
    g = [v for run in GPT2 for v in S.load(f"results/{run}/cells_n100.json")["head_scores_search_latent"].values()
         if v["mass"] >= args.mass_cut]
    ax.scatter([v["content"] for v in g], [v["position"] for v in g], s=34, color=S.GREY_LIGHT,
               edgecolors="white", linewidths=0.5, label="fine-tuned GPT-2", zorder=1)
    summaries = [S.load(f"results/{run}/heads_n100.json")["summary"] for run in RUNS]
    for layer, color in ((2, S.BLUE), (1, S.ORANGE)):
        es = [H[f"L{layer}H{h}/intermediate_latent"] for H in summaries for h in range(8)]
        es = [e for e in es if e["slot_mass_a"] and e["slot_mass_a"]["point"] >= args.mass_cut]
        print(f"layer {layer}: {len(es)} heads of {8 * len(RUNS)} drawn; follows the edges "
              f"{min(e['content_score']['point'] for e in es):.2f} to {max(e['content_score']['point'] for e in es):.2f}, "
              f"stays in place {min(e['position_score']['point'] for e in es):.2f} to {max(e['position_score']['point'] for e in es):.2f}")
        ax.scatter([e["content_score"]["point"] for e in es], [e["position_score"]["point"] for e in es],
                   s=70, color=color, edgecolors="white", linewidths=1.0, zorder=3, label=f"trained models, layer {layer}")
    ax.text(1.0, -0.075, "follows the edges", fontsize=11, fontweight="bold", ha="right", va="top")
    ax.text(0.15, 0.97, "stays in place", fontsize=11, fontweight="bold", ha="left", va="center")
    S.ref_line(ax, y=0)
    S.ref_line(ax, x=0)
    ax.set_xlim(-0.15, 1.02)
    ax.set_ylim(-0.15, 1.02)
    ax.set_aspect("equal")
    ax.set_xlabel("attention follows the edges to their new places\n(correlation, edge for edge)")
    ax.set_ylabel("attention stays on the same places\n(correlation, place for place)")
    ax.legend(loc="center left", bbox_to_anchor=(1.05, 0.5), handletextpad=0.3)
    S.save(fig, "heads.png")


if __name__ == "__main__":
    main()
