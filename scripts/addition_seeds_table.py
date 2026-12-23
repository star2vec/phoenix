"""Experiment 13: one table across seeds, with the share of answers that
switched as the main number. Reads the per-graph rows of each seed's
addition_pool.json only; writes results/addition_switch_summary.json and
prints markdown tables.

An answer switched on a graph when the unedited model's top answer is the
target and the edited model's top answer is the decoy (src/phoenix/switched.py,
the one definition every table and figure uses). The share is over all graphs
the cell ran on; with --correct, over the graphs the unedited model answers
correctly (its top answer is the target), the denominator the post and its
figures use, written to results/addition_switch_summary_correct.json. This
differs from
the -50 rule on the change in T where the model starts naming other nodes: T
only compares target and decoy, so it can fall without the decoy being named.
The -50 share is kept beside it.

    .venv/bin/python scripts/addition_seeds_table.py [--correct] [seed0 seed1 seed2 seed3]
"""

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src" / "phoenix"))

from stats import FLIP_CUT, bootstrap  # noqa: E402
from switched import candidates, switched  # noqa: E402

NODES = ("decoy_side", "random_matched", "neutral", "reached")
BASES = {"t1": ("input_embedding", "probe", "qk"), "pen": ("input_embedding", "qk")}
BASIS_NAME = {"input_embedding": "input embedding", "probe": "probe", "qk": "attention"}
GROUPS = (("pen", None, "Step before last"), ("t1", None, "Thought 1, all graphs"),
          ("t1", 3, "Thought 1, three-step graphs"), ("t1", 4, "Thought 1, four-step graphs"))
EXTRA = ("e", "p_watch", "attn_node_gain", "attn_path_change", "child_readout_gain",
         "frac_children_as_reached", "frac_children_as_reached_before", "decoy_final_readout_gain", "dT", "d_p_decoy")


def mean_iv(x):
    return bootstrap(x, stat=np.mean)


def one_seed(R, correct_only=False):
    rows = [r for r in R["rows"] if not correct_only or r["baseline"]["argmax"] == candidates(r["gi"])[0]]
    out = {"n_graphs": len(rows),
                            "baseline_answers_target": sum(r["baseline"]["p_target"] > 0.5 for r in rows)}
    for tag, K, title in GROUPS:
        rs = [r for r in rows if K is None or r["K"] == K]
        g = {}
        for basis in BASES[tag]:
            for s in R["strengths"]:
                name = lambda node: f"add/{tag}/{node}/{basis}/{s}"  # noqa: E731
                entry = {}
                for node in NODES:
                    have = [r for r in rs if name(node) in r["cells"]]
                    if not have:
                        continue
                    cs = [r["cells"][name(node)] for r in have]
                    entry[node] = {"n": len(have), "switched": mean_iv([switched(r, c) for r, c in zip(have, cs)]),
                                   "flipped_by_T": float(np.mean([c["dT"] <= FLIP_CUT for c in cs])),
                                   "named_other": float(np.mean([c["e"] > 0.5 for c in cs])),
                                   **{k: float(np.mean([c[k] for c in cs if c.get(k) is not None])) for k in EXTRA
                                      if any(c.get(k) is not None for c in cs)}}
                for other in ("random_matched", "neutral", "reached"):
                    both = [r for r in rs if name("decoy_side") in r["cells"] and name(other) in r["cells"]]
                    if both:
                        entry[f"decoy_side_minus_{other}"] = mean_iv(
                            [switched(r, r["cells"][name("decoy_side")]) - switched(r, r["cells"][name(other)]) for r in both])
                if entry:
                    g[f"{basis}/{s}"] = entry
        out[title] = g
    same = {}
    for basis in BASES["pen"]:
        for s in R["strengths"]:
            for node in ("decoy_side", "neutral", "reached"):
                k1, k2 = f"add/t1/{node}/{basis}/{s}", f"add/pen/{node}/{basis}/{s}"
                rs = [r for r in rows if k1 in r["cells"] and k2 in r["cells"]]
                if rs:
                    same[f"{node}/{basis}/{s}"] = {
                        "n": len(rs), "t1": float(np.mean([switched(r, r["cells"][k1]) for r in rs])),
                        "pen": float(np.mean([switched(r, r["cells"][k2]) for r in rs])),
                        "t1_minus_pen": mean_iv([switched(r, r["cells"][k1]) - switched(r, r["cells"][k2]) for r in rs])}
    out["thought_1_and_step_before_last_on_the_same_graphs"] = same
    nat = {}
    for tag in ("t1", "pen"):
        for basis in BASES[tag]:
            v = [r["meta"][tag]["natural_share"][basis]["decoy_side"] for r in rows
                 if tag in r["meta"] and basis in r["meta"][tag].get("natural_share", {})]
            if v:
                nat[f"{tag}/{basis}"] = {"n": len(v), "median": float(np.median(v)),
                                         "p10": float(np.percentile(v, 10)), "p90": float(np.percentile(v, 90))}
    out["natural_share"] = nat
    S = R["summary"]
    out["standing"] = {c: {"n": S[c]["n"], "mean_dT": S[c]["mean_dT"]["point"], "flipped_by_T": S[c]["frac_flipped"]["point"]}
                       for c in ("reserialized", "self_transplant", "same_answer_donor/intermediates", "random_donor/intermediates") if c in S}
    out["reference"] = {k: {m: (v["point"] if isinstance(v, dict) else v) for m, v in a.items()}
                        for k, a in S["addition"].items() if k.startswith("reference")}
    return out


def main():
    correct_only = "--correct" in sys.argv
    seeds = [a for a in sys.argv[1:] if a != "--correct"] or ["seed0", "seed1", "seed2", "seed3"]
    over = "the graphs of the cell the unedited model answers correctly (top answer is the target)" if correct_only else "all graphs of the cell"
    out = {"switched_means": f"the unedited model's top answer is the target and the edited model's top answer is the decoy; share over {over}",
           "files": [f"results/{s}/addition_pool.json" for s in seeds], "seeds": {}}
    for s in seeds:
        out["seeds"][s] = one_seed(json.load(open(ROOT / "results" / s / "addition_pool.json")), correct_only)
    path = ROOT / "results" / ("addition_switch_summary_correct.json" if correct_only else "addition_switch_summary.json")
    json.dump(out, open(path, "w"), indent=1)
    D = out["seeds"]
    for s in seeds:
        print(f"{s}: {D[s]['n_graphs']} graphs, unedited answers the target on {D[s]['baseline_answers_target']}; standing {json.dumps(D[s]['standing'])}")
    for _, _, title in GROUPS:
        ns = D[seeds[0]][title]
        first = next(iter(ns.values()))
        print(f"\n### {title} (n {first['decoy_side']['n']}; reached node on {first.get('reached', {}).get('n', 0)})\n")
        print("Each cell: decoy-side / random / neutral / reached.\n")
        print("| Directions | Strength | " + " | ".join(seeds) + " | Decoy-side beyond neutral, per seed |")
        print("|---|---|" + "---|" * (len(seeds) + 1))
        for key in ns:
            basis, s = key.split("/")
            cells, diffs = [], []
            for sd in seeds:
                e = D[sd][title][key]
                cells.append(" / ".join(f"{e[n]['switched']['point']:.2f}" if n in e else "-" for n in NODES))
                d = e["decoy_side_minus_neutral"]
                diffs.append(f"{d['point']:+.2f} [{d['lo']:+.2f}, {d['hi']:+.2f}]")
            print(f"| {BASIS_NAME[basis]} | {s} | " + " | ".join(cells) + " | " + "; ".join(diffs) + " |")
    print("\nnatural share (median):")
    for k in D[seeds[0]]["natural_share"]:
        print(f"  {k:22s} " + "  ".join(f"{D[s]['natural_share'][k]['median']:.2f}" for s in seeds))
    print(f"written: {path}")


if __name__ == "__main__":
    main()
