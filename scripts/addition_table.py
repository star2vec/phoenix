"""Experiment 13: the table by strength from an addition result file, with the
random, neutral and reached controls beside each decoy-side row. Thought 1 is
also shown split by number of steps. Reads the file only.

Per cell: mean change in T, share of graphs flipped (change of -50 or more),
mean change in the decoy's probability. Then the decoy-side node's paired
difference from the random direction and from the neutral node, with 95%
intervals, and the attention gain and children's readout gain.

    .venv/bin/python scripts/addition_table.py results/seed0/addition_pool.json
"""

import json
import sys

NODES = ("decoy_side", "random_matched", "neutral", "reached")
STEP_NAME = {"t1": "thought 1", "pen": "step before last"}


def block(title, cells, add, strengths, tag, bases):
    print(f"\n{title}")
    for basis in bases:
        if f"add/{tag}/decoy_side/{basis}/{strengths[0]}" not in add:
            continue
        check = "  (attention gain only shows the edit worked)" if basis == "qk" else ""
        print(f"  {basis}{check}")
        print("    share |  " + "  |  ".join(f"{n:^22s}" for n in NODES) + "  | decoy_side minus random: dT, d p(decoy)        | minus neutral: dT, d p(decoy)")
        print("          |  " + "  |  ".join(f"{'n   dT  flip  dPdec':^22s}" for _ in NODES) + "  |")
        for s in strengths:
            parts = []
            for node in NODES:
                n = f"add/{tag}/{node}/{basis}/{s}"
                if n not in add:
                    parts.append(f"{'-':^22s}")
                    continue
                a, c = add[n], cells[n]
                parts.append(f"{a['n']:3d} {a['dT']['point']:+6.1f} {c['frac_flipped']['point']:.2f} {a['d_p_decoy']['point']:+.2f} ")
            a = add[f"add/{tag}/decoy_side/{basis}/{s}"]
            iv = lambda d: f"{d['point']:+.2f} [{d['lo']:+.2f}, {d['hi']:+.2f}]" if d else "-"  # noqa: E731
            r, nu = a["minus_random_matched"], a["minus_neutral"]
            print(f"    {s:>5} |  " + "  |  ".join(parts) + f"  | {iv(r['dT'])}, {iv(r['d_p_decoy'])} | {iv(nu['dT'])}, {iv(nu['d_p_decoy'])}")
        print("    share |  attention gain onto the node's edges: decoy_side, random, neutral, reached  |  children's readout gain, same order  |  escape, same order")
        for s in strengths:
            g = lambda key: " ".join(  # noqa: E731
                f"{add[f'add/{tag}/{node}/{basis}/{s}'][key]['point']:+6.2f}" if f"add/{tag}/{node}/{basis}/{s}" in add
                and add[f"add/{tag}/{node}/{basis}/{s}"][key] else "   -  " for node in NODES)
            print(f"    {s:>5} |  {g('attn_node_gain')}  |  {g('child_readout_gain')}  |  {g('e')}")


def main():
    R = json.load(open(sys.argv[1]))
    S, strengths = R["summary"], [str(x) for x in R["strengths"]]
    print(f"{sys.argv[1]}  run {R['run_name']} mode {R['mode']}  counts {S['counts']}")
    for c in ("reserialized", "self_transplant", "same_answer_donor/intermediates", "random_donor/intermediates"):
        if c in S:
            print(f"  {c:34s} n {S[c]['n']:3d} mean dT {S[c]['mean_dT']['point']:+6.1f} flipped {S[c]['frac_flipped']['point']:.2f} escaped {S[c]['frac_escaped']['point']:.2f}")
    for tag, bases in (("t1", ("input_embedding", "probe", "qk")), ("pen", ("input_embedding", "qk"))):
        block(f"=== {STEP_NAME[tag]}, all graphs ===", S, S["addition"], strengths, tag, bases)
        if tag == "t1":
            for K, sub in S["by_K"].items():
                block(f"=== thought 1, {K}-step graphs ===", sub["cells"], sub["addition"], strengths, tag, bases)
    print("\nwhat the first pilot's 'natural' size is as a share of the thought's length (decoy-side node; median, 10th and 90th percentile over graphs)")
    import numpy as np
    for tag in ("t1", "pen"):
        for basis in ("input_embedding", "probe", "qk"):
            v = [r["meta"][tag]["natural_share"][basis]["decoy_side"] for r in R["rows"]
                 if tag in r["meta"] and basis in r["meta"][tag].get("natural_share", {})]
            if v:
                print(f"  {STEP_NAME[tag]:17s} {basis:16s} n {len(v):3d}  {np.median(v):.2f}  [{np.percentile(v, 10):.2f}, {np.percentile(v, 90):.2f}]")
    for k, a in S["addition"].items():
        if k.startswith("reference"):
            print(f"  {k}: " + ", ".join(f"{m} {v['point']:+.2f}" for m, v in a.items() if isinstance(v, dict)) + f" (n {a['n']})")


if __name__ == "__main__":
    main()
