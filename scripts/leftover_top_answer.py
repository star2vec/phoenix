"""Experiment 10 recounted by top answer: what still gets the answer right
once the path's edges are hidden from attention.

Same cells and same split as scripts/reanalysis_gaps.py (experiment10), with
one change: "correct" is the top answer, the definition src/phoenix/switched.py
uses. A graph counts when the unedited model's top answer is the target, and
it is still correct under a cell when the edited model's top answer is the
target. reanalysis_gaps.py used T >= 50 and T > 50 instead.

Reads results/seed<s>/masking_leftover_n100.json; writes
results/leftover_top_answer.json and prints the numbers leftover.png draws.

    .venv/bin/python scripts/leftover_top_answer.py
"""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src" / "phoenix"))

from reanalysis_gaps import E10_CAND, E10_ISO, E10_OFF, SEEDS, e10_block  # noqa: E402
from switched import candidates  # noqa: E402


def units(run):
    ml = json.load(open(ROOT / "results" / run / "masking_leftover_n100.json"))
    out = []
    for r in ml["rows"]:
        target, _ = candidates(r["gi"])
        if r["baseline"]["argmax"] != target:
            continue
        c = r["cells"]
        out.append({"run": run, "gi": r["gi"], "K": r["K"], "below": bool(r["cov"]["target_id_below_decoy"]),
                    "target_first": bool(r["cov"]["target_first"]), "decoy_only": not r["meta"]["target_extra_in_edges"],
                    "iso": c[E10_ISO]["argmax"] == target, "cand": c[E10_CAND]["argmax"] == target,
                    "off": c[E10_OFF]["argmax"] == target,
                    "e": {k: c[n]["e"] for k, n in (("iso", E10_ISO), ("cand", E10_CAND), ("off", E10_OFF))},
                    "T": {k: c[n]["T"] for k, n in (("iso", E10_ISO), ("cand", E10_CAND))}})
    return out


def main():
    out = {"correct_means": "top answer is the target (src/phoenix/switched.py); graphs the unedited model answers correctly",
           "cells": {"s_offpath_matched": E10_OFF, "s_iso": E10_ISO, "s_1": E10_CAND}, "seeds": {}}
    allu = []
    for run in SEEDS:
        u = units(run)
        allu += u
        out["seeds"][run] = {"all": e10_block(u)}
    out["pooled"] = {"all": e10_block(allu)}
    path = ROOT / "results" / "leftover_top_answer.json"
    json.dump(out, open(path, "w"), indent=1)
    for name, b in [*((s, out["seeds"][s]["all"]) for s in SEEDS), ("pooled", out["pooled"]["all"])]:
        print(f"{name:7s} n {b['n_baseline_correct']:3d}  " + "  ".join(
            f"{k} {b[k]['point']:.3f} [{b[k]['lo']:.3f}, {b[k]['hi']:.3f}]" for k in ("s_offpath_matched", "s_iso", "s_1", "E", "N", "U")))
        print(f"        wrong answers that name neither candidate (e >= cut), per cell: "
              + ", ".join(f"{k} {b[f'wrong_{k}']['escape']}/{b[f'wrong_{k}']['n']}" for k in ("off", "iso", "cand")))
    print(f"written: {path}")


if __name__ == "__main__":
    main()
