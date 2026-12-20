"""Experiment 13: how many test graphs qualify for each edit, with the driver's
own node rules (addition.pick_nodes). Reads the data only; no model.
Writes results/addition_availability.json.

    .venv/bin/python scripts/addition_count.py
"""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src" / "phoenix"))

from addition import STEPS, pick_nodes  # noqa: E402
from prompts import Prompt  # noqa: E402
from sets import SETS, load_test, test_pin  # noqa: E402


def group(rs):
    n = len(rs)
    return {"n": n, "three_step": sum(r["K"] == 3 for r in rs), "four_step": sum(r["K"] == 4 for r in rs),
            "mean_edges": round(sum(r["n_edges"] for r in rs) / n, 2) if n else None,
            "mean_nodes": round(sum(r["n_nodes"] for r in rs) / n, 2) if n else None}


def main():
    test = load_test()
    out = {}
    for mode in ("pool", "pilot_wide"):
        rows = []
        for gi in SETS[mode]:
            pr = Prompt.from_sample(test[gi], test_pin(gi, 0))
            picks, side = pick_nodes(pr)
            rows.append({"gi": gi, "K": pr.K, "n_edges": len(pr.edges), "n_nodes": len(pr.nodes()),
                         "reference": side["decoy_depth_from_other_start"] == pr.K,
                         **{tag: picks[tag]["qualifies"] for tag in STEPS},
                         **{tag + "_reason": picks[tag]["reason"] for tag in STEPS},
                         **{tag + "_reached_node": picks[tag]["reached"] is not None for tag in STEPS}})
        entry = {"graphs": f"{SETS[mode][0]}-{SETS[mode][-1]}", "all": group(rows)}
        for tag in STEPS:
            entry[tag] = {"qualify": group([r for r in rows if r[tag]]), "rest": group([r for r in rows if not r[tag]]),
                          "no_decoy_side_node": sum(r[tag + "_reason"] == "no_decoy_side_node" for r in rows),
                          "no_neutral_node": sum(r[tag + "_reason"] == "no_neutral_node" for r in rows),
                          "with_reached_control_node": sum(r[tag] and r[tag + "_reached_node"] for r in rows),
                          "with_positive_reference": sum(r[tag] and r["reference"] for r in rows)}
        entry["both_steps"] = sum(all(r[tag] for tag in STEPS) for r in rows)
        entry["either_step"] = sum(any(r[tag] for tag in STEPS) for r in rows)
        entry["qualifying_gi"] = {tag: [r["gi"] for r in rows if r[tag]] for tag in STEPS}
        out[mode] = entry
        print(mode, json.dumps({k: v for k, v in entry.items() if k != "qualifying_gi"}, indent=1))
    path = ROOT / "results" / "addition_availability.json"
    json.dump(out, open(path, "w"), indent=1)
    print(f"written: {path}")


if __name__ == "__main__":
    main()
