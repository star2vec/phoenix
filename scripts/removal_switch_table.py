"""Share of answers switched in the three identity-removal experiments
(baseline_subtraction, path_deletion, inlp_arm; n=100 files), with each
experiment's random control beside it. One definition of switched
(src/phoenix/switched.py). Reads the per-graph rows only; writes
results/removal_switch_summary.json and prints a markdown table.

    .venv/bin/python scripts/removal_switch_table.py seed0 seed1 seed2 seed3
"""

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src" / "phoenix"))

from stats import FLIP_CUT, bootstrap  # noqa: E402
from switched import switched  # noqa: E402

# file, cell, what it removes, the random control cell it is paired with
CELLS = (
    ("baseline_subtraction", "subtract_answer/input_embedding", "one path node at step 1, input embedding", "subtract_answer/random_matched"),
    ("baseline_subtraction", "subtract_answer/probe", "one path node at step 1, probe", "subtract_answer/random_matched"),
    ("path_deletion", "path_mid/input_embedding", "every path node at every middle step, input embedding", "path_mid/random_matched"),
    ("path_deletion", "path_mid/probe", "every path node at every middle step, probe", "path_mid/random_matched"),
    ("inlp_arm", "subtract_answer/inlp_first", "one path node at step 1, first INLP direction", "subtract_answer/inlp_random_matched"),
    ("inlp_arm", "subtract_answer/inlp", "one path node at step 1, full INLP span", "subtract_answer/inlp_random_matched"),
    ("inlp_arm", "subtract_answer/inlp", "one path node at step 1, full INLP span (size-matched control)", "subtract_answer/inlp_random_sizematched"),
)
REFERENCE = "same_answer_donor/intermediates"


def share(rows, cell):
    rs = [r for r in rows if "argmax" in r["cells"].get(cell, {})]  # skipped cells carry only a reason
    return {**bootstrap([switched(r, r["cells"][cell]) for r in rs], stat=np.mean),
            "fell_50_or_more": float(np.mean([r["cells"][cell]["dT"] <= FLIP_CUT for r in rs]))}


def main():
    seeds = sys.argv[1:] or ["seed0", "seed1", "seed2", "seed3"]
    out = {"switched_means": "the unedited model's top answer is the target and the edited model's top answer is the decoy", "seeds": {}}
    for s in seeds:
        files, entry = {}, {}
        for f, cell, what, ctrl in CELLS:
            if f not in files:
                files[f] = json.load(open(ROOT / "results" / s / f"{f}_n100.json"))["rows"]
            rows = files[f]
            both = [r for r in rows if "argmax" in r["cells"].get(cell, {}) and "argmax" in r["cells"].get(ctrl, {})]
            entry[f"{f}: {what}"] = {
                "file": f"results/{s}/{f}_n100.json", "cell": cell, "control": ctrl,
                "removal": share(rows, cell), "random": share(rows, ctrl), "same_answer_donor": share(rows, REFERENCE),
                "removal_minus_random": bootstrap([switched(r, r["cells"][cell]) - switched(r, r["cells"][ctrl]) for r in both], stat=np.mean)}
        out["seeds"][s] = entry
    path = ROOT / "results" / "removal_switch_summary.json"
    json.dump(out, open(path, "w"), indent=1)
    print("| Experiment and what is removed | Seed | n | Removal | Random control | Removal minus random | Same-answer donor |")
    print("|---|---|---|---|---|---|---|")
    for key in out["seeds"][seeds[0]]:
        for s in seeds:
            e = out["seeds"][s][key]
            d = e["removal_minus_random"]
            print(f"| {key} | {s[-1]} | {e['removal']['n']} | {e['removal']['point']:.2f} [{e['removal']['lo']:.2f}, {e['removal']['hi']:.2f}] | "
                  f"{e['random']['point']:.2f} | {d['point']:+.2f} [{d['lo']:+.2f}, {d['hi']:+.2f}] | {e['same_answer_donor']['point']:.2f} |")
    print(f"written: {path}")


if __name__ == "__main__":
    main()
