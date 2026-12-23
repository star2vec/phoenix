#!/usr/bin/env python3
"""strip_other, strip_same, strip_cuts: the edit experiments as thought strips (SVG and PNG each).

One strip per row (the shape of strip.py), the edited boxes marked, and at
the right end the range over trained models of the row's share. Every share
is over the graphs the unedited model answers correctly (its top answer is
the correct candidate) and uses the top answer after the edit:
src/phoenix/switched.py for "switched", the same top answer for "correct".
The script computes every number from the per-graph rows and prints them per
trained model; nothing is typed in.

strip_other: thoughts from a graph with the same two candidates where the
  other one is reachable; share switched to the other candidate.
  results/seed0 and seed1/baseline_transplant_n100.json, cells
  matched_donor/{first,intermediates,final,all}. These runs use 100 training
  graphs, so each graph's candidates come from the row's info.label_swap.pair
  (correct candidate first; it equals the unedited top answer on every row).
strip_same: thoughts from a graph with the same answer; share correct.
  results/seed<s>/necessity_n100.json same_answer_donor/all;
  recovery_n100.json thoughtK/same_answer/alone, thoughtK/same_answer/plus_removal
  and qk_removal (the reference row). Four trained models, test graphs 0-99.
strip_cuts: cuts at the answer on top of the attention removal; share correct.
  recovery_n100.json qk_removal, mlp/answer/L1/mean/plus_removal,
  mlp/answer/L2/mean/plus_removal and mlp/latent/both/mean/plus_removal (the
  last two make one row, "any other MLP", whose range spans both cells);
  masking_n100.json all_routes/path/plus_removal. Four trained models.

    .venv/bin/python post/figs/strip_edits.py
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import drawing as D  # noqa: E402
import strip as T  # noqa: E402
import style as S  # noqa: E402

sys.path.insert(0, str(S.REPO / "src" / "phoenix"))
from switched import candidates  # noqa: E402

W = 800
SC = 0.86                     # the strip is drawn at this scale
LEFT = 16
SHARE_X = LEFT + T.row_width() * SC + 30
REPLACED = S.BLUE
REMOVAL = ("first", "middle")  # the attention removal edits these thoughts, never the last
HATCH = S.GREY


def rows_of(run, name):
    return json.load(open(S.REPO / "results" / run / name))["rows"]


def test_pair(r):
    return candidates(r["gi"])


def own_pair(r):
    return tuple(r["info"]["label_swap"]["pair"])


def shares(runs, sources, kind):
    """Per trained model, the share (percent) and its count, for one or more (file, cell) sources."""
    out = []
    for run in runs:
        for name, cell, pair in sources:
            rs = [r for r in rows_of(run, name) if "argmax" in r["cells"].get(cell, {})]
            ok = [r for r in rs if r["baseline"]["argmax"] == pair(r)[0]]
            want = 1 if kind == "switched" else 0
            v = [r["cells"][cell]["argmax"] == pair(r)[want] for r in ok]
            out.append({"run": run, "cell": f"{name}:{cell}", "share": 100 * sum(v) / len(v), "n": len(ok), "n_ran": len(rs)})
    return out


def span(vals):
    lo, hi = round(min(vals)), round(max(vals))
    return f"{lo}%" if lo == hi else f"{lo}–{hi}%"


def report(title, label, per):
    print(f"{title} | {label}: {span([p['share'] for p in per])}")
    for p in per:
        print(f"    {p['run']} {p['cell']}: {p['share']:.1f}% of {p['n']} answered correctly ({p['n_ran']} ran)")


def cut_arc(boxes, src, depth, land):
    """A crossed-out attention arrow from under box src back to the graph box.

    The arrow bottoms out depth below the graph box and lands at the share land
    of the graph box's width, so nested arrows do not cross.
    """
    sx, sy, sw, sh = boxes[src]
    gx, gy, gw, gh = boxes["graph"]
    p0, p3 = (sx + sw * 0.5, sy + sh + 3), (gx + gw * land, gy + gh + 4)
    level = gy + gh + depth
    p1, p2 = (p0[0], level), (p3[0], level)
    x, y, _ = D.on_curve(p0, p1, p2, p3, 0.5)
    return D.curve(p0, p1, p2, p3, color=S.INK_2, width=1.8, head=9) + T.cross(x, y, half=7, width=2.6)


def figure(name, header, rows, note_lines, key):
    """rows: (label, row kwargs, overlay(boxes) -> svg or None, extra space below the strip, share text)."""
    strip_h = T.ANSWER_H * SC
    y, body = 58, T.hatch_def(HATCH)
    body += D.text(SHARE_X, 30, header[0], size=14, color=S.INK_2) + D.text(SHARE_X, 48, header[1], size=14, color=S.INK_2)
    for label, kw, overlay, below, share in rows:
        body += D.text(LEFT, y + 8, label, size=15, weight="bold")
        cy = y + 22 + strip_h / 2
        svg, boxes = T.row(0, T.ANSWER_H / 2, **kw)
        if overlay:
            svg += overlay(boxes)
        body += f'<g transform="translate({LEFT},{cy - strip_h / 2:.1f}) scale({SC})">\n{svg}</g>\n'
        body += D.text(SHARE_X, cy + 10, share, size=26, weight="bold")
        y = cy + strip_h / 2 + below * SC + 26
    x = LEFT
    for kind, words in key:  # the key, in one line
        if kind == "replaced":
            body += f'<rect x="{x}" y="{y - 4}" width="26" height="18" rx="4" fill="{REPLACED}"/>\n'
        elif kind == "hatch":
            body += f'<rect x="{x}" y="{y - 4}" width="26" height="18" rx="4" fill="url(#{T.HATCH_ID})" stroke="{S.INK}" stroke-width="1.2"/>\n'
        else:
            body += T.cross(x + 13, y + 5, half=7, width=2.6)
        body += D.text(x + 34, y + 10, words, size=14)
        x += 34 + 7.4 * len(words) + 30
    y += 30
    for line in note_lines:
        body += D.text(LEFT, y + 6, line, size=13, color=S.INK_2)
        y += 19
    D.write(name, W, int(y + 8), body)


def strip_other():
    src = lambda c: [("baseline_transplant_n100.json", f"matched_donor/{c}", own_pair)]  # noqa: E731
    runs = ("seed0", "seed1")
    spec = (("first thought only", "first", {"first": REPLACED}),
            ("every thought except the last", "intermediates", {"first": REPLACED, "middle": REPLACED}),
            ("last thought only", "final", {"last": REPLACED}),
            ("every thought", "all", {k: REPLACED for k in T.THOUGHTS}))
    rows, counts = [], set()
    for label, cell, fill in spec:
        per = shares(runs, src(cell), "switched")
        report("other", label, per)
        counts |= {p["n"] for p in per}
        rows.append((label, {"fill": fill}, None, 0, span([p["share"] for p in per])))
    figure("strip_other", ("share switched to", "the other candidate"), rows,
           ("These runs use 100 training graphs and two of the four trained models.",
            f"Shares over the graphs the unedited model answers correctly ({span_n(counts)} per model)."),
           (("replaced", "thought taken from a graph with the same two candidates, where the other one is reachable"),))


def span_n(counts):
    return str(min(counts)) if min(counts) == max(counts) else f"{min(counts)}–{max(counts)}"


def strip_same():
    runs = S.SEEDS
    spec = (("every thought", [("necessity_n100.json", "same_answer_donor/all", test_pair)], {k: REPLACED for k in T.THOUGHTS}, ()),
            ("last thought only", [("recovery_n100.json", "thoughtK/same_answer/alone", test_pair)], {"last": REPLACED}, ()),
            ("last thought only, after the attention removal", [("recovery_n100.json", "thoughtK/same_answer/plus_removal", test_pair)],
             {"last": REPLACED}, REMOVAL),
            ("reference: the attention removal alone", [("recovery_n100.json", "qk_removal", test_pair)], {}, REMOVAL))
    rows, swap_n, ref_n = [], set(), set()
    for label, src, fill, hatch in spec:
        per = shares(runs, src, "correct")
        report("same", label, per)
        (ref_n if label.startswith("reference") else swap_n).update(p["n"] for p in per)
        rows.append((label, {"fill": fill, "hatch": hatch}, None, 0, span([p["share"] for p in per])))
    figure("strip_same", ("share still", "answered correctly"), rows,
           ("All four trained models, test graphs 0–99. Shares over the graphs the unedited model answers correctly",
            f"that have a graph with the same answer ({span_n(swap_n)} per model); the reference row over all graphs it answers correctly ({span_n(ref_n)})."),
           (("replaced", "thought taken from a graph with the same answer"), ("hatch", "attention directions removed")))


def strip_cuts():
    runs = S.SEEDS
    rec = lambda c: ("recovery_n100.json", c, test_pair)  # noqa: E731
    routes = lambda b: "".join(cut_arc(b, k, d, x) for k, d, x in (("first", 26, 0.86), ("middle", 40, 0.68), ("last", 54, 0.5), ("answer", 68, 0.32)))  # noqa: E731

    def other_mlps(b):
        x, y, w, h = b["last"]
        tw, th = 64, 26
        tx, ty = x + (w - tw) / 2, y + h + 10
        return (f'<rect x="{tx}" y="{ty}" width="{tw}" height="{th}" rx="5" fill="#ffffff" stroke="{S.INK_2}" stroke-width="1.4"/>\n'
                + D.text(tx + tw / 2, ty + th / 2 + 5, "its MLPs", size=13, anchor="middle", color=S.INK_2)
                + T.cross(tx + tw + 13, ty + th / 2, half=8))

    spec = (("the attention removal alone", [rec("qk_removal")], {}, None, 0),
            ("plus every remaining attention route to the path's edges cut",
             [("masking_n100.json", "all_routes/path/plus_removal", test_pair)], {}, routes, 64),
            ("plus, instead, the first-layer MLP at the answer position replaced by its average",
             [rec("mlp/answer/L1/mean/plus_removal")], {"mlp_cut": True}, None, 0),
            ("plus, instead, any other MLP replaced by its average",
             [rec("mlp/answer/L2/mean/plus_removal"), rec("mlp/latent/both/mean/plus_removal")],
             {"mlp_cut": True, "mlp_label": "second-layer MLP"}, other_mlps, 34))
    rows, counts = [], set()
    for label, src, kw, overlay, below in spec:
        per = shares(runs, src, "correct")
        report("cuts", label, per)
        counts |= {p["n"] for p in per}
        rows.append((label, {"hatch": REMOVAL, **kw}, overlay, below, span([p["share"] for p in per])))
    figure("strip_cuts", ("share still", "answered correctly"), rows,
           ("All four trained models, test graphs 0–99, over the graphs the unedited model answers correctly "
            f"({span_n(counts)} per model).",
            "Last row: the second-layer MLP at the answer position, or both MLPs at the last thought; the range spans both."),
           (("hatch", "attention directions removed"), ("cut", "attention route cut, or MLP replaced by its average")))


def main():
    strip_other()
    strip_same()
    strip_cuts()


if __name__ == "__main__":
    main()
