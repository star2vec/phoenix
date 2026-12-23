#!/usr/bin/env python3
"""strip: the positions the model runs through, as one row of boxes (SVG and PNG).

Left to right: the graph and the question, thought 1, the middle thoughts, the
last thought, and the answer position, where the first-layer MLP is marked as
a small box. The plain version carries no numbers and serves as the legend for
the strips of the edit figures (strip_edits.py), which reuse row() from this
file so that every strip has the same shape.

An illustration, not data: it reads no result file.

    .venv/bin/python post/figs/strip.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import drawing as D  # noqa: E402
import style as S  # noqa: E402

# (key, words on the box, width) in the order the model reads them.
BOXES = (("graph", ("graph and", "question"), 128),
         ("first", ("thought 1",), 96),
         ("middle", ("middle", "thoughts"), 104),
         ("last", ("last", "thought"), 96),
         ("answer", ("answer", "position"), 136))
THOUGHTS = ("first", "middle", "last")
GAP = 30          # the arrow between two boxes
BOX_H = 76        # every box but the answer position
ANSWER_H = 112    # the answer position, tall enough to hold the MLP box
MLP = (110, 28)   # the MLP box inside the answer position
HATCH_ID = "removed"


def hatch_def(color):
    """The pattern row() uses for hatch; put it once in the drawing's body."""
    return (f'<defs><pattern id="{HATCH_ID}" width="9" height="9" patternUnits="userSpaceOnUse" patternTransform="rotate(45)">'
            f'<rect width="9" height="9" fill="#ffffff"/><line x1="0" y1="0" x2="0" y2="9" stroke="{color}" stroke-width="3.2"/>'
            '</pattern></defs>\n')


def cross(cx, cy, half=9, width=3.2):
    """An X centred at (cx, cy), with a white edge so it reads over lines and fills."""
    out = ""
    for w, c in ((width + 3.5, "#ffffff"), (width, S.INK)):
        for s in (1, -1):
            out += (f'<line x1="{cx - half:.1f}" y1="{cy - s * half:.1f}" x2="{cx + half:.1f}" y2="{cy + s * half:.1f}" '
                    f'stroke="{c}" stroke-width="{w}" stroke-linecap="round"/>\n')
    return out


def row_width():
    return sum(w for *_, w in BOXES) + GAP * (len(BOXES) - 1)


def row(x0, cy, fill=None, hatch=(), mlp_label="first-layer MLP", mlp_cut=False):
    """One strip with its left edge at x0, centred vertically on cy.

    fill maps a box key to a fill colour (a replaced box, its words turn
    white); hatch lists boxes drawn hatched (an edit inside the box, the
    pattern of hatch_def); mlp_label names the small box in the answer
    position and mlp_cut crosses it out. Returns (svg, boxes), boxes mapping
    each key, and "mlp", to its (x, y, w, h), so a figure can draw on top.
    """
    fill = fill or {}
    out, boxes, x = "", {}, x0
    for i, (key, words, w) in enumerate(BOXES):
        h = ANSWER_H if key == "answer" else BOX_H
        f = fill.get(key)
        ink = "#ffffff" if f else S.INK
        y = cy - h / 2
        if key == "middle":  # several thoughts: a second outline peeks out behind
            back = f or ("url(#%s)" % HATCH_ID if key in hatch else "#ffffff")
            out += f'<rect x="{x + 5}" y="{y - 5}" width="{w}" height="{h}" rx="9" fill="{back}" stroke="{S.INK}" stroke-width="1.6"/>\n'
        body = f or ("url(#%s)" % HATCH_ID if key in hatch else "#ffffff")
        out += f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="9" fill="{body}" stroke="{S.INK if not f else f}" stroke-width="1.6"/>\n'
        text_cy = cy - 22 if key == "answer" else cy
        for j, s in enumerate(words):
            ty = text_cy + 6 + (j - (len(words) - 1) / 2) * 21
            if key in hatch and not f:  # a white plate keeps the words readable over the hatching
                tw = 8.6 * len(s) + 8
                out += f'<rect x="{x + w / 2 - tw / 2:.1f}" y="{ty - 15:.1f}" width="{tw:.1f}" height="20" rx="3" fill="#ffffff"/>\n'
            out += D.text(x + w / 2, ty, s, size=17, anchor="middle", color=ink)
        boxes[key] = (x, y, w, h)
        if key == "answer":
            mw, mh = MLP
            mx, my = x + (w - mw) / 2, cy + h / 2 - mh - 12
            out += f'<rect x="{mx}" y="{my}" width="{mw}" height="{mh}" rx="5" fill="#ffffff" stroke="{S.INK_2}" stroke-width="1.4"/>\n'
            out += D.text(mx + mw / 2, my + mh / 2 + 5, mlp_label, size=13, anchor="middle", color=S.INK_2)
            if mlp_cut:  # the X sits just above the box's corner, clear of its words
                out += cross(mx + mw - 6, my - 8, half=8)
            boxes["mlp"] = (mx, my, mw, mh)
        x += w
        if i < len(BOXES) - 1:
            start = x + (10 if key == "middle" else 5)  # clear of the outline behind the middle thoughts
            out += D.arrow(start, cy, x + GAP - 4, cy, width=2.0, head=9)
            x += GAP
    return out, boxes


def main():
    W = 800
    H = ANSWER_H + 48
    svg, _ = row((W - row_width()) / 2, H / 2)
    D.write("strip", W, H, svg)


if __name__ == "__main__":
    main()
