#!/usr/bin/env python3
"""The intro drawings and the header image of the post: loop, task, search, header (SVG and PNG each).

Illustrations, not data: they read no result file and carry no result number.
All four reuse the example graph, the robot and the thought strips of drawing.py.

    .venv/bin/python post/figs/intro_drawings.py [loop task search header]
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import drawing as D  # noqa: E402
import style as S  # noqa: E402


def loop():
    """Two ways to reason in steps: each step written out as a word, or passed back as a vector."""
    W, H = 800, 432
    body = f'<line x1="400" y1="30" x2="400" y2="{H - 30}" stroke="{S.GREY_LIGHT}" stroke-width="1.5"/>\n'
    panels = ((200, "Writes each step as a word", "word", "The step is written down, then read back in."),
              (600, "Passes a vector back to itself", "thought", "The step is never written down."))
    for cx, title, name, note in panels:
        body += D.text(cx, 44, title, size=20, anchor="middle", weight="bold")
        body += D.curve((cx + 58, 258), (cx + 150, 254), (cx + 145, 128), (cx + 66, 128), head=0)
        body += D.curve((cx - 66, 128), (cx - 145, 128), (cx - 150, 254), (cx - 59, 258))
        if name == "word":
            body += f'<rect x="{cx - 34}" y="110" width="68" height="36" rx="6" fill="#ffffff" stroke="{S.INK}" stroke-width="1.6"/>\n'
            body += D.text(cx, 135, "“6”", size=20, anchor="middle", family="Menlo, Consolas, monospace")
        else:
            body += D.strip(cx, 128, D.thought_cells(2))
        body += D.text(cx, 96, name, anchor="middle")
        body += D.arrow(cx - 185, 290, cx - 62, 290) + D.text(cx - 128, 315, "problem", size=17, anchor="middle", color=S.INK_2)
        body += D.arrow(cx + 62, 290, cx + 185, 290) + D.text(cx + 120, 315, "answer", size=17, anchor="middle", color=S.INK_2)
        body += D.robot(cx, 272, scale=0.95)
        body += D.text(cx, 404, note, size=17, anchor="middle", color=S.INK_2)
    D.write("loop", W, H, body)


def task():
    """The example graph with the root and the two candidates marked, and the question."""
    W, H = 800, 480
    body = D.text(400, 52, "Which candidate can be reached from the root?", size=24, anchor="middle", weight="bold")
    body += D.graph(dx=90, dy=85)
    body += D.text(400, 452, "Arrows can only be followed forwards.", size=17, anchor="middle", color=S.INK_2)
    D.write("task", W, H, body)


def search():
    """The same graph after each of the three thoughts, reached nodes lit, with that step's thought strip below."""
    W, H = 800, 372
    sc = 0.48
    body = ""
    centres = []
    for i in (1, 2, 3):
        dx = 8 + (i - 1) * 262
        cx = dx + 270 * sc
        centres.append(cx)
        body += D.graph(dx=dx, dy=22, lit=D.reached_after(i), labels="root", scale=sc, r=16)
        body += D.strip(cx, 246, D.thought_cells(i), cw=20, ch=27, numbers=True)
        body += D.text(cx, 288, f"thought {i}", anchor="middle")
    for a, b in zip(centres, centres[1:]):
        body += D.arrow(a + 108, 246, b - 108, 246)
    body += D.key_row(400, 338)
    D.write("search", W, H, body)


def header():
    """The banner: the robot reads the graph, thoughts loop back into it, the search spreads, one thought is cut, the winner stays lit."""
    W, H = 1200, 600
    sc, r, dx, dy = 1.15, 26, 520, 118
    body = f'<rect width="{W}" height="{H}" fill="url(#sky)"/>\n'
    rx, ry = 265, 378                                  # the centre of the robot's head
    body += f'<polygon points="{rx + 62},{ry - 5} {dx + 30},{dy - 20} {dx + 30},{dy + 420}" fill="url(#beam)"/>\n'
    # The search spreading from the root: three wave fronts, each just past one column of reached nodes.
    x0, y0 = D.node_xy(D.ROOT, dx, dy, sc)
    import math
    for rad, half in ((228, 38), (392, 21), (562, 14)):
        a = math.radians(half)
        body += (f'<path d="M {x0 + rad * math.cos(a):.1f},{y0 - rad * math.sin(a):.1f} A {rad} {rad} 0 0 1 {x0 + rad * math.cos(a):.1f},{y0 + rad * math.sin(a):.1f}" '
                 f'fill="none" stroke="{D.REACHED}" stroke-width="3" opacity="0.28" stroke-linecap="round"/>\n')
    lit = D.reached_after(3)
    body += D.graph(dx=dx, dy=dy, lit=lit, labels="stacked", scale=sc, r=r, glow=True)
    # The chain of thoughts: out of the robot's head on the right, over the top, back in on the left.
    hy, top = ry - 12, 132
    right = ((rx + 77, hy), (rx + 165, hy - 20), (rx + 152, top), (rx, top))
    left = ((rx, top), (rx - 152, top), (rx - 165, hy - 20), (rx - 79, hy))
    body += D.curve(*right, color=S.RAMP[1], width=3.2, head=0) + D.curve(*left, color=S.RAMP[1], width=3.2, head=15)
    for seg, t, k in ((right, 0.47, 1), (right, 1.0, 2), (left, 0.53, 3)):
        x, y, ang = D.on_curve(*seg, t)
        body += D.strip(x, y, D.thought_cells(k), cw=14, ch=32, angle=ang + 180, glow=True, cut=(k == 3))
        if k == 3:  # the cut is inside the thought, not on the graph
            body += D.text(x - 34, y + 8, "cut", size=22, anchor="end")
    body += D.text(rx, top - 34, "thought", size=22, anchor="middle")
    body += D.robot(rx, ry, scale=1.3)
    D.write("header", W, H, body)


if __name__ == "__main__":
    todo = sys.argv[1:] or ["loop", "task", "search", "header"]
    for name in todo:
        {"loop": loop, "task": task, "search": search, "header": header}[name]()
