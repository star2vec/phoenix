#!/usr/bin/env python3
"""example_graph.svg/.png: the example graph every drawing reuses, with its markings and its text form.

    .venv/bin/python post/figs/example_graph.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import drawing as D  # noqa: E402
import style as S  # noqa: E402


def key(x, y, fill, stroke, ink, label, ring=False):
    out = ""
    if ring:
        out += f'<circle cx="{x}" cy="{y}" r="21" fill="none" stroke="{S.ORANGE}" stroke-width="3"/>\n'
    out += f'<circle cx="{x}" cy="{y}" r="15" fill="{fill}" stroke="{stroke}" stroke-width="2"/>\n'
    return out + D.text(x + 30, y + 6, label)


def main():
    W, H = 800, 590
    body = D.graph(dx=40, dy=30, candidate_labels={D.WINNER: "can be reached", D.OTHER: "cannot be reached"})
    body += key(630, 210, "#ffffff", S.INK, S.INK, "candidate", ring=True)
    body += f'<line x1="40" y1="425" x2="760" y2="425" stroke="{S.GREY_LIGHT}" stroke-width="1"/>\n'
    body += D.text(40, 462, "The same problem as the model reads it:", color=S.INK_2)
    mono = "Menlo, Consolas, monospace"
    edges, tail = D.prompt_text().split(" [Q] ")
    body += D.text(40, 497, edges, size=17, family=mono)
    body += D.text(40, 530, "[Q] " + tail, size=17, family=mono)
    x = 40 + len("[Q] " + tail) * 10.25 + 14          # the three thought slots, then the answer marker
    for i in range(D.N_THOUGHTS):
        body += f'<rect x="{x:.1f}" y="510" width="78" height="27" rx="5" fill="#f3f6fb" stroke="{S.RAMP[1]}" stroke-width="1.6" stroke-dasharray="5 3"/>\n'
        body += D.text(x + 39, 529, "thought", size=15, anchor="middle", color=S.RAMP[2])
        x += 86
    body += D.text(x + 4, 530, "[A]", size=17, family=mono)
    body += D.text(40, 566, "edges as “from to”, the two candidates, the root, one slot per thought, then the answer", size=15, color=S.INK_2)
    D.write("example_graph", W, H, body)


if __name__ == "__main__":
    main()
