"""The one example graph used in every drawing of the post, and the SVG helpers that draw it.

The graph is an illustration, not a problem from the data files, but it has
the real task's shape: nodes are numbers, the problem is a list of directed
edges, two candidates and a root; one candidate is three steps from the root
and the other cannot be reached; both candidates have no outgoing edge.
Colours are those of the data figures (style.py): blue always means reached,
grey not reached, an orange ring a candidate.
"""

import math
import subprocess
from pathlib import Path

import style as S

ROOT, WINNER, OTHER = 0, 9, 7
CANDIDATES = (WINNER, OTHER)
# Numbers rise with the number of steps from a start node (0 or 1), as in the real data.
# Edge order as it would appear in the prompt (shuffled, as in the real task).
EDGES = [(3, 6), (0, 2), (4, 7), (2, 5), (1, 4), (6, 9), (0, 3), (5, 8), (4, 5), (3, 5)]
# Node positions in a 560 x 340 box; x grows with the number of steps from the root.
POS = {0: (50, 220), 2: (190, 150), 3: (190, 290), 5: (340, 150), 6: (340, 290), 8: (490, 150), 9: (490, 290),
       1: (190, 40), 4: (340, 40), 7: (490, 40)}
STEPS = {0: 0, 2: 1, 3: 1, 5: 2, 6: 2, 8: 3, 9: 3}  # steps from the root; nodes 1, 4, 7 cannot be reached
PATH = [(0, 3), (3, 6), (6, 9)]                      # the only way to the winning candidate

R = 23                                   # node radius
REACHED, NOT_REACHED, NOT_REACHED_INK = S.BLUE, "#e6e5e1", S.GREY
FONT = "Arial, Helvetica, sans-serif"


def prompt_text():
    """The example as the model reads it, up to the root (the layout of src/phoenix/prompts.py render).

    In the real prompt the root is followed by one slot per thought and then the answer marker [A];
    example_graph.py draws those.
    """
    body = " | ".join(f"{s} {t}" for s, t in EDGES)
    return f"{body} [Q] {CANDIDATES[0]} {CANDIDATES[1]} [R] {ROOT}"


def reached_after(thought):
    """Nodes lit after a given thought: everything within that many steps of the root."""
    return {n for n, d in STEPS.items() if d <= thought}


def _arrow_head(xb, yb, ux, uy, color, h=11, w=5.5):
    px, py = -uy, ux
    pts = f"{xb:.1f},{yb:.1f} {xb - ux * h + px * w:.1f},{yb - uy * h + py * w:.1f} {xb - ux * h - px * w:.1f},{yb - uy * h - py * w:.1f}"
    return f'<polygon points="{pts}" fill="{color}"/>\n'


def arrow(x0, y0, x1, y1, color=None, width=2.4, head=11, dash=""):
    """A straight arrow from (x0, y0) to (x1, y1)."""
    color = color or S.INK_2
    L = math.hypot(x1 - x0, y1 - y0)
    ux, uy = (x1 - x0) / L, (y1 - y0) / L
    d = f' stroke-dasharray="{dash}"' if dash else ""
    return (f'<line x1="{x0:.1f}" y1="{y0:.1f}" x2="{x1 - ux * head * 0.8:.1f}" y2="{y1 - uy * head * 0.8:.1f}" '
            f'stroke="{color}" stroke-width="{width}" stroke-linecap="round"{d}/>\n' + _arrow_head(x1, y1, ux, uy, color, head, head / 2))


def curve(p0, p1, p2, p3, color=None, width=2.4, head=11):
    """A cubic curve from p0 to p3 with control points p1 and p2; head=0 leaves the arrow head off."""
    color = color or S.INK_2
    out = (f'<path d="M {p0[0]:.1f},{p0[1]:.1f} C {p1[0]:.1f},{p1[1]:.1f} {p2[0]:.1f},{p2[1]:.1f} {p3[0]:.1f},{p3[1]:.1f}" '
           f'fill="none" stroke="{color}" stroke-width="{width}" stroke-linecap="round"/>\n')
    if head:
        L = math.hypot(p3[0] - p2[0], p3[1] - p2[1])
        out += _arrow_head(p3[0], p3[1], (p3[0] - p2[0]) / L, (p3[1] - p2[1]) / L, color, head, head / 2)
    return out


def on_curve(p0, p1, p2, p3, t):
    """Point and direction (degrees) of a cubic curve at t."""
    q = [(1 - t) ** 3, 3 * (1 - t) ** 2 * t, 3 * (1 - t) * t ** 2, t ** 3]
    x, y = (sum(c * p[i] for c, p in zip(q, (p0, p1, p2, p3))) for i in (0, 1))
    d = [3 * (1 - t) ** 2, 6 * (1 - t) * t, 3 * t ** 2]
    tx, ty = (sum(c * (b[i] - a[i]) for c, a, b in zip(d, (p0, p1, p2), (p1, p2, p3))) for i in (0, 1))
    return x, y, math.degrees(math.atan2(ty, tx))


def node_xy(n, dx=0, dy=0, scale=1.0):
    return POS[n][0] * scale + dx, POS[n][1] * scale + dy


def graph(dx=0, dy=0, lit=None, labels="side", skip_edges=(), candidate_labels=None, scale=1.0, r=R, glow=False):
    """SVG for the example graph with its top-left corner at (dx, dy).

    lit=None draws every node plain (white, dark outline); otherwise lit is the
    set of reached nodes, drawn blue, and all others are grey. An edge is lit
    when both its ends are. Candidates always carry the orange ring;
    candidate_labels maps a candidate to the words beside it (default
    "candidate"). labels is "side" (candidate words to the right), "stacked"
    (above the top candidate, below the bottom one), "root" (the root only) or
    None. scale shrinks or stretches the positions; r is the node radius, and
    the numbers and labels follow it. glow puts a soft halo behind lit nodes.
    """
    k = r / R
    ring, font = r + 7 * k, 20 * k
    out = []
    for a, b in EDGES:
        if (a, b) in skip_edges:
            continue
        on = lit is None or (a in lit and b in lit)
        col = S.INK_2 if lit is None else (REACHED if on else S.GREY_LIGHT)
        (x0, y0), (x1, y1) = node_xy(a, dx, dy, scale), node_xy(b, dx, dy, scale)
        L = math.hypot(x1 - x0, y1 - y0)
        ux, uy = (x1 - x0) / L, (y1 - y0) / L
        g0, g1 = r + 3 * k, (ring + 5 * k if b in CANDIDATES else r + 5 * k)  # stop at the node (or its ring)
        out.append(arrow(x0 + ux * g0, y0 + uy * g0, x1 - ux * g1, y1 - uy * g1, col, (2.4 if on else 2.0) * max(k, 0.75), 11 * max(k, 0.7)))
    for n in POS:
        x, y = node_xy(n, dx, dy, scale)
        if lit is None:
            fill, stroke, ink = "#ffffff", S.INK, S.INK
        elif n in lit:
            fill, stroke, ink = REACHED, REACHED, "#ffffff"
            if glow:
                out.insert(0, f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{r * (2.0 if n == WINNER else 1.6):.1f}" fill="{REACHED}" opacity="{0.55 if n == WINNER else 0.35}" filter="url(#blur)"/>\n')
        else:
            fill, stroke, ink = NOT_REACHED, S.GREY_LIGHT, NOT_REACHED_INK
        if n in CANDIDATES:
            out.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{ring:.1f}" fill="none" stroke="{S.ORANGE}" stroke-width="{3.5 * max(k, 0.7):.1f}"/>\n')
        out.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{r}" fill="{fill}" stroke="{stroke}" stroke-width="{(3.5 if n == ROOT else 2) * max(k, 0.7):.1f}"/>\n')
        out.append(f'<text x="{x:.1f}" y="{y + font * 0.35:.1f}" font-family="{FONT}" font-size="{font:.1f}" font-weight="bold" text-anchor="middle" fill="{ink}">{n}</text>\n')
    if labels:
        size = max(15, 18 * k)
        x, y = node_xy(ROOT, dx, dy, scale)
        out.append(text(x, y + r + size + 6, "root", size=size, anchor="middle"))
        for c in CANDIDATES if labels in ("side", "stacked") else ():
            x, y = node_xy(c, dx, dy, scale)
            words = (candidate_labels or {}).get(c, "candidate")
            if labels == "side":
                out.append(text(x + ring + 9, y + 6, words, size=size))
            else:
                up = y < node_xy(ROOT, dx, dy, scale)[1]
                out.append(text(x, y - ring - 10 if up else y + ring + size + 4, words, size=size, anchor="middle"))
    return "".join(out)


N_THOUGHTS = 3  # the winning candidate is three steps from the root, so the model gets three thought slots


def thought_cells(k):
    """Thought k as a cartoon: ten cells, one per node in number order, blue if that node is reached by step k."""
    lit = reached_after(k)
    return [REACHED if n in lit else NOT_REACHED for n in sorted(POS)]


def strip(cx, cy, cells, cw=13, ch=24, angle=0, glow=False, numbers=False, cut=False):
    """A thought: a small strip of cells centred at (cx, cy), optionally turned and glowing.

    numbers writes each cell's node number in it. cut draws two strokes across the middle of the strip.
    """
    w = cw * len(cells)
    out = f'<g transform="translate({cx:.1f},{cy:.1f}) rotate({angle:.1f})">\n'
    if glow:
        out += f'<rect x="{-w / 2 - 6}" y="{-ch / 2 - 6}" width="{w + 12}" height="{ch + 12}" rx="8" fill="{REACHED}" opacity="0.5" filter="url(#blur)"/>\n'
    out += f'<rect x="{-w / 2 - 2}" y="{-ch / 2 - 2}" width="{w + 4}" height="{ch + 4}" rx="4" fill="#ffffff" stroke="{S.INK}" stroke-width="1.6"/>\n'
    for i, c in enumerate(cells):
        out += f'<rect x="{-w / 2 + i * cw + 0.8:.1f}" y="{-ch / 2 + 0.8}" width="{cw - 1.6}" height="{ch - 1.6}" rx="1.5" fill="{c}"/>\n'
        if numbers:
            out += text(-w / 2 + (i + 0.5) * cw, ch * 0.2, str(i), size=ch * 0.5, anchor="middle", weight="bold",
                        color="#ffffff" if c == REACHED else NOT_REACHED_INK)
    if cut:
        for off in (-7, 5):
            out += (f'<line x1="{off - 6}" y1="{ch / 2 + 11}" x2="{off + 8}" y2="{-ch / 2 - 11}" stroke="#ffffff" stroke-width="8" stroke-linecap="round"/>\n'
                    f'<line x1="{off - 6}" y1="{ch / 2 + 11}" x2="{off + 8}" y2="{-ch / 2 - 11}" stroke="{S.INK}" stroke-width="3.5" stroke-linecap="round"/>\n')
    return out + "</g>\n"


def robot(cx, cy, scale=1.0):
    """The model: one plain robot, the same in every drawing; (cx, cy) is the centre of its head.

    Local size is about 116 wide (with the ears) and 166 tall (antenna at -68, feet at 98).
    Neutral colours only, so that blue, grey and orange keep their meanings on the graph.
    """
    ink, soft = S.INK, S.GREY_LIGHT
    b = f'<g transform="translate({cx},{cy}) scale({scale})" stroke="{ink}" stroke-width="3" stroke-linejoin="round" stroke-linecap="round">\n'
    b += f'<line x1="0" y1="-40" x2="0" y2="-57"/>\n<circle cx="0" cy="-62" r="5.5" fill="{soft}"/>\n'
    b += f'<rect x="-58" y="-12" width="10" height="24" rx="4" fill="{soft}"/>\n<rect x="48" y="-12" width="10" height="24" rx="4" fill="{soft}"/>\n'
    b += f'<rect x="-19" y="78" width="12" height="20" rx="5" fill="{soft}"/>\n<rect x="7" y="78" width="12" height="20" rx="5" fill="{soft}"/>\n'
    b += f'<rect x="-40" y="52" width="11" height="24" rx="5.5" fill="{soft}"/>\n<rect x="29" y="52" width="11" height="24" rx="5.5" fill="{soft}"/>\n'
    b += f'<rect x="-9" y="38" width="18" height="10" fill="{soft}"/>\n<rect x="-28" y="46" width="56" height="38" rx="13" fill="#ffffff"/>\n'
    b += '<rect x="-50" y="-40" width="100" height="80" rx="24" fill="#ffffff"/>\n'
    for ex in (-19, 19):
        b += f'<circle cx="{ex}" cy="-3" r="6" fill="{ink}" stroke="none"/>\n'
    b += '<path d="M -8,15 Q 0,22 8,15" fill="none" stroke-width="2.6"/>\n'
    return b + "</g>\n"


def key_row(cx, y, size=17):
    """The colour key, centred on cx: reached, not reached, candidate."""
    items = (("reached", REACHED, REACHED, False), ("not reached", NOT_REACHED, S.GREY_LIGHT, False), ("candidate", "#ffffff", S.INK, True))
    widths = [34 + len(w) * size * 0.52 + 34 for w, *_ in items]
    x = cx - sum(widths) / 2 + 17
    out = ""
    for (w, fill, stroke, ring), wd in zip(items, widths):
        if ring:
            out += f'<circle cx="{x:.1f}" cy="{y}" r="16" fill="none" stroke="{S.ORANGE}" stroke-width="3"/>\n'
        out += f'<circle cx="{x:.1f}" cy="{y}" r="11" fill="{fill}" stroke="{stroke}" stroke-width="2"/>\n' + text(x + 24, y + size * 0.35, w, size=size)
        x += wd
    return out


def text(x, y, s, size=18, anchor="start", color=None, weight="normal", family=FONT):
    return (f'<text x="{x}" y="{y}" font-family="{family}" font-size="{size}" font-weight="{weight}" '
            f'text-anchor="{anchor}" fill="{color or S.INK}">{s}</text>\n')


def write(name, width, height, body):
    """Write post/figs/<name>.svg (viewBox width x height) and a PNG of it 1600 px wide."""
    defs = ('<defs>\n<filter id="blur" x="-80%" y="-80%" width="260%" height="260%"><feGaussianBlur stdDeviation="9"/></filter>\n'
            f'<linearGradient id="sky" x1="0" y1="0" x2="1" y2="1"><stop offset="0" stop-color="#e9f1fb"/><stop offset="1" stop-color="#ffffff"/></linearGradient>\n'
            f'<linearGradient id="beam" x1="0" y1="0" x2="1" y2="0"><stop offset="0" stop-color="{S.RAMP[0]}" stop-opacity="0.34"/>'
            f'<stop offset="1" stop-color="{S.RAMP[0]}" stop-opacity="0"/></linearGradient>\n</defs>\n')
    svg = (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="{width}" height="{height}">\n'
           f'{defs}<rect width="{width}" height="{height}" fill="#ffffff"/>\n{body}</svg>\n')
    out = S.OUT / f"{name}.svg"
    out.write_text(svg)
    png = out.with_suffix(".png")
    chrome = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
    subprocess.run([chrome, "--headless=new", "--disable-gpu", "--hide-scrollbars", f"--window-size={width},{height}",
                    f"--force-device-scale-factor={1600 / width}", f"--screenshot={png}", out.as_uri()],
                   check=True, capture_output=True)
    print(f"wrote {out} and {png}")
