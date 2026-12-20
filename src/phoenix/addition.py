"""Experiment 13: add an unreached node to a thought and see whether the search
follows it. The mirror of the removals. Predictions in NOTES.md.

Two edits, reported side by side, each at one step with the thought's length kept:
  t1    thought 1 (pass 0); the added node is K-1 edges from the decoy
  pen   thought K-1 (pass K-2, the step before last); the added node is a
        parent of the decoy
A step is run on a graph only when the graph has a decoy-side node and a
neutral node for it (rules in pick_nodes).

Cells: add/<step>/<node>/<basis>/<strength>
  node      decoy_side      unreached, on the way to the decoy
            reached         a frontier node of the edited step, off the answer path
            neutral         unreached, leads to neither candidate
            random_matched  a random direction of the same size as the
                            decoy_side add (its measures are taken on the
                            decoy_side node's edges and children)
  basis     input_embedding
            probe           thought 1 only (the probe was fit there)
            qk              the directions layer-2 attention uses to find the
                            node's outgoing edges, all eight heads. Here the
                            attention change only shows the edit worked.
  strength  0.1, 0.2, 0.4, 0.8: the length of the added vector as a share
            of the thought's length, the same on every graph and at both
            steps. (The first pilot scaled by the thought's own coefficients;
            see NOTES.md.) What that "natural" size would have been is
            recorded per graph as a share (meta, natural_share): the median
            coefficient of the step's frontier nodes (input_embedding,
            probe), or the eight heads' coefficients on the answer-path edge
            they read (qk). For qk those coefficients still set the mix of
            the eight head directions.
reference/other_start: the same graph started from the other start node, on
graphs where the decoy is exactly K edges from it. Shows what the measures
look like when the decoy side is really reached.

Per cell: the answer split, dT, the change in the decoy's probability,
layer-2 attention from the edited position onto the node's outgoing edges
before and after, the inner-product readout of the node's children in the
next thought (and of its descendants in every later thought), and the
decoy's readout in the final thought. Writes results/<run>/addition_<mode>.json.

    python src/phoenix/addition.py --run-name seed0 --device cpu --mode pilot_wide
"""

import sys
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from common import (  # noqa: E402
    Prompt, covariates, donor_run, finish, graph_gen, graph_rng, header, load_runner, load_train,
    make_parser, random_donor, recipient_prompts, same_answer_donor, summarize, with_delta,
)
from measure import all_passes, answer_split, capture, fixed, intermediates, measure  # noqa: E402
from prompts import bfs_depths, on_path_nodes, reverse_distances  # noqa: E402
from qk_cells import LAYER, _Geometry, attention_on, head_direction, recorded_run  # noqa: E402
from sets import ROOT, require_file, test_pin  # noqa: E402
from stats import bootstrap  # noqa: E402

STEPS = ("t1", "pen")
STRENGTHS = (0.1, 0.2, 0.4, 0.8)  # added length over thought length
MEASURES = ("dT", "d_p_decoy", "e", "attn_node_gain", "attn_path_change", "child_readout_gain",
            "frac_children_as_reached", "decoy_final_readout_gain")


def unit(v):
    return v / v.norm().clamp_min(1e-12)


def pick_nodes(pr):
    """Per step, the three nodes. A node counts as one a thought can hold when
    it is not the other start node and has an incoming edge.
      decoy_side  unreached, exactly K - step edges from the decoy, no path to
                  the target; lowest label
      neutral     unreached, has an outgoing edge, no path to either
                  candidate; the label closest to the decoy_side node's
      reached     depth == step, off the answer path, has an outgoing edge;
                  lowest label (None when there is none; the cell is left out)
    """
    K, d = pr.K, pr.depths()
    other = 1 - pr.root if pr.root in (0, 1) else None
    d_other = bfs_depths(pr.edges, other) if other is not None else {}
    to_dec, to_tgt = reverse_distances(pr.edges, pr.decoy), reverse_distances(pr.edges, pr.target)
    out, has_in = {}, set()
    for s, t in pr.edges:
        out.setdefault(s, []).append(t)
        has_in.add(t)
    on = on_path_nodes(pr)
    holdable = [v for v in sorted(pr.nodes()) if v not in d and v != other and v in has_in]
    neutral_pool = [v for v in holdable if out.get(v) and v not in to_dec and v not in to_tgt]
    picks = {}
    for tag in STEPS:
        step = 1 if tag == "t1" else K - 1
        side = [v for v in holdable if to_dec.get(v) == K - step and v not in to_tgt]
        p = {"step": step, "pass": step - 1, "n_decoy_side": len(side), "n_neutral": len(neutral_pool),
             "decoy_side": None, "neutral": None, "reached": None}
        if not side:
            p.update(qualifies=False, reason="no_decoy_side_node")
        elif not neutral_pool:
            p.update(qualifies=False, reason="no_neutral_node")
        else:
            v = side[0]
            n = min(neutral_pool, key=lambda x: (abs(x - v), x))
            reached = [x for x, dep in sorted(d.items()) if dep == step and on.get(x) != step and out.get(x)]
            p.update(qualifies=True, reason=None, decoy_side=v, neutral=n,
                     reached=reached[0] if reached else None,
                     decoy_side_depth_from_other_start=d_other.get(v),
                     neutral_depth_from_other_start=d_other.get(n),
                     neutral_label_gap=n - v,
                     decoy_side_children_reached=sum(1 for c in out[v] if c in d),
                     decoy_side_children_unreached=sum(1 for c in out[v] if c not in d))
        picks[tag] = p
    return picks, {"other_start": other, "decoy_depth_from_other_start": d_other.get(pr.decoy),
                   "target_depth_from_other_start": d_other.get(pr.target)}


def add_vector(a, k, seen):
    """thought_edit: at pass k add `a` and rescale to the old length; every
    pass's thought (after the edit) is stored in `seen`."""
    def f(j, t):
        if j == k and a is not None:
            t2 = t + a.to(t)
            t = t2 / t2.norm().clamp_min(1e-12) * t.norm()
        seen[j] = t.detach().clone()
        return t
    return f


def node_directions(G, q, slots, role_w):
    """Per layer-2 head, the direction in thought space that the head's query
    maps onto the keys of the given edges. These edges are not being read, so
    the weights over an edge's tokens (source, target, separator) are copied
    from the head's attention on the answer-path edge it does read (role_w);
    the key is then averaged over the edges."""
    dirs = []
    for h in range(G.n_heads):
        keys = []
        for j in slots:
            slot = G.L["slots"][j]
            pos = [p for p in slot if p is not None]
            w = torch.tensor([role_w[h][i] for i, p in enumerate(slot) if p is not None], dtype=G.key0.dtype)
            w = w / w.sum() if float(w.sum()) > 1e-8 else torch.full_like(w, 1.0 / len(pos))
            keys.append((G.key0[h][pos, :] * w[:, None].to(G.key0.device)).sum(0))
        dirs.append(head_direction(G.WQ, G.gain, h, G.hd, torch.stack(keys).mean(0)))
    return dirs


def descendants_by_distance(edges, v, d):
    """{distance: nodes at that distance from v that the real search never reaches}."""
    by = {}
    for x, dist in bfs_depths(edges, v).items():
        if dist > 0 and x not in d:
            by.setdefault(dist, []).append(x)
    return by


def run(runner, recips, train, probe, base_seed=0):
    wte = runner.wte.detach()
    rows, names, skipped = [], [], []
    for gi, sample, pr in recips:
        picks, side_info = pick_nodes(pr)
        if not any(p["qualifies"] for p in picks.values()):
            skipped.append({"gi": gi, "K": pr.K, "n_edges": len(pr.edges),
                            "reasons": {tag: p["reason"] for tag, p in picks.items()}})
            continue
        K, ids, d = pr.K, pr.ids(runner.tok), pr.depths()
        on = on_path_nodes(pr)
        G = _Geometry(runner, pr, ids)
        L, n_heads = G.L, G.n_heads
        own = capture(runner, ids)
        base = measure(runner, pr)
        gen = graph_gen(base_seed, gi)
        out_slots = {}
        for j, (s, t) in enumerate(pr.edges):
            out_slots.setdefault(s, []).append(j)
        cells = {}

        def cell(name, split):
            cells[name] = split
            if name not in names:
                names.append(name)

        # standing controls (dT against the plain baseline)
        cell("reserialized", with_delta(measure(runner, Prompt.from_sample(sample, test_pin(gi, base_seed, reserial=True))), base["T"]))
        cell("self_transplant", with_delta(measure(runner, pr, fixed(own, all_passes(K))), base["T"]))
        assert cells["self_transplant"]["dT"] == 0.0, "self-transplant is not exactly zero"
        sad = same_answer_donor(train, pr.target, pr.decoy, K)
        if sad is not None:
            _, sth = donor_run(runner, train, sad[0], base_seed)
            cell("same_answer_donor/intermediates", with_delta(measure(runner, pr, fixed(sth, intermediates(K))), base["T"]))
        r_gi, _ = random_donor(train, K, graph_rng(base_seed, gi))
        _, rth = donor_run(runner, train, r_gi, base_seed)
        cell("random_donor/intermediates", with_delta(measure(runner, pr, fixed(rth, intermediates(K))), base["T"]))

        def attn_total(rec, q, slots):
            return float(sum(sum(attention_on(rec, q, L["slots"][j], n_heads)) for j in slots)) if slots else None

        def readout(t, nodes):
            return [float(wte[c].to(t) @ t) for c in nodes]

        def measures(logits, rec, seen, v, k, path_slot, a, base_split, depths, before):
            """The per-cell record for node v under an edit at pass k. `before`
            holds the unedited run's thoughts and attention record; `depths`
            the depths of the search this prompt really runs."""
            q = L["latents"][k]
            kids_all = [t for s, t in pr.edges if s == v]
            kids = [c for c in kids_all if c not in depths] or kids_all  # a reached node's children are all reached
            sp = answer_split(logits, pr.target, pr.decoy, watch=sorted(set(kids_all)))
            sp["dT"] = sp["T"] - base_split["T"]
            sp["d_p_decoy"] = sp["p_decoy"] - base_split["p_decoy"]
            slots = out_slots.get(v, [])
            dec_slots = [j for j in slots if pr.edges[j][1] == pr.decoy]
            sp["attn_node_before"] = attn_total(before["rec"], q, slots)
            sp["attn_node_after"] = attn_total(rec, q, slots)
            sp["attn_node_gain"] = sp["attn_node_after"] - sp["attn_node_before"]
            sp["attn_decoy_edge_before"] = attn_total(before["rec"], q, dec_slots)
            sp["attn_decoy_edge_after"] = attn_total(rec, q, dec_slots)
            if path_slot is not None:
                sp["attn_path_before"] = attn_total(before["rec"], q, [path_slot])
                sp["attn_path_after"] = attn_total(rec, q, [path_slot])
                sp["attn_path_change"] = sp["attn_path_after"] - sp["attn_path_before"]
            # children in the next thought, against that thought's real frontier
            nxt, nxt0 = seen[k + 1], before["thoughts"][k + 1]
            frontier = [x for x, dep in depths.items() if dep == k + 2]
            rb, ra = readout(nxt0, kids), readout(nxt, kids)
            sp["child_readout_before"], sp["child_readout_after"] = float(np.mean(rb)), float(np.mean(ra))
            sp["child_readout_gain"] = sp["child_readout_after"] - sp["child_readout_before"]
            if frontier:
                floor = min(readout(nxt, frontier))  # the lowest real frontier node: protects "the child reads like a real frontier node"
                sp["frontier_floor_after"] = floor
                sp["frontier_median_after"] = float(np.median(readout(nxt, frontier)))
                sp["frac_children_as_reached"] = float(np.mean([x >= floor for x in ra]))
                sp["frac_children_as_reached_before"] = float(np.mean([x >= min(readout(nxt0, frontier)) for x in rb]))
            # the wave: the node's descendants at distance j-k in thought j+1
            by = descendants_by_distance(pr.edges, v, depths)
            sp["wave_before"] = [float(np.mean(readout(before["thoughts"][j], by[j - k]))) if by.get(j - k) else None for j in range(k + 1, K)]
            sp["wave_after"] = [float(np.mean(readout(seen[j], by[j - k]))) if by.get(j - k) else None for j in range(k + 1, K)]
            fin, fin0 = seen[K - 1], before["thoughts"][K - 1]
            sp["decoy_final_readout_before"], sp["decoy_final_readout_after"] = readout(fin0, [pr.decoy])[0], readout(fin, [pr.decoy])[0]
            sp["decoy_final_readout_gain"] = sp["decoy_final_readout_after"] - sp["decoy_final_readout_before"]
            sp["target_final_readout_before"], sp["target_final_readout_after"] = readout(fin0, [pr.target])[0], readout(fin, [pr.target])[0]
            if a is not None:
                t0 = before["thoughts"][k]
                sp["added_over_length"] = float(a.norm() / t0.norm())
                sp["cos_to_unedited"] = float(unit(seen[k]) @ unit(t0))
            return sp

        base_before = {"rec": G.rec0, "thoughts": own}
        metas = {}
        for tag, p in picks.items():
            if not p["qualifies"]:
                continue
            k, step = p["pass"], p["step"]
            q = L["latents"][k]
            t0 = own[k].float()
            frontier = sorted(x for x, dep in d.items() if dep == step)
            path_edges = [j for j, (s, t) in enumerate(pr.edges) if on.get(s) == step and on.get(t) == step + 1]
            path_slot = max(path_edges, key=lambda j: G.total_attention(q, j)) if path_edges else None
            # the size a real frontier node has in this thought, per basis
            ref = {"input_embedding": float(np.median([float(t0 @ unit(wte[f]).to(t0)) for f in frontier]))}
            if tag == "t1":
                pf = [f for f in frontier if float(probe[f].norm()) > 0]
                if pf:
                    ref["probe"] = float(np.median([float(t0 @ unit(probe[f]).to(t0)) for f in pf]))
            if path_slot is not None:
                w = G.rec0.attention(LAYER, q)
                role_w = [[float(w[h, pos]) if pos is not None else 0.0 for pos in L["slots"][path_slot]] for h in range(n_heads)]
                ref["qk"] = [float(t0 @ u.to(t0)) for u in G.directions(q, path_slot)]
            metas[tag] = {"reference_coefficient": ref, "path_slot": path_slot, "frontier": frontier,
                          "thought_length": float(t0.norm())}

            def base_vector(v, basis):
                """(unit direction to add, the share of the thought's length the
                first pilot's "natural" size would have been), or (None, None)
                when the basis has no direction."""
                if basis == "input_embedding":
                    return unit(wte[v]).to(t0), ref["input_embedding"] / float(t0.norm())
                if basis == "probe":
                    if "probe" not in ref or float(probe[v].norm()) == 0:
                        return None, None
                    return unit(probe[v]).to(t0), ref["probe"] / float(t0.norm())
                if "qk" not in ref:
                    return None, None
                dirs = node_directions(G, q, out_slots[v], role_w)
                a1 = sum(c * u.to(t0) for c, u in zip(ref["qk"], dirs))
                return unit(a1), float(a1.norm() / t0.norm())

            bases = ("input_embedding", "probe", "qk") if tag == "t1" else ("input_embedding", "qk")
            for basis in bases:
                both = {node: base_vector(p[node], basis) for node in ("decoy_side", "reached", "neutral") if p[node] is not None}
                vecs = {node: u for node, (u, _) in both.items()}
                if vecs.get("decoy_side") is None:
                    continue  # no direction for the decoy-side node in this basis
                metas[tag].setdefault("natural_share", {})[basis] = {node: sh for node, (_, sh) in both.items()}
                vecs["random_matched"] = unit(torch.randn(t0.shape[0], generator=gen)).to(t0)
                for node, u in vecs.items():
                    if u is None:
                        continue
                    v = p["decoy_side"] if node == "random_matched" else p[node]
                    for share in STRENGTHS:
                        a = share * t0.norm() * u
                        seen = {}
                        logits, rec, _ = recorded_run(runner, ids, add_vector(a, k, seen))
                        cell(f"add/{tag}/{node}/{basis}/{share}",
                             measures(logits, rec, seen, v, k, path_slot, a, G.base_split, d, base_before))

        # positive reference: the same graph started from the other start node
        if side_info["decoy_depth_from_other_start"] == K:
            pr_o = replace(pr, root=side_info["other_start"])
            seen_o = {}
            logits_o, rec_o, _ = recorded_run(runner, pr_o.ids(runner.tok), add_vector(None, -1, seen_o))
            sp = answer_split(logits_o, pr.target, pr.decoy)
            sp["dT"] = sp["T"] - G.base_split["T"]
            sp["d_p_decoy"] = sp["p_decoy"] - G.base_split["p_decoy"]
            d_o = pr_o.depths()
            sp["steps"] = {}
            for tag, p in picks.items():
                if not p["qualifies"]:
                    continue
                k, v = p["pass"], p["decoy_side"]
                # read as an "edit" whose before is this graph's own run and whose after is the other-start run
                m_ = measures(logits_o, rec_o, seen_o, v, k, None, None, G.base_split, d, base_before)
                kids = [t for s, t in pr.edges if s == v]
                fr = [x for x, dep in d_o.items() if dep == k + 2]
                vals = [float(wte[c].to(seen_o[k + 1]) @ seen_o[k + 1]) for c in kids]
                sp["steps"][tag] = {
                    "node_depth_from_other_start": d_o.get(v),  # the node is really in this thought only when this equals the step
                    "node_is_in_this_thought": d_o.get(v) == p["step"],
                    "coef_input_embedding": float(seen_o[k].float() @ unit(wte[v]).to(seen_o[k].float())),
                    "frac_children_as_reached_own_frontier": float(np.mean([x >= min(float(wte[f].to(seen_o[k + 1]) @ seen_o[k + 1]) for f in fr) for x in vals])) if fr else None,
                    **{key: m_.get(key) for key in ("attn_node_before", "attn_node_after", "attn_node_gain", "child_readout_before",
                                                    "child_readout_after", "child_readout_gain", "decoy_final_readout_gain")},
                }
            cell("reference/other_start", sp)

        rows.append({"gi": gi, "K": K, "cov": covariates(pr), "baseline": base, "baseline_eager": G.base_split,
                     "picks": picks, "side": side_info, "meta": metas,
                     "random_donor_gi": r_gi, "same_answer_donor_gi": sad[0] if sad else None, "cells": cells})
        show = [f"add/{tag}/decoy_side/{b}/0.4" for tag in STEPS for b in ("input_embedding", "probe", "qk")]
        print(f"test graph {gi} K{K}: base T {base['T']:.1f}  " + "  ".join(
            f"{n.split('/')[1]}/{n.split('/')[3][:3]} {cells[n]['dT']:+.1f}/pd{cells[n]['d_p_decoy']:+.2f}" for n in show if n in cells))

    by_K = {}
    for K in sorted({r["K"] for r in rows}):
        rk = [r for r in rows if r["K"] == K]
        by_K[str(K)] = {"n_graphs": len(rk), "cells": summarize(rk, names), "addition": addition_summary(rk, names)}
    summary = summarize(rows, names)
    summary["addition"] = addition_summary(rows, names)
    summary["by_K"] = by_K
    summary["counts"] = {
        "graphs_run": len(rows), "graphs_skipped": len(skipped),
        **{f"{tag}_qualify": sum(1 for r in rows if r["picks"][tag]["qualifies"]) for tag in STEPS},
        "both_steps": sum(1 for r in rows if all(r["picks"][tag]["qualifies"] for tag in STEPS)),
        "positive_reference": sum(1 for r in rows if "reference/other_start" in r["cells"]),
    }
    return {"rows": rows, "summary": summary, "cells": names, "skipped": skipped,
            "strengths": list(STRENGTHS), "strength_unit": "added length over thought length"}


def addition_summary(rows, names):
    """Per add cell, the mean of each measure with its interval; for the
    decoy_side cells also the paired difference from the random direction and
    from the neutral node on the same graphs. For the qk basis the attention
    change is a check that the edit worked, not a finding."""
    out = {}
    for n in names:
        if not n.startswith("add/"):
            continue
        rs = [r["cells"][n] for r in rows if n in r["cells"]]
        if not rs:
            continue
        _, tag, node, basis, strength = n.split("/")
        entry = {"n": len(rs), "attention_is_a_check_only": basis == "qk"}
        for key in MEASURES + ("added_over_length", "cos_to_unedited", "p_watch"):
            entry[key] = bootstrap([c.get(key) for c in rs], np.mean)
        entry["median_T"] = bootstrap([c["T"] for c in rs], np.median)
        if node == "decoy_side":
            for other in ("random_matched", "neutral"):
                m = f"add/{tag}/{other}/{basis}/{strength}"
                pairs = [(r["cells"][n], r["cells"][m]) for r in rows if n in r["cells"] and m in r["cells"]]
                # the neutral node's attention and children are its own, so only the answer-side measures are paired
                keys = MEASURES if other == "random_matched" else ("dT", "d_p_decoy", "e", "decoy_final_readout_gain")
                entry[f"minus_{other}"] = {"n": len(pairs), **{
                    key: bootstrap([a[key] - b[key] for a, b in pairs if a.get(key) is not None and b.get(key) is not None], np.mean)
                    for key in keys}}
        out[n] = entry
    ref = [r["cells"]["reference/other_start"] for r in rows if "reference/other_start" in r["cells"]]
    if ref:
        out["reference/other_start"] = {"n": len(ref), **{key: bootstrap([c[key] for c in ref], np.mean) for key in ("dT", "d_p_decoy", "e", "T")}}
        for tag in STEPS:
            st = [c["steps"][tag] for c in ref if tag in c["steps"] and c["steps"][tag]["node_is_in_this_thought"]]
            if st:
                out[f"reference/other_start/{tag}"] = {"n": len(st), **{
                    key: bootstrap([s.get(key) for s in st], np.mean)
                    for key in ("coef_input_embedding", "attn_node_after", "attn_node_gain", "child_readout_after",
                                "child_readout_gain", "frac_children_as_reached_own_frontier", "decoy_final_readout_gain")}}
    return out


def main():
    args = make_parser(__doc__.split("\n")[0]).parse_args()
    runner = load_runner(args)
    probe = torch.load(require_file(ROOT / "results" / args.run_name / "probe_basis.pt", "fit_probes.py"),
                       map_location="cpu", weights_only=True)
    result = header(args, "addition")
    result.update(run(runner, recipient_prompts(args.mode, args.seed), load_train(), probe, args.seed))
    finish(args, "addition", result)


if __name__ == "__main__":
    main()
