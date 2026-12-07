"""Route colour in real time (11/13, user): mid-climb the top hold is not known yet (failed attempts never reach it),
so the colour can only come from the start holds and the holds touched so far.

At cut points q of the climb (labelled segments span), rules see only what happened up to the cut and are scored on
the hand holds first touched after it (start and top left out, as colour_check.py):
  start           the start holds' colour (a disagreeing one dropped, as route_plan.route_holds)
  start+so far    colour_check.contacts_route over the start holds and the hand holds touched up to the cut
  start+agreeing  the start holds plus every hand hold so far that agrees with another reference, any-match (route_holds
                  logic with more references)
  start+top       today's rule (needs the top: the real top on completed videos, else the highest hand hold, both future)
Route share (route holds / all holds) is printed too: a looser route covers more by being bigger.
Usage (server): python scripts/colour_live.py --config <root>/config.yaml --labels lab_labels.csv
"""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np

from climbexp.config import load_config
from nextmove_goal import TOP_MIN_FRAMES, hand_samples, read_labels, same_colour
from route_feet import Wall, observed, segments_of
from route_plan import route_holds, volumes_of
from colour_check import contacts_route, hand_contacts

CUTS = (0.25, 0.5, 0.75)


def agreeing_route(hv: dict, col: dict, refs: list, volumes: dict) -> set:
    """route_holds with any number of references: drop one no other agrees with (when some do agree), any-match."""
    r = [col[h] for h in refs if h in col]
    agree = [x for i, x in enumerate(r) if any(same_colour(x, o) for j, o in enumerate(r) if j != i)]
    r = agree or r
    keep = {k for k in hv if k in col and r and any(same_colour(col[k], x) for x in r)} | set(refs)
    return keep | {v for v, on in volumes.items() if v in hv and on & keep}


def demo() -> None:
    red, red2, grey, green = [120, 190, 170], [125, 185, 165], [128, 128, 128], [150, 90, 150]
    hv = {k: None for k in "abcdg"}
    col = {"a": red, "b": red2, "c": grey, "d": green, "g": red}
    assert agreeing_route(hv, col, ["a", "c", "b"], {}) == {"a", "b", "c", "g"}  # grey misread dropped (kept as held)
    assert agreeing_route(hv, col, ["c"], {"v": {"g"}}) == {"c"}  # one grey reference: only greys
    print("demo ok")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", type=Path)
    ap.add_argument("--labels", type=Path)
    ap.add_argument("--lab", default="hold_lab.json", help="file name under _nextmove/ (hold_lab.json is the 11/12 multi-frame reading)")
    ap.add_argument("--demo", action="store_true")
    a = ap.parse_args()
    if a.demo:
        return demo()
    out_dir = Path(load_config(a.config)["paths"]["output_dir"])
    labels = read_labels(a.labels)
    _, holds, _, _, tops = hand_samples(out_dir, labels)
    lab = json.loads((out_dir / "_nextmove" / a.lab).read_text(encoding="utf-8"))
    res = {}  # (group, cut, rule) -> [on route, scored, shares]
    n_vid = {"completed": 0, "not completed": 0}
    for v, (top, done) in sorted(tops.items()):
        segs = segments_of(out_dir, v, labels) if v in holds else []
        if not len(segs):
            continue
        w = Wall(holds[v], {})
        start, _, _ = observed(out_dir, v, w, segs)
        if start is None:
            continue
        st = (w.ids[start[0]], w.ids[start[1]])
        hc = hand_contacts(out_dir, v, segs, set(w.ids)).drop(index=[*st, top], errors="ignore")
        hv, col, vols = holds[v], lab.get(v, {}), volumes_of(out_dir / v)
        lo, hi = segs[:, 0].min(), segs[:, 1].max()
        group = "completed" if done else "not completed"
        n_vid[group] += 1
        top_route = set(route_holds(hv, col, st, top, volumes=vols))
        for q in CUTS:
            cut = lo + q * (hi - lo)
            seen, later = hc[hc["first"] <= cut], hc[hc["first"] > cut]
            if not len(later):
                continue
            ends = {h: TOP_MIN_FRAMES for h in st}
            routes = {"start": agreeing_route(hv, col, list(st), vols),
                      "start+so far": contacts_route(hv, col, ends | seen.n.to_dict()) | set(st) | set(seen.index),
                      "start+agreeing": agreeing_route(hv, col, [*st, *seen.index], vols),
                      "start+top (future)": top_route}
            for rule, route in routes.items():
                for g in (group, "all"):
                    r = res.setdefault((g, q, rule), [0, 0, []])
                    r[0] += len(set(later.index) & route); r[1] += len(later); r[2].append(len(route) / len(hv))
    print(f"videos: {n_vid}")
    for g in ("all", "completed", "not completed"):
        print(f"== {g}")
        for q in CUTS:
            for rule in ("start", "start+so far", "start+agreeing", "start+top (future)"):
                r = res.get((g, q, rule))
                if r and r[1]:
                    print(f"  cut {q:.2f} {rule:20s} later hand holds on route {r[0] / r[1]:6.1%} of {r[1]:4d} | "
                          f"route share median {np.median(r[2]):.0%}")


if __name__ == "__main__":
    main()
