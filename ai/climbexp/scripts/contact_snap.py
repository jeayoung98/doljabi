"""Snap off-colour hand contacts to a nearby problem-colour hold, scored on the hand-contact labels (11/13, user idea).

Rule: a hand contact on a hold outside the route colour (route_plan.route_holds: start holds, with or without the top)
moves to the nearest route-colour hold whose centre is within R x the video's median hold size of the contacted
hold's centre; none in reach: kept. Hands only (feet stand off the problem holds for real).
Scored on contact_labels.csv items with a definite answer (1-8): fixed = auto wrong -> right, broken = auto right ->
wrong. Mid-climb = neither the assigned nor the answer hold is a start or top hold (those are in the route anyway).
Never judge this by the corpus scores it changes: snapped answers agree with the colour filter by construction.
--label-root (the root the labels were made on, when it is not --config's): hold ids differ between roots, so the
answer hold moves to this root's hold containing its pixel centre (the smallest such outline, as the contact step;
else the nearest centre within its size), and the assigned hold is this root's own contact at that frame and hand.
Usage (server): python scripts/contact_snap.py --config <root>/config.yaml --labels lab_labels.csv --contact-labels csv
"""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import cv2
import numpy as np
import pandas as pd

from climbexp.config import load_config
from nextmove_goal import hand_samples, read_labels
from route_feet import Wall, observed, segments_of
from route_plan import route_holds

RADII = (0.5, 1.0, 1.5, 2.0, 3.0)


def snap(assigned: str, route: set, xy: dict, size: float, r: float) -> str:
    """The nearest route hold within r * size of the assigned hold's centre, or the assigned hold."""
    if assigned in route or assigned not in xy:
        return assigned
    near = [(np.hypot(*np.subtract(xy[k], xy[assigned])), k) for k in route if k in xy]
    near = [(d, k) for d, k in near if d <= r * size]
    return min(near)[1] if near else assigned


def bundle_holds(bundle: Path) -> dict:
    """hold id -> (pixel centre, outline (n, 2) float32, area)."""
    out = {}
    for hd in json.loads((bundle / "holds.json").read_text(encoding="utf-8")):
        x0, y0, x1, y1 = hd["bbox_px"]
        p = np.asarray(hd["polygon_px"] or [[x0, y0], [x1, y0], [x1, y1], [x0, y1]], np.float32)
        out[hd["hold_id"]] = (np.asarray(hd["center_px"], float), p, abs(cv2.contourArea(p)))
    return out


def translate(c: np.ndarray, area: float, to: dict) -> str | None:
    """The hold of `to` whose outline contains point c (smallest), else the nearest centre within sqrt(area)."""
    inside = [(a, k) for k, (_, p, a) in to.items() if cv2.pointPolygonTest(p, (float(c[0]), float(c[1])), False) >= 0]
    if inside:
        return min(inside)[1]
    d, k = min((np.hypot(*(cc - c)), k) for k, (cc, _, _) in to.items())
    return k if d <= np.sqrt(area) else None


def own_contact(out_dir: Path, v: str, frame: int, limb: str) -> str | None:
    c = pd.read_parquet(out_dir / v / "experiments/contacts/contacts.parquet", columns=["frame_idx", "limb", "hold_id", "inferred_hold"])
    r = c[(c.frame_idx == frame) & (c.limb == limb)]
    if not len(r):
        return None
    h = r.inferred_hold.iloc[0] if pd.notna(r.inferred_hold.iloc[0]) else r.hold_id.iloc[0]
    return h if pd.notna(h) else None


def demo() -> None:
    xy = {"a": (0, 0), "b": (1, 0), "c": (3, 0)}
    assert snap("a", {"b", "c"}, xy, 1.0, 1.5) == "b"
    assert snap("a", {"c"}, xy, 1.0, 1.5) == "a"  # out of reach
    assert snap("b", {"b"}, xy, 1.0, 1.5) == "b"  # on the route already
    print("demo ok")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", type=Path)
    ap.add_argument("--labels", type=Path)
    ap.add_argument("--contact-labels", type=Path)
    ap.add_argument("--label-root", type=Path, help="output dir of the root the labels were made on (see above)")
    ap.add_argument("--demo", action="store_true")
    a = ap.parse_args()
    if a.demo:
        return demo()
    out_dir = Path(load_config(a.config)["paths"]["output_dir"])
    labels = read_labels(a.labels)
    _, holds, lab, _, tops = hand_samples(out_dir, labels)
    cl = pd.read_csv(a.contact_labels, dtype=str)
    cl = cl[cl.answer.str.fullmatch("[1-8]")]
    if a.label_root:
        rows = []
        for r in cl.itertuples():
            src, dst = bundle_holds(a.label_root / r.video), bundle_holds(out_dir / r.video)
            ans = translate(src[r.answer_hold][0], src[r.answer_hold][2], dst) if r.answer_hold in src else None
            own = own_contact(out_dir, r.video, int(r.frame), r.limb)
            rows.append((ans, own))
        cl = cl.assign(answer_hold=[x[0] for x in rows], assigned=[x[1] for x in rows]).dropna(subset=["answer_hold", "assigned"])
        print(f"translated from {a.label_root}: {len(cl)} labels with an answer hold and an own contact here")
    found = cl.apply(lambda r: r.video in holds and r.answer_hold in holds[r.video] and r.assigned in holds[r.video], axis=1)
    print(f"{len(cl)} definite labels; {found.sum()} with both holds in this root's holds.json")
    cl = cl[found]
    ends, routes = {}, {}
    for v in cl.video.unique():
        segs = segments_of(out_dir, v, labels) if v in tops else []
        if not len(segs):
            continue
        w = Wall(holds[v], {})
        start, _, _ = observed(out_dir, v, w, segs)
        if start is None:
            continue
        st, top = (w.ids[start[0]], w.ids[start[1]]), tops[v][0]
        ends[v] = {*st, top}
        routes[v] = {ref: set(route_holds(holds[v], lab.get(v, {}), st, top, colour_top=(ref == "start+top")))
                     for ref in ("start", "start+top")}
    cl = cl[cl.video.isin(list(routes))]
    mid = cl.apply(lambda r: not ({r.assigned, r.answer_hold} & ends[r.video]), axis=1)
    print(f"{len(cl)} labels in videos with a start and a top, {mid.sum()} mid-climb; auto right: all "
          f"{(cl.assigned == cl.answer_hold).mean():.1%}, mid-climb {(cl.assigned == cl.answer_hold)[mid].mean():.1%}")
    for ref in ("start", "start+top"):
        off = cl.apply(lambda r: r.answer_hold not in routes[r.video][ref], axis=1)
        print(f"== colour from {ref}: true hold off the route colour {off[mid].sum()} of {mid.sum()} mid-climb")
        for rad in RADII:
            new = cl.apply(lambda r: snap(r.assigned, routes[r.video][ref],
                                          {h: holds[r.video][h][:2] for h in holds[r.video]},
                                          float(np.median([np.sqrt(x[2] * x[3]) for x in holds[r.video].values()])), rad), axis=1)
            for name, m in (("all", cl.index == cl.index), ("mid", mid)):
                was, now = (cl.assigned == cl.answer_hold)[m], (new == cl.answer_hold)[m]
                print(f"  R {rad:3.1f} {name:3s}: snapped {(new != cl.assigned)[m].sum():3d}, fixed {(~was & now).sum():2d}, "
                      f"broken {(was & ~now).sum():2d}, right {was.mean():.1%} -> {now.mean():.1%} of {m.sum()}")


if __name__ == "__main__":
    main()
