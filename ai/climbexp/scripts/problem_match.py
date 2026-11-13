"""Same problem across split groups (11/13): of the same-wall pairs (wall_match.py), which show the same problem.

Per cross-group pair at or over --min-inliers: homography between the first frames (as wall_match), each video's
route holds (route_plan.route_holds from its start stance and top, as colour_check) mapped into the other frame, and
a route hold counts as shared when a route hold of the other video is within --radius (fraction of the long side)
and has the same colour. overlap = shared / the smaller route; same problem when overlap >= --min-overlap both ways.
Writes <out>/problems.csv and two group maps for route_feet.py --group-map: group_map_problem.csv (groups joined by
same-problem pairs) and group_map_wall.csv (by same-wall pairs). Hold-out videos keep their own group in both (they
stay out of dev); pairs linking dev to hold-out are counted and printed.
Usage (server): python scripts/problem_match.py --config <root>/config.yaml --labels lab_labels.csv --wall ~/dolj/wall_match
"""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import cv2
import numpy as np
import pandas as pd

from climbexp.config import ROOT, load_config
from climbexp.io_video import frames_at
from nextmove_goal import hand_samples, read_labels, same_colour
from route_feet import Wall, observed, segments_of
from route_plan import route_holds
from wall_match import FRACS, LONG, RATIO


def frame_feats(path: str, dur: float):
    img = frames_at(path, [FRACS[0] * dur])[0]
    s = LONG / max(img.shape[:2])
    g = cv2.cvtColor(cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
    kp, des = cv2.SIFT_create(2000).detectAndCompute(g, None)
    return np.float32([k.pt for k in kp]), des, s, img.shape[:2]


def homography(a, b):
    m = cv2.BFMatcher(cv2.NORM_L2).knnMatch(a[1], b[1], k=2)
    good = [x[0] for x in m if len(x) == 2 and x[0].distance < RATIO * x[1].distance]
    if len(good) < 8:
        return None, 0
    H, mask = cv2.findHomography(a[0][[g.queryIdx for g in good]], b[0][[g.trainIdx for g in good]], cv2.RANSAC, 5.0)
    return H, int(mask.sum()) if H is not None else 0


def overlap(pa: np.ndarray, ca: list, pb: np.ndarray, cb: list, r: float) -> float:
    """Share of route A's holds (mapped points pa, colours ca) with a same-colour route-B hold within r."""
    if not len(pa) or not len(pb):
        return 0.0
    d = np.linalg.norm(pa[:, None] - pb[None], axis=-1)
    hit = [any(d[i, j] <= r and same_colour(ca[i], cb[j]) for j in range(len(pb))) for i in range(len(pa))]
    return float(np.mean(hit))


def demo() -> None:
    red, blue = [120, 190, 170], [100, 140, 70]
    p = np.array([[0, 0], [10, 0], [20, 0.]])
    assert overlap(p, [red] * 3, p + 1, [red] * 3, 3) == 1.0
    assert overlap(p, [red] * 3, p + 1, [blue] * 3, 3) == 0.0
    assert abs(overlap(p, [red] * 3, p[:1], [red], 3) - 1 / 3) < 1e-9
    print("demo ok")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", type=Path)
    ap.add_argument("--labels", type=Path)
    ap.add_argument("--wall", type=Path)
    ap.add_argument("--min-inliers", type=int, default=60)
    ap.add_argument("--radius", type=float, default=0.03)
    ap.add_argument("--min-overlap", type=float, default=0.6)
    ap.add_argument("--demo", action="store_true")
    a = ap.parse_args()
    if a.demo:
        return demo()
    out_dir = Path(load_config(a.config)["paths"]["output_dir"])
    labels = read_labels(a.labels)
    d, holds, lab, _, tops = hand_samples(out_dir, labels)
    vg = dict(zip(map(str, d["video"]), map(str, d["group"])))
    hold = set(json.loads((ROOT / "configs/route_holdout.json").read_text(encoding="utf-8"))["groups"])
    pairs = pd.read_csv(a.wall / "pairs.csv", dtype={"v1": str, "v2": str, "g1": str, "g2": str})
    pairs = pairs[(pairs.g1 != pairs.g2) & (pairs.inliers >= a.min_inliers)]
    need = sorted(set(pairs.v1) | set(pairs.v2))
    feats, routes = {}, {}
    for v in need:
        meta = json.loads((out_dir / v / "meta.json").read_text(encoding="utf-8"))
        feats[v] = frame_feats(meta["source_path"], float(meta["duration_ms"]))
        segs = segments_of(out_dir, v, labels) if v in tops else []
        if len(segs):
            w = Wall(holds[v], {})
            st = observed(out_dir, v, w, segs)[0]
            if st is not None:
                rh = route_holds(holds[v], lab.get(v, {}), (w.ids[st[0]], w.ids[st[1]]), tops[v][0])
                hj = {h["hold_id"]: h for h in json.loads((out_dir / v / "holds.json").read_text(encoding="utf-8"))}
                keep = [h for h in rh if h in hj and h in lab.get(v, {})]
                routes[v] = (np.float32([hj[h]["center_px"] for h in keep]) * feats[v][2], [lab[v][h] for h in keep])
    rows = []
    for r in pairs.itertuples():
        A, B = feats[r.v1], feats[r.v2]
        H, n = homography(A, B)
        ov = (np.nan, np.nan)
        if H is not None and r.v1 in routes and r.v2 in routes:
            pa = cv2.perspectiveTransform(routes[r.v1][0].reshape(-1, 1, 2), H).reshape(-1, 2) if len(routes[r.v1][0]) else routes[r.v1][0]
            Hi = np.linalg.inv(H)
            pb = cv2.perspectiveTransform(routes[r.v2][0].reshape(-1, 1, 2), Hi).reshape(-1, 2) if len(routes[r.v2][0]) else routes[r.v2][0]
            rad = a.radius * LONG
            ov = (overlap(pa, routes[r.v1][1], routes[r.v2][0], routes[r.v2][1], rad),
                  overlap(pb, routes[r.v2][1], routes[r.v1][0], routes[r.v1][1], rad))
        rows.append((r.v1, r.v2, r.g1, r.g2, r.inliers, n, *ov))
    t = pd.DataFrame(rows, columns=["v1", "v2", "g1", "g2", "inliers", "inliers_first", "ov12", "ov21"])
    t["same_problem"] = (t[["ov12", "ov21"]].min(1) >= a.min_overlap)
    t.to_csv(a.wall / "problems.csv", index=False)
    link_h = lambda x: (x.g1 in hold) != (x.g2 in hold)
    print(f"cross-group same-wall pairs (>= {a.min_inliers} inliers): {len(t)}, route overlap known {t.ov12.notna().sum()}, "
          f"same problem {t.same_problem.sum()} (dev-holdout links: wall {t.apply(link_h, axis=1).sum()}, "
          f"problem {t[t.same_problem].apply(link_h, axis=1).sum() if t.same_problem.any() else 0})")
    print("route overlap (min of both ways) quantiles 50/75/90:", np.nanpercentile(t[["ov12", "ov21"]].min(1), [50, 75, 90]).round(2))
    print(t[t.same_problem].head(15).to_string())
    for name, links in (("problem", t[t.same_problem]), ("wall", t)):
        parent = {g: g for g in set(vg.values()) if g not in hold}
        def find(x):
            while parent[x] != x:
                parent[x] = parent[parent[x]]; x = parent[x]
            return x
        for r in links.itertuples():
            if r.g1 not in hold and r.g2 not in hold:
                parent[find(r.g1)] = find(r.g2)
        comp = {}
        for g in sorted(parent):
            comp.setdefault(find(g), []).append(g)
        nm = {g: m[0] for m in comp.values() for g in m}
        pd.DataFrame({"video": list(vg), "group": [nm.get(g, g) for g in vg.values()]}).to_csv(a.wall / f"group_map_{name}.csv", index=False)
        print(f"{name}: dev {len(parent)} groups -> {len(comp)}; joined: " + "; ".join("+".join(m) for m in comp.values() if len(m) > 1))


if __name__ == "__main__":
    main()
