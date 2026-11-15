"""Same-wall check across split groups (11/13, a teammate's leak concern: one problem filmed twice, train and test).

Per video: frames at FRACS of the clip (first a near-empty wall, then mid and late), long side LONG px, gray, SIFT.
Every video pair: best over frame pairs of the RANSAC homography inliers among ratio-test matches (both ways the
same). Pairs at or over --min-inliers are the same wall; groups joined by such pairs form one wall group.
Writes <out>/pairs.csv (every pair with >= 15 inliers), <out>/group_map.csv (video, group: the joined group, named
after its hold-out group if it holds one, else its first group) for route_feet.py --group-map, and side-by-side
JPEGs of the strongest cross-group pairs for an eye check.
Usage (server): python scripts/wall_match.py --config <root>/config.yaml --out ~/dolj/wall_match [--workers 16]
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import cv2
import numpy as np
import pandas as pd

from climbexp.config import ROOT, load_config
from climbexp.io_video import frames_at

FRACS, LONG, RATIO = (0.02, 0.5, 0.9), 960, 0.75


def describe(args):
    path, dur = args
    out = []
    for img in frames_at(path, [f * dur for f in FRACS]):
        if img is None:
            continue
        s = LONG / max(img.shape[:2])
        g = cv2.cvtColor(cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
        kp, des = cv2.SIFT_create(2000).detectAndCompute(g, None)
        if des is not None and len(kp) >= 10:
            out.append((np.float32([k.pt for k in kp]), des, g))
    return out


def inliers(a, b) -> int:
    """RANSAC homography inliers between two (points, descriptors, image) frames."""
    m = cv2.BFMatcher(cv2.NORM_L2).knnMatch(a[1], b[1], k=2)
    good = [x[0] for x in m if len(x) == 2 and x[0].distance < RATIO * x[1].distance]
    if len(good) < 8:
        return 0
    src, dst = a[0][[g.queryIdx for g in good]], b[0][[g.trainIdx for g in good]]
    H, mask = cv2.findHomography(src, dst, cv2.RANSAC, 5.0)
    return int(mask.sum()) if H is not None else 0


DESC = {}


def pair(ij):
    i, j = ij
    return i, j, max((inliers(a, b) for a in DESC[i] for b in DESC[j]), default=0)


def init(desc):
    global DESC
    DESC = desc


def demo() -> None:
    rng = np.random.default_rng(0)
    img = (rng.random((300, 400)) * 255).astype(np.uint8)
    img = cv2.GaussianBlur(img, (5, 5), 0)
    kp, des = cv2.SIFT_create(500).detectAndCompute(img, None)
    a = (np.float32([k.pt for k in kp]), des, img)
    sh = np.roll(img, 7, axis=1)
    kp2, des2 = cv2.SIFT_create(500).detectAndCompute(sh, None)
    b = (np.float32([k.pt for k in kp2]), des2, sh)
    noise = (rng.random((300, 400)) * 255).astype(np.uint8)
    kp3, des3 = cv2.SIFT_create(500).detectAndCompute(noise, None)
    c = (np.float32([k.pt for k in kp3]), des3, noise)
    assert inliers(a, b) > 50 and inliers(a, c) < 15, (inliers(a, b), inliers(a, c))
    print("demo ok")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", type=Path)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--min-inliers", type=int, default=60)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--demo", action="store_true")
    a = ap.parse_args()
    if a.demo:
        return demo()
    root = Path(load_config(a.config)["paths"]["output_dir"])
    d = np.load(root / "_nextmove/samples.npz", allow_pickle=True)  # our own dataset file (string arrays), not external input
    vg = dict(zip(map(str, d["video"]), map(str, d["group"])))
    vids = sorted(vg)
    hold = set(json.loads((ROOT / "configs/route_holdout.json").read_text(encoding="utf-8"))["groups"])
    jobs = []
    for v in vids:
        meta = json.loads((root / v / "meta.json").read_text(encoding="utf-8"))
        jobs.append((meta["source_path"], float(meta["duration_ms"])))
    with ProcessPoolExecutor(a.workers) as ex:
        desc = dict(enumerate(ex.map(describe, jobs)))
    print(f"{len(vids)} videos described, {sum(not x for x in desc.values())} without frames", flush=True)
    with ProcessPoolExecutor(a.workers, initializer=init, initargs=(desc,)) as ex:
        res = list(ex.map(pair, combinations(range(len(vids)), 2), chunksize=64))
    a.out.mkdir(parents=True, exist_ok=True)
    t = pd.DataFrame([(vids[i], vids[j], vg[vids[i]], vg[vids[j]], n) for i, j, n in res if n >= 15],
                     columns=["v1", "v2", "g1", "g2", "inliers"]).sort_values("inliers", ascending=False)
    t.to_csv(a.out / "pairs.csv", index=False)
    cross = t[t.g1 != t.g2]
    print(f"pairs >= 15 inliers: {len(t)} (cross-group {len(cross)}); >= {a.min_inliers}: {(t.inliers >= a.min_inliers).sum()} "
          f"(cross-group {(cross.inliers >= a.min_inliers).sum()})")
    print("cross-group inlier counts, quantiles 50/90/99/max:", np.percentile(cross.inliers, [50, 90, 99, 100]).round() if len(cross) else "-")
    parent = {g: g for g in set(vg.values())}
    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]; x = parent[x]
        return x
    for r in cross[cross.inliers >= a.min_inliers].itertuples():
        parent[find(r.g1)] = find(r.g2)
    comp = {}
    for g in sorted(parent):
        comp.setdefault(find(g), []).append(g)
    name = {}
    for members in comp.values():
        h = [g for g in members if g in hold]
        for g in members:
            name[g] = h[0] if h else members[0]
    joined = {k: v for k, v in comp.items() if len(v) > 1}
    print(f"{len(set(vg.values()))} groups -> {len(comp)} wall groups; joined: " + "; ".join(
        f"{'+'.join(v)}{' (hold-out)' if any(g in hold for g in v) else ''}" for v in joined.values()))
    pd.DataFrame({"video": vids, "group": [name[vg[v]] for v in vids]}).to_csv(a.out / "group_map.csv", index=False)
    for k, r in enumerate(cross.head(12).itertuples()):
        i, j = vids.index(r.v1), vids.index(r.v2)
        if desc[i] and desc[j]:
            ga, gb = desc[i][0][2], desc[j][0][2]
            h = min(ga.shape[0], gb.shape[0])
            im = np.hstack([cv2.resize(ga, (int(ga.shape[1] * h / ga.shape[0]), h)), cv2.resize(gb, (int(gb.shape[1] * h / gb.shape[0]), h))])
            cv2.putText(im, f"{r.v1} | {r.v2} | {r.inliers}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, 255, 2)
            cv2.imwrite(str(a.out / f"pair_{k:02d}.jpg"), im)


if __name__ == "__main__":
    main()
