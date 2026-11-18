"""Group the videos by wall and by problem (route), so a test split never puts the same problem in train and test.

The sheet has no problem id. Two videos show the same wall when their clean wall images (holdclick*/<video>.jpg, the
climber removed) match: ORB features + RANSAC homography with enough inliers. They show the same problem when, after
mapping one video's clicked route holds through that homography, most holds land on the other video's route holds
and the route colours (picked in the click tool) agree.
Union-find over the pairs gives wall groups and problem groups. A contact sheet per multi-video group is written for
a person to confirm.

Usage (label-pose dir, cv2 venv): python -I group_problems.py   -> run/problems.json, run/problem_sheets/*.jpg
"""
import json, pathlib, itertools, numpy as np, cv2

DIRS = ["holdclick", "holdclick_train", "holdclick_new", "holdclick_new2"]
MIN_INLIERS, HOLD_D, SAME_FRAC = 40, 0.04, 0.5      # same wall; mapped hold within 0.04 (normalized); share of holds


def load():
    R = json.loads(pathlib.Path("run/holds_route.json").read_text(encoding="utf-8"))
    imgs = {}
    for d in DIRS:
        for f in pathlib.Path(d).glob("v*.jpg"):
            if f.stem in R and f.stem not in imgs:
                imgs[f.stem] = f
    return R, imgs


def features(path, orb):
    g = cv2.imdecode(np.fromfile(str(path), np.uint8), cv2.IMREAD_GRAYSCALE)
    g = cv2.resize(g, (540, 960)) if g.shape != (960, 540) else g
    kp, des = orb.detectAndCompute(g, None)
    return np.float32([k.pt for k in kp]), des


def match(a, b, bf):
    (pa, da), (pb, db) = a, b
    if da is None or db is None or len(da) < 10 or len(db) < 10: return 0, None
    good = [m for m, n in (p for p in bf.knnMatch(da, db, k=2) if len(p) == 2) if m.distance < 0.75 * n.distance]
    if len(good) < 10: return 0, None
    H, inl = cv2.findHomography(pa[[m.queryIdx for m in good]], pb[[m.trainIdx for m in good]], cv2.RANSAC, 6.0)
    return (int(inl.sum()), H) if H is not None else (0, None)


def hold_overlap(ha, hb, H):
    """Share of A's route holds that land within HOLD_D of one of B's after mapping A -> B (both normalized)."""
    if len(ha) == 0 or len(hb) == 0: return 0.0
    pa = cv2.perspectiveTransform((np.array(ha, np.float32) * [540, 960]).reshape(-1, 1, 2), H).reshape(-1, 2) / [540, 960]
    d = np.linalg.norm(pa[:, None] - np.array(hb)[None], axis=2).min(1)
    return float((d < HOLD_D).mean())


class UF:
    def __init__(s, items): s.p = {i: i for i in items}
    def find(s, i):
        while s.p[i] != i: s.p[i] = s.p[s.p[i]]; i = s.p[i]
        return i
    def union(s, a, b): s.p[s.find(a)] = s.find(b)


def main():
    R, imgs = load(); vids = sorted(imgs)
    orb = cv2.ORB_create(3000); bf = cv2.BFMatcher(cv2.NORM_HAMMING)
    F = {v: features(imgs[v], orb) for v in vids}
    holds = {v: [h[:2] for h in R[v]["holds"]] for v in vids}
    color = {v: (R[v].get("color") or "").strip() for v in vids}
    wall, prob, pairs = UF(vids), UF(vids), []
    for a, b in itertools.combinations(vids, 2):
        n, H = match(F[a], F[b], bf)
        if n < MIN_INLIERS: continue
        wall.union(a, b)
        ov = min(hold_overlap(holds[a], holds[b], H), hold_overlap(holds[b], holds[a], np.linalg.inv(H)))
        col_ok = not color[a] or not color[b] or color[a] == color[b]
        same = ov >= SAME_FRAC and col_ok
        pairs.append(dict(a=a, b=b, inliers=n, overlap=round(ov, 2), colour_a=color[a], colour_b=color[b], same=same))
        if same: prob.union(a, b)
    wid = {r: f"W{k:02d}" for k, r in enumerate(sorted({wall.find(v) for v in vids}))}
    pid = {r: f"P{k:03d}" for k, r in enumerate(sorted({prob.find(v) for v in vids}))}
    out = {v: dict(wall=wid[wall.find(v)], problem=pid[prob.find(v)], colour=color[v]) for v in vids}
    pathlib.Path("run/problems.json").write_text(json.dumps(dict(videos=out, pairs=pairs), ensure_ascii=False, indent=1), encoding="utf-8")
    # contact sheets: one per wall group with >1 video, tiles labelled with problem id and colour
    sd = pathlib.Path("run/problem_sheets"); sd.mkdir(exist_ok=True)
    for f in sd.glob("*.jpg"): f.unlink()
    for w in sorted(set(x["wall"] for x in out.values())):
        vs = sorted([v for v in vids if out[v]["wall"] == w], key=lambda v: (out[v]["problem"], v))
        if len(vs) < 2: continue
        tiles = []
        for v in vs:
            im = cv2.resize(cv2.imdecode(np.fromfile(str(imgs[v]), np.uint8), 1), (180, 320))
            for x, y in holds[v]: cv2.circle(im, (int(x * 180), int(y * 320)), 4, (0, 0, 255), -1)
            cv2.rectangle(im, (0, 0), (180, 22), (0, 0, 0), -1)          # cv2 cannot draw Korean colour names
            cv2.putText(im, f"{out[v]['problem']} {v[:7]}", (4, 16), 0, 0.45, (255, 255, 255), 1)
            tiles.append(im)
        while len(tiles) % 8: tiles.append(np.zeros_like(tiles[0]))
        sheet = np.vstack([np.hstack(tiles[i:i + 8]) for i in range(0, len(tiles), 8)])
        cv2.imencode(".jpg", sheet, [cv2.IMWRITE_JPEG_QUALITY, 85])[1].tofile(str(sd / f"{w}.jpg"))
    nw = len(set(x["wall"] for x in out.values())); npb = len(set(x["problem"] for x in out.values()))
    sizes = sorted(np.unique([x["problem"] for x in out.values()], return_counts=True)[1], reverse=True)
    print(f"{len(vids)} videos -> {nw} walls, {npb} problems; biggest problem groups {sizes[:10]}; "
          f"same-wall pairs {len(pairs)}, same-problem pairs {sum(p['same'] for p in pairs)}")
    ov = sorted(p["overlap"] for p in pairs); print("overlap of same-wall pairs (pct 10/50/90):", np.percentile(ov, [10, 50, 90]).round(2) if ov else None)


if __name__ == "__main__":
    main()
