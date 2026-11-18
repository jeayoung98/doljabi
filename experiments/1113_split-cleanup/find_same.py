"""Search again for videos of the same problem that group_problems.py missed (11/13). Nothing in run/ is changed.
group_problems.py only compares two videos whose clean wall images match by ORB (>= 40 inliers at 540x960); the same
problem filmed from another distance is never compared (W39 black: train P064 = test P095).
Two extra searches over every pair of videos with different problem numbers:
  A. a stronger image match: SIFT at 720x1280, ratio test, RANSAC homography, >= MIN_IN inliers -> hold overlap
  B. no image at all: align the two sets of clicked holds by a similarity transform (RANSAC over pairs of holds) and
     count the holds that land on a hold of the other video, both ways. Finds the same route under another framing;
     perspective between two camera spots is only approximated, so the tolerance is loose and a person must look.
Run from Desktop/label-pose-20261106 with the cv2 venv: python -I <this file> [known]
-> run/problem_check/find_same.json, printed list"""
import sys, json, pathlib, itertools, numpy as np, cv2

MIN_IN, OV_A, OV_B, TOL = 20, 0.4, 0.6, 0.07       # B: share of holds matched both ways; TOL = share of the hold spread
P = json.loads(pathlib.Path("run/problems.json").read_text(encoding="utf-8"))["videos"]
R = json.loads(pathlib.Path("run/holds_route.json").read_text(encoding="utf-8"))
test = set(pathlib.Path("run/test_v2_videos.txt").read_text().split()); exc = set(pathlib.Path("run/test_v2_excluded.txt").read_text().split())
img = {}
for d in ("holdclick", "holdclick_train", "holdclick_new", "holdclick_new2", "holdclick_noprob"):
    for f in pathlib.Path(d).glob("v*.jpg"): img.setdefault(f.stem, f)
V = sorted(v for v in P if v in img and v in R); side = lambda v: "TEST" if v in test else "testx" if v in exc else "train"
hold = {v: np.array([h[:2] for h in R[v]["holds"]], float) * [540, 960] for v in V}          # pixels of a 540x960 frame, so distances are isotropic
SAME = [{"회색", "흰색"}, {"빨강", "주황", "핑크"}, {"파랑", "하늘"}, {"초록", "연두"}, {"보라", "핑크"}, {"노랑", "주황"}]
def colour_ok(a, b):
    ca, cb = P[a].get("colour") or "", P[b].get("colour") or ""
    return not ca or not cb or ca == cb or any(ca in s and cb in s for s in SAME)

sift = cv2.SIFT_create(4000); bf = cv2.BFMatcher(cv2.NORM_L2)
def feat(v):
    g = cv2.resize(cv2.imdecode(np.fromfile(str(img[v]), np.uint8), cv2.IMREAD_GRAYSCALE), (720, 1280))
    kp, des = sift.detectAndCompute(g, None); return np.float32([k.pt for k in kp]) * (540 / 720), des
def match(fa, fb):
    (pa, da), (pb, db) = fa, fb
    if da is None or db is None or len(da) < 10 or len(db) < 10: return 0, None
    good = [m for m, n in (p for p in bf.knnMatch(da, db, k=2) if len(p) == 2) if m.distance < 0.75 * n.distance]
    if len(good) < 10: return 0, None
    H, inl = cv2.findHomography(pa[[m.queryIdx for m in good]], pb[[m.trainIdx for m in good]], cv2.RANSAC, 5.0)
    return (int(inl.sum()), H) if H is not None else (0, None)
def overlap_h(a, b, H):
    pa = cv2.perspectiveTransform(hold[a].astype(np.float32).reshape(-1, 1, 2), H).reshape(-1, 2)
    return float((np.linalg.norm(pa[:, None] - hold[b][None], axis=2).min(1) < 0.04 * 960).mean())

def overlap_sim(A, B):
    """Best share of holds matched both ways after a similarity transform A -> B (pairs of holds as the model)."""
    if len(A) < 4 or len(B) < 4: return 0.0
    za, zb = A[:, 0] + 1j * A[:, 1], B[:, 0] + 1j * B[:, 1]; tol = TOL * np.abs(zb - zb.mean()).max()
    ia = np.array(list(itertools.combinations(range(len(A)), 2))); ib = np.array(list(itertools.permutations(range(len(B)), 2)))
    da = za[ia[:, 1]] - za[ia[:, 0]]; keep = np.abs(da) > 1e-6; ia, da = ia[keep], da[keep]; best = 0.0
    for k in range(len(ia)):                                             # s = scale * rotation, t = shift, one per ordered pair of B
        s = (zb[ib[:, 1]] - zb[ib[:, 0]]) / da[k]; ok = (np.abs(s) > 0.4) & (np.abs(s) < 2.5) & (np.abs(np.angle(s)) < np.radians(30))
        if not ok.any(): continue
        s = s[ok]; t = zb[ib[ok, 0]] - s * za[ia[k, 0]]
        d = np.abs((s[:, None] * za[None] + t[:, None])[:, :, None] - zb[None, None])          # (models, holds of A, holds of B)
        sc = np.minimum((d.min(2) < tol).mean(1), (d.min(1) < tol).mean(1)).max()
        if sc > best: best = float(sc)
    return best

if __name__ == "__main__":
    known = [("v58fef18d750", "v6efff6236ba"), ("v58fef18d750", "vc850100422a"), ("v8fd41a05c00", "v6efff6236ba"), ("v0e7e768080f", "v829c3da6003"), ("v58fef18d750", "v8fd41a05c00")]
    if "known" in sys.argv:                                              # does either search find the pairs we know are the same?
        F = {v: feat(v) for v in {x for p in known for x in p}}
        for a, b in known:
            n, H = match(F[a], F[b]); print(a, b, "SIFT inliers", n, "hold overlap", round(min(overlap_h(a, b, H), overlap_h(b, a, np.linalg.inv(H))), 2) if n >= MIN_IN else "-", "| similarity", round(overlap_sim(hold[a], hold[b]), 2))
        sys.exit()
    F = {v: feat(v) for v in V}; out = []
    pairs = [(a, b) for a, b in itertools.combinations(V, 2) if P[a]["problem"] != P[b]["problem"] and colour_ok(a, b)]
    print(len(V), "videos,", len(pairs), "pairs with different problem numbers and compatible colours", flush=True)
    import time; t0 = time.time()
    for k, (a, b) in enumerate(pairs):
        if k % 500 == 0: print(f"  {k} / {len(pairs)} pairs, {len(out)} candidates, {time.time() - t0:.0f}s", flush=True)
        n, H = match(F[a], F[b]); ova = None
        if n >= MIN_IN:
            try: ova = min(overlap_h(a, b, H), overlap_h(b, a, np.linalg.inv(H)))
            except np.linalg.LinAlgError: ova = None                      # a degenerate homography: no image evidence
        ovb = overlap_sim(hold[a], hold[b])
        if (ova is not None and ova >= OV_A) or ovb >= OV_B:
            out.append(dict(a=a, b=b, pa=P[a]["problem"], pb=P[b]["problem"], wa=P[a]["wall"], wb=P[b]["wall"], ca=P[a].get("colour"), cb=P[b].get("colour"),
                            sa=side(a), sb=side(b), inliers=n, image=None if ova is None else round(ova, 2), sim=round(ovb, 2), na=len(hold[a]), nb=len(hold[b])))
    out.sort(key=lambda x: (-(x["image"] or 0), -x["sim"]))
    json.dump(out, open("run/problem_check/find_same.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    for x in out:
        leak = (x["sa"] == "train") != (x["sb"] == "train")
        print(("LEAK? " if leak else "      ") + f"{x['a']} {x['pa']} {x['wa']} {x['ca']} {x['sa']} ({x['na']})  ~  {x['b']} {x['pb']} {x['wb']} {x['cb']} {x['sb']} ({x['nb']})  image {x['image']} (inliers {x['inliers']})  similarity {x['sim']}")
    print(len(out), "candidate pairs")
