"""Which wall / problem do the newly clicked videos (holdclick_noprob) belong to? Nothing in run/ is changed.
Run from Desktop/label-pose-20261106 with the cv2 venv: python -I <this file>
Same rules as group_problems.py: same wall = ORB + RANSAC inliers >= MIN_INLIERS; same problem = hold overlap both ways
>= SAME_FRAC and the colours agree."""
import sys, json, pathlib, numpy as np, cv2
sys.path.insert(0, ".")
from group_problems import DIRS, MIN_INLIERS, SAME_FRAC, features, match, hold_overlap

NEW = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else "holdclick_noprob")       # 11/13: also holdclick_v3new (the 18 new test v3 videos)
R = json.loads(pathlib.Path("run/holds_route.json").read_text(encoding="utf-8"))
P = json.loads(pathlib.Path("run/problems.json").read_text(encoding="utf-8"))["videos"]
S = json.loads((NEW / "holds_route.json").read_text(encoding="utf-8"))
test = set(pathlib.Path("run/test_v2_videos.txt").read_text().split()); exc = set(pathlib.Path("run/test_v2_excluded.txt").read_text().split())
orb, bf = cv2.ORB_create(3000), cv2.BFMatcher(cv2.NORM_HAMMING)
old = {}
for d in DIRS:
    for f in pathlib.Path(d).glob("v*.jpg"):
        if f.stem in P and f.stem in R and f.stem not in old: old[f.stem] = f
Fo = {v: features(f, orb) for v, f in old.items()}; Fn = {v: features(NEW / f"{v}.jpg", orb) for v in S}
hn = {v: [h[:2] for h in S[v]["holds"]] for v in S}; col = lambda d: (d.get("color") or "").strip()
print(f"{len(S)} new videos against {len(old)} grouped videos ({len({P[v]['problem'] for v in old})} problems, {len({P[v]['wall'] for v in old})} walls)")
res = {}
for v in S:
    walls, same = {}, []
    for o in old:
        n, H = match(Fn[v], Fo[o], bf)
        if n < MIN_INLIERS: continue
        ho = [h[:2] for h in R[o]["holds"]]
        ov = min(hold_overlap(hn[v], ho, H), hold_overlap(ho, hn[v], np.linalg.inv(H)))
        walls[P[o]["wall"]] = max(walls.get(P[o]["wall"], 0), n)
        cok = not col(S[v]) or not col(R[o]) or col(S[v]) == col(R[o])
        if ov >= SAME_FRAC: same.append((o, P[o]["problem"], round(ov, 2), n, cok))
    probs = sorted({p for _, p, _, _, c in same if c})
    res[v] = dict(walls=sorted(walls, key=lambda w: -walls[w]), problems=probs, matches=same)
    tag = lambda p: ("TEST v2 problem" if any(P[o]["problem"] == p and o in test for o in old) else "excluded-with-test problem" if any(P[o]["problem"] == p and o in exc for o in old) else "train problem")
    print(f"{v} colour {col(S[v])!r} holds {len(hn[v])}: wall {res[v]['walls'][:2] or 'NEW (no wall match)'}; "
          + ("same problem as " + ", ".join(f"{p} ({tag(p)}, {sum(q == p for _, q, _, _, _ in same)} videos, best overlap {max(o for _, q, o, _, _ in same if q == p)})" for p in probs) if probs else "no same problem")
          + (f"; overlap but another colour: {[(o, p, ov) for o, p, ov, _, c in same if not c]}" if any(not c for *_, c in same) else ""))
print("\nnew against new:")
vs = list(S)
for i, a in enumerate(vs):
    for b in vs[i + 1:]:
        n, H = match(Fn[a], Fn[b], bf)
        if n < MIN_INLIERS: continue
        ov = min(hold_overlap(hn[a], hn[b], H), hold_overlap(hn[b], hn[a], np.linalg.inv(H)))
        print(f"  {a} ~ {b}: same wall (inliers {n}), overlap {ov:.2f}, colours {col(S[a])!r} {col(S[b])!r}" + (" -> SAME PROBLEM" if ov >= SAME_FRAC and col(S[a]) == col(S[b]) else ""))
json.dump(res, open(f"run/group_new_{NEW.name.split(chr(95))[-1]}.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
