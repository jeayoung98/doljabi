"""Every pair of clicked videos with different problem numbers, whatever the colour label: are they the same wall by
the stronger image match (SIFT, >= 15 inliers)? Keeps every such pair with its hold overlap, so the weak matches can
be looked at by a person (a weak homography gives an unreliable overlap, as W39 black showed). Nothing is changed.
Run from Desktop/label-pose-20261106 with the cv2 venv: python -I <this file>  -> run/problem_check/same_wall_all.json"""
import sys, json, itertools, pathlib, numpy as np
sys.path.insert(0, str(pathlib.Path(__file__).parent))
import find_same as FS

if __name__ == "__main__":
    V, P = FS.V, FS.P; F = {v: FS.feat(v) for v in V}; out = []
    pairs = [(a, b) for a, b in itertools.combinations(V, 2) if P[a]["problem"] != P[b]["problem"]]
    print(len(V), "videos,", len(pairs), "pairs with different problem numbers", flush=True)
    for k, (a, b) in enumerate(pairs):
        if k % 2000 == 0: print(" ", k, len(out), flush=True)
        n, H = FS.match(F[a], F[b])
        if n < 15: continue
        try: ov = min(FS.overlap_h(a, b, H), FS.overlap_h(b, a, np.linalg.inv(H))); o1 = max(FS.overlap_h(a, b, H), FS.overlap_h(b, a, np.linalg.inv(H)))
        except np.linalg.LinAlgError: ov = o1 = None
        out.append(dict(a=a, b=b, pa=P[a]["problem"], pb=P[b]["problem"], wa=P[a]["wall"], wb=P[b]["wall"], ca=P[a].get("colour") or "", cb=P[b].get("colour") or "",
                        sa=FS.side(a), sb=FS.side(b), inliers=n, ov=None if ov is None else round(ov, 2), ov_one=None if o1 is None else round(o1, 2), colour_ok=FS.colour_ok(a, b)))
    json.dump(out, open("run/problem_check/same_wall_all.json", "w", encoding="utf-8"), ensure_ascii=False)
    print(len(out), "pairs matched as the same wall")
