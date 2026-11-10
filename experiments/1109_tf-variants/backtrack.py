"""Backtracking in the recommendations (11/09): a candidate that sends a limb back to the spot it left in the previous
move of the same attempt. How often the transformer proposes it, how often people do it, and the effect of pushing such
candidates to the end of the list. Uses run/tf_misses/cands.pkl (tf_misses.py: base net, test v2).
Usage (from run/, R = <repo>): PYTHONPATH=$R/src python $R/experiments/1109_tf-variants/backtrack.py
"""
import sys, csv, pickle, numpy as np, knn
sys.argv = sys.argv[:1]
import tf_curve as T

D = knn.load(); d = np.load("moves.npz"); ok = np.where(knn.ok_rows(d))[0]
CSV = list(csv.DictReader(open("moves.csv", encoding="utf-8")))
C = pickle.load(open("tf_misses/cands.pkl", "rb")); te = [i for i in np.where(D["test"])[0]]
att = {}
for k, r in enumerate(CSV): att.setdefault(r["attempt_id"], []).append((int(r["from_frame"]), k))


def back_points(i):
    """{limb: spot it left in the previous move} in row i's coordinates."""
    k = ok[i]; r = CSV[k]; prev = [kk for f, kk in sorted(att[r["attempt_id"]]) if f < int(r["from_frame"])]
    if not prev: return {}
    p = prev[-1]; out = {}
    for l in np.where(d["moved"][p])[0]:
        px = d["end_a"][p][l] * d["arm_px"][p] + d["com_a_px"][p]
        out[int(l)] = (px - d["com_a_px"][k]) / d["arm_px"][k]
    return out


def is_back(c, bp):
    return any(l in bp and np.linalg.norm(c[1][l] - bp[l]) < knn.HIT for l in np.where(c[0])[0])


def demote(L, bp):
    return [c for c in L if not is_back(c, bp)] + [c for c in L if is_back(c, bp)]


BP = {i: back_points(i) for i in te}
truth_back = np.mean([any(np.linalg.norm(D["eb"][i][l] - p) < knn.HIT for l, p in BP[i].items() if D["mv"][i][l]) for i in te])
top3_back = np.mean([any(is_back(c, BP[i]) for c in C[i][:3]) for i in te])
top1_back = np.mean([is_back(C[i][0], BP[i]) for i in te if C[i]])
r0 = np.array([T.rank(D, i, C[i]) for i in te]); r1 = np.array([T.rank(D, i, demote(C[i], BP[i])) for i in te])
s = np.array([T.kind(D, i) == "single -> hold" for i in te])
print(f"test v2 {len(te)} rows | people go back to the spot just left: {truth_back:.3f} of rows")
print(f"transformer: top-1 is a backtrack {top1_back:.3f}, top-3 holds one {top3_back:.3f}")
for n, r in (("as is", r0), ("backtracks last", r1)):
    print(f"  {n:16s} all @1 {(r < 1).mean():.3f} @3 {(r < 3).mean():.3f} @10 {(r < 10).mean():.3f} | single->hold @3 {(r[s] < 3).mean():.3f} @10 {(r[s] < 10).mean():.3f}")
# check: knn.load's D["back"] + knn.back_last (the rule now inside tf_curve.tf_cands) give the same as above
assert all(set(D["back"][i]) == set(BP[i]) and all(np.allclose(D["back"][i][l], BP[i][l]) for l in BP[i]) for i in te)
r2 = np.array([T.rank(D, i, knn.back_last(C[i], D["back"][i])) for i in te]); assert (r2 == r1).all()
print("knn.back_last matches")
