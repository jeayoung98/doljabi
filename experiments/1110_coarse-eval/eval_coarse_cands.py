"""What the coarse veto (coarse_check.py) rejects among candidates, test v2 rows.
1. Transformer top 10 (run/tf_misses/cands.pkl): rejected share of hits (should be ~0) and of misses.
2. Exhaustive single-limb moves: every limb x every hold point of the scene (holds clicked for the video) and a wall
   grid (WALL_STEP apart, within WALL_R arm of the limb): rejected share by contact type and distance.
Usage (from run/, R = <repo>): PYTHONPATH=$R/src python $R/experiments/1110_coarse-eval/eval_coarse_cands.py [N rows] -> run/eval_coarse_cands.txt
"""
import sys, os, pickle, collections, multiprocessing, numpy as np, knn, coarse_check as C

D = knn.load()
WALL_R, WALL_STEP = 4.0, 0.5
GRID = np.array([(x, y) for x in np.arange(-WALL_R, WALL_R + 1e-9, WALL_STEP) for y in np.arange(-WALL_R, WALL_R + 1e-9, WALL_STEP)
                 if 1e-9 < np.hypot(x, y) <= WALL_R])


def judge(i, mv, tgt, ct):
    eb = np.where(mv[:, None], tgt, D["ea"][i]); cb = np.where(mv, ct, D["ca"][i])
    return C.check(D["ea"][i], D["ca"][i], eb, cb, mv)


def row(args):
    i, cands = args; ea = D["ea"][i]; out = {"tf": [], "enum": []}
    for mv, tgt, ct in cands:
        hit = (mv == D["mv"][i]).all() and (np.linalg.norm(tgt[mv] - D["eb"][i][mv], axis=1) < knn.HIT).all()
        out["tf"].append((hit, judge(i, mv, tgt, ct)[0]))
    for l in range(4):
        if D["ca"][i][l] == 2: continue
        opts = [(0, p) for p in D["holds"][i] if np.linalg.norm(p - ea[l]) > knn.HIT] + [(1, ea[l] + o) for o in GRID]
        for c, p in opts:
            mv = np.zeros(4, bool); mv[l] = True; tgt = ea.copy(); tgt[l] = p; ct = np.full(4, c)
            out["enum"].append((l, c, float(np.linalg.norm(p - ea[l])), judge(i, mv, tgt, ct)))
    return i, out


if __name__ == "__main__":
    C_ = pickle.load(open("tf_misses/cands.pkl", "rb"))
    te = [i for i in np.where(D["test"])[0] if (D["ca"][i] < 3).all()]
    if len(sys.argv) > 1: te = te[:: max(1, len(te) // int(sys.argv[1]))]
    with multiprocessing.Pool(int(os.environ.get("NPROC", 8))) as pool: res = pool.map(row, [(i, C_[i]) for i in te], chunksize=2)
    tf = [x for _, o in res for x in o["tf"]]; en = [x for _, o in res for x in o["enum"]]
    h = [ok for hit, ok in tf if hit]; m = [ok for hit, ok in tf if not hit]
    out = [f"{len(te)} test v2 rows",
           f"transformer top 10: hits {len(h)} rejected {1 - np.mean(h):.3f} | misses {len(m)} rejected {1 - np.mean(m):.3f}"]
    why = collections.Counter(r[1] for *_, r in en if not r[0])
    out.append(f"exhaustive single-limb: {len(en)} candidates, rejected {np.mean([not r[0] for *_, r in en]):.3f}; reasons {dict(why.most_common())}")
    for lname, ls in (("hands", (0, 1)), ("feet", (2, 3))):
        for cname, c in (("hold", 0), ("wall", 1)):
            for lo, hi in ((0, 1), (1, 2), (2, 3), (3, 9)):
                v = [not r[0] for l, cc, d, r in en if l in ls and cc == c and lo <= d < hi]
                if v: out.append(f"  {lname} -> {cname}, {lo}-{hi} arm: {len(v):6d} rejected {np.mean(v):.3f}")
    txt = "\n".join(out); print(txt); open("eval_coarse_cands.txt", "w", encoding="utf-8").write(txt + "\n")
