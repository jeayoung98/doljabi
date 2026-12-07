"""Does mixing the transformer and kNN hold-density candidate lists beat either alone? (11/09)
Test v2, all train videos, REPEATS runs; same nets/kNN as tf_curve.py. Mixes:
  interleave   TF1, kNN1, TF2, kNN2, ... (duplicates dropped)
  TF2+kNN      TF top 2, then kNN, then the rest of TF
  RRF w        score = w/(60+rank_TF) + (1-w)/(60+rank_kNN); a candidate in both lists gets both terms
Usage (from run/, R = <repo>): PYTHONPATH=$R/src python $R/experiments/1109_tf-variants/ens_tf_knn.py   -> run/ens_tf_knn_<holds>.txt
"""
import sys, numpy as np, knn
sys.argv = sys.argv[:1]
import tf_curve as T

K = max(knn.KS)


def same(a, b):
    return (a[0] == b[0]).all() and (np.linalg.norm(a[1][a[0]] - b[1][a[0]], axis=1) < knn.HIT).all()


def interleave(a, b):
    return knn.dedupe([c for pair in zip(a, b) for c in pair] + a[len(b):] + b[len(a):], K)


def rrf(a, b, w):
    pool = []
    for src, wt in ((a, w), (b, 1 - w)):
        for r, c in enumerate(src):
            for p in pool:
                if same(p[1], c): p[0] += wt / (60 + r); break
            else: pool.append([wt / (60 + r), c])
    return [c for _, c in sorted(pool, key=lambda t: -t[0])][:K]


if __name__ == "__main__":
    D = knn.load(); te = np.where(D["test"])[0]; trv = np.unique(D["vid"][D["train"]])
    tr = np.where(np.isin(D["vid"], trv))[0]; B = knn.bank(D, tr)
    kn = {i: T.knn_density(B, D, i) for i in te}
    mixes = {"transformer": lambda a, b: a, "kNN hold-density": lambda a, b: b, "interleave": interleave,
             "TF2+kNN": lambda a, b: knn.dedupe(a[:2] + b + a[2:], K)}
    for w in (0.3, 0.5, 0.7): mixes[f"RRF w={w}"] = lambda a, b, w=w: rrf(a, b, w)
    res = {m: [] for m in mixes}; kinds = []
    for f in range(T.REPEATS):
        net = T.train(D, tr, seed=f)
        for i, c in zip(te, T.tf_cands(net, D, te)):
            for m, fn in mixes.items(): res[m].append(T.rank(D, i, fn(c, kn[i])))
            kinds.append(T.kind(D, i))
        print("run", f, "done", flush=True)
    kinds = np.array(kinds); s = kinds == "single -> hold"
    out = [f"test v2 {len(te)} rows, {len(trv)} train videos, mean of {T.REPEATS} runs, holds = {T.HOLDS}", ""]
    for m, r in res.items():
        r = np.array(r)
        out.append(f"{m:17s} hit@1 {(r < 1).mean():.3f}  @3 {(r < 3).mean():.3f}  @5 {(r < 5).mean():.3f}  @10 {(r < 10).mean():.3f}"
                   f"   single->hold @3 {(r[s] < 3).mean():.3f}")
    txt = "\n".join(out); print(txt); open(f"ens_tf_knn_{T.HOLDS}.txt", "w", encoding="utf-8").write(txt + "\n")
