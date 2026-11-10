"""Short / long moves handled separately (11/09). The base transformer misses short (< 0.5 arm, hit@10 0.64) and long
(> 2 arm, 0.55) single limb -> hold moves. Train two specialists on the train rows of each length band and mix their
lists into the base list; test v2, all train videos, SEEDS runs.
  short expert: train rows whose longest limb move < SHORT_TRAIN arm;  long expert: > LONG_TRAIN arm
Mixes: base alone | base 8 + short 1 + long 1 | RRF(base, short, long; weights) | base 6 + short 2 + long 2
Usage (from run/, R = <repo>): PYTHONPATH=$R/src python $R/experiments/1109_tf-variants/tf_dist.py -> run/tf_dist.txt
"""
import os, sys, pickle, numpy as np, knn
sys.argv = sys.argv[:1]
import tf_curve as T

SEEDS = int(os.environ.get("SEEDS", 2)); SHORT_TRAIN, LONG_TRAIN = 0.7, 1.5; K = max(knn.KS)


def span(D, i):
    m = D["mv"][i]
    return float(np.linalg.norm(D["eb"][i][m] - D["ea"][i][m], axis=1).max()) if m.any() else 0.0


def same(a, b): return (a[0] == b[0]).all() and (np.linalg.norm(a[1][a[0]] - b[1][a[0]], axis=1) < knn.HIT).all()


def slots(lists, ns):
    out = []
    for L, n in zip(lists, ns):
        out += [c for c in L if not any(same(c, o) for o in out)][:n]
    return knn.dedupe(out + lists[0], K)


def rrf(lists, ws):
    pool = []
    for L, w in zip(lists, ws):
        for r, c in enumerate(L):
            for p in pool:
                if same(p[1], c): p[0] += w / (60 + r); break
            else: pool.append([w / (60 + r), c])
    return [c for _, c in sorted(pool, key=lambda t: -t[0])][:K]


if __name__ == "__main__":
    D = knn.load(); te = np.where(D["test"])[0]; trv = np.unique(D["vid"][D["train"]]); tr = np.where(np.isin(D["vid"], trv))[0]
    sp = np.array([span(D, i) for i in range(len(D["mv"]))])
    trS, trL = tr[sp[tr] < SHORT_TRAIN], tr[sp[tr] > LONG_TRAIN]
    print(f"train rows all {len(tr)}, short {len(trS)}, long {len(trL)}", flush=True)
    mixes = {"base": lambda b, s, l: b,
             "base 8 + short 1 + long 1": lambda b, s, l: slots([b, s, l], [8, 1, 1]),
             "base 6 + short 2 + long 2": lambda b, s, l: slots([b, s, l], [6, 2, 2]),
             "RRF 0.6/0.2/0.2": lambda b, s, l: rrf([b, s, l], [0.6, 0.2, 0.2]),
             "RRF 0.5/0.25/0.25": lambda b, s, l: rrf([b, s, l], [0.5, 0.25, 0.25])}
    res = {m: [] for m in mixes}; rows = []
    for f in range(SEEDS):
        lists = [T.tf_cands(T.train(D, idx, seed=f), D, te) for idx in (tr, trS, trL)]
        for i, b, s, l in zip(te, *lists):
            for m, fn in mixes.items(): res[m].append(T.rank(D, i, fn(b, s, l)))
            rows.append(i)
        print("seed", f, "done", flush=True)
    rows = np.array(rows); kind = np.array([T.kind(D, i) for i in rows]); s = kind == "single -> hold"; dist = sp[rows]
    bands = [("< 0.5", dist < 0.5), ("0.5-2", (dist >= 0.5) & (dist <= 2)), ("> 2", dist > 2)]
    out = [f"test v2 {len(te)} rows, {len(trv)} train videos, {SEEDS} seeds; train rows all {len(tr)}, short (<{SHORT_TRAIN}) {len(trS)}, long (>{LONG_TRAIN}) {len(trL)}",
           "all rows @3 / @10 | single->hold @3 / @10 | single->hold @10 by move length (arm): " + ", ".join(f"{n} ({(s & m).sum() // SEEDS})" for n, m in bands), ""]
    for m, r in res.items():
        r = np.array(r)
        out.append(f"{m:26s} {(r < 3).mean():.3f} / {(r < 10).mean():.3f} | {(r[s] < 3).mean():.3f} / {(r[s] < 10).mean():.3f} | "
                   + "  ".join(f"{(r[s & b] < 10).mean():.2f}" for _, b in bands))
    txt = "\n".join(out); print(txt); open("tf_dist.txt", "w", encoding="utf-8").write(txt + "\n")
