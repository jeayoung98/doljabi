"""Real-move pass rate of the coarse veto (coarse_check.py). Every labelled move (all videos) is a move a person did,
so every rejection is a false reject. Prints pass rate, reasons, and pass rate by move kind and by contact mix.
Usage (from run/, R = <repo>): PYTHONPATH=$R/src python $R/experiments/1110_coarse-eval/eval_coarse.py [N rows]  -> run/eval_coarse.txt
"""
import sys, os, collections, multiprocessing, numpy as np, knn, coarse_check as C

D = knn.load()


def one(i):
    return C.check(D["ea"][i], D["ca"][i], D["eb"][i], D["cb"][i], D["mv"][i])


def kind(i):
    m = D["mv"][i]
    if m.sum() > 1: return "multi-limb"
    return ["single -> hold", "single -> wall", "single -> air", "?"][min(D["cb"][i][m][0], 3)]


if __name__ == "__main__":
    rows = np.arange(len(D["mv"]))
    rows = rows[(D["ca"][rows] < 3).all(1) & (D["cb"][rows] < 3).all(1)]                     # contact types known
    if len(sys.argv) > 1: rows = rows[:: max(1, len(rows) // int(sys.argv[1]))]
    with multiprocessing.Pool(int(os.environ.get("NPROC", 8))) as pool: res = pool.map(one, rows, chunksize=8)
    ok = np.array([r[0] for r in res]); why = collections.Counter(r[1] for r in res)
    out = [f"{len(rows)} real moves, pass {ok.mean():.3f} ({ok.sum()}); reasons {dict(why.most_common())}"]
    for name, f in (("kind", kind),
                    ("hands on wall in B", lambda i: int(((D["cb"][i] == 1) & D["mv"][i] | (D["ca"][i] == 1) & ~D["mv"][i])[:2].sum())),
                    ("contacts in B", lambda i: int((np.where(D["mv"][i], D["cb"][i], D["ca"][i]) < 2).sum()))):
        g = collections.defaultdict(list)
        for i, o in zip(rows, ok): g[f(i)].append(o)
        out.append(f"by {name}: " + "  ".join(f"{k}: {np.mean(v):.3f} ({len(v)})" for k, v in sorted(g.items(), key=lambda t: str(t[0]))))
    fails = [(int(i), r[1]) for i, r in zip(rows, res) if not r[0]]
    open("eval_coarse_fails.txt", "w", encoding="utf-8").write("\n".join(f"{i} {w}" for i, w in fails) + "\n")
    txt = "\n".join(out); print(txt); open("eval_coarse.txt", "w", encoding="utf-8").write(txt + "\n")
