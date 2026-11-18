"""Adopt "one candidate a hold" in the default candidate list (11/12, the user's call) and rebuild the saved files.

knn.dedupe now merges candidates that send the same limbs to the same hold region (D["regions"]), not only targets
within 0.15 arm; tf_curve.tf_cands passes the regions. DEDUPE=point gives the rule used up to 11/11.
Here:
  1. DEDUPE=point reproduces the saved list (run/tf_misses/cands_backup_1111.pkl) on every test v2 row;
  2. the new list: recall by the point rule and by the hold rule, candidates a row, rows that changed;
  3. run/tf_misses/cands.pkl and run/eff_rank.pkl are rewritten for the new list. The physics numbers of a candidate do
     not depend on the rest of the list, so they are copied from the old eff_rank.pkl; only rows where the new list
     holds a candidate the old one cut off are run again (eff_rank.row).
Backups: run/tf_misses/cands_point_1111.pkl, run/eff_rank_point_1111.pkl.
After this: eff_rank.py reuse, cand_pose.py, cands_wall.py, HOLDS_ALL=1 route_cands.py (their files follow cands.pkl).
Input (in run/): what knn.load reads, tf_misses/cands_backup_1111.pkl (the list of 11/11), eff_rank.pkl.
Usage (from run/, R = <repo>, needs torch): PYTHONPATH=$R/src [NPROC=6] python $R/experiments/1112_precision-review/adopt_dedupe.py  -> run/adopt_dedupe.txt
"""
import os, pickle, shutil, multiprocessing, numpy as np

if __name__ == "__main__":
    import knn, tf_curve as T, eff_rank as E
    out = []
    def P(*a):
        s = " ".join(str(x) for x in a); print(s, flush=True); out.append(s)
    D = E.D; te = np.where(D["test"])[0]; tr = np.where(np.isin(D["vid"], np.unique(D["vid"][D["train"]])))[0]; net = T.train(D, tr, seed=0)
    old = pickle.load(open("tf_misses/cands_backup_1111.pkl", "rb")); R = pickle.load(open("eff_rank_point_1111.pkl" if os.path.exists("eff_rank_point_1111.pkl") else "eff_rank.pkl", "rb"))
    eq = lambda a, b: (a[0] == b[0]).all() and np.allclose(a[1][a[0]], b[1][b[0]], atol=1e-3)
    os.environ["DEDUPE"] = "point"; pt = T.tf_cands(net, D, te); del os.environ["DEDUPE"]; new = T.tf_cands(net, D, te)
    same = np.mean([len(old[i]) == len(c) and all(eq(a, b) for a, b in zip(old[i], c)) for i, c in zip(te, pt)])
    P(f"test v2 {len(te)} rows. DEDUPE=point equals the saved list of 11/11 on {same:.3f} of rows"); assert same == 1.0
    fmt = lambda C, h: " ".join(f"@{k} {np.mean([T.rank_split(D, i, c, hold=h) < k for i, c in zip(te, C)]):.3f}" for k in (1, 3, 5, 10))
    for name, C in (("merged within 0.15 arm (up to 11/11)", pt), ("one candidate a hold (now)", new)):
        P(f"  {name:38s} point rule {fmt(C, False)} | hold rule {fmt(C, True)} | candidates a row {np.mean([len(c) for c in C]):.1f}")
    P(f"rows whose list changed: {np.mean([len(a) != len(b) or not all(eq(x, y) for x, y in zip(a, b)) for a, b in zip(pt, new)]):.3f}")

    res_old = {int(i): (real, o) for i, real, o in R["res"]}; rows = [int(i) for i in R["rows"]]; pos = {int(i): k for k, i in enumerate(te)}
    res, redo = {}, []
    for i in rows:
        c, (real, o) = new[pos[i]], res_old[i]; got = [next((o[j] for j, b in enumerate(old[i]) if eq(a, b)), None) for a in c]
        if any(g is None for g in got): redo.append(i)
        else: res[i] = (i, real, got)
    if redo:
        with multiprocessing.Pool(int(os.environ.get("NPROC", 6))) as pool:
            for r in pool.map(E.row, [(i, new[pos[i]]) for i in redo], chunksize=1): res[int(r[0])] = r
    P(f"physics: copied for {len(rows) - len(redo)} rows, run again for {len(redo)} rows that hold a candidate the old list cut off")
    for src, dst in (("tf_misses/cands.pkl", "tf_misses/cands_point_1111.pkl"), ("eff_rank.pkl", "eff_rank_point_1111.pkl")):
        if not os.path.exists(dst): shutil.copy(src, dst)
    CA = {(i if not isinstance(i, int) else i): c for i, c in zip(te, new)}
    pickle.dump({k: v for k, v in zip(list(old.keys()), [new[pos[int(k)]] for k in old.keys()])}, open("tf_misses/cands.pkl", "wb"))
    pickle.dump(dict(rows=R["rows"], res=[res[i] for i in rows]), open("eff_rank.pkl", "wb"))
    open("adopt_dedupe.txt", "w", encoding="utf-8").write("\n".join(out) + "\n")
