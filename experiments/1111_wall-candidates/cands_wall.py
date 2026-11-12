"""Foot wall candidates beside the transformer's top 10: the default candidate list gets a second list (11/11).

Decision (user, 11/11): the candidate source stays the transformer, no hold enumeration. Its top 10 misses wall
arrivals (single -> wall 0.13 of test v2 rows), so NW foot wall candidates are kept BESIDE it: wall grid spots with no
hold near, scored by where the transformer's own hypotheses send that foot (wall_recall.py, "wall only, any-contact,
feet"). They stay a list of their own: merged into one order they push hold moves out (wall_recall.py: 0.86 -> 0.74),
and the efficiency order is not applied to them. The top 10 file run/tf_misses/cands.pkl is not touched.
Here, for every test v2 row: the list from the same net as cands.pkl (checked), the coarse veto on it (the first NW
that pass), the recall of top 10 + wall list before and after the veto (wall_score.py's rule: a real wall arrival
counts when a wall candidate of the same limb is within the radius), and a body for each wall candidate (next_pose MLP).
Input (in run/): what knn.load reads, tf_misses/cands.pkl (tf_misses.py), next_pose_mlp.pt (next_pose.py).
Usage (from run/, R = <repo>, needs torch; about 3 min): PYTHONPATH=$R/src [NPROC=6] python $R/experiments/1111_wall-candidates/cands_wall.py
  -> run/tf_misses/cands_wall.pkl  {row: [(moved, targets, contacts)]}, veto-passed, best first (same layout as cands.pkl)
     run/tf_misses/cands_wall_pose.pkl  {row: (n, 25, 2)} for rows with a trusted pose;  run/cands_wall.txt
CPU: the veto pool is pinned to cores 16-21 like eff_rank.py; AFFINITY=0 turns the pin off.
"""
import os, sys, pathlib, pickle, time, multiprocessing, numpy as np
for _d in ("1111_efficiency-from-data", "1111_next-pose"):          # wall_recall.py and next_pose.py live in those experiment folders
    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / _d))
import coarse_check as C

NW, TRY = 10, 30                                        # keep the first NW that pass; give up after TRY spots


def vet(a):
    """(ea, ca, [(limb, spot)] best first) -> ([(moved, targets, contacts)] the first NW passing coarse_check.check, spots tried)."""
    ea, ca, pts = a; keep, tried = [], 0
    for l, p in pts[:TRY]:
        mv = np.eye(4, dtype=bool)[l]; eb = ea.copy(); eb[l] = p; cb = ca.copy(); cb[l] = 1; tried += 1
        if C.check(ea, ca, eb, cb, mv)[0]: keep.append((mv, eb, cb))
        if len(keep) == NW: break
    return keep, tried


if __name__ == "__main__":
    if os.environ.get("AFFINITY") != "0" and os.name == "nt":            # children inherit the mask (as eff_rank.py)
        import ctypes
        k32 = ctypes.WinDLL("kernel32"); k32.GetCurrentProcess.restype = ctypes.c_void_p
        k32.SetProcessAffinityMask.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
        k32.SetProcessAffinityMask(k32.GetCurrentProcess(), (1 << 22) - (1 << 16))
    import knn, tf_curve as T, wall_recall as W, wall_score as WS
    from next_pose import predict
    out = []
    def P(*a):
        s = " ".join(str(x) for x in a); print(s, flush=True); out.append(s)
    t0 = time.time(); D = W.D; te = np.where(D["test"])[0][:int(os.environ.get("ROWS", 10 ** 6))]
    tr = np.where(np.isin(D["vid"], np.unique(D["vid"][D["train"]])))[0]
    L, tf10 = W.lists(T.train(D, tr, seed=0), te); feet = L["wall only, any-contact, feet"]
    CA = pickle.load(open("tf_misses/cands.pkl", "rb"))
    same = [len(CA[i]) == len(c) and all((a[0] == b[0]).all() and np.allclose(a[1][a[0]], b[1][b[0]], atol=1e-3) for a, b in zip(CA[i], c)) for i, c in zip(te, tf10)]
    P(f"test v2 {len(te)} rows; this net's top 10 equals run/tf_misses/cands.pkl on {np.mean(same):.3f} of rows (same net = 1.000)")
    with multiprocessing.Pool(int(os.environ.get("NPROC", 6))) as pool:
        res = pool.map(vet, [(D["ea"][i], D["ca"][i], [(l, p) for _, _, l, p in feet[k]]) for k, i in enumerate(te)], chunksize=4)
    CW = {int(i): r[0] for i, r in zip(te, res)}; tried = np.array([r[1] for r in res]); kept = np.array([len(r[0]) for r in res])
    P(f"foot wall list: first {NW} that pass the coarse veto; spots tried a row {tried.mean():.1f}, so the veto drops {1 - kept.sum() / tried.sum():.3f} of the spots it sees; "
      f"rows with {NW} candidates {np.mean(kept == NW):.3f}, with none {np.mean(kept == 0):.3f}   [{time.time() - t0:.0f}s]")

    wk = [k for k, i in enumerate(te) if WS.real_walls(i)]; r0 = np.array([T.rank_split(D, i, c) for i, c in zip(te, tf10)]) < np.inf
    kinds = np.array([T.kind(D, i) for i in te]); wm = np.isin(np.arange(len(te)), wk)
    own = [[(int(l), tgt[l]) for mv, tgt, ct in tf10[k] for l in np.where(mv & (ct == 1))[0]] for k in range(len(te))]      # the top 10's own wall moves
    lists = {"top 10 alone": [[] for _ in te], f"+ first {NW} of the list (no veto, as wall_score.py)": [[(l, p) for _, _, l, p in feet[k][:NW]] for k in range(len(te))],
             f"+ first {NW} that pass the veto (saved)": [[(int(m.argmax()), e[m.argmax()]) for m, e, _ in CW[int(i)]] for i in te]}
    cols = [("ALL", np.ones(len(te), bool))] + [(k, kinds == k) for k in ("single -> hold", "multi-limb", "single -> wall", "single -> air")] + [("wall rows", wm)]
    P("\nreal move in the list (tf_curve.rank_split on the top 10, or a real wall arrival within the radius of a same-limb wall candidate)")
    P(f"  {'':64s}" + "".join(f"{f'{c} ({int(s.sum())})':>21s}" for c, s in cols) + "   wall spot itself")
    for name, Cn in lists.items():
        dn = np.full(len(te), np.inf)
        for k in wk: dn[k] = WS.near(te[k], own[k] + Cn[k])
        for r in (0.3, 0.5):
            h = r0 | (dn < r); P(f"  {f'{name}, radius {r}':64s}" + "".join(f"{h[s].mean():21.3f}" for _, s in cols) + f"   {(dn[wk] < r).mean():16.3f}")
    r0h = np.array([T.rank_split(D, i, c, hold=True) for i, c in zip(te, tf10)]) < np.inf
    P("the same with the hold rule for the top 10 (11/12: a target on the same hold region as the clicked point is right)")
    for name, Cn in lists.items():
        dn = np.full(len(te), np.inf)
        for k in wk: dn[k] = WS.near(te[k], own[k] + Cn[k])
        for r in (0.3, 0.5):
            h = r0h | (dn < r); P(f"  {f'{name}, radius {r}':64s}" + "".join(f"{h[s].mean():21.3f}" for _, s in cols) + f"   {(dn[wk] < r).mean():16.3f}")
    P(f"candidates a row: top 10 {np.mean([len(c) for c in tf10]):.1f} + wall {kept.mean():.1f}")

    d = np.load(os.environ.get("MOVES", "moves") + ".npz"); A = np.nan_to_num(d["A"][knn.ok_rows(d)]); PO = {}
    for i in te:
        c = CW[int(i)]
        if not D["body"][i] or not c: continue
        rep = lambda a: np.repeat(a[None], len(c), 0)
        PO[int(i)] = predict(rep(A[i]), rep(D["ea"][i]), rep(D["ca"][i]), np.array([e for _, e, _ in c]), np.array([b for _, _, b in c]), np.array([m for m, _, _ in c]))
    gap = [np.linalg.norm(p[[23, 24, 17, 20][int(m.argmax())]] - e[m.argmax()]) for i in PO for p, (m, e, _) in zip(PO[i], CW[i])]
    P(f"pose for each wall candidate: {len(PO)} rows with a trusted pose, {len(gap)} candidates; foot joint of the pose to the candidate's wall spot: mean {np.mean(gap):.3f} arm")
    pickle.dump(CW, open("tf_misses/cands_wall.pkl", "wb")); pickle.dump(PO, open("tf_misses/cands_wall_pose.pkl", "wb"))
    open("cands_wall.txt", "w", encoding="utf-8").write("\n".join(out) + "\n")
