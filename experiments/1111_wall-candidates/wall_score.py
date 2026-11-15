"""Is the wall-arrival recall low because the candidates are bad or because the hit rule is strict? (11/11)

wall_recall.py counts a wall candidate as right only within knn.WALL_TOL (0.3 arm) of the spot the climber used, but a
smear can go anywhere on the wall, so a candidate 0.4 arm away may be just as good. Nothing is retrained here: the same
lists are scored again with wider radii, with the ceiling "that limb is sent to the wall at all", and beside a random
baseline, because a wider rule lifts every number.
  lists    : the transformer's own top 10; the foot wall list of wall_recall.py (first 5 / 10 / all 60)
  rows     : test v2 rows with a real wall arrival; a row counts when one of its real wall arrivals has a wall
             candidate of the same limb within the radius
  baseline : the same limbs as the list's wall candidates, each at a random wall spot of that limb's grid
             (within 2.6 arm of the limb, not near a hold), mean of DRAWS draws. What the list adds over this is
             its skill at placing the spot; at radius "any" the two are equal by construction.
Input (in run/): moves.npz / moves.csv and the split files (knn.load).
       next_pose_mlp.pt (1111_next-pose/next_pose.py) for the poses saved for wall_score_draw.py.
Usage (from run/, R = <repo>, needs torch): PYTHONPATH=$R/src python $R/experiments/1111_wall-candidates/wall_score.py
  -> run/wall_score.txt, run/wall_score.pkl
"""
import sys, pathlib
for _d in ("1111_efficiency-from-data", "1111_next-pose"):          # wall_recall.py and next_pose.py live in those experiment folders
    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / _d))
import numpy as np, knn, tf_curve as T, wall_recall as W

D, RADII, DRAWS = W.D, (0.3, 0.5, 0.8, 1.2, np.inf), 200
out = []
def P(*a):
    s = " ".join(str(x) for x in a); print(s, flush=True); out.append(s)


def real_walls(i):
    return [l for l in range(4) if D["mv"][i][l] and D["cb"][i][l] == 1]


def grid(i, l):
    """Wall spots of limb l exactly as wall_recall.lists makes them."""
    H, G = D["holds"][i], D["ea"][i][l] + W.OFF
    return G[np.linalg.norm(G[:, None] - H[None], axis=2).min(1) >= W.NEAR_HOLD] if len(H) else G


def near(i, cands):
    """cands [(limb, point)] -> distance from a real wall arrival of row i to the nearest wall candidate of the same limb
    (the best over the row's real arrivals); inf when no candidate sends such a limb to the wall."""
    return min([np.linalg.norm(p - D["eb"][i][l]) for l in real_walls(i) for l2, p in cands if l2 == l], default=np.inf)


if __name__ == "__main__":
    assert near(0, []) == np.inf
    te = np.where(D["test"])[0]; tr = np.where(np.isin(D["vid"], np.unique(D["vid"][D["train"]])))[0]
    L, tf10 = W.lists(T.train(D, tr, seed=0), te); feet = L["wall only, any-contact, feet"]
    wk = [k for k, i in enumerate(te) if real_walls(i)]; rng = np.random.default_rng(0)
    lists = {"transformer top 10": [[(int(l), tgt[l]) for mv, tgt, ct in tf10[k] for l in np.where(mv & (ct == 1))[0]] for k in range(len(te))]}
    for n in (5, 10, W.CAP): lists[f"foot wall list, first {n}"] = [[(l, p) for _, _, l, p in feet[k][:n]] for k in range(len(te))]
    for k in wk:                                         # radius 0.3 is wall_recall's own rule
        assert (near(te[k], lists["foot wall list, first 10"][k]) < knn.WALL_TOL) == any(W.hit(te[k], c) for c in feet[k][:10])
    nl = sum(len(real_walls(te[k])) for k in wk); nf = sum(l >= 2 for k in wk for l in real_walls(te[k]))
    P(f"test v2: {len(wk)} rows with a real wall arrival ({nl} limb arrivals, {nf} by a foot), of {len(te)} rows; K={T.K} net seed 0, table {len(set(D['vid']))} videos")
    P(f"a row counts when a wall candidate of the same limb is within the radius of a real wall arrival; 1 arm = about 47 cm; baseline = same limbs, random spots, {DRAWS} draws\n")
    head = "".join(f"{('any' if np.isinf(r) else f'{r:.1f}'):>8s}" for r in RADII)
    P(f"{'':36s}{head}   wall candidates a row   median distance to the nearest (rows with one)")
    res = {}
    for name, C in lists.items():
        d = np.array([near(te[k], C[k]) for k in wk]); res[name] = d
        rd = np.array([[near(te[k], [(l, (g := grid(te[k], l))[rng.integers(len(g))]) for l, _ in C[k]]) for k in wk] for _ in range(DRAWS)])
        f = np.isfinite(d)
        P(f"{name:36s}" + "".join(f"{(d < r).mean():8.3f}" for r in RADII) + f"   {np.mean([len(C[k]) for k in wk]):5.1f}   {np.median(d[f]) if f.any() else float('nan'):.2f} ({int(f.sum())})")
        P(f"{'  same limbs, random spots':36s}" + "".join(f"{(rd < r).mean():8.3f}" for r in RADII) + f"           {np.median(rd[np.isfinite(rd)]) if np.isfinite(rd).any() else float('nan'):.2f}")
    P("\nwhole list on all rows: holds first 20 (hold-typed score) + foot wall list first 5; a wall row also counts by the rule above")
    rh = np.array([next((n for n, c in enumerate(L["holds, hold-typed score"][k]) if W.hit(i, c)), np.inf) for k, i in enumerate(te)]) < 20
    dw = np.full(len(te), np.inf); dw[wk] = res["foot wall list, first 5"]
    P(f"{'  real move in the list':36s}" + "".join(f"{(rh | (dw < r)).mean():8.3f}" for r in RADII) + f"   (holds alone {rh.mean():.3f})")
    P(f"{'  wall rows only':36s}" + "".join(f"{(rh | (dw < r))[wk].mean():8.3f}" for r in RADII) + f"   (holds alone {rh[wk].mean():.3f}: a multi-limb row counts when its hold limb is right)")
    # The list as it is used now, with wall candidates beside it: the transformer's own top 10 (tf_curve.tf_cands, no hold
    # enumeration) + the first n of the foot wall list. A row counts by tf_curve.rank_split on the top 10, or when a real
    # wall arrival has a wall candidate of the same limb (the top 10's own or the list's) within the radius.
    P("\ntransformer top 10 + foot wall list beside it (no hold enumeration): real move in the list, by kind of move")
    r0 = np.array([T.rank_split(D, i, c) for i, c in zip(te, tf10)]) < np.inf; kinds = np.array([T.kind(D, i) for i in te]); wm = np.isin(np.arange(len(te)), wk)
    cols = [("ALL", np.ones(len(te), bool))] + [(k, kinds == k) for k in ("single -> hold", "multi-limb", "single -> wall", "single -> air")] + [("wall rows", wm)]
    P(f"  {'':34s}" + "".join(f"{f'{c} ({int(s.sum())})':>21s}" for c, s in cols) + "   wall spot itself   candidates a row")
    for n in (0, 5, 10):
        dn = np.full(len(te), np.inf)
        for k in wk: dn[k] = near(te[k], lists["transformer top 10"][k] + (lists[f"foot wall list, first {n}"][k] if n else []))
        for r in (0.3, 0.5):
            h = r0 | (dn < r)
            P(f"  {f'top 10 + {n:2d} wall, radius {r}':34s}" + "".join(f"{h[s].mean():21.3f}" for _, s in cols) + f"   {(dn[wk] < r).mean():16.3f}   {np.mean([len(c) for c in tf10]) + n:6.1f}")
    P(f"  (top 10 alone by the strict rule of tf_curve.rank_split: ALL {r0.mean():.3f}, wall rows {r0[wm].mean():.3f})")
    open("wall_score.txt", "w", encoding="utf-8").write("\n".join(out) + "\n")
    # for wall_score_draw.py: the first 5 foot wall candidates of every wall row with a trusted pose, each with the body
    # the pose MLP (next_pose.predict, run/next_pose_mlp.pt) gives it, and its distance to the real wall spot of that limb
    import os, pickle
    from next_pose import predict
    d0 = np.load(os.environ.get("MOVES", "moves") + ".npz"); A = np.nan_to_num(d0["A"][knn.ok_rows(d0)]); rec = {}
    for k in wk:
        i = te[k]; C5 = lists["foot wall list, first 5"][k]
        if not D["body"][i] or not C5: continue
        mv = np.array([np.eye(4, dtype=bool)[l] for l, _ in C5]); rep = lambda a: np.repeat(a[None], len(C5), 0)
        eb = np.array([np.where(m[:, None], p, D["ea"][i]) for m, (_, p) in zip(mv, C5)]); cb = np.array([np.where(m, 1, D["ca"][i]) for m in mv])
        rec[int(i)] = dict(cands=C5, pose=predict(rep(A[i]), rep(D["ea"][i]), rep(D["ca"][i]), eb, cb, mv),
                           dist=[near(i, [c]) for c in C5])
    pickle.dump(rec, open("wall_score.pkl", "wb")); print(f"wall_score.pkl: {len(rec)} wall rows with a trusted pose")
