"""Where does a limb go on the wall? Read it from the pose model instead of listing wall spots (11/11).

Wall arrivals are 9% of the moves and candidates miss most of them (wall_recall.py, wall_score.py): the wall has no
fixed points. Idea: do not guess the spot as a candidate. Tell the pose MLP of next_pose.py everything about the move
except where the wall limb lands (it is told "this limb moves and lands on the wall", as for an air limb), and read the
spot from the pose it gives: the limb-end joint of that limb.
  rows     : rows with a trusted pose (D["body"]); arrival = a limb that moves and lands on the wall (click = truth)
  test v2  : trained on the train videos (early stop on the table's val videos), as next_pose.py
  5-fold   : the same over the train videos, each video held out once, so every train wall arrival is scored by a
             model that never saw its video (test v2 alone has 25 arrivals)
  compared : the limb stays where it is | where + the mean wall step of the training rows (left/right mirrored, hands
             and feet apart) | the pose model told the spot (how exact its limb-end joint is at best) | on test v2 the
             foot wall list of wall_recall.py (first candidate, and the nearest of the first 5 = picked with the answer)
Input (in run/): moves.npz / moves.csv, split files (knn.load); wall_score.pkl (wall_score.py) for the list rows.
Usage (from run/, R = <repo>, needs torch; several minutes on CPU): PYTHONPATH=$R/src python $R/experiments/1111_wall-candidates/wall_foot.py
  -> run/wall_foot.txt, run/wall_foot.pkl (test rows, layout of wall_score.pkl: PKL=wall_foot.pkl wall_score_draw.py)
ponytail: one pose per move, so one spot per wall arrival; several spots (a sampler) if one is too few.
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "1111_next-pose"))     # next_pose.py lives in that experiment folder
import os, pickle, numpy as np, torch, knn
import next_pose as NP

END, RADII, FOLDS = [23, 24, 17, 20], (0.3, 0.5, 0.8), 5
out = []
def P(*a):
    s = " ".join(str(x) for x in a); print(s, flush=True); out.append(s)


def hide(a):
    """The landing spot of a limb that moves onto the wall is not given (0, as next_pose.feats does for an air limb)."""
    A, B, ea, ca, eb, cb, mv = a
    return A, B, ea, ca, np.where((mv.astype(bool) & (cb == 1))[..., None], 0.0, np.nan_to_num(eb)), cb, mv


def fit_predict(args, tr, va, q, hidden):
    """next_pose's MLP trained on rows tr (+ mirror), early stop on va, mean of its seeds -> joints of B for rows q."""
    h = hide if hidden else (lambda a: a)
    a = args(tr); a2 = [np.concatenate([x, y]) for x, y in zip(h(a), h(NP.mirror(*a)))]
    Xtr, _ = NP.feats(a2[0], *a2[2:]); Ytr, Mtr = NP.target(*a2)
    av = h(args(va)); Xva, _ = NP.feats(av[0], *av[2:]); Yva, Mva = NP.target(*av)
    aq = h(args(q)); Xq, _ = NP.feats(aq[0], *aq[2:]); res = []
    for s in range(NP.SEEDS):
        net, _ = NP.fit(Xtr, Ytr, Mtr, Xva, Yva, Mva, s)
        with torch.no_grad(): res.append(net(torch.tensor(Xq)).numpy())
    return NP.base_pose(aq[0], *aq[2:6]) + np.mean(res, 0).reshape(-1, 25, 2)


if __name__ == "__main__":
    d = np.load(os.environ.get("MOVES", "moves") + ".npz"); ok = knn.ok_rows(d); D = knn.load()
    A, B, split = np.nan_to_num(d["A"][ok]), np.nan_to_num(d["B"][ok]), d["split"][ok]
    args = lambda idx: (A[idx], B[idx], D["ea"][idx], D["ca"][idx], D["eb"][idx], D["cb"][idx], D["mv"][idx].astype(np.float32))
    assert (hide(args(np.arange(50)))[4][(D["mv"][:50] & (D["cb"][:50] == 1))] == 0).all()
    body, wall = D["body"] & D["mv"].any(1), D["mv"] & (D["cb"] == 1)
    arr = lambda rows: [(i, l) for i in rows for l in np.where(wall[i])[0]]                    # (row, limb) wall arrivals
    tr0, va0, te = np.where(D["train"] & body & (split != "val"))[0], np.where(D["train"] & body & (split == "val"))[0], np.where(D["test"] & body)[0]

    def step(rows):
        """Mean wall step (eb - ea) of the wall arrivals of rows, left limbs mirrored onto the right: {hand/foot: (2,)}."""
        o = {0: [], 1: []}
        for i, l in arr(rows): v = D["eb"][i][l] - D["ea"][i][l]; o[l // 2].append(v * [1 if l % 2 else -1, 1])
        return {k: np.mean(v, 0) if v else np.zeros(2) for k, v in o.items()}

    def score(q, pred, told, prior):
        """Per wall arrival of rows q: distance of each method's spot to the clicked spot."""
        pos = {int(i): n for n, i in enumerate(q)}; r = []
        for i, l in arr(q):
            t, ea = D["eb"][i][l], D["ea"][i][l]
            r.append(dict(i=int(i), l=int(l), single=D["mv"][i].sum() == 1, stay=np.linalg.norm(ea - t), prior=np.linalg.norm(ea + prior[l // 2] * [1 if l % 2 else -1, 1] - t),
                          model=np.linalg.norm(pred[pos[i]][END[l]] - t), told=np.linalg.norm(told[pos[i]][END[l]] - t) if told is not None else np.nan, spot=pred[pos[i]][END[l]], pose=pred[pos[i]]))
        return r

    pt = fit_predict(args, tr0, va0, te, True)
    rt = score(te, pt, fit_predict(args, tr0, va0, te, False), step(np.concatenate([tr0, va0])))
    vids = np.unique(D["vid"][D["train"] & body]); np.random.default_rng(0).shuffle(vids); fold = {v: n % FOLDS for n, v in enumerate(vids)}
    allr = np.concatenate([tr0, va0]); fo = np.array([fold[v] for v in D["vid"][allr]]); rc = []
    for f in range(FOLDS):
        q, tr, va = allr[fo == f], np.array([i for i in tr0 if fold[D["vid"][i]] != f]), np.array([i for i in va0 if fold[D["vid"][i]] != f])
        rc += score(q, fit_predict(args, tr, va, q, True), None, step(np.concatenate([tr, va]))); print(f"fold {f}: {len(q)} rows held out", flush=True)

    R = pickle.load(open("wall_score.pkl", "rb")) if os.path.exists("wall_score.pkl") else {}   # test rows: first 5 foot wall candidates
    for x in rt:
        c = R.get(x["i"], dict(cands=[]))["cands"]; t = D["eb"][x["i"]][x["l"]]
        x["list1"] = np.linalg.norm(c[0][1] - t) if c and c[0][0] == x["l"] else np.inf
        x["list5"] = min([np.linalg.norm(p - t) for l, p in c if l == x["l"]], default=np.inf)

    def table(name, r, keys):
        P(f"\n{name}: {len(r)} wall arrivals ({sum(x['l'] >= 2 for x in r)} by a foot), in {len({x['i'] for x in r})} rows; distance from the clicked wall spot, arm (1 arm = about 47 cm)")
        P(f"  {'':52s}median   " + "  ".join(f"within {q}" for q in RADII))
        for k, lab in keys:
            v = np.array([x[k] for x in r]); P(f"  {lab:52s}{np.median(v):6.2f}   " + "  ".join(f"{(v < q).mean():10.3f}" for q in RADII))

    K = [("stay", "the limb stays where it is"), ("prior", "where it is + the mean wall step of the training rows"), ("model", "pose model, spot NOT given (read from its pose)")]
    P(f"rows with a trusted pose: train {len(tr0)}, val {len(va0)}, test v2 {len(te)}; wall arrivals without a trusted pose are left out "
      f"(train {int((wall.any(1) & D['train'] & ~D['body']).sum())} rows, test v2 {int((wall.any(1) & D['test'] & ~D['body']).sum())} rows)")
    table("test v2", rt, K + [("told", "pose model told the spot (its limb-end joint at best)"), ("list1", "foot wall list, its first candidate"), ("list5", "foot wall list, nearest of the first 5 (picked with the answer)")])
    table(f"train videos, {FOLDS}-fold over videos", rc, K)
    for lab, s in (("single limb -> wall (nothing else moves)", lambda x: x["single"]), ("wall limb moves with other limbs", lambda x: not x["single"]),
                   ("feet", lambda x: x["l"] >= 2), ("hands", lambda x: x["l"] < 2)):
        table(f"train videos, {FOLDS}-fold, {lab}", [x for x in rc if s(x)], K)
    open("wall_foot.txt", "w", encoding="utf-8").write("\n".join(out) + "\n")
    rec = {}
    for x in rt: r = rec.setdefault(x["i"], dict(cands=[], pose=[], dist=[])); r["cands"].append((x["l"], x["spot"])); r["pose"].append(x["pose"]); r["dist"].append(float(x["model"]))
    pickle.dump(rec, open("wall_foot.pkl", "wb"))
