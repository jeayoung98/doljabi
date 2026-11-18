"""The candidate pipeline under the realistic hold condition, for the precision review (11/11).

So far every list was made knowing only the holds the climber touched in that attempt (D["holds"]): future holds are in,
unused holds are out, so candidates can only go to holds on the real path. The review of 11/11 (prec_review.py) was
judged on that easy condition. Here the model knows every clicked hold of the problem instead (HOLDS_ALL=1 in
knn.load) and the same pipeline is run for the stances of the first review, so the two reviews compare the same stances.
MODEL=same (default, the user's call 11/11): the net is the one already in use (trained on all train rows with the
touched holds, seed 0; checked against run/tf_misses/cands.pkl) and only the holds it is shown at test time change.
MODEL=retrain: a net trained on the train rows that have problem-hold clicks, with those holds (first try, kept as
run/route_cands_retrained.txt: top 10 @10 0.682 against 0.680 for MODEL=same, so the choice hardly moves recall).
  transformer top 10 -> coarse veto + efficiency order (eff_rank.row / entries) -> pose per candidate (next_pose.predict)
  -> 10 foot wall options that pass the veto (wall_recall.lists, cands_wall.vet) with their poses.
Recall of the real move is printed for all test v2 rows (top 10 alone, and with the wall list by wall_score's rule).
Input (in run/): what knn.load reads, tf_misses/prec_review/cards.json (the stances), next_pose_mlp.pt.
Usage (from run/, R = <repo>, needs torch; about 4 min): HOLDS_ALL=1 PYTHONPATH=$R/src [NPROC=6] python $R/experiments/1112_precision-review/route_cands.py
  -> run/route/tf_misses/cands.pkl, cands_wall.pkl, cands_wall_pose.pkl, run/route/cand_pose.pkl (layout of the
     default files, review stances only except cands.pkl), run/route/recall.json, run/route_cands.txt
"""
import os, sys, json, pickle, pathlib, multiprocessing, numpy as np
for _d in ("1111_efficiency-from-data", "1111_next-pose", "1111_wall-candidates"):   # wall_recall.py, next_pose.py, wall_score.py / cands_wall.py live there
    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / _d))

if __name__ == "__main__":
    assert os.environ.get("HOLDS_ALL") == "1", "run with HOLDS_ALL=1"
    import knn
    MODEL = os.environ.get("MODEL", "same"); del os.environ["HOLDS_ALL"]; D0 = knn.load(); os.environ["HOLDS_ALL"] = "1"   # D0: the touched holds, as the net in use was trained
    import tf_curve as T, eff_rank as E, wall_recall as W, wall_score as WS, cands_wall as CWm
    from next_pose import predict
    out = []
    def P(*a):
        s = " ".join(str(x) for x in a); print(s, flush=True); out.append(s)
    D = E.D; d = np.load(os.environ.get("MOVES", "moves") + ".npz"); A = np.nan_to_num(d["A"][knn.ok_rows(d)])
    rows = sorted({c["row"] for c in json.load(open("tf_misses/prec_review/cards.json", encoding="utf-8"))})
    has = np.array([r is not None for r in D["route"]]); te = np.where(D["test"])[0]
    tr = np.where(np.isin(D["vid"], np.unique(D["vid"][D["train"]])) & has)[0]
    assert has[te].all() and all(D["holds"][i] is D["route"][i] for i in te[:5])
    P(f"hold points shown to the model at test time: all clicked holds of the problem (median {np.median([len(D['holds'][i]) for i in te]):.0f} a test row); "
      f"test v2 {len(te)} rows; review stances {len(rows)}")
    if MODEL == "same":
        tr0 = np.where(np.isin(D0["vid"], np.unique(D0["vid"][D0["train"]])))[0]; net = T.train(D0, tr0, seed=0)
        old = pickle.load(open("tf_misses/cands.pkl", "rb")); new = T.tf_cands(net, D0, te)
        same = [len(old[i]) == len(c) and all((a[0] == b[0]).all() and np.allclose(a[1][a[0]], b[1][b[0]], atol=1e-3) for a, b in zip(old[i], c)) for i, c in zip(te, new)]
        P(f"model: the net in use (trained on {len(tr0)} train rows with the touched holds); with the touched holds its top 10 equals run/tf_misses/cands.pkl on {np.mean(same):.3f} of rows")
    else:
        net = T.train(D, tr, seed=0); P(f"model: retrained on {len(tr)} train rows that have problem-hold clicks ({len(set(D['vid'][tr]))} videos), with those holds")
    tf10 = T.tf_cands(net, D, te); CA = {int(i): c for i, c in zip(te, tf10)}
    r = np.array([T.rank_split(D, i, c) for i, c in zip(te, tf10)])
    L, _ = W.lists(net, te); feet = L["wall only, any-contact, feet"]; wk = [k for k, i in enumerate(te) if WS.real_walls(i)]
    own = [[(int(l), tgt[l]) for mv, tgt, ct in tf10[k] for l in np.where(mv & (ct == 1))[0]] for k in range(len(te))]
    dn = np.full(len(te), np.inf)
    for k in wk: dn[k] = WS.near(te[k], own[k] + [(l, p) for _, _, l, p in feet[k][:CWm.NW]])
    rec = {"list": float((r < np.inf).mean()), "list + wall": float(((r < np.inf) | (dn < 0.3)).mean())}
    P("real move in the top 10 (split): " + " ".join(f"@{k} {(r < k).mean():.3f}" for k in (1, 3, 10)) + f"; candidates a row {np.mean([len(c) for c in tf10]):.1f}")
    P(f"with {CWm.NW} foot wall options beside it (wall spot within 0.3 arm): {rec['list + wall']:.3f}; within 0.5: {((r < np.inf) | (dn < 0.5)).mean():.3f}")
    rh = np.array([T.rank_split(D, i, c, hold=True) for i, c in zip(te, tf10)])              # hold rule (11/12): the same hold as the clicked one counts
    rec.update({"list, hold rule": float((rh < np.inf).mean()), "list + wall, hold rule": float(((rh < np.inf) | (dn < 0.3)).mean())})
    P("by the hold rule: " + " ".join(f"@{k} {(rh < k).mean():.3f}" for k in (1, 3, 10)) + f"; with the wall options {rec['list + wall, hold rule']:.3f}")

    with multiprocessing.Pool(int(os.environ.get("NPROC", 6))) as pool:
        phys = {i: c for i, _, c in pool.map(E.row, [(i, CA[i]) for i in rows], chunksize=1)}
        kpos = {int(i): k for k, i in enumerate(te)}
        vet = pool.map(CWm.vet, [(D["ea"][i], D["ca"][i], [(l, p) for _, _, l, p in feet[kpos[i]]]) for i in rows], chunksize=1)
    order = {i: [g["rep"] for g in E.entries(CA[i], phys[i])] for i in rows}; CW = {i: v[0] for i, v in zip(rows, vet)}
    rep = lambda a, n: np.repeat(a[None], n, 0)
    def poses(i, mv, eb, cb): return predict(rep(A[i], len(mv)), rep(D["ea"][i], len(mv)), rep(D["ca"][i], len(mv)), np.array(eb), np.array(cb), np.array(mv))
    pose = {i: poses(i, [c[0] for c in CA[i]], [np.where(c[0][:, None], c[1], D["ea"][i]) for c in CA[i]], [np.where(c[0], c[2], D["ca"][i]) for c in CA[i]]) for i in rows}
    real = {i: poses(i, [D["mv"][i]], [D["eb"][i]], [D["cb"][i]])[0] for i in rows}
    PW = {i: poses(i, [m for m, _, _ in CW[i]], [e for _, e, _ in CW[i]], [b for _, _, b in CW[i]]) for i in rows if CW[i]}
    P(f"review stances: candidates {np.mean([len(CA[i]) for i in rows]):.1f} a stance, entries after the veto {np.mean([len(order[i]) for i in rows]):.1f}, "
      f"veto dropped {np.mean([not x['ok'] for i in rows for x in phys[i]]):.3f}; wall options {np.mean([len(CW[i]) for i in rows]):.1f}; "
      f"stances with the real move in the top 10 (split) {np.mean([T.rank_split(D, i, CA[i]) < np.inf for i in rows]):.2f}")
    R = pathlib.Path("route"); (R / "tf_misses").mkdir(parents=True, exist_ok=True)
    pickle.dump(CA, open(R / "tf_misses/cands.pkl", "wb")); pickle.dump(CW, open(R / "tf_misses/cands_wall.pkl", "wb")); pickle.dump(PW, open(R / "tf_misses/cands_wall_pose.pkl", "wb"))
    pickle.dump(dict(rows=rows, pose=pose, real=real, order=order), open(R / "cand_pose.pkl", "wb")); json.dump(rec, open(R / "recall.json", "w"))
    open("route_cands.txt", "w", encoding="utf-8").write("\n".join(out) + "\n")
