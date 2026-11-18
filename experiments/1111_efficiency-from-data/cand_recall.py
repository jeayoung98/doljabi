"""Candidate recall: how do we stop real moves from never entering the candidate list? (11/10)

The transformer list (tf_curve.tf_cands) holds the real move in its top 10 for 0.76 of test v2 rows (split scoring).
Stage 2 (coarse veto + efficiency order) only sees what is in the list, so the rest is lost for good. Two levers:
  1. a longer list: more hypotheses K and a higher cap (the K=20 net gives only ~8.5 candidates after snap + dedupe);
  2. enumeration: the hold points are known, so "one limb -> a known hold" is a finite set. List all of them, drop
     the ones the coarse veto rejects, and let the transformer only order them:
       score(limb, hold) = sum over hypotheses that move this limb to a hold of p_k * exp(-|target_k - hold|^2 / 2 SIG^2)
Lists compared (hit = tf_curve.rank_split, the 11/09 split rule; recall at N = real move within the first N):
  TF K=20 / K=40      transformer hypotheses in confidence order, snapped, deduped, no cap
  TF10 + enum score   the current top 10, then the enumerated moves by score
  enum score only     the enumerated moves by score (the transformer only orders)
  TF10 + enum near    the current top 10, then the enumerated moves shortest first (does the score matter?)
  enum all            every enumerated move, before and after the veto = the ceiling of lever 2
One net per K (seed 0, all train videos), so numbers move by about 0.01-0.02 between seeds.
Input (in run/): moves.npz / moves.csv and the split files of data/splits (knn.load).
Usage (from run/, R = <repo>, needs torch): PYTHONPATH=$R/src [NPROC=10] [HOLDS=touched|route] python $R/experiments/1111_efficiency-from-data/cand_recall.py
  -> cand_recall_<HOLDS>.txt
"""
import os, time, multiprocessing, numpy as np
import knn, coarse_check as C

NS, SIG = (1, 3, 5, 10, 15, 20, 30, 50), 0.3
HOLDS = os.environ.get("HOLDS", "touched")    # touched = points this attempt touched (optimistic: the real target is always one of them); route = the problem's clicked holds
D = knn.load()
if HOLDS == "route":                          # as tf_curve.py: only videos with clicked problem holds, all of them as hold points
    _k = np.array([r is not None for r in D["route"]])
    D = {k: (v[_k] if isinstance(v, np.ndarray) else [x for x, m in zip(v, _k) if m]) for k, v in D.items()}
    D["holds"] = D["route"]


def enum(i):
    """Every single-limb move to a known hold point of this attempt (not the spot the limb is on)."""
    ea, ca, out = D["ea"][i], D["ca"][i], []
    for l in range(4):
        for h in D["holds"][i]:
            if np.linalg.norm(h - ea[l]) < knn.HIT: continue
            t, ct = ea.copy(), ca.copy(); t[l], ct[l] = h, 0
            out.append((np.eye(4, dtype=bool)[l], t, ct))
    return out


GRID, WALL_R = 0.4, 2.6    # grid 0.4: any wall point is within 0.283 of a grid point (knn.WALL_TOL 0.3); 2.6 arm = 95% of real wall arrivals


def enum_wall(i):
    """Every single-limb move to the wall: grid points within WALL_R of where the limb is now (the wall has no fixed points)."""
    ea, ca, out, n = D["ea"][i], D["ca"][i], [], int(WALL_R / GRID)
    for l in range(4):
        for gx in range(-n, n + 1):
            for gy in range(-n, n + 1):
                d = np.array([gx, gy]) * GRID
                if not 0 < np.linalg.norm(d) <= WALL_R: continue
                t, ct = ea.copy(), ca.copy(); t[l], ct[l] = ea[l] + d, 1
                out.append((np.eye(4, dtype=bool)[l], t, ct))
    return out


def wall_hit(i, c):
    """A single-limb wall candidate matches a real wall arrival of that limb within WALL_TOL (split rule for multi-limb rows)."""
    l = int(c[0].argmax())
    return bool(c[0].sum() == 1 and c[2][l] == 1 and D["mv"][i][l] and D["cb"][i][l] == 1
                and np.linalg.norm(c[1][l] - D["eb"][i][l]) < knn.WALL_TOL)


def veto(i, cands):
    """coarse_check.check for single-limb candidates; the release stance depends only on the limb, so it is cached."""
    ea, ca, rel, keep = D["ea"][i], D["ca"][i], {}, []
    for mv, tgt, ct in cands:
        l = int(mv.argmax())
        if l not in rel:
            rest = {j: ea[j] for j in range(4) if j != l and ca[j] < 2}
            rel[l] = len(rest) < 2 or C.stance(rest, {j: ca[j] for j in rest})[0]
        ok = rel[l]
        if ok:
            kinds = {j: ct[j] for j in range(4) if ct[j] < 2}
            ok = C.stance({j: tgt[j] for j in kinds}, kinds)[0]
        keep.append(ok)
    return np.array(keep, bool)


def has_wall(i):
    return bool((D["mv"][i] & (D["cb"][i] == 1)).any())


def veto_row(i):
    """The wall grid (544 LP pairs a row, 97% pass) is only checked on rows with a real wall arrival: other rows cannot
    hit the wall rule, so their wall list is not needed for recall (60 rows took 7 min with all rows checked)."""
    return i, (veto(i, enum(i)), veto(i, enum_wall(i)) if has_wall(i) else None)


def main():
    import torch, tf_curve as T                       # not at the top: pool workers do not need torch
    t0 = time.time(); te = np.where(D["test"])[0][:int(os.environ.get("ROWS", 10 ** 6))]   # ROWS=24 STEPS=60: smoke test
    tr = np.where(np.isin(D["vid"], np.unique(D["vid"][D["train"]])))[0]
    for i in te[:3]:                                  # self-check: the cached veto equals coarse_check.check
        for (mv, tgt, ct), k in list(zip(enum(i), veto(i, enum(i)[:6]))) + list(zip(enum_wall(i)[::90], veto(i, enum_wall(i)[::90]))):
            assert C.check(D["ea"][i], D["ca"][i], tgt, ct, mv)[0] == k

    @torch.no_grad()
    def hyps(net):
        """Per test row: all K hypotheses as (p, moved, targets, contacts), most confident first."""
        mvl, off, ctl, conf = net(T.tensors(D, te))
        p = torch.softmax(conf, 1).cpu().numpy(); mvp, offn = (mvl > 0).cpu().numpy(), off.cpu().numpy()
        ctn, mvarg, out = ctl.argmax(-1).cpu().numpy(), mvl.argmax(-1).cpu().numpy(), {}
        for r, i in enumerate(te):
            out[i] = []
            for k in np.argsort(-p[r]):
                mv = mvp[r, k].copy()
                if not mv.any(): mv[mvarg[r, k]] = True
                out[i].append((p[r, k], mv, D["ea"][i] + offn[r, k], ctn[r, k]))
        return out

    def tf_list(i, hs, cap):
        c = [(mv, t, ct) for _, mv, t, ct in hs]
        return knn.back_last(knn.dedupe(knn.snap(c, D["holds"][i]) if len(D["holds"][i]) else c, cap), D["back"][i])

    H = {}
    for k in (20, 40):
        T.K = k; H[k] = hyps(T.train(D, tr, seed=0)); print(f"K={k} net trained, {time.time() - t0:.0f}s", flush=True)
    with multiprocessing.Pool(int(os.environ.get("NPROC", 10))) as pool:
        keep = dict(pool.map(veto_row, te, chunksize=4))
    print(f"veto done, {time.time() - t0:.0f}s", flush=True)

    def score(hs, c):
        l = int(c[0].argmax())
        return sum(p * np.exp(-((t[l] - c[1][l]) ** 2).sum() / (2 * SIG * SIG)) for p, mv, t, ct in hs if mv[l] and ct[l] == 0)

    L = {m: {} for m in ("TF K=20", "TF K=40", "TF10 + enum score", "enum score only", "TF10 + enum near", "enum all, no veto", "enum all, veto")}
    for i in te:
        E = enum(i); ok = [c for c, k in zip(E, keep[i][0]) if k]; hs = H[20][i]; top = tf_list(i, hs, 10)
        by_score = sorted(ok, key=lambda c: -score(hs, c))
        by_near = sorted(ok, key=lambda c: np.linalg.norm(c[1][c[0]] - D["ea"][i][c[0]]))
        L["TF K=20"][i] = tf_list(i, hs, 999); L["TF K=40"][i] = tf_list(i, H[40][i], 999)
        L["TF10 + enum score"][i] = knn.dedupe(top + by_score, 999); L["enum score only"][i] = knn.dedupe(by_score, 999)
        L["TF10 + enum near"][i] = knn.dedupe(top + by_near, 999)
        L["enum all, no veto"][i] = E; L["enum all, veto"][i] = ok
    kinds = np.array([T.kind(D, i) for i in te])
    out = [f"test v2 {len(te)} rows, {len(np.unique(D['vid'][tr]))} train videos, {HOLDS} holds, split scoring, 1 net per K (seed 0)",
           f"hold points per row: median {np.median([len(D['holds'][i]) for i in te]):.0f}", ""]
    for lab, s in [("ALL ROWS", kinds != "")] + [(k, kinds == k) for k in ("single -> hold", "multi-limb", "single -> wall", "single -> air")]:
        out.append(f"{lab} ({s.sum()} rows): list length (median), then recall within the first N")
        for m, lists in L.items():
            r = np.array([T.rank_split(D, i, lists[i]) for i in te[s]])
            out.append(f"  {m:18s} len {np.median([len(lists[i]) for i in te[s]]):4.0f}  "
                       + "  ".join(f"@{n} {(r < n).mean():.3f}" for n in NS) + f"  all {np.isfinite(r).mean():.3f}")
        out.append("")

    # wall arrivals: grid enumeration vs the transformer predicting them
    trw = [(l, D["eb"][j][l]) for j in tr for l in range(4) if D["mv"][j][l] and D["cb"][j][l] == 1]
    prior = {l: np.array([p for m, p in trw if m == l] + [p * [-1, 1] for m, p in trw if m == knn.SWAP[l]]) for l in range(4)}   # + mirrored

    def wscore(hs, c):                                  # transformer: hypotheses sending this limb to the wall near this point
        l = int(c[0].argmax())
        return sum(p * np.exp(-((t[l] - c[1][l]) ** 2).sum() / (2 * SIG * SIG)) for p, mv, t, ct in hs if mv[l] and ct[l] == 1)

    def wprior(c):                                      # where on the body frame (COM of A) people put this limb on the wall
        l = int(c[0].argmax())
        return np.exp(-((prior[l] - c[1][l]) ** 2).sum(1) / (2 * SIG * SIG)).sum()

    W = {m: {} for m in ("TF top 10 (predict)", "grid, no veto", "grid veto, near first", "grid veto, TF score", "grid veto, body prior", "grid veto, TF + prior")}
    for i in te:
        G = enum_wall(i) if has_wall(i) else []; ok = [c for c, k in zip(G, keep[i][1]) if k] if G else []; hs = H[20][i]
        near = lambda c: np.linalg.norm(c[1][c[0]] - D["ea"][i][c[0]])
        pr = {id(c): wprior(c) for c in ok}; ts = {id(c): wscore(hs, c) for c in ok}; mp = max(pr.values(), default=1) or 1
        W["TF top 10 (predict)"][i] = [c for c in L["TF K=20"][i][:10] if c[0].sum() == 1 and c[2][int(c[0].argmax())] == 1]
        W["grid, no veto"][i] = G; W["grid veto, near first"][i] = sorted(ok, key=near)
        W["grid veto, TF score"][i] = sorted(ok, key=lambda c: (-round(ts[id(c)], 4), near(c)))
        W["grid veto, body prior"][i] = sorted(ok, key=lambda c: -pr[id(c)])
        W["grid veto, TF + prior"][i] = sorted(ok, key=lambda c: -(ts[id(c)] + 0.2 * pr[id(c)] / mp))
    wrow = np.array([has_wall(i) for i in te])
    wrank = lambda lists, i: next((n for n, c in enumerate(lists[i]) if wall_hit(i, c)), np.inf)
    out.append(f"WALL: grid {GRID} arm within {WALL_R} arm of the limb, hit = that limb on the wall within {knn.WALL_TOL} arm; train wall arrivals {len(trw)}")
    for lab, s in (("rows with a wall arrival", wrow), ("single -> wall", kinds == "single -> wall")):
        out.append(f"{lab} ({s.sum()} rows): wall candidates per row (median), then recall within the first N wall candidates")
        for m, lists in W.items():
            r = np.array([wrank(lists, i) for i in te[s]])
            out.append(f"  {m:22s} len {np.median([len(lists[i]) for i in te[s]]):4.0f}  "
                       + "  ".join(f"@{n} {(r < n).mean():.3f}" for n in (1, 3, 5, 10, 20, 50)) + f"  all {np.isfinite(r).mean():.3f}")
        out.append("")

    # predict vs enumerate over all rows: the real move is in the hold list (first nh) or in the wall list (first nw)
    best = "grid veto, TF score"     # 11/10 run used "TF + prior" here; it turned out worse below 20 candidates (not rerun)
    rh = {m: np.array([T.rank_split(D, i, L[m][i]) for i in te]) for m in ("TF K=20", "enum score only")}
    rw = {m: np.array([wrank(W[m], i) for i in te]) for m in ("TF top 10 (predict)", best)}
    out.append(f"ALL ROWS ({len(te)}): predict vs enumerate, real move found (hold list by split rule, or wall list by the wall rule)")
    out.append(f"  predict   transformer top 10 (hold + wall candidates as it gives them): {((rh['TF K=20'] < 10) | (rw['TF top 10 (predict)'] < 10)).mean():.3f}")
    for nh, nw in ((10, 0), (10, 3), (10, 5), (20, 5), (20, 10), (30, 10)):
        out.append(f"  enumerate holds by score first {nh:2d} + wall ({best}) first {nw:2d} = {nh + nw:2d} shown: "
                   f"{((rh['enum score only'] < nh) | (rw[best] < nw)).mean():.3f}")
    out.append("")
    out.append(f"{time.time() - t0:.0f}s total")
    open(f"cand_recall_{HOLDS}.txt", "w", encoding="utf-8").write("\n".join(out) + "\n"); print("\n".join(out))


if __name__ == "__main__":
    main()
