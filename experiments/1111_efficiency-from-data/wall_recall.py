"""Wall arrivals in the candidate list: one position score for holds and wall (11/10).

cand_recall.py found: a wall grid ordered by the transformer's wall-typed hypotheses holds the real wall arrival in its
first 10 for only 0.31 of wall rows, and the coarse veto cannot filter wall points. Two things were wrong there:
  - neighbouring grid points (0.4 arm apart, hit radius 0.3) all scored alike, so the first 10 were one blob;
  - only hypotheses the net typed as 'wall' counted. But knn.snap drops 40% of the net's foot targets because no known
    hold is near them: the net wants a foot there and there is no hold = exactly where a person would smear.
Idea tested here: the net says WHERE a limb wants to go, the geometry says WHAT is there.
  score(limb, point) = sum over hypotheses moving that limb of p_k * exp(-|target_k - point|^2 / 2 SIG^2)   (any contact type)
  candidates = known hold points (contact hold) + wall grid points with no hold within NEAR_HOLD (contact wall),
  one list by that score; greedy suppression of same-limb neighbours (holds knn.HIT, wall NMS).
Hit: hold candidate = tf_curve.rank_split rule for a single-limb candidate; wall candidate = that limb arrives on the
wall within knn.WALL_TOL. No coarse veto here (it costs about 1 point on holds and removes 7% of wall points).
Input (in run/): moves.npz / moves.csv and the split files of data/splits (knn.load).
Usage (from run/, R = <repo>, needs torch): PYTHONPATH=$R/src [HOLDS=touched|route] python $R/experiments/1111_efficiency-from-data/wall_recall.py
  -> wall_recall_<HOLDS>.txt
"""
import time, numpy as np, torch
import knn, tf_curve as T
import cand_recall as R

D, SIG, NMS, NEAR_HOLD, CAP = R.D, 0.3, 0.5, 0.3, 60
n = int(R.WALL_R / R.GRID)
OFF = np.array([(x, y) for x in range(-n, n + 1) for y in range(-n, n + 1) if 0 < np.hypot(x, y) * R.GRID <= R.WALL_R]) * R.GRID


def nms(recs):
    """recs (score, kind, limb, point) -> best first, dropping same-limb same-kind neighbours; at most CAP."""
    out = []
    for s, k, l, p in sorted(recs, key=lambda r: -r[0]):
        rad = knn.HIT if k == "h" else NMS
        if any(k == k2 and l == l2 and np.linalg.norm(p - p2) < rad for _, k2, l2, p2 in out): continue
        out.append((s, k, l, p))
        if len(out) == CAP: break
    return out


def hit(i, rec):
    _, k, l, p = rec; d = np.linalg.norm(p - D["eb"][i][l])
    return bool(D["mv"][i][l] and (d < knn.HIT if k == "h" else (D["cb"][i][l] == 1 and d < knn.WALL_TOL)))


def lists(net, te):
    """Per list name and test row: suppressed (score, kind, limb, point) records, best first; and the net's own top 10."""
    with torch.no_grad(): mvl, off, ctl, conf = net(T.tensors(D, te))
    P = torch.softmax(conf, 1).cpu().numpy(); MV = (mvl > 0).cpu().numpy(); CT = ctl.argmax(-1).cpu().numpy()
    for r, k in zip(*np.where(~MV.any(-1))): MV[r, k, mvl[r, k].argmax().item()] = True      # as tf_cands: no limb -> the likeliest
    TG = D["ea"][te][:, None] + off.cpu().numpy()                                           # (rows, K, 4, 2)
    tf10 = T.tf_cands(net, D, te)

    def dens(r, l, X, w):
        return (w[:, None] * np.exp(-((TG[r][:, l][:, None] - X[None]) ** 2).sum(-1) / (2 * SIG * SIG))).sum(0)

    names = ("holds, hold-typed score", "holds, any-contact score", "unified typed (net decides hold/wall)", "unified any-contact",
             "unified any-contact, wall x0.5", "wall only, wall-typed", "wall only, any-contact", "wall only, any-contact, feet")
    L = {m: [] for m in names}
    for r, i in enumerate(te):
        H, ea = D["holds"][i], D["ea"][i]; rec = {m: [] for m in names}
        for l in range(4):
            w = P[r] * MV[r][:, l]; wh, ww = w * (CT[r][:, l] == 0), w * (CT[r][:, l] == 1)
            X = H[np.linalg.norm(H - ea[l], axis=1) >= knn.HIT] if len(H) else np.zeros((0, 2))
            G = ea[l] + OFF
            if len(H): G = G[np.linalg.norm(G[:, None] - H[None], axis=2).min(1) >= NEAR_HOLD]   # a hold is there: not a wall spot
            hh, ha, gw, ga = dens(r, l, X, wh), dens(r, l, X, w), dens(r, l, G, ww), dens(r, l, G, w)
            rec["holds, hold-typed score"] += [(s, "h", l, p) for s, p in zip(hh, X)]
            rec["holds, any-contact score"] += [(s, "h", l, p) for s, p in zip(ha, X)]
            rec["unified typed (net decides hold/wall)"] += [(s, "h", l, p) for s, p in zip(hh, X)] + [(s, "w", l, p) for s, p in zip(gw, G)]
            rec["unified any-contact"] += [(s, "h", l, p) for s, p in zip(ha, X)] + [(s, "w", l, p) for s, p in zip(ga, G)]
            rec["unified any-contact, wall x0.5"] += [(s, "h", l, p) for s, p in zip(ha, X)] + [(0.5 * s, "w", l, p) for s, p in zip(ga, G)]
            rec["wall only, wall-typed"] += [(s, "w", l, p) for s, p in zip(gw, G)]
            rec["wall only, any-contact"] += [(s, "w", l, p) for s, p in zip(ga, G)]
            if l >= 2: rec["wall only, any-contact, feet"] += [(s, "w", l, p) for s, p in zip(ga, G)]
        for m in names: L[m].append(nms(rec[m]))
    return L, tf10


def main():
    t0 = time.time(); te = np.where(D["test"])[0]; tr = np.where(np.isin(D["vid"], np.unique(D["vid"][D["train"]])))[0]
    L, tf10 = lists(T.train(D, tr, seed=0), te); names = tuple(L)
    rank = lambda lst, i, only=None: next((k for k, c in enumerate(lst) if (only is None or c[1] == only) and hit(i, c)), np.inf)
    NS = (3, 5, 10, 15, 20, 30)
    fmt = lambda r: "  ".join(f"@{k} {(r < k).mean():.3f}" for k in NS) + f"  all({CAP}) {np.isfinite(r).mean():.3f}"
    wrow = np.array([R.has_wall(i) for i in te]); single = np.array([T.kind(D, i) == "single -> wall" for i in te])
    out = [f"test v2 {len(te)} rows, {R.HOLDS} holds, K={T.K} net seed 0, wall grid {R.GRID} within {R.WALL_R} arm, wall points nearer than "
           f"{NEAR_HOLD} to a hold dropped, same-limb wall neighbours within {NMS} suppressed, no veto", ""]
    r0 = np.array([T.rank_split(D, i, c) for i, c in zip(te, tf10)])
    out.append(f"ALL ROWS ({len(te)}): real move within the first N of one list")
    out.append(f"  {'predict: transformer top 10':40s} {fmt(r0)}")
    for m in names[:5]:
        r = np.array([rank(L[m][k], i) for k, i in enumerate(te)])
        nw = np.mean([sum(c[1] == "w" for c in L[m][k][:10]) for k in range(len(te))])
        out.append(f"  {m:40s} {fmt(r)}   wall candidates in the first 10: {nw:.1f}")
    for lab, s in ((f"rows with a wall arrival ({wrow.sum()})", wrow), (f"single -> wall ({single.sum()})", single)):
        out += ["", f"{lab}: the real WALL arrival within the first N of the list (hold candidates count as places, never as hits)"]
        for m in names[2:]:
            r = np.array([rank(L[m][k], i, "w") for k, i in enumerate(te) if s[k]])
            out.append(f"  {m:40s} {fmt(r)}")
    out += ["", "ALL ROWS: two lists side by side = holds (hold-typed score) first nh + wall for feet (any-contact score) first nw"]
    rh = np.array([rank(L["holds, hold-typed score"][k], i) for k, i in enumerate(te)])
    rw = np.array([rank(L["wall only, any-contact, feet"][k], i) for k, i in enumerate(te)])
    for nh, nw in ((10, 0), (10, 3), (10, 5), (15, 5), (20, 0), (20, 5), (20, 10)):
        out.append(f"  holds {nh:2d} + wall {nw:2d} = {nh + nw:2d} candidates: {((rh < nh) | (rw < nw)).mean():.3f}")
    out.append(f"\n{time.time() - t0:.0f}s total")
    open(f"wall_recall_{R.HOLDS}.txt", "w", encoding="utf-8").write("\n".join(out) + "\n"); print("\n".join(out))


if __name__ == "__main__":
    # self-check: suppression keeps the best of two same-limb wall neighbours and both kinds at one spot
    a = nms([(1.0, "w", 2, np.zeros(2)), (0.9, "w", 2, np.array([0.3, 0])), (0.8, "h", 2, np.zeros(2)), (0.7, "w", 3, np.zeros(2))])
    assert [x[0] for x in a] == [1.0, 0.8, 0.7]
    main()
