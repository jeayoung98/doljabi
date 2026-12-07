"""More efficiency numbers per hold candidate, for the learned order (rank_learn.py) (11/10).

rank_learn.py with hand load / progress / length only: people's choice is explained by the transformer score, the
physics numbers add nothing. The user asked for richer numbers: body (COM) movement, balance room, how easily the
climb continues. Per candidate that passes the veto (run/enum/rank_feats.pkl), all in arm units:
  release load, arrival load   hand load of the two stances separately (coarse_check under the EFFORT limits)
  body shift to release        smallest COM movement (|dx| + |dz|) from where the body is now that lets the limb come
  body shift to arrive         off / holds the arrival stance, at a near-minimal hand load (within TOL)
  COM room                     width of the COM's sideways range in the arrival stance at that load (room for error)
  extension, extension^2       feet below hands in the arrival stance (stretched out / scrunched up)
  crossed limbs                hands or feet crossed in the arrival stance
  target from body (x foot)    how far the target is from the COM now
  holds above next             hold points above the higher hand within 2.2 arm of the hands (cap 6)
  next move: confidence, expected progress   the transformer run on the arrival stance: how sure it is about the move
                               after, and how far toward the top that move goes (its hypotheses weighted by confidence)
The stance LP is coarse_check.stance itself: its linprog calls are recorded and other objectives solved on the same
constraints (x = [hip x, hip z, trunk, t, forces.., s], COM = hip + t * u), so the model is not copied here.
Input (in run/): what knn.load reads, enum/rank_feats.pkl (rank_learn.py feats).
Usage (from run/, R = <repo>, needs torch; about 18 min on 10 cores): PYTHONPATH=$R/src python $R/experiments/1111_efficiency-from-data/eff_feats.py
  -> enum/eff_feats.pkl
"""
import os, time, pickle, multiprocessing, numpy as np
from scipy.optimize import linprog as _linprog
import coarse_check as C, eff_rank as E

D, TOL, FE = E.D, 0.05, "enum/rank_feats.pkl"
NAMES = ["release load", "arrival load", "body shift to release", "body shift to arrive", "COM room", "extension", "extension^2",
         "crossed limbs", "target from body", "target from body x foot", "holds above next", "next: model confidence", "next: expected progress"]


class Rec:
    """Stands in for coarse_check.linprog: keeps every stance LP that solved (reach_only's 3-variable LPs are skipped)."""
    def __init__(s): s.lps = []

    def __call__(s, c, **kw):
        r = _linprog(c, **kw)
        if len(c) > 3 and r.status == 0: s.lps.append((kw, float(r.x[-1])))
        return r


def body(pts, kinds):
    """(hand load s, smallest COM shift from the origin = the COM now, COM x-range width), the last two at load <= s + TOL."""
    rec = Rec(); C.linprog = rec
    try: s = C.stance(pts, kinds)[2]
    finally: C.linprog = _linprog
    if not np.isfinite(s): return np.inf, np.nan, np.nan
    shift, lo, hi = np.inf, np.inf, -np.inf
    for kw, sp in rec.lps:
        if sp > s + TOL: continue
        A, b, Aeq, beq, n = kw["A_ub"], kw["b_ub"], kw["A_eq"], kw["b_eq"], kw["A_ub"].shape[1]
        ux = Aeq[4][3]; uz = np.sqrt(max(0.0, 1 - ux * ux))             # moment row holds (hip x, 1), (t, u_x); cos(lean) >= 0
        bounds = list(kw["bounds"]); bounds[-1] = (0, s + TOL)
        cx = np.zeros(n); cx[0], cx[3] = 1, ux; cz = np.zeros(n); cz[1], cz[3] = 1, uz
        for sign in (1, -1):
            r = _linprog(sign * cx, A_ub=A, b_ub=b, A_eq=Aeq, b_eq=beq, bounds=bounds, method="highs")
            if r.status == 0: lo, hi = min(lo, cx @ r.x), max(hi, cx @ r.x)
        pad = lambda M: np.hstack([M, np.zeros((len(M), 2))])           # + dx, dz >= |COM|
        ex = np.zeros((4, n + 2)); ex[0, :n], ex[1, :n], ex[2, :n], ex[3, :n] = cx, -cx, cz, -cz; ex[:2, n] = -1; ex[2:, n + 1] = -1
        r = _linprog(np.r_[np.zeros(n), 1, 1], A_ub=np.vstack([pad(A), ex]), b_ub=np.r_[b, np.zeros(4)], A_eq=pad(Aeq), b_eq=beq,
                     bounds=bounds + [(0, None)] * 2, method="highs")
        if r.status == 0: shift = min(shift, r.fun)
    return s, shift, hi - lo


def row(args):
    """(row, candidates, veto ok flags) -> (row, (n, 11) physics + geometry numbers; nan rows for vetoed candidates)."""
    i, cands, oks = args; ea, ca, H = D["ea"][i], D["ca"][i], D["holds"][i]; out = np.full((len(cands), 11), np.nan); rel = {}
    old = {k: getattr(C, k) for k in C.EFFORT}
    for k, v in C.EFFORT.items(): setattr(C, k, v)
    try:
        for n, ((mv, tgt, ct), ok) in enumerate(zip(cands, oks)):
            if not ok: continue
            l = int(mv.argmax())
            if l not in rel:
                rest = {j: ea[j] for j in range(4) if j != l and ca[j] < 2}
                rel[l] = body(rest, {j: ca[j] for j in rest}) if len(rest) >= 2 else (0.0, 0.0, 0.0)   # < 2 left: dynamic, not judged
            kinds = {j: ct[j] for j in range(4) if ct[j] < 2}; arr = body({j: tgt[j] for j in kinds}, kinds)
            ext = tgt[2:, 1].mean() - tgt[:2, 1].mean()                                                 # y down: feet below hands
            cross = float(tgt[0, 0] > tgt[1, 0] or tgt[2, 0] > tgt[3, 0])
            hand = tgt[:2]; top = hand[:, 1].min()
            up = min(6, int(((H[:, 1] < top - 0.1) & (np.linalg.norm(H - hand.mean(0), axis=1) < 2.2)).sum())) if len(H) else 0
            td = float(np.linalg.norm(tgt[l]))
            out[n] = [rel[l][0], arr[0], rel[l][1], arr[1], arr[2], ext, ext * ext, cross, td, td * (l >= 2), up]
    finally:
        for k, v in old.items(): setattr(C, k, v)
    return i, out


def lookahead(Cn, jobs):
    """{row: (n, 2)}: the transformer on each candidate's arrival stance -> (top confidence, expected progress of the move after)."""
    import torch, tf_curve as T, wall_recall as W
    out = {}
    for tr, q in jobs:
        net = T.train(W.D, tr, seed=0); rows = [(int(i), k) for i in q for k in range(len(Cn[int(i)]))]
        D2 = dict(ea=np.array([Cn[i][k][1] for i, k in rows]), ca=np.array([Cn[i][k][2] for i, k in rows]), holds=[D["holds"][i] for i, _ in rows])
        D2.update(eb=D2["ea"], cb=D2["ca"], mv=np.zeros((len(rows), 4), bool))
        with torch.no_grad(): mvl, off, ctl, conf = net(T.tensors(D2, np.arange(len(rows))))
        P = torch.softmax(conf, 1).cpu().numpy(); MV = (mvl > 0).cpu().numpy(); TG = D2["ea"][:, None] + off.cpu().numpy()
        for r, (i, k) in enumerate(rows):
            t = E.top_of(i); gain = np.zeros(P.shape[1])
            if t is not None:
                g = np.linalg.norm(D2["ea"][r] - t, axis=1)[None] - np.linalg.norm(TG[r] - t, axis=2)       # (K, 4) closer to the top
                gain = np.where(MV[r], g, -np.inf).max(1); gain[~np.isfinite(gain)] = 0
            out.setdefault(i, np.zeros((len(Cn[i]), 2)))[k] = [P[r].max(), float(P[r] @ gain)]
    return out


if __name__ == "__main__":
    # self-check: two hands on holds side by side with feet below. The COM can sit where it is (shift ~ 0) with room
    # sideways; after sliding the whole stance 1 arm to the right the body has to follow (shift > 0.3).
    p = {0: np.array([-0.3, -1.2]), 1: np.array([0.3, -1.2]), 2: np.array([-0.3, 1.5]), 3: np.array([0.3, 1.5])}; k = {j: 0 for j in p}
    s0, sh0, w0 = body(p, k); s1, sh1, w1 = body({j: v + [1.0, 0] for j, v in p.items()}, k)
    assert s0 < 1 and sh0 < 0.05 < w0 and sh1 > 0.3, (s0, sh0, w0, sh1)
    import rank_learn as R
    t0 = time.time(); Pk = pickle.load(open(FE, "rb")); Cn, res = Pk["C"], Pk["res"]
    with multiprocessing.Pool(int(os.environ.get("NPROC", 10))) as pool:
        phys = dict(pool.map(row, [(i, Cn[i], [x["ok"] for x in res[i][1]]) for i in Cn], chunksize=4))
    print(f"physics + geometry done, {time.time() - t0:.0f}s", flush=True)
    la = lookahead(Cn, R.jobs())
    pickle.dump({i: np.hstack([phys[i], la[i]]) for i in Cn}, open("enum/eff_feats.pkl", "wb"))
    print(f"lookahead done, {len(Cn)} rows, {time.time() - t0:.0f}s", flush=True)
