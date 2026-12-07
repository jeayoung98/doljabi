"""Efficiency ranking of the candidate list (11/10). Stage 2 of the pipeline on the 2D data:
transformer top 10 (run/tf_misses/cands.pkl, test v2) -> coarse veto (coarse_check.check) -> efficiency order.

Efficient = the least hand load for the distance gained toward the top (not the least hand load: that picks short
moves; a move that goes twice as far for 1.5x the load is the better one).
  progress = how much closer (arm) a moving limb gets to the top (largest over the limbs that land on a contact);
             top = the highest hold point the climber touched in this attempt (D["holds"]).
  effort   = coarse_check.effort (hand load in body weights under realistic limits; inf = no static balance).
  cost     = (BASE + effort) / progress = load per arm gained. BASE is a fixed cost per move, so a move with
             near-zero load does not win the division whatever its length.
  order    = candidates with progress >= P_MIN first, by cost, ties by the transformer's order; then the rest in
             the transformer's order. Vetoed candidates are dropped.
A limb sent to the air = part of the move it goes with, not a move of its own (11/10). The labels only record
  'in the air' (contact A), not flagging: 62% of the feet sent to the air land on a contact in the very next move
  (a foot caught mid-step), 22% stay in the air while another limb moves (flag-like or dangling). Below, 'flag'
  is shorthand for an attached air limb; entry_flags() says which of them are flags by knn.flag_feet. Candidates are grouped
  into entries by the limbs that land on a contact (same limbs, targets within knn.HIT); a limb the candidate sends
  to the air is a flag attached to that entry. A candidate that only sends a limb to the air is attached, as a flag
  option, to every entry that moves a hand and leaves that limb alone (alone it would have progress 0 and always
  rank last). An entry's numbers are those of its cheapest member. The physics cannot tell a useful flag from a
  useless one (coarse_check docstring), so whether to flag comes from the transformer, i.e. from what people did.
Compared with the move the person made: is our first pick easier / similar / harder (TOL_E), does it go at least as
far (TOL_P), is its cost per arm lower / similar / higher (0.9x-1.1x); and where the real move lands in each order
(split scoring, tf_curve.rank_split). The cost column is the sorting key itself, so read "goes at least as far" and
the progress median for the effect.
Usage (from run/, R = <repo>): python $R/src/eff_rank.py [N rows | reuse]
  reuse = re-rank the saved run/eff_rank.pkl without running the physics again (seconds)
  -> run/eff_rank.txt, run/eff_rank.pkl (per row: real, candidates with veto / progress / effort, the order)
CPU: pinned to cores 16-21 (6 workers) to keep the laptop under 80%; AFFINITY=0 turns the pin off.
"""
import sys, os, pickle, multiprocessing, numpy as np, knn, coarse_check as C

D = knn.load()
P_MIN, TOL_E, TOL_P, BASE = 0.1, 0.02, 0.1, 0.05


def top_of(i):
    h = D["holds"][i]; return h[h[:, 1].argmin()] if len(h) else None


def progress(i, mv, tgt, ct):
    t = top_of(i); ls = [l for l in np.where(mv)[0] if ct[l] < 2]
    if t is None or not ls: return 0.0
    return float(max(np.linalg.norm(D["ea"][i][l] - t) - np.linalg.norm(tgt[l] - t) for l in ls))


def row(args):
    i, cands = args; ea, ca = D["ea"][i], D["ca"][i]
    real = dict(progress=progress(i, D["mv"][i], D["eb"][i], D["cb"][i]),
                effort=C.effort(ea, ca, D["eb"][i], D["cb"][i], D["mv"][i]))
    out = []
    for mv, tgt, ct in cands:
        eb = np.where(mv[:, None], tgt, ea); cb = np.where(mv, ct, ca)
        ok = C.check(ea, ca, eb, cb, mv)[0]
        out.append(dict(ok=ok, progress=progress(i, mv, tgt, ct), effort=C.effort(ea, ca, eb, cb, mv) if ok else np.inf))
    return i, real, out


def cost(x):
    """Load per arm gained toward the top; inf when the move does not go toward the top."""
    return (BASE + x["effort"]) / x["progress"] if x["progress"] >= P_MIN else np.inf


def entries(cands, c, by_cost=True, attach="top"):
    """The recommendation list: one entry per contact move, flags attached (module docstring).
    Entry = dict(rep = index of the member whose numbers stand for it, members = candidate indices that count as this
    entry for scoring, flags = [(limb, point)]). by_cost False = the transformer's order (first member first).
    Default "top" (11/10): on test v2 the first entry then carries a foot-off 5% of the time when the person kept
    both feet on (16-18% with the other settings) and catches 27% of the person's foot-offs (33%).
    attach = which hand-move entries an air-only candidate is attached to: "all", "first" (the transformer's first
    such entry) or "none" (it stays an entry of its own). "top" = like "none", and an entry only carries the air limbs
    of its first member (the transformer's preferred version of that contact move), not those of later members."""
    G, solo = [], []
    for k, (mv, tgt, ct) in enumerate(cands):
        if not c[k]["ok"]: continue
        land = mv & (ct < 2)
        if not land.any(): solo.append(k); continue
        g = next((g for g in G if (g["land"] == land).all() and (np.linalg.norm(tgt[land] - g["tgt"][land], axis=1) < knn.HIT).all()), None)
        new = g is None
        if new: g = dict(land=land, tgt=tgt, members=[], flags=[]); G.append(g)
        g["members"].append(k)
        if new or attach != "top": g["flags"] += [(int(l), tgt[l]) for l in np.where(mv & (ct == 2))[0]]
    for g in G: g["rep"] = min(g["members"], key=lambda k: (cost(c[k]), k)) if by_cost else g["members"][0]
    for k in solo:
        mv, tgt, ct = cands[k]; fl = [(int(l), tgt[l]) for l in np.where(mv)[0]]
        host = [g for g in G if g["land"][:2].any() and not (g["land"] & mv).any()] if attach in ("all", "first") else []
        if attach == "first": host = host[:1]
        for g in host: g["members"].append(k); g["flags"] += fl
        if not host: G.append(dict(land=np.zeros(4, bool), tgt=tgt, members=[k], flags=fl, rep=k))
    for g in G: g["flags"] = list({l: (l, p) for l, p in reversed(g["flags"])}.values())[::-1]     # one flag per limb, first kept
    if not by_cost: return G
    go = sorted([g for g in G if c[g["rep"]]["progress"] >= P_MIN], key=lambda g: (cost(c[g["rep"]]), g["members"][0]))
    return go + [g for g in G if c[g["rep"]]["progress"] < P_MIN]


def entry_flags(i, cands, g):
    """Feet flagged (knn.flag_feet) by entry g: its representative's landing limbs plus the attached air limbs."""
    mv, _, ct = (x.copy() for x in cands[g["rep"]]); mv &= ct < 2
    for l, _ in g["flags"]: mv[l] = True; ct[l] = 2
    return knn.flag_feet(mv, D["ca"][i], ct)


def versus(x, real):
    """(easier / similar / harder than the real move, goes at least as far)"""
    e, r = x["effort"], real["effort"]
    d = 0.0 if (np.isinf(e) and np.isinf(r)) else e - r
    return ("easier" if d <= -TOL_E else "harder" if d >= TOL_E else "similar"), x["progress"] >= real["progress"] - TOL_P


if __name__ == "__main__":
    if os.environ.get("AFFINITY") != "0" and os.name == "nt":            # children inherit the mask
        import ctypes
        k32 = ctypes.WinDLL("kernel32"); k32.GetCurrentProcess.restype = ctypes.c_void_p
        k32.SetProcessAffinityMask.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
        k32.SetProcessAffinityMask(k32.GetCurrentProcess(), (1 << 22) - (1 << 16))
    import tf_curve as T
    CA = pickle.load(open("tf_misses/cands.pkl", "rb"))
    te = [i for i in np.where(D["test"])[0] if (D["ca"][i] < 3).all() and (D["cb"][i] < 3).all()]
    if sys.argv[1:] == ["reuse"]:
        P = pickle.load(open("eff_rank.pkl", "rb")); te, res = P["rows"], P["res"]
    else:
        if len(sys.argv) > 1: te = te[:: max(1, len(te) // int(sys.argv[1]))]
        with multiprocessing.Pool(int(os.environ.get("NPROC", 6))) as pool: res = pool.map(row, [(i, CA[i]) for i in te], chunksize=2)
        pickle.dump(dict(rows=te, res=res), open("eff_rank.pkl", "wb"))
    re_, rp = np.array([r["effort"] for _, r, _ in res]), np.array([r["progress"] for _, r, _ in res])
    f = np.isfinite(re_)
    out = [f"{len(te)} test v2 rows, transformer top 10, veto dropped {np.mean([not x['ok'] for _, _, c in res for x in c]):.3f} of candidates",
           f"real move: effort finite {f.mean():.2f}, median {np.median(re_[f]):.2f} (p25 {np.percentile(re_[f], 25):.2f}, p75 {np.percentile(re_[f], 75):.2f}); "
           f"progress >= {P_MIN}: {np.mean(rp >= P_MIN):.2f}, median {np.median(rp):.2f} arm"]
    hit = lambda i, g: any(T.rank_split(D, i, [CA[i][k]]) == 0 for k in g["members"])
    orders = {"transformer order": [entries(CA[i], c, False) for i, (_, _, c) in zip(te, res)],
              "efficiency order": [entries(CA[i], c) for i, (_, _, c) in zip(te, res)]}
    n_ent = np.mean([len(o) for o in orders["efficiency order"]]); fl = np.mean([bool(g["flags"]) for o in orders["efficiency order"] for g in o])
    out.append(f"entries per row {n_ent:.1f} (candidates grouped by contact move); entries with a flag attached {fl:.2f}")
    for name, O in orders.items():
        first = [(c[o[0]["rep"]], r) for (_, r, c), o in zip(res, O) if o]
        v = [versus(x, r) for x, r in first]
        e = np.array([x["effort"] for x, _ in first]); p = np.array([x["progress"] for x, _ in first])
        rk = np.array([next((n for n, g in enumerate(o) if hit(i, g)), np.inf) for i, o in zip(te, O)])
        out.append(f"{name}: first pick vs real: easier {np.mean([a == 'easier' for a, _ in v]):.2f}, similar {np.mean([a == 'similar' for a, _ in v]):.2f}, "
                   f"harder {np.mean([a == 'harder' for a, _ in v]):.2f}; goes at least as far {np.mean([b for _, b in v]):.2f}; "
                   f"both (not harder and as far) {np.mean([a != 'harder' and b for a, b in v]):.2f}")
        q = np.array([cost(x) / cost(r) for x, r in first if np.isfinite(cost(r)) and np.isfinite(cost(x))])
        out.append(f"    cost per arm vs real ({len(q)} rows with both): lower {np.mean(q < 0.9):.2f}, similar {np.mean((q >= 0.9) & (q <= 1.1)):.2f}, higher {np.mean(q > 1.1):.2f}")
        out.append(f"    first pick effort median {np.median(e[np.isfinite(e)]):.2f} (finite {np.isfinite(e).mean():.2f}), progress median {np.median(p):.2f} arm; "
                   f"real move in the list (split) @1 {np.mean(rk < 1):.3f} @3 {np.mean(rk < 3):.3f} @5 {np.mean(rk < 5):.3f} @10 {np.mean(rk < 10):.3f}")
        out.append(f"    first pick has a flag attached {np.mean([bool(o[0]['flags']) for o in O if o]):.2f}")
    better = [any(x["ok"] and x["progress"] >= r["progress"] - TOL_P and x["effort"] <= r["effort"] - TOL_E for x in c) for _, r, c in res]
    out.append(f"rows where the top 10 holds a move that goes at least as far as the real one with less effort: {np.mean(better):.2f}")
    # check: a move twice as far for 1.5x the load ranks first; a move that does not go toward the top ranks last
    # and a hand move, the same hand move with a flag, and a flag alone make one entry with the flag attached
    z, m = np.zeros((4, 2)), lambda *l: np.isin(np.arange(4), l)
    t1, t2 = z.copy(), z.copy(); t1[1] = (1, -1); t2[1] = (2, -2); tf = t1.copy(); tf[2] = (-1, 1)
    cd = [(m(1), t1, np.zeros(4, int)), (m(1), t2, np.zeros(4, int)), (m(1, 2), tf, np.array([0, 0, 2, 0])), (m(3), tf, np.full(4, 2))]
    demo = [dict(ok=True, progress=1.0, effort=0.10), dict(ok=True, progress=2.0, effort=0.15), dict(ok=True, progress=1.0, effort=0.12), dict(ok=True, progress=0.0, effort=0.0)]
    en = entries(cd, demo, attach="all")
    assert [g["rep"] for g in en] == [1, 0] and en[1]["members"] == [0, 2, 3] and [l for l, _ in en[1]["flags"]] == [2, 3] and [l for l, _ in en[0]["flags"]] == [3]
    en = entries(cd, demo)                  # default "top": the hand move's first member has no air limb -> no flag; the air-only one stands alone
    assert [g["rep"] for g in en] == [1, 0, 3] and en[1]["members"] == [0, 2] and not en[1]["flags"]
    txt = "\n".join(out); print(txt); open("eff_rank.txt", "w", encoding="utf-8").write(txt + "\n")
