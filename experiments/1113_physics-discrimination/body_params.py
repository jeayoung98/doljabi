"""Does the coarse physics check gain from each climber's own body proportions? (11/13, S15P31A203-441)

coarse_check has one set of limits for everybody, scaled only by arm length: R_HAND, R_FOOT (99th percentile of all
real poses) and the trunk range. A long-legged climber then gets a foot reach that is too short, a short-legged one a
reach that is too long. Here the limits are made personal from the poses and the check is run again:
  0. body features of each video (video = one climber): leg (hip-knee-ankle), trunk (shoulder centre - hip centre),
     shoulder width, hip width, in that climber's arm lengths. 90th percentile over the scenes and sides of the video,
     as build_table.arm_len does for the arm (the image foreshortens a limb, never lengthens it). Only rows whose body
     pose is trustworthy (ok_body); a video with fewer than MIN_N measurements keeps the median of the others.
     Are they a trait of the person or noise? Split-half: odd and even scenes of a video, Spearman over the videos.
     Do people with longer legs reach further with the feet? Spearman of the feature with the reach they used.
  1. personal limits: R_HAND + half the shoulder-width difference from the median climber, R_FOOT + the leg difference
     + half the hip-width difference, trunk range times trunk / median trunk. Reject rate of real moves as REACH_X
     tightens, under three limits: common (as it is), personal, shuffled (the personal limits of another video: the
     same spread without the person, the control).
  2. the judged cards of 437 under the same three limits: AUC of effort and tightness (as phys_disc.py), and what a
     tighter reach rejects by label at the REACH_X where 2% / 5% of the real moves are lost.
Nothing is adopted: coarse_check is not changed, the limits are set on the module only inside this script.
The features are measured on all videos, test v2 included (they are body measurements, not labels of the moves).
Input (in run/): what knn.load reads (moves.npz gives the joints A, B), and what phys_disc.py reads for the cards.
Usage (from run/, R = <repo>; numpy + scipy, no torch; about 10 min on 6 cores): PYTHONPATH=$R/src [NPROC=6] [ROWS=n] python $R/experiments/1113_physics-discrimination/body_params.py
  -> run/body_params.txt
CPU: the pool is pinned to cores 16-21 like eff_rank.py; AFFINITY=0 turns the pin off.
"""
import os, time, multiprocessing, numpy as np
import phys_disc as PD

MIN_N, CONDS = 10, ("common", "personal", "shuffled")
LSH, RSH, LHIP, RHIP, LKNEE, RKNEE, LANK, RANK = 5, 6, 11, 12, 13, 14, 15, 16


def feats(K, min_n=MIN_N):
    """K (m,25,3) poses of one video (arm units, RTMW score) -> [leg, trunk, shoulder width, hip width], nan if too few."""
    xy, sc = K[..., :2], K[..., 2]
    def chain(*j):
        L = sum(np.linalg.norm(xy[:, a] - xy[:, b], axis=1) for a, b in zip(j, j[1:]))
        return np.where((sc[:, list(j)] > 0.3).all(1), L, np.nan)
    trunk = np.where((sc[:, [LSH, RSH, LHIP, RHIP]] > 0.3).all(1), np.linalg.norm(xy[:, [LSH, RSH]].mean(1) - xy[:, [LHIP, RHIP]].mean(1), axis=1), np.nan)
    vals = (np.r_[chain(LHIP, LKNEE, LANK), chain(RHIP, RKNEE, RANK)], trunk, chain(LSH, RSH), chain(LHIP, RHIP))
    return np.array([np.nanpercentile(v, 90) if (~np.isnan(v)).sum() >= min_n else np.nan for v in vals])


def limits(f, med, base):
    """Features of one climber, the median climber's, (R_HAND, R_FOOT, TRUNK_MIN, TRUNK) -> that climber's limits."""
    f = np.where(np.isnan(f), med, f); rh, rf, t0, t1 = base
    return (rh + 0.5 * (f[2] - med[2]), rf + (f[0] - med[0]) + 0.5 * (f[3] - med[3]), t0 * f[1] / med[1], t1 * f[1] / med[1])


def work(a):
    """(ea, ca, eb, cb, mv, with_effort, limits) -> phys_disc.work under those limits."""
    import coarse_check as C
    names = ("R_HAND", "R_FOOT", "TRUNK_MIN", "TRUNK"); old = [getattr(C, n) for n in names]
    for n, v in zip(names, a[6]): setattr(C, n, v)
    try: return PD.work(a[:6])
    finally:
        for n, v in zip(names, old): setattr(C, n, v)


if __name__ == "__main__":
    import knn, coarse_check as C
    from scipy.stats import spearmanr
    base = (C.R_HAND, C.R_FOOT, C.TRUNK_MIN, C.TRUNK)
    # self-check: the median climber gets the common limits; a leg 0.2 arm longer adds 0.2 to the foot reach only; a
    # limb drawn 1.5 long in every scene measures 1.5; work() leaves coarse_check as it was
    m4 = np.array([1.8, 1.0, 0.6, 0.4]); assert np.allclose(limits(m4, m4, base), base) and np.allclose(limits(np.full(4, np.nan), m4, base), base)
    assert np.allclose(np.subtract(limits(m4 + [0.2, 0, 0, 0], m4, base), base), [0, 0.2, 0, 0])
    K = np.zeros((12, 25, 3)); K[..., 2] = 1; K[:, LKNEE, 1] = 0.7; K[:, LANK, 1] = 1.5; K[:, RKNEE, 1] = 0.7; K[:, RANK, 1] = 1.5
    assert abs(feats(K)[0] - 1.5) < 1e-9 and np.isnan(feats(K[:3])).all()
    z = np.zeros(4, int); e = np.array([[-0.3, -1.2], [0.3, -1.2], [-0.3, 1.6], [0.3, 1.6]])
    work((e, z, e, z, np.array([0, 1, 0, 0], bool), False, (1.0, 1.0, 0.5, 1.0))); assert (C.R_HAND, C.R_FOOT, C.TRUNK_MIN, C.TRUNK, C.REACH_X) == base + (1.0,)
    if os.environ.get("AFFINITY") != "0" and os.name == "nt":            # children inherit the mask (as eff_rank.py)
        import ctypes
        k32 = ctypes.WinDLL("kernel32"); k32.GetCurrentProcess.restype = ctypes.c_void_p
        k32.SetProcessAffinityMask.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
        k32.SetProcessAffinityMask(k32.GetCurrentProcess(), (1 << 22) - (1 << 16))
    out = []
    def P(*a):
        s = " ".join(str(x) for x in a); print(s, flush=True); out.append(s)
    D = knn.load(); t0 = time.time(); GRID = PD.GRID
    d = np.load(os.environ.get("MOVES", "moves") + ".npz"); ok = knn.ok_rows(d); A, B = d["A"][ok], d["B"][ok]
    vids = np.unique(D["vid"]); rows_of = {v: np.where((D["vid"] == v) & D["body"])[0] for v in vids}
    poses = lambda idx: np.concatenate([A[idx], B[idx]])
    Fv = np.array([feats(poses(rows_of[v])) for v in vids]); med = np.nanmedian(Fv, axis=0); NAMES = ("leg", "trunk", "shoulder width", "hip width")

    P(f"0. body features: {len(vids)} videos, {(~np.isnan(Fv[:, 0])).sum()} with at least {MIN_N} trustworthy leg measurements (the others keep the median); unit = that climber's arm")
    half = lambda s: np.array([feats(poses(rows_of[v][s::2]), MIN_N // 2) for v in vids])
    H0, H1 = half(0), half(1)
    # reach the climber used: hip centre -> foot contact, shoulder centre -> hand contact (A and B, limbs on a hold or the wall)
    used = {"leg": [], "shoulder width": []}
    for v in vids:
        r = rows_of[v]; ds = {"leg": [], "shoulder width": []}
        for J, E, ct in ((A[r], D["ea"][r], D["ca"][r]), (B[r], D["eb"][r], D["cb"][r])):
            for name, pair, limbs in (("leg", [LHIP, RHIP], (2, 3)), ("shoulder width", [LSH, RSH], (0, 1))):
                c = J[:, pair, :2].mean(1); good = (J[:, pair, 2] > 0.3).all(1)
                for l in limbs: ds[name] += list(np.linalg.norm(E[:, l] - c, axis=1)[good & (ct[:, l] < 2)])
        for name in used: used[name].append(np.percentile(ds[name], 95) if len(ds[name]) >= MIN_N else np.nan)
    def rho(a, b):
        k = ~np.isnan(a) & ~np.isnan(b); return f"{spearmanr(a[k], b[k])[0]:+.2f} ({k.sum()} videos)"
    P(f"  {'':15s}{'median':>8s}{'5th to 95th pct of the videos':>32s}{'split-half Spearman':>24s}   Spearman with the reach used (95th pct of the video)")
    for j, n in enumerate(NAMES):
        u = f"   {rho(Fv[:, j], np.array(used[n]))}: {'hip centre -> foot contact' if n == 'leg' else 'shoulder centre -> hand contact'}" if n in used else ""
        P(f"  {n:15s}{med[j]:8.2f}{'{:.2f} to {:.2f}'.format(*np.nanpercentile(Fv[:, j], [5, 95])):>32s}{rho(H0[:, j], H1[:, j]):>24s}{u}")
    LIM = {v: limits(f, med, base) for v, f in zip(vids, Fv)}; perm = np.random.default_rng(0).permutation(len(vids))
    SHUF = {v: LIM[vids[p]] for v, p in zip(vids, perm)}; La = np.array(list(LIM.values()))
    P(f"  common limits R_HAND {base[0]}, R_FOOT {base[1]}, trunk {base[2]} to {base[3]}; personal (5th to 95th pct of the videos): "
      + ", ".join("{} {:.2f} to {:.2f}".format(n, *np.percentile(La[:, j], [5, 95])) for j, n in enumerate(("R_HAND", "R_FOOT", "TRUNK_MIN", "TRUNK"))))
    lim_of = lambda cond, i: base if cond == "common" else (LIM if cond == "personal" else SHUF)[D["vid"][i]]

    cards = PD.load_cards(D); rows = np.arange(len(D["mv"]))[:: max(1, len(D["mv"]) // int(os.environ.get("ROWS", 10 ** 6)))]
    jobs = [(D["ea"][c["row"]], D["ca"][c["row"]], c["eb"], c["cb"], c["mv"], True, lim_of(k, c["row"])) for k in CONDS for c in cards]
    jobs += [(D["ea"][i], D["ca"][i], D["eb"][i], np.where(D["mv"][i], D["cb"][i], D["ca"][i]), D["mv"][i], False, lim_of(k, i)) for k in CONDS for i in rows]
    with multiprocessing.Pool(int(os.environ.get("NPROC", 6))) as pool: res = pool.map(work, jobs, chunksize=4)
    nc, nr = len(cards), len(rows)
    CR = {k: res[j * nc:(j + 1) * nc] for j, k in enumerate(CONDS)}                      # cards: (pass by GRID, why, effort)
    RR = {k: np.array([r[0] for r in res[3 * nc + j * nr:3 * nc + (j + 1) * nr]]) for j, k in enumerate(CONDS)}   # real: rows x GRID
    te = D["test"][rows]
    P(f"\n1. real moves: reject rate as the reach limit tightens ({nr} labelled moves of all videos | {te.sum()} of test v2)   [{time.time() - t0:.0f}s]")
    P(f"  {'REACH_X':>8s}" + "".join(f"{k:>10s}" for k in CONDS) + "   |" + "".join(f"{k:>10s}" for k in CONDS))
    for j, x in enumerate(GRID):
        P(f"  {x:8.2f}" + "".join(f"{1 - RR[k][:, j].mean():10.3f}" for k in CONDS) + "   |" + "".join(f"{1 - RR[k][te, j].mean():10.3f}" for k in CONDS))
    ch = RR["common"][:, 0] != RR["personal"][:, 0]
    P(f"  at REACH_X 1.0 the verdict changes for {ch.sum()} real moves: {(RR['common'][:, 0] & ~RR['personal'][:, 0]).sum()} newly rejected, {(~RR['common'][:, 0] & RR['personal'][:, 0]).sum()} newly passed")

    P("\n2. the judged cards: AUC, no vs ok (above 0.5 = higher for \"no\"), 95% interval by bootstrap over stances")
    srows = sorted({c["row"] for c in cards}); rng = np.random.default_rng(0); draws = [rng.choice(srows, len(srows)) for _ in range(1000)]
    lab = np.array([c["v"] for c in cards]); wall = np.array([c["kind"] == "wall" for c in cards]); crow = np.array([c["row"] for c in cards])
    def aucs(score, sel):
        s = sel & np.isin(lab, ("ok", "no")); f = lambda idx: PD.auc(score[idx], lab[idx] == "no")
        by = {r: np.where(s & (crow == r))[0] for r in srows}
        b = [f(np.concatenate([by[r] for r in dr])) for dr in draws]; b = [x for x in b if not np.isnan(x)]
        return f"{f(np.where(s)[0]):.2f} ({np.percentile(b, 2.5):.2f} to {np.percentile(b, 97.5):.2f})"
    for name, sel in (("list cards (hold candidates)", ~wall), ("foot wall options", wall)):
        P(f"  {name}: ok {(sel & (lab == 'ok')).sum()}, no {(sel & (lab == 'no')).sum()}")
        for feat in ("effort", "tight"):
            sc = {k: np.array([r[2] if feat == "effort" else min([x for x, p in zip(GRID, r[0]) if p], default=1.05) for r in CR[k]]) for k in CONDS}
            P(f"    {feat:8s}" + "   ".join(f"{k} {aucs(sc[k], sel)}" for k in CONDS))
    P("  reject rate of the cards at the REACH_X that loses at least 2% / 5% of the real moves (all videos)")
    for loss in (0.02, 0.05):
        for k in CONDS:
            j = next((j for j in range(len(GRID)) if 1 - RR[k][:, j].mean() >= loss), len(GRID) - 1); ps = np.array([r[0][j] for r in CR[k]])
            rj = lambda s: f"{1 - ps[s].mean():.3f}" if s.any() else "-"
            P(f"    real loss >= {loss:.2f}  {k:9s} REACH_X {GRID[j]:.2f} (real {1 - RR[k][:, j].mean():.3f})   ok {rj(lab == 'ok')}   meh {rj(lab == 'meh')}   no {rj(lab == 'no')}   no, list {rj((lab == 'no') & ~wall)}   no, wall {rj((lab == 'no') & wall)}")
    P(f"\n{time.time() - t0:.0f}s total")
    open("body_params.txt", "w", encoding="utf-8").write("\n".join(out) + "\n")
