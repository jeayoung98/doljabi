"""Baselines under the next-3-stances rule: nearest hold, kNN (with a bank-size curve), DeepSets, no-hold, transformer (11/15, S15P31A203-470).

The user's yardstick since 11/13 is lookahead.py's: a row is right at k when one of the first k candidates is the move
the climber made next, the one after it, or the one after that, by the contact rule. Until now only the transformer was
scored by it. knn_val.py (442) and deepsets.py (440) used the old rule (the next move only), an older row set (1,630
rows) and K = 20. Here everything is scored by the new rule on lookahead.py's validation rows and folds.
Reads NO test row (asserted).

Models (all with every clicked hold of the problem, HOLDS_ALL=1)
  nearest hold : knn_val.nearest_cands. No learning.
  kNN          : knn.kde_cands, bank = the training folds. Also with a bank cut to N videos (the curve), and the list
                 not cut at 10 ("anywhere" = the ceiling of any re-ranker of the kNN candidates).
  no-hold      : tf_curve.Net with every hold token masked (439's ablation), 1 seed a fold.
  deepsets     : deepsets.py's DeepNet (no operation between two tokens), DS_SEEDS seeds a fold.
  transformer  : the cached hypotheses of lookahead.py (run/final/raw_val_s<seed>.pkl, 3 seeds, K = 40), not retrained.
Lists
  plain : the list every earlier comparison used (snap, one candidate a hold, back_last, first 10). Same for all models.
  +air7 : plain with "foot to the air" put at place 7 (lookahead.py's rule; needs no model), for all models.
  g7    : lookahead.py's final list ("contact,mass,7,g7"), transformer only (the wall grid needs the hypotheses).
Scoring: next 3 at 3 / 5 / 10 (next 1 beside it), mean over seeds per row; differences with a bootstrap over problems.
Input (in run/): what knn.load reads, problems.json, final/raw_val_s*.pkl.
Usage (from run/, R = <repo>, needs torch; about 15 min on a GPU):
  PYTHONPATH=$R/src:$R/experiments/1113_final-train:$R/experiments/1113_knn-same-val python $R/experiments/1115_next3-baselines/next3_baselines.py
  -> run/final/next3_baselines.txt        (NETS=0 skips the two trained baselines: about 1 min)
CPU: pinned to cores 16-21 like eff_rank.py; AFFINITY=0 turns the pin off.
"""
import os, csv, json, time, pickle, pathlib, numpy as np

KS, AHEAD, FOLDS = (3, 5, 10), 3, 5
DS_SEEDS, NETS = int(os.environ.get("DS_SEEDS", 2)), os.environ.get("NETS") != "0"
BANKS = (24, 48, 96)                                    # videos in the kNN bank (the full training folds are printed too)


def add_air(c, ca, ea, place=7):
    """lookahead.build's air rule on a finished list: 'foot f to the air' at `place` unless it is already above it."""
    out = list(c)
    for f in (3, 2):
        if ca[f] < 2 and not any(m.sum() == 1 and m[f] and c2[f] == 2 for m, _, c2 in out[:place]):
            mv = np.zeros(4, bool); mv[f] = True; ct = np.array(ca).copy(); ct[f] = 2
            out = [x for x in out if not (x[0].sum() == 1 and x[0][f] and x[2][f] == 2)]; out.insert(min(place, len(out)), (mv, np.array(ea).copy(), ct))
    return out[:10]


if __name__ == "__main__":
    ca = np.array([0, 0, 0, 0]); ea = np.zeros((4, 2)); hold = lambda l: (np.eye(4, dtype=bool)[l], ea, np.zeros(4, int))
    c = add_air([hold(0)] * 9, ca, ea); assert len(c) == 10 and c[7][0][2] and c[7][2][2] == 2 and c[8][0][3]      # both feet at 7, 8
    assert len(add_air([hold(0)], np.array([0, 0, 2, 2]), ea)) == 1                                                  # feet already in the air: nothing added
    if os.environ.get("AFFINITY") != "0" and os.name == "nt":            # as eff_rank.py: keep the laptop under 80%
        import ctypes
        k32 = ctypes.WinDLL("kernel32"); k32.GetCurrentProcess.restype = ctypes.c_void_p
        k32.SetProcessAffinityMask.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
        k32.SetProcessAffinityMask(k32.GetCurrentProcess(), (1 << 22) - (1 << 16))
    import torch, torch.nn as nn, torch.nn.functional as F, knn, tf_curve as T, lookahead as L
    from knn_val import nearest_cands
    os.environ["HOLDS_ALL"] = "1"; D = knn.load(); OUT = pathlib.Path("final"); out = []
    def P(*a):
        s = " ".join(str(x) for x in a); print(s, flush=True); out.append(s)

    # rows, folds and the next-3 scoring: line for line lookahead.py's validation mode
    Tn = os.environ.get("MOVES", "moves"); d = np.load(Tn + ".npz"); ok = knn.ok_rows(d)
    M = [r for r, o in zip(csv.DictReader(open(Tn + ".csv", encoding="utf-8")), ok) if o]
    mt = np.array([r["move_type"] for r in M]); att = np.array([r["attempt_id"] for r in M]); ff = np.array([int(r["from_frame"]) for r in M])
    arm, com = d["arm_px"][ok], d["com_a_px"][ok]
    PJ = json.load(open("problems.json", encoding="utf-8"))["videos"]
    prob = np.array([PJ[v]["problem"] if v in PJ else "" for v in D["vid"]]); use = D["train"]
    assert not (use & (D["test"] | D["test3"])).any()
    nxt = {}
    for a in np.unique(att):
        r = np.where(att == a)[0]; r = r[np.argsort(ff[r], kind="stable")]
        for n, i in enumerate(r): nxt[int(i)] = [int(j) for j in r[n:n + AHEAD]]
    into = lambda j, i: (D["eb"][j] * arm[j] + com[j] - com[i]) / arm[i]
    def hit_rank(i, cands, ahead):
        fut = [(D["mv"][j], into(j, i), D["cb"][j]) for j in nxt[i][:ahead] if D["mv"][j].any()]
        for n, c in enumerate(cands):
            if any(L.right(c, mvj, ebj, cbj, D["regions"][i], knn.same_spot, knn.WALL_TOL) for mvj, ebj, cbj in fut): return n
        return np.inf
    probs = np.unique(prob[use]); fold_of = {p: k % 5 for k, p in enumerate(np.random.default_rng(0).permutation(probs))}
    fold = np.array([fold_of.get(p, -1) for p in prob]); scored = use & (mt != "prep") & D["mv"].any(1)
    te_of = [np.where(scored & (fold == f))[0] for f in range(FOLDS)]; tr_of = [np.where(use & (fold != f))[0] for f in range(FOLDS)]
    rows = np.concatenate(te_of); assert not (D["test"] | D["test3"])[rows].any() and not any((D["test"] | D["test3"])[t].any() for t in tr_of)

    post = lambda i, c, k=10: knn.back_last(knn.dedupe(c, k, D["regions"][i]), D["back"][i])
    air = lambda C: [add_air(c, D["ca"][i], D["ea"][i]) for i, c in zip(rows, C)]
    hits = lambda Cs, ah, k: np.mean([[hit_rank(i, c, ah) < k for i, c in zip(rows, C)] for C in Cs], 0)        # per row, mean over the seeds
    RES = {}
    def line(name, Cs):
        RES[name] = {k: hits(Cs, AHEAD, k) for k in KS}
        P(f"  {name:26s}" + " / ".join(f"{hits(Cs, 1, k).mean():.3f}" for k in KS) + "   |   " + " / ".join(f"{RES[name][k].mean():.3f}" for k in KS)
          + f"   ({np.mean([[len(c) for c in C] for C in Cs]):.1f} candidates)")

    t0 = time.time()
    P(f"next-{AHEAD} recall by the contact rule on lookahead.py's validation rows: {len(rows)} rows, {len(set(D['vid'][rows]))} videos, {len(set(prob[rows]))} problems, "
      f"5 folds by problem; holds = every clicked hold of the problem; K={T.K}, {T.STEPS} steps. No test row is read.")
    P(f"columns: next 1 @3 / @5 / @10   |   next {AHEAD} @3 / @5 / @10\n")
    P("== plain list (snap, one candidate a hold, back_last, first 10) ==")
    near = [post(i, nearest_cands(D["ea"][i], D["holds"][i], knn.HIT)) for i in rows]; line("nearest hold", [near])
    kn, kn_all = [], []
    for f in range(FOLDS):
        B = knn.bank(D, tr_of[f])
        for i in te_of[f]:
            c = knn.kde_cands(B, D["ea"][i], D["ca"][i], D["holds"][i]); kn.append(post(i, c)); kn_all.append(post(i, c, 10 ** 6))
    line("kNN", [kn])
    H = [pickle.load(open(OUT / f"raw_val_s{s}.pkl", "rb")) for s in range(3)]; assert all(len(h) == len(rows) for h in H)
    tf = [[L.build(h, D["holds"][i], D["regions"][i], D["back"][i], D["ca"][i], D["ea"][i], ("old", "first", "-", "-"), knn) for i, h in zip(rows, Hs)] for Hs in H]
    if NETS:
        class DeepNet(T.Net):                                  # copied from 1113_deepsets/deepsets.py (it lives inside that script's __main__)
            def __init__(s):
                super().__init__(); del s.enc; dm = T.DIM; Ly = range(T.LAYERS)
                s.norm = nn.ModuleList(nn.LayerNorm(dm) for _ in Ly)
                s.phi = nn.ModuleList(nn.Sequential(nn.Linear(dm, dm), nn.ReLU()) for _ in Ly)
                s.ctx = nn.ModuleList(nn.Linear(7 * dm, dm) for _ in Ly)
                s.ff = nn.ModuleList(nn.Sequential(nn.Linear(dm, 4 * dm), nn.ReLU(), nn.Dropout(0.1), nn.Linear(4 * dm, dm), nn.Dropout(0.1)) for _ in Ly)

            def forward(s, b):
                n, K = b["ea"].shape[0], T.K; c = b["ea"].mean(1, keepdim=True)
                limb = s.limb_in(torch.cat([b["ea"] - c, F.one_hot(b["ca"].clamp(0, 3), 4).float()], -1)) + s.limb_id
                x = torch.cat([s.hyp.expand(n, -1, -1), limb, s.hold_in(b["H"] - c) + s.hold_tag], 1)
                keep = (~b["M"]).float()[..., None]; cnt = keep.sum(1)
                for norm, phi, ctx, ff_ in zip(s.norm, s.phi, s.ctx, s.ff):
                    h = norm(x); p = phi(h); ho = p[:, K + 4:]
                    hmax = torch.where(cnt > 0, ho.masked_fill(b["M"][..., None], -1e9).max(1).values, torch.zeros_like(cnt))
                    g = ctx(torch.cat([h[:, K:K + 4].reshape(n, -1), (ho * keep).sum(1) / cnt.clamp(min=1), hmax, p[:, :K].mean(1)], -1))
                    x = x + ff_(h + g[:, None])
                o = s.head(x[:, :K])
                return o[..., :4], o[..., 4:12].view(n, K, 4, 2), o[..., 12:24].view(n, K, 4, 3), o[..., 24]

        Net0, tensors0, MASK = T.Net, T.tensors, [False]
        def tensors(D_, idx):
            b = tensors0(D_, idx)
            if MASK[0]: b["M"][:] = True
            return b
        T.tensors = tensors
        def run(f, cls, seed, mask):
            T.Net, MASK[0] = cls, mask
            try: return T.tf_cands(T.train(D, tr_of[f], seed=seed), D, te_of[f])
            finally: T.Net, MASK[0] = Net0, False
        nh, ds = [[]], [[] for _ in range(DS_SEEDS)]
        for f in range(FOLDS):
            cf = OUT / f"next3_nets_f{f}.pkl"                   # a fold's lists are kept: the run was once cut off at fold 4
            if cf.exists(): a, b = pickle.load(open(cf, "rb"))
            else: a, b = run(f, Net0, f, True), [run(f, DeepNet, f + 100 * s, False) for s in range(DS_SEEDS)]; pickle.dump((a, b), open(cf, "wb"))
            nh[0] += a
            for s in range(DS_SEEDS): ds[s] += b[s]
            print(f"fold {f}: no-hold and deepsets trained, {time.time() - t0:.0f}s", flush=True)
        line("no-hold (1 seed)", nh); line(f"deepsets ({DS_SEEDS} seeds)", ds)
    line("transformer (3 seeds)", tf)

    P("\n== plain + 'foot to the air' at place 7 (a rule, the same for every model) ==")
    line("nearest hold +air7", [air(near)]); line("kNN +air7", [air(kn)])
    if NETS: line("no-hold +air7", [air(c) for c in nh]); line("deepsets +air7", [air(c) for c in ds])
    line("transformer +air7", [air(c) for c in tf])
    P("\n== the final list of lookahead.py (contact, mass, air 7, wall grid g7), transformer only ==")
    line("transformer g7", [[L.build(h, D["holds"][i], D["regions"][i], D["back"][i], D["ca"][i], D["ea"][i], ("contact", "mass", "7", "g7"), knn) for i, h in zip(rows, Hs)] for Hs in H])

    pr = prob[rows]; up = np.unique(pr); g = [np.where(pr == p)[0] for p in up]; rng = np.random.default_rng(0)
    draws = [np.concatenate([g[j] for j in rng.integers(0, len(up), len(up))]) for _ in range(1000)]
    P(f"\n== differences, next {AHEAD} (95% interval, bootstrap over {len(up)} problems) ==")
    pairs = [("transformer (3 seeds)", "kNN"), ("kNN", "nearest hold"), ("transformer +air7", "kNN +air7")]
    if NETS: pairs += [("transformer (3 seeds)", f"deepsets ({DS_SEEDS} seeds)"), (f"deepsets ({DS_SEEDS} seeds)", "no-hold (1 seed)"), ("transformer (3 seeds)", "no-hold (1 seed)"),
                       ("transformer +air7", "deepsets +air7")]
    for a, b in pairs:
        s = []
        for k in KS:
            dlt = RES[a][k] - RES[b][k]; lo, hi = np.percentile([dlt[x].mean() for x in draws], [2.5, 97.5]); s.append(f"@{k} {dlt.mean():+.3f} ({lo:+.3f} to {hi:+.3f})")
        P(f"  {a + ' - ' + b:52s}" + "   ".join(s))

    P(f"\n== kNN by the size of its bank (videos drawn from the training folds, 2 draws; plain list), next {AHEAD} ==")
    P(f"  {'bank':>12s}   @3 / @5 / @10   anywhere in the list (not cut at 10)")
    for nv in (BANKS + (None,) if os.environ.get("CURVE") != "0" else ()):
        r3 = {k: [] for k in KS + ("any",)}; nvid = []
        for dr in range(1 if nv is None else 2):
            C, CA = [], []
            for f in range(FOLDS):
                vids = np.unique(D["vid"][tr_of[f]]); pick = vids if nv is None else np.random.default_rng(100 * dr + f).choice(vids, min(nv, len(vids)), replace=False)
                nvid.append(len(pick)); B = knn.bank(D, tr_of[f][np.isin(D["vid"][tr_of[f]], pick)])
                for i in te_of[f]:
                    c = knn.kde_cands(B, D["ea"][i], D["ca"][i], D["holds"][i]); C.append(post(i, c)); CA.append(post(i, c, 10 ** 6))
            rk = np.array([hit_rank(i, c, AHEAD) for i, c in zip(rows, C)])
            for k in KS: r3[k].append((rk < k).mean())
            r3["any"].append(np.mean([hit_rank(i, c, AHEAD) < np.inf for i, c in zip(rows, CA)]))
        P(f"  {np.mean(nvid):6.0f} videos   " + " / ".join(f"{np.mean(r3[k]):.3f}" for k in KS) + f"   {np.mean(r3['any']):.3f}")
    P(f"\n{time.time() - t0:.0f}s total")
    (OUT / os.environ.get("OUTNAME", "next3_baselines.txt")).write_text("\n".join(out) + "\n", encoding="utf-8")
