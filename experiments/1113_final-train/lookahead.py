"""Recall at 3 / 5 / 10 against the next three stances, and wall / air candidates that count (11/13, S15P31A203-470).

The user's yardstick (11/13), fixed before any number was computed with it:
  a row is right at k when one of the first k candidates is the move the climber made next, the one after it, or
  the one after that (the next rows of the same attempt, at most two further). The list may give a move the climber
  did a little later (the model skips a step); a move out of reach is not in the list anyway.
  A candidate is right for a row as tf_curve.rank_split (one moving limb right is enough on a multi-limb row), with
  the contact rule for a limb's arrival (contact_rule.py):
    on a hold: the same hold region (or within knn.HIT of the click);  on the wall: the candidate says wall and
    |dy| <= knn.WALL_TOL (sideways free);  in the air: the candidate says air (no position).
  "next 1" = only the move made next (the old question, same contact rule) is printed beside "next 3".
This rule is looser than the old one in two ways, so every table prints next 1 beside next 3, and the share of rows
that a list of nothing but "left foot to the air, right foot to the air" would get.

Candidate lists (the nets are not changed; the K hypotheses are read out in other ways), chosen on the validation folds:
  dedupe  old     = knn.dedupe: same limbs, targets within HIT or on one hold. Ignores the contact type.
          contact = two candidates are one when every moving limb arrives the same way by the contact rule
                    (both on one hold / both on the wall within WALL_TOL of height / both in the air).
  order   first   = by the confidence of the first hypothesis of each candidate (as until now)
          mass    = by the summed softmax confidence of all hypotheses merged into the candidate
  air     n       = the candidates "foot to the air" (each foot now on a contact) are put at place n if not above it
  wall    n       = the net's own first wall candidates of a single foot (at most 2) are moved up to place n if below it
          gn      = foot wall spots of the grid of 399/438 (wall_recall.py "wall only, any-contact, feet": grid step
                    0.4 arm within 2.6 arm of the foot, no known hold within 0.3, scored by the hypothesis mass that
                    sends that foot there, then NMS at 0.5) fill the places from n to 10, pushing hold candidates out
Modes
  val  (default): 5 folds by problem over the training videos; the hypotheses are cached in run/final/raw_val_s<seed>.pkl.
                  Every variant is scored. Reads no test row.
  test          : test v2 and test v3 (30 videos) with the nets saved by final_eval.py (run/final/net_all_s<seed>.pt),
                  for VARIANT (default below) and the old list. Needs FINAL=1.
Holds: every clicked hold of the problem (HOLDS_ALL=1), the condition to quote.
Input (in run/): what knn.load reads, problems.json; for test: run/final/net_all_s*.pt.
Usage (from run/, R = <repo>, needs torch): PYTHONPATH=$R/src python $R/experiments/1113_final-train/lookahead.py [val]   -> run/final/lookahead_val.txt
                                            FINAL=1 PYTHONPATH=$R/src python $R/experiments/1113_final-train/lookahead.py test -> run/final/lookahead_test.txt
"""
import os, sys, csv, json, time, pickle, pathlib, itertools, numpy as np

GRID, WALL_R, SIG, NMS_R, NEAR_HOLD = 0.4, 2.6, 0.3, 0.5, 0.3      # the wall grid of cand_recall.py / wall_recall.py
_n = int(WALL_R / GRID)
OFF = np.array([(x, y) for x in range(-_n, _n + 1) for y in range(-_n, _n + 1) if 0 < np.hypot(x, y) * GRID <= WALL_R]) * GRID


def wall_spots(hyps, holds, ea, ca, n):
    """The n best foot wall candidates [(mv, tgt, ct)] of this row (wall_recall.py 'wall only, any-contact, feet')."""
    rec = []
    for l in (2, 3):
        G = ea[l] + OFF
        if len(holds): G = G[np.linalg.norm(G[:, None] - np.asarray(holds)[None], axis=2).min(1) >= NEAR_HOLD]
        if not len(G): continue
        w = np.array([h[3] for h in hyps if h[0][l]]); P_ = np.array([h[1][l] for h in hyps if h[0][l]])
        if not len(w): continue
        sc = (w[:, None] * np.exp(-((P_[:, None] - G[None]) ** 2).sum(-1) / (2 * SIG * SIG))).sum(0)
        rec += [(float(a), l, b) for a, b in zip(sc, G)]
    out = []
    for a, l, q in sorted(rec, key=lambda r: -r[0]):
        if any(l == l2 and np.linalg.norm(q - q2) < NMS_R for _, l2, q2 in out): continue
        out.append((a, l, q))
        if len(out) == n: break
    return [(np.eye(4, dtype=bool)[l], np.where(np.arange(4)[:, None] == l, q, ea), np.where(np.arange(4) == l, 1, ca)) for _, l, q in out]

MODE = "test" if "test" in sys.argv else "val"
SEEDS, FOLDS, KS, AHEAD = int(os.environ.get("SEEDS", 3)), int(os.environ.get("FOLDS", 5)), (3, 5, 10), 3
VARIANT = os.environ.get("VARIANT", "contact,mass,-,-")        # dedupe, order, air place, wall place ("-" = none); set after the validation run


def same_arrival(ta, ca, tb, cb, l, reg, same_spot, tol):
    """Do two targets of limb l arrive the same way by the contact rule? (ta, ca) the candidate, (tb, cb) the other."""
    if cb[l] == 1: return ca[l] == 1 and abs(ta[l][1] - tb[l][1]) <= tol
    if cb[l] == 2: return ca[l] == 2
    return ca[l] == 0 and same_spot(ta[l], tb[l], reg)


def right(c, mvj, ebj, cbj, reg, same_spot, tol):
    """Is candidate c right for a row with moving limbs mvj arriving at ebj / cbj? (split scoring)"""
    mv, tgt, ct = c; true = np.where(mvj)[0]
    if (mv == mvj).all() and all(same_arrival(tgt, ct, ebj, cbj, l, reg, same_spot, tol) for l in true): return True
    if mv.sum() == 1 and len(true) > 1:
        l = int(np.where(mv)[0][0])
        return l in true and same_arrival(tgt, ct, ebj, cbj, l, reg, same_spot, tol)
    return False


def build(hyps, holds, reg, back, ca, ea, variant, knn, cap=10):
    """hyps = [(mv, tgt, ct, p)] best first -> the first 10 candidates [(mv, tgt, ct)] of a variant."""
    dd, order, air, wall = variant
    c = knn.snap([h[:3] for h in hyps], holds) if len(holds) else [h[:3] for h in hyps]
    if dd == "old" and order == "first": out = knn.dedupe(c, 10 ** 6, reg)
    else:
        ps = [h[3] for h in hyps if not len(holds) or all(np.linalg.norm(holds - h[1][l], axis=1).min() < knn.SNAP for l in np.where(h[0] & (h[2] == 0))[0])]
        assert len(ps) == len(c)
        out, mass = [], []
        for (mv, tgt, ct), q in zip(c, ps):
            for n, (m2, t2, c2) in enumerate(out):
                if (mv == m2).all() and (all(same_arrival(tgt, ct, t2, c2, l, reg, knn.same_spot, knn.WALL_TOL) for l in np.where(mv)[0]) if dd == "contact"
                                         else all(knn.same_spot(tgt[l], t2[l], reg) for l in np.where(mv)[0])): mass[n] += q; break
            else: out.append((mv, tgt, ct)); mass.append(q)
        if order == "mass": out = [out[n] for n in np.argsort(-np.array(mass), kind="stable")]
    if wall.startswith("g"):                                                 # grid wall spots fill the places from n on
        k = int(wall[1:]); out = out[:k] + wall_spots(hyps, holds, ea, ca, 10 - k) + out[k:]
    elif wall != "-":                                                        # the net's own best wall spot of each foot, up to place n
        for n in [n for n, (m, _, c2) in enumerate(out) if m.sum() == 1 and m[2:].any() and c2[m][0] == 1][:2][::-1]:
            if n > int(wall): out.insert(int(wall), out.pop(n))
    if air != "-":
        for f in (3, 2):
            if ca[f] < 2 and not any(m.sum() == 1 and m[f] and c2[f] == 2 for m, _, c2 in out[:int(air)]):
                mv = np.zeros(4, bool); mv[f] = True; ct = ca.copy(); ct[f] = 2
                out = [x for x in out if not (x[0].sum() == 1 and x[0][f] and x[2][f] == 2)]; out.insert(min(int(air), len(out)), (mv, ea.copy(), ct))
    return knn.back_last(out, back)[:cap]


if __name__ == "__main__":
    assert MODE == "val" or os.environ.get("FINAL") == "1", "the test sets are read here: set FINAL=1 when the user has said so"
    if os.environ.get("AFFINITY") != "0" and os.name == "nt":            # as eff_rank.py: keep the laptop under 80%
        import ctypes
        k32 = ctypes.WinDLL("kernel32"); k32.GetCurrentProcess.restype = ctypes.c_void_p
        k32.SetProcessAffinityMask.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
        k32.SetProcessAffinityMask(k32.GetCurrentProcess(), (1 << 22) - (1 << 16))
    import torch, knn, tf_curve as T
    os.environ["HOLDS_ALL"] = "1"; D = knn.load()
    out = []; OUT = pathlib.Path("final"); OUT.mkdir(exist_ok=True)
    def P(*a):
        s = " ".join(str(x) for x in a); print(s, flush=True); out.append(s)
    Tn = os.environ.get("MOVES", "moves"); d = np.load(Tn + ".npz"); ok = knn.ok_rows(d)
    M = [r for r, o in zip(csv.DictReader(open(Tn + ".csv", encoding="utf-8")), ok) if o]
    mt = np.array([r["move_type"] for r in M]); att = np.array([r["attempt_id"] for r in M]); ff = np.array([int(r["from_frame"]) for r in M])
    arm, com = d["arm_px"][ok], d["com_a_px"][ok]
    PJ = json.load(open("problems.json", encoding="utf-8"))["videos"]
    prob = np.array([PJ[v]["problem"] if v in PJ else "" for v in D["vid"]]); use = D["train"]
    assert not (use & (D["test"] | D["test3"])).any()
    nxt = {}                                                              # row -> itself and the next rows of its attempt
    for a in np.unique(att):
        r = np.where(att == a)[0]; r = r[np.argsort(ff[r], kind="stable")]
        for n, i in enumerate(r): nxt[int(i)] = [int(j) for j in r[n:n + AHEAD]]
    into = lambda j, i: (D["eb"][j] * arm[j] + com[j] - com[i]) / arm[i]  # arrival of row j in the frame of row i

    def hit_rank(i, cands, ahead):
        fut = [(D["mv"][j], into(j, i), D["cb"][j]) for j in nxt[i][:ahead] if D["mv"][j].any()]
        for n, c in enumerate(cands):
            if any(right(c, mvj, ebj, cbj, D["regions"][i], knn.same_spot, knn.WALL_TOL) for mvj, ebj, cbj in fut): return n
        return np.inf

    def raw(net, q):
        b = T.tensors(D, q)
        with torch.no_grad(): mvl, off, ctl, conf = net(b)
        order = conf.argsort(1, descending=True).cpu().numpy(); pr = torch.softmax(conf, 1).cpu().numpy()
        mvp, offn, ctn, mvarg = (mvl > 0).cpu().numpy(), off.cpu().numpy(), ctl.argmax(-1).cpu().numpy(), mvl.argmax(-1).cpu().numpy(); res = []
        for r, i in enumerate(q):
            h = []
            for k in order[r]:
                mv = mvp[r, k].copy()
                if not mv.any(): mv[mvarg[r, k]] = True
                h.append((mv, D["ea"][i] + offn[r, k], ctn[r, k], float(pr[r, k])))
            res.append(h)
        return res

    lists = lambda rows, H, v: [build(h, D["holds"][i], D["regions"][i], D["back"][i], D["ca"][i], D["ea"][i], v, knn) for i, h in zip(rows, H)]

    def groups(rows):
        """A row of the wall / air groups can also be won by another limb (split scoring) or by a later stance, so the
        single-limb kinds are printed beside them: there the wall or the air arrival is the only way to be right."""
        wall = np.array([bool((D["mv"][i] & (D["cb"][i] == 1)).any()) for i in rows]); airf = np.array([bool((D["mv"][i][2:] & (D["cb"][i][2:] == 2)).any()) for i in rows])
        kinds = np.array([T.kind(D, i) for i in rows])
        return (("all", np.ones(len(rows), bool)), ("wall arrival", wall), ("foot to the air", airf), ("the rest", ~wall & ~airf),
                ("single -> wall", kinds == "single -> wall"), ("single -> air", kinds == "single -> air"))

    def line(name, rows, C, unit=None):
        """C[seed] = lists of rows. Prints next 1 and next 3 at KS for all rows and the groups."""
        s = f"  {name:22s}"
        for g, m in groups(rows):
            for ah in (1, AHEAD):
                r = [np.array([hit_rank(i, c, ah) for i, c in zip(rows, Cs)]) for Cs in C]
                s += " | " + " ".join(f"{np.mean([(x < k)[m].mean() for x in r]):.3f}" for k in KS)
                if g == "all" and ah == AHEAD and unit is not None:
                    h = np.mean([x < 10 for x in r], 0); up = np.unique(unit); gi = [np.where(unit == u)[0] for u in up]; rng = np.random.default_rng(0)
                    lo, hi = np.percentile([h[np.concatenate([gi[j] for j in rng.integers(0, len(up), len(up))])].mean() for _ in range(1000)], [2.5, 97.5]); s += f" ({lo:.3f}-{hi:.3f})"
        P(s)

    def head(rows):
        P(f"  {len(rows)} rows, {len(set(D['vid'][rows]))} videos: " + ", ".join(f"{g} {m.sum()}" for g, m in groups(rows)) + f"; rows with 3 / 2 / 1 stances ahead: "
          + " / ".join(str(sum(len(nxt[i]) == n for i in rows)) for n in (3, 2, 1)))
        P(f"  columns: for each group (all | wall arrival | foot to the air | the rest): next 1 @3 @5 @10 | next {AHEAD} @3 @5 @10; the interval is next {AHEAD} @10 of all rows")
        airc = [[(np.array([0, 0, f == 2, f == 3], bool), D["ea"][i], np.where(np.arange(4) == f, 2, D["ca"][i])) for f in (2, 3)] for i in rows]
        line("only 'a foot to the air'", rows, [airc])

    t0 = time.time(); P(f"next-{AHEAD} recall, contact rule; holds = all; K={T.K}; {'validation, no test row is read' if MODE == 'val' else 'test v2 and v3, nets of final_eval.py'}")
    if MODE == "val":
        probs = np.unique(prob[use]); fold_of = {p: k % 5 for k, p in enumerate(np.random.default_rng(0).permutation(probs))}
        fold = np.array([fold_of.get(p, -1) for p in prob]); scored = use & (mt != "prep") & D["mv"].any(1)
        rows = np.concatenate([np.where(scored & (fold == f))[0] for f in range(FOLDS)]); H = []
        for s in range(SEEDS):
            f_ = OUT / f"raw_val_s{s}.pkl"
            if f_.exists(): Hs = pickle.load(open(f_, "rb"))
            else:
                Hs = []
                for f in range(FOLDS):
                    Hs += raw(T.train(D, np.where(use & (fold != f))[0], seed=f + 100 * s), np.where(scored & (fold == f))[0]); print(f"seed {s} fold {f}, {time.time() - t0:.0f}s", flush=True)
                pickle.dump(Hs, open(f_, "wb"))
            assert len(Hs) == len(rows); H.append(Hs)
        old = [T.rank_split(D, i, c, hold=True) for i, c in zip(rows, lists(rows, H[0], ("old", "first", "-", "-")))]
        P(f"  check: the old list by the old hold rule, seed 0: @3 {np.mean(np.array(old) < 3):.3f} @5 {np.mean(np.array(old) < 5):.3f} @10 {np.mean(np.array(old) < 10):.3f} (final_eval val, 3 seeds: 0.566 0.671 0.765)")
        if os.environ.get("OWN"):                                            # what the net itself says about wall and air (no inserted candidate)
            auc = lambda sc, pos: float(np.mean((sc[pos][:, None] > sc[~pos][None]) + 0.5 * (sc[pos][:, None] == sc[~pos][None])))
            kinds = np.array([T.kind(D, i) for i in rows]); P("\n== the net's own wall / air predictions (validation, next move only, contact rule) ==")
            own = [[build(h, D["holds"][i], D["regions"][i], D["back"][i], D["ca"][i], D["ea"][i], ("contact", "mass", "-", "-"), knn, cap=10 ** 6) for i, h in zip(rows, Hs)] for Hs in H]
            R1 = [np.array([hit_rank(i, c, 1) for i, c in zip(rows, Cs)]) for Cs in own]
            P(f"  the net's own merged list, not cut at 10 ({np.mean([[len(c) for c in Cs] for Cs in own]):.1f} candidates a row). Share of rows whose real next move is in the first k:")
            for kd in ("single -> hold", "single -> wall", "single -> air"):
                m = kinds == kd; P(f"    {kd:15s}{m.sum():5d} rows   " + "   ".join(f"@{k} {np.mean([(r < k)[m].mean() for r in R1]):.3f}" for k in (3, 5, 10, 20)) + f"   anywhere {np.mean([(r < np.inf)[m].mean() for r in R1]):.3f}")
            for name, c, pos in (("wall", 1, np.array([bool((D["mv"][i] & (D["cb"][i] == 1)).any()) for i in rows])), ("air", 2, np.array([bool((D["mv"][i] & (D["cb"][i] == 2)).any()) for i in rows]))):
                M = np.mean([[sum(h[3] for h in hy if (h[0] & (h[2] == c)).any()) for hy in Hs] for Hs in H], 0)
                top = np.mean([[bool((hy[0][0] & (hy[0][2] == c)).any()) for hy in Hs] for Hs in H], 0)
                P(f"  {name}: confidence the net puts on 'a limb goes to the {name}' (sum over its 40 hypotheses): rows with a real {name} arrival ({pos.sum()}) mean {M[pos].mean():.3f}, median {np.median(M[pos]):.3f}; "
                  f"the other rows ({(~pos).sum()}) mean {M[~pos].mean():.3f}, median {np.median(M[~pos]):.3f}; AUC {auc(M, pos):.3f}. "
                  f"Its most confident hypothesis is a {name} move on {top[pos].mean():.3f} of the real {name} rows and {top[~pos].mean():.3f} of the others")
            wl = [(n, i, int(np.where(D["mv"][i])[0][0])) for n, i in enumerate(rows) if kinds[n] == "single -> wall"]; dy, none = [], 0
            for n, i, l in wl:
                for Hs in H:
                    c = [h for h in Hs[n] if h[0][l] and h[2][l] == 1]
                    if c: dy.append(abs(c[0][1][l][1] - D["eb"][i][l][1]))
                    else: none += 1
            base = np.array([abs(D["ea"][i][l][1] - D["eb"][i][l][1]) for _, i, l in wl])
            P(f"  wall height (single -> wall, {len(wl)} rows x {len(H)} seeds): the net has a wall hypothesis for the real limb on {len(dy) / (len(dy) + none):.3f}; its first one is "
              f"{np.median(dy):.2f} arm from the real height (median), within 0.3 arm on {np.mean(np.array(dy) <= 0.3):.3f}. 'The limb stays at its height': median {np.median(base):.2f}, within 0.3 on {np.mean(base <= 0.3):.3f}\n")
        head(rows); line("old,first,-,-", rows, [lists(rows, Hs, ("old", "first", "-", "-")) for Hs in H], prob[rows])
        for v in [tuple(VARIANT.split(","))] if os.environ.get("ONE") else itertools.product(("contact",), ("mass",), ("7",), ("-", "g5", "g7", "g8")):
            line(",".join(v), rows, [lists(rows, Hs, v) for Hs in H], prob[rows])
    else:
        v = tuple(VARIANT.split(",")); nets = []
        for s in range(SEEDS):
            net = T.Net().to(T.dev); net.load_state_dict(torch.load(OUT / f"net_all_s{s}.pt", map_location=T.dev)); net.eval(); nets.append(net)
        for name, rows in (("test v2", np.where(D["test"] & D["mv"].any(1))[0]), ("test v3 (30 videos)", np.where(D["test3"] & D["mv"].any(1))[0])):
            P(f"\n== {name} =="); H = [raw(net, rows) for net in nets]
            old = [[T.rank_split(D, i, c, hold=True) for i, c in zip(rows, lists(rows, Hs, ("old", "first", "-", "-")))] for Hs in H]
            P("  the old list by the old hold rule (only the next move): " + " ".join(f"@{k} {np.mean([np.array(o) < k for o in old]):.3f}" for k in (1,) + KS))
            head(rows)
            for w in (("old", "first", "-", "-"), v): line(",".join(w), rows, [lists(rows, Hs, w) for Hs in H], D["vid"][rows])
    P(f"\n{time.time() - t0:.0f}s total")
    (OUT / f"lookahead_{MODE}.txt").write_text("\n".join(out) + "\n", encoding="utf-8")
