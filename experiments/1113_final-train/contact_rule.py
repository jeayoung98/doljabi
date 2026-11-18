"""A second yardstick for wall and air arrivals: the contact rule (11/13, S15P31A203-470; the user's rule).

tf_curve.rank_split counts a wall or air arrival like a hold arrival: the target must lie within 0.15 arm of the spot
the climber used (hold rule: on the same hold region). But a foot can smear anywhere on the wall and a limb in the air
has no meaningful position, so those rows score near 0 whatever the model does. The contact rule, fixed before any
number was computed with it:
  limb arrives on a hold : as the hold rule (same hold region, or within 0.15 arm of the click)
  limb arrives on wall   : the candidate sends that limb to the WALL and to about the same HEIGHT: |dy| <= TOL
                           (TOL = knn.WALL_TOL = 0.3 arm, the wall tolerance in use since 11/06; 0.5 beside it as in 399).
                           Sideways position is free.
  limb goes to the air   : the candidate sends that limb to the AIR. Position is not looked at.
  rows with several moving limbs: as rank_split, one moving limb right is enough.
This is a secondary number. The hold-rule numbers of final_eval.py stay the main ones and are not replaced.
A looser rule lifts every number, so two things are printed beside it: how many wall / air candidates a list holds,
and a no-model baseline for wall rows ("that limb goes to the wall at the height it is at now").
Modes
  val  (default): 5 folds by problem over the training videos, nets trained here. Reads no test row.
  test          : test v2 from the candidates saved by final_eval.py test (run/final/cands_<holds>_s<seed>.pkl); nothing is
                  trained. Needs FINAL=1: it reads test v2 again, with this rule.
Input (in run/): what knn.load reads, problems.json; for test: run/final/cands_*.pkl.
Usage (from run/, R = <repo>, needs torch for val): PYTHONPATH=$R/src [SEEDS=3] python $R/experiments/1113_final-train/contact_rule.py [val]  -> run/final/contact_val.txt
                                                    FINAL=1 PYTHONPATH=$R/src python $R/experiments/1113_final-train/contact_rule.py test       -> run/final/contact_test.txt
"""
import os, sys, csv, json, time, pickle, pathlib, numpy as np

MODE = "test" if "test" in sys.argv else "val"
SEEDS, FOLDS, KS, TOLS = int(os.environ.get("SEEDS", 3)), int(os.environ.get("FOLDS", 5)), (1, 3, 5, 10), (0.3, 0.5)


def limb_ok(tgt, ct, l, eb, cb, regions, same_spot, tol):
    """Is limb l of a candidate right by the contact rule? tgt (4,2), ct (4,) candidate; eb (4,2), cb (4,) the real arrival."""
    if cb[l] == 1: return ct[l] == 1 and abs(tgt[l][1] - eb[l][1]) <= tol
    if cb[l] == 2: return ct[l] == 2
    return same_spot(tgt[l], eb[l], regions)


def rank_contact(D, i, cands, tol, same_spot):
    """First candidate that is right by the contact rule (split scoring as tf_curve.rank_split); inf if none."""
    true = np.where(D["mv"][i])[0]; eb, cb, reg = D["eb"][i], D["cb"][i], D["regions"][i]
    for n, (mv, tgt, ct) in enumerate(cands):
        if (mv == D["mv"][i]).all() and all(limb_ok(tgt, ct, l, eb, cb, reg, same_spot, tol) for l in true): return n
        if mv.sum() == 1 and len(true) > 1:
            l = int(np.where(mv)[0][0])
            if l in true and limb_ok(tgt, ct, l, eb, cb, reg, same_spot, tol): return n
    return np.inf


if __name__ == "__main__":
    assert MODE == "val" or os.environ.get("FINAL") == "1", "test v2 is read again here: set FINAL=1 when the user has said so"
    eq = lambda a, b, r: bool(np.linalg.norm(np.asarray(a) - np.asarray(b)) < 0.15)        # self-check of limb_ok on made-up limbs
    t, e = np.array([[0, 0], [0, 0], [5.0, 1.2], [0, 0]]), np.array([[0, 0], [0, 0], [0.0, 1.0], [0, 0]])
    assert limb_ok(t, np.array([0, 0, 1, 0]), 2, e, np.array([0, 0, 1, 0]), None, eq, 0.3)            # wall: far sideways, same height
    assert not limb_ok(t, np.array([0, 0, 1, 0]), 2, e + [0, 1], np.array([0, 0, 1, 0]), None, eq, 0.3)   # wall: 0.8 arm too high
    assert not limb_ok(t, np.array([0, 0, 0, 0]), 2, e, np.array([0, 0, 1, 0]), None, eq, 0.3)        # wall arrival, candidate says hold
    assert limb_ok(t, np.array([0, 0, 2, 0]), 2, e + 9, np.array([0, 0, 2, 0]), None, eq, 0.3)        # air: position ignored
    if os.environ.get("AFFINITY") != "0" and os.name == "nt":            # as eff_rank.py: keep the laptop under 80%
        import ctypes
        k32 = ctypes.WinDLL("kernel32"); k32.GetCurrentProcess.restype = ctypes.c_void_p
        k32.SetProcessAffinityMask.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
        k32.SetProcessAffinityMask(k32.GetCurrentProcess(), (1 << 22) - (1 << 16))
    import knn, tf_curve as T
    assert TOLS[0] == knn.WALL_TOL
    out = []; OUT = pathlib.Path("final"); OUT.mkdir(exist_ok=True)
    def P(*a):
        s = " ".join(str(x) for x in a); print(s, flush=True); out.append(s)
    D0 = knn.load()
    Tn = os.environ.get("MOVES", "moves"); d = np.load(Tn + ".npz"); ok = knn.ok_rows(d)
    mt = np.array([r["move_type"] for r in csv.DictReader(open(Tn + ".csv", encoding="utf-8"))])[ok]
    PJ = json.load(open("problems.json", encoding="utf-8"))["videos"]
    prob = np.array([PJ[v]["problem"] if v in PJ else "" for v in D0["vid"]]); use = D0["train"]
    assert not (use & (D0["test"] | D0["test3"])).any()
    P(f"contact rule: wall = that limb to the wall within TOL arm of the real height (sideways free), air = that limb to the air (no position), "
      f"hold = same hold; K={T.K}; {'validation, no test row is read' if MODE == 'val' else 'test v2 from the saved candidates of final_eval.py'}")

    def table(D, rows, C, unit):
        """C[seed] = candidate lists of rows."""
        up = np.unique(unit); g = [np.where(unit == u)[0] for u in up]; rng = np.random.default_rng(0)
        draws = [np.concatenate([g[j] for j in rng.integers(0, len(up), len(up))]) for _ in range(1000)]
        kinds = np.array([T.kind(D, i) for i in rows]); wallrow = np.array([bool((D["mv"][i] & (D["cb"][i] == 1)).any()) for i in rows]); airrow = np.array([bool((D["mv"][i] & (D["cb"][i] == 2)).any()) for i in rows])
        nw = np.mean([[sum(bool((mv & (ct == 1)).any()) for mv, _, ct in c) for c in Cs] for Cs in C]); na = np.mean([[sum(bool((mv & (ct == 2)).any()) for mv, _, ct in c) for c in Cs] for Cs in C])
        P(f"  {len(rows)} rows, {len(set(D['vid'][rows]))} videos; rows with a wall arrival {wallrow.sum()}, with an air arrival {airrow.sum()}; "
          f"a list holds {np.mean([[len(c) for c in Cs] for Cs in C]):.1f} candidates, of them {nw:.2f} send a limb to the wall and {na:.2f} to the air")
        R = {"hold rule": [np.array([T.rank_split(D, i, c, hold=True) for i, c in zip(rows, Cs)]) for Cs in C]}
        for tol in TOLS: R[f"contact rule, height {tol}"] = [np.array([rank_contact(D, i, c, tol, knn.same_spot) for i, c in zip(rows, Cs)]) for Cs in C]
        hit = lambda r, k: np.mean([x < k for x in r], 0)
        for name, r in R.items():
            P(f"    {name:26s} " + "   ".join("@{} {:.3f} ({:.3f}-{:.3f})".format(k, hit(r, k).mean(), *np.percentile([hit(r, k)[x].mean() for x in draws], [2.5, 97.5])) for k in KS))
        for lab, s in (("single -> hold", kinds == "single -> hold"), ("single -> wall", kinds == "single -> wall"), ("single -> air", kinds == "single -> air"), ("multi-limb", kinds == "multi-limb"),
                       ("rows with a wall arrival", wallrow), ("rows with an air arrival", airrow)):
            if s.any(): P(f"      {lab:26s}{s.sum():5d} rows   " + "   ".join(f"{name[:12]} " + " / ".join(f"{hit(r, k)[s].mean():.3f}" for k in KS) for name, r in R.items()))
        # no-model baseline for wall arrivals: the limb stays at the height it is at now
        wl = [(i, l) for i in rows for l in np.where(D["mv"][i] & (D["cb"][i] == 1))[0]]
        if wl: P("      wall arrivals (" + str(len(wl)) + " limbs): the real height is within TOL of the limb's present height for "
                 + " / ".join(f"{np.mean([abs(D['eb'][i][l][1] - D['ea'][i][l][1]) <= tol for i, l in wl]):.2f} (TOL {tol})" for tol in TOLS))

    t0 = time.time()
    for cond in os.environ.get("CONDS", "touched,all").split(","):
        if cond == "all": os.environ["HOLDS_ALL"] = "1"
        D = knn.load(); os.environ.pop("HOLDS_ALL", None)
        P(f"\n== holds = {cond} ==")
        if MODE == "val":
            probs = np.unique(prob[use]); fold_of = {p: k % 5 for k, p in enumerate(np.random.default_rng(0).permutation(probs))}
            fold = np.array([fold_of.get(p, -1) for p in prob]); scored = use & (mt != "prep") & D["mv"].any(1)
            rows = np.concatenate([np.where(scored & (fold == f))[0] for f in range(FOLDS)]); C = []
            for s in range(SEEDS):
                Cs = []
                for f in range(FOLDS):
                    Cs += T.tf_cands(T.train(D, np.where(use & (fold != f))[0], seed=f + 100 * s), D, np.where(scored & (fold == f))[0])
                    print(f"{cond} seed {s} fold {f}, {time.time() - t0:.0f}s", flush=True)
                C.append(Cs)
            table(D, rows, C, prob[rows])
        else:
            rows = np.where(D["test"])[0]; C = []
            for s in range(SEEDS):
                K = pickle.load(open(OUT / f"cands_{cond}_s{s}.pkl", "rb")); C.append([K[int(i)] for i in rows])
            table(D, rows, C, D["vid"][rows])
    P(f"\n{time.time() - t0:.0f}s total")
    (OUT / f"contact_{MODE}.txt").write_text("\n".join(out) + "\n", encoding="utf-8")
