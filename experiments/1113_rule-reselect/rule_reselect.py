"""Were the rules chosen on test v2 the ones a validation set would have chosen? (11/13, S15P31A203-461)

There was no validation set, so from 11/09 on the post-processing rules and the number of hypotheses were picked by
looking at test v2 (437 says so). The weights never saw the test, but the choice of rules may be fitted to its 575
rows. Here every choice is made again without reading test v2: the rule in use against the rule it replaced, on the
problem-wise validation folds of hold_ablation.py.
  default          the rules in use: snap drops a hold arrival with no known hold within 0.5 arm, 20 hypotheses,
                   back_last, one candidate a hold
  keep unsnapped   knn.snap as it was until 11/10 (fe23aa7): the candidate stays where the net put it
  no back_last     candidates that send a limb back to the spot it just left keep their place (rule of 11/09)
  dedupe by point  DEDUPE=point: merge only targets within 0.15 arm (the rule until 11/11)
  40 hypotheses    K = 40, trained again (20 was kept on 11/10)
One rule is switched back at a time. The first three only change the post-processing of the same net; K = 40 needs
its own net (same seed). A choice "holds" when the default is not worse than the alternative.
Rows: train videos with a problem group in problems.json, 5 folds by problem, prep moves not scored (as
hold_ablation.py; since 11/13 problems.json holds 10 more videos, so the rows are not those of 439 / 440 / 442).
Scoring: tf_curve.rank_split, hold rule and point rule; bootstrap over problems for default - alternative.
Two hold conditions: touched and all (HOLDS_ALL=1).
Input (in run/): what knn.load reads, problems.json.
Usage (from run/, R = <repo>, needs torch; about 20 min on a GPU): PYTHONPATH=$R/src [STEPS=4000] [FOLDS=5] python $R/experiments/1113_rule-reselect/rule_reselect.py
  -> run/rule_reselect.txt
CPU: pinned to cores 16-21 like eff_rank.py; AFFINITY=0 turns the pin off.
"""
import os, csv, json, time, numpy as np

FOLDS, KS = int(os.environ.get("FOLDS", 5)), (1, 3, 10)
ALTS = ("keep unsnapped", "no back_last", "dedupe by point", "40 hypotheses")

if __name__ == "__main__":
    if os.environ.get("AFFINITY") != "0" and os.name == "nt":            # as eff_rank.py: keep the laptop under 80%
        import ctypes
        k32 = ctypes.WinDLL("kernel32"); k32.GetCurrentProcess.restype = ctypes.c_void_p
        k32.SetProcessAffinityMask.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
        k32.SetProcessAffinityMask(k32.GetCurrentProcess(), (1 << 22) - (1 << 16))
    import knn, tf_curve as T
    out = []
    def P(*a):
        s = " ".join(str(x) for x in a); print(s, flush=True); out.append(s)

    snap0, back0 = knn.snap, knn.back_last
    def snap_keep(cands, holds):                                          # knn.snap of fe23aa7 (before 11/10)
        res = []
        for mv, tgt, ct in cands:
            t = tgt.copy()
            for l in np.where(mv & (ct == 0))[0]:
                dist = np.linalg.norm(holds - t[l], axis=1)
                if dist.min() < knn.SNAP: t[l] = holds[dist.argmin()]
            res.append((mv, t, ct))
        return res
    far = [(np.array([1, 0, 0, 0], bool), np.array([[9., 9], [0, 0], [0, 0], [0, 0]]), np.zeros(4, int))]
    assert len(snap0(far, np.zeros((1, 2)))) == 0 and len(snap_keep(far, np.zeros((1, 2)))) == 1      # self-check: only the old rule keeps it

    def cands(net, D, te, alt):
        """Top 10 of net on rows te with one rule switched back (alt None = the rules in use)."""
        knn.snap = snap_keep if alt == "keep unsnapped" else snap0
        knn.back_last = (lambda c, bp: c) if alt == "no back_last" else back0
        if alt == "dedupe by point": os.environ["DEDUPE"] = "point"
        try: return T.tf_cands(net, D, te)
        finally: knn.snap, knn.back_last = snap0, back0; os.environ.pop("DEDUPE", None)

    D0 = knn.load()
    Tn = os.environ.get("MOVES", "moves"); d = np.load(Tn + ".npz"); ok = knn.ok_rows(d)             # rows and folds as hold_ablation.py
    mt = np.array([r["move_type"] for r in csv.DictReader(open(Tn + ".csv", encoding="utf-8"))])[ok]
    PJ = json.load(open("problems.json", encoding="utf-8"))["videos"]
    prob = np.array([PJ[v]["problem"] if v in PJ else "" for v in D0["vid"]])
    use = D0["train"] & (prob != ""); probs = np.unique(prob[use])
    assert not (use & D0["test"]).any(), "a test v2 row is among the rows used"       # guard: this experiment must never read test v2
    fold_of = {p: k % 5 for k, p in enumerate(np.random.default_rng(0).permutation(probs))}
    fold = np.array([fold_of.get(p, -1) for p in prob]); scored = use & (mt != "prep") & D0["mv"].any(1)
    P(f"rows: {use.sum()} train rows with a problem group ({len(set(D0['vid'][use]))} videos, {len(probs)} problems), {scored.sum()} scored; test v2 is not read")
    P(f"5 folds by problem, {FOLDS} run; {T.STEPS} steps, one seed a fold (the K = 40 net has the same seed)\n")

    NAMES = ("default",) + ALTS; t0 = time.time(); K0 = T.K
    for cond in ("touched", "all"):
        if cond == "all": os.environ["HOLDS_ALL"] = "1"
        D = knn.load(); os.environ.pop("HOLDS_ALL", None)
        rows = []; R = {m: {h: [] for h in (False, True)} for m in NAMES}; N = {m: [] for m in NAMES}
        for f in range(FOLDS):
            tr = np.where(use & (fold != f))[0]; te = np.where(scored & (fold == f))[0]; rows += list(te)
            net = T.train(D, tr, seed=f); C = {"default": cands(net, D, te, None)}
            for a in ALTS[:3]: C[a] = cands(net, D, te, a)
            T.K = 40
            try: C["40 hypotheses"] = cands(T.train(D, tr, seed=f), D, te, None)
            finally: T.K = K0
            for m in NAMES:
                N[m] += [len(c) for c in C[m]]
                for h in (False, True): R[m][h] += [T.rank_split(D, i, c, hold=h) for i, c in zip(te, C[m])]
            print(f"{cond} fold {f}: train {len(tr)} rows, scored {len(te)}, {time.time() - t0:.0f}s", flush=True)
        rows = np.array(rows); R = {m: {h: np.array(R[m][h]) for h in R[m]} for m in NAMES}
        pr = prob[rows]; up = np.unique(pr); g = [np.where(pr == p)[0] for p in up]; rng = np.random.default_rng(0)
        draws = [np.concatenate([g[j] for j in rng.integers(0, len(up), len(up))]) for _ in range(1000)]
        P(f"== holds = {cond}, {len(rows)} scored rows ==")
        P(f"  {'':17s}{'hold rule @1 / @3 / @10':>28s}{'point rule @1 / @3 / @10':>28s}{'candidates':>12s}")
        for m in NAMES:
            fm = lambda h: " / ".join(f"{(R[m][h] < k).mean():.3f}" for k in KS)
            P(f"  {m:17s}{fm(True):>28s}{fm(False):>28s}{np.mean(N[m]):12.1f}")
        for h, lab in ((True, "hold rule"), (False, "point rule")):
            P(f"  default - alternative, {lab} (95% interval, bootstrap over {len(up)} problems); above 0 = the rule in use is better")
            for a in ALTS:
                s = []
                for k in KS:
                    dlt = (R["default"][h] < k).astype(float) - (R[a][h] < k); lo, hi = np.percentile([dlt[x].mean() for x in draws], [2.5, 97.5])
                    s.append(f"@{k} {dlt.mean():+.3f} ({lo:+.3f} to {hi:+.3f})")
                P(f"    {a:17s}" + "   ".join(s))
        P("")
    P(f"{time.time() - t0:.0f}s total")
    open("rule_reselect.txt", "w", encoding="utf-8").write("\n".join(out) + "\n")
