"""Does the candidate transformer use the hold positions it is given? (11/13, S15P31A203-439)

The net (tf_curve.Net) reads 4 limb tokens and up to 48 hold tokens; afterwards knn.snap moves every hold arrival to
the nearest known hold within 0.5 arm and drops it when there is none. So a net that only guessed a direction from the
stance could still score well, the snap doing the work. Before asking what attention adds (DeepSets), ask whether the
hold tokens matter at all. Three models, the same rows:
  base    : hold tokens in training and at inference (the model in use)
  blind   : the base net, every hold token masked at inference (diagnosis; the net never saw this input, so a drop
            here alone does not show the holds are needed)
  no-hold : trained from scratch with every hold token masked, and masked at inference (the ablation)
Only the padding mask of the hold tokens changes. Hypotheses, loss, augmentation, steps, and the post-processing are
tf_curve's; knn.snap and the scoring get the real holds for all three.
Two hold conditions (what the tokens and the snap are given): touched = the holds this climber used in the attempt
(the future holds are in it), all = every clicked hold of the problem (HOLDS_ALL=1).
Rows: NOT test v2. Train videos (outside test_v2_excluded.txt) that have a problem group in problems.json, 5 folds by
problem, so every row is scored by a net that never saw its problem. Train videos without a problem group are left
out of training and scoring (their overlap with other problems is unknown). prep moves are trained on but not scored.
Scoring: tf_curve.rank_split, hold rule (same hold region) and point rule (within knn.HIT of the click).
Difference to base: bootstrap over problems (1000 draws), 95% interval.
Input (in run/): what knn.load reads, problems.json.
Usage (from run/, R = <repo>, needs torch; about 30 min on a GPU): PYTHONPATH=$R/src [STEPS=4000] [FOLDS=5] python $R/experiments/1113_hold-ablation/hold_ablation.py
  -> run/hold_ablation.txt
CPU: pinned to cores 16-21 like eff_rank.py; AFFINITY=0 turns the pin off.
"""
import os, csv, json, time, numpy as np

FOLDS, KS = int(os.environ.get("FOLDS", 5)), (1, 3, 10)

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

    MASK = [False]; tensors0 = T.tensors
    def tensors(D, idx):                                                 # tf_curve.train and tf_cands both build their batch here
        b = tensors0(D, idx)
        if MASK[0]: b["M"][:] = True
        return b
    T.tensors = tensors
    D0 = knn.load(); b = tensors0(D0, np.arange(4)); MASK[0] = True
    assert tensors(D0, np.arange(4))["M"].all() and not b["M"].all(); MASK[0] = False      # self-check: the switch masks every hold token

    Tn = os.environ.get("MOVES", "moves"); d = np.load(Tn + ".npz"); ok = knn.ok_rows(d)
    mt = np.array([r["move_type"] for r in csv.DictReader(open(Tn + ".csv", encoding="utf-8"))])[ok]
    PJ = json.load(open("problems.json", encoding="utf-8"))["videos"]
    prob = np.array([PJ[v]["problem"] if v in PJ else "" for v in D0["vid"]])
    use = D0["train"] & (prob != "")                                    # outside the test v2 problems, problem known
    probs = np.unique(prob[use]); order = np.random.default_rng(0).permutation(probs); fold_of = {p: k % 5 for k, p in enumerate(order)}
    fold = np.array([fold_of.get(p, -1) for p in prob]); scored = use & (mt != "prep") & D0["mv"].any(1)
    P(f"rows: {use.sum()} train rows with a problem group ({len(set(D0['vid'][use]))} videos, {len(probs)} problems), {scored.sum()} scored (prep and no-move rows out); "
      f"left out: {(D0['train'] & (prob == '')).sum()} rows of {len(set(D0['vid'][D0['train'] & (prob == '')]))} videos without a problem group; test v2 is not read")
    P(f"5 folds by problem, {FOLDS} run; {T.STEPS} steps, K={T.K}; one candidate a hold (knn.dedupe with regions); snap and scoring always get the real holds\n")

    MODELS = ("base", "blind", "no-hold"); t0 = time.time()
    for cond in ("touched", "all"):
        if cond == "all": os.environ["HOLDS_ALL"] = "1"
        D = knn.load(); os.environ.pop("HOLDS_ALL", None)
        rows, R, N = [], {m: {False: [], True: []} for m in MODELS}, {m: [] for m in MODELS}
        for f in range(FOLDS):
            tr = np.where(use & (fold != f))[0]; te = np.where(scored & (fold == f))[0]; rows += list(te)
            MASK[0] = False; net = T.train(D, tr, seed=f); C = {"base": T.tf_cands(net, D, te)}
            MASK[0] = True; C["blind"] = T.tf_cands(net, D, te)
            net = T.train(D, tr, seed=f); C["no-hold"] = T.tf_cands(net, D, te); MASK[0] = False
            for m in MODELS:
                N[m] += [len(c) for c in C[m]]
                for h in (False, True): R[m][h] += [T.rank_split(D, i, c, hold=h) for i, c in zip(te, C[m])]
            print(f"{cond} fold {f}: train {len(tr)} rows, scored {len(te)}, {time.time() - t0:.0f}s", flush=True)
        rows = np.array(rows); R = {m: {h: np.array(R[m][h]) for h in R[m]} for m in MODELS}; fr = fold[rows]
        nh = np.median([len(D["holds"][i]) for i in rows])
        P(f"== holds = {cond} (median {nh:.0f} hold points a row), {len(rows)} scored rows ==")
        P(f"  {'':9s}{'hold rule @1 / @3 / @10':>28s}{'point rule @1 / @3 / @10':>28s}{'candidates':>12s}   @10 (hold rule) per fold")
        for m in MODELS:
            fm = lambda h: " / ".join(f"{(R[m][h] < k).mean():.3f}" for k in KS)
            P(f"  {m:9s}{fm(True):>28s}{fm(False):>28s}{np.mean(N[m]):12.1f}   " + " ".join(f"{(R[m][True][fr == f] < 10).mean():.3f}" for f in range(FOLDS)))
        pr = prob[rows]; up = np.unique(pr); g = [np.where(pr == p)[0] for p in up]; rng = np.random.default_rng(0)
        draws = [np.concatenate([g[j] for j in rng.integers(0, len(up), len(up))]) for _ in range(1000)]
        P(f"  difference to base, hold rule (95% interval, bootstrap over {len(up)} problems)")
        for m in MODELS[1:]:
            s = []
            for k in KS:
                dlt = (R[m][True] < k).astype(float) - (R["base"][True] < k); lo, hi = np.percentile([dlt[x].mean() for x in draws], [2.5, 97.5])
                s.append(f"@{k} {dlt.mean():+.3f} ({lo:+.3f} to {hi:+.3f})")
            P(f"    {m:9s}" + "   ".join(s))
        kinds = np.array([T.kind(D, i) for i in rows])
        P("  by kind of move, @3 / @10 (hold rule): " + ", ".join(MODELS))
        for k in ("single -> hold", "single -> wall", "single -> air", "multi-limb"):
            s = kinds == k
            if s.any(): P(f"    {k:15s}{s.sum():5d} rows   " + "   ".join(f"{(R[m][True][s] < 3).mean():.3f} / {(R[m][True][s] < 10).mean():.3f}" for m in MODELS))
        P("")
    P(f"{time.time() - t0:.0f}s total")
    open("hold_ablation.txt", "w", encoding="utf-8").write("\n".join(out) + "\n")
