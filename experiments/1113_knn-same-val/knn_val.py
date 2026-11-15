"""kNN and a no-learning baseline on the validation rows of hold_ablation.py / deepsets.py (11/13, S15P31A203-442).

The record "kNN 0.54 vs transformer 0.76 in the top 10" compares numbers of different days: the kNN line is from
11/09 (227-video table, before the snap-drop and one-candidate-a-hold rules), the transformer line from after them.
Here both run on the same rows, with the same holds, the same post-processing and the same scoring:
  nearest hold : no learning. Every (limb, hold) pair by distance from where the limb is now, nearest first
                 (a hold within knn.HIT of the limb = the one it is on, skipped). What "just go to a near hold" gives.
  kNN          : knn.kde_cands, the hold-density kNN of knn.py (60 neighbours, mirror on), bank = the training folds.
  transformer  : tf_curve.Net, one seed a fold (seed = fold, as hold_ablation.py's base).
Post-processing for all three: one candidate a hold (knn.dedupe with the hold regions), back_last, first 10.
Rows, folds and scoring are hold_ablation.py's: NOT test v2; train videos with a problem group, 5 folds by problem;
tf_curve.rank_split by the hold rule and the point rule; bootstrap over problems for the differences.
Two hold conditions: touched (the holds this climber used in the attempt) and all (every hold of the problem).
Input (in run/): what knn.load reads, problems.json.
Usage (from run/, R = <repo>, needs torch; about 10 min on a GPU): PYTHONPATH=$R/src [STEPS=4000] [FOLDS=5] python $R/experiments/1113_knn-same-val/knn_val.py
  -> run/knn_val.txt
CPU: pinned to cores 16-21 like eff_rank.py; AFFINITY=0 turns the pin off.
"""
import os, csv, json, time, numpy as np

FOLDS, KS = int(os.environ.get("FOLDS", 5)), (1, 3, 10)


def nearest_cands(ea, holds, hit):
    """Single-limb moves to a hold, nearest (limb, hold) pair first; the hold a limb is on (within hit) is skipped."""
    d = np.linalg.norm(ea[:, None] - holds[None], axis=2); out = []
    for l, h in zip(*np.unravel_index(np.argsort(d, axis=None), d.shape)):
        if d[l, h] < hit: continue
        mv = np.zeros(4, bool); mv[l] = True; t = ea.copy(); t[l] = holds[h]; out.append((mv, t, np.zeros(4, int)))
    return out


if __name__ == "__main__":
    ea = np.array([[0, 0], [1, 0], [0, 2], [1, 2.]]); c = nearest_cands(ea, np.array([[0, 0.05], [1, 0.5], [3, 3.]]), 0.15)
    assert c[0][0].tolist() == [False, True, False, False] and np.allclose(c[0][1][1], [1, 0.5]) and len(c) == 11      # 12 pairs minus the hold limb 0 is on
    if os.environ.get("AFFINITY") != "0" and os.name == "nt":            # as eff_rank.py: keep the laptop under 80%
        import ctypes
        k32 = ctypes.WinDLL("kernel32"); k32.GetCurrentProcess.restype = ctypes.c_void_p
        k32.SetProcessAffinityMask.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
        k32.SetProcessAffinityMask(k32.GetCurrentProcess(), (1 << 22) - (1 << 16))
    import knn, tf_curve as T
    out = []
    def P(*a):
        s = " ".join(str(x) for x in a); print(s, flush=True); out.append(s)
    D0 = knn.load()
    Tn = os.environ.get("MOVES", "moves"); d = np.load(Tn + ".npz"); ok = knn.ok_rows(d)             # rows and folds exactly as hold_ablation.py
    mt = np.array([r["move_type"] for r in csv.DictReader(open(Tn + ".csv", encoding="utf-8"))])[ok]
    PJ = json.load(open("problems.json", encoding="utf-8"))["videos"]
    prob = np.array([PJ[v]["problem"] if v in PJ else "" for v in D0["vid"]])
    use = D0["train"] & (prob != ""); probs = np.unique(prob[use])
    fold_of = {p: k % 5 for k, p in enumerate(np.random.default_rng(0).permutation(probs))}
    fold = np.array([fold_of.get(p, -1) for p in prob]); scored = use & (mt != "prep") & D0["mv"].any(1)
    P(f"rows: {use.sum()} train rows with a problem group ({len(set(D0['vid'][use]))} videos, {len(probs)} problems), {scored.sum()} scored; test v2 is not read")
    P(f"5 folds by problem, {FOLDS} run; transformer {T.STEPS} steps, one seed a fold; kNN {knn.NN} neighbours with mirror; one candidate a hold and back_last for all three\n")

    MODELS = ("nearest hold", "kNN", "transformer"); t0 = time.time()
    for cond in ("touched", "all"):
        if cond == "all": os.environ["HOLDS_ALL"] = "1"
        D = knn.load(); os.environ.pop("HOLDS_ALL", None)
        post = lambda i, c: knn.back_last(knn.dedupe(c, max(knn.KS), D["regions"][i]), D["back"][i])      # as tf_curve.tf_cands after the snap
        rows = []; R = {m: {h: [] for h in (False, True)} for m in MODELS}; N = {m: [] for m in MODELS}
        for f in range(FOLDS):
            tr = np.where(use & (fold != f))[0]; te = np.where(scored & (fold == f))[0]; rows += list(te); B = knn.bank(D, tr)
            C = {"nearest hold": [post(i, nearest_cands(D["ea"][i], D["holds"][i], knn.HIT)) for i in te],
                 "kNN": [post(i, knn.kde_cands(B, D["ea"][i], D["ca"][i], D["holds"][i])) for i in te],
                 "transformer": T.tf_cands(T.train(D, tr, seed=f), D, te)}
            for m in MODELS:
                N[m] += [len(c) for c in C[m]]
                for h in (False, True): R[m][h] += [T.rank_split(D, i, c, hold=h) for i, c in zip(te, C[m])]
            print(f"{cond} fold {f}: train {len(tr)} rows, scored {len(te)}, {time.time() - t0:.0f}s", flush=True)
        rows = np.array(rows); R = {m: {h: np.array(R[m][h]) for h in R[m]} for m in MODELS}; fr = fold[rows]
        P(f"== holds = {cond} (median {np.median([len(D['holds'][i]) for i in rows]):.0f} hold points a row), {len(rows)} scored rows ==")
        P(f"  {'':13s}{'hold rule @1 / @3 / @10':>28s}{'point rule @1 / @3 / @10':>28s}{'candidates':>12s}   @10 (hold rule) per fold")
        for m in MODELS:
            fm = lambda h: " / ".join(f"{(R[m][h] < k).mean():.3f}" for k in KS)
            P(f"  {m:13s}{fm(True):>28s}{fm(False):>28s}{np.mean(N[m]):12.1f}   " + " ".join(f"{(R[m][True][fr == f] < 10).mean():.3f}" for f in range(FOLDS)))
        pr = prob[rows]; up = np.unique(pr); g = [np.where(pr == p)[0] for p in up]; rng = np.random.default_rng(0)
        draws = [np.concatenate([g[j] for j in rng.integers(0, len(up), len(up))]) for _ in range(1000)]
        P(f"  differences, hold rule (95% interval, bootstrap over {len(up)} problems)")
        for a, b in (("transformer", "kNN"), ("kNN", "nearest hold")):
            s = []
            for k in KS:
                dlt = (R[a][True] < k).astype(float) - (R[b][True] < k); lo, hi = np.percentile([dlt[x].mean() for x in draws], [2.5, 97.5])
                s.append(f"@{k} {dlt.mean():+.3f} ({lo:+.3f} to {hi:+.3f})")
            P(f"    {a + ' - ' + b:26s}" + "   ".join(s))
        kinds = np.array([T.kind(D, i) for i in rows])
        P("  by kind of move, @1 / @3 / @10 (hold rule): " + ", ".join(MODELS))
        for kd in ("single -> hold", "single -> wall", "single -> air", "multi-limb"):
            s = kinds == kd
            if s.any(): P(f"    {kd:15s}{s.sum():5d} rows   " + "   ".join(" / ".join(f"{(R[m][True][s] < k).mean():.3f}" for k in KS) for m in MODELS))
        P("")
    P(f"{time.time() - t0:.0f}s total")
    open("knn_val.txt", "w", encoding="utf-8").write("\n".join(out) + "\n")
