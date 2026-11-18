"""What does training lose by dropping the 39 videos whose problem could not be checked? (11/13, S15P31A203-469)

train_dropped.txt holds 39 labeled videos without problem-hold clicks (the camera moved, or no frames here): an overlap
with a test problem cannot be ruled out, so knn.load leaves them out of training. Before working to get them back
(a person looking at each one), measure what they are worth, without reading any test set:
  without : trained on the training folds only (the videos in use now)
  with    : the same rows plus every row of the 39 dropped videos
Both are scored on the same validation rows: the training videos (all have a problem group now), 5 folds by problem.
The 39 are never scored (no problem group, so they cannot be put in a fold).
Two hold conditions; the dropped videos have no clicked problem holds, so under "all" their rows keep the touched holds.
SEEDS nets a fold (a row's hit is the mean over the seeds). Bootstrap over problems for with - without.
Input (in run/): what knn.load reads (with test_v3_videos.txt and train_dropped.txt), problems.json.
Usage (from run/, R = <repo>, needs torch; about 30 min on a GPU): PYTHONPATH=$R/src [STEPS=4000] [FOLDS=5] [SEEDS=2] python $R/experiments/1113_split-cleanup/dropped_value.py
  -> run/dropped_value.txt
CPU: pinned to cores 16-21 like eff_rank.py; AFFINITY=0 turns the pin off.
"""
import os, csv, json, time, pathlib, numpy as np

FOLDS, SEEDS, KS = int(os.environ.get("FOLDS", 5)), int(os.environ.get("SEEDS", 2)), (1, 3, 10)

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
    D0 = knn.load()
    Tn = os.environ.get("MOVES", "moves"); d = np.load(Tn + ".npz"); ok = knn.ok_rows(d)
    mt = np.array([r["move_type"] for r in csv.DictReader(open(Tn + ".csv", encoding="utf-8"))])[ok]
    PJ = json.load(open("problems.json", encoding="utf-8"))["videos"]
    prob = np.array([PJ[v]["problem"] if v in PJ else "" for v in D0["vid"]])
    use = D0["train"]; extra = np.isin(D0["vid"], pathlib.Path("train_dropped.txt").read_text().split())
    assert (prob[use] != "").all() and not (use & extra).any(), "train_dropped.txt is not in effect"
    assert not ((use | extra) & (D0["test"] | D0["test3"])).any(), "a test row is among the rows used"   # guard: no test set is read
    probs = np.unique(prob[use]); fold_of = {p: k % 5 for k, p in enumerate(np.random.default_rng(0).permutation(probs))}
    fold = np.array([fold_of.get(p, -1) for p in prob]); scored = use & (mt != "prep") & D0["mv"].any(1)
    P(f"rows: {use.sum()} training rows ({len(set(D0['vid'][use]))} videos, {len(probs)} problems), {scored.sum()} scored; "
      f"dropped: {extra.sum()} rows of {len(set(D0['vid'][extra]))} videos; no test row is read")
    P(f"5 folds by problem, {FOLDS} run, {SEEDS} seeds a fold (seed = fold + 100 * s); {T.STEPS} steps, K={T.K}\n")

    MODELS = ("without", "with"); t0 = time.time()
    for cond in ("touched", "all"):
        if cond == "all": os.environ["HOLDS_ALL"] = "1"
        D = knn.load(); os.environ.pop("HOLDS_ALL", None)
        rows = []; R = {m: {h: [] for h in (False, True)} for m in MODELS}; ntr = {m: [] for m in MODELS}
        for f in range(FOLDS):
            te = np.where(scored & (fold == f))[0]; rows += list(te)
            TR = {"without": np.where(use & (fold != f))[0], "with": np.where((use & (fold != f)) | extra)[0]}
            for m in MODELS:
                C = [T.tf_cands(T.train(D, TR[m], seed=f + 100 * s), D, te) for s in range(SEEDS)]; ntr[m].append(len(TR[m]))
                for h in (False, True): R[m][h].append(np.array([[T.rank_split(D, i, c, hold=h) for i, c in zip(te, Cs)] for Cs in C]))
            print(f"{cond} fold {f}: train {len(TR['without'])} / {len(TR['with'])} rows, scored {len(te)}, {time.time() - t0:.0f}s", flush=True)
        rows = np.array(rows); fr = fold[rows]
        hit = lambda m, h, k: np.concatenate([(r < k).mean(0) for r in R[m][h]])            # per row, mean over the seeds
        P(f"== holds = {cond}, {len(rows)} scored rows ==")
        P(f"  {'':9s}{'training rows a fold':>22s}{'hold rule @1 / @3 / @10':>28s}{'point rule @1 / @3 / @10':>28s}   @10 (hold rule) per fold | per seed, all folds")
        for m in MODELS:
            fm = lambda h: " / ".join(f"{hit(m, h, k).mean():.3f}" for k in KS)
            seeds = " ".join(f"{np.concatenate([(r[s] < 10) for r in R[m][True]]).mean():.3f}" for s in range(SEEDS))
            P(f"  {m:9s}{np.mean(ntr[m]):22.0f}{fm(True):>28s}{fm(False):>28s}   " + " ".join(f"{hit(m, True, 10)[fr == f].mean():.3f}" for f in range(FOLDS)) + " | " + seeds)
        pr = prob[rows]; up = np.unique(pr); g = [np.where(pr == p)[0] for p in up]; rng = np.random.default_rng(0)
        draws = [np.concatenate([g[j] for j in rng.integers(0, len(up), len(up))]) for _ in range(1000)]
        for h, lab in ((True, "hold rule"), (False, "point rule")):
            s = []
            for k in KS:
                dlt = hit("with", h, k) - hit("without", h, k); lo, hi = np.percentile([dlt[x].mean() for x in draws], [2.5, 97.5])
                s.append(f"@{k} {dlt.mean():+.3f} ({lo:+.3f} to {hi:+.3f})")
            P(f"  with - without, {lab} (95% interval, bootstrap over {len(up)} problems): " + "   ".join(s))
        kinds = np.array([T.kind(D, i) for i in rows])
        P("  by kind of move, @1 / @3 / @10 (hold rule): without, with")
        for kd in ("single -> hold", "single -> wall", "single -> air", "multi-limb"):
            s = kinds == kd
            if s.any(): P(f"    {kd:15s}{s.sum():5d} rows   " + "   ".join(" / ".join(f"{hit(m, True, k)[s].mean():.3f}" for k in KS) for m in MODELS))
        P("")
    P(f"{time.time() - t0:.0f}s total")
    open("dropped_value.txt", "w", encoding="utf-8").write("\n".join(out) + "\n")
