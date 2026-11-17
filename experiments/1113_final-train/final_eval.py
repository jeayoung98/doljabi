"""The frozen model: validation, then the test sets ONCE (11/13, S15P31A203-470).

Frozen (nothing below is changed after the test is scored):
  data   : knn.load with test_v2_excluded.txt (55), test_v3_videos.txt, train_dropped.txt (469) -> 135 training videos
  model  : tf_curve.Net, K = 40 hypotheses (chosen on the validation folds, 461), 4000 steps, augmentation as it is
  post   : knn.snap drops hold arrivals with no known hold, one candidate a hold, back_last, first 10
  scoring: tf_curve.rank_split (a multi-limb row counts when one moving limb is right), hold rule and point rule
Two hold conditions, each trained and scored with its own holds:
  touched = the holds this climber used in the attempt (the future holds are in it; 439: worth 0.04 of recall@10)
  all     = every clicked hold of the problem (HOLDS_ALL=1): the condition to quote
Modes
  val  (default): 5 folds by problem over the training videos. Reads no test row (the script stops if one slips in).
  test          : SEEDS nets trained on every training row, test v2 and test v3 scored. Runs only with FINAL=1 in the
                  environment: this is the one look at the test sets. The nets and their top 10 are saved so that
                  nothing has to be trained (or looked at) again:  run/final/net_<holds>_s<seed>.pt, cands_<holds>_s<seed>.pkl
Test v3 here = the 12 videos taken out of training on 11/13 (they were trained on until then and were among the
validation rows of 439-461; the 18 new videos are not labeled yet).
Input (in run/): what knn.load reads, problems.json.
Usage (from run/, R = <repo>, needs torch): PYTHONPATH=$R/src [SEEDS=3] python $R/experiments/1113_final-train/final_eval.py [val]   -> run/final/val.txt
                                            FINAL=1 PYTHONPATH=$R/src [SEEDS=3] python $R/experiments/1113_final-train/final_eval.py test -> run/final/test.txt
CPU: pinned to cores 16-21 like eff_rank.py; AFFINITY=0 turns the pin off.
"""
import os, sys, csv, json, time, pickle, pathlib, numpy as np

MODE = "test" if "test" in sys.argv else "val"
SEEDS, FOLDS, KS = int(os.environ.get("SEEDS", 3)), int(os.environ.get("FOLDS", 5)), (1, 3, 5, 10)
TESTS = os.environ.get("TESTS", "v2").split(",")        # which test sets the test mode scores. v3 waits until its 18 new videos are
                                                        # labeled (the user, 11/13): TESTS=v3 scores it then, with the saved nets' setting

if __name__ == "__main__":
    assert MODE == "val" or os.environ.get("FINAL") == "1", "the test sets are scored once: set FINAL=1 when the user has said so"
    if os.environ.get("AFFINITY") != "0" and os.name == "nt":            # as eff_rank.py: keep the laptop under 80%
        import ctypes
        k32 = ctypes.WinDLL("kernel32"); k32.GetCurrentProcess.restype = ctypes.c_void_p
        k32.SetProcessAffinityMask.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
        k32.SetProcessAffinityMask(k32.GetCurrentProcess(), (1 << 22) - (1 << 16))
    import torch, knn, tf_curve as T
    out = []; OUT = pathlib.Path("final"); OUT.mkdir(exist_ok=True)
    def P(*a):
        s = " ".join(str(x) for x in a); print(s, flush=True); out.append(s)
    D0 = knn.load()
    Tn = os.environ.get("MOVES", "moves"); d = np.load(Tn + ".npz"); ok = knn.ok_rows(d)
    mt = np.array([r["move_type"] for r in csv.DictReader(open(Tn + ".csv", encoding="utf-8"))])[ok]
    PJ = json.load(open("problems.json", encoding="utf-8"))["videos"]
    prob = np.array([PJ[v]["problem"] if v in PJ else "" for v in D0["vid"]])
    use = D0["train"]; tests = D0["test"] | D0["test3"]
    assert not (use & tests).any() and (prob[use] != "").all()
    tp = set(prob[np.isin(D0["vid"], np.unique(D0["vid"][tests]))]); assert not np.isin(prob[use], list(tp)).any(), "a training row has a test problem number"
    assert MODE == "val" or (T.K == 40 and T.STEPS == 4000 and os.environ.get("DEDUPE") != "point"), "not the frozen setting"
    P(f"frozen: K={T.K}, {T.STEPS} steps, one candidate a hold, snap drop, back_last; training rows {use.sum()} ({len(set(D0['vid'][use]))} videos, {len(set(prob[use]))} problems), "
      f"none shares a video or a problem number with a test set")

    def table(name, D, rows, R, N, unit):
        """R[rule][seed] = ranks of rows; unit = what the bootstrap draws (problem or video id per row)."""
        hit = lambda h, k: np.mean([r < k for r in R[h]], 0)                                # per row, mean over the seeds
        up = np.unique(unit); g = [np.where(unit == u)[0] for u in up]; rng = np.random.default_rng(0)
        draws = [np.concatenate([g[j] for j in rng.integers(0, len(up), len(up))]) for _ in range(1000)]
        P(f"  {name}: {len(rows)} rows, {len(set(D['vid'][rows]))} videos, {np.mean(N):.1f} candidates a row; 95% interval by bootstrap over {len(up)} {'problems' if MODE == 'val' else 'videos'}")
        for h, lab in ((True, "hold rule "), (False, "point rule")):
            P(f"    {lab} " + "   ".join("@{} {:.3f} ({:.3f}-{:.3f})".format(k, hit(h, k).mean(), *np.percentile([hit(h, k)[x].mean() for x in draws], [2.5, 97.5])) for k in KS)
              + "   per seed @10: " + " ".join(f"{(r < 10).mean():.3f}" for r in R[h]))
        kinds = np.array([T.kind(D, i) for i in rows])
        for kd in ("single -> hold", "single -> wall", "single -> air", "multi-limb"):
            s = kinds == kd
            if s.any(): P(f"      {kd:15s}{s.sum():5d} rows   hold rule " + " / ".join(f"{hit(True, k)[s].mean():.3f}" for k in KS))

    t0 = time.time()
    for cond in ("touched", "all"):
        if cond == "all": os.environ["HOLDS_ALL"] = "1"
        D = knn.load(); os.environ.pop("HOLDS_ALL", None)
        P(f"\n== holds = {cond} ==")
        if MODE == "val":
            assert not tests[use].any()                                                      # no test row is read below
            probs = np.unique(prob[use]); fold_of = {p: k % 5 for k, p in enumerate(np.random.default_rng(0).permutation(probs))}
            fold = np.array([fold_of.get(p, -1) for p in prob]); scored = use & (mt != "prep") & D["mv"].any(1)
            rows = np.concatenate([np.where(scored & (fold == f))[0] for f in range(FOLDS)]); R = {h: [] for h in (False, True)}; N = []
            for s in range(SEEDS):
                C = []
                for f in range(FOLDS):
                    C += T.tf_cands(T.train(D, np.where(use & (fold != f))[0], seed=f + 100 * s), D, np.where(scored & (fold == f))[0])
                    print(f"{cond} seed {s} fold {f}, {time.time() - t0:.0f}s", flush=True)
                for h in R: R[h].append(np.array([T.rank_split(D, i, c, hold=h) for i, c in zip(rows, C)]))
                N += [len(c) for c in C]
            table("validation (5 folds by problem)", D, rows, R, N, prob[rows])
        else:
            tr = np.where(use)[0]; sets = tuple(s for s in (("test v2", np.where(D["test"])[0]), ("test v3 (12 videos)", np.where(D["test3"])[0])) if s[0][5:7] in TESTS)
            R = {n: {h: [] for h in (False, True)} for n, _ in sets}; N = {n: [] for n, _ in sets}
            for s in range(SEEDS):
                net = T.train(D, tr, seed=s); torch.save(net.state_dict(), OUT / f"net_{cond}_s{s}.pt"); keep = {}
                for n, rows in sets:
                    C = T.tf_cands(net, D, rows); keep.update({int(i): c for i, c in zip(rows, C)}); N[n] += [len(c) for c in C]
                    for h in (False, True): R[n][h].append(np.array([T.rank_split(D, i, c, hold=h) for i, c in zip(rows, C)]))
                pickle.dump(keep, open(OUT / f"cands_{cond}_s{s}.pkl", "wb")); print(f"{cond} seed {s}, {time.time() - t0:.0f}s", flush=True)
            for n, rows in sets: table(n, D, rows, R[n], N[n], D["vid"][rows])
            if len(sets) == 2:
                both = np.concatenate([r for _, r in sets]); RB = {h: [np.concatenate([R[n][h][s] for n, _ in sets]) for s in range(SEEDS)] for h in (False, True)}
                table("test v2 + test v3", D, both, RB, N[sets[0][0]] + N[sets[1][0]], D["vid"][both])
    P(f"\n{time.time() - t0:.0f}s total")
    (OUT / f"{MODE}.txt").write_text("\n".join(out) + "\n", encoding="utf-8")
