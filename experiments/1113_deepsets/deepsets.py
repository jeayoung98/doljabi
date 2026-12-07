"""What does attention add to the candidate model? Transformer vs DeepSets, everything else the same (11/13, S15P31A203-440).

hold_ablation.py (439): without hold tokens the net loses 0.09 of recall@10 (all holds of the problem), so the hold
tokens matter. Is that gain attention (every token picks which other tokens to read), or is a summary of the hold set
enough? Three models on the same rows:
  transformer : tf_curve.Net as it is
  deepsets    : tf_curve.Net with only the encoder replaced (DeepNet below). No operation between two tokens: every
                token is updated from its own state and one context vector, the same for all tokens of the row.
                context = the 4 limb tokens side by side (fixed order, so nothing about the limbs is averaged away),
                mean and max of phi(hold tokens) (masked), mean of phi(hypothesis tokens). 3 layers, like the encoder.
                It is given every chance: max pooling beside the mean, and more parameters than the transformer.
  no-hold     : the transformer trained and run with every hold token masked (439's ablation) = the floor.
The same embeddings, 20 hypothesis tokens, output head, loss (tf_curve.hyp_loss), augmentation, steps, optimiser and
post-processing (knn.snap with the real holds, one candidate a hold, back_last) for all three.
Rows, folds, scoring and the two hold conditions are those of hold_ablation.py: NOT test v2; train videos with a
problem group, 5 folds by problem; hold rule and point rule; bootstrap over problems for the differences.
SEEDS nets per fold for transformer and deepsets (a row's hit is the mean over the seeds), one for no-hold.
"recovered" = (deepsets - no-hold) / (transformer - no-hold): the share of the hold tokens' gain kept without attention.
Input (in run/): what knn.load reads, problems.json.
Usage (from run/, R = <repo>, needs torch; about 40 min on a GPU): PYTHONPATH=$R/src [STEPS=4000] [FOLDS=5] [SEEDS=2] python $R/experiments/1113_deepsets/deepsets.py
  -> run/deepsets.txt
CPU: pinned to cores 16-21 like eff_rank.py; AFFINITY=0 turns the pin off.
"""
import os, csv, json, time, numpy as np

FOLDS, SEEDS, KS = int(os.environ.get("FOLDS", 5)), int(os.environ.get("SEEDS", 2)), (1, 3, 10)

if __name__ == "__main__":
    if os.environ.get("AFFINITY") != "0" and os.name == "nt":            # as eff_rank.py: keep the laptop under 80%
        import ctypes
        k32 = ctypes.WinDLL("kernel32"); k32.GetCurrentProcess.restype = ctypes.c_void_p
        k32.SetProcessAffinityMask.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
        k32.SetProcessAffinityMask(k32.GetCurrentProcess(), (1 << 22) - (1 << 16))
    import torch, torch.nn as nn, torch.nn.functional as F, knn, tf_curve as T
    out = []
    def P(*a):
        s = " ".join(str(x) for x in a); print(s, flush=True); out.append(s)

    class DeepNet(T.Net):
        def __init__(s):
            super().__init__(); del s.enc; d = T.DIM; L = range(T.LAYERS)
            s.norm = nn.ModuleList(nn.LayerNorm(d) for _ in L)
            s.phi = nn.ModuleList(nn.Sequential(nn.Linear(d, d), nn.ReLU()) for _ in L)
            s.ctx = nn.ModuleList(nn.Linear(7 * d, d) for _ in L)                       # 4 limbs + hold mean + hold max + hypothesis mean
            s.ff = nn.ModuleList(nn.Sequential(nn.Linear(d, 4 * d), nn.ReLU(), nn.Dropout(0.1), nn.Linear(4 * d, d), nn.Dropout(0.1)) for _ in L)

        def forward(s, b):
            n, K = b["ea"].shape[0], T.K; c = b["ea"].mean(1, keepdim=True)              # the embedding lines are tf_curve.Net.forward's
            limb = s.limb_in(torch.cat([b["ea"] - c, F.one_hot(b["ca"].clamp(0, 3), 4).float()], -1)) + s.limb_id
            x = torch.cat([s.hyp.expand(n, -1, -1), limb, s.hold_in(b["H"] - c) + s.hold_tag], 1)
            keep = (~b["M"]).float()[..., None]; cnt = keep.sum(1)
            for norm, phi, ctx, ff in zip(s.norm, s.phi, s.ctx, s.ff):
                h = norm(x); p = phi(h); ho = p[:, K + 4:]
                hmax = torch.where(cnt > 0, ho.masked_fill(b["M"][..., None], -1e9).max(1).values, torch.zeros_like(cnt))
                g = ctx(torch.cat([h[:, K:K + 4].reshape(n, -1), (ho * keep).sum(1) / cnt.clamp(min=1), hmax, p[:, :K].mean(1)], -1))
                x = x + ff(h + g[:, None])
            o = s.head(x[:, :K])
            return o[..., :4], o[..., 4:12].view(n, K, 4, 2), o[..., 12:24].view(n, K, 4, 3), o[..., 24]

    Net0, tensors0, MASK = T.Net, T.tensors, [False]
    def tensors(D, idx):
        b = tensors0(D, idx)
        if MASK[0]: b["M"][:] = True
        return b
    T.tensors = tensors
    D0 = knn.load()
    # self-check: deepsets ignores the order of the hold tokens and the content of masked ones, and no token reads another
    # token except through the pooled context (changing one hold changes every output only via the pool: covered by the first two)
    torch.manual_seed(0); net = DeepNet().to(T.dev).eval(); b = tensors0(D0, np.arange(8)); perm = torch.randperm(T.HMAX, device=T.dev)
    with torch.no_grad():
        o1 = net(b)[1]; o2 = net({**b, "H": b["H"][:, perm], "M": b["M"][:, perm]})[1]
        o3 = net({**b, "H": torch.where(b["M"][..., None], b["H"] + 5.0, b["H"])})[1]
    assert torch.allclose(o1, o2, atol=1e-4) and torch.allclose(o1, o3, atol=1e-4), "DeepNet is not a set function of the unmasked holds"
    npar = lambda m: sum(p.numel() for p in m.parameters())
    P(f"parameters: transformer {npar(Net0())}, deepsets {npar(DeepNet())}")

    Tn = os.environ.get("MOVES", "moves"); d = np.load(Tn + ".npz"); ok = knn.ok_rows(d)             # rows and folds exactly as hold_ablation.py
    mt = np.array([r["move_type"] for r in csv.DictReader(open(Tn + ".csv", encoding="utf-8"))])[ok]
    PJ = json.load(open("problems.json", encoding="utf-8"))["videos"]
    prob = np.array([PJ[v]["problem"] if v in PJ else "" for v in D0["vid"]])
    use = D0["train"] & (prob != ""); probs = np.unique(prob[use])
    fold_of = {p: k % 5 for k, p in enumerate(np.random.default_rng(0).permutation(probs))}
    fold = np.array([fold_of.get(p, -1) for p in prob]); scored = use & (mt != "prep") & D0["mv"].any(1)
    P(f"rows: {use.sum()} train rows with a problem group ({len(set(D0['vid'][use]))} videos, {len(probs)} problems), {scored.sum()} scored; test v2 is not read")
    P(f"5 folds by problem, {FOLDS} run, {SEEDS} seeds a fold for transformer and deepsets (seed = fold + 100 * s), 1 for no-hold; {T.STEPS} steps, K={T.K}\n")

    def run(D, tr, te, cls, seed, mask):
        T.Net, MASK[0] = cls, mask
        try: return T.tf_cands(T.train(D, tr, seed=seed), D, te)
        finally: T.Net, MASK[0] = Net0, False

    MODELS = ("transformer", "deepsets", "no-hold"); t0 = time.time()
    for cond in ("touched", "all"):
        if cond == "all": os.environ["HOLDS_ALL"] = "1"
        D = knn.load(); os.environ.pop("HOLDS_ALL", None)
        rows = []; R = {m: {h: [] for h in (False, True)} for m in MODELS}; N = {m: [] for m in MODELS}      # R[m][rule]: per fold (seeds, rows)
        for f in range(FOLDS):
            tr = np.where(use & (fold != f))[0]; te = np.where(scored & (fold == f))[0]; rows += list(te)
            for m, cls, mask, ns in (("transformer", Net0, False, SEEDS), ("deepsets", DeepNet, False, SEEDS), ("no-hold", Net0, True, 1)):
                C = [run(D, tr, te, cls, f + 100 * s, mask) for s in range(ns)]
                N[m] += [len(c) for c in C[0]]
                for h in (False, True): R[m][h].append(np.array([[T.rank_split(D, i, c, hold=h) for i, c in zip(te, Cs)] for Cs in C]))
            print(f"{cond} fold {f}: train {len(tr)} rows, scored {len(te)}, {time.time() - t0:.0f}s", flush=True)
        rows = np.array(rows); fr = fold[rows]
        hit = lambda m, h, k: np.concatenate([(r < k).mean(0) for r in R[m][h]])            # per row, mean over the seeds
        P(f"== holds = {cond} (median {np.median([len(D['holds'][i]) for i in rows]):.0f} hold points a row), {len(rows)} scored rows ==")
        P(f"  {'':12s}{'hold rule @1 / @3 / @10':>28s}{'point rule @1 / @3 / @10':>28s}{'candidates':>12s}   @10 (hold rule) per fold | per seed, all folds")
        for m in MODELS:
            fm = lambda h: " / ".join(f"{hit(m, h, k).mean():.3f}" for k in KS)
            seeds = " ".join(f"{np.concatenate([(r[s] < 10) for r in R[m][True]]).mean():.3f}" for s in range(len(R[m][True][0])))
            P(f"  {m:12s}{fm(True):>28s}{fm(False):>28s}{np.mean(N[m]):12.1f}   " + " ".join(f"{hit(m, True, 10)[fr == f].mean():.3f}" for f in range(FOLDS)) + " | " + seeds)
        pr = prob[rows]; up = np.unique(pr); g = [np.where(pr == p)[0] for p in up]; rng = np.random.default_rng(0)
        draws = [np.concatenate([g[j] for j in rng.integers(0, len(up), len(up))]) for _ in range(1000)]
        ci = lambda v: "({:+.3f} to {:+.3f})".format(*np.percentile(v, [2.5, 97.5]))
        P(f"  differences, hold rule (95% interval, bootstrap over {len(up)} problems)")
        for a, b_ in (("deepsets", "transformer"), ("deepsets", "no-hold"), ("transformer", "no-hold")):
            P(f"    {a + ' - ' + b_:26s}" + "   ".join(f"@{k} {(hit(a, True, k) - hit(b_, True, k)).mean():+.3f} {ci([(hit(a, True, k) - hit(b_, True, k))[x].mean() for x in draws])}" for k in KS))
        rec = lambda k, x=slice(None): (hit("deepsets", True, k)[x].mean() - hit("no-hold", True, k)[x].mean()) / (hit("transformer", True, k)[x].mean() - hit("no-hold", True, k)[x].mean())
        P("    share of the hold tokens' gain that deepsets keeps: " + "   ".join("@{} {:.2f} ({:.2f} to {:.2f})".format(k, rec(k), *np.percentile([rec(k, x) for x in draws], [2.5, 97.5])) for k in KS))
        kinds = np.array([T.kind(D, i) for i in rows])
        P("  by kind of move, @1 / @3 / @10 (hold rule): " + ", ".join(MODELS))
        for kd in ("single -> hold", "single -> wall", "single -> air", "multi-limb"):
            s = kinds == kd
            if s.any(): P(f"    {kd:15s}{s.sum():5d} rows   " + "   ".join(" / ".join(f"{hit(m, True, k)[s].mean():.3f}" for k in KS) for m in MODELS))
        P("")
    P(f"{time.time() - t0:.0f}s total")
    open("deepsets.txt", "w", encoding="utf-8").write("\n".join(out) + "\n")
