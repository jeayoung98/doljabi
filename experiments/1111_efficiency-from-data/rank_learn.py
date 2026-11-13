"""Learn the order of the candidate list from what climbers chose, instead of a hand-set efficiency formula (11/10).

eff_rank.py orders candidates by cost = (BASE + hand load) / progress. On the enumerated list (cands_enum.py, 20 hold
candidates a row) that formula puts the longest reach first (first pick 2.2 arm, real moves 0.9). Here the trade-off
is fitted: a conditional logit over the hold candidates of a stance (one weight per feature, softmax over the
candidates, the move the climber made should win).
  features: transformer score (log, relative to the row's best), hand load (coarse_check.effort), no static balance,
            progress toward the top, move length and its square, foot move, progress x foot, length x foot.
  variants: score only | physics only (no transformer score) | score + load + progress | all.
Train rows get their candidates and scores from nets that did not see their video (FOLDS-fold over train videos);
test v2 rows from the net trained on all train videos, as cands_enum.py. Vetoed candidates are dropped.
What this can and cannot show: it learns what people choose given the physics numbers, so it tells whether load and
progress explain their choice beyond the transformer score. It does not prove a pick is more efficient than the real move.
Input (in run/): what knn.load reads; the report also reads enum/eff_feats.pkl when it is there (eff_feats.py).
Usage (from run/, R = <repo>, needs torch), X = $R/experiments/1111_efficiency-from-data/rank_learn.py:
  PYTHONPATH=$R/src python $X feats   (nets + physics, ~15 min) -> enum/rank_feats.pkl
  PYTHONPATH=$R/src python $X         (fit + report, seconds)   -> enum/rank_learn.txt
"""
import os, sys, time, pickle, multiprocessing, numpy as np
import eff_rank as E

D, NH, FOLDS, FE = E.D, 20, 5, "enum/rank_feats.pkl"
NAMES = ["transformer score", "hand load", "no static balance", "progress to top", "move length", "move length^2",
         "foot move", "progress x foot", "length x foot"]
V1 = list(range(1, 9))
VARIANTS = {"score only": [0], "physics v1": V1, "score + load + progress": [0, 1, 2, 3], "score + physics v1": list(range(9))}
# with enum/eff_feats.pkl (eff_feats.py): columns 9..21 = eff_feats.NAMES, 22 = "release not static"
VARIANTS2 = {"v1 + loads, body shift, room": V1 + [9, 10, 11, 12, 13, 22], "v1 + posture": V1 + [14, 15, 16, 17, 18],
             "v1 + what comes next": V1 + [19, 20, 21], "physics v2 (v1 + all new)": list(range(1, 23)), "score + physics v2": list(range(23))}


def jobs():
    """[(rows a net is trained on, rows it makes candidates for)]: all train videos -> test v2, then FOLDS-fold over train videos."""
    ok = np.array([(D["ca"][i] < 3).all() and (D["cb"][i] < 3).all() and D["mv"][i].any() for i in range(len(D["vid"]))])
    trv = np.unique(D["vid"][D["train"]]); fold = dict(zip(np.random.default_rng(0).permutation(trv), np.arange(len(trv)) % FOLDS))
    out = [(np.where(np.isin(D["vid"], trv))[0], np.where(D["test"] & ok)[0])]
    for f in range(FOLDS):
        out.append((np.where(np.isin(D["vid"], [v for v in trv if fold[v] != f]))[0],
                    np.array([i for i in np.where(D["train"] & ok)[0] if fold[D["vid"][i]] == f])))
    return out


def feats():
    import tf_curve as T, wall_recall as W            # torch: not needed by the pool workers
    from cands_enum import cand
    t0 = time.time(); C, S, J = {}, {}, jobs()
    for tr, q in J:
        L, _ = W.lists(T.train(W.D, tr, seed=0), q)
        for k, i in enumerate(q):
            recs = L["holds, hold-typed score"][k][:NH]
            C[int(i)] = [cand(i, r) for r in recs]; S[int(i)] = np.array([r[0] for r in recs])
        print(f"net on {len(tr)} rows -> candidates for {len(q)} rows, {time.time() - t0:.0f}s", flush=True)
    with multiprocessing.Pool(int(os.environ.get("NPROC", 10))) as pool:
        res = pool.map(E.row, [(i, C[i]) for i in C], chunksize=4)
    pickle.dump(dict(C=C, S=S, res={i: (real, out) for i, real, out in res}, test=set(map(int, J[0][1]))), open(FE, "wb"))
    print(f"physics done, {len(C)} rows, {time.time() - t0:.0f}s", flush=True)


def fit():
    import torch, tf_curve as T
    P = pickle.load(open(FE, "rb")); C, S, res = P["C"], P["S"], P["res"]
    EF = pickle.load(open("enum/eff_feats.pkl", "rb")) if os.path.exists("enum/eff_feats.pkl") else None
    names, variants = list(NAMES), dict(VARIANTS)
    if EF is not None:
        import eff_feats
        names += eff_feats.NAMES + ["release not static"]; variants.update(VARIANTS2)

    def row(i):
        """(kept candidate indices, features (n, 9), positives (n,)) for the candidates that pass the veto."""
        real, out = res[i]; keep = [k for k, x in enumerate(out) if x["ok"]]; X = []
        for k in keep:
            mv, tgt, ct = C[i][k]; l = int(mv.argmax()); x = out[k]; ln = float(np.linalg.norm(tgt[l] - D["ea"][i][l])); ft = float(l >= 2)
            e = x["effort"]; inf = float(not np.isfinite(e))
            X.append([np.log(S[i][k] + 1e-6) - np.log(S[i].max() + 1e-6), 0.0 if inf else min(e, 1.0), inf, x["progress"], ln, ln * ln, ft, x["progress"] * ft, ln * ft])
        X = np.array(X, np.float32).reshape(len(keep), 9)
        if EF is not None:                                # inf release load (no static balance once the limb is off) -> 0 + its own flag
            x = EF[i][keep].astype(np.float32); flag = ~np.isfinite(x[:, :1]); x[~np.isfinite(x)] = 0
            x[:, :2] = np.clip(x[:, :2], 0, 1.5)          # loads far over the cap (std 9 unclipped) are all just "too hard"
            X = np.hstack([X, x, flag.astype(np.float32)])
        return keep, X, np.array([T.rank_split(D, i, [C[i][k]]) == 0 for k in keep], bool)

    R = {i: row(i) for i in C}; te = sorted(P["test"]); tr = [i for i in sorted(C) if i not in P["test"] and R[i][2].any()]
    allX = np.concatenate([R[i][1] for i in tr]); mu, sd = allX.mean(0), allX.std(0) + 1e-6
    m = max(len(R[i][0]) for i in tr)
    Xp = torch.zeros(len(tr), m, len(names)); mask = torch.zeros(len(tr), m, dtype=torch.bool); pos = torch.zeros(len(tr), m, dtype=torch.bool)
    for r, i in enumerate(tr):
        k = len(R[i][0]); Xp[r, :k] = torch.as_tensor((R[i][1] - mu) / sd); mask[r, :k] = True; pos[r, :k] = torch.as_tensor(R[i][2])

    def train(cols):
        w = torch.zeros(len(cols), requires_grad=True); opt = torch.optim.LBFGS([w], max_iter=200)

        def loss():
            opt.zero_grad(); z = (Xp[..., cols] @ w).masked_fill(~mask, -1e9)
            l = (torch.logsumexp(z, 1) - torch.logsumexp(z.masked_fill(~pos, -1e9), 1)).mean() + 1e-3 * (w ** 2).sum()
            l.backward(); return l
        opt.step(loss); return w.detach().numpy()

    def report(name, order):
        """order(i) -> kept candidate indices, best first."""
        rk, v, pr, ln = [], [], [], []
        for i in te:
            keep, X, p = R[i]; o = order(i); real, out = res[i]
            rk.append(next((n for n, k in enumerate(o) if p[keep.index(k)]), np.inf))
            if o: x = out[o[0]]; v.append(E.versus(x, real)); pr.append(x["progress"]); ln.append(X[keep.index(o[0])][4])
        rk = np.array(rk)
        return (f"  {name:34s} real move " + " ".join(f"@{k} {np.mean(rk < k):.3f}" for k in (1, 3, 5, 10)) +
                f" | first pick: easier {np.mean([a == 'easier' for a, _ in v]):.2f} similar {np.mean([a == 'similar' for a, _ in v]):.2f} "
                f"harder {np.mean([a == 'harder' for a, _ in v]):.2f}, as far {np.mean([b for _, b in v]):.2f}, "
                f"progress {np.median(pr):.2f}, length {np.median(ln):.2f} arm")

    def formula(i, first=None):
        keep, out = R[i][0], res[i][1]; pool = [k for k in keep if first is None or k < first]
        return sorted(pool, key=lambda k: (E.cost(out[k]) if out[k]["progress"] >= E.P_MIN else np.inf, k)) + [k for k in keep if k not in pool]

    real_len = np.median([np.linalg.norm((D["eb"][i] - D["ea"][i])[D["mv"][i]], axis=1).max() for i in te])
    out = [f"train {len(tr)} rows (real move among the {NH} hold candidates), test v2 {len(te)} rows; real move: progress median "
           f"{np.median([res[i][0]['progress'] for i in te]):.2f}, length median {real_len:.2f} arm", "",
           "order of the hold candidates on test v2 (split scoring):",
           report("transformer score", lambda i: R[i][0]), report("efficiency formula, all 20", formula),
           report("efficiency formula, first 5", lambda i: formula(i, 5))]
    W = {}
    for name, cols in variants.items():
        W[name] = train(cols)
        out.append(report("learned: " + name, lambda i, c=cols, w=W[name]: [R[i][0][k] for k in np.argsort(-(((R[i][1] - mu) / sd)[:, c] @ w), kind="stable")]))
    out += ["", "learned weights (effect of one standard deviation on the score; + = chosen more often). std of each feature in brackets"]
    for name, cols in variants.items():
        out.append(f"  {name}: " + ", ".join(f"{names[c]} {w:+.2f} [{sd[c]:.2f}]" for c, w in zip(cols, W[name])))
    txt = "\n".join(out); print(txt); open("enum/rank_learn.txt", "w", encoding="utf-8").write(txt + "\n")


if __name__ == "__main__":
    feats() if sys.argv[1:] == ["feats"] else fit()
