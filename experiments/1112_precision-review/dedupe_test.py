"""Candidates that go to the same hold twice: merge them by hold, and what that does to recall (11/12).

Found while judging the precision cards: two of the first three picks were often the same move. Holds are stored as
click points (touched holds 1.8 points a hold, problem holds 1.2), a hold is 0.41 arm long (median), and knn.dedupe
only merges targets within knn.HIT (0.15 arm), so two points on one hold stay two candidates and fill two of the
ten places. The same 0.15 arm is the hit rule, so a candidate on the right hold but at another of its points counts
as a miss.
Merging tested (same limbs; a later candidate is dropped when it repeats an earlier one):
  0.15 arm (now) | wider radius 0.2 / 0.3 / 0.4 arm | same hold region (holds_route_regions.json; a target off every
  region falls back to 0.15 arm). Radius is the crude version: the nearest other hold is 0.27 arm away for 10% of holds.
Scored two ways (test v2, split rule, the net in use = trained on the touched holds, seed 0):
  point rule  = tf_curve.rank_split, as every number so far (target within 0.15 arm of the clicked point)
  hold rule   = also right when the target is on the same hold region as the clicked point
Both hold conditions: the holds the climber touched (easy) and every clicked hold of the problem (realistic, HOLDS_ALL).
Input (in run/): what knn.load reads (holds_route_regions.json for the regions).
Usage (from run/, R = <repo>, needs torch): PYTHONPATH=$R/src python $R/experiments/1112_precision-review/dedupe_test.py  -> run/dedupe_test.txt
"""
import os, numpy as np

if __name__ == "__main__":
    import knn, tf_curve as T
    out = []
    def P(*a):
        s = " ".join(str(x) for x in a); print(s, flush=True); out.append(s)
    os.environ.pop("HOLDS_ALL", None); D0 = knn.load(); os.environ["HOLDS_ALL"] = "1"; D1 = knn.load(); del os.environ["HOLDS_ALL"]
    te = np.where(D0["test"])[0]; tr = np.where(np.isin(D0["vid"], np.unique(D0["vid"][D0["train"]])))[0]; net = T.train(D0, tr, seed=0)
    REG = D0["regions"]; assert all(REG[i] is not None for i in te); wh = {}

    def hold(i, p):
        """Index of the hold region of row i that point p is on (-1: none); cached."""
        k = (int(i), round(float(p[0]), 4), round(float(p[1]), 4))
        if k not in wh: wh[k] = knn.which_hold(p, REG[i])
        return wh[k]

    def same_spot(i, a, b, rad, region):
        if np.linalg.norm(a - b) < rad: return True
        return region and hold(i, a) >= 0 and hold(i, a) == hold(i, b)

    def dedupe(rad, region):
        def f(cands, k, i):
            res = []
            for mv, tgt, ct in cands:
                if any((mv == m2).all() and all(same_spot(i, tgt[l], t2[l], rad, region) for l in np.where(mv)[0]) for m2, t2, _ in res): continue
                res.append((mv, tgt, ct))
                if len(res) == k: break
            return res
        return f

    def rank(D, i, cands, region):
        """tf_curve.rank_split; region=True: a target on the same hold region as the clicked point is right too."""
        true = np.where(D["mv"][i])[0]; ok = lambda l, t: same_spot(i, t, D["eb"][i][l], knn.HIT, region)
        for n, (mv, tgt, ct) in enumerate(cands):
            if (mv == D["mv"][i]).all() and all(ok(l, tgt[l]) for l in true): return n
            if mv.sum() == 1 and len(true) > 1:
                l = int(np.where(mv)[0][0])
                if l in true and ok(l, tgt[l]): return n
        return np.inf

    def twice(i, cands):
        """Among the first 3: pairs of candidates that move the same limbs to the same hold regions."""
        c = cands[:3]; return sum((a[0] == b[0]).all() and all(same_spot(i, a[1][l], b[1][l], knn.HIT, True) for l in np.where(a[0])[0]) for n, a in enumerate(c) for b in c[n + 1:])

    eqc = lambda c, c2: len(c) == len(c2) and all((a[1] == b[1]).all() for a, b in zip(c, c2))
    for i in te[:40]:                                     # self-check: the hooks are tf_cands' own two rules
        os.environ["DEDUPE"] = "point"; c = T.tf_cands(net, D0, [i])[0]; del os.environ["DEDUPE"]
        assert eqc(c, T.tf_cands(net, D0, [i], dedupe(knn.HIT, False))[0])              # DEDUPE=point: the rule up to 11/11
        assert eqc(T.tf_cands(net, D0, [i])[0], T.tf_cands(net, D0, [i], dedupe(knn.HIT, True))[0])   # default since 11/12: one candidate a hold
    VAR = [("0.15 arm (now)", knn.HIT, False), ("0.2 arm", 0.2, False), ("0.3 arm", 0.3, False), ("0.4 arm", 0.4, False), ("same hold region", knn.HIT, True)]
    fmt = lambda r: "  ".join(f"@{k} {(r < k).mean():.3f}" for k in (1, 3, 5, 10))
    P(f"test v2 {len(te)} rows, net in use (touched holds, seed 0); hold regions a row median {np.median([len(REG[i]) for i in te]):.0f}; "
      f"region longest side median {np.median([np.ptp(q, 0).max() for i in te[::10] for q in REG[i]]):.2f} arm")
    for cond, D in (("holds the climber touched (easy)", D0), ("every hold of the problem (realistic)", D1)):
        P(f"\n{cond}: hold points a row median {np.median([len(D['holds'][i]) for i in te]):.0f}")
        P(f"  {'merge candidates within':26s}{'point rule (as so far)':46s}{'hold rule (same hold counts)':46s}cands a row   same hold twice in the first 3 (rows)")
        for name, rad, reg in VAR:
            C = T.tf_cands(net, D, te, dedupe(rad, reg))
            rp = np.array([rank(D, i, c, False) for i, c in zip(te, C)]); rh = np.array([rank(D, i, c, True) for i, c in zip(te, C)])
            tw = np.array([twice(i, c) for i, c in zip(te, C)])
            P(f"  {name:26s}{fmt(rp):46s}{fmt(rh):46s}{np.mean([len(c) for c in C]):6.1f}        {(tw > 0).mean():.3f}")
        k0 = np.array([T.kind(D, i) for i in te])
        for name, rad, reg in (VAR[0], VAR[-1]):
            C = T.tf_cands(net, D, te, dedupe(rad, reg)); rh = np.array([rank(D, i, c, True) for i, c in zip(te, C)])
            P(f"  hold rule @10 by kind, {name}: " + "  ".join(f"{k} {(rh[k0 == k] < 10).mean():.3f} ({int((k0 == k).sum())})" for k in ("single -> hold", "multi-limb", "single -> wall", "single -> air")))
    open("dedupe_test.txt", "w", encoding="utf-8").write("\n".join(out) + "\n")
