"""Candidate list by enumeration instead of the transformer's own top 10 (11/10, cand_recall.py / wall_recall.py).

Per test v2 row:
  1. holds: every single-limb move to a known hold point, ordered by the transformer's score for (limb, hold),
     same-limb duplicates within knn.HIT dropped, backtracking moves last (knn.back_last): the first NH;
  2. wall: for the feet, wall grid points with no hold nearby, ordered by where the transformer wants that foot
     (any contact type), neighbours suppressed: the first NW;
  3. what enumeration cannot make, taken from the transformer's top 10 as it is: air, multi-limb and its own wall moves.
Same format as run/tf_misses/cands.pkl ({row: [(moved, targets, contacts)]}), written to run/enum/tf_misses/cands.pkl so
eff_rank.py can run on it from run/enum without touching the default files:
  (from run/, R = <repo>, needs torch)  PYTHONPATH=$R/src python $R/experiments/1111_efficiency-from-data/cands_enum.py
  (from run/enum)                       python $R/src/eff_rank.py      -> run/enum/eff_rank.txt
run/enum needs its own copy of what knn.load reads: moves.npz, moves.csv, test_videos.txt, test_v2_videos.txt,
test_v2_excluded.txt, holds_route.json, holds_route_regions.json, and out/ (a link to run/out is enough).
"""
import os, pickle, pathlib, numpy as np
import knn, tf_curve as T
import wall_recall as W

D = W.D
NH, NW = int(os.environ.get("NH", 20)), int(os.environ.get("NW", 5))


def cand(i, rec):
    _, k, l, p = rec; t, ct = D["ea"][i].copy(), D["ca"][i].copy(); t[l], ct[l] = p, (0 if k == "h" else 1)
    return np.eye(4, dtype=bool)[l], t, ct


if __name__ == "__main__":
    te = np.where(D["test"])[0]; tr = np.where(np.isin(D["vid"], np.unique(D["vid"][D["train"]])))[0]
    L, tf10 = W.lists(T.train(D, tr, seed=0), te); out = {}
    for k, i in enumerate(te):
        holds = knn.back_last([cand(i, r) for r in L["holds, hold-typed score"][k]], D["back"][i])[:NH]
        wall = [cand(i, r) for r in L["wall only, any-contact, feet"][k][:NW]]
        extra = [c for c in tf10[k] if not (c[0].sum() == 1 and c[2][c[0].argmax()] == 0)]
        out[i] = knn.dedupe(holds + wall + extra, 999)
    p = pathlib.Path("enum/tf_misses"); p.mkdir(parents=True, exist_ok=True); pickle.dump(out, open(p / "cands.pkl", "wb"))
    r = np.array([T.rank_split(D, i, out[i]) for i in te]); r0 = np.array([T.rank_split(D, i, c) for i, c in zip(te, tf10)])
    print(f"{len(te)} test rows, holds {NH} + wall {NW} + transformer extras: {np.mean([len(c) for c in out.values()]):.1f} candidates per row "
          f"(transformer top 10: {np.mean([len(c) for c in tf10]):.1f})")
    for name, x in (("transformer top 10", r0), ("enumerated list", r)):
        print(f"  {name:20s} real move in the list (split, tf_curve.rank_split): " + "  ".join(f"@{n} {(x < n).mean():.3f}" for n in (1, 3, 5, 10, 20)) + f"  all {np.isfinite(x).mean():.3f}")
