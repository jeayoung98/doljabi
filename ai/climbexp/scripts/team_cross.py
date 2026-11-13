"""Cross check (11/12): our step model (route_feet's B, listwise MLP over (limb, hold) pairs, geometry only) trained and
tested on the teammate's human labels (label_pose moves.npz via their knn.load, read-only; run in a copy of their run dir).

Their rows: A limb ends (clicked, else pose), A contacts (0 hold, 1 wall, 2 air, 3 unknown), moved limbs, B limb ends,
COM-of-A frame in arm units. Candidates (--holds): touched = the attempt's clicked hold points (the answer is always
inside, their "optimistic" set), route = the problem's holds clicked on a clean frame (holds_route.json).
Candidates within HIT of each other are merged (--no-dedupe keeps them). Pairs: 4 limbs x candidates, each limb's own hold (nearest candidate within HIT of a limb on a hold) left out.
Features per pair (our b_rows without size / confidence / colour, which their table lacks): limb one-hot, offset and
distance from the limb, the limb's free flag, offsets from the 3 other limbs with their free flags; --pose adds the
limb's offset from the body centre. Training: every moved limb of every train row whose arrival is a hold within HIT
of a candidate; split = their test v2 (knn.load D["train"] / D["test"], prep rows not scored).
Scored like their 'single -> hold': rows with one moved limb arriving on a hold; hit@k = a pair of the true limb whose
hold lies within HIT of the true B end ranks in the top k (no such candidate = miss). Also 'any moved limb' over every
test row with a hold arrival, our limb accuracy (argmax of the summed pair probabilities), nearest first and random.
Usage (server): cd <copy>/run && python <repo>/scripts/team_cross.py --team <copy> [--holds touched|route] [--pose]
"""
import argparse
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import torch

from nextmove_holdmodel import fit, pack, scores_of


def dedupe(c: np.ndarray, hit: float) -> np.ndarray:
    """Clicked hold points merged greedily within hit (the same hold clicked on several rows), as their candidates
    are snapped and de-duplicated."""
    out = []
    for q in c:
        if not out or np.linalg.norm(np.array(out) - q, axis=1).min() > hit:
            out.append(q)
    return np.array(out)


def rows_of(D, n, cands, hit, pose):
    """(pairs x F features, pair limb, pair candidate index) for row n, own holds left out."""
    pos = D["ea"][n] * [1, -1]
    c = cands * [1, -1]
    free = D["ca"][n] != 0
    own = [int(np.argmin(np.linalg.norm(c - pos[j], axis=1))) if not free[j] and len(c) and
           np.linalg.norm(c - pos[j], axis=1).min() <= hit else -1 for j in range(4)]
    feats, lj, kj = [], [], []
    for l in range(4):
        for k in range(len(c)):
            if k == own[l]:
                continue
            d = c[k] - pos[l]
            others = [np.r_[(c[k] - pos[j]) * (not free[j]), float(free[j])] for j in range(4) if j != l]
            f = np.r_[np.eye(4)[l], d, np.linalg.norm(d), float(free[l]), np.concatenate(others)]
            if pose:
                f = np.r_[f, pos[l]]  # the origin is the body centre of A
            feats.append(f); lj.append(l); kj.append(k)
    return np.array(feats, np.float32), np.array(lj), np.array(kj)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--team", type=Path, required=True, help="copy of the teammate's label_pose folder (knn.py inside)")
    ap.add_argument("--holds", choices=["touched", "route"], default="touched")
    ap.add_argument("--pose", action="store_true")
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--no-dedupe", action="store_true", help="keep every clicked point as a candidate")
    ap.add_argument("--save", type=Path, help="11/13: npz of single-row ranks, top-5 confidence and pooled pair scores per seed (ROC plots)")
    a = ap.parse_args()
    sys.path.insert(0, str(a.team))
    import knn
    D = knn.load()
    hit = knn.HIT
    cand = D["holds"] if a.holds == "touched" else D["route"]
    mt = D.get("mt")
    n_rows = len(D["vid"])
    train_x, train_t, test = [], [], []
    for n in range(n_rows):
        c = cand[n]
        if c is None or len(c) == 0:
            continue
        if not a.no_dedupe:
            c = dedupe(np.asarray(c, float), hit)
        moved = np.where(D["mv"][n])[0]
        on_hold = [l for l in moved if D["cb"][n][l] == 0]
        if not on_hold:
            continue
        x, lj, kj = rows_of(D, n, np.asarray(c, float), hit, a.pose)
        if not len(x):
            continue
        cd = np.asarray(c, float)
        true = {l: np.where((lj == l) & (np.linalg.norm(cd[kj] - D["eb"][n][l], axis=1) <= hit))[0] for l in on_hold}
        if D["train"][n]:
            for l, t in true.items():
                if len(t):  # the candidate nearest the true end
                    best = t[np.argmin(np.linalg.norm(cd[kj[t]] - D["eb"][n][l], axis=1))]
                    train_x.append(x); train_t.append(int(best))
        elif D["test"][n]:
            dist = np.linalg.norm(cd[kj] - D["ea"][n][lj], axis=1)
            test.append((n, x, lj, true, len(moved) == 1, dist))
    X, M = pack(train_x, "cpu")
    T = torch.tensor(train_t)
    rows = X[M]
    mu, sd = rows.mean(0), rows.std(0) + 1e-9
    print(f"{a.holds} holds{' + pose' if a.pose else ''}: train {len(train_x)} (limb, row) targets, test {len(test)} rows "
          f"({sum(t[4] for t in test)} single limb -> hold); median pairs per test row {np.median([len(t[1]) for t in test]):.0f}")
    res = {k: [] for k in ("single", "any", "limb", "near", "rand")}
    saved = {}
    for seed in range(a.seeds):
        model = fit(((X - mu) / sd).masked_fill(~M[..., None], 0), M, T, False, a.epochs, seed)
        single, anyl, limb_ok = [], [], []
        for n, x, lj, true, one, dist in test:
            z = (torch.from_numpy(x) - mu) / sd
            with torch.no_grad():
                p = scores_of(model, z[None], torch.ones(1, len(z), dtype=torch.bool))[0].log_softmax(0).numpy()
            ranks = {l: (1 + (p > p[t].max()).sum()) if len(t) else np.inf for l, t in true.items()}
            best = min(ranks.values())
            anyl.append(best)
            lp = np.array([np.logaddexp.reduce(p[lj == j]) if (lj == j).any() else -np.inf for j in range(4)])
            if one:
                single.append(best)
                pe = np.sort(np.exp(p))[::-1]
                l1, t1 = next(iter(true.items()))
                y = np.zeros(len(p), bool); y[t1] = True
                for kk in (3, 5, 10):
                    saved.setdefault(f"conf{kk}_s{seed}", []).append(pe[:kk].sum())
                saved.setdefault(f"p_s{seed}", []).append(p); saved.setdefault(f"y_s{seed}", []).append(y)
                limb_ok.append(int(np.argmax(lp)) == list(true)[0])
                if seed == 0:
                    l, t = next(iter(true.items()))
                    res["near"].append((1 + (dist < dist[t].min()).sum()) if len(t) else np.inf)
                    res["rand"].append(len(p))
        res["single"].append(np.array(single)); res["any"].append(np.array(anyl)); res["limb"].append(np.mean(limb_ok))
        saved[f"rank_s{seed}"] = np.array(single, float)
    if a.save:
        np.savez_compressed(a.save, **{k: (np.concatenate(v) if isinstance(v, list) and v and isinstance(v[0], np.ndarray) else np.asarray(v))
                                      for k, v in saved.items()})
    fmt = lambda rs: " ".join(f"@{k} {np.mean([np.mean(r <= k) for r in rs]):.3f}±{np.std([np.mean(r <= k) for r in rs]):.3f}"
                              for k in (1, 3, 5, 10, 20))
    print(f"  single limb -> hold (our model, {a.seeds} seeds): {fmt(res['single'])}")
    print(f"  any moved limb -> hold: {fmt(res['any'])}")
    print(f"  which limb (single rows): {np.mean(res['limb']):.1%} ± {np.std(res['limb']):.1%}")
    near, nr = np.array(res["near"]), np.array(res["rand"])
    print("  nearest first (single): " + " ".join(f"@{k} {np.mean(near <= k):.3f}" for k in (1, 3, 5, 10, 20))
          + " | random: " + " ".join(f"@{k} {np.mean(np.minimum(k / nr, 1)):.3f}" for k in (1, 3, 5, 10, 20)))


if __name__ == "__main__":
    main()
