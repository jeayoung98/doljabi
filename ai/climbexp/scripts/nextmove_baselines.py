"""Copy and kNN baselines on the next-move dataset (nextmove_dataset.py), 5 folds with whole groups held out.

Chunk: predict each point's displacement from t at every future step. copy = no motion; knn-k = mean chunk of the
k nearest training states (k=1 replays one real trajectory, k=10 averages). Errors in statures (x170 = cm for a
170 cm climber), split into moving (a limb changes hold within the chunk) and still (no hold change; limbs may
still shift in place). Hands are hidden in ~60% of samples, so their positions are often MediaPipe guesses.
Next move (samples whose move releases within MOVE_WITHIN_S of t): limb accuracy, majority class vs kNN vote; and
target-hold rank given the true limb. Candidates are the video's holds minus the one being left, ranked by distance
to a predicted landing point: nearest-up = nearest hold above the limb, knn-k = limb + mean offset to the landed hold
of the k nearest training samples that moved the same limb.
State features: past and current point offsets from the CM at t plus contact flags, z-scored on the training fold.
"""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import pandas as pd

from climbexp.config import ROOT, load_config

MOVE_WITHIN_S, N_FOLDS = 2.0, 5


def folds_by_group(groups: np.ndarray, n_folds: int = N_FOLDS) -> np.ndarray:
    """Fold id per sample: groups go, largest first, to the fold with the fewest samples so far."""
    sizes = pd.Series(groups).value_counts()
    load, fold_of = np.zeros(n_folds), {}
    for g, n in sizes.items():
        fold_of[g] = int(np.argmin(load)); load[fold_of[g]] += n
    return np.array([fold_of[g] for g in groups])


def knn(train: np.ndarray, test: np.ndarray, k: int, block: int = 2048) -> np.ndarray:
    """Indices (n_test, k) of the k nearest training rows, Euclidean."""
    sq = (train ** 2).sum(1)
    out = []
    for s in range(0, len(test), block):
        d = sq[None] - 2 * test[s:s + block] @ train.T
        out.append(np.argpartition(d, k - 1, 1)[:, :k] if k < len(train) else np.argsort(d, 1))
    return np.concatenate(out)


def rank_of(point: np.ndarray, candidates: dict, true: str) -> int:
    """1-based rank of the true hold among candidates sorted by distance to point."""
    d = {h: np.hypot(*(np.asarray(c) - point)) for h, c in candidates.items()}
    return 1 + sum(v < d[true] for v in d.values())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/default.yaml")
    args = parser.parse_args()
    root = Path(load_config(args.config)["paths"]["output_dir"]) / "_nextmove"
    d = np.load(root / "samples.npz")
    holds = {v: {h: c[:2] for h, c in hs.items()} for v, hs in json.loads((root / "holds.json").read_text(encoding="utf-8")).items()}
    pos, now = d["pos"], int(d["n_past"])
    cm = pos[:, now:now + 1, 4:5]
    X = np.concatenate([(pos[:, :now + 1] - cm).reshape(len(pos), -1), d["contact"]], 1)
    Y = pos[:, now + 1:] - pos[:, now:now + 1]  # (n, future, 5, 2)
    limb, dt, video, src, dst = d["move_limb"], d["move_dt_s"], d["video"], d["move_from"], d["move_to"]
    moving = dt <= Y.shape[1] * int(d["step_ms"]) / 1000  # a limb changes hold (or is in flight) within the chunk
    has_move = (limb >= 0) & (dt <= MOVE_WITHIN_S) & np.array([t in holds[v] for v, t in zip(video, dst)])
    p_limb = pos[np.arange(len(pos)), now, np.clip(limb, 0, 3)]
    offset = np.array([np.asarray(holds[v][t]) - p if h else (np.nan, np.nan)
                       for v, t, p, h in zip(video, dst, p_limb, has_move)])
    fold = folds_by_group(d["group"])

    err = {name: np.zeros(len(pos)) for name in ("copy", "knn1", "knn10")}
    fde = {name: np.zeros(len(pos)) for name in err}
    limb_hit = {"majority": [], "knn10": []}
    ranks = {"nearest-up": [], "knn1": [], "knn10": []}
    n_candidates, rank_idx = [], []
    for f in range(N_FOLDS):
        tr, te = np.where(fold != f)[0], np.where(fold == f)[0]
        mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-9
        Xtr, Xte = (X[tr] - mu) / sd, (X[te] - mu) / sd
        nn = knn(Xtr, Xte, 10)
        order = np.take_along_axis(nn, np.argsort(((Xte[:, None] - Xtr[nn]) ** 2).sum(-1), 1), 1)
        preds = {"copy": np.zeros_like(Y[te]), "knn1": Y[tr][order[:, 0]], "knn10": Y[tr][nn].mean(1)}
        for name, pred in preds.items():
            e = np.linalg.norm(pred - Y[te], axis=-1)  # (n, future, 5)
            err[name][te], fde[name][te] = e.mean((1, 2)), e[:, -1].mean(1)

        mtr = tr[has_move[tr]]
        mte = te[has_move[te]]
        majority = np.bincount(limb[mtr]).argmax()
        vote = knn((X[mtr] - mu) / sd, (X[mte] - mu) / sd, 10)
        limb_hit["majority"] += list(limb[mte] == majority)
        limb_hit["knn10"] += [np.bincount(limb[mtr][v], minlength=4).argmax() == limb[i] for i, v in zip(mte, vote)]
        for l in range(4):
            ltr, lte = mtr[limb[mtr] == l], mte[limb[mte] == l]
            if not len(lte):
                continue
            ztr = (X[ltr] - mu) / sd
            nn = knn(ztr, (X[lte] - mu) / sd, 10)
            first = np.take_along_axis(nn, np.argmin(((((X[lte] - mu) / sd)[:, None] - ztr[nn]) ** 2).sum(-1), 1)[:, None], 1)[:, 0]
            for j, i in enumerate(lte):
                cand = {h: c for h, c in holds[video[i]].items() if h != src[i]}
                n_candidates.append(len(cand)); rank_idx.append(i)
                p = p_limb[i]
                up = {h: c for h, c in cand.items() if c[1] < p[1]} or cand  # image y points down
                nearest = min(up, key=lambda h: np.hypot(*(np.asarray(up[h]) - p)))
                ranks["nearest-up"].append(rank_of(np.asarray(cand[nearest]), cand, dst[i]))
                ranks["knn1"].append(rank_of(p + offset[ltr[first[j]]], cand, dst[i]))
                ranks["knn10"].append(rank_of(p + offset[ltr[nn[j]]].mean(0), cand, dst[i]))

    print(f"{len(pos)} samples, {N_FOLDS} folds over {len(set(d['group']))} groups; moving {moving.mean():.0%}")
    rows = []
    for name in err:
        for subset, mask in (("all", np.ones_like(moving)), ("still", ~moving), ("moving", moving)):
            rows.append({"chunk": name, "subset": subset, "ADE": err[name][mask].mean(), "FDE_1.5s": fde[name][mask].mean()})
    print(pd.DataFrame(rows).pivot(index="chunk", columns="subset", values=["ADE", "FDE_1.5s"]).round(4).to_string())
    print(f"\nnext move within {MOVE_WITHIN_S:.0f} s: {len(limb_hit['knn10'])} samples")
    print("limb accuracy: " + ", ".join(f"{k} {np.mean(v):.1%}" for k, v in limb_hit.items()))
    print(f"target hold given true limb (median {np.median(n_candidates):.0f} candidates, random top-3 "
          f"{np.mean(3 / np.array(n_candidates)):.1%}):")
    table = pd.DataFrame({"sample": rank_idx, "dt_s": dt[rank_idx], "n_candidates": n_candidates, **ranks})
    table.to_csv(root / "baseline_ranks.csv", index=False)
    print_ranks(table, list(ranks))


def print_ranks(table: pd.DataFrame, methods: list[str]) -> None:
    """Top-k per method, overall and split into before release (the use case: a still state) and in flight."""
    for subset, part in (("all", table), ("before release", table[table.dt_s >= 0]), ("in flight", table[table.dt_s < 0])):
        print(f" {subset} ({len(part)})")
        for k in methods:
            r = part[k].to_numpy()
            print(f"  {k:10s} top-1 {np.mean(r == 1):.1%}  top-3 {np.mean(r <= 3):.1%}  top-5 {np.mean(r <= 5):.1%}  top-10 {np.mean(r <= 10):.1%}  median rank {np.median(r):.0f}")


if __name__ == "__main__":
    main()
