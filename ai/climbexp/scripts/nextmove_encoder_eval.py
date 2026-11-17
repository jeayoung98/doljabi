"""Does a frozen pretrained encoder help the next-hold scorer? Arms on the samples of nextmove_encoders.py.

Same candidates, listwise MLP and group folds as nextmove_holdmodel.py; each arm appends columns to every candidate:
  A  geometry only (the hold model as is)
  B  + hold colour: Lab mean, colour distance to the hold the limb leaves and to the nearest other held hold
  C  + DINOv2 hold embedding (PCA k), cosine to the hold the limb leaves and to the nearest other held hold
  D  + V-JEPA 2 clip: global embedding (PCA k, same for every candidate) and the token at the candidate (PCA k)
  E  B + D        F  B + C
B is the control: a gain of C or D that B also gets is route colour, not something only a pretrained model sees.
PCA (--k components, default 32) is fitted on all samples/holds without labels. Prints top-1/top-3 mean and sd over seeds, all samples and
before release; writes _nextmove/encoder_eval.csv (one row per arm and seed; encoder_eval_k{k}.csv for other k).
"""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import pandas as pd
import torch

from climbexp.config import ROOT, load_config
from nextmove_baselines import N_FOLDS, folds_by_group
from nextmove_holdmodel import cross_validate, pack, training_set

ARMS = {"A": [], "B": ["lab"], "C": ["dino"], "D": ["vjepa"], "E": ["lab", "vjepa"], "F": ["lab", "dino"]}


def pca(x: np.ndarray, k: int, fit_rows: np.ndarray | None = None) -> np.ndarray:
    f = (x if fit_rows is None else x[fit_rows]).astype(np.float64)
    mu = f.mean(0)
    _, _, vt = np.linalg.svd(f - mu, full_matrices=False)
    return ((x - mu) @ vt[:k].T).astype(np.float32)


def similarity(table: dict, ids: list[str], ref: list[str], dist) -> np.ndarray:
    """(m, 2): best similarity of each candidate to the reference holds, and whether any reference exists."""
    ref = [table[r] for r in ref if r in table]
    if not ref:
        return np.zeros((len(ids), 2), np.float32)
    s = np.array([[dist(table[h], r) for r in ref] for h in ids])
    return np.c_[s.max(1), np.ones(len(ids))].astype(np.float32)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", type=Path, default=ROOT / "configs/default.yaml")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--k", type=int, default=32, help="PCA components per encoder block (low k: overfit check)")
    a = ap.parse_args()
    root = Path(load_config(a.config)["paths"]["output_dir"]) / "_nextmove"
    d = dict(np.load(root / "samples.npz"))
    holds = json.loads((root / "holds.json").read_text(encoding="utf-8"))
    e = dict(np.load(root / "encoders.npz"))
    samples = e["sample"]
    cand, feats, target = training_set(d, holds, samples)

    keys = list(zip(e["hold_video"], e["hold_id"]))
    lab = {k: v for k, v in zip(keys, e["lab"].astype(np.float32)) if np.isfinite(v).all()}
    dino_raw = e["dino"].astype(np.float32)
    dino_unit = {k: v / np.linalg.norm(v) for k, v in zip(keys, dino_raw)}
    dino_pc = dict(zip(keys, pca(dino_raw, a.k)))
    vj_g = pca(e["vj_global"].astype(np.float32), a.k)
    grid = e["vj_grid"].astype(np.float32)  # (n, 16, 16, P)
    rng = np.random.default_rng(0)
    flat = grid.reshape(-1, grid.shape[-1])
    tok_pc = pca(flat, a.k, rng.choice(len(flat), min(len(flat), 50_000), replace=False)).reshape(*grid.shape[:3], a.k)

    extra = {k: [] for k in ("lab", "dino", "vjepa")}
    for n, i in enumerate(samples):
        v, ids, limb = str(d["video"][i]), cand[n], int(d["move_limb"][i])
        leave = [str(d["move_from"][i])]
        others = [str(h) for j, h in enumerate(d["hold_now"][i]) if j != limb]
        tab = lambda t: {h: t[(v, h)] for h in ids + leave + others if (v, h) in t}
        lt = tab(lab)
        col = np.array([lt.get(h, np.zeros(3, np.float32)) for h in ids])
        de = lambda p, q: -np.linalg.norm(p - q)  # higher = more alike
        extra["lab"].append(np.c_[col, [h in lt for h in ids], similarity(lt, ids, leave, de), similarity(lt, ids, others, de)])
        dt, dp = tab(dino_unit), tab(dino_pc)
        cos = lambda p, q: float(p @ q)
        extra["dino"].append(np.c_[np.array([dp.get(h, np.zeros(a.k, np.float32)) for h in ids]),
                                   similarity(dt, ids, leave, cos), similarity(dt, ids, others, cos)])
        x0, y0, side = e["crop"][n]
        H = np.array([holds[v][h][:2] for h in ids])
        cell = np.floor((H - [x0, y0]) / side * 16).astype(int)
        inside = ((cell >= 0) & (cell < 16)).all(1)
        tok = np.zeros((len(ids), a.k), np.float32)
        tok[inside] = tok_pc[n, cell[inside, 1], cell[inside, 0]]
        extra["vjepa"].append(np.c_[np.broadcast_to(vj_g[n], (len(ids), a.k)), tok, inside])

    device = "cuda" if torch.cuda.is_available() else "cpu"
    target = torch.tensor(target, device=device)
    fold = folds_by_group(d["group"])[samples]
    before = d["move_dt_s"][samples] >= 0
    print(f"{len(samples)} samples, {before.sum()} before release, folds {np.bincount(fold, minlength=N_FOLDS)}")
    rows = []
    for arm, parts in ARMS.items():
        x, mask = pack([np.concatenate([f, *[extra[p][n] for p in parts]], 1).astype(np.float32)
                        for n, f in enumerate(feats)], device)
        assert torch.isfinite(x[mask]).all(), arm  # NaN scores would all rank 1 in rank_logp
        for seed in range(a.seeds):
            ranks = cross_validate(x, mask, target, fold, False, a.epochs, seed, [])[0]
            rows.append({"arm": arm, "seed": seed, "top1": np.mean(ranks == 1), "top3": np.mean(ranks <= 3),
                         "top1_before": np.mean(ranks[before] == 1), "top3_before": np.mean(ranks[before] <= 3),
                         **{f"top1_fold{f}": np.mean(ranks[fold == f] == 1) for f in range(N_FOLDS)}})
        print(arm, pd.DataFrame(rows[-a.seeds:])[["top1", "top3"]].mean().round(3).to_dict(), flush=True)
        del x, mask
    t = pd.DataFrame(rows)
    t.to_csv(root / ("encoder_eval.csv" if a.k == 32 else f"encoder_eval_k{a.k}.csv"), index=False)
    s = t.groupby("arm")[["top1", "top3", "top1_before", "top3_before"]].agg(["mean", "std"]).mul(100).round(1)
    print(s.to_string())
    a_ = t[t.arm == "A"].set_index("seed")
    for arm in ARMS:
        if arm != "A":
            diff = t[t.arm == arm].set_index("seed").top1 - a_.top1
            print(f"{arm} - A top1: {diff.mean() * 100:+.1f} pp (per seed {np.round(diff.values * 100, 1).tolist()})")


if __name__ == "__main__":
    main()
