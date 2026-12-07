"""Learned target-hold scorer for the next-move dataset, same folds and samples as nextmove_baselines.py.

Given the limb that moves next (true limb, as in the baselines), every hold of the video except the one it leaves
is a candidate. Each candidate gets features: hold offset from each limb end and the CM (y up, statures), distance
from the moving limb, box size and detector confidence, whether another limb holds it now; plus per-sample context:
the moving limb's last-step velocity, limb one-hot, contact flags. A small MLP scores each candidate and a softmax
over the sample's candidates is trained with cross-entropy (listwise). Ranks are compared with the baselines saved
in baseline_ranks.csv (run nextmove_baselines.py first). --linear swaps the MLP for a linear scorer.
--colour appends route-colour columns (hold_lab.json from nextmove_colour.py): the candidate's mean Lab colour,
and its colour distance to the hold the limb leaves and to the nearest hold another limb holds (route holds share
a colour; nextmove_encoder_eval.py arm B). --joint also predicts the limb: candidates are every (limb, hold) pair,
each scored with that limb's features, none excluded, its colour compared with the hold that limb is on at t;
reported as joint top-k and the accuracy of the best pair's limb.
--depth3d appends the candidate's 3D offset from the moving limb end (x, y up, z depth) and its length, both lifted
with that video's single-image wall depth (depth.npz from nextmove_depth.py; the limb end takes the wall depth
behind it).
--seeds n repeats the full model with n seeds; --ablate also retrains with each feature group in GROUPS zeroed.
The first run's ranks, log-probability of the true hold and top-3 hold ids go to holdmodel_ranks_<mlp|linear>.csv (input of nextmove_sheet.py).
"""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import pandas as pd
import torch
from torch import nn

from climbexp.config import ROOT, load_config
from nextmove_baselines import N_FOLDS, folds_by_group, print_ranks
from nextmove_depth import lift

# Column groups of candidate_features, for ablation.
GROUPS = {"geometry": range(0, 11), "cm": range(8, 10), "size": range(11, 13), "conf": [13], "taken": [14],
          "velocity": [15, 16], "limb": range(17, 21), "contact": range(21, 25), "colour": range(25, 33)}


def colour_features(lab: dict, ids: list[str], leave: list[str], others: list[str]) -> np.ndarray:
    """(m, 8): Lab (zeros if unknown), known flag, then for the left hold and the other held holds: minus the
    smallest Lab distance to them and whether any of them has a colour."""
    col = np.array([lab.get(h, (0.0, 0.0, 0.0)) for h in ids], float)
    known = np.array([h in lab for h in ids], float)
    out = [col, known[:, None]]
    for ref in (leave, others):
        r = np.array([lab[h] for h in ref if h in lab], float).reshape(-1, 3)
        near = -np.linalg.norm(col[:, None] - r[None], axis=-1).min(1) * known if len(r) else np.zeros(len(ids))
        out += [near[:, None], np.full((len(ids), 1), float(len(r) > 0))]
    return np.concatenate(out, 1)


def candidate_features(pos: np.ndarray, prev: np.ndarray, limb: int, contact: np.ndarray, hold_now: np.ndarray,
                       holds: dict, exclude: str, lab: dict | None = None, leave: str | None = None,
                       depth: tuple | None = None) -> tuple[list[str], np.ndarray]:
    """Candidate ids and their (m, 25) features, (m, 33) with lab (colour_features; leave: the hold the limb leaves,
    default exclude), 4 more with depth = (r, f, cx, cy, stature_px, ds) of the video (nextmove_depth.lift).
    pos/prev: (5, 2) points at t and one step earlier, image axes."""
    ids = [h for h in holds if h != exclude]
    H = np.array([holds[h] for h in ids])  # cx cy w h conf
    rel = (H[:, None, :2] - pos[None]) * [1, -1]  # (m, 5, 2), y up
    vel = (pos[limb] - prev[limb]) * [1, -1]
    taken = np.isin(ids, [h for j, h in enumerate(hold_now) if j != limb])
    context = np.r_[vel, np.eye(4)[limb], contact]
    f = np.concatenate([rel.reshape(len(ids), -1), np.linalg.norm(rel[:, limb], axis=1, keepdims=True),
                        H[:, 2:], taken[:, None], np.broadcast_to(context, (len(ids), len(context)))], 1)
    if lab is not None:
        f = np.concatenate([f, colour_features(lab, ids, [exclude if leave is None else leave], [h for j, h in enumerate(hold_now) if j != limb])], 1)
    if depth is not None:
        r, fpx, cx, cy, st, ds = depth
        off = lift(H[:, :2] * st, r, fpx, cx, cy, st, ds) - lift(pos[limb][None] * st, r, fpx, cx, cy, st, ds)
        f = np.concatenate([f, off, np.linalg.norm(off, axis=1, keepdims=True)], 1)
    return ids, f


HP = {"hidden": 64, "layers": 2, "dropout": 0.1, "lr": 1e-3, "wd": 1e-4}  # MLP settings; route_feet --hp overrides


def scorer(n_in: int, linear: bool) -> nn.Module:
    if linear:
        return nn.Linear(n_in, 1)
    mods, d = [], n_in
    for i in range(HP["layers"]):  # dropout after the first hidden layer only, as the first version
        mods += [nn.Linear(d, HP["hidden"]), nn.ReLU()] + ([nn.Dropout(HP["dropout"])] if i == 0 else [])
        d = HP["hidden"]
    return nn.Sequential(*mods, nn.Linear(d, 1))


def scores_of(model: nn.Module, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """(B, max_m) scores, padding at -inf."""
    return model(x).squeeze(-1).masked_fill(~mask, -torch.inf)


def fit(x: torch.Tensor, mask: torch.Tensor, target: torch.Tensor, linear: bool, epochs: int, seed: int) -> nn.Module:
    torch.manual_seed(seed)
    model = scorer(x.shape[-1], linear).to(x.device)
    opt = torch.optim.AdamW(model.parameters(), lr=HP["lr"], weight_decay=HP["wd"])
    for _ in range(epochs):
        model.train()
        for b in torch.randperm(len(x), device=x.device).split(128):
            loss = nn.functional.cross_entropy(scores_of(model, x[b], mask[b]), target[b])
            opt.zero_grad(); loss.backward(); opt.step()
    return model.eval()


def pack(feats: list[np.ndarray], device: str) -> tuple[torch.Tensor, torch.Tensor]:
    """Candidate features padded to (n, max_m, F) with a validity mask."""
    x = torch.zeros(len(feats), max(len(f) for f in feats), feats[0].shape[1], device=device)
    mask = torch.zeros(x.shape[:2], dtype=torch.bool, device=device)
    for i, f in enumerate(feats):
        x[i, :len(f)] = torch.from_numpy(f).float(); mask[i, :len(f)] = True
    return x, mask


def rank_logp(s: torch.Tensor, target: torch.Tensor) -> tuple[np.ndarray, np.ndarray]:
    true = s.gather(1, target[:, None])
    return (1 + (s > true).sum(1)).cpu().numpy(), s.log_softmax(1).gather(1, target[:, None])[:, 0].cpu().numpy()


def cross_validate(x: torch.Tensor, mask: torch.Tensor, target: torch.Tensor, fold: np.ndarray, linear: bool,
                   epochs: int, seed: int, drop: list[int], queries: tuple | None = None) -> tuple:
    """Out-of-fold rank and log-probability of the true hold, and top-3 candidate indices, per sample.

    queries = (qx, qmask, qtarget, qfold): extra candidate sets (not trained on) scored by the model of their fold;
    their ranks and log-probabilities are returned after the per-sample arrays.
    """
    ranks, logp, top = np.zeros(len(x), int), np.zeros(len(x)), np.zeros((len(x), 3), int)
    qrank, qlogp = (np.zeros(len(queries[0]), int), np.zeros(len(queries[0]))) if queries else (None, None)
    for f in range(N_FOLDS):
        tr, te = np.where(fold != f)[0], np.where(fold == f)[0]
        rows = x[tr][mask[tr]]
        z = ((x - rows.mean(0)) / (rows.std(0) + 1e-9)).masked_fill(~mask[..., None], 0)
        z[..., drop] = 0
        model = fit(z[tr], mask[tr], target[tr], linear, epochs, seed)
        with torch.no_grad():
            for b in np.array_split(te, max(1, len(te) // 512)):
                s = scores_of(model, z[b], mask[b])
                ranks[b], logp[b] = rank_logp(s, target[b])
                top[b] = s.topk(3, 1).indices.cpu().numpy()
            if queries:
                qx, qmask, qtarget, qfold = queries
                q = np.where(qfold == f)[0]
                if len(q):
                    qz = ((qx[q] - rows.mean(0)) / (rows.std(0) + 1e-9)).masked_fill(~qmask[q][..., None], 0)
                    qz[..., drop] = 0
                    qrank[q], qlogp[q] = rank_logp(scores_of(model, qz, qmask[q]), qtarget[q])
        del z
    return ranks, logp, top, qrank, qlogp


def training_set(d: dict, holds: dict, samples, lab: dict | None = None, joint: bool = False,
                 exclude_own: bool = False, depth: dict | None = None) -> tuple[list, list, list]:
    """Candidate ids, features and true-candidate index per sample. Ids are hold ids, or (limb, hold) with joint.
    exclude_own (joint): drop the hold each limb is on at t from that limb's candidates, every limb alike; a sample
    whose target is that hold gets target -1."""
    now = int(d["n_past"])
    cand, feats, target = [], [], []
    for i in samples:
        v, true = str(d["video"][i]), int(d["move_limb"][i])
        args = (d["pos"][i, now], d["pos"][i, now - 1])
        rest = (d["contact"][i], d["hold_now"][i], holds[v])
        colour = None if lab is None else lab.get(v, {})
        dep = None if depth is None else depth[v]
        if not joint:
            ids, f = candidate_features(*args, true, *rest, str(d["move_from"][i]), colour, depth=dep)
            cand.append(ids); feats.append(f); target.append(ids.index(str(d["move_to"][i])))
            continue
        ids, parts = [], []
        for l in range(4):  # every limb alike: move_from would mark the true one
            own = str(d["hold_now"][i][l])
            h, f = candidate_features(*args, l, *rest, own if exclude_own else "", colour, own, dep)
            ids += [(l, x) for x in h]; parts.append(f)
        key = (true, str(d["move_to"][i]))
        cand.append(ids); feats.append(np.concatenate(parts)); target.append(ids.index(key) if key in ids else -1)
    return cand, feats, target


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/default.yaml")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--linear", action="store_true")
    parser.add_argument("--seeds", type=int, default=1)
    parser.add_argument("--ablate", action="store_true")
    parser.add_argument("--colour", action="store_true")
    parser.add_argument("--joint", action="store_true")
    parser.add_argument("--depth3d", action="store_true")
    args = parser.parse_args()
    root = Path(load_config(args.config)["paths"]["output_dir"]) / "_nextmove"
    d = dict(np.load(root / "samples.npz"))  # npz decompresses on every key access
    holds = json.loads((root / "holds.json").read_text(encoding="utf-8"))
    base = pd.read_csv(root / "baseline_ranks.csv")
    device = "cuda" if torch.cuda.is_available() else "cpu"

    lab = json.loads((root / "hold_lab.json").read_text(encoding="utf-8")) if args.colour else None
    depth = None
    if args.depth3d:
        z = np.load(root / "depth.npz")
        depth = {str(v): (z[f"r_{k}"].astype(float), z["f_px"][k], z["cx"][k], z["cy"][k], z["stature_px"][k], int(z["ds"]))
                 for k, v in enumerate(z["video"])}
    cand, feats, target = training_set(d, holds, base["sample"], lab, args.joint, depth=depth)
    x, mask = pack(feats, device)
    target = torch.tensor(target, device=device)
    fold = folds_by_group(d["group"])[base["sample"]]  # same group -> fold map as the baselines

    name = ("linear" if args.linear else "mlp") + ("_colour" if args.colour else "") + ("_joint" if args.joint else "") + ("_depth3d" if args.depth3d else "")
    runs = [(f"full s{s}", [], s) for s in range(args.seeds)]
    groups = {g: c for g, c in GROUPS.items() if g != "colour" or args.colour}
    if args.depth3d:
        groups["depth3d"] = range(x.shape[-1] - 4, x.shape[-1])
    runs += [(f"-{g}", list(c), 0) for g, c in groups.items()] if args.ablate else []
    limb = d["move_limb"][base["sample"]]
    before = (base.dt_s >= 0).to_numpy()
    summary = []
    for label, drop, seed in runs:
        ranks, logp, top, _, _ = cross_validate(x, mask, target, fold, args.linear, args.epochs, seed, drop)
        best_limb = np.array([c[j][0] for c, j in zip(cand, top[:, 0])]) if args.joint else limb
        summary.append({"run": label, "top1": np.mean(ranks == 1), "top3": np.mean(ranks <= 3),
                        "top1_before_release": np.mean(ranks[before] == 1), "top3_before_release": np.mean(ranks[before] <= 3),
                        "top5_before_release": np.mean(ranks[before] <= 5),
                        "limb_acc": np.mean(best_limb == limb), "limb_acc_before_release": np.mean(best_limb[before] == limb[before]),
                        **{f"top3_fold{f}": np.mean(ranks[fold == f] <= 3) for f in range(N_FOLDS)}})
        print(f"{label}: top-3 {summary[-1]['top3']:.1%}", flush=True)
        if len(summary) == 1:
            out = base.assign(**{name: ranks, f"{name}_logp": logp}, **{f"top{k + 1}": [c[j] for c, j in zip(cand, top[:, k])] for k in range(3)})
            out.to_csv(root / f"holdmodel_ranks_{name}.csv", index=False)
            if not args.joint:  # the baselines are given the true limb
                print_ranks(out, ["nearest-up", "knn10", name])
    table = pd.DataFrame(summary).set_index("run")
    print(table.mul(100).round(1).to_string())
    table.to_csv(root / (f"holdmodel_ablation_{name}.csv" if args.ablate else f"holdmodel_summary_{name}.csv"))


if __name__ == "__main__":
    main()
