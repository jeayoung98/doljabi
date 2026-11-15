"""How a move goes: the joint trajectory between two consecutive still poses, given both poses.

The "where" (next limb, hold, end pose) is nextmove_factor / nextpose; this isolates the "how", so the end pose is
the observed one. Pairs are nextpose's (consecutive still intervals, at most GAP_S apart) whose most-moved limb end
travelled more than MIN_TRAVEL; the path is the joints at T evenly spaced frames strictly between the intervals (time
normalised to the gap, so duration is not predicted), statures, y up, relative to the current pelvis.
--align active normalises only the active part of the gap instead, dropping the wait before and the settling after
(how long a climber hesitates is a decision, not predictable from the poses): from the first frame where the moved end
or the pelvis has left its start pose to the first frame where the moved end has reached its end pose, "left" and
"reached" meaning further than / closer than ACTIVE_FRAC of its own displacement or NOISE (reached: or within NOISE / 2
of its closest approach in the gap), on a 3-frame median.
Displacement, not speed: 1.8 cm still jitter at 30 fps is already tens of cm/s.
Models give K hypotheses each:
  linear  : constant speed on the straight line between the poses (what movecost's interp variant assumes)
  minjerk : the same line with the minimum-jerk speed profile 10u^3 - 15u^4 + 6u^5
  knn     : the residual from linear of the 10 nearest training pairs on (current pose, displacement, limb);
            hypothesis 1 their mean, the others one each, i.e. a real move replayed onto this one
  mlp     : K-head MLP on the same input predicting the residual from linear as NB sine coefficients per joint
            coordinate (zero at both ends, so the endpoints stay exact), relaxed winner-takes-all as nextpose
  mlp_mirror: the same trained on left-right mirrored copies too
Metrics in statures (x 170 = cm), RMSE over the seen path points: the moved limb end (@1 and min over K), its error
along and across the straight line (along = timing, across = shape), the pelvis, and MPJPE over all joints.
"""
import argparse
import json
from pathlib import Path
import sys
import warnings

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import pandas as pd
import torch

from climbexp.config import ROOT, load_config
from nextmove_baselines import N_FOLDS, folds_by_group
from nextmove_dataset import group_of, img_groups
from nextpose import END, HIPS, JOINTS, K, MIN_TRAVEL, Heads, flat, moved_limb, video_pairs

T, NB = 16, 6
U = np.arange(1, T + 1) / (T + 1)
S = np.sin(np.pi * np.outer(U, np.arange(1, NB + 1)))  # (T, NB)
MINJERK = 10 * U ** 3 - 15 * U ** 4 + 6 * U ** 5
ACTIVE_FRAC, NOISE = 0.05, 0.02  # of the displacement / statures (3.4 cm, about twice the still jitter)
SWAP = [0, 2, 1, 4, 3, 6, 5, 8, 7, 10, 9, 12, 11, 14, 13]  # JOINTS index of the left-right counterpart


def mirror(P: np.ndarray) -> np.ndarray:
    return P[..., SWAP, :] * [-1, 1]


def resample(G: np.ndarray, u: np.ndarray) -> np.ndarray:
    """(T, J, 2) of the frames G (L, J, 2) at relative times u in (0, 1), the frames before and after G at 0 and 1."""
    if not len(G):
        return np.full((len(u), *G.shape[1:]), np.nan)
    return G[np.clip(np.rint(u * (len(G) + 1) - 1).astype(int), 0, len(G) - 1)]


def active_window(G: np.ndarray, cur: np.ndarray, nxt: np.ndarray, e: int) -> tuple[int, int]:
    """[first, last] frame of G in which the move happens (module doc); the whole gap if a crossing is not seen."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        sm = np.nanmedian(np.stack([np.r_[G[:1], G[:-1]], G, np.r_[G[1:], G[-1:]]]), 0)
    thr = lambda a, b: max(ACTIVE_FRAC * np.linalg.norm(b - a), NOISE)
    first = lambda hit: int(np.argmax(hit)) if hit.any() else None
    go = [first(np.linalg.norm(x - a, axis=-1) > thr(a, b))
          for x, a, b in ((sm[:, e], cur[e], nxt[e]), (sm[:, HIPS].mean(1), cur[HIPS].mean(0), nxt[HIPS].mean(0)))]
    go = min((g for g in go if g is not None), default=None)
    if go is None:
        return 0, len(G) - 1
    d = np.linalg.norm(sm[go:, e] - nxt[e], axis=-1)
    if not np.isfinite(d).any():
        return 0, len(G) - 1
    # The end pose is the median over the next still interval, which the end may still drift towards: arrival is
    # also being within NOISE / 2 of the closest approach in the gap.
    return go, go + first(d < max(thr(cur[e], nxt[e]), np.nanmin(d) + NOISE / 2))


def line(cur: np.ndarray, nxt: np.ndarray, prog: np.ndarray) -> np.ndarray:
    """(n, T, J, 2) points at progress prog (T,) on the straight line from cur to nxt (n, J, 2)."""
    return cur[:, None] + prog[None, :, None, None] * (nxt - cur)[:, None]


def features(cur: np.ndarray, nxt: np.ndarray, limb: np.ndarray) -> np.ndarray:
    return np.c_[np.stack([flat(c) for c in cur]), np.stack([flat(d) for d in nxt - cur]), np.eye(4)[limb]]


def fit(X: np.ndarray, R: np.ndarray, seed: int, epochs: int) -> Heads:
    """R: (n, T, J, 2) residual from linear, NaN where unseen."""
    torch.manual_seed(seed)
    x, r = torch.tensor(X, dtype=torch.float32), torch.tensor(np.nan_to_num(R), dtype=torch.float32)
    m = torch.tensor(np.isfinite(R).all(-1), dtype=torch.float32)
    s = torch.tensor(S, dtype=torch.float32)
    net = Heads(x.shape[1], R.shape[2] * 2 * NB)
    opt = torch.optim.Adam(net.parameters(), 1e-3, weight_decay=1e-4)
    for _ in range(epochs):
        for b in torch.randperm(len(x)).split(256):
            coef, pick = net(x[b])
            pred = torch.einsum("tk,bhjck->bhtjc", s, coef.view(len(b), K, -1, 2, NB))
            err = ((pred - r[b][:, None]).norm(dim=-1) * m[b][:, None]).sum((-1, -2)) / m[b].sum((-1, -2))[:, None].clamp(min=1)
            best = err.argmin(1)
            w = torch.full_like(err, 0.05 / (K - 1)).scatter(1, best[:, None], 0.95)
            loss = (w * err).sum(1).mean() + 0.1 * torch.nn.functional.cross_entropy(pick, best)
            opt.zero_grad(); loss.backward(); opt.step()
    return net.eval()


def predict(net: Heads, X: np.ndarray) -> np.ndarray:
    """(n, K, T, J, 2) residuals, hypotheses ordered by the head-choice score."""
    with torch.no_grad():
        coef, pick = net(torch.tensor(X, dtype=torch.float32))
    res = np.einsum("tk,nhjck->nhtjc", S, coef.view(len(X), K, -1, 2, NB).numpy())
    return np.take_along_axis(res, pick.argsort(1, descending=True).numpy()[:, :, None, None, None], 1)


def scores(H: np.ndarray, P: np.ndarray, cur: np.ndarray, nxt: np.ndarray, limb: int) -> dict:
    """H (K, T, J, 2) hypotheses, P (T, J, 2) observed path."""
    ok = np.isfinite(P).all(-1)
    H = np.nan_to_num(H)
    rmse = lambda E, o: np.sqrt((E[:, o] ** 2).sum(-1).mean(1)) if o.any() else np.full(len(E), np.nan)
    e = END[limb]
    end = rmse(H[:, :, e] - P[None, :, e], ok[:, e])
    d = nxt[e] - cur[e]
    d = d / np.linalg.norm(d)
    E = H[0, :, e] - P[:, e]
    o = ok[:, e]
    hip = rmse(H[:, :, HIPS].mean(2) - P[:, HIPS].mean(1)[None], ok[:, HIPS].all(1))
    mpjpe = np.linalg.norm(H[:, ok] - P[ok], axis=-1).mean(1) if ok.any() else np.full(len(H), np.nan)
    return {"end@1": end[0], "end@5": np.nanmin(end) if np.isfinite(end).any() else np.nan,
            "end_along@1": np.sqrt(((E[o] @ d) ** 2).mean()) if o.any() else np.nan,
            "end_across@1": np.sqrt(((E[o] @ [-d[1], d[0]]) ** 2).mean()) if o.any() else np.nan,
            "hip@1": hip[0], "mpjpe@1": mpjpe[0], "mpjpe@5": mpjpe.min()}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", type=Path, default=ROOT / "configs/default.yaml")
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--epochs", type=int, default=300)
    ap.add_argument("--align", choices=["gap", "active"], default="gap")
    ap.add_argument("--save-hyps", action="store_true", help="write the first seed's out-of-fold mlp_mirror hypotheses "
                    "with the pairs to nexttraj_hyps[_active].npz (nexttraj_cost.py)")
    a = ap.parse_args()
    root = Path(load_config(a.config)["paths"]["output_dir"])
    nm = root / "_nextmove"
    s = np.load(nm / "samples.npz")
    stature = pd.read_csv(root / "_corpus/corpus_summary.csv", encoding="utf-8-sig").set_index("video_id").stature_px
    spans = pd.DataFrame({"v": s["video"], "t": s["t_ms"]}).groupby("v").t.agg(["min", "max"])
    pairs = []
    for v, r in spans.iterrows():
        pairs += video_pairs(root / v, float(stature[v]), (r["min"], r["max"]), with_gap=True)
    cur = np.stack([p["cur"] for p in pairs]); nxt = np.stack([p["nxt"] for p in pairs])
    limb, travel = map(np.array, zip(*(moved_limb(c, n) for c, n in zip(cur, nxt))))
    n_moved = np.array([sum(np.linalg.norm(n[END[l]] - c[END[l]]) > MIN_TRAVEL for l in range(4)) for c, n in zip(cur, nxt)])
    keep = travel > MIN_TRAVEL  # moved_limb gives -1 unless the end is seen in both poses
    pairs, cur, nxt, limb, n_moved = [p for p, k in zip(pairs, keep) if k], cur[keep], nxt[keep], limb[keep], n_moved[keep]
    if a.align == "active":
        win = np.array([active_window(p["gap"], c, n, END[l]) for p, c, n, l in zip(pairs, cur, nxt, limb)])
        L = np.array([len(p["gap"]) for p in pairs])
        print(f"active part of the gap: median {np.median((win[:, 1] - win[:, 0] + 1) / L):.0%}; wait before "
              f"{np.median(win[:, 0] / L):.0%}, settle after {np.median((L - 1 - win[:, 1]) / L):.0%}; "
              f"whole gap kept (crossing not seen) {np.mean((win[:, 0] == 0) & (win[:, 1] == L - 1)):.0%}", flush=True)
        P = np.stack([resample(p["gap"][s:t + 1], U) for p, (s, t) in zip(pairs, win)])
    else:
        P = np.stack([resample(p["gap"], U) for p in pairs])
    fold = folds_by_group(np.array([group_of(p["video"], img_groups(spans.index)) for p in pairs]))
    gap = np.array([p["gap_ms"] for p in pairs])
    print(f"{len(pairs)} moved pairs from {len(set(p['video'] for p in pairs))} videos; gap median {np.median(gap):.0f} ms; "
          f"path points seen {np.isfinite(P).all(-1).mean():.0%}; pairs with >1 limb end moving {np.mean(n_moved > 1):.0%}", flush=True)

    e = np.array([END[l] for l in limb]); ix = np.arange(len(limb))
    chord = nxt[ix, e] - cur[ix, e]
    prog = np.einsum("ntc,nc->nt", P[ix, :, e] - cur[ix, None, e], chord) / (chord ** 2).sum(1)[:, None]
    q = np.nanquantile(prog[:, [3, 7, 11]], [0.1, 0.5, 0.9], axis=0)  # u = 4/17, 8/17, 12/17
    print("moved end progress along the line at u=0.24/0.47/0.71 (linear would be the same): "
          + " | ".join(f"p10 {a:.2f} p50 {b:.2f} p90 {c:.2f}" for a, b, c in q.T), flush=True)
    lin = line(cur, nxt, U)
    R = P - lin
    X = features(cur, nxt, limb)
    cur_m, nxt_m = mirror(cur), mirror(nxt)
    Xm, Rm = features(cur_m, nxt_m, np.array([1, 0, 3, 2])[limb]), mirror(P) - line(cur_m, nxt_m, U)
    rows = []
    tag = "_active" if a.align == "active" else ""
    hyps = np.full((len(pairs), K, *P.shape[1:]), np.nan)
    for seed in range(a.seeds):
        res = {m: [None] * len(pairs) for m in ("linear", "minjerk", "knn", "mlp", "mlp_mirror")}
        for f in range(N_FOLDS):
            tr, te = np.where(fold != f)[0], np.where(fold == f)[0]
            mu, sd = X[tr].mean(0), X[tr].std(0)
            sd = np.where(sd < 1e-6, 1.0, sd)  # a flag constant in training would blow up a test row that differs
            Z = np.clip((X - mu) / sd, -10, 10)
            nets = {"mlp": fit(Z[tr], R[tr], seed, a.epochs),
                    "mlp_mirror": fit(np.r_[Z[tr], np.clip((Xm[tr] - mu) / sd, -10, 10)], np.r_[R[tr], Rm[tr]], seed, a.epochs)}
            pred = {m: predict(net, Z[te]) for m, net in nets.items()}
            if a.save_hyps and seed == 0:
                hyps[te] = lin[te][:, None] + pred["mlp_mirror"]
            mj = line(cur[te], nxt[te], MINJERK)
            for n, i in enumerate(te):
                nn_ = tr[np.argsort(np.linalg.norm(Z[tr] - Z[i], axis=1))[:10]]
                with warnings.catch_warnings():  # points no neighbour saw: NaN, then 0 (= linear) below
                    warnings.simplefilter("ignore", RuntimeWarning)
                    knn = np.r_[np.nanmean(R[nn_], 0)[None], R[nn_[:K - 1]]]
                cands = {"linear": lin[i][None], "minjerk": mj[n][None], "knn": lin[i][None] + np.nan_to_num(knn),
                        **{m: lin[i][None] + p[n] for m, p in pred.items()}}
                for m, H in cands.items():
                    res[m][i] = scores(H, P[i], cur[i], nxt[i], limb[i])
        for m, r in res.items():
            t = pd.DataFrame(r)
            for name, sub in (("all", np.ones(len(t), bool)), ("hands", limb < 2), ("feet", limb >= 2),
                              ("one_limb", n_moved == 1), ("multi_limb", n_moved > 1)):
                rows.append({"seed": seed, "model": m, "subset": name, "n": int(sub.sum()), **t[sub].mean().to_dict()})
        print(f"seed {seed} done", flush=True)
        if a.save_hyps and seed == 0:
            np.savez_compressed(nm / f"nexttraj_hyps{tag}.npz", hyps=hyps, path=P, cur=cur, nxt=nxt, limb=limb,
                                video=np.array([p["video"] for p in pairs]), end_ms=np.array([p["end_ms"] for p in pairs]))
    out = pd.DataFrame(rows)
    out.to_csv(nm / f"nexttraj_summary{tag}.csv", index=False)
    g = out.groupby(["subset", "model"])
    cm = g.mean(numeric_only=True).drop(columns="seed")
    cols = [c for c in cm.columns if c != "n"]
    cm[cols] = (cm[cols] * 170).round(1)  # cm for a 1.70 m climber
    cm["end@1_sd"] = (g["end@1"].std() * 170).round(2)
    print(cm.to_string())


if __name__ == "__main__":
    main()
