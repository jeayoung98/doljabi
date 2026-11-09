"""Next still pose as regression: predict the skeleton at the next still interval, scored with MPJPE.

Classification (nextmove_factor) only covers moves that end on a detected hold; this target is the observed body,
so flags, smears, hip turns and moves onto undetected holds count too, and it does not depend on the hold detector.
Pairs: consecutive still intervals (climbexp.com.find_static_intervals: every visible limb end under SPEED statures/s
for >= MIN_MS) inside the climbing span of a next-move corpus video (first to last next-move sample, which already
leaves out standing on the floor), at most GAP_S apart. The pose of an interval is the per-joint median over its
frames (visibility >= 0.5) of JOINTS, in statures, image y up, relative to the current interval's pelvis, so errors
are displacements on the wall.
Models give K hypotheses each:
  copy  : the current pose
  knn   : nearest training pairs on the current pose; hypothesis 1 adds the mean displacement of 10, the others one each
  place : nextmove_factor's top-K (limb, hold) at the end of the current interval (factor_top.csv, run it with
          --save-top): that limb's end goes to the hold centre, its elbow/knee half way, the rest moves by the mean
          displacement of the 10 nearest training pairs whose most-moved limb end was that limb
  mlp   : K-head MLP on the current pose and the nearest holds (offset, size, colour distance to the holds under the
          hands), winner-takes-all loss plus a head-choice softmax that picks hypothesis 1
Metrics in statures (x 170 = cm for a 1.70 m climber), over the target's visible joints: MPJPE of hypothesis 1 and the
minimum over the first k; the error of the limb end that moved most; the whole-body CM error (de Leva segments on
the joints); pelvis-aligned MPJPE (pose shape). End and CM errors are the main pair, read separately (no weights).
Subsets: all pairs, pairs where a limb end moved more than MIN_TRAVEL, and those split by whether the most-moved end
stopped on a detected hold (box + 0.05 stature) or off any (flags, smears, undetected holds). Folds by group as in
the next-move dataset.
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

from climbexp.com import find_static_intervals
from climbexp.config import ROOT, load_config
from nextmove_baselines import N_FOLDS, folds_by_group
from nextmove_dataset import group_of, img_groups

JOINTS = [0, 11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28, 31, 32]  # nose, shoulders, elbows, wrists, hips, knees, ankles, toes
J = {k: i for i, k in enumerate(JOINTS)}
HIPS = [J[23], J[24]]
LIMB = {0: (J[13], [J[15]]), 1: (J[14], [J[16]]), 2: (J[25], [J[27], J[31]]), 3: (J[26], [J[28], J[32]])}  # mid, ends
END = {0: J[15], 1: J[16], 2: J[31], 3: J[32]}  # the point placed on a hold
SPEED, MIN_MS, GAP_S, MIN_TRAVEL, N_HOLDS, K = 0.1, 300, 3.0, 0.1, 16, 5


def interval_pose(sk: pd.DataFrame, f0: int, f1: int, stature: float) -> np.ndarray:
    """(J, 2) median joint position over frames f0..f1 in statures, y up; NaN where never seen."""
    part = sk[(sk.frame_idx >= f0) & (sk.frame_idx <= f1) & (sk.visibility >= 0.5)]
    med = part.groupby("landmark_id")[["x_px", "y_px"]].median()
    out = np.full((len(JOINTS), 2), np.nan)
    for k, i in J.items():
        if k in med.index:
            out[i] = med.loc[k].to_numpy() * [1, -1] / stature
    return out


def video_pairs(bundle: Path, stature: float, span: tuple[float, float], with_gap: bool = False) -> list[dict]:
    """with_gap adds "gap": the joints (same frame as cur) at every frame strictly between the two intervals, NaN
    where not seen (visibility < 0.5), and "gap_ms"."""
    limbs = pd.read_parquet(bundle / "limbs.parquet")
    iv = find_static_intervals(limbs, stature, speed_threshold=SPEED, min_duration_ms=MIN_MS)
    mid = (iv.start_ms + iv.end_ms) / 2
    iv = iv[(mid >= span[0]) & (mid <= span[1])].reset_index(drop=True)
    if len(iv) < 2:
        return []
    sk = pd.read_parquet(bundle / "skeleton.parquet", columns=["frame_idx", "landmark_id", "x_px", "y_px", "visibility"])
    poses = [interval_pose(sk, r.start_frame, r.end_frame, stature) for r in iv.itertuples()]
    if with_gap:
        seen = sk[(sk.visibility >= 0.5) & sk.landmark_id.isin(JOINTS)]
        frames = np.full((int(max(sk.frame_idx.max(), iv.start_frame.max())) + 1, len(JOINTS), 2), np.nan)
        frames[seen.frame_idx.to_numpy(int), [J[k] for k in seen.landmark_id]] = np.c_[seen.x_px, -seen.y_px] / stature
    out = []
    for a, b in zip(range(len(iv) - 1), range(1, len(iv))):
        if (iv.start_ms[b] - iv.end_ms[a]) / 1000 > GAP_S:
            continue
        cur, nxt = poses[a], poses[b]
        pelvis = cur[HIPS].mean(0)
        if not np.isfinite(pelvis).all() or np.isfinite(nxt).all(1).sum() < 8:
            continue
        out.append(dict(video=bundle.name, end_ms=float(iv.end_ms[a]), cur=cur - pelvis, nxt=nxt - pelvis,
                        pelvis=pelvis, stature=stature))
        if with_gap:
            f0, f1 = int(iv.end_frame[a]), int(iv.start_frame[b])
            out[-1] |= {"gap": frames[f0 + 1:f1] - pelvis,
                        "gap_ms": float(iv.start_ms[b] - iv.end_ms[a])}
    return out


def hold_context(p: dict, holds: dict, lab: dict) -> np.ndarray:
    """(N_HOLDS, 7): nearest holds to the pelvis: offset, size, colour known, colour distance to the holds nearest
    each hand (route holds share a colour)."""
    ids = list(holds)
    xy = np.array([[holds[h][0], -holds[h][1]] for h in ids]) - p["pelvis"]
    wh = np.array([holds[h][2:4] for h in ids])
    col = np.array([lab.get(h, [np.nan] * 3) for h in ids], float)
    feats = np.zeros((N_HOLDS, 7))
    order = np.argsort(np.linalg.norm(xy, axis=1))[:N_HOLDS]
    under = []
    for e in (END[0], END[1]):
        hand = p["cur"][e]
        under.append(col[np.argmin(np.linalg.norm(xy - hand, axis=1))] if np.isfinite(hand).all() else np.full(3, np.nan))
    for r, i in enumerate(order):
        dist = [np.linalg.norm(col[i] - u) / 100 if np.isfinite(col[i]).all() and np.isfinite(u).all() else 1.0 for u in under]
        feats[r] = [*xy[i], *wh[i], float(np.isfinite(col[i]).all()), *dist]
    return feats


# Segment (mass fraction, proximal joint, distal joint, CM fraction from proximal), de Leva male as body_model.
SEGMENTS = [(0.0694, J[0], J[0], 0.0), (0.0271, J[11], J[13], 0.5772), (0.0271, J[12], J[14], 0.5772),
            (0.0223, J[13], J[15], 0.606), (0.0223, J[14], J[16], 0.606), (0.1416, J[23], J[25], 0.4095),
            (0.1416, J[24], J[26], 0.4095), (0.0570, J[25], J[27], 0.574), (0.0570, J[26], J[28], 0.574)]


def cm_of(P: np.ndarray) -> np.ndarray:
    """Whole-body CM (2,) from the joints; trunk CM 0.4486 of the way from the shoulder centre to the hip centre.
    NaN if a segment joint is missing."""
    sh, hip = P[[J[11], J[12]]].mean(0), P[HIPS].mean(0)
    parts = [(0.4346, sh + 0.4486 * (hip - sh))] + [(m, P[a] + f * (P[b] - P[a])) for m, a, b, f in SEGMENTS]
    return sum(m * c for m, c in parts) / sum(m for m, _ in parts)


def moved_limb(cur: np.ndarray, nxt: np.ndarray) -> tuple[int, float]:
    d = [np.linalg.norm(nxt[END[l]] - cur[END[l]]) if np.isfinite(nxt[END[l]]).all() and np.isfinite(cur[END[l]]).all()
         else -1.0 for l in range(4)]
    return int(np.argmax(d)), float(max(d))


def scores(hyp: np.ndarray, cur: np.ndarray, nxt: np.ndarray) -> dict:
    """hyp (K, J, 2) -> MPJPE@1, min@3, min@5, end error @1 / min@5, pelvis-aligned MPJPE @1."""
    vis = np.isfinite(nxt).all(1)
    hyp = np.where(np.isfinite(hyp), hyp, cur[None])  # unknown current joints stay put
    hyp = np.where(np.isfinite(hyp), hyp, 0.0)
    err = np.linalg.norm(hyp[:, vis] - nxt[vis], axis=-1).mean(1)
    limb, _ = moved_limb(cur, nxt)
    e = END[limb]
    end = np.linalg.norm(hyp[:, e] - nxt[e], axis=-1) if vis[e] else np.full(len(hyp), np.nan)
    shape = lambda P: P - P[HIPS].mean(0)
    sh = np.linalg.norm(shape(hyp[0])[vis] - shape(np.where(np.isfinite(nxt), nxt, 0))[vis], axis=-1).mean()
    cm = np.linalg.norm([cm_of(h) - cm_of(nxt) for h in hyp], axis=-1)  # NaN when the target misses a segment
    return {"mpjpe@1": err[0], "mpjpe@3": err[:3].min(), "mpjpe@5": err[:5].min(), "end@1": end[0], "end@5": np.nanmin(end) if
            np.isfinite(end).any() else np.nan, "cm@1": cm[0], "cm@5": np.nanmin(cm) if np.isfinite(cm).any() else np.nan,
            "shape@1": sh}


def flat(P: np.ndarray) -> np.ndarray:
    return np.r_[np.nan_to_num(P).ravel(), np.isfinite(P).all(1)]


def mean_disp(D: np.ndarray) -> np.ndarray:
    """Per-joint mean displacement ignoring missing ones (0 where none known)."""
    n = np.isfinite(D).sum(0)
    return np.where(n > 0, np.nansum(D, 0) / np.maximum(n, 1), 0.0)


def knn_hyp(Xtr: np.ndarray, Dtr: np.ndarray, x: np.ndarray, cur: np.ndarray) -> np.ndarray:
    nn_ = np.argsort(np.linalg.norm(Xtr - x, axis=1))[:10]
    return np.array([cur + mean_disp(Dtr[nn_])] + [cur + np.nan_to_num(Dtr[i]) for i in nn_[:K - 1]])


class Heads(nn.Module):
    def __init__(self, n_in: int, n_out: int):
        super().__init__()
        self.body = nn.Sequential(nn.Linear(n_in, 256), nn.ReLU(), nn.Dropout(0.1), nn.Linear(256, 256), nn.ReLU())
        self.pose, self.pick = nn.Linear(256, K * n_out), nn.Linear(256, K)

    def forward(self, x):
        h = self.body(x)
        return self.pose(h).view(len(x), K, -1), self.pick(h)


def fit_mlp(X: np.ndarray, D: np.ndarray, M: np.ndarray, seed: int, epochs: int = 300) -> Heads:
    """D: (n, J*2) target displacement, M: (n, J) target joint visible."""
    torch.manual_seed(seed)
    x, d, m = (torch.tensor(a, dtype=torch.float32) for a in (X, np.nan_to_num(D), M))
    net = Heads(x.shape[1], d.shape[1])
    opt = torch.optim.Adam(net.parameters(), 1e-3, weight_decay=1e-4)
    for _ in range(epochs):
        for b in torch.randperm(len(x)).split(256):
            pose, pick = net(x[b])
            err = ((pose - d[b][:, None]).view(len(b), K, -1, 2).norm(dim=-1) * m[b][:, None]).sum(-1) / m[b].sum(-1, keepdim=True).clamp(min=1)
            best = err.argmin(1)
            w = torch.full_like(err, 0.05 / (K - 1)).scatter(1, best[:, None], 0.95)  # relaxed winner-takes-all
            loss = (w * err).sum(1).mean() + 0.1 * nn.functional.cross_entropy(pick, best)
            opt.zero_grad(); loss.backward(); opt.step()
    return net.eval()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", type=Path, default=ROOT / "configs/default.yaml")
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--epochs", type=int, default=300)
    a = ap.parse_args()
    root = Path(load_config(a.config)["paths"]["output_dir"])
    nm = root / "_nextmove"
    s = np.load(nm / "samples.npz")
    holds = json.loads((nm / "holds.json").read_text(encoding="utf-8"))
    lab = json.loads((nm / "hold_lab.json").read_text(encoding="utf-8"))
    stature = pd.read_csv(root / "_corpus/corpus_summary.csv", encoding="utf-8-sig").set_index("video_id").stature_px
    spans = pd.DataFrame({"v": s["video"], "t": s["t_ms"]}).groupby("v").t.agg(["min", "max"])
    pairs = []
    for v, r in spans.iterrows():
        pairs += video_pairs(root / v, float(stature[v]), (r["min"], r["max"]))
    imgs = img_groups(spans.index)
    group = np.array([group_of(p["video"], imgs) for p in pairs])
    fold = folds_by_group(group)
    cur = np.stack([p["cur"] for p in pairs]); nxt = np.stack([p["nxt"] for p in pairs])
    disp = nxt - cur
    limb_moved, travel = zip(*(moved_limb(c, n) for c, n in zip(cur, nxt)))
    limb_moved, travel = np.array(limb_moved), np.array(travel)
    # Did the most-moved limb end stop on a detected hold (within its box plus 0.05 stature)?
    on_hold = np.zeros(len(pairs), bool)
    for i, p in enumerate(pairs):
        e = nxt[i][END[limb_moved[i]]] + p["pelvis"]
        hs = np.array(list(holds[p["video"]].values()), float).reshape(-1, 5)
        if np.isfinite(e).all() and len(hs):
            on_hold[i] = (np.all(np.abs(np.c_[hs[:, 0], -hs[:, 1]] - e) <= hs[:, 2:4] / 2 + 0.05, axis=1)).any()
    moved = travel > MIN_TRAVEL
    print(f"{len(pairs)} pairs from {len(set(p['video'] for p in pairs))} videos, {len(set(group))} groups; "
          f"moved > {MIN_TRAVEL} stature: {moved.mean():.0%}, of those ending on a detected hold {on_hold[moved].mean():.0%}", flush=True)

    # place: factor top-K at the sample nearest the end of the current interval
    top = pd.read_csv(nm / "factor_top.csv") if (nm / "factor_top.csv").exists() else None
    sample_of = []
    for p in pairs:
        i = np.where(s["video"] == p["video"])[0]
        j = i[np.argmin(np.abs(s["t_ms"][i] - p["end_ms"]))] if len(i) else -1
        sample_of.append(j if j >= 0 and abs(s["t_ms"][j] - p["end_ms"]) <= 300 else -1)
    by_sample = {} if top is None else {k: g.sort_values("rank")[["limb", "hold"]].to_numpy() for k, g in top.groupby("sample")}

    Xpose = np.stack([flat(c) for c in cur])
    Xhold = np.stack([hold_context(p, holds[p["video"]], lab.get(p["video"], {})).ravel() for p in pairs])
    X = np.c_[Xpose, Xhold]
    rows = []
    for seed in range(a.seeds):
        res = {m: [None] * len(pairs) for m in ("copy", "knn", "place", "mlp")}
        for f in range(N_FOLDS):
            tr, te = np.where(fold != f)[0], np.where(fold == f)[0]
            mu, sd = Xpose[tr].mean(0), Xpose[tr].std(0) + 1e-9
            Ztr = (Xpose[tr] - mu) / sd
            xm, xs = X[tr].mean(0), X[tr].std(0) + 1e-9
            net = fit_mlp((X[tr] - xm) / xs, disp[tr].reshape(len(tr), -1), np.isfinite(disp[tr]).all(-1), seed, a.epochs)
            with torch.no_grad():
                pose_te, pick_te = net(torch.tensor((X[te] - xm) / xs, dtype=torch.float32))
            for n, i in enumerate(te):
                c = cur[i]
                res["copy"][i] = scores(np.repeat(c[None], K, 0), c, nxt[i])
                z = (Xpose[i] - mu) / sd
                kh = knn_hyp(Ztr, disp[tr], z, c)
                res["knn"][i] = scores(kh, c, nxt[i])
                order = pick_te[n].argsort(descending=True).numpy()
                res["mlp"][i] = scores(c[None] + pose_te[n].numpy().reshape(K, -1, 2)[order], c, nxt[i])
                cand = by_sample.get(sample_of[i])
                if cand is None:
                    res["place"][i] = scores(kh, c, nxt[i])  # no classifier output here: fall back to knn
                    continue
                hyp = []
                for l, h in cand[:K]:
                    l = int(l)
                    pool = np.where(limb_moved[tr] == l)[0]  # rows of tr
                    pool = pool if len(pool) else np.arange(len(tr))
                    base = c + mean_disp(disp[tr][pool[np.argsort(np.linalg.norm(Ztr[pool] - z, axis=1))[:10]]])
                    hx = holds[pairs[i]["video"]].get(str(h))
                    if hx is not None:
                        target = np.array([hx[0], -hx[1]]) - pairs[i]["pelvis"]
                        mid, ends = LIMB[l]
                        shift = target - c[END[l]]
                        for e in ends:
                            base[e] = c[e] + shift
                        base[mid] = c[mid] + shift / 2
                    hyp.append(base)
                hyp += [kh[0]] * (K - len(hyp))
                res["place"][i] = scores(np.array(hyp), c, nxt[i])
        for m, r in res.items():
            t = pd.DataFrame(r)
            for name, keep in (("all", np.ones(len(t), bool)), ("moved", moved), ("moved_on_hold", moved & on_hold),
                               ("moved_off_hold", moved & ~on_hold)):
                rows.append({"seed": seed, "model": m, "subset": name, "n": int(keep.sum()), **t[keep].mean().to_dict()})
        print(f"seed {seed} done", flush=True)
    out = pd.DataFrame(rows)
    out.to_csv(nm / "nextpose_summary.csv", index=False)
    cm = out.groupby(["subset", "model"]).mean(numeric_only=True).drop(columns="seed")
    cols = [c for c in cm.columns if c != "n"]
    cm[cols] = (cm[cols] * 170).round(1)  # cm for a 1.70 m climber
    print(f"place had classifier output for {np.mean(np.array(sample_of) >= 0) if top is not None else 0:.0%} of pairs")
    print(cm.to_string())


if __name__ == "__main__":
    main()
