"""Pick among trajectory hypotheses by quasi-static physical cost: does the physics add what the data lacks?

nexttraj.py --save-hyps gives, per moved still-pair, K mlp_mirror trajectories (ordered by the model's head choice)
between the observed start and end poses, and the observed path. Each path (start pose, every other of the T points,
end pose) is costed as movecost.py's obs variant: per frame the body is fitted to the 2D shoulders/hips/elbows/knees
with the limb ends fixed (other limbs at their start, the moving end on the path and AIR_N off the wall in between)
and the relaxed equilibrium gives the joint torques; costs joint_work, cm_work, peak_nm. The limbs holding at the
start come from the next-move sample nearest the end of the current interval (within 300 ms): on a hold, feet
otherwise smearing, free hands hang; pairs without a holding hand or two supports are skipped, as in movecost.
Hand ends are the wrist, foot ends the toe (movecost uses the hand / foot centre).
Reports, over the pairs where every path got every cost:
  selection: end / all-joint error of the hypothesis the model ranks first, of the cheapest one (per cost), the mean
             over hypotheses (a random pick), the best one (oracle) and the straight line
  climbers : the filmed path smoothed onto the hypotheses' basis (smooth()); the share of hypotheses cheaper than it (0.5 = the filmed move is no cheaper than the
             model's alternatives) and how often the filmed path is cheaper than the straight line
"""
import argparse
from multiprocessing import Pool
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import pandas as pd

from climbexp.config import ROOT, load_config
from climbexp.contacts import NONE, UNKNOWN
from movecost import AIR_N, BODY, LIMBS, MID_ID, ROOT_ID, fit_pose, path_cost
from nextpose import END, HIPS, J
from nexttraj import S, U, line, scores

COSTS = ("joint_work", "cm_work", "peak_nm")


def smooth(P: np.ndarray, lin: np.ndarray) -> np.ndarray:
    """The observed path (T, J, 2) as the straight line plus the least-squares fit of the hypotheses' sine basis on
    its seen points, so keypoint jitter does not add joint rotation (work) the smooth hypotheses cannot have."""
    out = lin.copy()
    for j in range(P.shape[1]):
        ok = np.isfinite(P[:, j]).all(1)
        if ok.sum() > S.shape[1]:
            c = np.linalg.lstsq(S[ok], P[ok, j] - lin[ok, j], rcond=None)[0]
            out[:, j] += S @ c
    return out


def to_obs(F: np.ndarray) -> dict:
    """Seen shoulders/hips/elbows/knees of one frame (J, 2) in statures as movecost observations (metres)."""
    return {(key, l): F[J[i]] * BODY.height for key, ids in (("roots", ROOT_ID), ("mids", MID_ID))
            for l, i in ids.items() if np.isfinite(F[J[i]]).all()}


def cost_pair(item: tuple) -> np.ndarray:
    """(n_paths, 3) costs of each path (T, J, 2) of one pair, NaN where the equilibrium failed."""
    cur, nxt, l, paths, held = item
    moving = LIMBS[l]
    start = {LIMBS[x]: np.r_[cur[END[x]] * BODY.height, 0.0] for x in range(4)}
    pelvis = cur[HIPS].mean(0) * BODY.height
    q0 = np.array([pelvis[0], pelvis[1] - 0.25, BODY.hip_wall_min + 0.15, 0, 0, 0, 0, 0, 0, 0])
    out = []
    for P in paths:
        frames = [cur, *P[1::2], nxt]
        q, seq = q0, []
        for k, F in enumerate(frames):
            e = {x: start[x] if x in held else None for x in LIMBS if x != moving}
            e[moving] = np.r_[F[END[l]] * BODY.height, 0.0 if k in (0, len(frames) - 1) else AIR_N]
            q, _ = fit_pose(to_obs(F), e, q)
            seq.append((q, e))
        c = path_cost(seq, moving, held)
        out.append([c[k] for k in COSTS])
    return np.array(out, float)


def held_at(labels: np.ndarray, cur: np.ndarray, moving: int) -> dict | None:
    held = {}
    for x, lab in enumerate(labels):
        if x == moving or not np.isfinite(cur[END[x]]).all():
            continue
        on = str(lab) not in (NONE, UNKNOWN)
        if on or LIMBS[x][1] == "F":
            held[LIMBS[x]] = "hold" if on else "smear"
    return held if any(x[1] == "H" for x in held) and len(held) >= 2 else None


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", type=Path, default=ROOT / "configs/default.yaml")
    ap.add_argument("--align", choices=["gap", "active"], default="gap")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--max-pairs", type=int, default=0, help="cost only the first N usable pairs (quick check)")
    a = ap.parse_args()
    nm = Path(load_config(a.config)["paths"]["output_dir"]) / "_nextmove"
    tag = "_active" if a.align == "active" else ""
    h = np.load(nm / f"nexttraj_hyps{tag}.npz")
    s = np.load(nm / "samples.npz")
    cur, nxt, limb, P, H = h["cur"], h["nxt"], h["limb"], h["path"], h["hyps"]
    lin = line(cur, nxt, U)
    Pf = np.stack([smooth(p, l) for p, l in zip(P, lin)])  # joints seen too rarely to fit stay on the line

    items, keep = [], []
    for i, (v, t) in enumerate(zip(h["video"], h["end_ms"])):
        j = np.where(s["video"] == v)[0]
        if not len(j):
            continue
        j = j[np.argmin(np.abs(s["t_ms"][j] - t))]
        held = held_at(s["hold_now"][j], cur[i], limb[i]) if abs(s["t_ms"][j] - t) <= 300 else None
        if held is not None and np.isfinite(H[i]).all():
            items.append((cur[i], nxt[i], int(limb[i]), [Pf[i], lin[i], *H[i]], held)); keep.append(i)
    if a.max_pairs:
        items, keep = items[:a.max_pairs], keep[:a.max_pairs]
    keep = np.array(keep)
    print(f"{len(keep)} of {len(limb)} pairs with a holding hand and two supports; costing {len(items) * (2 + H.shape[1])} paths", flush=True)
    with Pool(a.workers) as pool:
        C = np.stack(pool.map(cost_pair, items, chunksize=4))  # (n, 2 + K, 3): observed, straight, hypotheses
    np.savez_compressed(nm / f"nexttraj_cost{tag}.npz", pairs=keep, costs=C)
    ok = np.isfinite(C).all((1, 2))
    print(f"every path costed: {ok.mean():.0%} of them", flush=True)
    C, keep = C[ok], keep[ok]

    # error of every hypothesis and of the straight line on its own
    err = np.array([[[scores(x[None], P[i], cur[i], nxt[i], limb[i])[m] for m in ("end@1", "mpjpe@1")]
                     for x in (*H[i], lin[i])] for i in keep]) * 170  # (n, K + 1, 2) cm
    hyp, straight = err[:, :-1], err[:, -1]
    rows = {"model first": hyp[:, 0], "random (mean)": np.nanmean(hyp, 1), "oracle (best)": np.nanmin(hyp, 1),
            "straight line": straight}
    for c, name in enumerate(COSTS):
        rows[f"cheapest {name}"] = hyp[np.arange(len(keep)), C[:, 2:, c].argmin(1)]
    n_moved = np.array([sum(np.linalg.norm(nxt[i][END[x]] - cur[i][END[x]]) > 0.1 for x in range(4)) for i in keep])
    for name, sub in (("all", np.ones(len(keep), bool)), ("one limb", n_moved == 1), ("several limbs (dynos among them)", n_moved > 1)):
        print(f"-- {name}: {sub.sum()} pairs")
        print(pd.DataFrame({k: np.nanmean(v[sub], 0) for k, v in rows.items()}, index=["end_cm", "mpjpe_cm"]).T.round(2).to_string())
    for c, name in enumerate(COSTS):
        cheaper = (C[:, 2:, c] < C[:, [0], c]).mean()
        print(f"{name:10s}: hypotheses cheaper than the filmed path {cheaper:.0%}; filmed cheaper than the straight line "
              f"{np.mean(C[:, 0, c] < C[:, 1, c]):.0%}; median filmed / straight {np.median(C[:, 0, c] / C[:, 1, c]):.2f}")


if __name__ == "__main__":
    main()
