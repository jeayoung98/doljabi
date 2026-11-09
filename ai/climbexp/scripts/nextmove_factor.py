"""Factorised next move: p(limb) * p(hold | limb), on the samples and folds of nextmove_holdmodel.py.

The joint mode of nextmove_holdmodel.py (one softmax over every (limb, hold) pair) picks the limb worse than the
majority class. Here the two parts are trained apart and multiplied:
  p(limb): listwise MLP over the 4 limbs; each limb gets its one-hot, its offset from the CM at the last 3 steps, its
           last-step velocity, contact flag and hold status (on a hold / none / unknown), plus the whole-body state
           (all points minus CM at the last 3 steps, contact flags) shared by the 4 rows.
  p(hold | limb): the hold MLP trained on the true limb's block of the joint candidate set (every hold but the one
           that limb is on at t, colour compared with that hold) and applied to every limb's block. A sample whose
           target is the limb's own current hold (150, 24 before release) is left out of training and scored a miss.
           --keep-own keeps each limb's current hold as a candidate (the first version).
Reports limb accuracy (argmax p(limb)) next to the fold's majority limb and a kNN-10 vote on the same state, the
joint rank of the true (limb, hold) pair, and the hold rank given the true limb, all samples and before release.
The limb parts are trained twice: on all samples, and on before-release samples only for the before-release
numbers (trained on all, the limb scorer learns "the limb in the air moves", which fails when every limb is placed).
--motion wall|anchor appends past-motion columns (nextmove_motion.py) to the limb rows and to every hold candidate.
Before-release numbers are also split by time left before release (0-0.3, 0.3-1, >1 s).
--body appends whole-body columns (nextmove_body.py) to the limb rows and hold blocks, and to every hold candidate
the cosine between the head direction and the head -> hold direction (climbers look at the next hold).
Writes _nextmove/factor_summary[_colour][_keepown][_motion-*][_body].csv (one row per seed).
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
from nextmove_baselines import N_FOLDS, folds_by_group, knn
from nextmove_dataset import LIMBS
from nextmove_holdmodel import fit, pack, scores_of, training_set


def limb_features(d: dict, samples) -> tuple[np.ndarray, np.ndarray]:
    """(n, 4, F) rows for the limb scorer, and the (n, B) whole-body state they share."""
    now = int(d["n_past"])
    pos = d["pos"][samples, :now + 1] * [1, -1]  # (n, 3, 5, 2), y up
    rel = pos - pos[:, :, 4:5]
    body = np.concatenate([rel.reshape(len(rel), -1), d["contact"][samples]], 1)
    hold = d["hold_now"][samples]
    status = np.stack([(hold != "none") & (hold != "unknown"), hold == "none", hold == "unknown"], -1)
    own = np.concatenate([rel[:, :, :4].transpose(0, 2, 1, 3).reshape(len(rel), 4, -1),  # (n, 4, 6)
                          (pos[:, -1, :4] - pos[:, -2, :4]), d["contact"][samples][..., None], status], -1)
    return np.concatenate([np.broadcast_to(np.eye(4), (len(rel), 4, 4)), own,
                           np.broadcast_to(body[:, None], (len(rel), 4, body.shape[1]))], -1).astype(np.float32), body


MIRROR = [1, 0, 3, 2]  # LH<->RH, LF<->RF
ROUTE_LAB, REACH = 20.0, 0.6  # Lab distance for "same route colour", statures for "within reach"


def limb_hold_features(d: dict, samples, holds: dict, lab: dict) -> np.ndarray:
    """(n, 4, 4) per limb from the holds around its end (fixed rules, nothing learned, so no fold leakage):
    distance to the nearest hold above (its own hold excluded), distance to the nearest hold above with the route
    colour (Lab within ROUTE_LAB of a hold a hand is on), how many such holds lie within REACH, and the height gain
    to the nearest one. Distances in statures, capped at 1."""
    now = int(d["n_past"])
    out = np.zeros((len(samples), 4, 4), np.float32)
    for r, i in enumerate(samples):
        v = str(d["video"][i])
        ids = list(holds[v])
        H = np.array([holds[v][h][:2] for h in ids]) * [1, -1]  # y up
        col = lab.get(v, {})
        held = [str(h) for h in d["hold_now"][i][:2] if str(h) in col]
        route = np.array([bool(held) and h in col and min(np.linalg.norm(np.subtract(col[h], col[g])) for g in held) < ROUTE_LAB
                          for h in ids])
        for l in range(4):
            e = d["pos"][i, now, l] * [1, -1]
            if not np.isfinite(e).all():
                continue
            rel = H - e
            dist = np.linalg.norm(rel, axis=1)
            up = (rel[:, 1] > 0) & (np.array(ids) != str(d["hold_now"][i][l]))
            ru = up & route
            k = int(np.argmin(np.where(ru, dist, np.inf))) if ru.any() else -1
            out[r, l] = [min(dist[up].min(), 1.0) if up.any() else 1.0, min(dist[k], 1.0) if k >= 0 else 1.0,
                         float((ru & (dist < REACH)).sum()), rel[k, 1] if k >= 0 else 0.0]
    return out


def history_features(d: dict, samples, bundles: Path) -> np.ndarray:
    """(n, 4, 3) per limb from the contact moves before t (experiments/contacts/moves.csv, regrips dropped):
    log(1 + s since it last landed), log(1 + s since it last left a hold) (10 s if never), whether it made the last
    move. Climbers alternate limbs, so who moved last and who has waited longest are candidate cues."""
    moves = {}
    for v in {str(d["video"][i]) for i in samples}:
        try:
            m = pd.read_csv(bundles / v / "experiments/contacts/moves.csv")
            moves[v] = m[~m.same_hold.astype(bool)]
        except (FileNotFoundError, pd.errors.EmptyDataError):
            moves[v] = pd.DataFrame(columns=["limb", "release_ms", "contact_ms"])
    out = np.zeros((len(samples), 4, 3), np.float32)
    for r, i in enumerate(samples):
        m, t = moves[str(d["video"][i])], float(d["t_ms"][i])
        landed = m[m.contact_ms <= t]
        last = landed.sort_values("contact_ms").limb.iloc[-1] if len(landed) else None
        for l, name in enumerate(LIMBS):
            land = landed.contact_ms[landed.limb == name]
            left = m.release_ms[(m.limb == name) & (m.release_ms <= t)]
            out[r, l] = [np.log1p(min((t - land.max()) / 1000, 10) if len(land) else 10),
                         np.log1p(min((t - left.max()) / 1000, 10) if len(left) else 10), float(last == name)]
    return out


def mirror_limb_rows(x: np.ndarray) -> np.ndarray:
    """The limb_features rows (+ mirror-invariant columns after the first 50) of the left-right mirrored scene:
    rows and one-hots swap LH<->RH and LF<->RF, x offsets change sign, the body block swaps its points."""
    m = x[:, MIRROR].copy()
    m[..., :4] = m[..., MIRROR]
    m[..., [4, 6, 8, 10]] *= -1  # own offsets from the CM (3 steps) and velocity, x
    body = m[..., 16:46].reshape(*m.shape[:2], 3, 5, 2)[..., [*MIRROR, 4], :] * [-1, 1]
    m[..., 16:46] = body.reshape(*m.shape[:2], 30)
    m[..., 46:50] = m[..., 46:50][..., MIRROR]
    return m


def body_features(bd: dict, samples) -> np.ndarray:
    """(n, 4, E) whole-body columns per limb (body.npz from nextmove_body.py): the limb's bend, reach and reach change,
    then the shared head direction, trunk and shoulder/hip lines."""
    n = len(samples)
    shared = bd["shared"][samples]
    return np.concatenate([bd["per_limb"][samples], np.broadcast_to(shared[:, None], (n, 4, shared.shape[1]))], -1)


def gaze_features(head_pos: np.ndarray, head_dir: np.ndarray, video_holds: dict, ids: list) -> np.ndarray:
    """(m, 2) per (limb, hold) candidate: cosine between the head direction and head -> hold, and that distance."""
    v = (np.array([video_holds[h][:2] for _, h in ids]) - head_pos) * [1, -1]  # y up, statures
    dist = np.linalg.norm(v, axis=1)
    return np.c_[v @ head_dir / np.maximum(dist, 1e-9), dist].astype(np.float32)


def motion_features(mo: dict, samples, kind: str) -> np.ndarray:
    """(n, 4, E) past-motion columns per limb (motion.npz from nextmove_motion.py): the limb's own velocity over the
    3 windows and its tracked flag, then the shared CM velocity and acceleration; 'anchor' adds the CM velocity
    relative to the limbs that stayed on their hold, and its flags."""
    n = len(samples)
    own = np.concatenate([mo["limb_vel"][samples].reshape(n, 4, -1), mo["limb_ok"][samples][..., None]], -1)
    shared = [mo["cm_vel"][samples].reshape(n, -1), mo["cm_acc"][samples]]
    if kind == "anchor":
        shared += [mo["anchor_vel"][samples].reshape(n, -1), mo["anchor_ok"][samples]]
    shared = np.concatenate(shared, 1)
    return np.concatenate([own, np.broadcast_to(shared[:, None], (n, 4, shared.shape[1]))], -1).astype(np.float32)


def standardise(x: torch.Tensor, mask: torch.Tensor, tr: np.ndarray) -> torch.Tensor:
    rows = x[tr][mask[tr]]
    return ((x - rows.mean(0)) / (rows.std(0) + 1e-9)).masked_fill(~mask[..., None], 0)


def joint_rank(logp_limb: np.ndarray, logp_hold: list, limb: np.ndarray, hold: np.ndarray) -> np.ndarray:
    """Rank of the true pair under log p(limb) + log p(hold | limb); logp_hold[l]: (n, m) with -inf padding."""
    true = logp_limb[np.arange(len(limb)), limb] + np.stack(logp_hold, 1)[np.arange(len(limb)), limb, hold]
    true = np.where(hold >= 0, true, -np.inf)  # target not a candidate: every finite pair beats it
    return 1 + sum((logp_limb[:, [l]] + logp_hold[l] > true[:, None]).sum(1) for l in range(4))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", type=Path, default=ROOT / "configs/default.yaml")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--colour", action="store_true")
    ap.add_argument("--keep-own", action="store_true")
    ap.add_argument("--motion", choices=["none", "wall", "anchor"], default="none",
                    help="append past-motion columns to both parts: wall-frame velocities, or those plus the anchored CM velocity")
    ap.add_argument("--body", action="store_true",
                    help="append whole-body columns to both parts and a gaze cosine to every hold candidate")
    ap.add_argument("--limb-holds", action="store_true", help="limb scorer also sees the holds around each limb")
    ap.add_argument("--history", action="store_true", help="limb scorer also sees which limb moved last and when")
    ap.add_argument("--mirror", action="store_true", help="train the limb scorer on left-right mirrored copies too")
    ap.add_argument("--save-top", type=int, default=0,
                    help="write the first seed's out-of-fold top-k (limb, hold) pairs per sample to factor_top.csv")
    a = ap.parse_args()
    root = Path(load_config(a.config)["paths"]["output_dir"]) / "_nextmove"
    d = dict(np.load(root / "samples.npz"))
    holds = json.loads((root / "holds.json").read_text(encoding="utf-8"))
    base = pd.read_csv(root / "baseline_ranks.csv")
    samples = base["sample"].to_numpy()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    lab = json.loads((root / "hold_lab.json").read_text(encoding="utf-8")) if a.colour else None

    cand, feats, target = training_set(d, holds, samples, lab, joint=True, exclude_own=not a.keep_own)
    if a.body:
        bd = dict(np.load(root / "body.npz"))
        feats = [np.c_[f, gaze_features(bd["head_pos"][i], bd["head_dir"][i], holds[str(d["video"][i])], ids)]
                 for f, ids, i in zip(feats, cand, samples)]
    limb = d["move_limb"][samples].astype(int)
    of = [np.array([c[0] for c in ids]) for ids in cand]  # limb of each candidate row
    hold = np.array([t - (o < l).sum() if t >= 0 else -1 for t, o, l in zip(target, of, limb)])  # index in the limb's block
    x, m = pack([f[o == l] for l in range(4) for f, o in zip(feats, of)], device)  # one width for all 4 blocks
    x, m = x.view(4, len(limb), *x.shape[1:]), m.view(4, len(limb), -1)
    parts = ([motion_features(dict(np.load(root / "motion.npz")), samples, a.motion)] if a.motion != "none" else []) +             ([body_features(bd, samples)] if a.body else [])
    extra = np.concatenate(parts, -1).astype(np.float32) if parts else None  # (n, 4, E)
    if extra is not None:
        e = torch.from_numpy(extra.transpose(1, 0, 2).copy()).to(device)[:, :, None]  # (4, n, 1, E)
        x = torch.cat([x, e.expand(-1, -1, x.shape[2], -1)], -1)  # same columns for every candidate of the block
    blocks = list(zip(x, m))
    x_true, m_true = x[limb, np.arange(len(limb))], m[limb, np.arange(len(limb))]
    xl, X_state = limb_features(d, samples)
    if a.limb_holds:
        all_lab = json.loads((root / "hold_lab.json").read_text(encoding="utf-8")) if (root / "hold_lab.json").exists() else {}
        xl = np.concatenate([xl, limb_hold_features(d, samples, holds, all_lab)], -1)
    if a.history:
        xl = np.concatenate([xl, history_features(d, samples, root.parent)], -1)
    assert not (a.mirror and extra is not None), "--mirror does not mirror the motion/body columns"
    xlm = torch.from_numpy(mirror_limb_rows(xl)).to(device) if a.mirror else None
    xl = torch.from_numpy(xl if extra is None else np.concatenate([xl, extra], -1)).to(device)
    ml = torch.ones(xl.shape[:2], dtype=torch.bool, device=device)

    fold = folds_by_group(d["group"])[samples]
    before = (base.dt_s >= 0).to_numpy()
    regimes = {"": np.ones(len(limb), bool), "_before": before}  # _before: the use case, every limb still placed
    t_limb, t_hold = (torch.tensor(v, dtype=torch.long, device=device) for v in (limb, hold.clip(0)))
    rows = []
    for seed in range(a.seeds):
        logp_limb = {r: np.zeros((len(limb), 4)) for r in regimes}
        logp_hold = [np.full(tuple(m_true.shape), -np.inf) for _ in range(4)]
        majority, vote = ({r: np.zeros(len(limb), int) for r in regimes} for _ in range(2))
        for f in range(N_FOLDS):
            tr, te = np.where(fold != f)[0], np.where(fold == f)[0]
            for r, keep in regimes.items():  # limb parts trained and tested inside the regime
                rtr, rte = tr[keep[tr]], te[keep[te]]
                if xlm is None:
                    z = standardise(xl, ml, rtr)
                    model = fit(z[rtr], ml[rtr], t_limb[rtr], False, a.epochs, seed)
                else:  # mirrored copies of the training rows, labels swapped LH<->RH, LF<->RF
                    both, n = np.r_[rtr, rtr + len(xl)], len(xl)
                    za = standardise(torch.cat([xl, xlm]), torch.cat([ml, ml]), both)
                    t_m = torch.tensor(MIRROR, device=device)[t_limb[rtr]]
                    model = fit(za[both], torch.cat([ml, ml])[both], torch.cat([t_limb[rtr], t_m]), False, a.epochs, seed)
                    z = za[:n]
                with torch.no_grad():
                    logp_limb[r][rte] = scores_of(model, z[rte], ml[rte]).log_softmax(1).cpu().numpy()
                majority[r][rte] = np.bincount(limb[rtr], minlength=4).argmax()
                smu, ssd = X_state[rtr].mean(0), X_state[rtr].std(0) + 1e-9
                nn = knn((X_state[rtr] - smu) / ssd, (X_state[rte] - smu) / ssd, 10)
                vote[r][rte] = [np.bincount(limb[rtr][v], minlength=4).argmax() for v in nn]
            htr = tr[hold[tr] >= 0]
            rows_ = x_true[htr][m_true[htr]]
            mu, sd = rows_.mean(0), rows_.std(0) + 1e-9
            model = fit(((x_true[htr] - mu) / sd).masked_fill(~m_true[htr][..., None], 0), m_true[htr], t_hold[htr],
                        False, a.epochs, seed)
            with torch.no_grad():
                for l, (x, m) in enumerate(blocks):
                    for b in np.array_split(te, max(1, len(te) // 512)):
                        s = scores_of(model, ((x[b] - mu) / sd).masked_fill(~m[b][..., None], 0), m[b])
                        logp_hold[l][b] = s.log_softmax(1).cpu().numpy()
        own = np.stack(logp_hold, 1)[np.arange(len(limb)), limb]
        hr = np.where(hold >= 0, 1 + (own > own[np.arange(len(limb)), hold][:, None]).sum(1), 10 ** 6)
        row = {"seed": seed}
        for name, m in regimes.items():
            lp = logp_limb[name]
            jr = joint_rank(lp, logp_hold, limb, hold)
            row |= {f"limb_acc{name}": np.mean(lp[m].argmax(1) == limb[m]), f"majority{name}": np.mean(majority[name][m] == limb[m]),
                    f"knn10{name}": np.mean(vote[name][m] == limb[m]), f"limb_nll{name}": -lp[m, limb[m]].mean(),
                    **{f"joint_top{k}{name}": np.mean(jr[m] <= k) for k in (1, 3, 5, 10)},
                    **{f"hold_top{k}{name}": np.mean(hr[m] <= k) for k in (1, 3, 5, 10)}}
        held = before & np.isin(d["hold_now"][samples], ["none", "unknown"], invert=True).all(1)
        lp = logp_limb["_before"]  # every limb on a known hold, as when a user picks a still pose: no status cue
        row |= {"n_all_held": held.sum(), "limb_acc_all_held": np.mean(lp[held].argmax(1) == limb[held]),
                "majority_all_held": np.mean(majority["_before"][held] == limb[held]),
                "knn10_all_held": np.mean(vote["_before"][held] == limb[held]),
                "joint_top3_all_held": np.mean(joint_rank(lp, logp_hold, limb, hold)[held] <= 3)}
        jr = joint_rank(lp, logp_hold, limb, hold)
        for lo, hi in ((0, 0.3), (0.3, 1), (1, np.inf)):  # time left before release
            b = before & (base.dt_s.to_numpy() >= lo) & (base.dt_s.to_numpy() < hi)
            row |= {f"limb_acc_dt{lo}-{hi}": np.mean(lp[b].argmax(1) == limb[b]),
                    f"majority_dt{lo}-{hi}": np.mean(majority["_before"][b] == limb[b]),
                    f"joint_top3_dt{lo}-{hi}": np.mean(jr[b] <= 3), f"n_dt{lo}-{hi}": b.sum()}
        rows.append(row)
        if a.save_top and seed == 0:  # before-release limb part where it applies, as for the before numbers
            lp_all = np.where(before[:, None], logp_limb["_before"], logp_limb[""])
            top = []
            for i in range(len(limb)):
                pairs = [(lp_all[i, l] + logp_hold[l][i, j], l, h) for l in range(4)
                         for j, (_, h) in enumerate(c for c in cand[i] if c[0] == l) if np.isfinite(logp_hold[l][i, j])]
                for k, (s, l, h) in enumerate(sorted(pairs, reverse=True)[:a.save_top]):
                    top.append((samples[i], k, l, h, s))
            pd.DataFrame(top, columns=["sample", "rank", "limb", "hold", "logp"]).to_csv(root / "factor_top.csv", index=False)
        print({k: round(v * 100, 1) if "nll" not in k and k != "seed" and not k.startswith("n_") else round(v, 3) for k, v in row.items()}, flush=True)
    t = pd.DataFrame(rows)
    tag = (("_colour" if a.colour else "") + ("_keepown" if a.keep_own else "") + ("" if a.motion == "none" else "_motion-" + a.motion)
           + ("_body" if a.body else "") + ("_limbholds" if a.limb_holds else "") + ("_history" if a.history else "")
           + ("_mirror" if a.mirror else ""))
    t.to_csv(root / f"factor_summary{tag}.csv", index=False)
    print(t.drop(columns="seed").agg(["mean", "std"]).T.round(3).to_string())


if __name__ == "__main__":
    main()
