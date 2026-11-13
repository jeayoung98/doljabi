"""Next hand move from the stance alone, with and without the top hold: the step model a route planner would need.

A planner searching from the start holds to the top only knows hypothetical stances (which hold each hand is on),
not the pose a climber would take there, so the step model has to score (hand, hold) from hold geometry. Samples are
nextmove_baselines' before-release hand moves (released within MOVE_WITHIN_S of t) whose two hands are on known holds
and whose target is another detected hold. One listwise MLP scores every (hand, candidate hold) pair of a sample
(candidates: every hold of the video but the one the moving hand is on, the other hand's included = matching):
  stance: hand one-hot, candidate offset and distance from the moving hand's hold and from the other hand's hold,
          the other hand's hold offset from the moving hand's, candidate size and detector confidence, Lab colour
          distance from the two held holds (/100, 1 if unknown) and a colour-known flag, candidate is the other hand's hold
  --goal: candidate offset and distance to the top hold, the moving hand's offset to it, progress (how much nearer
          the top the candidate is than the moving hand's hold)
  --pose: that hand's row of nextmove_factor.limb_features (own offsets, velocity, contact, status, whole body)
Top hold of a video: the highest hold a hand stays on for >= TOP_MIN_FRAMES frames inside the labelled 'top'
segments (--labels), else anywhere in the video. Positions in statures, y up. Group 5-fold as everywhere.
Reports joint top-k of the true (hand, hold) pair, hand accuracy (pair probabilities summed per hand) next to the
fold's majority hand and "the lower hand moves", hold top-3 given the true hand, and the lower-hand nearest-up rule;
also over samples whose target is not the top hold itself.
"""
import argparse
import json
from pathlib import Path
import sys
import unicodedata

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import pandas as pd
import torch

from climbexp.config import ROOT, load_config
from climbexp.contacts import NONE, UNKNOWN
from nextmove_baselines import N_FOLDS, folds_by_group
from nextmove_factor import limb_features, standardise
from nextmove_holdmodel import fit, pack, scores_of

TOP_MIN_FRAMES = 5


def top_holds(root: Path, videos, holds: dict, labels: pd.DataFrame | None) -> dict:
    """video -> (top hold id, from the 'top' label?)."""
    out = {}
    for v in videos:
        b = root / v
        c = pd.read_parquet(b / "experiments/contacts/contacts.parquet", columns=["frame_idx", "limb", "hold_id", "inferred_hold"])
        c = c[c.limb.isin(["LH", "RH"])]
        lab = c.hold_id.where(c.inferred_hold.isna(), c.inferred_hold)
        seen = c[lab.isin(list(holds[v]))].assign(h=lab)
        in_top = np.zeros(len(seen), bool)
        if labels is not None:
            src = unicodedata.normalize("NFC", Path(json.loads((b / "meta.json").read_text(encoding="utf-8"))["source_path"]).name)
            for s, e in labels[(labels.file_name == src) & (labels.seg_type == "top")][["start_frame", "end_frame"]].to_numpy():
                in_top |= seen.frame_idx.between(s, e).to_numpy()
        for part, from_label in ((seen[in_top], True), (seen, False)):
            n = part.groupby("h").frame_idx.nunique()
            n = n[n >= TOP_MIN_FRAMES]
            if len(n):
                out[v] = (min(n.index, key=lambda h: holds[v][h][1]), from_label)  # image y down: highest = smallest
                break
    return out


CHROMA_MIN, HUE_MAX, L_MAX = 12.0, 20.0, 25.0
# 11/12 low-chroma band: two colours both at chroma >= CHROMA_LO but not both >= CHROMA_MIN are compared by hue within
# HUE_LOW (a dull or chalked purple at chroma 6 kept hue 280 like its route's chroma 28). Default since 11/12 (labelled
# mid-climb hand holds on the start+top route 81% -> 98%, all hand holds 66 -> 71%, route share 19 -> 23%);
# CHROMA_LO = CHROMA_MIN switches it off (the rule before 11/12).
CHROMA_LO, HUE_LOW = 5.0, 25.0


def cielab(c) -> np.ndarray:
    """OpenCV 8-bit Lab -> CIELab."""
    return np.array([c[0] * 100 / 255, c[1] - 128, c[2] - 128], float)


def same_colour(c1, c2) -> bool:
    """Hue rule (module doc) on two 8-bit Lab colours."""
    a, b = cielab(c1), cielab(c2)
    ca, cb = np.hypot(*a[1:]), np.hypot(*b[1:])
    d = np.degrees(np.arctan2(a[2], a[1]) - np.arctan2(b[2], b[1]))
    d = abs((d + 180) % 360 - 180)
    if ca >= CHROMA_MIN and cb >= CHROMA_MIN:
        return d <= HUE_MAX
    if ca >= CHROMA_LO and cb >= CHROMA_LO:
        return d <= HUE_LOW
    return ca < CHROMA_MIN and cb < CHROMA_MIN and abs(a[0] - b[0]) <= L_MAX


def stance_features(hv: dict, col: dict, own: str, other: str, h: int, ids: list, top: str | None = None,
                    colour: str = "cielab") -> np.ndarray:
    """(len(ids), F) rows for moving hand h from hold own (the other hand on other) to each candidate in ids.
    colour 'cielab': CIELab distance /100 to the two held holds plus same_colour flags; 'lab8': the first version,
    the distance in hold_lab.json's 8-bit Lab /100 (lightness weighs 2.55 times)."""
    xy = lambda k: np.array([hv[k][0], -hv[k][1]])
    C = np.array([xy(k) for k in ids])
    A, B = xy(own), xy(other)
    if colour == "lab8":
        cd = lambda ref: np.array([np.linalg.norm(np.subtract(col[k], col[ref])) / 100 if k in col and ref in col else 1.0 for k in ids])
    else:
        cd = lambda ref: np.array([[np.linalg.norm(cielab(col[k]) - cielab(col[ref])) / 100, float(same_colour(col[k], col[ref]))]
                                   if k in col and ref in col else [1.0, 0.0] for k in ids])
    f = [np.tile(np.eye(2)[h], (len(ids), 1)), C - A, C - B, np.linalg.norm(C - A, axis=1, keepdims=True),
         np.linalg.norm(C - B, axis=1, keepdims=True), np.tile(B - A, (len(ids), 1)), np.array([hv[k][2:5] for k in ids]),
         cd(own).reshape(len(ids), -1), cd(other).reshape(len(ids), -1), np.array([[k in col] for k in ids], float), np.array([[k == other] for k in ids], float)]
    if top is not None:
        G = xy(top)
        dg = np.linalg.norm(G - C, axis=1, keepdims=True)
        f += [G - C, dg, np.tile(G - A, (len(ids), 1)), np.linalg.norm(G - A) - dg]
    return np.concatenate(f, 1).astype(np.float32)


def features(d: dict, i: int, h: int, holds: dict, lab: dict, top: str | None, pose_row: np.ndarray | None,
             colour: str = "cielab") -> tuple[list, np.ndarray]:
    v = str(d["video"][i])
    own, other = str(d["hold_now"][i][h]), str(d["hold_now"][i][1 - h])
    ids = [k for k in holds[v] if k != own]
    f = stance_features(holds[v], lab.get(v, {}), own, other, h, ids, top, colour)
    return ids, f if pose_row is None else np.c_[f, np.tile(pose_row, (len(ids), 1))]


def hand_samples(out_dir: Path, labels: pd.DataFrame | None) -> tuple[dict, dict, dict, np.ndarray, dict]:
    """samples.npz, holds, hold colours, the before-release two-hands-known hand-move samples, top holds."""
    root = out_dir / "_nextmove"
    d = dict(np.load(root / "samples.npz"))
    holds = json.loads((root / "holds.json").read_text(encoding="utf-8"))
    lab = json.loads((root / "hold_lab.json").read_text(encoding="utf-8")) if (root / "hold_lab.json").exists() else {}
    base = pd.read_csv(root / "baseline_ranks.csv")
    s = base["sample"].to_numpy()
    hn = d["hold_now"][s]
    keep = ((base.dt_s >= 0).to_numpy() & (d["move_limb"][s] < 2) & ~np.isin(hn[:, :2], [NONE, UNKNOWN]).any(1)
            & np.array([all(str(x) in holds[str(v)] for x in (*h[:2], t)) for v, h, t in zip(d["video"][s], hn, d["move_to"][s])])
            & (d["move_to"][s] != hn[np.arange(len(s)), d["move_limb"][s].clip(0, 1)]))
    samples = s[keep]
    tops = top_holds(out_dir, sorted({str(v) for v in d["video"]}), holds, labels)
    return d, holds, lab, samples[[str(d["video"][i]) in tops for i in samples]], tops


def read_labels(path: Path | None) -> pd.DataFrame | None:
    if path is None:
        return None
    labels = pd.read_csv(path)
    labels["file_name"] = labels.file_name.astype(str).map(lambda s: unicodedata.normalize("NFC", s))
    return labels


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", type=Path, default=ROOT / "configs/default.yaml")
    ap.add_argument("--labels", type=Path, help="segment label CSV with 'top' segments")
    ap.add_argument("--goal", action="store_true")
    ap.add_argument("--pose", action="store_true")
    ap.add_argument("--feat-colour", choices=["cielab", "lab8"], default="cielab", help="colour columns (stance_features)")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--seeds", type=int, default=3)
    a = ap.parse_args()
    out_dir = Path(load_config(a.config)["paths"]["output_dir"])
    root = out_dir / "_nextmove"
    d, holds, lab, samples, tops = hand_samples(out_dir, read_labels(a.labels))
    vids = sorted({str(d["video"][i]) for i in samples})
    print(f"{len(samples)} before-release hand moves with both hands on known holds, {len(vids)} videos; top hold from "
          f"the 'top' label in {np.mean([tops[v][1] for v in vids]):.0%} of the videos", flush=True)

    pose = limb_features(d, samples)[0][..., 4:] if a.pose else None  # drop the limb one-hot
    hand = d["move_limb"][samples].astype(int)
    feats, targets, n_pairs, is_top = [], [], [], []
    for r, i in enumerate(samples):
        top = tops[str(d["video"][i])][0]
        rows, ids_all = [], []
        for h in (0, 1):
            ids, f = features(d, i, h, holds, lab, top if a.goal else None, None if pose is None else pose[r, h], a.feat_colour)
            rows.append(f); ids_all += [(h, k) for k in ids]
        feats.append(np.concatenate(rows))
        targets.append(ids_all.index((hand[r], str(d["move_to"][i]))))
        n_pairs.append(len(ids_all))
        is_top.append(str(d["move_to"][i]) == top)
    is_top = np.array(is_top)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    x, m = pack(feats, device)
    t = torch.tensor(targets, device=device)
    n1 = np.array([len(f) for f in feats]) // 2  # candidates per hand (same set size for both hands)
    fold = folds_by_group(d["group"][samples])

    # rules: the lower hand moves; to the nearest hold above it
    lower = np.array([int(holds[str(d["video"][i])][str(d["hold_now"][i][1])][1] > holds[str(d["video"][i])][str(d["hold_now"][i][0])][1]) for i in samples])
    rule_rank = []
    for r, f in enumerate(feats):
        rel, dist = f[:, 2:4], f[:, 6]
        score = -dist - 10 * (rel[:, 1] <= 0) - 100 * (f[:, 1] != lower[r])  # f[:, 1]: hand one-hot column 1 = RH
        rule_rank.append(1 + (score > score[targets[r]]).sum())
    rule_rank = np.array(rule_rank)

    rows = []
    for seed in range(a.seeds):
        rank, hand_pred, hold_rank = np.zeros(len(samples), int), np.zeros(len(samples), int), np.zeros(len(samples), int)
        majority = np.zeros(len(samples), int)
        for f in range(N_FOLDS):
            tr, te = np.where(fold != f)[0], np.where(fold == f)[0]
            z = standardise(x, m, tr)
            model = fit(z[tr], m[tr], t[tr], False, a.epochs, seed)
            with torch.no_grad():
                for b in np.array_split(te, max(1, len(te) // 256)):
                    lp = scores_of(model, z[b], m[b]).log_softmax(1).cpu().numpy()
                    for j, r in enumerate(b):
                        p, k = lp[j, :n_pairs[r]], n1[r]
                        rank[r] = 1 + (p > p[targets[r]]).sum()
                        hand_pred[r] = int(np.logaddexp.reduce(p[k:]) > np.logaddexp.reduce(p[:k]))
                        own = p[k * hand[r]:k * (hand[r] + 1)]
                        hold_rank[r] = 1 + (own > p[targets[r]]).sum()
            majority[te] = np.bincount(hand[tr], minlength=2).argmax()
        row = {"seed": seed, "n": len(samples), **{f"joint_top{k}": np.mean(rank <= k) for k in (1, 3, 5, 10)},
               "hand_acc": np.mean(hand_pred == hand), "majority": np.mean(majority == hand), "lower_hand": np.mean(lower == hand),
               "hold_top3": np.mean(hold_rank <= 3), "rule_joint_top3": np.mean(rule_rank <= 3),
               "joint_top3_not_top": np.mean(rank[~is_top] <= 3), "share_target_top": is_top.mean()}
        rows.append(row)
        print({k: round(v * 100, 1) if k not in ("seed", "n") else v for k, v in row.items()}, flush=True)
    out = pd.DataFrame(rows)
    tag = ("_goal" if a.goal else "") + ("_pose" if a.pose else "") + ("_lab8" if a.feat_colour == "lab8" else "")
    out.to_csv(root / f"goal_summary{tag}.csv", index=False)
    print(out.drop(columns=["seed"]).agg(["mean", "std"]).T.round(3).to_string())


if __name__ == "__main__":
    main()
