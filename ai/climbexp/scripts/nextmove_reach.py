"""Score the failing reach of failed clips: where was the limb going when the attempt ended?

The failing move never lands, so it has no contact label. Its target is estimated from the trajectory: between
release and an end frame, take the limb end's farthest point from where it left (max extension); the estimated
target is the hold whose centre is nearest that point, the hold it left excluded (estimate_target).
The estimator is checked on landed ascent moves of the labelled clips (end = landing frame) against their labels.

Failing reach (F clips): after the CM high point H (nextmove_failure.high_point_ms) the fall or retreat starts at
the first time the smoothed CM is FALL_DROP statures below its height at H. The failing reach is the last release,
from REACH_LEAD_MS before H up to that drop, of a limb that is still off any hold at the drop; it ends at the drop.
Clips where every limb is on a hold at the drop have no failing reach (a slip or letting go, not a reach).

Every reach is scored like the hold model's samples (state = last frame before release) by the out-of-fold model
of its route, with the estimated target. Controls are the landed ascent moves (release before H), also with their
estimated target, so estimation error hits both sides. surprise = -(log p + log n_candidates), as in
nextmove_failure.py. Outputs _nextmove/reaches.csv and sheet_reach.jpg (release frame | max-extension frame).

The automatic failing reach mostly catches walking off, climbing down or feet slipping in the fall, and hands are
hidden in most frames of these clips, so failing reaches can be labelled by hand instead:
  --kit writes _nextmove/failing_reach_labels.csv (one row per F clip, never overwritten once it exists) and
  _nextmove/label_kit/<video>_holds.jpg (first frame with every hold id). Watch the clip and fill per row:
    fail_time_s  player time (s) when the limb leaves its hold for the reach that fails
    limb         LH / RH / LF / RF
    target_hold  the hold id it was going for (from the hold map); leave empty if it cannot be told
  auto_* columns are this script's automatic guess, for reference only. Rows without limb and target are skipped.
A normal run then also scores the labelled reaches (kind "manual") against the landed ascent moves scored with
their contact labels (kind "landed_label"). Landed moves scored with the estimated target are kind "landed".
"""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import cv2
import numpy as np
import pandas as pd
import torch

from climbexp.config import ROOT, load_config
from climbexp.contacts import NONE, UNKNOWN
from nextmove_baselines import folds_by_group
from nextmove_dataset import LIMBS, STEP_MS, group_of, load_tracks
from nextmove_failure import LABEL, high_point_ms
from nextmove_holdmodel import candidate_features, cross_validate, pack, training_set
from nextmove_sheet import read_frame, tile

FALL_DROP, REACH_LEAD_MS = 0.15, 3000


def estimate_target(xy_limb: np.ndarray, start: int, end: int, centres: dict, exclude: str) -> tuple[str, int]:
    """Nearest hold centre to the farthest point from xy_limb[start] in start..end, and that frame index."""
    seg = xy_limb[start:end + 1]
    d = np.linalg.norm(seg - xy_limb[start], axis=1)
    far = start + int(np.nanargmax(np.where(np.isfinite(d), d, -1)))
    cand = {h: c for h, c in centres.items() if h != exclude}
    return min(cand, key=lambda h: np.hypot(*(np.asarray(cand[h]) - xy_limb[far]))), far


def drop_frame(times: np.ndarray, cm_y: np.ndarray, high_ms: float, window: int = 15) -> int:
    """First frame after the high point where the smoothed CM sits FALL_DROP statures below it (y down)."""
    y = pd.Series(cm_y).rolling(window, center=True, min_periods=1).median().to_numpy()
    h = int(np.searchsorted(times, high_ms))
    below = np.where(y[h:] > y[h] + FALL_DROP)[0]
    return h + int(below[0]) if len(below) else len(times) - 1


def reaches_of(video: str, k: dict) -> list[dict]:
    """The failing reach (F clips) and every landed ascent move, each with an estimated target."""
    times, xy, held = k["times"], k["xy"], k["held"].to_numpy(str)
    centres = {h: c[:2] for h, c in k["holds"].items()}
    high = high_point_ms(pd.DataFrame({"timestamp_ms": times, "com_y_px": xy[:, 4, 1]}))
    on_hold = ~np.isin(held, [NONE, UNKNOWN, "nan"])
    row = pd.Series(np.arange(len(k["frames"])), index=k["frames"])
    out = []
    for m in k["moves"][k["moves"].release_ms <= high].itertuples():
        r, c = int(row[m.release_frame]), int(row[m.contact_frame])
        est, far = estimate_target(xy[:, LIMBS.index(m.limb)], r, c, centres, m.from_hold)
        move = dict(video=video, limb=LIMBS.index(m.limb), release=r, far=far, from_hold=m.from_hold, label=m.to_hold, est=est)
        out += [dict(move, kind="landed", target_hold=est), dict(move, kind="landed_label", target_hold=m.to_hold)]
    if LABEL.match(video).group(2) == "F":
        drop = drop_frame(times, xy[:, 4, 1], high)
        release = on_hold[:-1] & ~on_hold[1:]  # release[i]: on a hold at frame i, off at i + 1
        window = (times[:-1] >= high - REACH_LEAD_MS) & (np.arange(len(times) - 1) < drop)
        found = [(i + 1, l) for l in range(4) if not on_hold[drop, l]
                 for i in np.where(release[:, l] & window)[0]]
        if found:
            r, l = max(found)
            est, far = estimate_target(xy[:, l], r, drop, centres, held[r - 1, l])
            out.append(dict(video=video, kind="failing", limb=l, release=r, far=far, from_hold=held[r - 1, l],
                            label="", est=est, target_hold=est))
    return out


def manual_reaches(video: str, k: dict, labels: pd.DataFrame) -> list[dict]:
    """Hand-labelled failing reaches of one clip: release at the frame nearest fail_time_s."""
    out = []
    for m in labels[labels.video == video].itertuples():
        r = max(1, int(np.argmin(abs(k["times"] - 1000 * float(m.fail_time_s)))))
        l = LIMBS.index(str(m.limb).strip().upper())
        target = str(m.target_hold).strip()
        out.append(dict(video=video, kind="manual", limb=l, release=r, far=r, from_hold=k["held"].to_numpy(str)[r - 1, l],
                        label=target, est="", target_hold=target))
    return out


def write_kit(processed: Path, root: Path) -> None:
    """Label template (kept if it exists) and a hold-id map per failed clip."""
    videos = sorted(p.name for p in processed.iterdir() if (m := LABEL.match(p.name)) and m.group(2) == "F")
    path = root / "failing_reach_labels.csv"
    if path.exists():
        print(f"{path} exists, kept as is")
    else:
        auto = pd.read_csv(root / "reaches.csv").query("kind == 'failing'").set_index("video") if (root / "reaches.csv").exists() else None
        rows = []
        for v in videos:
            meta = json.loads((processed / v / "meta.json").read_text(encoding="utf-8"))
            row = dict(video=v, source_path=meta["source_path"], fail_time_s="", limb="", target_hold="", note="")
            if auto is not None and v in auto.index:
                a = auto.loc[v]
                times = pd.read_parquet(processed / v / "experiments/com/com.parquet").timestamp_ms.to_numpy()
                row.update(auto_time_s=round(times[int(a.release)] / 1000, 2), auto_limb=LIMBS[int(a.limb)], auto_target=a.est)
            rows.append(row)
        pd.DataFrame(rows).to_csv(path, index=False, encoding="utf-8-sig")  # BOM so Excel shows Korean paths
        print(f"wrote {path} ({len(rows)} clips)")
    kit = root / "label_kit"
    kit.mkdir(exist_ok=True)
    for v in videos:
        meta = json.loads((processed / v / "meta.json").read_text(encoding="utf-8"))
        t0 = float(pd.read_parquet(processed / v / "experiments/com/com.parquet").timestamp_ms.iloc[0])
        image = read_frame(meta["source_path"], t0)  # frame 0: registered clips keep holds in its pixels
        for h in json.loads((processed / v / "holds.json").read_text(encoding="utf-8")):
            x0, y0, x1, y1 = map(int, h["bbox_px"])
            cv2.rectangle(image, (x0, y0), (x1, y1), (0, 255, 255), 2)
            for colour, width in (((0, 0, 0), 3), ((255, 255, 255), 1)):
                cv2.putText(image, h["hold_id"], (x0, max(12, y0 - 3)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, colour, width)
        (kit / f"{v}_holds.jpg").write_bytes(cv2.imencode(".jpg", image)[1].tobytes())  # imwrite fails on non-ASCII paths
    print(f"hold maps in {kit}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/default.yaml")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--kit", action="store_true", help="write the hand-label template and hold maps, then stop")
    args = parser.parse_args()
    processed = Path(load_config(args.config)["paths"]["output_dir"])
    root = processed / "_nextmove"
    if args.kit:
        return write_kit(processed, root)
    path = root / "failing_reach_labels.csv"
    labels = (pd.read_csv(path, dtype=str).dropna(subset=["fail_time_s", "limb", "target_hold"]) if path.exists()
              else pd.DataFrame(columns=["video"]))
    d = dict(np.load(root / "samples.npz"))
    holds = json.loads((root / "holds.json").read_text(encoding="utf-8"))
    stature = pd.read_csv(processed / "_corpus/corpus_summary.csv").set_index("video_id").stature_px
    fold_of = dict(zip(d["group"], folds_by_group(d["group"])))

    reaches, feats, tracks = [], [], {}
    for v in sorted({v for v in set(d["video"]) if LABEL.match(v)} | set(labels.video)):  # V clips have no samples
        k = tracks[v] = load_tracks(processed / v, stature[v])
        times = k["times"]
        for r in reaches_of(v, k) + manual_reaches(v, k, labels):
            now = r["release"] - 1
            prev = int(np.argmin(abs(times - (times[now] - STEP_MS))))
            pos, before = k["xy"][now], k["xy"][prev]
            if not (np.isfinite(pos).all() and np.isfinite(before).all() and np.isfinite(k["state"][now]).all()):
                continue  # a point not seen at release: the model has no state to score
            ids, f = candidate_features(pos, before, r["limb"], k["state"][now], k["held"].to_numpy(str)[now],
                                        k["holds"], r["from_hold"])
            if r["target_hold"] not in ids:
                print(f"skipped {v} {r['kind']}: {r['target_hold']} is not a candidate hold")
                continue
            reaches.append({**r, "outcome": LABEL.match(v).group(2), "route": LABEL.match(v).group(1),
                            "target": ids.index(r["target_hold"]), "n_candidates": len(ids)})
            feats.append(f)
    table = pd.DataFrame(reaches)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    base = pd.read_csv(root / "baseline_ranks.csv")
    _, train_feats, target = training_set(d, holds, base["sample"])
    x, mask = pack(train_feats, device)
    qx, qmask = pack(feats, device)
    queries = (qx, qmask, torch.tensor(table.target.to_numpy(), device=device),
               table.video.map(lambda v: fold_of[group_of(v)]).to_numpy())
    fold = folds_by_group(d["group"])[base["sample"]]
    *_, qrank, qlogp = cross_validate(x, mask, torch.tensor(target, device=device), fold, False, args.epochs, 0, [], queries)
    table["rank"], table["surprise"] = qrank, -(qlogp + np.log(table.n_candidates))
    table.to_csv(root / "reaches.csv", index=False)

    landed = table[table.kind == "landed"]  # scored with the estimated target
    print(f"estimator on {len(landed)} landed ascent moves: estimate = contact label {np.mean(landed.est == landed.label):.0%}")
    print(table.groupby(["outcome", "kind"]).agg(clips=("video", "nunique"), n=("rank", "size"), surprise=("surprise", "mean"),
                                                 top3=("rank", lambda r: np.mean(r <= 3))).round(3).to_string())
    failing = table[table.kind == "failing"]
    print(failing[["video", "limb", "from_hold", "est", "rank", "n_candidates", "surprise"]].round(2).to_string(index=False))
    print(f"F clips without a failing reach: {sorted(set(table[table.outcome == 'F'].video) - set(failing.video))}")
    manual = table[table.kind == "manual"]
    if len(manual):
        print(f"\nhand-labelled failing reaches ({len(manual)}); compare with the landed_label rows above:")
        print(manual[["video", "limb", "from_hold", "target_hold", "rank", "n_candidates", "surprise"]].round(2).to_string(index=False))

    tiles = []
    for r in failing.itertuples():
        meta = json.loads((processed / r.video / "meta.json").read_text(encoding="utf-8"))
        k, s = tracks[r.video], stature[r.video]
        hold_px = {h["hold_id"]: h for h in json.loads((processed / r.video / "holds.json").read_text(encoding="utf-8"))}
        for frame, what in ((r.release - 1, "release"), (r.far, "max reach")):
            caption = f"{r.video[:9]} {LIMBS[r.limb]} {what} rank {r.rank}"
            tiles.append(tile(read_frame(meta["source_path"], float(k["times"][frame])), hold_px, k["xy"][frame] * s,
                              r.limb, r.est, [], caption, s, 420))
    if tiles:
        tiles += [np.zeros_like(tiles[0])] * (-len(tiles) % 4)
        sheet = np.vstack([np.hstack(tiles[i:i + 4]) for i in range(0, len(tiles), 4)])
        (root / "sheet_reach.jpg").write_bytes(cv2.imencode(".jpg", sheet)[1].tobytes())  # imwrite fails on non-ASCII paths


if __name__ == "__main__":
    main()
