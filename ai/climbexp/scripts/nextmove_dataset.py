"""Frame-sampled next-move dataset: one sample every STEP_MS, targets are the next chunk and the next limb move.

Points are the four limb ends (limbs.parquet) and the CM (experiments/com/com.parquet), in statures, in the
bundle's (registered) pixel frame. For each sample time t the file keeps
  pos     : point positions at t - N_PAST*STEP .. t .. t + N_FUTURE*STEP  (n, N_PAST+1+N_FUTURE, 5, 2)
  contact : per limb at t, 1 on a hold, 0 free, 0.5 hidden (inferred holds count as on)  (n, 4)
  hold_now: per limb at t, the hold id or none/unknown  (n, 4)
  move_*  : the first limb move (experiments/contacts/moves.csv; regrips, moves where the limb travels under
            MIN_TRAVEL and moves landing with both feet on the floor dropped) not yet landed at t;
            move_dt_s = release - t, negative while that limb is already in flight; move_limb -1 if none
Times sit on a ms grid, not every n frames, because fps ranges 24-60. Samples with a missing point are dropped, and
so are samples outside [first release - LEAD_MS, last landing]: standing before the climb and getting off the wall
afterwards (copy error 3x the on-wall level) are not climbing, and so are samples with both feet on the floor
(on_floor). Videos without any hold change give no samples.
Uses the bundles stance_corpus.py marked ok (static or registered camera, duplicates removed).
--labels (the team's segment sheet as CSV) further keeps only samples inside hand-labelled 'move' segments.
group is the split key: route number for the numbered gym set, recording date for dated files, one IMG group.
Outputs data/processed/_nextmove/{samples.npz, holds.json}; holds.json maps video -> hold id -> [cx, cy, w, h]
in statures plus the detector confidence.
"""
import argparse
import json
from pathlib import Path
import re
import sys
import unicodedata

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import pandas as pd

from climbexp.config import ROOT, load_config
from climbexp.contacts import NONE, UNKNOWN
from climbexp.schema import LIMB_IDS

LIMBS = list(LIMB_IDS)
STEP_MS, N_PAST, N_FUTURE, LEAD_MS = 300, 2, 5, 2000
MIN_TRAVEL = 0.1  # statures; shorter "moves" are mostly relabels between adjacent or nested hold boxes
FLOOR_MS, FLOOR_TOL = 1000, 0.08


IMG_GAP = 20  # IMG_ numbers this close are one shooting session (same wall)


def img_groups(video_ids) -> dict[str, str]:
    """IMG_nnnn clips (no date in the name) grouped into sessions of consecutive numbers."""
    nums = sorted({int(m[1]) for v in video_ids if (m := re.match(r"IMG_(\d+)", v))})
    out, start = {}, None
    for i, n in enumerate(nums):
        if i == 0 or n - nums[i - 1] > IMG_GAP:
            start = n
        out[n] = f"IMG{start}"
    return {v: out[int(m[1])] for v in video_ids if (m := re.match(r"IMG_(\d+)", v))}


def group_of(video_id: str, imgs: dict[str, str] | None = None) -> str:
    """Split key: route number for the numbered gym set, recording date, IMG session, or the climber's name."""
    if m := re.match(r"(?:Copy_of_)?(\d{2})\d_[SF][DJ]", video_id):
        return f"route{m[1]}"
    if m := re.search(r"(20\d{2})_?(\d{2})_?(\d{2})", video_id):
        return "".join(m.groups())
    if video_id.startswith("IMG_"):
        return (imgs or {}).get(video_id, "IMG")
    if m := re.match(r"([^\W\d_]+)\d+_", video_id):  # name-numbered clips (one climber, one session)
        return m[1]
    return video_id


def next_moves(moves: pd.DataFrame, t: np.ndarray) -> np.ndarray:
    """Row index of the first move whose contact is after t, -1 if none (moves sorted by contact_ms)."""
    idx = np.searchsorted(moves.contact_ms.to_numpy(), t, side="right")
    return np.where(idx < len(moves), idx, -1)


def limb_travel(moves: pd.DataFrame, xy: np.ndarray, frames: np.ndarray) -> np.ndarray:
    """How far the moving limb end really went from release to landing, in statures (NaN if not seen)."""
    row = pd.Series(np.arange(len(frames)), index=frames)
    limb = moves.limb.map(LIMBS.index).to_numpy(int)
    a = xy[row.reindex(moves.release_frame).fillna(0).to_numpy(int), limb]
    b = xy[row.reindex(moves.contact_frame).fillna(0).to_numpy(int), limb]
    return np.linalg.norm(b - a, axis=-1)


def on_floor(xy: np.ndarray, state: np.ndarray, times: np.ndarray) -> np.ndarray:
    """Per frame: both feet free (not on a hold) and no higher than FLOOR_TOL above the floor line.

    The floor line is where the feet are in the first FLOOR_MS after the feet are first seen; clips start with the
    climber on the ground. ponytail: one image height for the floor, so a camera looking down at a deep mat
    blurs it; use the VGGT floor plane (fail-diag c5) if wall-base samples matter.
    """
    feet = xy[:, 2:4, 1]  # image y, down
    seen = np.isfinite(feet).all(1)
    if not seen.any():
        return np.zeros(len(xy), bool)
    first = times[seen][0]
    floor = np.median(feet[seen & (times <= first + FLOOR_MS)].max(1))
    with np.errstate(invalid="ignore"):
        return (feet > floor - FLOOR_TOL).all(1) & (state[:, 2:4] != 1).all(1)


def load_tracks(bundle: Path, stature: float) -> dict:
    """Per-frame points (statures), contact flags, held hold ids and floor mask, plus the cleaned moves and holds."""
    limbs = pd.read_parquet(bundle / "limbs.parquet").pivot(index="frame_idx", columns="limb", values=["x_px", "y_px"])
    com = pd.read_parquet(bundle / "experiments/com/com.parquet").set_index("frame_idx")
    contacts = pd.read_parquet(bundle / "experiments/contacts/contacts.parquet")
    holds = {h["hold_id"]: [*(np.array(h["center_px"]) / stature),
                            *(np.diff(np.reshape(h["bbox_px"], (2, 2)), axis=0)[0] / stature), h["confidence"]]
             for h in json.loads((bundle / "holds.json").read_text(encoding="utf-8"))}

    frames = com.index.to_numpy()
    times = com.timestamp_ms.to_numpy()
    xy = np.stack([np.stack([limbs[("x_px", l)].reindex(frames), limbs[("y_px", l)].reindex(frames)], -1) for l in LIMBS]
                  + [com[["com_x_px", "com_y_px"]].to_numpy()], 1) / stature  # (T, 5, 2)
    label = contacts.hold_id.where(contacts.inferred_hold.isna(), contacts.inferred_hold)
    state = (contacts.assign(on=np.select([label == UNKNOWN, label == NONE], [0.5, 0.0], 1.0))
             .pivot(index="frame_idx", columns="limb", values="on")[LIMBS].reindex(frames).to_numpy())
    held = contacts.assign(label=label).pivot(index="frame_idx", columns="limb", values="label")[LIMBS].reindex(frames)

    try:
        moves = pd.read_csv(bundle / "experiments/contacts/moves.csv")
    except pd.errors.EmptyDataError:  # no limb ever changed hold
        moves = pd.DataFrame(columns=["limb", "from_hold", "to_hold", "release_frame", "contact_frame",
                                      "release_ms", "contact_ms", "same_hold"])
    floor = on_floor(xy, state, times)
    landed_on_floor = floor[pd.Series(np.arange(len(frames)), index=frames).reindex(moves.contact_frame).fillna(0).to_numpy(int)]
    # Landing with both feet on the floor is a hand brushing a low box after a fall or jump-off, not a move.
    moves = moves[~moves.same_hold.astype(bool) & ~(limb_travel(moves, xy, frames) < MIN_TRAVEL) & ~landed_on_floor]
    moves = moves.sort_values("contact_ms").reset_index(drop=True)  # NaN travel is kept
    return dict(frames=frames, times=times, xy=xy, state=state, held=held, floor=floor, moves=moves, holds=holds)


def labelled_moves(labels: pd.DataFrame, bundle: Path, seg_types: tuple[str, ...] = ("move",)) -> np.ndarray:
    """[start, end] frame ranges of the hand-labelled climbing segments of this bundle's source video (may be empty)."""
    src = unicodedata.normalize("NFC", Path(json.loads((bundle / "meta.json").read_text(encoding="utf-8"))["source_path"]).name)
    seg = labels[(labels.file_name == src) & labels.seg_type.isin(seg_types)]
    return seg[["start_frame", "end_frame"]].to_numpy(int)


def build_video(bundle: Path, stature: float, segments: np.ndarray | None = None, group: str | None = None) -> tuple[dict, dict]:
    k = load_tracks(bundle, stature)
    frames, times, xy, state, held, floor, moves = (k[n] for n in ("frames", "times", "xy", "state", "held", "floor", "moves"))
    t = np.arange(times[0] + N_PAST * STEP_MS, times[-1] - N_FUTURE * STEP_MS, STEP_MS)
    offsets = np.arange(-N_PAST, N_FUTURE + 1) * STEP_MS
    nearest = np.clip(np.searchsorted(times, t[:, None] + offsets), 0, len(times) - 1)
    left = np.clip(nearest - 1, 0, None)
    nearest = np.where(abs(times[left] - (t[:, None] + offsets)) < abs(times[nearest] - (t[:, None] + offsets)), left, nearest)
    pos = xy[nearest]  # (n, steps, 5, 2)
    now = nearest[:, N_PAST]
    keep = np.isfinite(pos).all((1, 2, 3)) & np.isfinite(state[now]).all(1)
    keep &= (t >= moves.release_ms.min() - LEAD_MS) & (t <= moves.contact_ms.max())  # NaN for no moves -> drop all
    keep &= ~floor[now]
    if segments is not None:
        f = frames[now][:, None]
        keep &= ((f >= segments[:, 0]) & (f <= segments[:, 1])).any(1)

    m = moves.reindex(next_moves(moves, t))  # -1 -> all-NaN row
    rows = dict(video=np.full(len(t), bundle.name), group=np.full(len(t), group or group_of(bundle.name)), t_ms=t,
                frame=frames[now], pos=pos, contact=state[now], hold_now=held.to_numpy(str)[now],
                move_limb=m.limb.map({l: i for i, l in enumerate(LIMBS)}).fillna(-1).to_numpy(int),
                move_from=m.from_hold.fillna("").to_numpy(str), move_to=m.to_hold.fillna("").to_numpy(str),
                move_dt_s=(m.release_ms.to_numpy(float) - t) / 1000)
    return {key: v[keep] for key, v in rows.items()}, k["holds"]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/default.yaml")
    parser.add_argument("--labels", type=Path,
                        help="Segment label CSV (file_name, seg_type, start_frame, end_frame): keep only samples inside "
                             "'move' segments; videos without any move segment give no samples")
    parser.add_argument("--seg-types", default="move", help="comma-separated label seg_type values kept with --labels")
    args = parser.parse_args()
    root = Path(load_config(args.config)["paths"]["output_dir"])
    summary = pd.read_csv(root / "_corpus/corpus_summary.csv").query("status == 'ok'")
    labels = None
    if args.labels:
        labels = pd.read_csv(args.labels)
        labels["file_name"] = labels.file_name.astype(str).map(lambda s: unicodedata.normalize("NFC", s))
    parts, holds = [], {}
    imgs = img_groups(summary.video_id)
    seg_types = tuple(args.seg_types.split(","))
    for video, stature in zip(summary.video_id, summary.stature_px):
        if video.startswith("test"):
            continue
        try:
            rows, holds[video] = build_video(root / video, stature,
                                             None if labels is None else labelled_moves(labels, root / video, seg_types),
                                             group_of(video, imgs))
            parts.append(rows)
        except Exception as error:  # report and continue with the next bundle
            print(f"{video}: {type(error).__name__}: {error}")
    data = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    out = root / "_nextmove"
    out.mkdir(exist_ok=True)
    np.savez_compressed(out / "samples.npz", **data, step_ms=STEP_MS, n_past=N_PAST, points=np.array(LIMBS + ["CM"]))
    (out / "holds.json").write_text(json.dumps(holds), encoding="utf-8")
    has = data["move_limb"] >= 0
    print(f"{len(data['t_ms'])} samples from {len(set(data['video']))} videos, {len(set(data['group']))} groups; "
          f"next move known {has.mean():.0%}, within 2 s {np.mean(has & (data['move_dt_s'] <= 2)):.0%}")
    print(pd.Series(data["group"]).value_counts().to_string())
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
