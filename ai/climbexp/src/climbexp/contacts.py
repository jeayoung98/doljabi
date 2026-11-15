"""Limb-to-hold contact states from saved landmarks and hold outlines (rule baseline).

Per frame and limb the label is one of:
  * a hold_id  - a visible limb point lies within `enter` of that hold's outline and the
                 limb is nearly still, kept with hysteresis (`stay`) and a minimum duration;
  * "none"     - the limb is visible but no hold qualifies (moving, or in the air);
  * "unknown"  - every point of the limb is below the visibility threshold, so the
                 position is a model guess and no decision is made.
Hidden ("unknown") runs sitting between two runs on the same hold get `inferred_hold`,
which keeps "probably still holding" separate from what was observed.

Distances use the hold polygon (SAM outline) when present, else its box, and are divided
by the stature in px (see com.estimate_stature_px) so thresholds do not depend on video
resolution. This is proximity, not contact force: a hand passing in front of a hold and
pausing there is indistinguishable in 2D.
"""
import cv2
import numpy as np
import pandas as pd

from .schema import LIMB_IDS

NONE, UNKNOWN = "none", "unknown"
DEFAULTS = {"enter": 0.02, "stay": 0.035, "speed": 0.15, "visibility": 0.5, "min_duration_ms": 300,
            "merge_gap_ms": 200, "smooth_window": 9, "regrip_frames": 45,
            "occlusion": False, "occlusion_margin": 0.05, "head_radius": 0.08, "thigh_radius": 0.075}  # see body_occluded


def hold_shapes(holds: list[dict]) -> tuple[list[str], list[np.ndarray], np.ndarray, list[str]]:
    """Outline (polygon, else box corners) per hold, plus boxes for a fast prefilter."""
    ids, contours, boxes, sources = [], [], [], []
    for hold in holds:
        x1, y1, x2, y2 = hold["bbox_px"]
        if hold.get("polygon_px"):
            points, source = np.asarray(hold["polygon_px"], np.float32), "polygon"
        else:
            points, source = np.float32([[x1, y1], [x2, y1], [x2, y2], [x1, y2]]), "bbox"
        ids.append(hold["hold_id"]); contours.append(points.reshape(-1, 1, 2)); boxes.append([x1, y1, x2, y2])
        sources.append(source)
    return ids, contours, np.asarray(boxes, float), sources


def gap_to_holds(x: float, y: float, contours: list, boxes: np.ndarray, limit_px: float) -> tuple[int, float]:
    """Nearest hold index and gap in px (0 inside the outline); (-1, inf) if none within limit.
    Inside several outlines (a hold on a volume, overlapping outlines) the smallest outline wins (11/12)."""
    dx = np.maximum(np.maximum(boxes[:, 0] - x, 0), x - boxes[:, 2])
    dy = np.maximum(np.maximum(boxes[:, 1] - y, 0), y - boxes[:, 3])
    best, best_gap, best_area = -1, np.inf, np.inf
    for i in np.flatnonzero(np.hypot(dx, dy) <= limit_px):
        gap = max(0.0, -cv2.pointPolygonTest(contours[i], (float(x), float(y)), True))
        area = cv2.contourArea(contours[i]) if gap == 0 else np.inf
        if gap < best_gap or (gap == 0 and area < best_area):
            best, best_gap, best_area = int(i), gap, area
    return best, best_gap


def _runs(values: list) -> list[tuple[int, int, object]]:
    """Run-length encode a list into (start, end_inclusive, value)."""
    runs, start = [], 0
    for i in range(1, len(values) + 1):
        if i == len(values) or values[i] != values[start]:
            runs.append((start, i - 1, values[start]))
            start = i
    return runs


def body_occluded(xs: np.ndarray, ys: np.ndarray, wide: dict, stature_px: float, p: dict) -> np.ndarray:
    """(frames, points) True where a limb point lies on the climber's own body: the trunk (shoulder-hip quad,
    widened by occlusion_margin statures), the head (head_radius around the nose) or a thigh (within thigh_radius
    of a hip-knee segment). Seen from behind, a hand there is covered by the body, and a foot on a thigh is a
    misplaced point; a pose model that still places them (RTMW does) puts the limb on whatever hold is behind the
    body. Thresholds were read off 40 hand-checked RTMW contacts (2026-11-09), so they are tuned, not validated."""
    xy = lambda i: np.c_[wide["x_px"][i].to_numpy(), wide["y_px"][i].to_numpy()]
    quad = np.stack([xy(i) for i in (11, 12, 24, 23)], 1)
    nose, thighs = xy(0), [(xy(23), xy(25)), (xy(24), xy(26))]
    margin, radius, thigh = (p[k] * stature_px for k in ("occlusion_margin", "head_radius", "thigh_radius"))
    out = np.zeros(xs.shape, bool)
    for f in range(len(xs)):
        trunk = quad[f].astype(np.float32) if np.isfinite(quad[f]).all() else None
        for k in range(xs.shape[1]):
            pt = np.array([xs[f, k], ys[f, k]])
            if not np.isfinite(pt).all():
                continue
            hit = trunk is not None and cv2.pointPolygonTest(trunk, (float(pt[0]), float(pt[1])), True) >= -margin
            hit = hit or (np.isfinite(nose[f]).all() and np.linalg.norm(pt - nose[f]) <= radius)
            for a, b in thighs:
                if not hit and np.isfinite(a[f]).all() and np.isfinite(b[f]).all():
                    d = b[f] - a[f]
                    t = np.clip((pt - a[f]) @ d / max(d @ d, 1e-9), 0, 1)
                    hit = np.linalg.norm(pt - (a[f] + t * d)) <= thigh
            out[f, k] = hit
    return out


def label_contacts(skeleton: pd.DataFrame, holds: list[dict], stature_px: float, params: dict | None = None) -> pd.DataFrame:
    """Per-frame, per-limb contact labels with the evidence used for each decision."""
    p = {**DEFAULTS, **(params or {})}
    ids, contours, boxes, sources = hold_shapes(holds)
    frames = np.sort(skeleton.frame_idx.unique())
    times = skeleton.groupby("frame_idx").timestamp_ms.first().loc[frames].to_numpy()
    wide = {c: skeleton.pivot(index="frame_idx", columns="landmark_id", values=c).sort_index() for c in ("x_px", "y_px", "visibility")}
    limit = p["stay"] * stature_px
    rows = []
    for limb, landmark_ids in LIMB_IDS.items():
        xs = wide["x_px"][landmark_ids].to_numpy(); ys = wide["y_px"][landmark_ids].to_numpy()
        vis = wide["visibility"][landmark_ids].fillna(0).to_numpy()
        seen = vis >= p["visibility"]
        if p["occlusion"]:  # wrist / heel on the body: the whole hand / foot is hidden (fingers come from the same guess)
            seen &= ~body_occluded(xs[:, :1], ys[:, :1], wide, stature_px, p)
        # Limb speed from the visibility-weighted mean of all its points (no threshold, so the point
        # does not jump when one landmark crosses the visibility cut), median-smoothed (statures / s).
        w = vis
        cx = np.where(w.sum(1) > 0, (np.nan_to_num(xs) * w).sum(1) / np.maximum(w.sum(1), 1e-9), np.nan)
        cy = np.where(w.sum(1) > 0, (np.nan_to_num(ys) * w).sum(1) / np.maximum(w.sum(1), 1e-9), np.nan)
        sx = pd.Series(cx).interpolate(limit_area="inside").rolling(p["smooth_window"], center=True, min_periods=1).median()
        sy = pd.Series(cy).interpolate(limit_area="inside").rolling(p["smooth_window"], center=True, min_periods=1).median()
        speed = np.hypot(np.gradient(sx.to_numpy(), times / 1000), np.gradient(sy.to_numpy(), times / 1000)) / stature_px
        index = {h: i for i, h in enumerate(ids)}
        labels, gaps, holds_near, current = [], [], [], None
        for f in range(len(frames)):
            if not seen[f].any():  # every limb point hidden: no decision, keep the current hold in memory
                labels.append(UNKNOWN); gaps.append(np.nan); holds_near.append(None); continue
            best, gap, on_current = -1, np.inf, np.inf
            for k in np.flatnonzero(seen[f]):  # closest of the visible points (fingers, wrist / heel, toe)
                i, g = gap_to_holds(xs[f, k], ys[f, k], contours, boxes, limit)
                if g < gap:
                    best, gap = i, g
                if current is not None:
                    on_current = min(on_current, max(0.0, -cv2.pointPolygonTest(contours[index[current]], (float(xs[f, k]), float(ys[f, k])), True)))
            gaps.append(gap / stature_px if np.isfinite(gap) else np.nan)
            holds_near.append(ids[best] if best >= 0 else None)
            still = speed[f] < p["speed"]
            # Hysteresis: stay on the current hold while within `stay` of it, even if a neighbour is nearer;
            # enter a new hold only within `enter`.
            if current is not None and still and on_current / stature_px <= p["stay"]:
                labels.append(current)
            elif best >= 0 and still and gap / stature_px <= p["enter"]:
                current = ids[best]; labels.append(current)
            else:
                current = None; labels.append(NONE)
        labels = _bridge_regrips(labels, np.c_[sx.to_numpy(), sy.to_numpy()] / stature_px, p)
        labels = _clean_runs(labels, times, p)
        inferred = _infer_hidden(labels)
        for f, frame in enumerate(frames):
            rows.append({"frame_idx": int(frame), "timestamp_ms": times[f], "limb": limb, "hold_id": labels[f],
                         "inferred_hold": inferred[f], "nearest_hold": holds_near[f], "gap_stature": gaps[f],
                         "speed_stature_s": speed[f], "max_visibility": float(vis[f].max())})
    table = pd.DataFrame(rows)
    geometry = dict(zip(ids, sources))
    table["hold_geometry"] = table.hold_id.map(geometry)
    return table


def _bridge_regrips(labels: list, position: np.ndarray, p: dict) -> list:
    """A short lift that never leaves the hold's vicinity is a regrip, not a move.

    A none run of at most regrip_frames between two runs on the same hold is relabelled
    as that hold when the limb stays within 2 x stay (statures) of where it let go.
    """
    labels = list(labels)
    runs = _runs(labels)
    for k in range(1, len(runs) - 1):
        s, e, v = runs[k]
        hold = runs[k - 1][2]
        if v == NONE and hold == runs[k + 1][2] and hold not in (NONE, UNKNOWN) and e - s + 1 <= p["regrip_frames"] \
                and np.nanmax(np.hypot(*(position[s:e + 1] - position[max(s - 1, 0)]).T), initial=0) <= 2 * p["stay"]:
            labels[s:e + 1] = [hold] * (e - s + 1)
    return labels


def _clean_runs(labels: list, times: np.ndarray, p: dict) -> list:
    """Bridge short same-hold gaps, then drop hold runs shorter than min_duration_ms."""
    labels = list(labels)
    runs = _runs(labels)
    for k in range(1, len(runs) - 1):
        s, e, v = runs[k]
        prev, nxt = runs[k - 1][2], runs[k + 1][2]
        if v != UNKNOWN and prev == nxt and prev not in (NONE, UNKNOWN) and times[e] - times[s] <= p["merge_gap_ms"]:
            labels[s:e + 1] = [prev] * (e - s + 1)
    for s, e, v in _runs(labels):
        if v not in (NONE, UNKNOWN) and times[e] - times[s] < p["min_duration_ms"]:
            labels[s:e + 1] = [NONE] * (e - s + 1)
    return labels


def _infer_hidden(labels: list) -> list:
    """Hold id for unknown runs bounded by the same hold on both sides, else None."""
    out = [None] * len(labels)
    runs = _runs(labels)
    for k in range(1, len(runs) - 1):
        s, e, v = runs[k]
        if v == UNKNOWN and runs[k - 1][2] == runs[k + 1][2] and runs[k - 1][2] not in (NONE, UNKNOWN):
            out[s:e + 1] = [runs[k - 1][2]] * (e - s + 1)
    return out


def contact_states(contacts: pd.DataFrame, use_inferred: bool = True) -> pd.DataFrame:
    """Intervals of constant (LH, RH, LF, RF) labels. Hidden-but-inferred holds count when use_inferred."""
    label = contacts.hold_id.where(~(use_inferred & contacts.inferred_hold.notna()), contacts.inferred_hold)
    wide = contacts.assign(label=label).pivot(index="frame_idx", columns="limb", values="label")[list(LIMB_IDS)].sort_index()
    times = contacts.groupby("frame_idx").timestamp_ms.first().loc[wide.index].to_numpy()
    tuples = [tuple(r) for r in wide.to_numpy()]
    rows = []
    for s, e, v in _runs(tuples):
        rows.append({"start_frame": int(wide.index[s]), "end_frame": int(wide.index[e]), "start_ms": times[s],
                     "end_ms": times[e], **dict(zip(LIMB_IDS, v)),
                     "n_on_holds": sum(x not in (NONE, UNKNOWN) for x in v), "n_unknown": sum(x == UNKNOWN for x in v)})
    states = pd.DataFrame(rows)
    states.insert(0, "state_id", range(len(states)))
    return states


def extract_moves(contacts: pd.DataFrame, use_inferred: bool = True) -> pd.DataFrame:
    """Per limb: leaving one hold and the next hold it lands on (through none/unknown)."""
    rows = []
    for limb, part in contacts.sort_values("frame_idx").groupby("limb", sort=False):
        label = part.hold_id.where(~(use_inferred & part.inferred_hold.notna()), part.inferred_hold).tolist()
        t = part.timestamp_ms.to_numpy(); f = part.frame_idx.to_numpy()
        held = [(s, e, v) for s, e, v in _runs(label) if v not in (NONE, UNKNOWN)]
        for (s0, e0, a), (s1, e1, b) in zip(held, held[1:]):
            between = set(label[e0 + 1:s1])
            rows.append({"limb": limb, "from_hold": a, "to_hold": b, "release_frame": int(f[e0]), "contact_frame": int(f[s1]),
                         "release_ms": t[e0], "contact_ms": t[s1], "flight_ms": t[s1] - t[e0],
                         "hidden_during": UNKNOWN in between, "same_hold": a == b})
    return pd.DataFrame(rows).sort_values("contact_ms").reset_index(drop=True) if rows else pd.DataFrame(rows)


def label_template(contacts: pd.DataFrame, every_ms: float = 2000) -> pd.DataFrame:
    """Frames to hand-label (regular grid plus every automatic change) with empty limb columns."""
    times = contacts.groupby("frame_idx").timestamp_ms.first()
    grid = {int(times.index[np.argmin(abs(times.to_numpy() - t))]) for t in np.arange(times.min(), times.max(), every_ms)}
    changes = set()
    for _, part in contacts.sort_values("frame_idx").groupby("limb"):
        lab = part.hold_id.to_numpy(); fr = part.frame_idx.to_numpy()
        changes |= {int(fr[i]) for i in np.flatnonzero(lab[1:] != lab[:-1]) + 1}
    frames = sorted(grid | changes)
    return pd.DataFrame({"frame_idx": frames, "time_s": [round(times[f] / 1000, 2) for f in frames],
                         **{limb: "" for limb in LIMB_IDS}, "note": ""})


def evaluate(contacts: pd.DataFrame, labels: pd.DataFrame) -> pd.DataFrame:
    """Compare filled template (hold id / none / unknown per limb) with automatic labels.

    Reported per limb: decided frames, agreement where both decided, contact recall
    (manual hold matched) and contact precision (automatic hold correct).
    """
    auto = contacts.pivot(index="frame_idx", columns="limb", values="hold_id")
    rows = []
    for limb in LIMB_IDS:
        m = labels.set_index("frame_idx")[limb].fillna("").astype(str).str.strip()
        m = m[~m.isin(["", "nan"])]
        a = auto.loc[m.index, limb]
        decided = (m != UNKNOWN) & (a != UNKNOWN)
        man_hold, auto_hold = ~m.isin([NONE, UNKNOWN]), ~a.isin([NONE, UNKNOWN])
        rows.append({"limb": limb, "n_labelled": len(m), "n_both_decided": int(decided.sum()),
                     "agreement": float((m[decided] == a[decided]).mean()) if decided.any() else np.nan,
                     "contact_recall": float((a[man_hold & decided] == m[man_hold & decided]).mean()) if (man_hold & decided).any() else np.nan,
                     "contact_precision": float((a[auto_hold & decided] == m[auto_hold & decided]).mean()) if (auto_hold & decided).any() else np.nan,
                     "auto_unknown_when_manual_hold": int((man_hold & (a == UNKNOWN)).sum())})
    return pd.DataFrame(rows)
