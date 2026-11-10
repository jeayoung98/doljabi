"""Stance-level climbing representation: still intervals as stances, gaps between them as moves.

A stance is an interval where every visible limb end is nearly still (com.find_static_intervals).
Instead of deciding contact frame by frame, each limb gets one representative position per
stance (visibility-weighted median over the frames where it was seen at all) and one contact
decision. A hand hidden for most of a stance still gets a decision if a few frames saw it.

Lengths are in statures (divide px by stature_px) so stances from different videos and
bodies are comparable. Coordinates: x right, y down (image axes).
"""
import numpy as np
import pandas as pd

from .com import find_static_intervals
from .contacts import NONE, UNKNOWN, gap_to_holds, hold_shapes
from .schema import LIMB_IDS

LIMBS = list(LIMB_IDS)
DEFAULTS = {"seen_visibility": 0.3, "contact_gap": 0.035, "min_seen_frames": 3, "pre_move_ms": 500}


def _weighted_median(values: np.ndarray, weights: np.ndarray) -> float:
    order = np.argsort(values)
    cum = np.cumsum(weights[order])
    return float(values[order][np.searchsorted(cum, cum[-1] / 2)])


def build_stances(com: pd.DataFrame, limbs: pd.DataFrame, holds: list[dict], stature_px: float,
                  params: dict | None = None, intervals: pd.DataFrame | None = None) -> pd.DataFrame:
    """One row per stance: CM, per-limb representative point, contact hold and evidence."""
    p = {**DEFAULTS, **(params or {})}
    if intervals is None:
        intervals = find_static_intervals(limbs, stature_px)
    ids, contours, boxes, _ = hold_shapes(holds)
    c = com.set_index("frame_idx")
    lw = {k: limbs.pivot(index="frame_idx", columns="limb", values=k).sort_index() for k in ("x_px", "y_px", "visibility")}
    rows = []
    for iv in intervals.itertuples():
        part = c.loc[iv.start_frame:iv.end_frame]
        row = {"stance_id": iv.interval_id, "start_frame": iv.start_frame, "end_frame": iv.end_frame,
               "start_ms": iv.start_ms, "end_ms": iv.end_ms, "duration_s": (iv.end_ms - iv.start_ms) / 1000,
               "com_x_px": part.com_x_px.median(), "com_y_px": part.com_y_px.median(),
               "com_reliability": part.reliability.mean()}
        for limb in LIMBS:
            x = lw["x_px"][limb].loc[iv.start_frame:iv.end_frame].to_numpy()
            y = lw["y_px"][limb].loc[iv.start_frame:iv.end_frame].to_numpy()
            v = lw["visibility"][limb].loc[iv.start_frame:iv.end_frame].fillna(0).to_numpy()
            ok = (v >= p["seen_visibility"]) & np.isfinite(x) & np.isfinite(y)
            frac_seen = float(ok.mean()) if len(ok) else 0.0
            if ok.sum() < p["min_seen_frames"]:
                row.update({f"{limb}_x_px": np.nan, f"{limb}_y_px": np.nan, f"{limb}_hold": UNKNOWN,
                            f"{limb}_gap": np.nan, f"{limb}_seen": frac_seen})
                continue
            px, py = _weighted_median(x[ok], v[ok]), _weighted_median(y[ok], v[ok])
            best, gap = gap_to_holds(px, py, contours, boxes, p["contact_gap"] * stature_px)
            row.update({f"{limb}_x_px": px, f"{limb}_y_px": py, f"{limb}_hold": ids[best] if best >= 0 else NONE,
                        f"{limb}_gap": gap / stature_px if np.isfinite(gap) else np.nan, f"{limb}_seen": frac_seen})
        rows.append(row)
    stances = pd.DataFrame(rows)
    if len(stances):
        for limb in LIMBS:  # body-normalised limb position relative to the CM (statures)
            stances[f"{limb}_dx"] = (stances[f"{limb}_x_px"] - stances.com_x_px) / stature_px
            stances[f"{limb}_dy"] = (stances[f"{limb}_y_px"] - stances.com_y_px) / stature_px
        stances["n_on_holds"] = sum((~stances[f"{l}_hold"].isin([NONE, UNKNOWN])).astype(int) for l in LIMBS)
        stances["n_unknown"] = sum((stances[f"{l}_hold"] == UNKNOWN).astype(int) for l in LIMBS)
    return stances


def build_moves(stances: pd.DataFrame, com: pd.DataFrame, stature_px: float, params: dict | None = None) -> pd.DataFrame:
    """Transitions between consecutive stances: CM shift, which limbs changed hold, pre-move shift."""
    p = {**DEFAULTS, **(params or {})}
    c = com.set_index("frame_idx")
    rows = []
    for a, b in zip(stances.itertuples(), stances.iloc[1:].itertuples()):
        between = c.loc[a.end_frame:b.start_frame]
        t = between.timestamp_ms.to_numpy() / 1000
        speed = (np.hypot(np.gradient(between.com_x_px, t), np.gradient(between.com_y_px, t)) / stature_px
                 if len(between) > 2 else np.array([np.nan]))
        # CM drift during the last pre_move_ms of the stance, relative to the stance median.
        tail = c.loc[a.start_frame:a.end_frame]
        tail = tail[tail.timestamp_ms >= a.end_ms - p["pre_move_ms"]]
        changed, moved = [], {}
        for limb in LIMBS:
            ha, hb = getattr(a, f"{limb}_hold"), getattr(b, f"{limb}_hold")
            if UNKNOWN not in (ha, hb) and ha != hb:
                changed.append(limb)
            d = np.hypot(getattr(b, f"{limb}_x_px") - getattr(a, f"{limb}_x_px"),
                         getattr(b, f"{limb}_y_px") - getattr(a, f"{limb}_y_px")) / stature_px
            moved[limb] = d
        finite = {k: v for k, v in moved.items() if np.isfinite(v)}
        rows.append({"from_stance": a.stance_id, "to_stance": b.stance_id,
                     "gap_s": (b.start_ms - a.end_ms) / 1000,
                     "com_dx": (b.com_x_px - a.com_x_px) / stature_px, "com_dy_up": (a.com_y_px - b.com_y_px) / stature_px,
                     "com_peak_speed": float(np.nanmax(speed)),
                     "pre_move_dx": (tail.com_x_px.iloc[-1] - a.com_x_px) / stature_px if len(tail) else np.nan,
                     "pre_move_dy_up": (a.com_y_px - tail.com_y_px.iloc[-1]) / stature_px if len(tail) else np.nan,
                     "changed_limbs": "+".join(changed), "n_changed": len(changed),
                     "main_limb": max(finite, key=finite.get) if finite else None,
                     "main_limb_disp": max(finite.values()) if finite else np.nan,
                     **{f"{l}_from": getattr(a, f"{l}_hold") for l in LIMBS},
                     **{f"{l}_to": getattr(b, f"{l}_hold") for l in LIMBS}})
    return pd.DataFrame(rows)


def unknown_share(stances: pd.DataFrame, contacts: pd.DataFrame | None = None) -> pd.DataFrame:
    """Time-weighted share of 'unknown' per limb inside stances: stance-level vs frame-level."""
    rows = []
    for limb in LIMBS:
        w = stances.duration_s
        row = {"limb": limb, "stance_unknown": float((w * (stances[f"{limb}_hold"] == UNKNOWN)).sum() / w.sum())}
        if contacts is not None:
            part = contacts[contacts.limb == limb].set_index("frame_idx").hold_id
            inside = pd.concat([part.loc[s:e] for s, e in zip(stances.start_frame, stances.end_frame)])
            row["frame_unknown"] = float((inside == UNKNOWN).mean())
        rows.append(row)
    return pd.DataFrame(rows)
