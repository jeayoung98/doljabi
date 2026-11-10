"""Whole-body centre of mass from saved MediaPipe landmarks (segment method).

Segment masses and CM positions follow de Leva (1996), "Adjustments to Zatsiorsky-
Seluyanov's segment inertia parameters". MediaPipe has no vertex, suprasternale or
MET3, so proxies are used (see SEGMENTS). Landmark guesses under occlusion are still
used for the CM, but each frame carries a mass-weighted reliability so later steps
can drop or down-weight them.
"""
import numpy as np
import pandas as pd

# (name, proximal landmark ids, distal landmark ids, {sex: (mass fraction, CM fraction from proximal)})
# Proxies: head CM = ear midpoint; suprasternale = shoulder midpoint; MET3 = index/pinky midpoint.
SEGMENTS = [
    ("head", (7, 8), (7, 8), {"male": (0.0694, 0.0), "female": (0.0668, 0.0)}),
    ("trunk", (11, 12), (23, 24), {"male": (0.4346, 0.4486), "female": (0.4257, 0.4151)}),
    ("l_upper_arm", (11,), (13,), {"male": (0.0271, 0.5772), "female": (0.0255, 0.5754)}),
    ("r_upper_arm", (12,), (14,), {"male": (0.0271, 0.5772), "female": (0.0255, 0.5754)}),
    ("l_forearm", (13,), (15,), {"male": (0.0162, 0.4574), "female": (0.0138, 0.4559)}),
    ("r_forearm", (14,), (16,), {"male": (0.0162, 0.4574), "female": (0.0138, 0.4559)}),
    ("l_hand", (15,), (17, 19), {"male": (0.0061, 0.7900), "female": (0.0056, 0.7474)}),
    ("r_hand", (16,), (18, 20), {"male": (0.0061, 0.7900), "female": (0.0056, 0.7474)}),
    ("l_thigh", (23,), (25,), {"male": (0.1416, 0.4095), "female": (0.1478, 0.3612)}),
    ("r_thigh", (24,), (26,), {"male": (0.1416, 0.4095), "female": (0.1478, 0.3612)}),
    ("l_shank", (25,), (27,), {"male": (0.0433, 0.4395), "female": (0.0481, 0.4352)}),
    ("r_shank", (26,), (28,), {"male": (0.0433, 0.4395), "female": (0.0481, 0.4352)}),
    ("l_foot", (29,), (31,), {"male": (0.0137, 0.4415), "female": (0.0129, 0.4014)}),
    ("r_foot", (30,), (32,), {"male": (0.0137, 0.4415), "female": (0.0129, 0.4014)}),
]

# Segment length / stature (Drillis and Contini 1966, as tabulated in Winter's Biomechanics).
LENGTH_FRACTIONS = {"upper_arm": ((11, 13), (12, 14), 0.186), "forearm": ((13, 15), (14, 16), 0.146),
                    "thigh": ((23, 25), (24, 26), 0.245), "shank": ((25, 27), (26, 28), 0.246)}


def _wide(skeleton: pd.DataFrame, column: str) -> np.ndarray:
    """(frames, 33) array of one landmark column, frames in ascending order."""
    return skeleton.pivot(index="frame_idx", columns="landmark_id", values=column).sort_index().to_numpy(float)


def compute_com(skeleton: pd.DataFrame, sex: str = "male", visibility_threshold: float = 0.5) -> pd.DataFrame:
    """Per-frame CM in image px and in MediaPipe world metres (hip-relative).

    reliability = mass fraction of segments whose landmarks all reach the threshold.
    Frames without a detected pose get NaN.
    """
    if sex not in {"male", "female"}:
        raise ValueError("sex must be male or female (de Leva tables)")
    frames = np.sort(skeleton.frame_idx.unique())
    times = skeleton.groupby("frame_idx").timestamp_ms.first().loc[frames].to_numpy()
    detected = skeleton.groupby("frame_idx").detected.any().loc[frames].to_numpy()
    vis = _wide(skeleton, "visibility")
    coords = {c: _wide(skeleton, c) for c in ("x_px", "y_px", "wx", "wy", "wz")}
    total = sum(spec[sex][0] for *_, spec in SEGMENTS)
    out = {c: np.zeros(len(frames)) for c in coords}
    reliability = np.zeros(len(frames))
    for _, prox, dist, spec in SEGMENTS:
        mass, frac = spec[sex]
        for c, values in coords.items():
            p, d = values[:, prox].mean(axis=1), values[:, dist].mean(axis=1)
            out[c] += mass / total * (p + frac * (d - p))
        reliability += mass / total * (np.nan_to_num(vis[:, list(set(prox + dist))]) >= visibility_threshold).all(axis=1)
    table = pd.DataFrame({"frame_idx": frames, "timestamp_ms": times, "detected": detected,
                          "com_x_px": out["x_px"], "com_y_px": out["y_px"],
                          "com_wx": out["wx"], "com_wy": out["wy"], "com_wz": out["wz"],
                          "reliability": np.where(detected, reliability, np.nan)})
    table.loc[~table.detected, ["com_x_px", "com_y_px", "com_wx", "com_wy", "com_wz"]] = np.nan
    return table


def estimate_stature_px(skeleton: pd.DataFrame, visibility_threshold: float = 0.7, quantile: float = 0.9) -> dict:
    """Stature in px implied by each limb segment (length / stature fraction).

    Projection only shortens segments, so a high quantile over well-seen frames is used.
    The spread between segments is the honest uncertainty of this estimate. One value
    for the whole video assumes constant px/m, which a low, tilted camera breaks.
    """
    x, y, vis = _wide(skeleton, "x_px"), _wide(skeleton, "y_px"), _wide(skeleton, "visibility")
    wx, wy, wz = _wide(skeleton, "wx"), _wide(skeleton, "wy"), _wide(skeleton, "wz")
    per_segment, world = {}, {}
    for name, (left, right, fraction) in LENGTH_FRACTIONS.items():
        px, metres = [], []
        for a, b in (left, right):
            ok = (vis[:, a] >= visibility_threshold) & (vis[:, b] >= visibility_threshold)
            px.append(np.hypot(x[ok, a] - x[ok, b], y[ok, a] - y[ok, b]))
            metres.append(np.sqrt((wx[ok, a] - wx[ok, b]) ** 2 + (wy[ok, a] - wy[ok, b]) ** 2 + (wz[ok, a] - wz[ok, b]) ** 2))
        px, metres = np.concatenate(px), np.concatenate(metres)
        if len(px) >= 10:
            per_segment[name] = float(np.quantile(px, quantile) / fraction)
            world[name] = float(np.median(metres) / fraction)
    values = np.array(list(per_segment.values()))
    return {"stature_px": float(np.median(values)) if len(values) else None,
            "stature_px_by_segment": per_segment,
            "spread_ratio": float(values.max() / values.min()) if len(values) > 1 else None,
            "world_stature_m_by_segment": world}


def _smooth(values: np.ndarray, window: int) -> np.ndarray:
    return pd.Series(values).rolling(window, center=True, min_periods=1).median().to_numpy()


def find_static_intervals(limbs: pd.DataFrame, stature_px: float, speed_threshold: float = 0.1,
                          min_duration_ms: float = 500, visibility_threshold: float = 0.5,
                          smooth_window: int = 15, merge_gap_ms: float = 200) -> pd.DataFrame:
    """Intervals where every visible limb endpoint is nearly still.

    Speed is in statures per second, so the threshold does not depend on resolution or
    real height. A limb below the visibility threshold does not block an interval (its
    position is a guess); n_hidden_limbs records how often that happened. This is a
    stand-in for contact states until contacts.parquet exists.
    """
    wide = {c: limbs.pivot(index="frame_idx", columns="limb", values=c).sort_index() for c in ("x_px", "y_px", "visibility")}
    frames = wide["x_px"].index.to_numpy()
    times = limbs.groupby("frame_idx").timestamp_ms.first().loc[frames].to_numpy() / 1000
    still = np.ones(len(frames), bool)
    hidden = np.zeros(len(frames), int)
    for limb in ("LH", "RH", "LF", "RF"):
        x, y = _smooth(wide["x_px"][limb].to_numpy(), smooth_window), _smooth(wide["y_px"][limb].to_numpy(), smooth_window)
        speed = np.hypot(np.gradient(x, times), np.gradient(y, times)) / stature_px
        seen = wide["visibility"][limb].fillna(0).to_numpy() >= visibility_threshold
        still &= ~seen | (speed < speed_threshold)
        hidden += ~seen
    # Close short gaps (pose jitter) before cutting intervals.
    gap_start = None
    for i, flag in enumerate(still):
        if not flag and gap_start is None:
            gap_start = i
        elif flag and gap_start is not None:
            if gap_start > 0 and (times[i] - times[gap_start - 1]) * 1000 <= merge_gap_ms:
                still[gap_start:i] = True
            gap_start = None
    rows, start = [], None
    for i, flag in enumerate(np.append(still, False)):
        if flag and start is None:
            start = i
        elif not flag and start is not None:
            if (times[i - 1] - times[start]) * 1000 >= min_duration_ms:
                rows.append({"start_frame": int(frames[start]), "end_frame": int(frames[i - 1]),
                             "start_ms": times[start] * 1000, "end_ms": times[i - 1] * 1000,
                             "n_hidden_limb_frames": int(hidden[start:i].sum())})
            start = None
    table = pd.DataFrame(rows, columns=["start_frame", "end_frame", "start_ms", "end_ms", "n_hidden_limb_frames"])
    table.insert(0, "interval_id", range(len(table)))
    return table


def interval_metrics(com: pd.DataFrame, limbs: pd.DataFrame, intervals: pd.DataFrame, stature_px: float) -> pd.DataFrame:
    """CM sway and CM position relative to feet and hands inside each still interval.

    Lengths are in % of stature. Offsets use image axes (x right, y down) and the mean
    of the two feet / two hands, a proxy for the support base until contacts exist.
    """
    ends = limbs.pivot(index="frame_idx", columns="limb", values=["x_px", "y_px"]).sort_index()
    c = com.set_index("frame_idx")
    rows = []
    for row in intervals.itertuples():
        part = c.loc[row.start_frame:row.end_frame]
        e = ends.loc[row.start_frame:row.end_frame]
        feet_x = e["x_px"][["LF", "RF"]].mean(axis=1)
        feet_y = e["y_px"][["LF", "RF"]].mean(axis=1)
        hands_y = e["y_px"][["LH", "RH"]].mean(axis=1)
        rows.append({"interval_id": row.interval_id, "duration_s": (row.end_ms - row.start_ms) / 1000,
                     "sway_x_pct": 100 * part.com_x_px.std() / stature_px,
                     "sway_y_pct": 100 * part.com_y_px.std() / stature_px,
                     "com_minus_feet_x_pct": 100 * (part.com_x_px - feet_x).mean() / stature_px,
                     "com_above_feet_pct": 100 * (feet_y - part.com_y_px).mean() / stature_px,
                     "hands_above_com_pct": 100 * (part.com_y_px - hands_y).mean() / stature_px,
                     "mean_reliability": part.reliability.mean()})
    return intervals.merge(pd.DataFrame(rows), on="interval_id") if rows else intervals
