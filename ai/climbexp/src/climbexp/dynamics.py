"""Static vs dynamic moves from the CM track between two stances (no labels, physics cues only).

Lengths are in statures, speeds in statures/s (x 1.72 = m/s for an average climber). The CM is
despiked (median filter) and smoothed (Savitzky-Golay) first: raw MediaPipe CM jumps reach
5 statures/s inside stances where every limb is still. A speed only counts when it lasts 0.15 s.

Move types:
  unknown   - under 70% of the move's frames have a reliable CM (reliability >= 0.6);
  artifact  - sustained peak above 3 statures/s (~5 m/s), beyond climbing: pose tracking error;
  static    - sustained peak under 0.3 (inside-stance noise p99 is ~0.27);
  gray      - 0.3 to 0.8;
  dynamic   - 0.8 or more (~1.4 m/s), split by what the body did:
      dyno      a free-fall stretch: over 0.3 s the CM height follows a parabola with downward
                acceleration near g and its apex inside, while at most one visible limb is still
                (a 0.2 s window without the apex passed almost any smoothed slowdown),
      feet_cut  both feet move fast together for 0.15 s (cut loose / swing),
      deadpoint otherwise (fast, but the feet stay).
Thresholds are first values set from this corpus's noise (2026-10-27), not from labelled moves.

Checked by eye on 2026-10-27 (static-camera samples): none of the sampled dyno/deadpoint/feet_cut
moves was a dynamic move on the wall. They were walking up to or away from the wall, jumping
or falling off onto the mat, and people passing the camera. The ground filter misses feet on
the mat when the climber walks toward the camera (perspective moves the floor line), and the
torso-length filter also fires on the climber leaning or turning. The corpus needs an "on the
wall" segmentation before these labels mean anything.
"""
import numpy as np
import pandas as pd
from scipy.signal import medfilt, savgol_filter

G = 9.81 / 1.72  # gravity in statures/s^2 for an average 1.72 m climber
DEFAULTS = {"reliability": 0.6, "min_reliable": 0.7, "static": 0.3, "dynamic": 0.8, "artifact": 3.0,
            "sustain_s": 0.15, "fall_window_s": 0.3, "fall_g": (0.5, 1.5), "fall_r2": 0.9, "fall_rise": 0.03,
            "limb_still": 0.15, "feet_fast": 0.5, "pad_s": 0.2}


def _smooth(t: np.ndarray, v: np.ndarray, despike_s: float = 0.15, window_s: float = 0.25) -> np.ndarray:
    dt = np.median(np.diff(t))
    k, w = max(3, int(round(despike_s / dt)) | 1), max(5, int(round(window_s / dt)) | 1)
    if len(v) < w:
        return np.full_like(v, np.nan, dtype=float)
    return savgol_filter(medfilt(v, k), w, 2)


def _sustained(t: np.ndarray, speed: np.ndarray, sustain_s: float) -> np.ndarray:
    """Speed that was exceeded for the whole sustain window around each frame."""
    n = max(3, int(round(sustain_s / np.median(np.diff(t)))))
    return pd.Series(speed).rolling(n, center=True, min_periods=n).min().to_numpy()


def com_track(com: pd.DataFrame, stature_px: float, p: dict) -> pd.DataFrame:
    """Reliable CM frames with smoothed position (statures, y up), speed and sustained speed."""
    c = com[com.reliability >= p["reliability"]].sort_values("frame_idx")
    t = c.timestamp_ms.to_numpy() / 1000
    out = pd.DataFrame({"frame_idx": c.frame_idx.to_numpy(), "t": t})
    if len(c) < 10:
        return out.assign(x=np.nan, y=np.nan, speed=np.nan, sustained=np.nan)
    out["x"] = _smooth(t, c.com_x_px.to_numpy()) / stature_px
    out["y"] = -_smooth(t, c.com_y_px.to_numpy()) / stature_px
    out["speed"] = np.hypot(np.gradient(out.x, t), np.gradient(out.y, t))
    out["sustained"] = _sustained(t, out.speed.to_numpy(), p["sustain_s"])
    return out


def limb_speeds(limbs: pd.DataFrame, stature_px: float, p: dict) -> pd.DataFrame:
    """Per frame and limb: smoothed endpoint speed (statures/s) and visibility flag."""
    rows = {f"{l}_{k}": pd.Series(dtype=float) for l in ("LH", "RH", "LF", "RF") for k in ("speed", "seen")}
    for limb, g in limbs.sort_values("frame_idx").groupby("limb"):
        t = g.timestamp_ms.to_numpy() / 1000
        x = pd.Series(g.x_px.to_numpy()).interpolate(limit_direction="both").to_numpy()
        y = pd.Series(g.y_px.to_numpy()).interpolate(limit_direction="both").to_numpy()
        if not np.isfinite(x).any():
            continue
        speed = np.hypot(np.gradient(_smooth(t, x), t), np.gradient(_smooth(t, y), t)) / stature_px
        rows[f"{limb}_speed"] = pd.Series(speed, index=g.frame_idx.to_numpy())
        rows[f"{limb}_seen"] = pd.Series(g.visibility.fillna(0).to_numpy() >= p["reliability"], index=g.frame_idx.to_numpy())
    return pd.DataFrame(rows)


def torso_scale(skeleton: pd.DataFrame) -> pd.Series:
    """Per frame shoulder-midpoint to hip-midpoint length (px); a jump means another person."""
    pts = skeleton[skeleton.landmark_id.isin([11, 12, 23, 24])].pivot(index="frame_idx", columns="landmark_id", values=["x_px", "y_px"])
    if pts.empty:
        return pd.Series(dtype=float)
    sx, sy = pts["x_px"][[11, 12]].mean(axis=1), pts["y_px"][[11, 12]].mean(axis=1)
    hx, hy = pts["x_px"][[23, 24]].mean(axis=1), pts["y_px"][[23, 24]].mean(axis=1)
    return np.hypot(sx - hx, sy - hy)


def floor_y(limbs: pd.DataFrame) -> float:
    """Image y (px, down) of the floor: where the feet are at their lowest (start and end of a climb)."""
    feet = limbs[limbs.limb.isin(["LF", "RF"]) & (limbs.visibility >= 0.5)]
    return float(np.nanpercentile(feet.y_px, 98)) if len(feet) else np.nan


def free_fall(t: np.ndarray, y: np.ndarray, still: np.ndarray, p: dict) -> bool:
    """A window where the CM height is a parabola with acceleration near -g and almost nothing holds."""
    n = max(5, int(round(p["fall_window_s"] / np.median(np.diff(t)))))
    lo, hi = p["fall_g"]
    for i in range(0, len(t) - n + 1):
        tt, yy = t[i:i + n] - t[i], y[i:i + n]
        if not np.isfinite(yy).all() or still[i:i + n].max() > 1 or np.ptp(yy) < p["fall_rise"]:
            continue
        coef = np.polyfit(tt, yy, 2)
        resid = yy - np.polyval(coef, tt)
        r2 = 1 - resid.var() / max(yy.var(), 1e-12)
        apex = -coef[1] / (2 * coef[0]) if coef[0] else -1  # flight: rising, then falling inside the window
        if -hi * G <= 2 * coef[0] <= -lo * G and r2 >= p["fall_r2"] and 0.2 * tt[-1] <= apex <= 0.8 * tt[-1]:
            return True
    return False


def classify_move(track: pd.DataFrame, limbs: pd.DataFrame, start_frame: int, end_frame: int, fps: float,
                  params: dict | None = None, torso: pd.Series | None = None, foot_height: pd.Series | None = None) -> dict:
    """Type and cues for the move between two stances (frames start_frame..end_frame).

    track: com_track(); limbs: limb_speeds() (indexed by frame_idx); fps: the video's frame rate.
    torso: torso length px per frame relative to the video median (torso_scale() / median);
    foot_height: lowest foot's height above floor_y() per frame, in statures.
    Checked first: other_person (torso length off by 40%+, the tracker followed someone else)
    and ground (a foot within 0.08 statures of the floor: walking up, starting, dropping off).
    """
    p = {**DEFAULTS, **(params or {})}
    pad = int(round(p["pad_s"] * fps))
    lo, hi = start_frame - pad, end_frame + pad
    w = track[(track.frame_idx >= lo) & (track.frame_idx <= hi)]
    out = {"reliable_share": len(w) / (hi - lo + 1), "peak_speed": np.nan, "airborne": False, "feet_cut": False}
    if torso is not None:
        r = torso.loc[(torso.index >= lo) & (torso.index <= hi)].dropna()
        if len(r) and ((r < 1 / 1.4) | (r > 1.4)).mean() > 0.1:
            return {**out, "move_type": "other_person"}
    if foot_height is not None:
        h = foot_height.loc[(foot_height.index >= lo) & (foot_height.index <= hi)].dropna()
        if len(h) and h.min() < 0.08:
            return {**out, "move_type": "ground"}
    if out["reliable_share"] < p["min_reliable"] or w.sustained.notna().sum() == 0:
        return {**out, "move_type": "unknown"}
    peak = float(np.nanmax(w.sustained))
    out["peak_speed"] = peak
    if peak > p["artifact"]:
        return {**out, "move_type": "artifact"}
    if peak < p["static"]:
        return {**out, "move_type": "static"}
    lw = limbs.reindex(w.frame_idx.to_numpy())
    still = sum((lw[f"{l}_seen"].fillna(False).astype(bool) & (lw[f"{l}_speed"] < p["limb_still"])).astype(int).to_numpy()
                for l in ("LH", "RH", "LF", "RF"))
    out["airborne"] = free_fall(w.t.to_numpy(), w.y.to_numpy(), still, p)
    feet = np.minimum(lw.LF_speed.fillna(0).to_numpy(), lw.RF_speed.fillna(0).to_numpy())
    out["feet_cut"] = bool(np.nanmax(_sustained(w.t.to_numpy(), feet, p["sustain_s"]), initial=0) > p["feet_fast"])
    if peak < p["dynamic"]:
        return {**out, "move_type": "gray"}
    out["move_type"] = "dyno" if out["airborne"] else "feet_cut" if out["feet_cut"] else "deadpoint"
    return out
