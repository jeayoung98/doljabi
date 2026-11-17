"""Centre-of-mass experiment on one saved bundle: tables, plot and optional overlay video.

Shared by notebooks/03_com_trajectory.ipynb and scripts/batch_extract.py so both write the
same files to <bundle>/experiments/com/.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .camera import IDENTITY, homography_lookup, into_reference
from .com import compute_com, estimate_stature_px, find_static_intervals, interval_metrics


def run_com_experiment(bundle_dir: str | Path, sex: str = "male", user_height_m: float | None = None,
                       video_path: str | Path | None = None, plot: bool = True) -> dict:
    """Compute CM, scale and still intervals; write them next to the bundle.

    Returns the summary dict (also saved as summary.json). An overlay video is written
    only when video_path is given.
    """
    bundle_dir = Path(bundle_dir)
    out = bundle_dir / "experiments" / "com"
    out.mkdir(parents=True, exist_ok=True)
    meta = json.loads((bundle_dir / "meta.json").read_text(encoding="utf-8"))
    skeleton = pd.read_parquet(bundle_dir / "skeleton.parquet")
    limbs = pd.read_parquet(bundle_dir / "limbs.parquet")

    com = compute_com(skeleton, sex)
    scale = estimate_stature_px(skeleton)
    stature = scale["stature_px"]
    if stature is None or not np.isfinite(com.com_x_px).any():
        summary = {"status": "no_pose", "sex_table": sex, "user_height_m": user_height_m, "scale": scale}
        (out / "summary.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False), encoding="utf-8")
        return summary
    thirds = [estimate_stature_px(skeleton[skeleton.frame_idx.isin(part)])["stature_px"]
              for part in np.array_split(np.sort(skeleton.frame_idx.unique()), 3)]
    intervals = interval_metrics(com, limbs, find_static_intervals(limbs, stature), stature)
    com["interval_id"] = -1
    for row in intervals.itertuples():
        com.loc[com.frame_idx.between(row.start_frame, row.end_frame), "interval_id"] = row.interval_id
    start = com.dropna(subset=["com_y_px"]).iloc[0]
    com["height_gain_pct"] = 100 * (start.com_y_px - com.com_y_px) / stature
    com["lateral_pct"] = 100 * (com.com_x_px - start.com_x_px) / stature
    if user_height_m:
        com["height_gain_m"] = com.height_gain_pct / 100 * user_height_m
    com.to_parquet(out / "com.parquet", index=False)
    intervals.to_csv(out / "still_intervals.csv", index=False)

    t = com.timestamp_ms / 1000
    speed = np.hypot(np.gradient(com.com_x_px, t), np.gradient(com.com_y_px, t)) / stature
    finite_thirds = [v for v in thirds if v]
    summary = {"status": "ok", "video_id": meta["video_id"], "sex_table": sex, "user_height_m": user_height_m,
               "scale": scale, "stature_px_by_third": thirds,
               "perspective_ratio": float(max(finite_thirds) / min(finite_thirds)) if len(finite_thirds) > 1 else None,
               "reliability_median": float(com.reliability.median()),
               "frames_reliability_below_0.8": float((com.reliability < 0.8).mean()),
               "height_gain_max_pct": float(com.height_gain_pct.max()),
               "com_path_length_statures": float(np.nansum(np.hypot(np.diff(com.com_x_px), np.diff(com.com_y_px))) / stature),
               "com_speed_median_statures_per_s": float(np.nanmedian(speed)),
               "n_still_intervals": int(len(intervals)),
               "still_time_s": float((intervals.end_ms - intervals.start_ms).sum() / 1000)}
    (out / "summary.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False), encoding="utf-8")
    if plot:
        _plot(com, intervals, t, out / "com_timeseries.png", sex)
    if video_path is not None:
        _overlay(com, limbs, meta, Path(video_path), out / "com_overlay.mp4",
                 homography_lookup(pd.read_parquet(bundle_dir / "camera.parquet")))
    return summary


def _plot(com: pd.DataFrame, intervals: pd.DataFrame, t: pd.Series, path: Path, sex: str) -> None:
    import matplotlib
    matplotlib.use("Agg", force=False)
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(3, 1, figsize=(10, 7.5), sharex=True, constrained_layout=True)
    for a in ax:
        for row in intervals.itertuples():
            a.axvspan(row.start_ms / 1000, row.end_ms / 1000, color="#999999", alpha=0.18, lw=0)
    ax[0].plot(t, com.height_gain_pct, color="#2a6fdb", label="height gain")
    ax[0].plot(t, com.lateral_pct, color="#e07a1f", label="lateral (x right)")
    ax[0].set_ylabel("CM from start (% stature)")
    ax[0].legend(loc="upper left", frameon=False)
    ax[1].plot(t, com.reliability, color="#3a9d5d")
    ax[1].axhline(0.8, color="#888", ls=":", lw=1)
    ax[1].set_ylim(0, 1.02)
    ax[1].set_ylabel("reliability")
    ax[2].plot(t, 100 * com.com_wz, color="#7b4fb8")
    ax[2].set_ylabel("CM depth vs hip (cm)")
    ax[2].set_xlabel("time (s), grey = still intervals")
    ax[0].set_title(f"Centre of mass (de Leva {sex} table)", loc="left")
    fig.savefig(path, dpi=130)
    plt.close(fig)


def _colour(r: float) -> tuple[int, int, int]:
    return (90, 200, 60) if r >= 0.8 else (0, 160, 255) if r >= 0.5 else (60, 60, 230)


def _overlay(com: pd.DataFrame, limbs: pd.DataFrame, meta: dict, video: Path, path: Path,
             to_reference=lambda frame_idx: IDENTITY) -> None:
    """Half-size overlay: CM dot coloured by reliability, 2 s trail, feet midpoint.

    Frames are resampled into reference px (stabilised) when the camera was registered.
    """
    import cv2

    from .io_video import iter_frames  # applies rotation metadata

    w, h = meta["width"], meta["height"]
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), meta.get("fps_nominal") or 30, (w // 2, h // 2))
    ends = limbs.pivot(index="frame_idx", columns="limb", values=["x_px", "y_px"]).sort_index()
    c = com.set_index("frame_idx")
    trail = []
    try:
        for decoded in iter_frames(video):
            idx = decoded.frame_idx
            frame = into_reference(decoded.image, to_reference(idx))
            if idx in c.index and np.isfinite(c.at[idx, "com_x_px"]):
                p = (int(c.at[idx, "com_x_px"]), int(c.at[idx, "com_y_px"]))
                r = c.at[idx, "reliability"]
                trail = (trail + [(p, r)])[-60:]
                for (a, ra), (b, _) in zip(trail, trail[1:]):
                    cv2.line(frame, a, b, _colour(ra), 3)
                fx, fy = ends.loc[idx, "x_px"][["LF", "RF"]].mean(), ends.loc[idx, "y_px"][["LF", "RF"]].mean()
                if np.isfinite(fx):
                    cv2.drawMarker(frame, (int(fx), int(fy)), (255, 255, 255), cv2.MARKER_TRIANGLE_UP, 26, 3)
                    cv2.line(frame, p, (p[0], int(fy)), (255, 255, 255), 1)
                cv2.circle(frame, p, 13, _colour(r), -1)
                cv2.circle(frame, p, 13, (0, 0, 0), 2)
                label = f"t={c.at[idx, 'timestamp_ms'] / 1000:5.1f}s rel={r:.2f} {'STILL' if c.at[idx, 'interval_id'] >= 0 else ''}"
                cv2.putText(frame, label, (30, 60), cv2.FONT_HERSHEY_SIMPLEX, 1.4, (0, 0, 0), 6)
                cv2.putText(frame, label, (30, 60), cv2.FONT_HERSHEY_SIMPLEX, 1.4, (255, 255, 255), 2)
            writer.write(cv2.resize(frame, (w // 2, h // 2), interpolation=cv2.INTER_AREA))
    finally:
        writer.release()
