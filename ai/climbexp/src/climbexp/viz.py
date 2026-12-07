"""QA rendering in original displayed pixels; plots consume saved tables only."""
from fractions import Fraction
from pathlib import Path

import av
import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .camera import IDENTITY, homography_lookup
from .geometry import warp_box, warp_points
from .io_data import write_json
from .io_video import iter_frames
from .schema import validate_summary

POSE_EDGES = [(0, 1), (1, 2), (2, 3), (3, 7), (0, 4), (4, 5), (5, 6), (6, 8), (9, 10),
              (11, 12), (11, 13), (13, 15), (15, 17), (15, 19), (17, 19), (15, 21),
              (12, 14), (14, 16), (16, 18), (16, 20), (18, 20), (16, 22), (11, 23),
              (12, 24), (23, 24), (23, 25), (25, 27), (27, 29), (29, 31), (27, 31),
              (24, 26), (26, 28), (28, 30), (30, 32), (28, 32)]


def draw_holds(image: np.ndarray, holds: list[dict], config: dict, support: bool = False) -> np.ndarray:
    """Draw hold IDs and optional support onto a copy of a displayed BGR image."""
    canvas = image.copy()
    color = tuple(config["holds_bgr"])
    for hold in holds:
        x1, y1, x2, y2 = np.rint(hold["bbox_px"]).astype(int)
        if hold["polygon_px"]:
            cv2.polylines(canvas, [np.rint(hold["polygon_px"]).astype(np.int32)], True, color, config["line_width"])
        else:
            cv2.rectangle(canvas, (x1, y1), (x2, y2), color, config["line_width"])
        label = hold["hold_id"] + (f" s={hold['support']:.2f}" if support else "")
        cv2.putText(canvas, label, (x1, max(15, y1)), cv2.FONT_HERSHEY_SIMPLEX, config["font_scale"], color, config["line_width"])
    return canvas


def draw_overlay(image: np.ndarray, holds: list[dict], skeleton: pd.DataFrame | None,
                 limbs: pd.DataFrame | None, config: dict) -> np.ndarray:
    """Draw measured skeleton/endpoints only for this frame, in original rotated px."""
    canvas = draw_holds(image, holds, config)
    if skeleton is not None:
        # Joints below the threshold are the model's guesses: hollow points, and any bone touching one is thin and dimmed.
        color = tuple(config["skeleton_bgr"])
        dim = tuple(c // 2 for c in color)
        points = {int(row.landmark_id): ((int(round(row.x_px)), int(round(row.y_px))), row.visibility >= config["visibility_threshold"])
                  for row in skeleton[skeleton.detected].itertuples()}
        for start, end in POSE_EDGES:
            if start in points and end in points:
                seen = points[start][1] and points[end][1]
                cv2.line(canvas, points[start][0], points[end][0], color if seen else dim, config["line_width"] if seen else 1)
        for point, seen in points.values():
            cv2.circle(canvas, point, config["point_radius"], color, -1 if seen else config["line_width"])
    if limbs is not None:
        for row in limbs.dropna(subset=["x_px", "y_px"]).itertuples():
            # Below the threshold the point is the model's guess for a hidden limb: hollow, "?" label.
            hidden = row.visibility < config["visibility_threshold"]
            point = (int(round(row.x_px)), int(round(row.y_px)))
            radius = config["point_radius"] + 1
            cv2.circle(canvas, point, radius, tuple(config["limbs_bgr"]), config["line_width"] if hidden else -1)
            # Label beside the marker, not on it, so hollow and filled stay distinguishable.
            cv2.putText(canvas, row.limb + "?" * hidden, (point[0] + radius + 2, point[1]), cv2.FONT_HERSHEY_SIMPLEX,
                        config["font_scale"], tuple(config["limbs_bgr"]), config["line_width"])
    return canvas


def summarize(bundle: dict, config: dict) -> dict:
    """Summarize failures, visibility, adjacent-frame displacement and camera evidence."""
    skeleton, limbs, camera = (bundle[name] for name in ("skeleton", "limbs", "camera"))
    visibility = skeleton.groupby("landmark_name").visibility.mean()
    jitter = {}
    stride = bundle["meta"]["config"]["video"]["stride"]
    for limb, rows in limbs.sort_values("frame_idx").groupby("limb"):
        delta = rows[["x_px", "y_px"]].diff()
        distances = np.sqrt((delta ** 2).sum(axis=1, min_count=2))
        distances = distances.where(rows.frame_idx.diff() == stride).dropna()
        jitter[limb] = {"count": len(distances), "mean_px": float(distances.mean()) if len(distances) else None,
                        "quantiles_px": {str(q): float(distances.quantile(q)) if len(distances) else None for q in config["jitter_quantiles"]}}
    return {"failed_frame_fraction": float(1 - skeleton.groupby("frame_idx").detected.first().mean()),
            "mean_visibility": {key: float(value) if pd.notna(value) else None for key, value in visibility.items()},
            "limb_displacement": jitter, "jitter_note": "Raw displacement includes intentional movement; no missing-frame bridging.",
            "hold_count": len(bundle["holds"]), "camera_static": bundle["meta"]["camera_static"],
            "camera_motion": bundle["meta"]["camera_motion"],
            "camera_shift_quantile_px": bundle["meta"]["camera_shift_quantile_px"],
            "camera_max_shift_px": bundle["meta"]["camera_max_shift_px"],
            "camera_unmeasured_samples": int(camera.shift_px.isna().sum()),
            "n_decoded_frames": bundle["meta"]["n_frames"], "n_processed_frames": bundle["meta"]["n_processed_frames"]}


def qa_size(width: int, height: int, config: dict) -> tuple[int, int]:
    """Overlay size: shrink so the long side is at most qa.max_side; 4:2:0 needs even sides."""
    limit = config.get("max_side")
    scale = min(1.0, limit / max(width, height)) if limit else 1.0
    w, h = round(width * scale), round(height * scale)
    if config["pixel_format"].startswith(("yuv420", "nv12")):
        w, h = max(2, w - w % 2), max(2, h - h % 2)
    return w, h


def into_frame(matrix: np.ndarray, holds: list[dict], skeleton: pd.DataFrame | None, limbs: pd.DataFrame | None,
               width: int, height: int) -> tuple[list[dict], pd.DataFrame | None, pd.DataFrame | None]:
    """Reference-px holds and landmarks mapped into one frame's pixels (matrix = reference -> frame)."""
    moved = []
    for hold in holds:
        box = warp_box(hold["bbox_px"], matrix, width, height)
        if box is not None:  # holds outside this frame are not drawn
            polygon = warp_points(hold["polygon_px"], matrix).tolist() if hold["polygon_px"] else None
            moved.append({**hold, "bbox_px": box, "polygon_px": polygon})
    tables = []
    for table in (skeleton, limbs):
        if table is not None:
            table = table.copy()
            table[["x_px", "y_px"]] = warp_points(table[["x_px", "y_px"]].to_numpy(), matrix)
        tables.append(table)
    return moved, *tables


def write_qa(directory: Path, bundle: dict, config: dict) -> None:
    """Write PNG and full-length VFR MP4, retaining source presentation intervals."""
    directory.mkdir(parents=True, exist_ok=True)
    meta = bundle["meta"]
    skeleton = dict(tuple(bundle["skeleton"].groupby("frame_idx")))
    limbs = dict(tuple(bundle["limbs"].groupby("frame_idx")))
    to_reference = homography_lookup(bundle["camera"])
    with av.open(str(directory / "overlay.mp4"), "w") as output:
        stream = output.add_stream(config["codec"], rate=Fraction(str(meta["fps_nominal"] or config["fallback_fps"])).limit_denominator(100000))
        out_w, out_h = qa_size(meta["width"], meta["height"], config)
        stream.width, stream.height = out_w, out_h
        stream.pix_fmt = config["pixel_format"]
        stream.time_base = Fraction(1, 1000000)
        stream.codec_context.time_base = Fraction(1, 1000000)
        stream.options = {"crf": str(config["crf"]), **({"preset": config["preset"]} if config.get("preset") else {})}
        for decoded in iter_frames(meta["source_path"]):
            if decoded.frame_idx == 0:
                hold_map = draw_holds(decoded.image, bundle["holds"], config, support=True)
                ok, encoded = cv2.imencode(".png", hold_map)
                if not ok:
                    raise RuntimeError("Could not encode hold map")
                encoded.tofile(str(directory / "hold_map.png"))
            layers = bundle["holds"], skeleton.get(decoded.frame_idx), limbs.get(decoded.frame_idx)
            matrix = to_reference(decoded.frame_idx)
            if not np.allclose(matrix, IDENTITY):
                layers = into_frame(np.linalg.inv(matrix), *layers, meta["width"], meta["height"])
            image = draw_overlay(decoded.image, *layers, config)
            if (out_w, out_h) != (meta["width"], meta["height"]):
                image = cv2.resize(image, (out_w, out_h), interpolation=cv2.INTER_AREA)
            frame = av.VideoFrame.from_ndarray(image, format="bgr24")
            frame.pts = round((decoded.timestamp_ms - meta["timestamp_origin_ms"]) * 1000)
            frame.time_base = Fraction(1, 1000000)
            for packet in stream.encode(frame):
                output.mux(packet)
        for packet in stream.encode():
            output.mux(packet)
    summary = summarize(bundle, config)
    validate_summary(summary)
    write_json(directory / "summary.json", summary)


def plot_limb_timeseries(bundle: dict) -> plt.Figure:
    """Plot saved endpoint y (px, down positive) and visibility against actual seconds."""
    figure, axes = plt.subplots(2, 1, figsize=(10, 6), sharex=True, constrained_layout=True)
    origin = bundle["meta"]["timestamp_origin_ms"]
    for limb, rows in bundle["limbs"].sort_values("frame_idx").groupby("limb"):
        seconds = (rows.timestamp_ms - origin) / 1000
        axes[0].plot(seconds, rows.y_px, label=limb)
        axes[1].plot(seconds, rows.visibility, label=limb)
    axes[0].set(title="Limb endpoints in displayed image", ylabel="y (px, downward)")
    axes[0].set_ylim(bundle["meta"]["height"], 0)
    axes[1].set(xlabel="Presentation time (s)", ylabel="Visibility", ylim=(0, 1))
    times = (bundle["limbs"].timestamp_ms - origin) / 1000
    if times.max() > times.min():
        axes[1].set_xlim(float(times.min()), float(times.max()))
    if bundle["limbs"].y_px.notna().sum() == 0:
        for axis in axes:
            axis.text(0.5, 0.5, "No detected limb observations", transform=axis.transAxes,
                      ha="center", va="center", color="dimgray")
    for axis in axes:
        axis.grid(alpha=0.2)
        axis.legend()
    return figure


def plot_trajectory(bundle: dict, hold_map: str | Path, limb: str = "LH") -> plt.Figure:
    """Plot one saved limb trajectory on the cached hold-map image without inference."""
    figure, axis = plt.subplots(figsize=(8, 8), constrained_layout=True)
    axis.imshow(plt.imread(hold_map))
    rows = bundle["limbs"].query("limb == @limb").sort_values("frame_idx")
    axis.plot(rows.x_px, rows.y_px, color="magenta", label=limb, linewidth=1.5)
    if rows.x_px.notna().sum() == 0:
        axis.text(0.5, 0.03, "No detected limb observations", transform=axis.transAxes, ha="center",
                  bbox={"facecolor": "white", "alpha": 0.9, "edgecolor": "none"})
    axis.set(title=f"{limb} trajectory — displayed image", xlabel="x (px)", ylabel="y (px)")
    axis.legend()
    return figure


def overlay_samples(path: str | Path, count: int) -> plt.Figure:
    """Read preview frames from the saved overlay only, without using source video."""
    with av.open(str(path)) as container:
        n_frames = sum(1 for _ in container.decode(video=0))
    indices = set(np.linspace(0, n_frames - 1, min(count, n_frames), dtype=int).tolist())
    figure, axes = plt.subplots(1, len(indices), figsize=(5 * len(indices), 5), squeeze=False, constrained_layout=True)
    with av.open(str(path)) as container:
        position = 0
        for index, frame in enumerate(container.decode(video=0)):
            if index in indices:
                axes[0, position].imshow(frame.to_ndarray(format="rgb24"))
                axes[0, position].set_title(f"Overlay frame {index}")
                axes[0, position].axis("off")
                position += 1
    return figure
