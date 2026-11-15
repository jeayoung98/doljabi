"""Versioned intermediate-data contracts, checked on both write and read."""
from enum import StrEnum
from typing import Any

import numpy as np
import pandas as pd

from .geometry import warp_points

SCHEMA_VERSION = "1.1.0"
LANDMARK_NAMES = (
    "nose left_eye_inner left_eye left_eye_outer right_eye_inner right_eye right_eye_outer "
    "left_ear right_ear mouth_left mouth_right left_shoulder right_shoulder left_elbow "
    "right_elbow left_wrist right_wrist left_pinky right_pinky left_index right_index "
    "left_thumb right_thumb left_hip right_hip left_knee right_knee left_ankle right_ankle "
    "left_heel right_heel left_foot_index right_foot_index"
).split()
LIMB_IDS = {"LH": [15, 19, 17], "RH": [16, 20, 18], "LF": [29, 31], "RF": [30, 32]}
SKELETON_COLUMNS = ["frame_idx", "timestamp_ms", "landmark_id", "landmark_name", "x_px", "y_px",
                    "x_norm", "y_norm", "z", "visibility", "presence", "wx", "wy", "wz", "detected"]
LIMB_COLUMNS = ["frame_idx", "timestamp_ms", "limb", "x_px", "y_px", "wx", "wy", "wz", "visibility"]
HOMOGRAPHY_COLUMNS = [f"h{i}" for i in range(9)]  # row-major 3x3, this frame's px -> reference px
CAMERA_COLUMNS = ["frame_idx", "shift_px", "n_inliers", *HOMOGRAPHY_COLUMNS]
CAMERA_MOTIONS = ("static", "registered", "excluded", "unknown")


class HoldType(StrEnum):
    JUG = "jug"
    CRIMP = "crimp"
    SLOPER = "sloper"
    PINCH = "pinch"
    POCKET = "pocket"
    VOLUME = "volume"
    FOOT_CHIP = "foot_chip"
    UNKNOWN = "unknown"


class PullDirection(StrEnum):
    N = "N"
    NE = "NE"
    E = "E"
    SE = "SE"
    S = "S"
    SW = "SW"
    W = "W"
    NW = "NW"
    ANY = "any"
    UNKNOWN = "unknown"


def require(condition: bool, message: str) -> None:
    """Raise a stable validation error, including when Python assertions are disabled."""
    if not condition:
        raise ValueError(f"Schema: {message}")


def validate_meta(meta: dict[str, Any]) -> None:
    """Validate video metadata and explicit pixel/world coordinate semantics."""
    required = {"schema_version", "video_id", "source_path", "width", "height", "rotation_applied",
                "fps_nominal", "n_frames", "duration_ms", "camera_static", "camera_max_shift_px",
                "camera_motion", "camera_shift_quantile_px",
                "pose_model", "hold_source", "hold_weights", "config", "package_versions",
                "created_at", "coordinates", "n_processed_frames", "warnings"}
    require(required <= meta.keys(), f"missing meta keys: {required - meta.keys()}")
    require(meta["schema_version"] == SCHEMA_VERSION, "unsupported schema version")
    for key in ("width", "height", "n_frames", "n_processed_frames"):
        require(type(meta[key]) is int and meta[key] > 0, f"invalid {key}")
    require(meta["n_processed_frames"] <= meta["n_frames"], "processed count exceeds decoded count")
    require(meta["rotation_applied"] in {0, 90, 180, 270}, "invalid rotation")
    require(meta["hold_source"] in {"manual", "yolo"}, "invalid hold source")
    require(meta["camera_static"] is None or type(meta["camera_static"]) is bool, "invalid camera status")
    require(meta["camera_motion"] in CAMERA_MOTIONS, "invalid camera motion")
    require(np.isfinite(meta["duration_ms"]) and meta["duration_ms"] >= 0, "invalid duration")
    for key in ("camera_max_shift_px", "camera_shift_quantile_px", "fps_nominal"):
        require(meta[key] is None or (np.isfinite(meta[key]) and meta[key] >= 0), f"invalid {key}")
    require(meta["coordinates"] == COORDINATES, "coordinate convention mismatch")


COORDINATES = {"origin": "top-left", "x": "right", "y": "down", "unit": "px",
               "image_space": "rotation-corrected original resolution",
               "reference_frame": "frame 0: x_px/y_px and holds of a moving camera are registered into it "
                                  "(camera h0..h8); x_norm/y_norm stay in each frame's own image",
               "world_unit": "m", "world_origin": "hip midpoint", "world_frame": "MediaPipe relative; not wall coordinates"}


def validate_holds(holds: list[dict], width: int, height: int) -> None:
    """Validate bounded displayed-image boxes, polygons, IDs and label domains."""
    require(isinstance(holds, list), "holds must be a list")
    required = {"hold_id", "bbox_px", "center_px", "polygon_px", "confidence", "support", "source",
                "type", "pull_dir", "is_route", "start", "finish"}
    for index, hold in enumerate(holds, 1):
        require(required <= hold.keys(), "incomplete hold fields")
        require(hold["hold_id"] == f"H{index}", "hold IDs must be sequential")
        box = np.asarray(hold["bbox_px"], dtype=float)
        require(box.shape == (4,) and np.isfinite(box).all(), "invalid hold bbox")
        x1, y1, x2, y2 = box
        require(0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height, "hold bbox outside image")
        center = np.asarray(hold["center_px"], dtype=float)
        require(center.shape == (2,) and np.isfinite(center).all(), "invalid hold center")
        require(x1 <= center[0] <= x2 and y1 <= center[1] <= y2, "center outside bbox")
        if hold["polygon_px"] is not None:
            polygon = np.asarray(hold["polygon_px"], dtype=float)
            require(polygon.ndim == 2 and polygon.shape[1] == 2 and len(polygon) >= 3,
                    "polygon needs at least three xy points")
            require(np.isfinite(polygon).all() and (polygon >= [x1, y1]).all() and
                    (polygon <= [x2, y2]).all(), "polygon outside bbox")
        for key in ("confidence", "support"):
            require(isinstance(hold[key], (int, float)) and np.isfinite(hold[key]) and 0 <= hold[key] <= 1,
                    f"invalid hold {key}")
        require(hold["type"] in set(HoldType), "invalid hold type")
        require(hold["pull_dir"] in set(PullDirection), "invalid pull direction")
        require(hold["source"] in {"manual", "yolo"}, "invalid hold source")
        for key in ("is_route", "start", "finish"):
            require(hold[key] is None or type(hold[key]) is bool, f"invalid {key}")
    centers = [(-h["center_px"][1], h["center_px"][0]) for h in holds]
    require(centers == sorted(centers), "holds must sort bottom to top, then left to right")


def validate_table(table: pd.DataFrame, columns: list[str], keys: list[str]) -> None:
    """Check exact columns, unique row keys and integer nonnegative frame indices."""
    require(list(table.columns) == columns, f"expected columns {columns}")
    require(not table.empty, "empty table")
    require(not table.duplicated(keys).any(), f"duplicate keys {keys}")
    require(pd.api.types.is_integer_dtype(table.frame_idx) and (table.frame_idx >= 0).all(), "invalid frame indices")


def validate_time(table: pd.DataFrame) -> None:
    """Require one finite decoder timestamp per frame, increasing in frame order."""
    require(np.isfinite(table.timestamp_ms).all(), "nonfinite timestamp")
    require((table.groupby("frame_idx").timestamp_ms.nunique() == 1).all(), "inconsistent frame time")
    times = table.groupby("frame_idx").timestamp_ms.first().to_numpy()
    require((np.diff(times) > 0).all(), "nonmonotonic timestamps")


def validate_skeleton(table: pd.DataFrame) -> None:
    """Validate all 33 landmarks, including explicit missing-detection rows."""
    validate_table(table, SKELETON_COLUMNS, ["frame_idx", "landmark_id"])
    validate_time(table)
    require(pd.api.types.is_integer_dtype(table.landmark_id), "landmark IDs must be integers")
    require(table.landmark_id.between(0, 32).all(), "invalid landmark ID")
    require((table.groupby("frame_idx").size() == 33).all(), "each frame must have 33 landmarks")
    require((table.landmark_name == table.landmark_id.map(dict(enumerate(LANDMARK_NAMES)))).all(), "landmark name mismatch")
    require(pd.api.types.is_bool_dtype(table.detected), "detected must be boolean")
    require((table.groupby("frame_idx").detected.nunique() == 1).all(), "inconsistent detected flag")
    values = table.loc[:, SKELETON_COLUMNS[4:14]]
    require(np.isfinite(values[table.detected].to_numpy()).all(), "detected landmarks must be finite")
    require(values[~table.detected].isna().all().all(), "missing detection must have null measurements")
    for key in ("visibility", "presence"):
        require(table.loc[table.detected, key].between(0, 1).all(), f"invalid {key}")


def validate_limbs(table: pd.DataFrame) -> None:
    """Validate four endpoints per frame in px and relative world metres."""
    validate_table(table, LIMB_COLUMNS, ["frame_idx", "limb"])
    validate_time(table)
    require(table.limb.isin(LIMB_IDS).all(), "invalid limb")
    require((table.groupby("frame_idx").size() == 4).all(), "each frame must have four limbs")
    values = table[LIMB_COLUMNS[3:]]
    require((values.isna().all(axis=1) | np.isfinite(values).all(axis=1)).all(), "partially missing limb")
    require(table.visibility.dropna().between(0, 1).all(), "invalid limb visibility")


def validate_camera(table: pd.DataFrame) -> None:
    """Validate camera shifts in px (NaN = not measured) and the homography applied to every frame."""
    validate_table(table, CAMERA_COLUMNS, ["frame_idx"])
    require(pd.api.types.is_integer_dtype(table.n_inliers) and (table.n_inliers >= 0).all(), "invalid inlier count")
    valid = table.shift_px.dropna()
    require(np.isfinite(valid).all() and (valid >= 0).all(), "invalid shift")
    require(np.isfinite(table[HOMOGRAPHY_COLUMNS].to_numpy()).all(), "every camera row needs an applied homography")


def validate_summary(summary: dict[str, Any]) -> None:
    """Validate JSON QA statistics without treating missing observations as zero."""
    required = {"failed_frame_fraction", "mean_visibility", "limb_displacement", "hold_count",
                "camera_static", "camera_motion", "camera_max_shift_px", "camera_unmeasured_samples",
                "n_decoded_frames", "n_processed_frames", "jitter_note"}
    require(required <= summary.keys(), "incomplete QA summary")
    require(0 <= summary["failed_frame_fraction"] <= 1, "invalid failure fraction")
    require(set(summary["mean_visibility"]) == set(LANDMARK_NAMES), "incomplete visibility summary")
    require(set(summary["limb_displacement"]) == set(LIMB_IDS), "incomplete limb summary")
    for value in summary["mean_visibility"].values():
        require(value is None or (np.isfinite(value) and 0 <= value <= 1), "invalid mean visibility")
    for key in ("hold_count", "camera_unmeasured_samples", "n_decoded_frames", "n_processed_frames"):
        require(type(summary[key]) is int and summary[key] >= 0, f"invalid summary {key}")
    for values in summary["limb_displacement"].values():
        require(type(values["count"]) is int and values["count"] >= 0, "invalid displacement count")
        for value in [values["mean_px"], *values["quantiles_px"].values()]:
            require(value is None or (np.isfinite(value) and value >= 0), "invalid displacement statistic")


def validate_bundle(bundle: dict[str, Any]) -> None:
    """Check individual files plus frame, timestamp and pixel-scale consistency."""
    meta, skeleton, limbs, camera = (bundle[k] for k in ("meta", "skeleton", "limbs", "camera"))
    validate_meta(meta)
    validate_holds(bundle["holds"], meta["width"], meta["height"])
    validate_skeleton(skeleton)
    validate_limbs(limbs)
    validate_camera(camera)
    times = skeleton.groupby("frame_idx").timestamp_ms.first()
    limb_times = limbs.groupby("frame_idx").timestamp_ms.first()
    expected = list(range(0, meta["n_frames"], meta["config"]["video"]["stride"]))
    require(times.index.tolist() == expected, "skeleton frame indices disagree with stride/count")
    require(len(times) == meta["n_processed_frames"], "processed frame count mismatch")
    require(times.equals(limb_times), "skeleton and limbs frames/timestamps differ")
    require(camera.frame_idx.lt(meta["n_frames"]).all(), "camera frame out of range")
    require(set(times.index) <= set(camera.frame_idx), "camera rows missing for skeleton frames")
    detected = skeleton[skeleton.detected]
    # x_px/y_px = the model's own-frame pixels mapped through that frame's applied homography.
    matrices = camera.set_index("frame_idx")[HOMOGRAPHY_COLUMNS].loc[detected.frame_idx].to_numpy().reshape(-1, 3, 3)
    expected = warp_points(np.c_[detected.x_norm * meta["width"], detected.y_norm * meta["height"]], matrices)
    require(np.allclose(detected[["x_px", "y_px"]].to_numpy(), expected), "pixel conversion/registration mismatch")
    missing = set(skeleton.loc[~skeleton.detected, "frame_idx"])
    require(limbs.loc[limbs.frame_idx.isin(missing), LIMB_COLUMNS[3:]].isna().all().all(), "limbs exist on failed frames")
