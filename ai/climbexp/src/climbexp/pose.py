"""MediaPipe VIDEO inference and immutable raw landmark/endpoint extraction."""
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import cv2
import numpy as np
import pandas as pd

from .geometry import box_area, iou, landmark_bbox
from .schema import LANDMARK_NAMES, LIMB_IDS, SKELETON_COLUMNS, LIMB_COLUMNS, validate_skeleton


class PoseExtractor:
    """Own a VIDEO landmarker and maintain one climber using displayed-box IoU."""

    def __init__(self, config: dict[str, Any]) -> None:
        """Create the CPU/GPU Tasks runner from a local .task file."""
        import mediapipe as mp
        from mediapipe.tasks import python
        from mediapipe.tasks.python import vision

        if not Path(config["model_path"]).is_file():
            raise FileNotFoundError(f"Pose model missing: {config['model_path']}. Run scripts/download_models.py")
        self.mp = mp
        delegate = python.BaseOptions.Delegate.GPU if config["device"] == "gpu" else python.BaseOptions.Delegate.CPU
        options = vision.PoseLandmarkerOptions(
            # Read in Python so Windows non-ASCII project paths work with the native runner.
            base_options=python.BaseOptions(model_asset_buffer=Path(config["model_path"]).read_bytes(), delegate=delegate),
            running_mode=vision.RunningMode.VIDEO,
            num_poses=config["num_poses"],
            min_pose_detection_confidence=config["detection_confidence"],
            min_pose_presence_confidence=config["presence_confidence"],
            min_tracking_confidence=config["tracking_confidence"],
        )
        self.runner = vision.PoseLandmarker.create_from_options(options)
        self.config = config
        self.previous_box: list[float] | None = None
        self.last_seen_frame: int | None = None
        self.last_timestamp = -1
        self.origin: float | None = None
        self.timestamp_adjustments = 0
        self.track_reacquisitions = 0

    def close(self) -> None:
        """Release native model resources."""
        self.runner.close()

    def process(self, image: np.ndarray, frame_idx: int, timestamp_ms: float) -> tuple[list[dict], list[list[float]]]:
        """Return raw long-format rows and ALL visible person boxes in displayed px."""
        if self.origin is None:
            self.origin = timestamp_ms
        rounded = round(timestamp_ms - self.origin)
        task_timestamp = max(rounded, self.last_timestamp + 1)
        self.timestamp_adjustments += int(task_timestamp != rounded)
        self.last_timestamp = task_timestamp
        height, width = image.shape[:2]
        # MediaPipe shrinks its input to ~256 px internally, so feeding 4K only costs time.
        # Landmarks are normalised, so pixel coordinates below still use the original size.
        limit = self.config.get("max_input_side")
        if limit and max(height, width) > limit:
            scale = limit / max(height, width)
            image = cv2.resize(image, (round(width * scale), round(height * scale)), interpolation=cv2.INTER_AREA)
        result = self.runner.detect_for_video(
            self.mp.Image(image_format=self.mp.ImageFormat.SRGB, data=cv2.cvtColor(image, cv2.COLOR_BGR2RGB)),
            task_timestamp,
        )
        boxes = [landmark_bbox(points, width, height, self.config["bbox_visibility"],
                               self.config["bbox_padding_px"]) for points in result.pose_landmarks]
        selected = self.select_track(boxes, frame_idx)
        if selected is None:
            rows = missing_pose_rows(frame_idx, timestamp_ms)
        else:
            rows = []
            for index, (point, world) in enumerate(zip(result.pose_landmarks[selected], result.pose_world_landmarks[selected], strict=True)):
                rows.append(dict(zip(SKELETON_COLUMNS, [frame_idx, timestamp_ms, index, LANDMARK_NAMES[index],
                    point.x * width, point.y * height, point.x, point.y, point.z, point.visibility, point.presence,
                    world.x, world.y, world.z, True])))
        return rows, [box for box in boxes if box is not None]

    def select_track(self, boxes: list[list[float] | None], frame_idx: int) -> int | None:
        """Keep IoU identity; after a configured gap reacquire the largest pose."""
        candidates = [i for i, box in enumerate(boxes) if box is not None]
        if not candidates:
            return None
        expired = self.last_seen_frame is not None and frame_idx - self.last_seen_frame > self.config["track_max_gap_frames"]
        if self.previous_box is None or expired:
            selected = max(candidates, key=lambda i: box_area(boxes[i]))
            self.track_reacquisitions += int(expired)
        else:
            selected = max(candidates, key=lambda i: iou(self.previous_box, boxes[i]))
            if iou(self.previous_box, boxes[selected]) < self.config["track_min_iou"]:
                return None
        self.previous_box = boxes[selected]
        self.last_seen_frame = frame_idx
        return selected


class SavedPose:
    """Stands in for PoseExtractor by replaying a bundle's saved landmarks (no inference).

    Rows come back in the frame's own pixels (x_norm * width), whatever registration the bundle
    had, and the climber's landmark box is the only person box, as MediaPipe gives one pose here.
    """

    def __init__(self, bundle_dir: str | Path, config: dict[str, Any]) -> None:
        """Load and validate the bundle's skeleton; config is the pose section it was made with."""
        bundle_dir = Path(bundle_dir)
        meta = json.loads((bundle_dir / "meta.json").read_text(encoding="utf-8"))
        skeleton = pd.read_parquet(bundle_dir / "skeleton.parquet")
        validate_skeleton(skeleton)
        skeleton["x_px"], skeleton["y_px"] = skeleton.x_norm * meta["width"], skeleton.y_norm * meta["height"]
        self.frames = dict(tuple(skeleton.groupby("frame_idx")))
        self.config = config
        self.timestamp_adjustments = meta.get("pose_timestamp_adjustments", 0)
        self.track_reacquisitions = meta.get("track_reacquisitions", 0)

    def process(self, image: np.ndarray, frame_idx: int, timestamp_ms: float) -> tuple[list[dict], list[list[float]]]:
        """Saved rows for this frame plus the climber box; frames never saved come back undetected."""
        frame = self.frames.get(frame_idx)
        if frame is None:
            return missing_pose_rows(frame_idx, timestamp_ms), []
        height, width = image.shape[:2]
        points = [SimpleNamespace(x=r.x_norm, y=r.y_norm, visibility=r.visibility) for r in frame.itertuples()]
        box = landmark_bbox(points, width, height, self.config["bbox_visibility"], self.config["bbox_padding_px"]) \
            if frame.detected.iloc[0] else None
        return frame[SKELETON_COLUMNS].to_dict("records"), [box] if box else []

    def close(self) -> None:
        """Nothing to release."""


def missing_pose_rows(frame_idx: int, timestamp_ms: float) -> list[dict]:
    """Keep all 33 landmarks with NaN measurements for an undetected frame."""
    return [dict(zip(SKELETON_COLUMNS, [frame_idx, timestamp_ms, index, name, *([np.nan] * 10), False]))
            for index, name in enumerate(LANDMARK_NAMES)]


def derive_limbs(skeleton: pd.DataFrame) -> pd.DataFrame:
    """Visibility-weight hand/foot endpoints in displayed px and relative world m."""
    validate_skeleton(skeleton)
    rows = []
    coordinates = ["x_px", "y_px", "wx", "wy", "wz"]
    for frame_idx, frame in skeleton.groupby("frame_idx", sort=True):
        indexed = frame.set_index("landmark_id")
        for limb, ids in LIMB_IDS.items():
            points = indexed.loc[ids]
            weights = points.visibility.to_numpy()
            if not np.isfinite(weights).all() or weights.sum() <= 0:
                values = [np.nan] * 6
            else:
                values = [*np.average(points[coordinates], weights=weights, axis=0).tolist(),
                          float(np.average(weights, weights=weights))]
            rows.append([frame_idx, float(frame.timestamp_ms.iloc[0]), limb, *values])
    return pd.DataFrame(rows, columns=LIMB_COLUMNS)


def smooth_limbs(limbs: pd.DataFrame, window: int) -> pd.DataFrame:
    """Return a copy with *_smooth columns; preserve null gaps and every raw value."""
    if window < 1:
        raise ValueError("window must be positive")
    result = limbs.copy(deep=True)
    for column in ("x_px", "y_px", "wx", "wy", "wz"):
        result[column + "_smooth"] = np.nan
        for _, group in result.sort_values("frame_idx").groupby("limb"):
            values = group[column]
            segments = values.isna().cumsum()
            smoothed = values.groupby(segments).transform(lambda s: s.rolling(window, center=True, min_periods=1).mean())
            result.loc[group.index, column + "_smooth"] = smoothed.where(values.notna())
    return result
