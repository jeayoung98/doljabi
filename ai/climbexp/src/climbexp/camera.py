"""Per-frame ORB homographies into the reference frame (frame 0), and the camera-motion verdict.

Every processed frame is matched directly against the reference, never chained, so errors do
not accumulate. Features come from a copy whose long side is at most `register_max_side` px;
the homography is fitted to full-resolution coordinates.
"""
from typing import Callable

import cv2
import numpy as np
import pandas as pd

from .geometry import warp_points
from .schema import HOMOGRAPHY_COLUMNS

IDENTITY = np.eye(3)


class Registrar:
    """Frame -> reference homographies from background features, every people box masked out."""

    def __init__(self, config: dict) -> None:
        """The first measured frame becomes the reference."""
        self.config = config
        self.orb = cv2.ORB_create(nfeatures=config["orb_features"])
        self.matcher = cv2.BFMatcher(cv2.NORM_HAMMING)
        self.reference = None
        self.probes = None

    def measure(self, image: np.ndarray, people: list[list[float]], frame_idx: int) -> dict:
        """Camera row: homography into the reference (NaN if unmeasured) and its largest corner/centre shift in px."""
        height, width = image.shape[:2]
        scale = min(1.0, self.config["register_max_side"] / max(height, width))
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        if scale < 1:
            gray = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        mask = np.full(gray.shape, 255, dtype=np.uint8)
        for x1, y1, x2, y2 in people:
            cv2.rectangle(mask, (int(x1 * scale), int(y1 * scale)), (int(np.ceil(x2 * scale)), int(np.ceil(y2 * scale))), 0, -1)
        keypoints, descriptors = self.orb.detectAndCompute(gray, mask)
        points = np.float32([k.pt for k in keypoints]).reshape(-1, 2) / scale  # full-resolution px
        row = {"frame_idx": frame_idx, "shift_px": np.nan, "n_inliers": 0, **dict.fromkeys(HOMOGRAPHY_COLUMNS, np.nan)}
        if self.reference is None:
            self.reference = (points, descriptors)
            self.probes = np.float32([[0, 0], [width - 1, 0], [width - 1, height - 1], [0, height - 1], [width / 2, height / 2]])
            if descriptors is not None and len(points) >= self.config["min_matches"]:
                row.update(shift_px=0.0, n_inliers=len(points), **dict(zip(HOMOGRAPHY_COLUMNS, IDENTITY.ravel())))
            return row
        base_points, base_descriptors = self.reference
        if base_descriptors is None or descriptors is None or len(descriptors) < 2:
            return row
        matches = self.matcher.knnMatch(descriptors, base_descriptors, k=2)
        good = [pair[0] for pair in matches if len(pair) == 2 and pair[0].distance < self.config["match_ratio"] * pair[1].distance]
        if len(good) < self.config["min_matches"]:
            return row
        source = points[[m.queryIdx for m in good]]
        target = base_points[[m.trainIdx for m in good]]
        matrix, inliers = cv2.findHomography(source, target, cv2.RANSAC, self.config["ransac_threshold_px"])
        if matrix is None or inliers is None or not np.isfinite(matrix).all():
            return row
        row["n_inliers"] = int(inliers.sum())
        if row["n_inliers"] >= self.config["min_inliers"]:
            shift = float(np.linalg.norm(warp_points(self.probes, matrix) - self.probes, axis=1).max())
            if np.isfinite(shift):
                row.update(shift_px=shift, **dict(zip(HOMOGRAPHY_COLUMNS, matrix.ravel())))
        return row


def camera_motion(camera: pd.DataFrame, width: int, height: int, config: dict) -> tuple[str, float | None, float | None, list[str]]:
    """(motion, quantile shift, max shift, warnings) from the per-frame shifts after the reference row.

    static: the shift quantile is within max_shift_px, so one jolted frame no longer flips the verdict.
    registered: moves, but within max_register_shift_fraction of the long side.
    excluded: pans or zooms further than one homography to frame 0 can follow.
    unknown: too few frames matched to tell.
    """
    comparisons = camera.iloc[1:]
    valid = comparisons.shift_px.dropna()
    maximum = float(valid.max()) if len(valid) else None
    if comparisons.empty or len(valid) / len(comparisons) < config["min_valid_fraction"]:
        return "unknown", None, maximum, ["Camera motion unknown: too few background matches; coordinates are not registered."]
    quantile = float(valid.quantile(config["shift_quantile"]))
    if quantile <= config["max_shift_px"]:
        return "static", quantile, maximum, []
    # ponytail: one homography per frame into frame 0; following a pan/zoom needs a stitched wall mosaic.
    if quantile <= config["max_register_shift_fraction"] * max(width, height):
        warnings = ["Camera moves: landmarks and holds are registered into frame 0."]
        if comparisons.shift_px.isna().any():
            warnings.append("Some frames could not be matched; they reuse the nearest earlier measured homography.")
        return "registered", quantile, maximum, warnings
    return "excluded", quantile, maximum, ["Camera pans or zooms beyond the registration range: positions are not "
                                           "comparable across frames. Exclude this video from hold/contact analysis."]


def applied_homographies(camera: pd.DataFrame, motion: str) -> pd.DataFrame:
    """Copy whose h0..h8 hold what is applied: measured ones (gaps filled) when registered, else identity."""
    camera = camera.copy()
    if motion == "registered":
        camera[HOMOGRAPHY_COLUMNS] = camera[HOMOGRAPHY_COLUMNS].ffill().bfill()
    else:
        camera[HOMOGRAPHY_COLUMNS] = IDENTITY.ravel()
    return camera


def homography_lookup(camera: pd.DataFrame) -> Callable[[int], np.ndarray]:
    """frame_idx -> applied frame-to-reference homography (nearest camera row; identity for pre-1.1 bundles)."""
    if not set(HOMOGRAPHY_COLUMNS) <= set(camera.columns):
        return lambda frame_idx: IDENTITY
    camera = camera.sort_values("frame_idx")
    frames = camera.frame_idx.to_numpy()
    matrices = camera[HOMOGRAPHY_COLUMNS].to_numpy().reshape(-1, 3, 3)

    def get(frame_idx: int) -> np.ndarray:
        i = min(int(np.searchsorted(frames, frame_idx)), len(frames) - 1)
        if i > 0 and frame_idx - frames[i - 1] <= abs(frames[i] - frame_idx):
            i -= 1
        return matrices[i]
    return get


def register_skeleton(skeleton: pd.DataFrame, camera: pd.DataFrame, width: int, height: int) -> pd.DataFrame:
    """Copy with x_px/y_px = each frame's own-image landmarks (x_norm, y_norm) through its applied homography."""
    out = skeleton.copy()
    matrices = camera.set_index("frame_idx")[HOMOGRAPHY_COLUMNS].loc[out.frame_idx].to_numpy().reshape(-1, 3, 3)
    out[["x_px", "y_px"]] = warp_points(np.c_[out.x_norm * width, out.y_norm * height], matrices)
    return out


def into_reference(image: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    """The frame resampled into reference px (a plain copy when nothing is applied)."""
    if np.allclose(matrix, IDENTITY):
        return image.copy()
    return cv2.warpPerspective(image, matrix, (image.shape[1], image.shape[0]))
