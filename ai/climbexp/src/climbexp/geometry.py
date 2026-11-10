"""Small geometry helpers; boxes use displayed-image xyxy pixel coordinates."""
import numpy as np


def intersection_area(a: list[float], b: list[float]) -> float:
    """Return intersection area in square pixels."""
    return max(0.0, min(a[2], b[2]) - max(a[0], b[0])) * max(0.0, min(a[3], b[3]) - max(a[1], b[1]))


def box_area(box: list[float]) -> float:
    """Return nonnegative box area in square pixels."""
    return max(0.0, box[2] - box[0]) * max(0.0, box[3] - box[1])


def iou(a: list[float], b: list[float]) -> float:
    """Return intersection over union of two displayed pixel boxes."""
    intersection = intersection_area(a, b)
    union = box_area(a) + box_area(b) - intersection
    return intersection / union if union else 0.0


def warp_points(points, matrices: np.ndarray) -> np.ndarray:
    """Map (n, 2) px points through one 3x3 homography, or one homography per point (n, 3, 3)."""
    points = np.asarray(points, dtype=float).reshape(-1, 2)
    homogeneous = np.c_[points, np.ones(len(points))]
    mapped = homogeneous @ matrices.T if np.ndim(matrices) == 2 else np.einsum("nij,nj->ni", matrices, homogeneous)
    return mapped[:, :2] / mapped[:, 2:]


def warp_box(box: list[float], matrix: np.ndarray, width: int, height: int) -> list[float] | None:
    """Bounding box of a homography-warped box, clipped to the image; None if nothing is left."""
    x1, y1, x2, y2 = box
    corners = warp_points([[x1, y1], [x2, y1], [x2, y2], [x1, y2]], matrix)
    low = np.maximum(corners.min(axis=0), [0, 0])
    high = np.minimum(corners.max(axis=0), [width, height])
    return [*low.tolist(), *high.tolist()] if np.all(high > low) else None


def landmark_bbox(landmarks: list, width: int, height: int, threshold: float, padding: float) -> list[float] | None:
    """Bound visible normalized landmarks in displayed pixels, padded and clipped."""
    points = np.array([[p.x * width, p.y * height] for p in landmarks if p.visibility >= threshold])
    if len(points) < 2:
        return None
    low = np.maximum(points.min(axis=0) - padding, [0, 0])
    high = np.minimum(points.max(axis=0) + padding, [width, height])
    return [*low.tolist(), *high.tolist()] if np.all(high > low) else None
