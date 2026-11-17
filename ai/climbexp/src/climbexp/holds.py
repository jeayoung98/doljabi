"""Manual hold import, person occlusion filtering, and multi-frame YOLO fusion."""
import json
import os
from pathlib import Path

import numpy as np

from .geometry import box_area, intersection_area, iou
from .schema import validate_holds


def assign_ids(holds: list[dict]) -> list[dict]:
    """Assign stable H1.. IDs from bottom to top, then left to right on equal y."""
    ordered = sorted(holds, key=lambda hold: (-hold["center_px"][1], hold["center_px"][0]))
    return [{**hold, "hold_id": f"H{index}"} for index, hold in enumerate(ordered, 1)]


def make_hold(box: list[float], polygon: list | None, confidence: float, support: float, source: str) -> dict:
    """Create one hold in displayed-image px with downstream annotation placeholders."""
    return {"hold_id": "", "bbox_px": box, "center_px": [(box[0] + box[2]) / 2, (box[1] + box[3]) / 2],
            "polygon_px": polygon, "confidence": confidence, "support": support, "source": source,
            "type": "unknown", "pull_dir": "unknown", "is_route": None, "start": None, "finish": None}


def import_manual(path: str | Path, width: int, height: int) -> list[dict]:
    """Read native holds or LabelMe polygons already in rotated original pixel space."""
    with Path(path).open(encoding="utf-8") as handle:
        payload = json.load(handle)
    if isinstance(payload, list):
        holds = [{**hold, "source": "manual"} for hold in payload]
    elif isinstance(payload, dict) and "shapes" in payload:
        if payload.get("imageWidth") != width or payload.get("imageHeight") != height:
            raise ValueError("LabelMe dimensions must match rotation-corrected video")
        holds = []
        for shape in payload["shapes"]:
            if shape.get("shape_type", "polygon") != "polygon":
                raise ValueError("Only LabelMe polygon shapes are supported")
            points = np.asarray(shape["points"], dtype=float)
            if points.ndim != 2 or points.shape[1] != 2 or len(points) < 3:
                raise ValueError("LabelMe polygon needs three or more xy points")
            box = [*points.min(axis=0).tolist(), *points.max(axis=0).tolist()]
            holds.append(make_hold(box, points.tolist(), 1.0, 1.0, "manual"))
    else:
        raise ValueError("Manual annotation must be a holds list or LabelMe polygon object")
    holds = assign_ids(holds)
    validate_holds(holds, width, height)
    return holds


class HoldDetector:
    """Lazy YOLO inference; user-provided climbing weights are required."""

    def __init__(self, config: dict) -> None:
        """Load a local detector/segmenter without silently downloading COCO weights."""
        runtime_dir = Path(config["weights"]).resolve().parent.parent / ".runtime" / "ultralytics"
        runtime_dir.mkdir(parents=True, exist_ok=True)
        os.environ.setdefault("YOLO_CONFIG_DIR", str(runtime_dir))
        import torch
        from ultralytics import YOLO

        if not config["weights"] or not Path(config["weights"]).is_file():
            raise FileNotFoundError(
                f"Hold model missing: {config['weights']}. Run scripts/download_hold_model.py"
            )
        if str(config["device"]).lower() != "cpu" and not torch.cuda.is_available():
            raise RuntimeError(
                "CUDA hold inference was requested, but CUDA PyTorch is unavailable. "
                "Install requirements-gpu.txt as described in README.md."
            )
        self.model = YOLO(config["weights"])
        self.config = config

    def detect(self, image: np.ndarray, people: list[list[float]], frame_idx: int) -> list[dict]:
        """Detect holds in displayed px; exclude person overlap as fraction of hold area."""
        result = self.model.predict(image, device=self.config["device"], conf=self.config["confidence"],
                                    iou=self.config["nms_iou"], imgsz=self.config["image_size"],
                                    classes=self.config["classes"], half=self.config["half"],
                                    verbose=False)[0]
        detections = []
        if result.boxes is None:
            return detections
        for index, (box, confidence) in enumerate(zip(result.boxes.xyxy.cpu().numpy(), result.boxes.conf.cpu().numpy())):
            box = box.astype(float).tolist()
            if box_area(box) <= 0:
                continue
            if any(intersection_area(box, person) / box_area(box) > self.config["person_overlap_fraction"] for person in people):
                continue
            polygon = result.masks.xy[index].astype(float).tolist() if result.masks is not None else None
            if polygon is not None and len(polygon) < 3:
                polygon = None
            if polygon:
                # Mask contour rounding can put its edge just outside the detection box.
                polygon = np.clip(polygon, box[:2], box[2:]).tolist()
            detections.append({"bbox_px": box, "polygon_px": polygon, "confidence": float(confidence), "frame_idx": frame_idx})
        return detections


def merge_detections(detections: list[dict], n_sample_frames: int, config: dict) -> list[dict]:
    """Greedily cluster IoU with at most one vote/frame; support includes empty samples."""
    if n_sample_frames < 1:
        raise ValueError("Support denominator must be positive")
    clusters: list[list[dict]] = []
    for detection in sorted(detections, key=lambda d: (d["frame_idx"], -d["confidence"])):
        scores = [iou(detection["bbox_px"], np.mean([d["bbox_px"] for d in group], axis=0).tolist()) for group in clusters]
        candidates = [i for i, score in enumerate(scores) if score >= config["merge_iou"]]
        if candidates:
            best = max(candidates, key=lambda i: scores[i])
            if detection["frame_idx"] not in {d["frame_idx"] for d in clusters[best]}:
                clusters[best].append(detection)
        else:
            clusters.append([detection])
    holds = []
    for group in clusters:
        support = len(group) / n_sample_frames
        if support < config["min_support"]:
            continue
        polygon_candidates = [d for d in group if d["polygon_px"]]
        polygon = max(polygon_candidates, key=lambda d: d["confidence"])["polygon_px"] if polygon_candidates else None
        box = np.mean([d["bbox_px"] for d in group], axis=0)
        if polygon is not None:
            # Keep one measured contour, expanding the mean box to contain it.
            points = np.asarray(polygon)
            box[:2] = np.minimum(box[:2], points.min(axis=0))
            box[2:] = np.maximum(box[2:], points.max(axis=0))
        holds.append(make_hold(box.tolist(), polygon, float(np.mean([d["confidence"] for d in group])), support, "yolo"))
    return assign_ids(holds)


def sample_frame_indices(timestamps: list[float], count: int) -> set[int]:
    """Choose unique frames nearest equally spaced actual presentation times."""
    times = np.asarray(timestamps)
    targets = np.linspace(times[0], times[-1], min(count, len(times)))
    right = np.searchsorted(times, targets).clip(0, len(times) - 1)
    left = np.maximum(right - 1, 0)
    closest = np.where(abs(times[left] - targets) <= abs(times[right] - targets), left, right)
    return set(closest.tolist())
