"""Box-prompted SAM masks that turn detector boxes into hold outlines."""
import os
from pathlib import Path
from typing import Callable

import cv2
import numpy as np

from .geometry import box_area, intersection_area, warp_box, warp_points


def occlusion(box: list[float], people: list[list[float]]) -> float:
    """Largest fraction of the hold box covered by any one person box."""
    area = box_area(box)
    return max((intersection_area(box, person) / area for person in people), default=0.0) if area else 1.0


def choose_mask_frames(holds: list[dict], people_by_frame: dict[int, list[list[float]]],
                       max_occlusion: float, skip_empty: bool = True) -> dict[int, list[int]]:
    """Greedy cover: few frames, each hold taken where no person hides it.

    A frame with no person box usually means pose detection missed the climber, not
    that the wall is clear, so such frames are skipped while any other frame exists
    (pass skip_empty=False for a trusted empty-wall image). Holds hidden in every
    candidate frame go to the frame where they are least covered.
    Returns {frame_idx: [hold list indices]}.
    """
    if not people_by_frame:
        raise ValueError("Mask frame selection needs at least one candidate frame")
    frames = sorted(f for f, people in people_by_frame.items() if people or not skip_empty)
    frames = frames or sorted(people_by_frame)
    cover = {f: [occlusion(h["bbox_px"], people_by_frame[f]) for h in holds] for f in frames}
    remaining = {i for i in range(len(holds))}
    plan: dict[int, list[int]] = {}
    while remaining:
        best = max(frames, key=lambda f: (sum(cover[f][i] <= max_occlusion for i in remaining), -f))
        chosen = [i for i in remaining if cover[best][i] <= max_occlusion]
        if not chosen:
            break
        plan.setdefault(best, []).extend(chosen)
        remaining -= set(chosen)
    for i in remaining:
        least = min(frames, key=lambda f: (cover[f][i], f))
        plan.setdefault(least, []).append(i)
    return {f: sorted(indices) for f, indices in plan.items()}


def mask_to_polygon(mask: np.ndarray, box: list[float], min_area_fraction: float,
                    epsilon_px: float) -> tuple[list | None, float]:
    """Keep the largest outline inside the detector box.

    Returns (polygon or None, mask area / box area). The mask is cut to the box so a
    leak into a volume or neighbouring hold cannot grow the outline past the detection.
    """
    height, width = mask.shape
    x1, y1 = max(0, int(np.floor(box[0]))), max(0, int(np.floor(box[1])))
    x2, y2 = min(width, int(np.ceil(box[2]))), min(height, int(np.ceil(box[3])))
    clipped = np.zeros((height, width), dtype=np.uint8)
    clipped[y1:y2, x1:x2] = mask[y1:y2, x1:x2] > 0
    contours, _ = cv2.findContours(clipped, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    area = box_area(box)
    if not contours or not area:
        return None, 0.0
    contour = max(contours, key=cv2.contourArea)
    fraction = float(cv2.contourArea(contour) / area)
    if fraction < min_area_fraction:
        return None, fraction
    contour = cv2.approxPolyDP(contour, epsilon_px, True).reshape(-1, 2)
    if len(contour) < 3:
        return None, fraction
    polygon = np.clip(contour.astype(float), box[:2], box[2:])
    return polygon.tolist(), fraction


class HoldSegmenter:
    """Ultralytics SAM/SAM2 predictor; the image is encoded once per frame."""

    def __init__(self, config: dict) -> None:
        """Load local SAM weights (sam2*.pt uses the SAM2 predictor)."""
        weights = Path(config["weights"])
        os.environ.setdefault("YOLO_CONFIG_DIR", str(weights.resolve().parent.parent / ".runtime" / "ultralytics"))
        if not weights.is_file():
            raise FileNotFoundError(f"SAM weights missing: {weights}. Run scripts/download_sam_model.py")
        from ultralytics.models.sam import Predictor, SAM2Predictor

        cls = SAM2Predictor if weights.name.startswith("sam2") else Predictor
        self.predictor = cls(overrides={"model": str(weights), "task": "segment", "mode": "predict",
                                        "device": str(config["device"]), "half": config["half"],
                                        "imgsz": 1024, "verbose": False, "save": False})
        self.config = config

    def segment(self, image: np.ndarray, boxes: list[list[float]]) -> list[np.ndarray]:
        """Return one full-size boolean mask per box, in box order."""
        self.predictor.set_image(image)
        masks = []
        try:
            for start in range(0, len(boxes), self.config["chunk_size"]):
                chunk = boxes[start:start + self.config["chunk_size"]]
                result = self.predictor(bboxes=chunk, multimask_output=False)[0]
                data = result.masks.data.cpu().numpy() if result.masks is not None else np.zeros((0, *image.shape[:2]))
                if len(data) != len(chunk):
                    raise RuntimeError(f"SAM returned {len(data)} masks for {len(chunk)} boxes")
                masks.extend(data > 0.5)
        finally:
            self.predictor.reset_image()
        return masks


def apply_masks(holds: list[dict], images: dict[int, np.ndarray], plan: dict[int, list[int]],
                segmenter, config: dict, to_reference: Callable[[int], np.ndarray] | None = None) -> tuple[list[dict], dict]:
    """Fill polygon_px with SAM outlines; keep the detector box on failure.

    Holds are in reference px. With to_reference (frame -> reference homography, moving camera)
    each prompt box is mapped into the mask frame and the outline back into reference px.
    Adds mask_source ('sam' or None), mask_frame_idx and mask_area_fraction per hold.
    """
    out = [dict(hold) for hold in holds]
    for frame_idx, indices in plan.items():
        image = images[frame_idx]
        matrix = None if to_reference is None else to_reference(frame_idx)
        boxes = {i: holds[i]["bbox_px"] if matrix is None else
                 warp_box(holds[i]["bbox_px"], np.linalg.inv(matrix), image.shape[1], image.shape[0]) for i in indices}
        indices = [i for i in indices if boxes[i] is not None]  # a hold can be out of this frame's view
        masks = segmenter.segment(image, [boxes[i] for i in indices]) if indices else []
        for i, mask in zip(indices, masks):
            polygon, fraction = mask_to_polygon(mask, boxes[i], config["min_area_fraction"], config["epsilon_px"])
            if polygon and matrix is not None:
                box = holds[i]["bbox_px"]
                polygon = np.clip(warp_points(polygon, matrix), box[:2], box[2:]).tolist()
            out[i].update(polygon_px=polygon if polygon else holds[i]["polygon_px"],
                          mask_source="sam" if polygon else None,
                          mask_frame_idx=int(frame_idx), mask_area_fraction=round(fraction, 4))
    stats = {"n_holds": len(out), "n_sam_masks": sum(h.get("mask_source") == "sam" for h in out),
             "mask_frames": sorted(int(f) for f in plan)}
    return out, stats
