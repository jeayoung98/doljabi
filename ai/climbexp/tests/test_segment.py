"""SAM outline step: frame choice, mask to polygon, and pipeline wiring with a fake model."""
import numpy as np

from climbexp.io_data import load_video_bundle
from climbexp.pipeline import extract_video
from climbexp.segment import apply_masks, choose_mask_frames, mask_to_polygon
from conftest import MissingPose


def hold(box):
    return {"bbox_px": box, "polygon_px": None}


def test_choose_frames_avoids_person_and_skips_missed_detection():
    holds = [hold([0, 0, 10, 10]), hold([50, 50, 60, 60])]
    people = {0: [], 5: [[0, 0, 20, 20]], 9: [[45, 45, 70, 70]]}
    plan = choose_mask_frames(holds, people, 0.0)
    assert 0 not in plan  # no person box = missed climber, not an empty wall
    assert plan == {5: [1], 9: [0]}
    assert choose_mask_frames(holds, {0: []}, 0.0, skip_empty=False) == {0: [0, 1]}


def test_choose_frames_falls_back_to_least_covered():
    holds = [hold([0, 0, 10, 10])]
    people = {1: [[0, 0, 10, 10]], 2: [[0, 0, 5, 10]]}
    assert choose_mask_frames(holds, people, 0.0) == {2: [0]}


def test_mask_to_polygon_clips_leak_and_rejects_tiny():
    mask = np.zeros((100, 100), bool)
    mask[20:80, 20:80] = True  # leaks far past the box
    polygon, fraction = mask_to_polygon(mask, [30, 30, 60, 60], 0.15, 1.0)
    points = np.asarray(polygon)
    assert points.min() >= 30 and points.max() <= 60
    assert fraction > 0.9
    tiny = np.zeros((100, 100), bool)
    tiny[30:32, 30:32] = True
    assert mask_to_polygon(tiny, [30, 30, 60, 60], 0.15, 1.0)[0] is None


class FakeSegmenter:
    def __init__(self, config=None):
        self.calls = []

    def segment(self, image, boxes):
        self.calls.append(len(boxes))
        masks = []
        for x1, y1, x2, y2 in boxes:
            mask = np.zeros(image.shape[:2], bool)
            mask[int(y1) + 2:int(y2) - 2, int(x1) + 2:int(x2) - 2] = True
            masks.append(mask)
        return masks


def test_apply_masks_fills_polygon_and_keeps_box_on_failure():
    holds = [hold([10, 10, 30, 30]), hold([40, 40, 44, 44])]
    image = np.zeros((64, 64, 3), np.uint8)
    out, stats = apply_masks(holds, {3: image}, {3: [0, 1]}, FakeSegmenter(),
                             {"min_area_fraction": 0.15, "epsilon_px": 1.0})
    assert out[0]["mask_source"] == "sam" and len(out[0]["polygon_px"]) >= 3
    assert out[1]["mask_source"] is None and out[1]["polygon_px"] is None  # 4px box -> empty mask
    assert stats["n_sam_masks"] == 1 and stats["mask_frames"] == [3]
    assert holds[0]["polygon_px"] is None  # input not mutated


def test_pipeline_runs_segmenter_on_yolo_holds(sample, config):
    class Detector:
        def __init__(self, settings):
            pass

        def detect(self, image, people, frame_idx):
            return [{"frame_idx": frame_idx, "bbox_px": [10, 10, 40, 40], "polygon_px": None, "confidence": .8}]

    config["holds"].update(manual_path=None, sample_frames=3)
    config["holds"]["segmenter"]["enabled"] = True
    output = extract_video(sample[0], config, pose_factory=MissingPose, hold_factory=Detector,
                           segment_factory=FakeSegmenter)
    bundle = load_video_bundle(output.name, output.parent)
    assert bundle["holds"][0]["mask_source"] == "sam"
    assert bundle["holds"][0]["polygon_px"] is not None
    assert bundle["meta"]["hold_masks"]["n_sam_masks"] == 1
