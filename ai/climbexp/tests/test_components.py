"""Behavioral tests of geometry, masking, validation and inference adapters."""
import json
from types import SimpleNamespace

import cv2
import numpy as np
import pandas as pd
import pytest

from climbexp.camera import Registrar, applied_homographies, camera_motion
from climbexp.config import load_config
from climbexp.geometry import warp_points
from climbexp.holds import import_manual, merge_detections, sample_frame_indices, HoldDetector
from climbexp.pose import PoseExtractor, derive_limbs, missing_pose_rows, smooth_limbs
from climbexp.schema import HOMOGRAPHY_COLUMNS, SKELETON_COLUMNS, validate_skeleton


def test_missing_rows_and_reject_duplicate():
    table = pd.DataFrame(missing_pose_rows(0, 0), columns=SKELETON_COLUMNS)
    validate_skeleton(table)
    table.loc[1, "landmark_id"] = 0
    with pytest.raises(ValueError, match="duplicate"):
        validate_skeleton(table)


def test_weighted_limbs_and_no_raw_mutation():
    table = pd.DataFrame(missing_pose_rows(0, 0), columns=SKELETON_COLUMNS)
    table.loc[:, SKELETON_COLUMNS[4:14]] = 0.5
    table["detected"] = True
    table.loc[table.landmark_id == 15, ["x_px", "visibility"]] = [10, 1]
    table.loc[table.landmark_id.isin([17, 19]), ["x_px", "visibility"]] = [20, 0.5]
    limbs = derive_limbs(table)
    assert limbs.query("limb == 'LH'").x_px.iloc[0] == 15
    original = limbs.copy(deep=True)
    smoothed = smooth_limbs(limbs, 3)
    pd.testing.assert_frame_equal(limbs, original)
    assert "x_px_smooth" in smoothed


def test_merge_support_unique_votes_and_polygon():
    config = load_config()["holds"]
    detections = [{"frame_idx": frame, "bbox_px": [10, 10, 30, 30], "confidence": confidence,
                   "polygon_px": [[10, 10], [30, 10], [20, 30]]} for frame, confidence in [(0, .8), (0, .7), (1, .6)]]
    holds = merge_detections(detections, 4, config)
    assert len(holds) == 1
    assert holds[0]["support"] == .5
    assert holds[0]["confidence"] == pytest.approx(.7)
    assert holds[0]["polygon_px"] is not None


def test_labelme_and_dimensions(tmp_path):
    path = tmp_path / "manual.json"
    path.write_text(json.dumps({"imageWidth": 100, "imageHeight": 200, "shapes": [
        {"shape_type": "polygon", "points": [[10, 20], [30, 20], [20, 40]]}]}))
    holds = import_manual(path, 100, 200)
    assert holds[0]["center_px"] == [20, 30]
    with pytest.raises(ValueError, match="dimensions"):
        import_manual(path, 200, 100)


def test_time_uniform_sampling():
    assert sample_frame_indices([0, 10, 20, 30, 1000], 3) == {0, 3, 4}


def test_registrar_unknown_and_translation_into_reference():
    config = load_config()["camera"]
    blank = np.zeros((240, 320, 3), np.uint8)
    registrar = Registrar(config)
    unknown = pd.DataFrame([registrar.measure(blank, [], i) for i in [0, 1]])
    assert camera_motion(unknown, 320, 240, config)[0] == "unknown"
    texture = np.random.default_rng(0).integers(0, 255, (480, 640, 3), dtype=np.uint8)
    shifted = cv2.warpAffine(texture, np.float32([[1, 0, 15], [0, 1, 0]]), (640, 480))
    registrar = Registrar(config)
    camera = pd.DataFrame([registrar.measure(texture, [[200, 100, 300, 200]], 0),
                           registrar.measure(shifted, [[215, 100, 315, 200]], 1)])
    assert camera.shift_px.iloc[1] == pytest.approx(15, abs=3)
    matrix = camera[HOMOGRAPHY_COLUMNS].iloc[1].to_numpy(float).reshape(3, 3)
    assert warp_points([[415, 300]], matrix) == pytest.approx(np.array([[400, 300]]), abs=1)  # frame px -> frame-0 px


def test_camera_motion_uses_a_quantile_and_image_size():
    config = load_config()["camera"]
    def table(shifts):
        return pd.DataFrame({"frame_idx": range(len(shifts) + 1), "shift_px": [0.0, *shifts], "n_inliers": 50})
    assert camera_motion(table([1.0] * 19 + [80.0]), 1080, 1920, config)[0] == "static"  # one jolted frame
    assert camera_motion(table([30.0] * 20), 1080, 1920, config)[0] == "registered"      # within 5% of 1920
    assert camera_motion(table([300.0] * 20), 1080, 1920, config)[0] == "excluded"
    assert camera_motion(table([np.nan] * 20), 1080, 1920, config)[0] == "unknown"


def test_applied_homographies_fill_gaps_only_when_registered():
    identity = dict(zip(HOMOGRAPHY_COLUMNS, np.eye(3).ravel()))
    camera = pd.DataFrame([{"frame_idx": 0, **identity}, {"frame_idx": 1, **identity, "h2": 10.0},
                           {"frame_idx": 2, **dict.fromkeys(HOMOGRAPHY_COLUMNS, np.nan)}])
    assert applied_homographies(camera, "registered").h2.tolist() == [0, 10, 10]
    assert applied_homographies(camera, "excluded").h2.tolist() == [0, 0, 0]


def test_track_iou_and_gap():
    pose = PoseExtractor.__new__(PoseExtractor)
    pose.config = load_config()["pose"]
    pose.previous_box, pose.last_seen_frame, pose.track_reacquisitions = None, None, 0
    assert pose.select_track([[0, 0, 10, 10], [50, 50, 80, 80]], 0) == 1
    assert pose.select_track([[51, 50, 81, 80], [0, 0, 40, 40]], 1) == 0
    assert pose.select_track([[0, 0, 10, 10]], 2) is None
    assert pose.select_track([[0, 0, 10, 10]], 40) == 0
    assert pose.track_reacquisitions == 1


def test_person_occlusion_filter():
    class Tensor:
        def __init__(self, value):
            self.value = np.asarray(value)
        def cpu(self):
            return self
        def numpy(self):
            return self.value
    result = SimpleNamespace(boxes=SimpleNamespace(xyxy=Tensor([[10, 10, 30, 30], [80, 80, 90, 90]]),
                                                   conf=Tensor([.9, .8])), masks=None)
    detector = HoldDetector.__new__(HoldDetector)
    detector.config = load_config()["holds"]
    detector.model = SimpleNamespace(predict=lambda *args, **kwargs: [result])
    detections = detector.detect(np.zeros((100, 100, 3), np.uint8), [[0, 0, 40, 40]], 0)
    assert len(detections) == 1
    assert detections[0]["bbox_px"] == [80, 80, 90, 90]


def test_pose_adapter_preserves_raw_time_and_world_coordinates():
    pose = PoseExtractor.__new__(PoseExtractor)
    pose.config = load_config()["pose"]
    pose.previous_box, pose.last_seen_frame, pose.track_reacquisitions = None, None, 0
    pose.origin, pose.last_timestamp, pose.timestamp_adjustments = None, -1, 0
    pose.mp = SimpleNamespace(Image=lambda **kwargs: kwargs, ImageFormat=SimpleNamespace(SRGB="rgb"))
    point = SimpleNamespace(x=.4, y=.6, z=-.1, visibility=.8, presence=.9)
    world = SimpleNamespace(x=.1, y=.2, z=.3)
    result = SimpleNamespace(pose_landmarks=[[point] * 33], pose_world_landmarks=[[world] * 33])
    task_times = []
    def detect(image, timestamp):
        task_times.append(timestamp)
        return result
    pose.runner = SimpleNamespace(detect_for_video=detect)
    rows, boxes = pose.process(np.zeros((100, 200, 3), np.uint8), 0, 1500.1)
    next_rows, _ = pose.process(np.zeros((100, 200, 3), np.uint8), 1, 1500.2)
    assert task_times == [0, 1]
    assert pose.timestamp_adjustments == 1
    assert next_rows[0]["timestamp_ms"] == 1500.2
    assert rows[0]["x_px"] == 80 and rows[0]["y_px"] == 60
    assert rows[0]["wx"] == .1 and rows[0]["wz"] == .3
    assert len(rows) == 33 and len(boxes) == 1
    validate_skeleton(pd.DataFrame(rows + next_rows, columns=SKELETON_COLUMNS))


def test_pose_input_is_downscaled_but_pixels_stay_original():
    pose = PoseExtractor.__new__(PoseExtractor)
    pose.config = {**load_config()["pose"], "max_input_side": 64}
    pose.previous_box, pose.last_seen_frame, pose.track_reacquisitions = None, None, 0
    pose.origin, pose.last_timestamp, pose.timestamp_adjustments = None, -1, 0
    pose.mp = SimpleNamespace(Image=lambda **kwargs: kwargs, ImageFormat=SimpleNamespace(SRGB="rgb"))
    point = SimpleNamespace(x=.5, y=.25, z=0, visibility=.9, presence=.9)
    result = SimpleNamespace(pose_landmarks=[[point] * 33], pose_world_landmarks=[[SimpleNamespace(x=0, y=0, z=0)] * 33])
    shapes = []
    def detect(image, timestamp):
        shapes.append(image["data"].shape)
        return result
    pose.runner = SimpleNamespace(detect_for_video=detect)
    rows, _ = pose.process(np.zeros((400, 200, 3), np.uint8), 0, 0.0)
    assert shapes == [(64, 32, 3)]
    assert rows[0]["x_px"] == 100 and rows[0]["y_px"] == 100


def test_qa_overlay_size_is_capped_and_even():
    from climbexp.viz import qa_size
    cfg = {"max_side": 1280, "pixel_format": "yuv420p"}
    assert qa_size(2160, 3840, cfg) == (720, 1280)
    assert qa_size(1079, 1919, {"max_side": None, "pixel_format": "yuv420p"}) == (1078, 1918)
    assert qa_size(240, 320, cfg) == (240, 320)


def test_qa_overlay_draws_hidden_limbs_hollow():
    from climbexp.viz import draw_overlay
    cfg = load_config()["qa"]
    limbs = pd.DataFrame({"limb": ["LH", "RH"], "x_px": [50.0, 150.0], "y_px": [50.0, 50.0], "visibility": [0.9, 0.1]})
    image = draw_overlay(np.zeros((100, 200, 3), np.uint8), [], None, limbs, cfg)
    assert image[50, 47].any()      # seen: filled disc
    assert not image[50, 147].any()  # hidden: ring only, centre left empty
    assert image[50, 144].any()


def test_qa_overlay_draws_hidden_joints_hollow_with_dim_bones():
    from climbexp.viz import draw_overlay
    cfg = load_config()["qa"]
    # Landmarks 11 (shoulder, seen) and 13 (elbow, hidden) share a bone.
    skeleton = pd.DataFrame({"landmark_id": [11, 13], "x_px": [50.0, 150.0], "y_px": [50.0, 50.0],
                             "visibility": [0.9, 0.1], "detected": [True, True]})
    image = draw_overlay(np.zeros((100, 200, 3), np.uint8), [], skeleton, None, cfg)
    assert image[49, 50].any()           # seen joint: filled
    assert not image[49, 150].any()      # hidden joint: hollow (the bone runs along row 50 only)
    assert image[46, 150].any()
    assert tuple(image[50, 100]) == tuple(c // 2 for c in cfg["skeleton_bgr"])  # dimmed bone
