"""Cross-file smoke, rotation, VFR, cache and real-model integration coverage."""
import json
from pathlib import Path

import av
import numpy as np
import pytest

from climbexp.config import load_config
from climbexp.io_data import load_video_bundle
from climbexp.io_video import inspect_video, iter_frames
from climbexp.pipeline import extract_video, reregister_video
from climbexp.pose import missing_pose_rows
from climbexp.sample import create_sample
from conftest import MissingPose


def test_manual_smoke_and_cache(sample, config):
    output = extract_video(sample[0], config, pose_factory=MissingPose)
    bundle = load_video_bundle(output.name, output.parent)
    assert bundle["meta"]["n_frames"] == 8
    assert len(bundle["skeleton"]) == 8 * 33
    assert len(bundle["limbs"]) == 8 * 4
    assert not bundle["skeleton"].detected.any()
    assert bundle["holds"][0]["source"] == "manual"
    assert bundle["meta"]["hold_weights"] is None
    assert bundle["meta"]["camera_static"] is True and bundle["meta"]["camera_motion"] == "static"
    assert json.loads((output / "qa/summary.json").read_text())["failed_frame_fraction"] == 1
    for name in ("overlay.mp4", "hold_map.png", "summary.json"):
        assert (output / "qa" / name).stat().st_size > 0
    with av.open(str(output / "qa/overlay.mp4")) as container:
        frames = list(container.decode(video=0))
        assert len(frames) == 8
        output_times = [float(frame.pts * frame.time_base * 1000) for frame in frames]
    assert np.allclose(output_times, [0, 40, 90, 130, 200, 240, 310, 350], atol=0.01)
    assert extract_video(sample[0], config, pose_factory=lambda _: pytest.fail("Cache ran inference")) == output


def test_vfr_rotation_and_stride(tmp_path, config):
    video, manual = create_sample(tmp_path / "rotated", rotated=True)
    meta, timestamps = inspect_video(video)
    assert (meta["width"], meta["height"], meta["rotation_applied"]) == (240, 320, 90)
    assert np.allclose(timestamps, [0, 40, 90, 130, 200, 240, 310, 350])
    image = next(iter_frames(video)).image
    assert image[20, 220, 2] > 200  # Red top-left marker moves to top-right.
    config["holds"]["manual_path"] = str(manual)
    config["video"]["stride"] = 3
    output = extract_video(video, config, pose_factory=MissingPose)
    bundle = load_video_bundle(output.name, output.parent)
    assert bundle["skeleton"].frame_idx.unique().tolist() == [0, 3, 6]
    assert bundle["meta"]["n_processed_frames"] == 3
    with av.open(str(output / "qa/overlay.mp4")) as container:
        frames = list(container.decode(video=0))
        assert len(frames) == 8
        assert (frames[0].width, frames[0].height) == (240, 320)
        assert frames[0].to_ndarray(format="bgr24")[20, 220, 2] > 200


def test_failed_force_preserves_previous(sample, config, monkeypatch):
    output = extract_video(sample[0], config, pose_factory=MissingPose)
    before = (output / "meta.json").read_bytes()
    def fail(*args):
        raise RuntimeError("encoder failure")
    monkeypatch.setattr("climbexp.pipeline.write_qa", fail)
    with pytest.raises(RuntimeError, match="encoder"):
        extract_video(sample[0], config, force=True, pose_factory=MissingPose)
    assert (output / "meta.json").read_bytes() == before


def test_corrupted_bundle_rejected(sample, config):
    output = extract_video(sample[0], config, pose_factory=MissingPose)
    file = output / "holds.json"
    holds = json.loads(file.read_text())
    holds[0]["type"] = "invalid"
    file.write_text(json.dumps(holds))
    with pytest.raises(ValueError, match="hold type"):
        load_video_bundle(output.name, output.parent)


def test_missing_hold_input_fails(sample, config):
    config["holds"].update(manual_path=None, weights=None)
    with pytest.raises(ValueError, match="manual_path"):
        extract_video(sample[0], config, pose_factory=MissingPose)


def test_yolo_path_samples_and_empty_wall(sample, config, tmp_path):
    import cv2
    calls = []
    class Detector:
        def __init__(self, settings):
            pass
        def detect(self, image, people, frame_idx):
            calls.append(frame_idx)
            return [{"frame_idx": frame_idx, "bbox_px": [10, 10, 30, 30], "polygon_px": None, "confidence": .8}]
    config["holds"].update(manual_path=None, sample_frames=3)
    output = extract_video(sample[0], config, pose_factory=MissingPose, hold_factory=Detector)
    bundle = load_video_bundle(output.name, output.parent)
    assert len(calls) == 3
    assert bundle["holds"][0]["support"] == 1
    assert bundle["meta"]["hold_source"] == "yolo"
    wall = tmp_path / "wall.png"
    ok, encoded = cv2.imencode(".png", next(iter_frames(sample[0])).image)
    assert ok
    encoded.tofile(str(wall))
    config["holds"]["empty_wall_image"] = str(wall)
    calls.clear()
    output = extract_video(sample[0], config, force=True, pose_factory=MissingPose, hold_factory=Detector)
    assert calls == [0]
    assert load_video_bundle(output.name, output.parent)["holds"][0]["support"] == 1


PAN_PX = 2  # camera pans right 2 px per frame, so the wall moves left in the image


def _panning_video(path: Path) -> Path:
    """Eight frames cropped from one wall of random rectangles, sliding PAN_PX per frame."""
    from fractions import Fraction
    import cv2
    rng = np.random.default_rng(1)
    wall = np.full((240, 400, 3), 200, np.uint8)
    for _ in range(150):
        x, y = rng.integers(0, 390), rng.integers(0, 230)
        cv2.rectangle(wall, (int(x), int(y)), (int(x + rng.integers(4, 25)), int(y + rng.integers(4, 25))),
                      tuple(int(c) for c in rng.integers(0, 255, 3)), -1)
    path.parent.mkdir(parents=True, exist_ok=True)
    with av.open(str(path), "w") as output:
        stream = output.add_stream("libx264", rate=25, options={"crf": "12"})
        stream.width, stream.height, stream.pix_fmt = 320, 240, "yuv420p"
        stream.time_base = stream.codec_context.time_base = Fraction(1, 1000)
        for i in range(8):
            frame = av.VideoFrame.from_ndarray(np.ascontiguousarray(wall[:, PAN_PX * i:PAN_PX * i + 320]), format="bgr24")
            frame.pts, frame.time_base = 40 * i, Fraction(1, 1000)
            for packet in stream.encode(frame):
                output.mux(packet)
        for packet in stream.encode():
            output.mux(packet)
    return path


class WallPointPose:
    """Every landmark on one fixed wall point, reported in each frame's own (panned) pixels."""
    def __init__(self, config):
        pass

    def process(self, image, frame_idx, timestamp_ms):
        rows = missing_pose_rows(frame_idx, timestamp_ms)
        x, y = 150 - PAN_PX * frame_idx, 120
        for row in rows:
            row.update(x_px=x, y_px=y, x_norm=x / 320, y_norm=y / 240, z=0.0, visibility=.9, presence=.9,
                       wx=0.0, wy=0.0, wz=0.0, detected=True)
        return rows, [[x - 10, y - 10, x + 10, y + 10]]

    def close(self):
        pass


class WallHoldDetector:
    """One hold fixed on the wall at x 200-230, reported where it appears in each frame."""
    def __init__(self, settings):
        pass

    def detect(self, image, people, frame_idx):
        x = 200 - PAN_PX * frame_idx
        return [{"frame_idx": frame_idx, "bbox_px": [x, 100, x + 30, 130], "polygon_px": None, "confidence": .8}]


def test_panning_camera_is_registered_into_frame_zero(tmp_path, config):
    video = _panning_video(tmp_path / "videos" / "pan.mp4")
    config["holds"].update(manual_path=None, sample_frames=8)
    output = extract_video(video, config, pose_factory=WallPointPose, hold_factory=WallHoldDetector)
    bundle = load_video_bundle(output.name, output.parent)
    assert bundle["meta"]["camera_motion"] == "registered"
    # Unregistered, the 14 px drift splits the hold into several low-support holds.
    assert len(bundle["holds"]) == 1 and bundle["holds"][0]["support"] == 1
    assert bundle["holds"][0]["bbox_px"] == pytest.approx([200, 100, 230, 130], abs=1.5)
    assert np.allclose(bundle["skeleton"].x_px, 150, atol=1.5)  # the wall point stays put in reference px
    assert (bundle["skeleton"].x_norm * 320).round().nunique() == 8  # raw model output is kept per frame
    # Replaying the saved landmarks reproduces the bundle without pose inference. Raw output is
    # identical; registration differs slightly because the person mask is now the landmark box.
    replayed = load_video_bundle(reregister_video(video, config, hold_factory=WallHoldDetector).name, output.parent)
    assert replayed["skeleton"].x_norm.equals(bundle["skeleton"].x_norm)
    assert np.allclose(replayed["skeleton"].x_px, bundle["skeleton"].x_px, atol=0.5)
    assert replayed["holds"][0]["bbox_px"] == pytest.approx(bundle["holds"][0]["bbox_px"], abs=0.5)


@pytest.mark.integration
def test_real_mediapipe_cpu_smoke(sample, config):
    if not Path(load_config()["pose"]["model_path"]).exists():
        pytest.skip("Run scripts/download_models.py for real-model integration")
    output = extract_video(sample[0], config)
    bundle = load_video_bundle(output.name, output.parent)
    assert bundle["meta"]["n_processed_frames"] == 8
    assert len(bundle["skeleton"]) == 264
