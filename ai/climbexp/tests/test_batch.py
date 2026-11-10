"""Folder batch: per-video isolation, model reuse, report and optional CM step."""
import csv
import shutil

from climbexp.batch import find_videos, load_climbers, run_batch
from conftest import MissingPose


def test_batch_continues_after_failure_and_reuses_hold_model(sample, config, tmp_path):
    folder = tmp_path / "batch_videos"
    folder.mkdir()
    shutil.copy(sample[0], folder / "a.mp4")
    shutil.copy(sample[0], folder / "b.MOV")
    (folder / "broken.mp4").write_bytes(b"not a video")
    (folder / "notes.txt").write_text("skip me")
    (folder / ".hidden.mp4").write_bytes(b"")
    inits = []

    class Detector:
        def __init__(self, settings):
            inits.append(1)

        def detect(self, image, people, frame_idx):
            return [{"frame_idx": frame_idx, "bbox_px": [10, 10, 30, 30], "polygon_px": None, "confidence": .8}]

    config["holds"].update(manual_path=None, sample_frames=3)
    videos = find_videos(folder)
    assert [v.name for v in videos] == ["a.mp4", "b.MOV", "broken.mp4"]
    report = run_batch(videos, config, com=True, contacts=True, pose_factory=MissingPose, hold_factory=Detector, log=lambda *_: None)
    rows = list(csv.DictReader(report.open(encoding="utf-8-sig")))
    assert [r["status"] for r in rows] == ["ok", "ok", "error"]
    assert rows[0]["video_id"] != rows[1]["video_id"]  # file name is part of the id
    assert rows[0]["hold_count"] == "1" and rows[0]["com_status"] == "no_pose"  # synthetic video has nobody
    assert rows[2]["error"]
    assert len(inits) == 1  # stateless hold model loaded once for the whole batch
    assert (report.parent / report.name.replace("report_", "errors_").replace(".csv", ".log")).is_file()


def test_climber_specs_csv(tmp_path):
    path = tmp_path / "climbers.csv"
    path.write_text("video,sex,height_m\na.mp4,female,1.62\nb,,\n", encoding="utf-8")
    assert load_climbers(path) == {"a.mp4": {"sex": "female", "height_m": 1.62}, "b": {"sex": None, "height_m": None}}
