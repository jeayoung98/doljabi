"""Orchestration: video → validated intermediate files and QA artifacts."""
from datetime import datetime, timezone
from importlib.metadata import version
import json
from pathlib import Path
import shutil
import uuid
from typing import Callable

import cv2
import numpy as np
import pandas as pd

from .camera import Registrar, applied_homographies, camera_motion, homography_lookup, register_skeleton
from .config import load_config, validate_config
from .geometry import warp_box, warp_points
from .holds import HoldDetector, import_manual, merge_detections, sample_frame_indices
from .io_data import load_video_bundle, save_video_bundle
from .io_video import inspect_video, iter_frames, video_id
from .pose import PoseExtractor, SavedPose, derive_limbs
from .segment import HoldSegmenter, apply_masks, choose_mask_frames
from .schema import CAMERA_COLUMNS, COORDINATES, SCHEMA_VERSION, SKELETON_COLUMNS
from .viz import write_qa


def extract_video(video: str | Path, config: dict | None = None, force: bool = False,
                  pose_factory: Callable = PoseExtractor, hold_factory: Callable = HoldDetector,
                  segment_factory: Callable = HoldSegmenter) -> Path:
    """Extract once; preserve completed outputs on failure and skip valid cached bundles."""
    config = load_config() if config is None else config
    validate_config(config)
    identifier = video_id(video)
    root = Path(config["paths"]["output_dir"])
    target = root / identifier
    if target.exists() and not force:
        load_video_bundle(identifier, root)
        for artifact in ("overlay.mp4", "hold_map.png", "summary.json"):
            if not (target / "qa" / artifact).is_file():
                raise ValueError("Cached bundle has incomplete QA; use --force")
        return target
    manual = config["holds"]["manual_path"]
    if not manual and not config["holds"]["weights"]:
        raise ValueError("Set holds.manual_path or holds.weights (manual annotation takes priority)")
    meta, timestamps = inspect_video(video)
    holds = import_manual(manual, meta["width"], meta["height"]) if manual else None
    detector = None if manual else hold_factory(config["holds"])
    samples = sample_frame_indices(timestamps, config["holds"]["sample_frames"])
    empty_wall = config["holds"]["empty_wall_image"] if not manual else None
    detections = []
    wall_image = None
    people_by_frame: dict[int, list[list[float]]] = {}
    if empty_wall:
        wall_image = cv2.imdecode(np.fromfile(empty_wall, dtype=np.uint8), cv2.IMREAD_COLOR)
        if wall_image is None or wall_image.shape[:2] != (meta["height"], meta["width"]):
            raise ValueError("empty_wall_image must match rotated video width and height")
        detections = detector.detect(wall_image, [], 0)
    cv2.setRNGSeed(config["runtime"]["seed"])
    registrar = Registrar(config["camera"])
    rows, camera_rows = [], []
    pose = pose_factory(config["pose"])
    try:
        for frame in iter_frames(video):
            keep = frame.frame_idx % config["video"]["stride"] == 0
            hold_sample = detector is not None and not empty_wall and frame.frame_idx in samples
            if not (keep or hold_sample):
                continue
            frame_rows, people = pose.process(frame.image, frame.frame_idx, frame.timestamp_ms)
            if keep:
                rows.extend(frame_rows)
            camera_rows.append(registrar.measure(frame.image, people, frame.frame_idx))
            if hold_sample:
                detections.extend(detector.detect(frame.image, people, frame.frame_idx))
                people_by_frame[frame.frame_idx] = people
    finally:
        pose.close()
    skeleton = pd.DataFrame(rows, columns=SKELETON_COLUMNS)
    width, height = meta["width"], meta["height"]
    measured = pd.DataFrame(camera_rows, columns=CAMERA_COLUMNS)
    motion, shift_quantile, maximum, warnings = camera_motion(measured, width, height, config["camera"])
    camera = applied_homographies(measured, motion)
    to_reference = None
    if motion == "registered":
        # Everything measured in a frame's own pixels moves into frame 0's pixels before it is combined.
        to_reference = homography_lookup(camera)
        skeleton = register_skeleton(skeleton, camera, width, height)
        detections = [d for d in (_registered(d, to_reference(d["frame_idx"]), width, height) for d in detections) if d]
        people_by_frame = {f: [b for b in (warp_box(box, to_reference(f), width, height) for box in people) if b]
                           for f, people in people_by_frame.items()}
    if holds is None:
        holds = merge_detections(detections, 1 if empty_wall else len(samples), config["holds"])
    segmenter_config = config["holds"]["segmenter"]
    mask_stats = None
    if not manual and segmenter_config["enabled"] and holds:
        # Outline holds in frames where the climber does not cover them (one extra decode pass).
        if empty_wall:
            plan = choose_mask_frames(holds, {0: []}, segmenter_config["max_occlusion"], skip_empty=False)
            images = {0: wall_image}
        else:
            plan = choose_mask_frames(holds, people_by_frame, segmenter_config["max_occlusion"])
            images = {}
            for frame in iter_frames(video):
                if frame.frame_idx in plan:
                    images[frame.frame_idx] = frame.image
                    if len(images) == len(plan):
                        break
        holds, mask_stats = apply_masks(holds, images, plan, segment_factory(segmenter_config), segmenter_config, to_reference)
        mask_stats["weights"] = segmenter_config["weights"]
    adjustments = getattr(pose, "timestamp_adjustments", 0)
    if adjustments:
        warnings.append(f"Adjusted {adjustments} MediaPipe integer timestamps; saved decoder timestamps remain unchanged.")
    warnings.append("Person masking uses detected pose boxes; missed people can affect camera/hold measurements.")
    if mask_stats and mask_stats["n_sam_masks"] < mask_stats["n_holds"]:
        warnings.append(f"{mask_stats['n_holds'] - mask_stats['n_sam_masks']} holds kept the detector box (no usable SAM mask).")
    meta.update(schema_version=SCHEMA_VERSION, camera_motion=motion, camera_static={"static": True, "unknown": None}.get(motion, False),
                camera_max_shift_px=maximum, camera_shift_quantile_px=shift_quantile,
                pose_model=config["pose"]["model_path"], hold_source="manual" if manual else "yolo",
                hold_weights=None if manual else config["holds"]["weights"], config=config,
                package_versions={name: version(name) for name in ("mediapipe", "ultralytics", "opencv-python", "numpy", "pandas", "pyarrow", "PyYAML", "matplotlib", "av")},
                created_at=datetime.now(timezone.utc).isoformat(), coordinates=COORDINATES,
                n_processed_frames=int(skeleton.frame_idx.nunique()), warnings=warnings,
                pose_timestamp_adjustments=adjustments, track_reacquisitions=getattr(pose, "track_reacquisitions", 0),
                hold_sample_frames=[] if manual or empty_wall else sorted(samples),
                empty_wall_image=empty_wall, hold_masks=mask_stats)
    bundle = {"meta": meta, "holds": holds, "skeleton": skeleton, "limbs": derive_limbs(skeleton), "camera": camera}
    root.mkdir(parents=True, exist_ok=True)
    stage = _fresh_dir(root, f".{identifier}-")
    try:
        save_video_bundle(stage, bundle)
        write_qa(stage / "qa", bundle, config["qa"])
        # Commit only after all artifacts exist. Preserve previous completed output on error.
        if target.exists():
            backup = _fresh_dir(root, f".{identifier}-backup-")
            backup.rmdir()
            target.rename(backup)
            try:
                stage.rename(target)
            except BaseException:
                backup.rename(target)
                raise
            shutil.rmtree(backup)
        else:
            stage.rename(target)
    finally:
        if stage.exists():
            shutil.rmtree(stage)
    return target


def reregister_video(video: str | Path, config: dict | None = None, hold_factory: Callable = HoldDetector,
                     segment_factory: Callable = HoldSegmenter) -> Path:
    """Redo camera registration, holds and QA for an extracted video without running MediaPipe again.

    The bundle's saved landmarks are replayed under the pose and stride settings they were made
    with. Works on bundles of the previous schema version too.
    """
    config = load_config() if config is None else config
    source = Path(config["paths"]["output_dir"]) / video_id(video)
    made_with = json.loads((source / "meta.json").read_text(encoding="utf-8"))["config"]
    config = {**config, "video": made_with["video"], "pose": made_with["pose"]}
    return extract_video(video, config, force=True, pose_factory=lambda settings: SavedPose(source, settings),
                         hold_factory=hold_factory, segment_factory=segment_factory)


def _registered(detection: dict, matrix: np.ndarray, width: int, height: int) -> dict | None:
    """A frame's detection moved into reference px; None when it leaves the reference image."""
    box = warp_box(detection["bbox_px"], matrix, width, height)
    if box is None:
        return None
    polygon = detection["polygon_px"]
    if polygon:
        polygon = np.clip(warp_points(polygon, matrix), box[:2], box[2:]).tolist()
    return {**detection, "bbox_px": box, "polygon_px": polygon}


def _fresh_dir(root: Path, prefix: str) -> Path:
    """Create a unique directory with the parent's normal permissions.

    tempfile.mkdtemp uses mode 0o700, which recent Windows Pythons turn into an
    owner-only ACL; the renamed bundle then kept it and other tools could not read it.
    """
    for _ in range(100):
        path = root / f"{prefix}{uuid.uuid4().hex[:8]}"
        try:
            path.mkdir()
            return path
        except FileExistsError:
            continue
    raise FileExistsError(f"Could not create a unique directory under {root}")
