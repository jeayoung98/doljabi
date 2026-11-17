"""Configuration loading with paths anchored to the config's project root."""
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[2]


def load_config(path: str | Path = ROOT / "configs/default.yaml") -> dict[str, Any]:
    """Load a complete YAML configuration and resolve filesystem paths."""
    path = Path(path).resolve()
    with path.open(encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    root = (path.parent / config["paths"]["project_root"]).resolve()
    config["paths"]["project_root"] = str(root)
    for section, key in (("paths", "output_dir"), ("pose", "model_path"),
                         ("holds", "manual_path"), ("holds", "weights"),
                         ("holds", "empty_wall_image")):
        value = config[section].get(key)
        if value is not None:
            config[section][key] = str((root / value).resolve())
    segmenter = config["holds"]["segmenter"]
    if segmenter.get("weights") is not None:
        segmenter["weights"] = str((root / segmenter["weights"]).resolve())
    if config["pose"]["variant"] not in {"heavy", "full", "lite"}:
        raise ValueError("pose.variant must be heavy, full or lite")
    if config["pose"]["model_path"] is None:
        config["pose"]["model_path"] = str(root / "models" / f"pose_landmarker_{config['pose']['variant']}.task")
    validate_config(config)
    return config


def validate_config(config: dict[str, Any]) -> None:
    """Reject invalid runtime settings before opening expensive models."""
    for section, key in (("video", "stride"), ("pose", "num_poses"),
                         ("holds", "sample_frames"), ("camera", "register_max_side"),
                         ("camera", "orb_features"), ("holds", "image_size")):
        value = config[section][key]
        if type(value) is not int or value < 1:
            raise ValueError(f"{section}.{key} must be a positive integer")
    for section, keys in {
        "pose": ["detection_confidence", "presence_confidence", "tracking_confidence", "bbox_visibility", "track_min_iou"],
        "holds": ["confidence", "nms_iou", "merge_iou", "person_overlap_fraction", "min_support"],
        "camera": ["match_ratio", "min_valid_fraction", "shift_quantile", "max_register_shift_fraction"],
        "qa": ["visibility_threshold"],
    }.items():
        for key in keys:
            if not 0 <= config[section][key] <= 1:
                raise ValueError(f"{section}.{key} must be in [0, 1]")
    if config["pose"]["device"] not in {"cpu", "gpu"}:
        raise ValueError("pose.device must be cpu or gpu")
    segmenter = config["holds"]["segmenter"]
    if type(segmenter["enabled"]) is not bool or type(segmenter["half"]) is not bool:
        raise ValueError("holds.segmenter.enabled and half must be boolean")
    if segmenter["enabled"] and not segmenter["weights"]:
        raise ValueError("holds.segmenter.weights is required when the segmenter is enabled")
    if type(segmenter["chunk_size"]) is not int or segmenter["chunk_size"] < 1:
        raise ValueError("holds.segmenter.chunk_size must be a positive integer")
    for key in ("max_occlusion", "min_area_fraction"):
        if not 0 <= segmenter[key] <= 1:
            raise ValueError(f"holds.segmenter.{key} must be in [0, 1]")
    if segmenter["epsilon_px"] < 0:
        raise ValueError("holds.segmenter.epsilon_px must be nonnegative")
    if type(config["holds"]["half"]) is not bool:
        raise ValueError("holds.half must be boolean")
    if config["camera"]["min_matches"] < 4 or config["camera"]["min_inliers"] < 4:
        raise ValueError("Homography requires at least four matches and inliers")
    if config["camera"]["max_shift_px"] < 0 or config["camera"]["ransac_threshold_px"] <= 0:
        raise ValueError("Invalid camera thresholds")
    if config["pose"]["bbox_padding_px"] < 0 or config["pose"]["track_max_gap_frames"] < 0:
        raise ValueError("Pose padding and track gap must be nonnegative")
    for key in ("line_width", "point_radius", "preview_frames"):
        if type(config["qa"][key]) is not int or config["qa"][key] < 1:
            raise ValueError(f"qa.{key} must be a positive integer")
    for section, key in (("pose", "max_input_side"), ("qa", "max_side")):
        value = config[section].get(key)
        if value is not None and (type(value) is not int or value < 64):
            raise ValueError(f"{section}.{key} must be null or an integer >= 64")
    if not all(0 <= q <= 1 for q in config["qa"]["jitter_quantiles"]):
        raise ValueError("qa.jitter_quantiles must be in [0, 1]")
