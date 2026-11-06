"""Validated bundle persistence and read-only experiment entry points."""
import json
from pathlib import Path
from typing import Any

import pandas as pd

from .config import ROOT
from .schema import validate_bundle, validate_meta, validate_holds, validate_skeleton, validate_limbs, validate_camera, validate_summary


def write_json(path: Path, value: Any) -> None:
    """Write UTF-8 JSON and reject nonstandard NaN/Infinity literals."""
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")


def save_video_bundle(directory: str | Path, bundle: dict[str, Any]) -> None:
    """Validate every contract immediately before saving the five intermediate files."""
    validate_bundle(bundle)
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    validate_meta(bundle["meta"])
    write_json(directory / "meta.json", bundle["meta"])
    validate_holds(bundle["holds"], bundle["meta"]["width"], bundle["meta"]["height"])
    write_json(directory / "holds.json", bundle["holds"])
    for name, validator in (("skeleton", validate_skeleton), ("limbs", validate_limbs), ("camera", validate_camera)):
        validator(bundle[name])
        bundle[name].to_parquet(directory / f"{name}.parquet", index=False, engine="pyarrow")


def load_video_bundle(video_id: str, output_dir: str | Path = ROOT / "data/processed") -> dict[str, Any]:
    """Load and validate saved results only; never open source video or run inference."""
    if Path(video_id).name != video_id or video_id in {".", ".."}:
        raise ValueError("video_id must be a directory name, not a path")
    directory = Path(output_dir) / video_id
    bundle = {}
    for name in ("meta", "holds"):
        bundle[name] = json.loads((directory / f"{name}.json").read_text(encoding="utf-8"))
    validate_meta(bundle["meta"])
    validate_holds(bundle["holds"], bundle["meta"]["width"], bundle["meta"]["height"])
    for name, validator in (("skeleton", validate_skeleton), ("limbs", validate_limbs), ("camera", validate_camera)):
        bundle[name] = pd.read_parquet(directory / f"{name}.parquet")
        validator(bundle[name])
    validate_bundle(bundle)
    if bundle["meta"]["video_id"] != video_id:
        raise ValueError("Bundle video_id does not match its directory")
    summary_path = directory / "qa/summary.json"
    if summary_path.is_file():
        validate_summary(json.loads(summary_path.read_text(encoding="utf-8")))
    return bundle
