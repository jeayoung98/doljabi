"""Run extraction (and optionally the CM experiment) over a folder of videos.

One failing video does not stop the batch: its traceback goes to the batch log and the
report row says why. Stateless models (YOLO holds, SAM) load once and are reused; the
pose tracker is rebuilt per video because it keeps tracking state.
"""
import csv
import json
import time
import traceback
from datetime import datetime
from pathlib import Path
from typing import Callable

from .holds import HoldDetector
from .io_video import video_id
from .pipeline import extract_video, reregister_video
from .pose import PoseExtractor
from .segment import HoldSegmenter

VIDEO_SUFFIXES = {".mp4", ".mov", ".m4v", ".avi", ".mkv"}
REPORT_FIELDS = ["video", "video_id", "status", "seconds", "error", "n_frames", "duration_s", "failed_frame_fraction",
                 "hold_count", "n_sam_masks", "camera_motion", "camera_shift_quantile_px", "camera_static", "camera_max_shift_px",
                 "com_status", "stature_px", "stature_spread_ratio", "perspective_ratio",
                 "com_reliability_median", "n_still_intervals",
                 "contact_geometry", "n_moves", "n_moves_under_150ms", "LH_unknown", "RH_unknown", "LF_unknown", "RF_unknown"]


def find_videos(folder: str | Path, recursive: bool = False) -> list[Path]:
    """Video files in a stable (sorted) order; hidden and partial files are skipped."""
    folder = Path(folder)
    if not folder.is_dir():
        raise FileNotFoundError(f"Video folder not found: {folder}")
    pattern = "**/*" if recursive else "*"
    return sorted(p for p in folder.glob(pattern)
                  if p.is_file() and p.suffix.lower() in VIDEO_SUFFIXES and not p.name.startswith("."))


def load_climbers(path: str | Path | None) -> dict[str, dict]:
    """Optional per-video body specs: CSV with columns video, sex, height_m (file name or stem)."""
    if path is None:
        return {}
    climbers = {}
    with Path(path).open(encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            height = (row.get("height_m") or "").strip()
            climbers[row["video"].strip()] = {"sex": (row.get("sex") or "").strip() or None,
                                              "height_m": float(height) if height else None}
    return climbers


def _cached(factory: Callable) -> Callable:
    instance = {}

    def get(settings):
        if "model" not in instance:
            instance["model"] = factory(settings)
        return instance["model"]
    return get


def run_batch(videos: list[Path], config: dict, force: bool = False, com: bool = False,
              com_video: bool = False, contacts: bool = False, contacts_video: bool = False, sex: str = "male", climbers: dict | None = None,
              report_dir: str | Path | None = None, pose_factory: Callable = PoseExtractor,
              hold_factory: Callable = HoldDetector, segment_factory: Callable = HoldSegmenter,
              log: Callable = print, reuse_pose: bool = False) -> Path:
    """Extract every video; write report CSV and a traceback log. Returns the report path.

    reuse_pose redoes registration, holds and QA from each existing bundle's saved landmarks
    (no MediaPipe); it always rewrites the bundle.
    """
    climbers = climbers or {}
    root = Path(config["paths"]["output_dir"])
    report_dir = Path(report_dir) if report_dir else root / "_batch"
    report_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    report_path, log_path = report_dir / f"report_{stamp}.csv", report_dir / f"errors_{stamp}.log"
    holds, segs = _cached(hold_factory), _cached(segment_factory)
    rows = []
    for index, video in enumerate(videos, 1):
        row = {"video": str(video), "status": "error"}
        started = time.perf_counter()
        log(f"[{index}/{len(videos)}] {video.name}")
        try:
            row["video_id"] = video_id(video)
            if reuse_pose:
                bundle = reregister_video(video, config, hold_factory=holds, segment_factory=segs)
            else:
                bundle = extract_video(video, config, force=force, pose_factory=pose_factory,
                                       hold_factory=holds, segment_factory=segs)
            row["status"] = "ok"
            row.update(_bundle_fields(bundle))
            if com:
                spec = climbers.get(video.name) or climbers.get(video.stem) or {}
                summary = _run_com(bundle, spec.get("sex") or sex, spec.get("height_m"), video if com_video else None)
                row.update(com_status=summary.get("status"),
                           stature_px=summary["scale"].get("stature_px"),
                           stature_spread_ratio=summary["scale"].get("spread_ratio"),
                           perspective_ratio=summary.get("perspective_ratio"),
                           com_reliability_median=summary.get("reliability_median"),
                           n_still_intervals=summary.get("n_still_intervals"))
            if contacts:
                from .contact_experiment import run_contact_experiment
                summary = run_contact_experiment(bundle, video_path=video if contacts_video else None)
                if summary.get("status") == "ok":
                    row.update(contact_geometry="+".join(summary["hold_geometry"]), n_moves=summary["n_moves"],
                               n_moves_under_150ms=summary["n_moves_under_150ms"],
                               **{f"{limb}_unknown": round(v["unknown"], 3) for limb, v in summary["per_limb"].items()})
        except Exception as error:  # keep going; details go to the log
            row["error"] = f"{type(error).__name__}: {error}"
            with log_path.open("a", encoding="utf-8") as handle:
                handle.write(f"=== {video}\n{traceback.format_exc()}\n")
            log(f"  failed: {row['error']}")
        row["seconds"] = round(time.perf_counter() - started, 1)
        rows.append(row)
        _write_report(report_path, rows)  # rewrite each time so a crash keeps finished rows
    ok = sum(r["status"] == "ok" for r in rows)
    log(f"Done: {ok}/{len(rows)} ok. Report: {report_path}" + (f", errors: {log_path}" if log_path.exists() else ""))
    return report_path


def _run_com(bundle: Path, sex: str, height_m: float | None, video: Path | None) -> dict:
    from .com_experiment import run_com_experiment
    return run_com_experiment(bundle, sex=sex, user_height_m=height_m, video_path=video)


def _bundle_fields(bundle: Path) -> dict:
    meta = json.loads((bundle / "meta.json").read_text(encoding="utf-8"))
    summary = json.loads((bundle / "qa" / "summary.json").read_text(encoding="utf-8"))
    masks = meta.get("hold_masks") or {}
    return {"n_frames": meta["n_frames"], "duration_s": round(meta["duration_ms"] / 1000, 2),
            "failed_frame_fraction": summary["failed_frame_fraction"], "hold_count": summary["hold_count"],
            "n_sam_masks": masks.get("n_sam_masks"), "camera_motion": meta["camera_motion"],
            "camera_shift_quantile_px": meta["camera_shift_quantile_px"], "camera_static": meta["camera_static"],
            "camera_max_shift_px": meta["camera_max_shift_px"]}


def _write_report(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=REPORT_FIELDS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
