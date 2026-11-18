"""Decode native presentation timestamps and rotate into displayed pixel space."""
from collections.abc import Iterator
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
import re

import av
import cv2
import numpy as np


@dataclass(frozen=True)
class VideoFrame:
    """A displayed BGR frame with original decoder time in milliseconds."""
    frame_idx: int
    timestamp_ms: float
    image: np.ndarray
    rotation_applied: int
    duration_ms: float


def video_id(path: str | Path) -> str:
    """Return a filename stem plus the first eight SHA-256 hex digits."""
    path = Path(path)
    digest = sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    stem = re.sub(r"[^\w.-]", "_", path.stem)
    return f"{stem}_{digest.hexdigest()[:8]}"


def display_rotation(frame: av.VideoFrame, metadata: dict[str, str]) -> int:
    """Return clockwise display rotation; FFmpeg display matrices use CCW angles."""
    matrix = next((s for s in frame.side_data if s.type.name == "DISPLAYMATRIX"), None)
    if matrix is not None:
        values = np.frombuffer(bytes(matrix), dtype=np.int32).reshape(3, 3)
        # Equivalent to av_display_rotation_get for orthogonal rotation matrices.
        angle = -np.degrees(np.arctan2(values[0, 1], values[0, 0]))
        clockwise = -float(angle)
    else:
        clockwise = float(metadata.get("rotate", 0))
    nearest = round(clockwise / 90) * 90
    if not np.isclose(clockwise, nearest, atol=0.1):
        raise ValueError(f"Unsupported non-right-angle display rotation: {clockwise}")
    return nearest % 360


def rotate_image(image: np.ndarray, clockwise: int) -> np.ndarray:
    """Rotate BGR pixels clockwise without resizing or interpolation."""
    if clockwise not in {0, 90, 180, 270}:
        raise ValueError("Rotation must be a multiple of 90 degrees")
    return np.ascontiguousarray(np.rot90(image, k=-(clockwise // 90)))


def _decode(path: str | Path):
    """Yield (index, timestamp_ms, rotation, duration_ms, frame) with validated PTS.

    Single-threaded decoding. Frame threading ("AUTO") and even slice threading deadlocked
    (0 CPU, stuck inside the decoder) on HEVC phone video, e.g. iPhone 4K 10-bit at ~300 frames,
    hanging the batch for hours (2026-10-22). Pose inference (~4 frames/s) stays the bottleneck:
    one thread still decodes 4K 10-bit HEVC at ~13 frames/s.
    """
    with av.open(str(path)) as container:
        if not container.streams.video:
            raise ValueError("Input contains no video stream")
        stream = container.streams.video[0]
        stream.thread_type = "NONE"
        stream.codec_context.thread_count = 1
        previous = -float("inf")
        rotation = None
        for index, frame in enumerate(container.decode(stream)):
            if frame.pts is None or frame.time_base is None:
                raise ValueError(f"Frame {index} has no decoder timestamp")
            timestamp = float(frame.pts * frame.time_base * 1000)
            if timestamp <= previous:
                raise ValueError(f"Decoder timestamps are not strictly increasing at frame {index}")
            previous = timestamp
            angle = display_rotation(frame, stream.metadata)
            if rotation is None:
                rotation = angle
            if angle != rotation:
                raise ValueError("Display rotation changes within the video")
            duration = float(getattr(frame, "duration", 0) * frame.time_base * 1000)
            yield index, timestamp, angle, duration, frame


def iter_frames(path: str | Path, stride: int = 1) -> Iterator[VideoFrame]:
    """Yield rotated frames using decoder PTS; never synthesize time from FPS."""
    if stride < 1:
        raise ValueError("stride must be positive")
    for index, timestamp, angle, duration, frame in _decode(path):
        if index % stride == 0:
            yield VideoFrame(index, timestamp, rotate_image(frame.to_ndarray(format="bgr24"), angle), angle, duration)


def inspect_video(path: str | Path) -> tuple[dict, list[float]]:
    """Scan decoded frames for true count, dimensions, rotation and PTS (ms)."""
    timestamps: list[float] = []
    width = height = rotation = 0
    last_duration = 0.0
    for _, timestamp, angle, duration, frame in _decode(path):  # no pixel conversion needed here
        w, h = (frame.height, frame.width) if angle in (90, 270) else (frame.width, frame.height)
        if timestamps and (w, h) != (width, height):
            raise ValueError("Variable frame dimensions are unsupported")
        width, height, rotation = w, h, angle
        timestamps.append(timestamp)
        last_duration = duration
    if not timestamps:
        raise ValueError("Video has no decodable frames")
    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        fps = float(stream.average_rate) if stream.average_rate else None
        stream_duration = float(stream.duration * stream.time_base * 1000) if stream.duration is not None else 0
    duration = max(timestamps[-1] - timestamps[0] + last_duration, stream_duration)
    return {"video_id": video_id(path), "source_path": str(Path(path).resolve()),
            "width": width, "height": height, "rotation_applied": rotation,
            "fps_nominal": fps, "n_frames": len(timestamps), "duration_ms": duration,
            "timestamp_origin_ms": timestamps[0]}, timestamps


def frames_at(path: str, times_ms: list[float]) -> list[np.ndarray]:
    """Frame at each time, display-rotated BGR; one seek per frame (few frames).
    OpenCV, not PyAV: PyAV seek + early break hung (no CPU) in decode or on close for some HEVC files (IMG_0486)."""
    cap = cv2.VideoCapture(path)
    cap.set(cv2.CAP_PROP_ORIENTATION_AUTO, 1)  # same frames as PyAV + rotate_image (mean abs diff < 1 level)
    out = []
    for t in times_ms:
        cap.set(cv2.CAP_PROP_POS_MSEC, t)
        ok, img = cap.read()
        if ok:
            out.append(img)
    cap.release()
    return out
