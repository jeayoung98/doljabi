"""Deterministic synthetic smoke input; no real climbing accuracy claims."""
from fractions import Fraction
from pathlib import Path
import struct

import av
import cv2
import numpy as np

from .holds import assign_ids, make_hold
from .io_data import write_json


def _rotate_track_header(path: Path) -> None:
    """Set a 90° clockwise ISO-BMFF track display matrix for rotation testing."""
    data = bytearray(path.read_bytes())

    def walk(start: int, end: int) -> None:
        offset = start
        while offset + 8 <= end:
            size, kind = struct.unpack_from(">I4s", data, offset)
            if size < 8 or offset + size > end:
                raise ValueError("Unexpected synthetic MP4 box")
            if kind in {b"moov", b"trak"}:
                walk(offset + 8, offset + size)
            if kind == b"tkhd":
                version = data[offset + 8]
                matrix_offset = offset + (60 if version == 1 else 48)
                # ISO matrix convention: x'=a*x+c*y, y'=b*x+d*y.
                matrix = [0, 65536, 0, -65536, 0, 0, 0, 0, 1073741824]
                struct.pack_into(">9i", data, matrix_offset, *matrix)
            offset += size

    walk(0, len(data))
    path.write_bytes(data)


def create_sample(root: str | Path, rotated: bool = False) -> tuple[Path, Path]:
    """Create eight textured VFR frames and manual holds in displayed pixel space."""
    root = Path(root)
    video = root / "videos" / ("synthetic_rotated.mp4" if rotated else "synthetic.mp4")
    manual = root / "holds_manual" / ("synthetic_rotated.json" if rotated else "synthetic.json")
    video.parent.mkdir(parents=True, exist_ok=True)
    manual.parent.mkdir(parents=True, exist_ok=True)
    image = np.random.default_rng(42).integers(20, 150, (240, 320, 3), dtype=np.uint8)
    cv2.rectangle(image, (0, 0), (80, 60), (0, 0, 255), -1)
    cv2.rectangle(image, (180, 130), (220, 160), (0, 255, 0), -1)
    timestamps = [0, 40, 90, 130, 200, 240, 310, 350]
    with av.open(str(video), "w") as output:
        stream = output.add_stream("libx264", rate=25)
        stream.width, stream.height, stream.pix_fmt = 320, 240, "yuv420p"
        stream.time_base = Fraction(1, 1000)
        stream.codec_context.time_base = Fraction(1, 1000)
        for timestamp in timestamps:
            frame = av.VideoFrame.from_ndarray(image, format="bgr24")
            frame.pts, frame.time_base = timestamp, Fraction(1, 1000)
            for packet in stream.encode(frame):
                output.mux(packet)
        for packet in stream.encode():
            output.mux(packet)
    if rotated:
        _rotate_track_header(video)
    box = [80.0, 180.0, 110.0, 220.0] if rotated else [180.0, 130.0, 220.0, 160.0]
    write_json(manual, assign_ids([make_hold(box, None, 1.0, 1.0, "manual")]))
    return video, manual
