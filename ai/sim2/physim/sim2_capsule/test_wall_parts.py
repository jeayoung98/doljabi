"""python test_wall_parts.py — fake PLY parts (ascii quads + binary triangles, cm) -> MJCF -> grader snaps to the hold."""
import struct
import tempfile
from pathlib import Path

import numpy as np

from score import Sim, build
from wall_parts import convert


def tetra(c, s=4.0):
    v = np.array(c) + s * np.array([[-1, -1, 0], [1, -1, 0], [0, 1, 0], [0, 0, 1.0]])
    return v, [(0, 1, 2), (0, 1, 3), (1, 2, 3), (2, 0, 3)]


with tempfile.TemporaryDirectory() as tmp:
    parts = Path(tmp) / "parts"
    parts.mkdir()
    # wall: 400 x 500 cm panel at z = 0 as two ascii quads
    v = [(-200, -250, 0), (0, -250, 0), (200, -250, 0), (-200, 250, 0), (0, 250, 0), (200, 250, 0)]
    (parts / "wall.ply").write_text(
        "ply\nformat ascii 1.0\nelement vertex 6\nproperty float x\nproperty float y\nproperty float z\n"
        "property uchar red\nelement face 2\nproperty list uchar int vertex_indices\nend_header\n"
        + "".join(f"{x} {y} {z} 200\n" for x, y, z in v) + "4 0 1 4 3\n4 1 2 5 4\n")
    holds = {"hold_001": (20, -90, 0), "hold_002": (-60, 40, 0)}
    for name, c in holds.items():
        vv, ff = tetra(c)
        with open(parts / f"{name}.ply", "wb") as f:
            f.write(b"ply\nformat binary_little_endian 1.0\nelement vertex 4\nproperty float x\nproperty float y\n"
                    b"property float z\nelement face 4\nproperty list uchar uint vertex_indices\nend_header\n")
            f.write(b"".join(struct.pack("<3f", *p) for p in vv) + b"".join(struct.pack("<B3I", 3, *t) for t in ff))
    xml = convert(parts, Path(tmp) / "sim_wall")
    sim = Sim(build(xml, dict(height=1.7), overhang_deg=20, floor_y_cm=None), 65, 1.0)
    assert set(sim.holds) == {"001", "002"}, sim.holds
    assert [sim.m.geom(i).name for i in sim.obstacles] == ["floor", "wall_face"]
    for name, c in holds.items():
        h, dist, _ = sim.snap(sim.from_wall(np.array(c) + [0, 0, 1]))
        assert h == name[5:] and dist < 0.02, (name, h, dist)
    # floor line: the wall's bottom edge (y = -250 cm) sits on z = 0, the wall top leans toward the climber (-y)
    bottom, top = sim.from_wall([0, -250, 0]), sim.from_wall([0, 250, 0])
    assert abs(bottom[2]) < 1e-6 and top[1] < bottom[1] and abs(np.degrees(np.arctan2(bottom[1] - top[1], top[2])) - 20) < 1e-6
    print("ok")
