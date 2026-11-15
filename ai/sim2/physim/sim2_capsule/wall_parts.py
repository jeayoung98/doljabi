"""Teammate's wall parts (PLY, cm, wall frame) -> MJCF the grader can load.

python wall_parts.py <parts_dir> [--out <dir>]     parts_dir = blender/wall_cm_panels_300k_parts (wall.ply, hold_001.ply ...)

Writes <out>/wall_parts.xml + <out>/stl/*.stl (MuJoCo 3.17 has no PLY decoder). The wall mesh is visual only;
the main panel (z = 0) becomes a box obstacle so the body cannot pass through it. Holds keep their file names.
"""
import argparse
from pathlib import Path

import numpy as np

PLY_TYPES = {"char": "i1", "uchar": "u1", "short": "i2", "ushort": "u2", "int": "i4", "uint": "u4",
             "float": "f4", "double": "f8", "int8": "i1", "uint8": "u1", "int16": "i2", "uint16": "u2",
             "int32": "i4", "uint32": "u4", "float32": "f4", "float64": "f8"}


def read_ply(path: Path):
    """Vertices (n, 3) and triangles (m, 3) of an ascii / binary little-endian PLY (polygons fan-triangulated)."""
    raw = path.read_bytes()
    end = raw.index(b"end_header") + len(b"end_header")
    end = raw.index(b"\n", end) + 1
    header = raw[:end].decode("ascii").splitlines()
    fmt = header[1].split()[1]
    elements = []                                     # [name, count, props]; prop = (name, dtype) or (name, count_t, item_t)
    for line in header:
        w = line.split()
        if w[0] == "element":
            elements.append([w[1], int(w[2]), []])
        elif w[0] == "property":
            elements[-1][2].append((w[-1], PLY_TYPES[w[2]], PLY_TYPES[w[3]]) if w[1] == "list" else (w[-1], PLY_TYPES[w[1]]))
    body = raw[end:]
    if fmt == "ascii":
        tokens, pos = body.split(), 0
    elif fmt != "binary_little_endian":
        raise ValueError(f"{path.name}: PLY format {fmt} not supported")
    verts = faces = None
    off = 0
    for name, count, props in elements:
        is_list = any(len(p) == 3 for p in props)
        if fmt == "ascii":
            if not is_list:
                arr = np.array(tokens[pos:pos + count * len(props)], float).reshape(count, len(props))
                pos += count * len(props)
                if name == "vertex":
                    idx = [i for i, p in enumerate(props) if p[0] in "xyz"]
                    verts = arr[:, idx]
            else:
                rows = []
                for _ in range(count):
                    n = int(tokens[pos])
                    rows.append([int(t) for t in tokens[pos + 1:pos + 1 + n]])
                    pos += 1 + n
                if name == "face":
                    faces = rows
        elif not is_list:
            dt = np.dtype([(p[0], "<" + p[1]) for p in props])
            arr = np.frombuffer(body, dt, count, off)
            off += dt.itemsize * count
            if name == "vertex":
                verts = np.stack([arr["x"], arr["y"], arr["z"]], 1).astype(float)
        else:                                         # face list: fast path when every face is a triangle
            (pname, ct, it), = props
            ct, it = np.dtype("<" + ct), np.dtype("<" + it)
            first = int(np.frombuffer(body, ct, 1, off)[0])
            tri = np.dtype([("n", ct), ("i", it, 3)])
            arr = np.frombuffer(body, tri, count, off) if first == 3 and off + tri.itemsize * count <= len(body) else None
            if arr is not None and (arr["n"] == 3).all():
                faces = arr["i"].astype(np.int64)
                off += tri.itemsize * count
            else:
                rows = []
                for _ in range(count):
                    n = int(np.frombuffer(body, ct, 1, off)[0])
                    off += ct.itemsize
                    rows.append(np.frombuffer(body, it, n, off).tolist())
                    off += it.itemsize * n
                faces = rows
    if not isinstance(faces, np.ndarray):
        faces = np.array([[f[0], f[i], f[i + 1]] for f in faces for i in range(1, len(f) - 1)], np.int64)
    return verts, faces


def write_stl(path: Path, verts, faces):
    tri = verts[faces].astype("<f4")
    rec = np.zeros(len(faces), np.dtype([("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")]))
    rec["v"] = tri
    with open(path, "wb") as f:
        f.write(b"\0" * 80 + np.uint32(len(faces)).tobytes() + rec.tobytes())


def convert(parts: Path, out: Path) -> Path:
    (out / "stl").mkdir(parents=True, exist_ok=True)
    plys = sorted(parts.glob("*.ply"))
    assets, geoms = [], []
    for p in plys:
        v, f = read_ply(p)
        write_stl(out / "stl" / f"{p.stem}.stl", v, f)
        assets.append(f'    <mesh name="{p.stem}" file="stl/{p.stem}.stl" scale="0.01 0.01 0.01" inertia="shell"/>')
        rgba = ".8 .78 .72 1" if p.stem == "wall" else ".95 .6 .1 1"
        geoms.append(f'      <geom name="{p.stem}" type="mesh" mesh="{p.stem}" contype="0" conaffinity="0" rgba="{rgba}"/>')
        if p.stem == "wall":
            lo, hi = v.min(0) / 100, v.max(0) / 100
            c, h = (lo + hi) / 2, (hi - lo) / 2
            # ponytail: only the main panel (z = 0) blocks the body; add the other panels from panels.json later.
            geoms.append(f'      <geom name="wall_face" type="box" pos="{c[0]:.3f} {c[1]:.3f} -0.05" '
                         f'size="{h[0]:.3f} {h[1]:.3f} 0.05" rgba="0 0 0 0"/>')
    xml = out / "wall_parts.xml"
    xml.write_text("<mujoco model=\"wall_parts\">\n  <asset>\n" + "\n".join(assets) + "\n  </asset>\n  <worldbody>\n"
                   "    <body name=\"wall\">\n" + "\n".join(geoms) + "\n    </body>\n  </worldbody>\n</mujoco>\n",
                   encoding="utf-8")
    print(f"{len(plys)} parts -> {xml}")
    return xml


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("parts", type=Path)
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    convert(a.parts, a.out or a.parts.parent / "sim_wall")
