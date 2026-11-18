"""The shared real-wall file (<problem>.sim.json, format in ../shared/08_벽_변환형식.md) -> what the grader loads.

load(path) returns (MJCF string, data):
  MJCF  body "wall" already in world coordinates (m, z up, floor z = 0, the climber stands at small y facing +y):
        every wall panel as a convex slab geom wall_<index> (its outline pushed SLAB m into the wall),
        every hold as its wall-aligned box geom hold_<num> (holds do not collide in MuJoCo; the grader checks them).
  data  gravity (m/s2), panels [(point on the panel, 3x3 axes with z = outward normal, outline in the panel plane)],
        wall_mu {"H", "F"}, holds {name: hold data in the grader's format + what the file says about the hold}.

Stage 1 of the switch to the real wall: shape and friction only. A hand / foot still goes to the middle of the hold's
outer face and uses the generic cone axis; grips and push faces are carried along (holds[name]["grips"] /
["push_faces"]) for the contact model that comes next.
ponytail: holds are boxes, not their meshes (1.05 M triangles, open surfaces); a panel is the convex hull of its
outline, a little larger than the panel where the panel is not convex (outline_fill 0.84-0.92).

python wall_real.py ../shared/inputs/1102-01-P2.sim.json    prints what was read (self-check)
"""
import json
import sys
from pathlib import Path

import mujoco
import numpy as np

# SIM2_VOLUME_FOOT=1 (11/17, 주하님): a hold outside the problem (notTarget) that is a volume (surface "volume" or is_volume_auto: R21,
# H1002, ...) may be stood on like the wall: a foot may use it (pressing faces, its top), a hand never ("foot_only"); other notTarget holds stay obstacles.
_VF = __import__("os").environ.get("SIM2_VOLUME_FOOT", "")
VOLUME_FOOT = bool(_VF)
# SIM2_VOLUME_FOOT=strict: only real volumes: surface "volume", or is_volume_auto with the box's shortest side >= VOL_DEPTH and longest >= VOL_LONG
VOLUME_STRICT = _VF.lower() == "strict"
VOL_DEPTH, VOL_LONG = 0.19, 0.50   # 19 cm: R21 (a yellow volume the 1117 requests stand on) is 19.6 cm deep
YELLOW_OK = bool(__import__("os").environ.get("SIM2_YELLOW_OK"))   # see "no_contact" below
TOP_FACE = bool(__import__("os").environ.get("SIM2_JAW_RULE"))   # 11/17: every other hold gets its top facet too (score.set_level 2: 홀드 윗면)
VOLUME_ALL = bool(__import__("os").environ.get("SIM2_VOLUME_ALL"))   # 11/17 (주하님): a volume may be stepped on from every side
SLAB = 0.30         # how far a panel's collision slab reaches into the wall, m


def axes_of(n):
    """3x3 axes (columns: right along the wall, up along the wall, outward normal) of a panel with normal n."""
    n = np.asarray(n, float) / np.linalg.norm(n)
    up = np.array([0, 0, 1.0]) - n[2] * n
    up /= np.linalg.norm(up)
    return np.column_stack([np.cross(up, n), up, n])


def quat(R):
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, np.asarray(R, float).reshape(9))
    return q


def fmt(v):
    return " ".join(f"{x:.6g}" for x in np.asarray(v, float).ravel())


def read_ply(path):
    """Vertices (n, 3) and triangles (m, 3) of a binary little-endian ply as the wall parts are written (Open3D: double
    xyz + normals, uchar rgb, triangle lists)."""
    raw = Path(path).read_bytes()
    head = raw[:raw.index(b"end_header") + 11].decode()
    nv = int(head.split("element vertex ")[1].split()[0])
    nf = int(head.split("element face ")[1].split()[0])
    body = np.frombuffer(raw, np.uint8, offset=len(head.encode()))
    vd = np.dtype([("p", "<f8", 3), ("n", "<f8", 3), ("c", "u1", 3)])
    verts = np.frombuffer(body[:nv * vd.itemsize].tobytes(), vd)["p"]
    fd = np.dtype([("k", "u1"), ("i", "<u4", 3)])
    faces = np.frombuffer(body[nv * vd.itemsize:nv * vd.itemsize + nf * fd.itemsize].tobytes(), fd)["i"]
    return verts, faces.astype(int)


def decimate(verts, faces, max_faces):
    """Vertex clustering: the grid is coarsened until at most max_faces triangles are left."""
    size = np.ptp(verts, axis=0).max() / 60
    while True:
        key = np.floor((verts - verts.min(0)) / size).astype(np.int64)
        _, inv = np.unique(key[:, 0] * 1_000_003 ** 2 + key[:, 1] * 1_000_003 + key[:, 2], return_inverse=True)
        cnt = np.bincount(inv)
        new = np.column_stack([np.bincount(inv, verts[:, k]) / cnt for k in range(3)])
        f = inv[faces]
        f = f[(f[:, 0] != f[:, 1]) & (f[:, 1] != f[:, 2]) & (f[:, 0] != f[:, 2])]
        f = np.unique(np.sort(f, axis=1), axis=0)
        if len(f) <= max_faces:
            return new, f
        size *= 1.25


def top_face(h, min_area=0.0015):
    """The hold's top: the highest upward-facing facet of its convex hull as an extra push face (facing "top"), or None."""
    from scipy.spatial import ConvexHull
    P = np.vstack([np.asarray(u["verts_m"], float) for u in h["hulls"]])
    hull = ConvexHull(P)
    best = None
    for s, eq in zip(hull.simplices, hull.equations):
        a, c = 0.5 * np.linalg.norm(np.cross(P[s[1]] - P[s[0]], P[s[2]] - P[s[0]])), P[s].mean(0)
        if eq[2] > 0.5 and a >= min_area and (best is None or c[2] > best[2][2]):
            best = (eq[:3], a, c)
    if best is None:
        return None
    n, a, c = best
    return {"index": len(h["push_faces"] or []), "facing": "top", "normal": [round(float(v), 4) for v in n], "area_m2": float(a),
            "center_m": [round(float(v), 4) for v in c]}


def volume_faces(h, merge_deg=15.0, min_area=0.01):
    """push_faces of a volume plus every other outward facet of its convex hull (top, sides, ...), not the ones pressed against the wall:
    [{index, normal, area_m2, center_m}] (what the grader reads of a face)."""
    from scipy.spatial import ConvexHull
    P = np.vstack([np.asarray(u["verts_m"], float) for u in h["hulls"]])
    hull = ConvexHull(P)
    wn = np.asarray(h["wall_normal"], float)
    cl = []
    for s, eq in zip(hull.simplices, hull.equations):
        n, a, c = eq[:3], 0.5 * np.linalg.norm(np.cross(P[s[1]] - P[s[0]], P[s[2]] - P[s[0]])), P[s].mean(0)
        for o in cl:
            if o[0] @ n > np.cos(np.radians(merge_deg)):
                w = o[1] + a
                o[2] = (o[2] * o[1] + c * a) / w
                o[0] = (o[0] * o[1] + n * a) / np.linalg.norm(o[0] * o[1] + n * a)
                o[1] = w
                break
        else:
            cl.append([n.copy(), a, c])
    faces = list(h["push_faces"] or [])
    for n, a, c in cl:
        if a < min_area or n @ wn < -0.8 or any(np.asarray(f["normal"], float) @ n > np.cos(np.radians(20)) for f in faces):
            continue                                  # tiny, against the wall, or already a given face
        faces.append({"index": len(faces), "facing": "extra", "normal": [round(float(v), 4) for v in n], "area_m2": float(a),
                      "center_m": [round(float(v), 4) for v in c]})
    return faces


MESH_FACES = 1500    # a problem hold drawn from its original mesh: triangles kept (the page stays light)


def foot_only_of(h):
    """SIM2_VOLUME_FOOT: a volume outside the problem that only a foot may use."""
    if not (VOLUME_FOOT and h["role"] != "target" and h["has_contact_info"]):
        return False
    if h.get("surface") == "volume":
        return True
    if not h.get("is_volume_auto"):
        return False
    if not VOLUME_STRICT:
        return True
    side = sorted(2 * float(v) for v in h["box"]["half_m"])
    return side[0] >= VOL_DEPTH and side[-1] >= VOL_LONG


def pushes(h):
    """The faces a limb may press: the file's, a volume's other sides (SIM2_VOLUME_ALL), and for every other hold with a shape its top (SIM2_JAW_RULE)."""
    if VOLUME_ALL and h["surface"] == "volume" and h.get("hulls"):
        return volume_faces(h)
    f = list(h["push_faces"] or [])
    t = top_face(h) if TOP_FACE and h.get("hulls") and h["surface"] != "volume" else None
    return f + [t] if t else h["push_faces"]


def load(path: Path, hulls=False, shape="hulls"):
    """hulls: also put each hold's convex pieces (holds[].hulls) in as collision solids (geoms hpart_<num>_<i>), and
    leave the box out of the collision check (it stays as the hold's frame): the shape of the hold, not its box."""
    S = json.loads(Path(path).read_text(encoding="utf-8"))
    if S.get("format") != "physim-wall-sim" or S.get("format_version") != 1:
        raise SystemExit(f"{path}: physim-wall-sim v1 형식이 아니에요 (format={S.get('format')}, version={S.get('format_version')})")
    mu = {"H": S["friction"]["hand"]["static"], "F": S["friction"]["foot"]["static"]}

    panels, meshes, geoms = [], [], []
    for p in S["panels"]:
        R = axes_of(p["normal"])
        out = np.asarray(p["outline_m"], float)
        c = out.mean(0)
        poly = (out - c) @ R[:, :2]                    # outline in the panel plane
        u, v = poly[1] - poly[0], poly[2] - poly[1]
        if u[0] * v[1] - u[1] * v[0] < 0:                 # 2D cross product (np.cross of 2D vectors is gone in numpy 2)
            poly = poly[::-1]                         # counter-clockwise seen from outside the wall
        panels.append((c, R, poly))
        verts = np.vstack([out, out - SLAB * R[:, 2]])
        meshes.append(f'<mesh name="panel_{p["index"]}" vertex="{fmt(verts)}"/>')
        geoms.append(f'<geom name="wall_{p["index"]}" type="mesh" mesh="panel_{p["index"]}" rgba=".8 .75 .65 1"/>')

    holds, lookup = {}, {}
    for h in S["holds"]:
        name = str(h["num"])           # the sim's own name of the hold (num); a request names it by source_id or hold_id
        if h.get("source_id"):
            lookup.setdefault(str(h["source_id"]), name)
        b = h["box"]
        A = np.asarray(b["axes"], float)              # rows = box axes; row 2 = wall normal
        rgba = ".85 .2 .15 1" if h["role"] == "target" else ".55 .55 .55 1"
        # Looks only (the judgement uses the same geoms in every shape): box = the box, hulls = the convex pieces,
        # mesh = the original mesh for a problem hold (source_id), pieces for the others. The rest is transparent.
        show_hulls = hulls and shape != "box"
        mesh_file = Path(path).parent / (h.get("mesh_file") or "")
        use_mesh = shape == "mesh" and h.get("source_id") and mesh_file.is_file()
        hide = "0 0 0 0"
        geoms.append(f'<geom name="hold_{name}" type="box" pos="{fmt(b["center_m"])}" quat="{fmt(quat(A.T))}" '
                     f'size="{fmt(b["half_m"])}" contype="0" conaffinity="0" '
                     f'rgba="{rgba if not (show_hulls or use_mesh) else hide}"/>')
        if use_mesh:
            v, f = read_ply(mesh_file)                # wall coordinates (cm) -> sim coordinates (m), shared/08
            v = v @ np.asarray(S["frame"]["R_wall_to_sim"]).T
            v[:, 2] -= S["frame"]["floor_offset_cm"]
            v, f = decimate(v / 100, f, MESH_FACES)
            meshes.append(f'<mesh name="hv_{name}" inertia="shell" vertex="{fmt(np.round(v, 4))}" face="{" ".join(map(str, f.ravel()))}"/>')
            geoms.append(f'<geom name="hvis_{name}" type="mesh" mesh="hv_{name}" contype="0" conaffinity="0" rgba="{rgba}"/>')
        for i, hu in enumerate(h.get("hulls") or []) if hulls else ():
            meshes.append(f'<mesh name="hm_{name}_{i}" vertex="{fmt(hu["verts_m"])}"/>')
            geoms.append(f'<geom name="hpart_{name}_{i}" type="mesh" mesh="hm_{name}_{i}" rgba="{hide if (use_mesh or shape == "box") else rgba}"/>')
        holds[name] = {
            "mu": mu, "mu_is_pair": bool(S["friction"].get("pair")),   # hand / foot on this surface, as measured
            "face_m": float(b["half_m"][2]),          # the outer face is this far out of the box centre
            # not a hold of this problem (v3: every hold has data): obstacle only. SIM2_YELLOW_OK=1 (11/16, 주하님): a yellow volume
            # (color "yellow", e.g. R21 5121 in the blue problem) may be stepped on in every problem, like a hold of the problem.
            "no_contact": (h["role"] != "target" and not (YELLOW_OK and h.get("color") == "yellow") and not foot_only_of(h)) or not h["has_contact_info"],
            "foot_only": foot_only_of(h),
            "hold_id": h["hold_id"], "role": h["role"], "surface": h["surface"], "no_grip": h["no_grip"],
            "wall_normal": h["wall_normal"], "grips": h["grips"], "push_faces": pushes(h),
        }
    for h in S["holds"]:
        lookup.setdefault(str(h["hold_id"]), str(h["num"]))
    xml = (f'<mujoco model="{S["problem"]["problem_id"]}"><asset>{"".join(meshes)}</asset>'
           f'<worldbody><body name="wall">{"".join(geoms)}</body></worldbody></mujoco>')
    data = {"gravity": np.asarray(S["frame"]["gravity_mps2"], float), "panels": panels, "wall_mu": mu, "holds": holds,
            "lookup": lookup, "problem": S["problem"], "area_ref": {"H": S["contact_model"]["hand_area_ref_m2"],
                                                  "F": S["contact_model"]["foot_area_ref_m2"]}}
    n = S["counts"]
    assert (len(holds), len(panels)) == (n["holds"], n["panels"]), "counts in the file do not match what was read"
    return xml, data


if __name__ == "__main__":
    xml, data = load(Path(sys.argv[1]))
    m = mujoco.MjSpec.from_string(xml).compile()
    grab = [k for k, h in data["holds"].items() if not h["no_contact"]]
    print(f"panels {len(data['panels'])}, holds {len(data['holds'])} (잡을 정보 있음 {len(grab)}: {', '.join(sorted(grab, key=int))}), "
          f"geoms {m.ngeom}, gravity {data['gravity']}, mu {data['wall_mu']}")
    for i, (c, R, poly) in enumerate(data["panels"]):
        lean = np.degrees(np.arccos(R[2, 2])) - 90
        print(f"  panel {i}: 오버행 {lean:5.1f} deg, 테두리 꼭짓점 {len(poly)}개, 가운데 {np.round(c, 2)}")
