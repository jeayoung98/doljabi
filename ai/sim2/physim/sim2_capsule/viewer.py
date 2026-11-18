"""Interactive 3D viewer of a graded run: writes <out>/viewer.html (three.js page with buttons for the body's
colour mode, highlighted parts, camera side and playback). Every frame is one the grader checked, as in the GIF.

The page loads three.js from cdn.jsdelivr.net, so it needs a network connection when opened.
ponytail: geometry is copied from the MuJoCo model as is; a 300k-face wall mesh would make a heavy page (decimate
or drop the wall mesh then).
"""
import json
from pathlib import Path

import mujoco
import numpy as np

import skin

TYPE = {0: "plane", 2: "sphere", 3: "cylinder", 4: "ellipsoid", 5: "cylinder", 6: "box", 7: "mesh"}
LIMB_KO = {"LH": "왼손", "RH": "오른손", "LF": "왼발", "RF": "오른발", "-": "완등 확인"}


def pose7(d, g):
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, d.geom_xmat[g])
    return [round(float(v), 4) for v in (*d.geom_xpos[g], *q)]


def export(sim, film, rows, out: Path):
    m, d = sim.m, sim.d
    name = lambda g: mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g) or ""
    shown = [g for g in range(m.ngeom) if m.geom_group[g] < 3 and m.geom_rgba[g][3] > 0]
    moving = [g for g in shown if "sk_" in name(g)]
    static = [g for g in shown if g not in moving]
    mujoco.mj_forward(m, d)
    meshes, mesh_at = [], {}
    geoms = []
    for g in static + moving:                             # the page keeps the skin geoms in this order
        n, mid = name(g), int(m.geom_dataid[g])
        e = {"name": n.split("c_")[-1] if "sk_" in n else n, "type": TYPE[int(m.geom_type[g])],
             "size": [round(float(v), 4) for v in m.geom_size[g]], "rgba": [round(float(v), 3) for v in m.geom_rgba[g]]}
        if int(m.geom_type[g]) == 3:                      # capsule drawn as a cylinder: size = (radius, half length)
            e["size"] = e["size"][:2] + [0]
        if mid >= 0:
            if mid not in mesh_at:
                va, vn, fa, fn = m.mesh_vertadr[mid], m.mesh_vertnum[mid], m.mesh_faceadr[mid], m.mesh_facenum[mid]
                mesh_at[mid] = len(meshes)
                meshes.append({"vert": [round(float(v), 4) for v in m.mesh_vert[va:va + vn].ravel()],
                               "face": [int(v) for v in m.mesh_face[fa:fa + fn].ravel()]})
            e["mesh"] = mesh_at[mid]
        if g in moving:
            _, part, kind = n[n.index("sk_"):].split("_")
            e["part"], e["joint"] = part, kind[0] == "j"
        else:
            e["pose"] = pose7(d, g)
        geoms.append(e)
    frames, pelvis = [], []
    for f, row in film:
        if "qpos" in f:
            d.qpos[:] = f["qpos"]
        else:
            sim.set_x(f["x"])
        mujoco.mj_forward(m, d)
        pelvis.append(d.body("c_pelvis").xpos.copy())
        if "qpos" in f:
            sub = f"동역학 시뮬 · {f['time']:.2f}s · 최대 토크 {100 * f['ratio']:.0f}% ({f['worst']})"
        else:
            t = "∞" if f["t"] == float("inf") else f"{f['t']:.2f}"
            sub = f"정적 검사 · {len(f['contacts'])}점 지지 · 부하 {t} ({f['worst']}) · 손발 이탈 {100 * f['drift']:.1f} cm"
        frames.append({
            "g": [v for g in moving for v in pose7(d, g)],
            "row": None if row is None else next(i for i, r in enumerate(rows) if r is row),
            "held": sorted({sim.base(h) for h in f["contacts"].values() if sim.base(h) in sim.holds}),
            "smears": [[round(float(v), 3) for v in sim.smears[h]] for h in f["contacts"].values() if h in sim.smears],
            "hint": [[round(float(v), 3) for v in p] for p in (f.get("hint") or {}).values()],
            "sub": sub})
    facing = np.mean([R[:, 2] for _, R, _ in sim.panels], 0)             # mean outward normal of the wall panels
    facing /= np.linalg.norm(facing)
    side = np.cross([0, 0, 1.0], facing)                              # horizontal, to the right facing the wall
    data = {
        "geoms": geoms, "meshes": meshes, "frames": frames,
        "rows": [{"move": r["move"], "limb_ko": LIMB_KO.get(r["limb"], r["limb"]), "hold": r.get("hold"),
                  "verdict": r["verdict"], "why": r.get("why", "")} for r in rows],
        "looks": skin.LOOKS, "dim": skin.DIM, "limb": skin.LIMB_RGB, "parts": skin.PARTS,
        "target": [round(float(v), 3) for v in np.mean(pelvis, 0) + [0, 0, 0.25]],
        "out": [round(float(v), 4) for v in facing],                 # away from the wall, toward the viewer
        "side": [round(float(v), 4) for v in side / np.linalg.norm(side)]}
    page = (Path(__file__).with_name("viewer_template.html").read_text(encoding="utf-8")
            .replace("/*DATA*/null", json.dumps(data, ensure_ascii=False, separators=(",", ":"))))
    (out / "viewer.html").write_text(page, encoding="utf-8")
