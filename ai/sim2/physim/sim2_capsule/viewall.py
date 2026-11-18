"""Data files of the one-page viewer (index.html, viewall_template.html): wall.js, skin.js, data/<id>.js, manifest.js.
Everything is a .js file that sets a window variable, so the page opens from file:// (no fetch, no server) and picks up
new results by re-attaching manifest.js every few seconds."""
import json
import os
from pathlib import Path

import mujoco
import numpy as np

import skin
from viewer import TYPE, pose7

LIMB_PART = {"LH": "LA", "RH": "RA", "LF": "LL", "RF": "RL"}
BODY_PART = {"uarm": "A", "farm": "A", "hand": "A", "thigh": "L", "shank": "L", "foot": "L"}


def write_js(path: Path, var: str, data, key=None):
    """window.<var> = data (or window.<var>[key] = data), written in one go so a page never reads half a file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    body = json.dumps(data, ensure_ascii=False, separators=(",", ":"))
    if key is None:
        text = f"window.{var}={body};"
    else:
        text = f"window.{var}=window.{var}||{{}};window.{var}[{json.dumps(key)}]={body};"
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def geoms_of(sim, ids, meshes, mesh_at, moving):
    m, d = sim.m, sim.d
    name = lambda g: mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g) or ""
    out = []
    for g in ids:
        n, mid = name(g), int(m.geom_dataid[g])
        e = {"name": n.split("c_")[-1] if "sk_" in n else n, "type": TYPE[int(m.geom_type[g])],
             "size": [round(float(v), 4) for v in m.geom_size[g]], "rgba": [round(float(v), 3) for v in m.geom_rgba[g]]}
        if int(m.geom_type[g]) == 3:
            e["size"] = e["size"][:2] + [0]
        if mid >= 0:
            if mid not in mesh_at:
                va, vn, fa, fn = m.mesh_vertadr[mid], m.mesh_vertnum[mid], m.mesh_faceadr[mid], m.mesh_facenum[mid]
                mesh_at[mid] = len(meshes)
                meshes.append({"vert": [round(float(v), 4) for v in m.mesh_vert[va:va + vn].ravel()],
                               "face": [int(v) for v in m.mesh_face[fa:fa + fn].ravel()]})
            e["mesh"] = mesh_at[mid]
        if moving:
            _, part, kind = n[n.index("sk_"):].split("_")
            e["part"], e["joint"] = part, kind[0] == "j"
        else:
            e["pose"] = pose7(d, g)
        out.append(e)
    return out


def split_geoms(sim):
    m = sim.m
    name = lambda g: mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g) or ""
    shown = [g for g in range(m.ngeom) if m.geom_group[g] < 3 and m.geom_rgba[g][3] > 0]
    moving = [g for g in shown if "sk_" in name(g)]
    return [g for g in shown if g not in moving], moving


def write_scene(sim, out: Path, extra=None):
    """wall.js (static geoms: panels and holds as drawn) and skin.js (the mannequin of this body)."""
    mujoco.mj_forward(sim.m, sim.d)
    static, moving = split_geoms(sim)
    meshes, at = [], {}
    write_js(out / "wall.js", "PV_WALL", {"geoms": geoms_of(sim, static, meshes, at, False), "meshes": meshes, **(extra or {})})
    meshes, at = [], {}
    sk = {"geoms": geoms_of(sim, moving, meshes, at, True), "meshes": meshes, "looks": skin.LOOKS, "dim": skin.DIM,
          "limb": skin.LIMB_RGB, "parts": skin.PARTS}
    write_js(out / "skin.js", "PV_SKIN", sk)


def hit_parts(sim, pair):
    """(skin parts, hold numbers) of a pair of overlapping geoms, for the viewer's red marks."""
    m, parts, holds = sim.m, [], []
    for g in pair or ():
        n = m.geom(g).name
        if n.startswith(("hold_", "hvis_", "hpart_")):
            holds.append(n.split("_")[1])
        elif n.startswith("wall") or n == "floor":
            continue
        else:
            b = m.body(m.geom_bodyid[g]).name[2:]
            side = b[0] if b[1:2] == "_" else None
            kind = BODY_PART.get(b.split("_")[-1])
            parts.append(side + kind if side and kind else "T")
    return parts, holds


def r3(p):
    return [round(float(v), 3) for v in p]


VIEW_HOOK = bool(os.environ.get("SIM2_VIEW_HOOK"))


def hook_display(sim, moving, poses):
    """SIM2_VIEW_HOOK (display only, the judgement is untouched; 11/16 jaw rule): for each hand on a grip, move and turn the hand's skin so the
    middle of the hand (palm centre) is ON the jaw line (a_m -> b_m, its middle mid_m) and the hand's width axis is parallel to the line.
    poses: flat [x y z qw qx qy qz] per moving geom, edited in place. Needs the sim at the frame's pose (set_x done)."""
    from scipy.spatial.transform import Rotation as Rot
    m, d = sim.m, sim.d
    hand_bodies = {f"c_{s}_hand": s + "H" for s in "LR"}
    for limb, hold in sim.cur_contacts.items():
        if limb[1] != "H":
            continue
        o = sim.opts(limb, hold)
        if not o or o[0]["kind"] != "grip" or "tip_hook" not in o[0]:
            continue
        o = o[0]
        # the judged hand: palm centre (the hand site) and width axis (local y of the site = the way the fingers line up)
        site = d.site_xpos[sim.sid[limb]].copy()
        lat = d.site_xmat[sim.sid[limb]].reshape(3, 3)[:, 1].copy()
        ln = np.asarray(o["line"], float)
        p_disp = np.asarray(o["pos"], float)              # 주하님's jaw rule: the middle of the hand ON the jaw line
        ln = ln if lat @ ln >= 0 else -ln                 # parallel, the way that turns the hand least
        v = np.cross(lat, ln)
        s = np.linalg.norm(v)
        ang = np.arctan2(s, float(lat @ ln))
        dR = Rot.from_rotvec(v / s * ang) if s > 1e-9 else Rot.identity()
        for i, g in enumerate(moving):
            if m.body(m.geom_bodyid[g]).name != f"c_{limb[0]}_hand":
                continue
            p = np.array(poses[7 * i:7 * i + 3])
            q = Rot.from_quat([poses[7 * i + 4], poses[7 * i + 5], poses[7 * i + 6], poses[7 * i + 3]])   # scipy: x y z w
            p2 = p_disp + dR.apply(p - site)
            q2 = (dR * q).as_quat()
            poses[7 * i:7 * i + 7] = [round(float(x), 4) for x in (*p2, q2[3], q2[0], q2[1], q2[2])]


HOOK_PALM_VIEW = float(os.environ.get("SIM2_VIEW_PALM", "0.35"))   # palm centre from the fingertips, x hand length (the display)


def item_data(sim, film, meta, row, marks, targets):
    """One viewer item: the frames (current pose first, then the checked waypoints of the move) as poses of the
    mannequin plus what the page needs to colour them."""
    m, d = sim.m, sim.d
    _, moving = split_geoms(sim)
    frames = []
    for f, _row in film:
        sim.set_x(f["x"])
        mujoco.mj_forward(m, d)
        parts, hh = hit_parts(sim, f.get("hit_geoms"))
        t = f.get("t")
        poses = [v for g in moving for v in pose7(d, g)]
        if VIEW_HOOK:
            sim.cur_contacts = {l: sim.base(h) for l, h in f["contacts"].items() if sim.base(h) in sim.holds}
            hook_display(sim, moving, poses)
        frames.append({
            "g": poses, "phase": f.get("phase"),
            "held": sorted({sim.base(h) for h in f["contacts"].values() if sim.base(h) in sim.holds}),
            "smears": [r3(sim.smears[h]) for h in f["contacts"].values() if h in sim.smears],
            "t": None if t is None or not np.isfinite(t) else float(t), "worst": f.get("worst"),
            "ham": round(float(f.get("ham") or 0), 1), "ham_what": f.get("ham_what") if (f.get("ham") or 0) > 0 else None,
            "nll": None if f.get("nll") is None else round(float(f["nll"]), 1),
            "ll": f.get("limb_load") or {}, "contacts": {l: sim.base(h) for l, h in f["contacts"].items()},
            "hit": f.get("hit"), "hitp": parts, "hith": hh, "drift": round(100 * float(f.get("drift") or 0), 1)})
    mk = marks or {}
    return {**meta, "verdict": row.get("verdict"), "code": row.get("code"), "why": row.get("why", ""),
            "effort": row.get("effort"), "changed": row.get("changed", []),
            "moved_parts": sorted({LIMB_PART[l] for l in row.get("changed", []) if l in LIMB_PART}),
            "targets": targets,
            "marks": {"lines": [[r3(a), r3(b)] for a, b in mk.get("lines", [])], "pts": [r3(p) for p in mk.get("pts", [])]},
            "frames": frames}
