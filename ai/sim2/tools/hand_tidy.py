"""보기용 손 보정 + 손가락 (판정은 그대로, 화면만): 결과 보기 폴더의 data/*.js 를 고쳐 쓴다.

  python hand_tidy.py <보기 폴더> [--only real_08,real_02] [--no-fingers]

손(잡고 있는 손만)에 하는 일 (주하님 턱 규칙 + 발표용 모양):
  1. 손바닥 가운데를 턱 선(a_m -> b_m)의 가운데에 놓고, 손 가로축을 턱 선과 나란히, 손바닥은 돌 쪽으로 돌린다 (손날로 잡지 않게).
  2. 손이 돌·벽에 박히면 돌 밖으로 민다 (몇 cm까지만, 그 이상 움직여야 하면 그 프레임은 그대로 둔다).
  3. 손가락 12개(4개 x 마디 3) 를 프레임마다 `fing` 에 적는다. 손바닥 쪽으로 구부리되 돌에 안 박히게 구부림을 줄인다.
화면의 손가락 켜고 끄기는 index.html 의 체크박스(손가락, 보기용). 손 보정은 원본이 data_before_tidy/ 에 남는다(다시 돌려도 원본에서 시작).
판정(통과/실패, 부하)은 건드리지 않는다. 사실과 다르니 발표 화면용이다.
"""
import argparse
import json
import re
import shutil
import sys
from pathlib import Path

import numpy as np
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation as Rot, Slerp

CAP = Path(__file__).resolve().parent.parent / "physim" / "sim2_capsule"
INPUTS = CAP.parent / "shared" / "inputs"
sys.path.insert(0, str(CAP))

SIDE = {"LH": -1.0, "RH": 1.0}          # the neutral palm faces the body: palm normal = -SIDE * local x
MAX_MOVE = 0.08                         # m: the hand is not carried further than this to its jaw
SNAP_FAR, SNAP_NEAR = 0.25, 0.10        # m: further than SNAP_FAR from the jaw the frame is left alone, nearer than SNAP_NEAR fully snapped
TWIST_MAX, FLEX_MAX, LAT_MAX = np.radians(90), np.radians(30), np.radians(5)   # wrist limits relative to the forearm
PALM_BACK = 0.30                        # palm centre this far (x hand length) from the lip toward the wrist; 0 = exactly on the jaw line
SEG = (0.034, 0.024, 0.020)             # finger segment lengths, m
CURL = (np.radians(28), np.radians(50), np.radians(55))
FINGER_Y = (-0.033, -0.011, 0.011, 0.033)
ROOT_Z = 0.78                           # finger roots at this part of the hand length from the wrist


def load_js(p):
    t = Path(p).read_text(encoding="utf-8")
    i = t.index("={") + 1 if "={" in t[:120] else t.index("=") + 1
    return t[:i], json.loads(t[i:].rstrip().rstrip(";"))


def hand_parts(sim, skin):
    """{limb: [(data index, geom local pos, geom local rot, skin mesh vertices or None), ...]} for the skin geoms on the hand bodies."""
    import mujoco
    m = sim.m
    out = {"LH": [], "RH": [], "LF": [], "RF": []}       # LF / RF: the forearm skin (only to read the forearm's rotation)
    gid = {m.geom(g).name.split("c_")[-1]: g for g in range(m.ngeom) if "sk_" in m.geom(g).name}
    for i, sg in enumerate(skin["geoms"]):
        g = gid[sg["name"]]
        b = m.body(m.geom_bodyid[g]).name
        if b in ("c_L_farm", "c_R_farm") and "mesh" in sg:
            R = np.zeros(9)
            mujoco.mju_quat2Mat(R, m.geom_quat[g])
            out[b[2] + "F"].append((i, m.geom_pos[g].copy(), R.reshape(3, 3), None))
        if b in ("c_L_hand", "c_R_hand"):
            q = np.zeros(4); R = np.zeros(9)
            mujoco.mju_quat2Mat(R, m.geom_quat[g])
            v = np.array(skin["meshes"][sg["mesh"]]["vert"], float).reshape(-1, 3) if "mesh" in sg else None
            out[b[2] + "H"].append((i, m.geom_pos[g].copy(), R.reshape(3, 3), v))
    return out


def make_sim(problem):
    import request
    import score
    people = json.loads((INPUTS / "people.json").read_text(encoding="utf-8"))
    score.apply_human(json.loads((INPUTS / "human.json").read_text(encoding="utf-8")))
    score.apply_human(request.body_to_human(people["jaeyoung"]))
    score.FLAGGING = score.FOOT_ADJUST = False
    return score.make_sim(INPUTS / f"1102-01-{problem}.sim.json", 15.0, None)


class Stone:
    """Signed distance (negative inside) of points to all hold hulls and the wall panels of one sim."""

    def __init__(self, sim):
        import mujoco
        m, d = sim.m, sim.d
        self.hulls = []                              # (holdname, centre, normals, offsets)
        for k, gs in sim.parts.items():
            for g in gs:
                mid = m.geom_dataid[g]
                v = m.mesh_vert[m.mesh_vertadr[mid]:m.mesh_vertadr[mid] + m.mesh_vertnum[mid]]
                w = d.geom_xpos[g] + v @ d.geom_xmat[g].reshape(3, 3).T
                h = ConvexHull(w)
                self.hulls.append((str(k), w.mean(0), h.equations[:, :3], h.equations[:, 3]))
        self.panels = list(sim.panels)                # (centre, axes, outline) each panel is a flat piece of wall, not an endless plane

    def push(self, pts, own=None):
        """The shift (m, 3) that lifts `pts` out of the stones: along the face of least penetration of the worst point."""
        shift = np.zeros(3)
        for _ in range(8):
            p = pts + shift
            worst, best = 0.0, None
            for name, c, n, off in self.hulls:
                if np.linalg.norm(p.mean(0) - c) > 0.45:
                    continue
                dist = p @ n.T + off                 # (points, faces), < 0 = behind the face
                inside = dist.max(1)                 # < 0 = inside the hull (all faces behind)
                i = int(inside.argmin())
                if inside[i] < -0.002 and -inside[i] > worst:
                    worst, best = -inside[i], n[int(dist[i].argmax())]
            for c, R, poly in self.panels:
                n = R[:, 2]
                dpan = (p - c) @ n
                on = np.array([self.on_panel(q, c, R, poly) for q in p])
                if on.any() and dpan[on].min() < -0.002 and -dpan[on].min() > worst:
                    worst, best = -dpan[on].min(), n
            if best is None:
                break
            shift = shift + best * (worst + 0.002)
        return shift

    @staticmethod
    def on_panel(q, c, R, poly):
        if poly is None:
            return True
        u = (q - c) @ R[:, :2]
        e = np.roll(poly, -1, axis=0) - poly
        cr = e[:, 0] * (u[1] - poly[:, 1]) - e[:, 1] * (u[0] - poly[:, 0])
        return bool((cr >= -0.05).all())              # the outline is counter-clockwise; 5 cm of slack at the edge

    def lift(self, body_at, mitt, Rm, nrm, step=0.0025, top=0.14, margin=0.001):
        """Smallest t in [0, top] so that the hand mesh (body origin = body_at(t)) has no point deeper than `margin` in a hold; None if none."""
        pts0 = body_at(0.0) + mitt @ Rm.T
        near = [h for h in self.hulls if np.linalg.norm(pts0.mean(0) - h[1]) < 0.6]
        for k in range(int(top / step) + 1):
            t = k * step
            pts = body_at(t) + mitt @ Rm.T
            if all(((pts @ n.T + off).max(1) > -margin).all() for _, c, n, off in near):
                return t
        return None

    def inside(self, pt, margin=0.003):
        for name, c, n, off in self.hulls:
            if np.linalg.norm(pt - c) < 0.45 and (n @ pt + off).max() < -margin:
                return True
        return False


def hand_frame(nrm, back_hook, line, side):
    """Rotation of the hand (columns = local x, y, z in world) with its palm facing the stone, its long axis z = wrist side."""
    z = back_hook / np.linalg.norm(back_hook)
    n_p = -nrm + (nrm @ z) * z                      # palm normal: toward the stone, square to the long axis
    n_p /= np.linalg.norm(n_p)
    x = -side * n_p
    y = np.cross(z, x)
    return np.column_stack([x, y, z]), y @ line


HAND_W = 0.095                          # m along the jaw one hand takes (hands side by side keep this distance)
UP_MAX = 0.5                            # a grip pulling up (undercut, dir z above this) is not used for the show while another grip exists


def grips_of(sim, hold):
    """The jaws of a hold for the show: [{pos, a, b, line, back, nrm, length, score}], best first. A top lip a hand hangs on (the pull is down and a little
    out of the wall) first; an undercut (the pull goes up, the hand under the stone) only when nothing else exists."""
    base = sim.base(hold)
    info = sim.hold_info.get(base)
    if not info or not info.get("grips"):
        return []
    c0, nw = sim.hold_frame(base)
    want = np.array([0.0, 0.0, -1.0]) + 0.3 * nw
    want /= np.linalg.norm(want)
    out = []
    for g in info["grips"]:
        d = np.asarray(g["dir"], float)
        a, b = np.asarray(g["a_m"], float), np.asarray(g["b_m"], float)
        line = (b - a) / (np.linalg.norm(b - a) + 1e-12)
        ax = -d
        back = (ax @ line) * line - ax
        back /= np.linalg.norm(back) + 1e-12
        nrm = np.cross(line, -ax)
        nrm /= np.linalg.norm(nrm) + 1e-12
        s = nrm @ nw if abs(nrm @ nw) >= 0.3 else nrm @ (np.asarray(g["mid_m"], float) - c0)
        nrm = nrm if s >= 0 else -nrm
        coef = float(g.get("coef") or 0.5)
        out.append(dict(pos=np.asarray(g["mid_m"], float), a=a, b=b, line=line, back=back, nrm=nrm, length=float(np.linalg.norm(b - a)),
                        up=d[2] > UP_MAX, score=coef * (1 + float(d @ want)) / 2))
    out.sort(key=lambda t: (t["up"], -t["score"]))
    return out


def spot(gp, site, shift=0.0, slack=0.0):
    """The point on the jaw (a hand width inside its ends when it fits) nearest to `site`, moved `shift` along the line."""
    L = gp["length"]
    t = float((site - gp["a"]) @ gp["line"]) + shift
    lo, hi = (HAND_W / 2, L - HAND_W / 2) if L >= HAND_W else (L / 2, L / 2)
    lo, hi = lo - slack, hi + slack                 # two hands on one jaw may hang a little over its ends
    return gp["a"] + float(np.clip(t, lo, hi)) * gp["line"], t


def tidy_file(path, sims, stones, parts, hand_len, fingers, out):
    pre, D = load_js(path)
    n_snap = 0
    sim = sims[D["problem"]]
    stone = stones[D["problem"]]
    for f in D["frames"]:
        g = np.array(f["g"], float).reshape(-1, 7)
        contacts = f.get("contacts") or {}
        fing, wr = [], []
        info = {}                                   # limb -> (hold, hand body pose, site)
        for limb in ("LH", "RH"):
            hold = contacts.get(limb)
            if hold is None or str(hold).startswith("wall") or hold not in sim.hold_info or not grips_of(sim, hold):
                continue
            ref = max(parts[limb], key=lambda t: 0 if t[3] is None else len(t[3]))   # the hand mesh: gives the hand body's pose
            gi, lp, lR, _ = ref
            R0 = Rot.from_quat(np.r_[g[gi, 4:7], g[gi, 3]]).as_matrix() @ lR.T      # hand body rotation
            p0 = g[gi, :3] - R0 @ lp                                                # hand body origin (the wrist)
            info[limb] = (hold, R0, p0, p0 + R0 @ np.array([0, 0, -0.5 * hand_len]))
        # the jaw and the spot each hand takes; two hands on one hold go side by side on the jaw (or on two jaws)
        goal = {}
        for limb, (hold, R0, p0, site0) in info.items():
            gl = grips_of(sim, hold)
            gp = gl[0]
            if len(info) == 2 and info["LH"][0] == info["RH"][0]:
                other = "RH" if limb == "LH" else "LH"
                if gp["length"] < 2 * HAND_W and len(gl) > 1 and not gl[1]["up"]:
                    gp = gl[1] if limb == "RH" else gl[0]                           # not room for two on one jaw: one each
                    pos, _ = spot(gp, site0)
                else:
                    sa = float((site0 - gp["a"]) @ gp["line"]); sb = float((info[other][3] - gp["a"]) @ gp["line"])
                    mid = 0.5 * (sa + sb)
                    side = -1.0 if sa <= sb else 1.0                               # keep the order the hands already have
                    pos, _ = spot(gp, gp["a"] + (mid + side * HAND_W / 2) * gp["line"], slack=0.03)
            else:
                pos, _ = spot(gp, site0)
            goal[limb] = (gp, pos)
        for limb, (gp, pos) in goal.items():
            hold, R0, p0, site0 = info[limb]
            dist = np.linalg.norm(site0 - pos)
            if f.get("phase") == "settle":              # holding at the end: always on the jaw (the judge puts the hand at the hold's middle, up to ~30 cm off)
                w = 1.0
            elif dist > SNAP_FAR:
                continue
            else:
                w = float(np.clip((SNAP_FAR - dist) / (SNAP_FAR - SNAP_NEAR), 0, 1))
            nrm = gp["nrm"]
            R1, _ = hand_frame(nrm, gp["back"], gp["line"], SIDE[limb])           # palm flat on the face, fingers over the lip
            R = Rot.from_matrix(R1)
            if w < 1:                               # on the way: blend the pose
                R = Slerp([0, 1], Rot.from_matrix(np.stack([R0, R1])))([w])[0]
            # the wrist: keep the hand close to the forearm's direction. Relative to the forearm: twist about the long axis z, bend out of the palm
            # plane about y (front / back, allowed up to FLEX_MAX), bend in the palm plane about x (left / right, almost none: LAT_MAX)
            fi, flp, flR, _ = parts[limb[0] + "F"][0]
            Rf = Rot.from_quat(np.r_[g[fi, 4:7], g[fi, 3]]).as_matrix() @ flR.T
            tw, fl, la = Rot.from_matrix(Rf.T @ R.as_matrix()).as_euler("ZYX")
            tw, fl, la = np.clip(tw, -TWIST_MAX, TWIST_MAX), np.clip(fl, -FLEX_MAX, FLEX_MAX), np.clip(la, -LAT_MAX, LAT_MAX)
            R = Rot.from_matrix(Rf) * Rot.from_euler("ZYX", [tw, fl, la])
            Rm = R.as_matrix()
            ref = max(parts[limb], key=lambda t: 0 if t[3] is None else len(t[3]))
            mitt = np.vstack([ref[1] + t[3] @ t[2].T for t in parts[limb] if t[3] is not None])   # hand skin points, body coordinates
            # the palm sits a little down the face from the lip (PALM_BACK x hand length toward the wrist) so the fingers reach the lip and curl over it
            goal_site = pos + PALM_BACK * hand_len * gp["back"]
            site = site0 + w * (goal_site - site0)
            # lift off the stone: along the face normal, the least distance after which no point of the hand is inside a hold (1 mm)
            lift = stone.lift(lambda t: site + t * nrm - Rm @ np.array([0, 0, -0.5 * hand_len]), mitt, Rm, nrm)
            site = site + (lift or 0.0) * nrm
            p_new = site - Rm @ np.array([0, 0, -0.5 * hand_len])
            if np.linalg.norm(p_new - p0) > 0.01:          # the hand left the wrist: a forearm piece joins the old wrist point to the hand
                wr.append([round(float(v), 4) for v in (*p0, *p_new)] + [0 if SIDE[limb] < 0 else 1])
            for i, lpos, lrot, _ in parts[limb]:
                q = Rot.from_matrix(Rm @ lrot).as_quat()
                g[i, :3], g[i, 3:7] = p_new + Rm @ lpos, [q[3], q[0], q[1], q[2]]
            n_snap += 1
            if fingers:
                fing += finger_segments(site, Rm, hand_len, SIDE[limb], stone)
        f["g"] = np.round(g.ravel(), 5).tolist()
        f["fing"] = fing
        f["wr"] = wr
    out.write_text(pre + json.dumps(D, ensure_ascii=False, separators=(",", ":")) + ";", encoding="utf-8")
    return n_snap


def finger_segments(site, Rm, hand_len, side, stone):
    """Four fingers x three segments from the end of the hand, curling toward the palm; the curl is cut back until no joint is inside a stone."""
    segs = []
    u = -side * Rm[:, 0]                             # palm direction
    d0 = -Rm[:, 2]                                   # fingers
    wrist = site + 0.5 * hand_len * Rm[:, 2]         # the hand's origin (the wrist); the site sits half a hand length toward the fingers
    for fy in FINGER_Y:
        root = wrist - Rm[:, 2] * hand_len * ROOT_Z + Rm[:, 1] * fy + u * 0.004
        for k in (1.0, 0.8, 0.6, 0.4, 0.2, 0.0):
            pts, ang, p = [root], 0.0, root
            for L, c in zip(SEG, CURL):
                ang += c * k
                p = p + L * (np.cos(ang) * d0 + np.sin(ang) * u)
                pts.append(p)
            if not any(stone.inside(q) for q in pts[1:]):
                break
        for a, b in zip(pts[:-1], pts[1:]):
            segs.append([round(float(v), 4) for v in (*a, *b)] + [0 if side < 0 else 1])    # last number: 0 left hand, 1 right hand
    return segs


def main():
    global PALM_BACK
    ap = argparse.ArgumentParser()
    ap.add_argument("view", type=Path)
    ap.add_argument("--only")
    ap.add_argument("--no-fingers", action="store_true")
    ap.add_argument("--palm-back", type=float, default=PALM_BACK, help="palm centre from the lip toward the wrist, x hand length (0 = on the jaw line)")
    a = ap.parse_args()
    PALM_BACK = a.palm_back
    _, skin = load_js(a.view / "skin.js")
    data = a.view / "data"
    keep = a.view / "data_before_tidy"
    if not keep.exists():
        shutil.copytree(data, keep)
    only = set(a.only.split(",")) if a.only else None
    sims, stones, parts = {}, {}, {}
    for f in sorted(keep.glob("*.js")):
        if only and f.stem not in only:
            continue
        _, D = load_js(f)
        pr = D["problem"]
        if pr not in sims:
            sims[pr] = make_sim(pr)
            stones[pr] = Stone(sims[pr])
            parts[pr] = hand_parts(sims[pr], skin)
        n = tidy_file(f, sims, stones, parts[pr], sims[pr].hand_len, not a.no_fingers, data / f.name)
        print(f.stem, "손 보정", n, "프레임", flush=True)


if __name__ == "__main__":
    main()
