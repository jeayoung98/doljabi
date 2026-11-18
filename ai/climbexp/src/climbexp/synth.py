"""Synthetic climbing data: random walls, stances and single-limb moves judged for several bodies.

v1 judge = simplified kinematics (limb reach, hip flexion/abduction range, minimum hip-wall
distance) + quasi-static equilibrium on typed holds (statics.equilibrium). No joint torques yet.

Wall holds use the hold classifier's classes (WALL_KINDS); feet treat any hold as a foot chip
except volume faces.

Coordinates for generation are wall-local: u along the wall (right), v up the wall surface,
n out of the wall. They are mapped to the world frame of statics.py (z up) using the overhang.
Every scenario is judged for every body (random ones by default, or the v1 archetypes), so rows
sharing scenario_id/move_id differ only in the body.
"""
from dataclasses import asdict, dataclass

import numpy as np

from scipy.optimize import least_squares

from . import body_model
from .statics import TYPES, Climber, Contact, equilibrium

LIMBS = ("LH", "RH", "LF", "RF")
# Wall holds use the hold classifier's 6 classes (schema.HoldType minus foot_chip/unknown).
# ponytail: guessed class shares; replace with the classifier dataset's class frequencies.
WALL_KINDS = {"jug": 0.22, "crimp": 0.28, "pinch": 0.12, "pocket": 0.08, "sloper": 0.15, "volume": 0.15}
HAND_TYPES = tuple(k for k, t in TYPES.items() if not t.feet_only)


@dataclass(frozen=True)
class Body:
    """A climber. Lengths in metres; strength in absolute kgf, so extra mass at equal strength costs."""
    name: str
    height: float
    ape: float            # wingspan / height
    mass: float
    finger_kg: float      # max hold per hand on a crimp or pinch, kgf
    arm_kg: float         # max force per hand from the arm whatever the hold, kgf
    hip_flex_deg: float   # max angle between thigh and straight-down (high step)
    hip_abd_deg: float    # max sideways angle of the thigh in the wall plane (frog, wide feet)
    hip_wall_min: float   # closest the pelvis can get to the wall (turn-out), metres
    # Max joint torques for the v2 judge, Nm, same limit on every axis of the joint.
    # ponytail: rough adult isometric maxima, symmetric; flexion/extension asymmetry ignored.
    shoulder_nm: float = 80.0
    elbow_nm: float = 70.0
    hip_nm: float = 180.0
    knee_nm: float = 200.0

    # Proportions after Drillis and Contini (fractions of height).
    @property
    def shoulder_w(self): return 0.245 * self.height
    @property
    def hip_w(self): return 0.191 * self.height
    @property
    def torso(self): return 0.29 * self.height                     # hip centre to shoulder centre
    @property
    def arm(self): return (self.ape * self.height - self.shoulder_w) / 2 - 0.04 * self.height  # shoulder to grip
    @property
    def leg(self): return 0.50 * self.height                       # hip joint to the ball of the foot


# v1 archetypes (strength = v1 multiplier x the average caps 0.6 BW finger, 1.2 BW arm, at their own mass).
# Their traits are deliberately mixed (e.g. strong is also stiff); random_body() samples traits independently.
BODY_TYPES = {
    "standard": Body("standard", 1.70, 1.00, 65, 39.0, 78.0, 120, 55, 0.18),
    "tall_reach": Body("tall_reach", 1.83, 1.05, 75, 45.0, 90.0, 110, 45, 0.22),
    "short": Body("short", 1.58, 0.98, 52, 31.2, 62.4, 125, 60, 0.16),
    "strong": Body("strong", 1.72, 1.00, 70, 58.8, 105.0, 105, 45, 0.22),
    "flexible": Body("flexible", 1.65, 1.00, 57, 27.36, 57.0, 140, 75, 0.12),
    "beginner": Body("beginner", 1.75, 0.98, 82, 34.44, 73.8, 100, 40, 0.25),
}


def random_body(rng: np.random.Generator, name: str) -> Body:
    """Every trait drawn independently (mass via BMI, so it follows height without being fixed by it).

    ponytail: guessed population ranges covering the archetypes, not measured climber statistics.
    """
    def draw(mu, sd, lo, hi):
        return float(np.clip(rng.normal(mu, sd), lo, hi))
    height = draw(1.72, 0.08, 1.50, 1.95)
    return Body(name, height, ape=draw(1.02, 0.03, 0.95, 1.10), mass=draw(22, 2, 18, 28) * height ** 2,
                finger_kg=draw(40, 10, 20, 70), arm_kg=draw(80, 15, 45, 130), hip_flex_deg=draw(120, 12, 95, 145),
                hip_abd_deg=draw(55, 10, 35, 80), hip_wall_min=draw(0.18, 0.04, 0.10, 0.28),
                shoulder_nm=draw(80, 16, 45, 130), elbow_nm=draw(70, 14, 40, 110),
                hip_nm=draw(180, 36, 100, 280), knee_nm=draw(200, 40, 110, 320))


def to_world(points: np.ndarray, overhang_deg: float) -> np.ndarray:
    """Wall-local (u, v, n) -> world (x, y, z) as used by statics.py."""
    a = np.radians(overhang_deg)
    v_axis = np.array([0.0, np.sin(a), np.cos(a)])
    n_axis = np.array([0.0, np.cos(a), -np.sin(a)])
    p = np.atleast_2d(points)
    return p[:, :1] * np.array([1.0, 0, 0]) + p[:, 1:2] * v_axis + p[:, 2:3] * n_axis


# ---------------------------------------------------------------- walls and stances
def random_wall(rng: np.random.Generator, n_holds: int = 45, width: float = 4.0, height: float = 4.5,
                min_gap: float = 0.22) -> dict:
    """Holds with Poisson-disc spacing, random types and in-plane rotations."""
    overhang = float(rng.choice([-10, 0, 0, 15, 30, 45]))
    pts = []
    for _ in range(n_holds * 40):
        p = rng.uniform([0, 0.3], [width, height])
        if all(np.hypot(*(p - q)) >= min_gap for q in pts):
            pts.append(p)
        if len(pts) == n_holds:
            break
    kinds = rng.choice(list(WALL_KINDS), size=len(pts), p=list(WALL_KINDS.values()))
    rot = rng.normal(0, 25, len(pts))
    special = rng.random(len(pts))
    rot = np.where(special < 0.15, rng.choice([-90, 90], len(pts)), rot)        # sidepulls
    rot = np.where(special > 0.95, 180.0, rot)                                   # underclings
    return {"overhang": overhang, "uv": np.array(pts), "kind": kinds, "rot": rot}


def random_start(rng: np.random.Generator, wall: dict, tries: int = 400, match_p: float = 0.05) -> dict | None:
    """Two hand holds above two foot holds; hold indices per limb.

    Ranges cover most real video stances (stance corpus, 2026-10-21: hand-foot height 0.32-1.33 m,
    median 0.70; hand gap median 0.52, 75% under 0.83 m; foot gap median 0.31 m), including both
    hands or both feet on one hold. The judge still rejects most compact stances (see judge()).
    ponytail: uniform over these ranges, not the real distribution's shape.
    """
    uv, kind = wall["uv"], wall["kind"]
    hand_ok = np.flatnonzero(np.isin(kind, HAND_TYPES))
    for _ in range(tries):
        lh, rh = rng.choice(hand_ok, 2, replace=False)
        if rng.random() < match_p:
            rh = lh
        if uv[lh, 0] > uv[rh, 0]:
            lh, rh = rh, lh
        if not (np.hypot(*(uv[lh] - uv[rh])) <= 1.0 and 1.6 <= uv[[lh, rh], 1].mean() <= 3.2):
            continue
        hand_v = uv[[lh, rh], 1].mean()
        feet = np.flatnonzero((uv[:, 1] < hand_v - 0.3) & (uv[:, 1] > hand_v - 1.5))
        if len(feet) < 2:
            continue
        lf, rf = rng.choice(feet, 2, replace=False)
        if rng.random() < match_p:
            rf = lf
        if uv[lf, 0] > uv[rf, 0]:
            lf, rf = rf, lf
        if np.hypot(*(uv[lf] - uv[rf])) <= 1.0 and abs(uv[[lf, rf], 0].mean() - uv[[lh, rh], 0].mean()) < 0.6:
            return {"LH": int(lh), "RH": int(rh), "LF": int(lf), "RF": int(rf)}
    return None


def candidate_moves(rng: np.random.Generator, wall: dict, stance: dict, per_limb: int = 8) -> list[tuple[str, int]]:
    """(limb, target hold) pairs: any other hold within a generous radius, hands avoid feet-only holds."""
    uv, kind = wall["uv"], wall["kind"]
    moves = []
    for limb in LIMBS:
        cur = uv[stance[limb]]
        radius = 1.6 if limb[1] == "H" else 1.2
        ok = np.hypot(*(uv - cur).T) <= radius
        ok[list(stance.values())] = False
        if limb[1] == "H":
            ok &= np.isin(kind, HAND_TYPES)
        idx = np.flatnonzero(ok)
        moves += [(limb, int(i)) for i in rng.choice(idx, min(per_limb, len(idx)), replace=False)]
    return moves


# ---------------------------------------------------------------- kinematics + statics judge
def _pose_points(body: Body, pelvis: np.ndarray, roll: float, pitch: float) -> dict:
    """Shoulder and hip joint centres (wall-local) for a pelvis centre and a torso lean."""
    up = np.array([np.sin(roll), np.cos(roll) * np.cos(pitch), np.cos(roll) * np.sin(pitch)])  # torso axis
    side = np.array([np.cos(roll), -np.sin(roll), 0.0])
    sh = pelvis + body.torso * up
    return {"LS": sh - side * body.shoulder_w / 2, "RS": sh + side * body.shoulder_w / 2,
            "LHJ": pelvis - side * body.hip_w / 2, "RHJ": pelvis + side * body.hip_w / 2, "up": up, "side": side}


def _kinematics_ok(body: Body, joints: dict, contacts: dict) -> tuple[bool, str]:
    for limb, p in contacts.items():
        root = joints[{"LH": "LS", "RH": "RS", "LF": "LHJ", "RF": "RHJ"}[limb]]
        d = np.linalg.norm(p - root)
        if limb[1] == "H":
            if d > body.arm or d < 0.25 * body.arm:
                return False, "reach"
        else:
            if d > body.leg or d < 0.3 * body.leg:
                return False, "reach"
            v = (p - root) / d
            down = -joints["up"]
            flex = np.degrees(np.arccos(np.clip(v @ down, -1, 1)))
            if flex > body.hip_flex_deg:
                return False, "hip_flex"
            lateral = v @ joints["side"] * (1 if limb == "RF" else -1)
            abd = np.degrees(np.arctan2(max(lateral, 0.0), max(v @ down, 1e-6)))
            if abd > body.hip_abd_deg:
                return False, "hip_abd"
    return True, "ok"


def _com(body: Body, joints: dict, pelvis: np.ndarray, contacts: dict) -> np.ndarray:
    """Segment-weighted CM: torso+head 58%, each arm 5% at mid-reach, each leg 16% at mid-reach."""
    com = 0.58 * (pelvis + 0.55 * body.torso * joints["up"])
    for limb in LIMBS:
        root = joints[{"LH": "LS", "RH": "RS", "LF": "LHJ", "RF": "RHJ"}[limb]]
        w = 0.05 if limb[1] == "H" else 0.16
        end = contacts.get(limb)
        # A free limb hangs straight down from its root.
        end = end if end is not None else root + np.array([0, -(body.arm if limb[1] == "H" else body.leg) * 0.9, 0])
        com += w * (root + end) / 2
    return com


def _contact_hold(limb: str, kind: str, rot: float) -> tuple:
    """Hands use the hold's own cone. Feet stand on top of any hand hold like a foot chip; a volume
    (face direction decides whether it can be stood on) and feet-only contacts (smear, floor, ...)
    keep their own cone.

    ponytail: a volume is one point with one face; real volumes are large with several faces.
    """
    if limb[1] == "H" or kind == "volume" or TYPES[kind].feet_only:
        return TYPES[kind], float(rot)
    return TYPES["foot_chip"], 0.0


def judge(body: Body, wall: dict, stance: dict, rng: np.random.Generator, n_poses: int = 48, n_lp: int = 6) -> dict:
    """Best (lowest effort) feasible pose for a stance with 2-4 limbs on holds.

    Samples pelvis positions and torso leans, keeps those passing reach and hip-range limits,
    and runs the equilibrium LP on the ones closest to the wall (lower moment). Returns
    ok, effort t (worst contact load fraction), and why it failed if it did.
    """
    uv, kind, rot = wall["uv"], wall["kind"], wall["rot"]
    contacts = {limb: np.array([*uv[h], 0.0]) for limb, h in stance.items() if h is not None}
    pts = np.array(list(contacts.values()))
    centre = pts[:, :2].mean(axis=0)
    hands = [contacts[l] for l in ("LH", "RH") if l in contacts]
    feet = [contacts[l] for l in ("LF", "RF") if l in contacts]
    # Pelvis height window where both the highest hand and the lowest foot can still be reached.
    v_lo, v_hi = -np.inf, np.inf
    if hands:
        top = max(p[1] for p in hands)
        v_lo = max(v_lo, top - body.torso - 0.98 * body.arm)
        v_hi = min(v_hi, top - body.torso + 0.3 * body.arm)
    if feet:
        low = min(p[1] for p in feet)
        high_foot = max(p[1] for p in feet)
        v_lo = max(v_lo, high_foot - 0.95 * body.leg if high_foot > low + 0.5 else low + 0.25 * body.leg)
        v_hi = min(v_hi, low + 0.98 * body.leg)
    if not np.isfinite(v_lo):
        v_lo = v_hi - body.leg
    if not np.isfinite(v_hi):
        v_hi = v_lo + body.leg
    reasons = {}
    if v_lo > v_hi:
        return {"ok": False, "t": np.inf, "fail": "reach", "n_kin_ok": 0}
    x_mid = np.mean([p[0] for p in hands] + [p[0] for p in feet])
    poses = []
    for _ in range(n_poses):
        pelvis = np.array([x_mid + rng.normal(0, 0.1), rng.uniform(v_lo, v_hi),
                           rng.uniform(body.hip_wall_min, body.hip_wall_min + 0.3)])
        joints = _pose_points(body, pelvis, np.radians(rng.normal(0, 12)), np.radians(rng.uniform(-10, 15)))
        ok, why = _kinematics_ok(body, joints, contacts)
        reasons[why] = reasons.get(why, 0) + 1
        if ok:
            com = _com(body, joints, pelvis, contacts)
            # Prefer CMs close to the wall and laterally over the supports (smaller tipping moments).
            poses.append((com[2] + 0.5 * abs(com[0] - x_mid), pelvis, joints, com))
    if not poses:
        return {"ok": False, "t": np.inf, "fail": max(reasons, key=reasons.get), "n_kin_ok": 0}
    poses.sort(key=lambda x: x[0])
    # statics caps are in body weights; crimp and pinch share the finger cap TYPES["crimp"].cap.
    climber = Climber(mass_kg=body.mass, finger_strength=body.finger_kg / (TYPES["crimp"].cap * body.mass),
                      hand_cap_bw=body.arm_kg / body.mass)
    best = {"ok": False, "t": np.inf, "fail": "balance", "n_kin_ok": len(poses)}
    for _, pelvis, joints, com in poses[:n_lp]:
        cs = [Contact(limb, to_world(p, wall["overhang"])[0], *_contact_hold(limb, kind[stance[limb]], rot[stance[limb]]))
              for limb, p in contacts.items()]
        res = equilibrium(cs, to_world(com, wall["overhang"])[0], climber, wall["overhang"])
        if res["t"] < best["t"]:
            best = {"ok": res["feasible"], "t": res["t"], "fail": "ok" if res["feasible"] else "strength",
                    "limiting": res.get("limiting"), "n_kin_ok": len(poses)}
    return best


# ---------------------------------------------------------------- v2 judge: articulated body
def _seeds(body: Body, ends: dict) -> list[np.ndarray]:
    """Deterministic starting poses: standing, crouched, hanging, turned side-on, near and far from the wall."""
    on = [e for e in ends.values() if e is not None]
    hands = [ends[l] for l in ("LH", "RH") if ends.get(l) is not None]
    feet = [ends[l] for l in ("LF", "RF") if ends.get(l) is not None]
    u = np.mean([e[0] for e in on])
    heights = []
    if feet:
        low = min(e[1] for e in feet)
        heights += [low + 0.6 * body.leg, low + 0.35 * body.leg]
    if hands:
        heights.append(max(e[1] for e in hands) - body.torso - 0.7 * body.arm)
    near, far = body.hip_wall_min + 0.05, body.hip_wall_min + 0.25
    combos = [(heights[0], near, 0.0, 0.0), (heights[-1], near, 0.0, 0.0), (heights[0], far, 0.0, 0.0),
              (heights[min(1, len(heights) - 1)], near, -0.3, 0.0), (heights[min(1, len(heights) - 1)], near, -0.3, 0.6),
              (heights[min(1, len(heights) - 1)], near, -0.3, -0.6)]
    return [np.array([u, v, n, 0.0, pitch, yaw, 0, 0, 0, 0]) for v, n, pitch, yaw in combos]


def _joint_torques(body: Body, p: dict, ends: dict, overhang: float, order: list) -> list[dict]:
    """Torque limit rows (statics.equilibrium) for the shoulder/hip (3 trunk axes) and elbow/knee of each limb on a hold."""
    w = lambda x: to_world(np.asarray(x, float), overhang)[0]
    g = np.array([0.0, 0.0, -9.81]) * body.mass
    rows = []
    for k, limb in enumerate(order):
        root, mid, end = (w(p[key][limb]) for key in ("roots", "mids", "ends"))
        segs = [(m * g, w(c), tag) for m, c, *rest in p["segments"] if rest and rest[0] == limb for tag in rest[1:]]
        hinge = np.cross(mid - root, end - mid)
        if np.linalg.norm(hinge) < 1e-6:  # straight limb: any axis across it
            hinge = np.cross(end - root, w([0, 0, 1.0]))
        joints = [(f"{limb}_{'shoulder' if limb[1] == 'H' else 'hip'}", root, [w(p["R"][:, i]) for i in range(3)],
                   body.shoulder_nm if limb[1] == "H" else body.hip_nm, ("root", "mid")),
                  (f"{limb}_{'elbow' if limb[1] == 'H' else 'knee'}", mid, [hinge / np.linalg.norm(hinge)],
                   body.elbow_nm if limb[1] == "H" else body.knee_nm, ("mid",))]
        for name, at, axes, limit, distal in joints:
            grav = sum(np.cross(c - at, f) for f, c, tag in segs if tag in distal)
            for i, axis in enumerate(axes):
                rows.append({"name": f"{name}{i if len(axes) > 1 else ''}", "contact": k,
                             "a": np.cross(axis, end - at), "b": float(axis @ grav), "limit": limit})
    return rows


def judge_v2(body: Body, wall: dict, stance: dict, max_lp: int = 3, smear: bool = True) -> dict:
    """Articulated, deterministic judge: IK places each limb on its hold, least squares finds valid
    poses from fixed seeds (reach, elbow/knee bend, hip range, nothing through the wall), and the
    equilibrium LP adds joint torque limits. Feet without a hold (smear=True) push on the bare
    wall wherever the optimiser puts them. Same output keys as judge()."""
    uv, kind, rot, overhang = wall["uv"], wall["kind"], wall["rot"], wall["overhang"]
    a = np.radians(overhang)
    down = np.array([0.0, -np.cos(a), np.sin(a)])  # gravity in wall-local coordinates
    ends = {l: (np.array([*uv[stance[l]], 0.0]) if stance.get(l) is not None else None) for l in body_model.LIMBS}
    fixed = [l for l in body_model.LIMBS if ends[l] is not None]
    on = [ends[l] for l in fixed]
    # Quick reject: two ends farther apart than both limbs plus the widest root-to-root span.
    span = np.hypot(body.torso, (body.shoulder_w + body.hip_w) / 2)
    reach = {l: sum(body_model.limb_lengths(body, l)) for l in fixed}
    if any(np.linalg.norm(ends[i] - ends[j]) > reach[i] + reach[j] + span for i in fixed for j in fixed if i < j):
        return {"ok": False, "t": np.inf, "fail": "reach", "n_kin_ok": 0}
    # A foot off its hold may smear on the bare wall; where is up to the optimiser (2 extra variables each).
    free = [l for l in ("LF", "RF") if ends[l] is None] if smear else []
    u_lo, u_hi = min(e[0] for e in on), max(e[0] for e in on)
    v_lo, v_hi = min(e[1] for e in on), max(e[1] for e in on)
    lo = np.array([u_lo - 1.5, v_lo - 1.5, body.hip_wall_min, -0.6, -0.9, -0.9, *[-1.6] * 4, *[u_lo - 1.0, v_lo - 1.5] * len(free)])
    hi = np.array([u_hi + 1.5, v_hi + 0.5, body.hip_wall_min + 0.8, 0.6, 0.6, 0.9, *[1.6] * 4, *[u_hi + 1.0, v_hi] * len(free)])

    def ends_of(q):
        e = dict(ends)
        for k, l in enumerate(free):
            e[l] = np.array([q[10 + 2 * k], q[11 + 2 * k], 0.0])
        return e

    def fun(q):
        hard, soft, _ = body_model.residuals(body, q, ends_of(q), down)
        return np.concatenate([10 * hard, soft])

    order = fixed + free
    climber = Climber(mass_kg=body.mass, finger_strength=body.finger_kg / (TYPES["crimp"].cap * body.mass), hand_cap_bw=10.0)
    best = {"ok": False, "t": np.inf, "fail": "reach", "n_kin_ok": 0}
    worst_violation, n_lp = (np.inf, "reach"), 0
    for x0 in _seeds(body, ends):
        feet0 = [[x0[0] + (body.hip_w / 2 if l == "RF" else -body.hip_w / 2), x0[1] - 0.8 * body.leg] for l in free]
        q = least_squares(fun, np.clip(np.concatenate([x0, *feet0]), lo, hi), bounds=(lo, hi), max_nfev=60, ftol=1e-5, xtol=1e-5).x
        e = ends_of(q)
        hard, _, info = body_model.residuals(body, q, e, down)
        if hard.max() > 1e-3:
            if hard.sum() < worst_violation[0]:
                worst_violation = (hard.sum(), info["names"][int(hard.argmax())].rsplit("_", 1)[0])
            continue
        best["n_kin_ok"] += 1
        best.setdefault("q", q)  # keep a valid pose even when no LP solves (balance fails)
        p = info["pose"]
        cs = [Contact(l, to_world(e[l], overhang)[0], *(_contact_hold(l, kind[stance[l]], rot[stance[l]]) if l in fixed
                                                       else (TYPES["smear"], 0.0))) for l in order]
        res = equilibrium(cs, to_world(p["com"], overhang)[0], climber, overhang, _joint_torques(body, p, e, overhang, order))
        n_lp += 1
        if res["t"] < best["t"]:
            best.update(ok=res["feasible"], t=res["t"], fail="ok" if res["feasible"] else "strength", limiting=res.get("limiting"), q=q)
        elif not np.isfinite(best["t"]):
            best["fail"] = "balance"
        if best["ok"] or n_lp >= max_lp:
            break
    if best["n_kin_ok"] == 0:
        best["fail"] = {"wall": "reach"}.get(worst_violation[1], worst_violation[1])
    elif not np.isfinite(best["t"]):
        best["fail"] = "balance"
    return best


# ---------------------------------------------------------------- one scenario -> rows
def scenario_rows(seed: int, bodies: dict | None = None, per_limb: int = 8, rep: int = 0, n_bodies: int = 6) -> list[dict]:
    """Rows for one random wall + start stance + candidate moves, judged for every body.

    bodies=None draws n_bodies random bodies for this scenario (named "<seed>_<k>"), otherwise
    the given ones (e.g. BODY_TYPES). A move is ok when both the 3-limb stance while reaching and
    the 4-limb stance after it hold. Each judge call draws the same pose samples for every body
    (common random numbers), so body differences are not pose-sampling noise; `rep` redraws them
    for the same wall, moves and bodies.
    """
    rng = np.random.default_rng(seed)
    for _ in range(6):  # the start stance must be holdable by the reference (standard) body
        wall = random_wall(rng)
        start = random_start(rng, wall)
        if start is not None and judge(BODY_TYPES["standard"], wall, start, rng)["ok"]:
            break
    else:
        return []
    moves = candidate_moves(rng, wall, start, per_limb)
    if bodies is None:
        bodies = {f"{seed}_{k}": random_body(rng, f"{seed}_{k}") for k in range(n_bodies)}
    uv, kind, rot = wall["uv"], wall["kind"], wall["rot"]
    rows = []
    def jrng(call):
        return np.random.default_rng([seed, rep, call])
    for bname, body in bodies.items():
        s0 = judge(body, wall, start, jrng(0))
        during = {limb: judge(body, wall, {**start, limb: None}, jrng(1 + i)) for i, limb in enumerate(LIMBS)}
        for k, (limb, target) in enumerate(moves):
            after = judge(body, wall, {**start, limb: target}, jrng(10 + k))
            d = during[limb]
            ok = s0["ok"] and d["ok"] and after["ok"]
            fail = "start" if not s0["ok"] else (d["fail"] if not d["ok"] else after["fail"])
            row = {"scenario_id": seed, "move_id": k, "body": bname, "overhang": wall["overhang"], "limb": limb,
                   "start_ok": s0["ok"], "during_ok": d["ok"], "after_ok": after["ok"], "ok": ok, "fail": fail,
                   "effort": max(d["t"], after["t"]) if ok else np.inf, "effort_during": d["t"], "effort_after": after["t"],
                   **{f"body_{k2}": v for k2, v in asdict(body).items() if k2 != "name"}}
            for l in LIMBS:
                h = start[l]
                row.update({f"{l}_u": uv[h, 0], f"{l}_v": uv[h, 1], f"{l}_kind": kind[h], f"{l}_rot": rot[h]})
            row.update({"T_u": uv[target, 0], "T_v": uv[target, 1], "T_kind": kind[target], "T_rot": rot[target]})
            rows.append(row)
    return rows
