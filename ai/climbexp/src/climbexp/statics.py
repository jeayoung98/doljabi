"""Quasi-static equilibrium of a climber on typed holds (3D, linear programme).

The body is treated as one rigid body at its centre of mass (CM): contact forces plus gravity
must sum to zero, and so must their moments about the CM. Each contact can only push or pull
inside a polyhedral cone that depends on the hold type, its orientation and a force cap. Joint
torques are not modelled, so this is an upper bound on what a real body can hold (a pose can
pass here and still be impossible for the arms), but a fail here is a real fail.

Frame: x right along the wall, z up, y out of a vertical wall towards the climber.
A wall overhanging by `overhang_deg` is rotated about x so its normal tilts downwards.
Forces are on the climber (from hold to hand/foot), in newtons.
"""
from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import linprog

G = 9.81


@dataclass(frozen=True)
class HoldType:
    """Cone shape for one hold type.

    axis: direction (wall frame: x right, y out, z up) of the force the hold can give the
    climber when mounted in its default orientation (a jug gives an upward force).
    half_lateral / half_normal: cone half-angles (deg) towards the wall-plane sideways axis and
    towards the wall normal. cap: maximum force along the axis, in body weights (None = no cap
    other than friction); finger: the cap scales with the climber's finger strength.
    """
    name: str
    axis: tuple
    half_lateral: float
    half_normal: float
    cap: float | None
    finger: bool = False
    feet_only: bool = False


# Placeholder shapes. Ranges are meant to be randomised; these are mid values for sanity tests.
TYPES = {
    "jug": HoldType("jug", (0, 0.3, 1), 60, 60, 1.0),
    "crimp": HoldType("crimp", (0, 0.1, 1), 25, 20, 0.6, finger=True),
    "sloper": HoldType("sloper", (0, 0.5, 1), 30, 30, None),      # friction cone (mu ~0.58) around a surface tilted ~27 deg out
    "pinch": HoldType("pinch", (0, 0.2, 1), 70, 25, 0.6, finger=True),
    "pocket": HoldType("pocket", (0, 0.1, 1), 35, 25, 0.45, finger=True),  # 1-3 fingers in a hole: below a crimp's cap
    "volume": HoldType("volume", (0, 1, 1), 35, 35, None),  # one face tilted 45 deg out (mu ~0.7), for hands or feet
    "foot_chip": HoldType("foot_chip", (0, 0.2, 1), 35, 35, None, feet_only=True),
    "smear": HoldType("smear", (0, 1, 0), 30, 30, None, feet_only=True),  # foot on bare wall: friction on the wall normal
}


@dataclass
class Contact:
    limb: str                 # LH, RH, LF, RF
    position: np.ndarray      # metres, wall frame
    hold: HoldType
    rotation_deg: float = 0.0  # rotation of the hold in the wall plane (sidepull = +-90, undercling = 180)
    cap_scale: float = 1.0


@dataclass
class Climber:
    mass_kg: float = 70.0
    finger_strength: float = 1.0  # multiplies caps of finger-limited holds (1.0 = average)
    hand_cap_bw: float = 1.2      # absolute cap per hand from arm strength, in body weights
    foot_cap_bw: float = 2.0


def wall_normal(overhang_deg: float) -> np.ndarray:
    """Outward wall normal. 0 = vertical; positive = overhanging (normal tilts down)."""
    a = np.radians(overhang_deg)
    return np.array([0.0, np.cos(a), -np.sin(a)])


def _cone_generators(contact: Contact, overhang_deg: float, edges: int = 8) -> tuple[np.ndarray, np.ndarray]:
    """Unit edge directions of a polyhedral cone, plus its axis, in the world frame."""
    h = contact.hold
    a = np.radians(overhang_deg)
    # Hold frame on the wall: u = sideways (x), v = up along the wall surface, w = wall normal.
    u, v, w = np.array([1.0, 0, 0]), np.array([0, np.sin(a), np.cos(a)]), wall_normal(overhang_deg)
    r = np.radians(contact.rotation_deg)  # rotate the hold in the wall plane
    u, v = np.cos(r) * u + np.sin(r) * v, -np.sin(r) * u + np.cos(r) * v
    ax = np.array(h.axis, float)
    axis = ax[0] * u + ax[2] * v + ax[1] * w
    axis /= np.linalg.norm(axis)
    t1 = u - axis * axis.dot(u)
    t1 /= np.linalg.norm(t1)
    t2 = np.cross(axis, t1)
    gens = []
    for k in range(edges):
        phi = 2 * np.pi * k / edges
        # Elliptic cone: different spread towards the wall-plane sideways and the normal axes.
        d = axis + np.tan(np.radians(h.half_lateral)) * np.cos(phi) * t1 + np.tan(np.radians(h.half_normal)) * np.sin(phi) * t2
        gens.append(d / np.linalg.norm(d))
    return np.array(gens), axis


def equilibrium(contacts: list[Contact], com: np.ndarray, climber: Climber, overhang_deg: float = 0.0,
                torques: tuple = ()) -> dict:
    """Minimise the worst load fraction t subject to static equilibrium.

    Returns feasible (t <= 1), t (max load / cap over contacts and joint torques; < 1 means margin),
    the forces and per-contact/per-joint load fractions. t is the 'effort' score; infeasible if
    no solution at all.

    torques: joint torque limits for a fixed pose, each {"name", "contact" (index into contacts or
    None), "a" (3-vector), "b", "limit"}: |a . f_contact + b| <= t * limit. The torque a joint must
    supply is linear in the contact force (a = axis x lever arm) plus a constant (gravity of the
    segments beyond it), so the problem stays a linear programme.
    """
    weight = climber.mass_kg * G
    if not contacts:
        return {"feasible": False, "t": np.inf, "status": "no contacts"}
    blocks, caps, axes = [], [], []
    for c in contacts:
        if c.hold.feet_only and c.limb in ("LH", "RH"):
            raise ValueError(f"{c.hold.name} is a foot-only hold")
        g, axis = _cone_generators(c, overhang_deg)
        blocks.append(g); axes.append(axis)
        limb_cap = (climber.hand_cap_bw if c.limb in ("LH", "RH") else climber.foot_cap_bw) * weight
        hold_cap = np.inf if c.hold.cap is None else c.hold.cap * weight * (climber.finger_strength if c.hold.finger else 1.0)
        caps.append(min(limb_cap, hold_cap) * c.cap_scale)
    n_gen = [len(b) for b in blocks]
    n = sum(n_gen) + 1  # cone weights lambda >= 0, then t
    # Equality: sum f = -m g ; sum (p - com) x f = 0
    A_eq = np.zeros((6, n)); b_eq = np.zeros(6)
    b_eq[:3] = [0, 0, weight]  # forces must cancel gravity (0, 0, -mg)
    col = 0
    for c, g in zip(contacts, blocks):
        r = np.asarray(c.position, float) - np.asarray(com, float)
        for e in g:
            A_eq[:3, col] = e
            A_eq[3:, col] = np.cross(r, e)
            col += 1
    # Load: axial component of each contact force <= t * cap
    A_ub, b_ub = [], []
    col = 0
    for g, axis, cap in zip(blocks, axes, caps):
        row = np.zeros(n)
        row[col:col + len(g)] = g @ axis
        row[-1] = -cap
        A_ub.append(row); b_ub.append(0.0)
        col += len(g)
    starts = np.cumsum([0] + n_gen[:-1])
    coefs = []
    for tq in torques:
        coef = np.zeros(n)
        if tq["contact"] is not None:
            s = starts[tq["contact"]]
            coef[s:s + n_gen[tq["contact"]]] = blocks[tq["contact"]] @ np.asarray(tq["a"], float)
        coefs.append(coef)
        for sign in (1, -1):
            row = sign * coef
            row[-1] = -tq["limit"]
            A_ub.append(row); b_ub.append(-sign * tq["b"])
    cost = np.zeros(n); cost[-1] = 1.0
    res = linprog(cost, A_ub=np.array(A_ub), b_ub=b_ub, A_eq=A_eq, b_eq=b_eq,
                  bounds=[(0, None)] * n, method="highs")
    if res.status != 0:
        return {"feasible": False, "t": np.inf, "status": res.message}
    lam, t = res.x[:-1], res.x[-1]
    forces, loads, col = {}, {}, 0
    for c, g, axis, cap in zip(contacts, blocks, axes, caps):
        f = lam[col:col + len(g)] @ g
        forces[c.limb] = f
        loads[c.limb] = float(f @ axis / cap) if np.isfinite(cap) else 0.0
        col += len(g)
    for tq, coef in zip(torques, coefs):
        loads[tq["name"]] = float(abs(coef @ res.x + tq["b"]) / tq["limit"])
    return {"feasible": bool(t <= 1 + 1e-9), "t": float(t), "forces": forces, "loads": loads, "status": "ok",
            "limiting": max(loads, key=loads.get)}
