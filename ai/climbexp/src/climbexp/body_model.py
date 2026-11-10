"""Articulated climber for the v2 judge: rigid trunk + 2-link limbs placed on their holds by IK.

Wall-local frame as in synth.py: u right, v up the wall surface, n out of the wall.
Free variables q (10): pelvis centre (u, v, n), trunk roll/pitch/yaw, and one swivel angle per
limb (which way the elbow/knee points around the root-to-end line; 0 = away from the wall).
With the hand/foot fixed on its hold, the elbow/knee bend follows from the root-end distance.

Segment masses and CM fractions: de Leva (1996) male, as in com.py; hands and feet are lumped
at the limb end. Lengths: Drillis and Contini fractions of height (synth.Body).
"""
import numpy as np

LIMBS = ("LH", "RH", "LF", "RF")
# Mass fractions: head, trunk, upper arm, forearm+hand, thigh, shank+foot (sum = 1 with both sides).
MASS = {"head": 0.0694, "trunk": 0.4346, "upper": 0.0271, "lower_arm": 0.0223, "thigh": 0.1416, "lower_leg": 0.0570}
# CM position along the segment from its proximal joint (hand/foot lumped at the end).
CM_FRAC = {"upper": 0.5772, "lower_arm": 0.606, "thigh": 0.4095, "lower_leg": 0.574}
MAX_BEND = np.radians(150)  # elbow and knee flexion limit


def limb_lengths(body, limb: str) -> tuple[float, float]:
    """(proximal, distal) link lengths: arm shoulder-elbow-grip, leg hip-knee-ball of foot."""
    if limb[1] == "H":
        return 0.55 * body.arm, 0.45 * body.arm
    return 0.49 * body.leg, 0.51 * body.leg


def _rot(roll: float, pitch: float, yaw: float) -> np.ndarray:
    """Trunk axes as columns (side, up, out). roll: about out, pitch: about side (+ = top away
    from the wall), yaw: about up (turning the hips side-on)."""
    cr, sr, cp, sp, cy, sy = np.cos(roll), np.sin(roll), np.cos(pitch), np.sin(pitch), np.cos(yaw), np.sin(yaw)
    r_out = np.array([[cr, -sr, 0], [sr, cr, 0], [0, 0, 1]])
    r_side = np.array([[1, 0, 0], [0, cp, -sp], [0, sp, cp]])
    r_up = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
    return r_out @ r_side @ r_up


def _knee(root, end, l1, l2, swivel):
    """Middle joint of a 2-link chain from root to end; None when the end is out of reach."""
    axis = end - root
    d = np.linalg.norm(axis)
    if d < 1e-9 or d > l1 + l2:
        return None, d
    axis = axis / d
    x = (l1 ** 2 - l2 ** 2 + d ** 2) / (2 * d)
    rho = np.sqrt(max(l1 ** 2 - x ** 2, 0.0))
    ref = np.array([0.0, 0.0, 1.0]) - axis[2] * axis  # away from the wall, perpendicular to the limb
    if np.linalg.norm(ref) < 1e-6:
        ref = np.array([1.0, 0.0, 0.0]) - axis[0] * axis
    b0 = ref / np.linalg.norm(ref)
    b1 = np.cross(axis, b0)
    return root + x * axis + rho * (np.cos(swivel) * b0 + np.sin(swivel) * b1), d


def pose(body, q: np.ndarray, ends: dict, down: np.ndarray) -> dict:
    """Joint positions, segment CMs and whole-body CM for pose q.

    ends: limb -> end point on its hold (wall-local) or None for a free limb, which hangs straight
    along `down` (gravity in wall-local coordinates).
    """
    pelvis, R = q[:3], _rot(*q[3:6])
    side, up = R[:, 0], R[:, 1]
    sh = pelvis + body.torso * up
    roots = {"LH": sh - side * body.shoulder_w / 2, "RH": sh + side * body.shoulder_w / 2,
             "LF": pelvis - side * body.hip_w / 2, "RF": pelvis + side * body.hip_w / 2}
    out = {"pelvis": pelvis, "R": R, "shoulder_c": sh, "roots": roots, "mids": {}, "ends": {}, "dist": {}, "segments": []}
    segs = [(MASS["trunk"], sh + 0.4486 * (pelvis - sh)), (MASS["head"], sh + 0.10 * body.height * up)]
    for i, limb in enumerate(LIMBS):
        l1, l2 = limb_lengths(body, limb)
        root, end = roots[limb], ends.get(limb)
        if end is None:
            mid, end, d = root + l1 * down, root + (l1 + l2) * down, l1 + l2
        else:
            mid, d = _knee(root, end, l1, l2, q[6 + i])
            if mid is None:  # out of reach: straight limb pointing at the hold (for residuals only)
                mid = root + (end - root) / max(d, 1e-9) * l1
        out["mids"][limb], out["ends"][limb], out["dist"][limb] = mid, end, d
        prox, dist_ = ("upper", "lower_arm") if limb[1] == "H" else ("thigh", "lower_leg")
        segs += [(MASS[prox], root + CM_FRAC[prox] * (mid - root), limb, "root"),
                 (MASS[dist_], mid + CM_FRAC[dist_] * (end - mid), limb, "mid")]
    out["segments"] = segs
    out["com"] = sum(s[0] * s[1] for s in segs) / sum(s[0] for s in segs)
    return out


def residuals(body, q: np.ndarray, ends: dict, down: np.ndarray) -> tuple[np.ndarray, np.ndarray, dict]:
    """(hard violations, soft preferences, pose). Hard ones must all be ~0 for a valid pose:
    reach (too far / too bent), hip range, elbows and knees, pelvis and chest in front of the wall."""
    p = pose(body, q, ends, down)
    R = p["R"]
    hard = {}
    for limb in LIMBS:
        if ends.get(limb) is None:
            continue
        l1, l2 = limb_lengths(body, limb)
        d_min = np.sqrt(l1 ** 2 + l2 ** 2 - 2 * l1 * l2 * np.cos(np.pi - MAX_BEND))
        d = p["dist"][limb]
        hard[f"reach_{limb}"] = max(0.0, d - 0.999 * (l1 + l2)) + max(0.0, d_min - d)
        hard[f"wall_{limb}"] = max(0.0, 0.03 - p["mids"][limb][2])
        if limb[1] == "F":
            thigh = p["mids"][limb] - p["roots"][limb]
            thigh = thigh / np.linalg.norm(thigh)
            down_t = -R[:, 1]
            flex = np.arccos(np.clip(thigh @ down_t, -1, 1))
            lateral = thigh @ R[:, 0] * (1 if limb == "RF" else -1)
            abd = np.arctan2(max(lateral, 0.0), max(thigh @ down_t, 1e-6))
            hard[f"hip_flex_{limb}"] = max(0.0, flex - np.radians(body.hip_flex_deg))
            hard[f"hip_abd_{limb}"] = max(0.0, abd - np.radians(body.hip_abd_deg))
    hard["wall_pelvis"] = max(0.0, body.hip_wall_min - p["pelvis"][2])
    hard["wall_chest"] = max(0.0, 0.12 - p["shoulder_c"][2])
    on = [e for e in ends.values() if e is not None]
    support_u = np.mean([e[0] for e in on])
    soft = np.array([0.5 * p["com"][2], 0.3 * (p["com"][0] - support_u), *(0.05 * q[3:])])
    return np.array(list(hard.values())), soft, {"pose": p, "names": list(hard)}
