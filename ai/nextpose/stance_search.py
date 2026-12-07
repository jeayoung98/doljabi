"""One problem, one climber, one current stance → every hold each limb can reach, every candidate stance,
and whether each stance is physically possible (kinematics + 2-D static equilibrium with per-hold coefficients).

usage: stance_search.py <analysis_dir> <problem> --person P3 --stance LH=G01-H07,RH=G01-H21,RF=G01-H41
       stance_search.py <analysis_dir> <problem> --from-failure IMG_0485     (stance = failure state in failures/<video>.json)
       stance_search.py --demo                                               (self-check on a synthetic wall)
options: --coeffs <json>   per-hold coefficients (a template with every hold 'unknown' is written on first run: holds/<problem>_coeffs.json)
         --any-hold        hands/feet may use off-route holds too (default: route holds + volumes)
         --all-stances     also enumerate every combination of reachable holds over the four limbs (not just one-limb moves)
         --out <dir>       default <analysis_dir>/stance/<problem>
reads  holdmaps/<problem>.json (polygons, scale), inventory/climbers.csv (키·윙스팬·몸무게), inventory/groups/<problem>_wall.jpg
writes <out>/<stem>_moves.csv [, <stem>_stances.csv], <out>/<stem>_overlay.jpg; prints the funnel reachable → kinematic → static.

Coordinates: wall plane in cm, x right, y UP (image y is flipped). Hold = polygon centroid on the wall (z = 0); the pelvis
sits z_hip in front of the wall, so joint→hold distance is 3-D with that fixed offset.
Statics: wall-plane forces only. Each contact force lies in a wedge (direction + half-angle from the hold's coefficients)
and is capped at cap × body weight. margin = largest multiple of body weight the contacts hold in equilibrium
(sum of forces = weight, moment about the COM = 0), capped at 3. >= 1 means the stance can be held.
ponytail: no wall-normal friction, no joint torques, fixed pelvis-wall distance → upgrade = team judge v2 (IK + torque LP)
"""
import sys, os, csv, json, argparse, itertools, re
import numpy as np
from scipy.optimize import linprog

LIMBS = ["LH", "RH", "LF", "RF"]
# force the hold can give the climber, wall plane: dir_deg 90 = up (grabbed from the top / stood on), 0 = right, 270 = down
DEFAULT_BY_TYPE = {  # half_angle = wedge half-width (deg), cap in body weights (in-plane), pull = how hard the hand can pull the body
    "jug":    dict(dir_deg=90, half_angle=60, cap=1.0, pull=1.0), "crimp":  dict(dir_deg=90, half_angle=25, cap=0.6, pull=0.5),   # TOWARD the wall (body weights)
    "pinch":  dict(dir_deg=90, half_angle=70, cap=0.6, pull=0.6), "sloper": dict(dir_deg=90, half_angle=30, cap=0.4, pull=0.15),  # slopers barely pull in
    "pocket": dict(dir_deg=90, half_angle=35, cap=0.45, pull=0.4), "volume": dict(dir_deg=90, half_angle=35, cap=0.5, pull=0.2),
    "chip":   dict(dir_deg=90, half_angle=30, cap=0.3, pull=0.1),   # small foot chip
    "unknown": dict(dir_deg=90, half_angle=60, cap=1.0, pull=1.0)}   # unknown is judged like a jug and flagged in the output. in-plane values: team synth v1.2; pull: estimates
FOOT = dict(dir_deg=90, half_angle=30, cap=1.5, normal=1.0)         # any hold under a foot: push up (friction wedge); the wall pushes the foot OUT up to `normal` × the downward load
HAND_PUSH = 0.3                                                      # a hand can also push the body away from the wall, up to this × body weight
# 8-direction capacities from the hold model (holds/<G>_coeffs.json "pull8"/"push8": 8 values for the force the hold gives the body at
# 0,45,...,315 deg; 0 = right, 90 = up). pull = the limb hooks the hold (can also pull the body toward the wall), push = the limb presses
# (can also push the body away). Values are 0..1 → × CAP_BW body weights. When present they replace the wedge for that hold.
DIR8 = np.arange(0, 360, 45); CAP_BW = 1.0; FOOT8 = 3.0              # a foot on an 8-direction hold uses its push8 × FOOT8 (feet press harder than hands; 3.0 calibrated 10/28 on the 16 real moves — the hold model's chip push8 is ~0.2)
# joint torque limits (N·m, static, adult; order of magnitude from isometric strength tables — tune with measurements). In the LP the
# contact force's moment about the limb's root (shoulder/hip) and middle joint (elbow/knee) is bounded: in-plane force × in-plane lever,
# and the wall-normal force × in-plane lever, each as a box (ponytail: the two moment components are bounded separately, not as a vector)
TORQUE = dict(shoulder=135.0, elbow=105.0, hip=330.0, knee=270.0)   # = 1.5 × (90, 70, 220, 180) isometric table values; the 1.5 is calibrated 10/28 so 13/16 real transitions pass
TORQUE_KGF_CM = 100.0 / 9.81   # N·m → kgf·cm (forces are in kgf: W = body mass)
# ponytail: body ratios — torso .337 from the team's MediaPipe measurement, the rest Drillis & Contini / round numbers
RATIO = dict(torso=0.337, shoulder_half=0.129, hip_half=0.095, leg=0.55, z_hip=18.0)   # z_hip in cm
REACH = dict(min=0.15, max=0.97)                           # usable fraction of a straight limb (real hands sit as close as 0.26·arm to the shoulder)
LIMIT = dict(foot_above_hip=0.30, hand_below_hip=0.30,     # × leg / × arm, wall-plane y. foot_above_hip 0.60 → 0.30 (10/28): a foot at hand/hip height is a mantle, not a climbing stance
             feet_below_hands=True,                         # a foot's hold top must stay below every hand's hold (10/28)
             hip_flex_max=130, hip_abd_max=65, hip_add_max=25, knee_min=25, elbow_min=20)   # degrees, from the 3-D joint model below
# limb segments as shares of the whole limb (Drillis & Contini): upper / lower (lower includes hand or foot)
ARM_SPLIT, LEG_SPLIT = (0.186 / 0.44, 0.254 / 0.44), (0.245 / 0.55, 0.305 / 0.55)
# where the middle joint bends, in body axes (side = outward, n = away from the wall, up = along the trunk).
# knees mostly stick out from the wall; elbows go out, down and away from the wall. ponytail: fixed preference, not optimised
BEND = {"H": dict(side=0.25, n=0.6, up=-1.0), "F": dict(side=0.35, n=1.0, up=0.0)}
GRID = dict(step=5.0, leans=(-25, -12, 0, 12, 25), static_samples=40, max_stances=4000)
MASS = dict(trunk=0.504, arm=0.049, leg=0.199)             # de Leva, head folded into the trunk
S_MAX = 5.0                                                  # load-factor cap (was 3.0; raised 10/28 so margins spread instead of saturating)
# contact normal rule (10/28): the reaction force on the body lies within the half-space of the hold outline's OUTWARD normal at the
# contact point (plus friction / finger wrap): a jug lip pushes you up, a side pull pushes you sideways, the lower edge of a volume
# pushes you down. Columns whose direction u has u·n below this are given zero capacity. hand: fingers wrap → wider.
NORMAL_TOL = dict(pull=-0.3, push=0.5)   # hooking (fingers wrap the edge): within ~107° of the normal; pressing (friction only): within 60°
# grip edges (10/29): with the hold model's marked edges (holdmap 'used_edges': hook = 걸림면, friction = 마찰면) a limb may only load
# those edges — a touch elsewhere on the outline is not a grip. Side rule: a hook is taken from the far side of its outward normal (hang
# below a lip, pull a side-pull toward you), a friction face is pressed from the normal's side. GRIP_TOL = cos tolerance
GRIP_TOL = 0.2
# hand grip choice (10/29 v9): the nearest usable point made hands press the near/under side of holds (56/88 hand contacts on the v8
# sheet faced down or sideways). Usable now = a hook edge from its far side, or a friction face that faces UP (palm over a sloper top,
# from below or above); sides and undersides of friction faces are no hand grip. Among the usable points within reach: the one where
# the hold model's own pull8/push8 give the most UPWARD force (grip_up, set by coeff_table; normal n_y without coefficients), near-ties
# (10 %) → a hook edge, then the nearest. "Hook first" taken literally broke 2 real G16 moves: H08's only hook edges face down-right.
HAND_FRIC_NY = 0.3
# foot friction (10/29 v9): the in-plane force of a foot on an 8-direction hold must stay inside a friction cone about the contact
# normal, |tangential| ≤ FOOT_MU × normal (was only the ±60° direction gate ≈ μ 1.0–1.7, so a foot far from under the COM held anyway).
FOOT_MU = 0.7   # ≈ ±35°, rubber on resin; ponytail: one μ for every hold, calibrate with the label sheet
# transition dynamics (10/28): a one-hand move with both feet on one side yaws the body (barn door). A quick move tolerates a residual
# yaw moment (My, kgf·cm) — calibrated on the real hand moves by calib_yaw.py; 0 = strict statics.
DYN = dict(yaw=500.0)   # 500 kgf·cm ≈ 49 N·m: calibrated 10/28 (calib_yaw.py); with it 13/16 real transitions pass, strict statics only 5/16
# smear / flag (10/28): a foot that is on no hold can press the blank wall below the hip: normal push ≤ SMEAR["cap"]×BW, in-plane force
# by friction only (≤ mu × normal). One position (ponytail: straight below the hip at `drop` × leg; sample positions if it matters)
SMEAR = dict(mu=0.6, cap=1.0, drop=0.5)
# wall angle (10/28): overhang_deg > 0 tilts gravity out of the wall plane — a share sin(θ) of the weight pulls the body away from the wall,
# so the hands must pull in and feet alone can never hold. load_holds reads holdmaps/<G>.json 'overhang_deg' into this when present.
WALL = dict(overhang_deg=0.0)


# ---------------------------------------------------------------- inputs
def grip_from(s):
    """climbers.csv '악력(선택)': 'L45/R47', '45/47' or '45' (kgf, dynamometer) → {'LH': kgf, 'RH': kgf}; blank → None (hands fall back to CAP_BW × weight)"""
    v = [float(x) for x in re.findall(r"[\d.]+", str(s or ""))]
    return None if not v else dict(LH=v[0], RH=v[-1])


def body_from(height, wingspan, weight, grip=None):
    h = float(height)
    return dict(height=h, weight=float(weight), torso=RATIO["torso"] * h, shoulder_half=RATIO["shoulder_half"] * h,
                hip_half=RATIO["hip_half"] * h, arm=(float(wingspan) - 2 * RATIO["shoulder_half"] * h) / 2,
                leg=RATIO["leg"] * h, z_hip=RATIO["z_hip"], grip=grip_from(grip))


def body_row(cl):
    """climbers.csv row → body (height, wingspan, weight, grip strength if the row has one)"""
    return body_from(cl["키(cm)"], cl["윙스팬(cm)"], cl["몸무게(kg)"], cl.get("악력(선택)"))


def densify(poly, step=3.0):
    """polygon (K,2) cm → boundary points every `step` cm (the contact can be anywhere on the outline, e.g. a foot on a volume's top edge)"""
    out = []
    for p, q in zip(poly, np.roll(poly, -1, axis=0)):
        n = max(1, int(np.hypot(*(q - p)) // step)); out += [p + (q - p) * k / n for k in range(n)]
    return np.array(out)


def load_holds(hm):
    """holdmap json → {id: dict(x, y [cm, y up, outline mean], y_top, pts [outline, cm], kind, route, poly_px)}"""
    W, H, s = hm["frameW"], hm["frameH"], hm["scale"]; a, b = s["a"], s["b"]
    if "overhang_deg" in hm: WALL["overhang_deg"] = float(hm["overhang_deg"])
    to_cm = lambda p: np.stack([(p[:, 0] - W / 2) * (a + b * p[:, 1]), a * (H - p[:, 1]) + b * (H * H - p[:, 1] ** 2) / 2], 1)
    out = {}
    for h in hm["holds"]:
        pts = np.array(h["polygon"] or [[(h["bbox"][0] + h["bbox"][2]) / 2, (h["bbox"][1] + h["bbox"][3]) / 2]], float) * [W, H]
        cm = to_cm(pts); cx, cy = cm.mean(0)   # ponytail: mean of vertices, not the shoelace centroid
        dp = densify(cm) if len(cm) > 2 else cm
        out[h["id"]] = dict(x=float(cx), y=float(cy), y_top=float(cm[:, 1].max()), pts=dp, nrm=outline_normals(dp) if len(dp) > 2 else None,
                            kind=h.get("kind", "hold"), route=bool(h.get("is_route")) or h.get("kind") == "volume", poly_px=pts, grip=grip_edges(h.get("used_edges"), to_cm, W, H, cm.mean(0)))
    return out


def grip_edges(edges, to_cm, W, H, centre):
    """the hold model's marked grip edges (holdmap 'used_edges', 10/26 format) → (P (M,2) cm points every 3 cm along them, N (M,2) outward
    normals, K (M,) 1 = hook edge / 0 = friction edge), or None when the hold has no marks (10/20 problems → whole outline)"""
    P, N, K = [], [], []
    for e in edges or []:
        a, b = to_cm(np.array(e["polygon"], float) * [W, H]); t = b - a; L = np.hypot(*t)
        if L < 1e-6: continue
        n = np.array([t[1], -t[0]]) / L
        if ((a + b) / 2 - centre) @ n < 0: n = -n
        m = max(2, int(L // 3) + 1); P += list(np.linspace(a, b, m)); N += [n] * m; K += [1 if e.get("kind") == "hook" else 0] * m
    return (np.array(P), np.array(N), np.array(K)) if P else None


def grip_pts(hold, kind):
    """where a limb may load the hold: (P, N, K). Marked holds: hands = every marked edge, feet = marked edges facing up (n_y ≥ 0.3, else all).
    Unmarked holds: hands = whole outline (K None → no side rule), feet = the top face of the outline. A touch elsewhere is not a grip (10/29)"""
    g = hold.get("grip")
    if g is not None:
        P, N, K = g
        if kind == "F" and (N[:, 1] >= 0.3).any(): top = N[:, 1] >= 0.3; return P[top], N[top], K[top]
        return P, N, K
    P, N = hold["pts"], hold.get("nrm")
    if kind == "F" and N is not None and (N[:, 1] >= 0.3).any(): top = N[:, 1] >= 0.3; return P[top], N[top], None
    return P, N, None


def grip_nearest(hold, j, kind, L=None):
    """grip point of `hold` for each joint position j (N,2). Feet / unmarked: the nearest usable point (feet from the normal's side;
    unmarked hand holds: no rule). Marked hand holds: a hook edge taken from the far side of its outward normal (hang below a lip, pull a
    side-pull toward you) or a friction face facing up (n_y ≥ HAND_FRIC_NY), within reach L if any; among them the most
    upward-capacity point (grip_up), near-ties → hook, then nearest. cos tolerance GRIP_TOL. No usable point → the nearest one, side False.
    → points (N,2), distance (N,), normals (N,2) or None, hook flags (N,) or None, side ok (N,) bool"""
    P, N, K = grip_pts(hold, kind); d = np.hypot(j[:, None, 0] - P[None, :, 0], j[:, None, 1] - P[None, :, 1]); n = len(j)
    if N is None or (kind == "H" and K is None): k = d.argmin(1); side = np.ones(n, bool)
    else:
        v = j[:, None, :] - P[None]; cos = (v * N[None]).sum(2) / np.maximum(d, 1e-9)
        if kind == "F" or K is None: ok = cos >= -GRIP_TOL
        else:
            hook = (K[None] == 1) & (cos <= GRIP_TOL); fric = (K[None] == 0) & (N[None, :, 1] >= HAND_FRIC_NY)
            reach = np.ones_like(d, bool) if L is None else (d >= REACH["min"] * L) & (d <= REACH["max"] * L)
            use = hook | fric; ur = use & reach; ok = np.where(ur.any(1)[:, None], ur, use)
            U = hold.get("grip_up"); U = N[:, 1] if U is None else U
            u = np.where(ok, U[None], -9.0); um = u.max(1, keepdims=True); ok &= u >= um - np.maximum(0.1 * np.abs(um), 0.02)
            hk = ok & (K[None] == 1); ok = np.where(hk.any(1)[:, None], hk, ok)
        side = ok.any(1); k = np.where(side, np.where(ok, d, np.inf).argmin(1), d.argmin(1))
    return P[k], d[np.arange(n), k], (N[k] if N is not None else None), (K[k] if K is not None else None), side


def outline_normals(pts):
    """outward unit normal at each densified outline point (tangent from the neighbours, flipped to point away from the outline mean)"""
    t = np.roll(pts, -1, 0) - np.roll(pts, 1, 0); n = np.stack([t[:, 1], -t[:, 0]], 1); n /= np.maximum(np.linalg.norm(n, axis=1), 1e-9)[:, None]
    flip = ((pts - pts.mean(0)) * n).sum(1) < 0; n[flip] *= -1
    return n


def contact_point(hold, j, kind, L=None):
    """where the limb actually loads the hold, from joint position j (2,), among the hold's grip points (grip_pts). Hands: a hook edge
    whose outward normal points along the arm away from the shoulder (the lip you hang from, the side you pull, the underside you
    undercling) or a friction face whose normal points back toward the shoulder (the surface you press); feet stand on a top face.
    Restricted to points within reach L. → (point (2,), normal (2,) or None, hook flag or None)"""
    P, N, K = grip_pts(hold, kind)
    if N is None: return P[0], None, None
    if kind == "H" and K is not None:   # marked hand hold: the same rule as the kinematics (grip_nearest), so reach, drawing and statics agree
        p, _, n, k, _ = grip_nearest(hold, np.asarray(j, float)[None], "H", L); return p[0], n[0], int(k[0])
    d = np.linalg.norm(P - j, axis=1); ok = d <= (REACH["max"] * L if L else np.inf)
    if not ok.any(): ok = d <= d.min() + 1e-6
    if kind == "H":
        u = (P - j) / np.maximum(d, 1e-9)[:, None]; score = (N * u).sum(1)
        if K is not None: score = np.where(K == 1, score, -score)   # friction face: press it from the normal side
        score[~ok] = -9; k = int(np.argmax(score)); best = score[k]; near = np.where(ok & (score >= best - 0.15), d, np.inf); k = int(np.argmin(near))   # among the good edges, the closest
    else:
        top = ok & (N[:, 1] >= 0.3); k = int(np.argmin(np.where(top, d, np.inf))) if top.any() else int(np.argmin(np.where(ok, d, np.inf)))
    return P[k], N[k], (int(K[k]) if K is not None else None)


def hand_options(hold, j, L):
    """alternative grip points of a marked hand hold for the statics (10/29 v9): the nearest hook edge, the hook edge and the up-facing
    friction face with the most upward capacity (grip_up), all usable (side rule) and within reach. No single rule fit the real G16
    moves (LF→H13's 3-point hang needs the nearest hook of H07/H08, LH→H07's needs H08's friction top) → the LP picks.
    → [(x, y, normal)] or None (unmarked hold / one option)"""
    P, N, K = grip_pts(hold, "H")
    if K is None or N is None or L is None: return None
    j = np.asarray(j, float); d = np.linalg.norm(P - j, axis=1); cos = ((j - P) * N).sum(1) / np.maximum(d, 1e-9)
    U = hold.get("grip_up"); U = N[:, 1] if U is None else U; reach = (d >= REACH["min"] * L) & (d <= REACH["max"] * L)
    hook = (K == 1) & (cos <= GRIP_TOL) & reach; fric = (K == 0) & (N[:, 1] >= HAND_FRIC_NY) & reach
    ks = []
    if hook.any(): ks += [int(np.flatnonzero(hook)[np.argmin(d[hook])]), int(np.flatnonzero(hook)[np.argmax(U[hook])])]
    if fric.any(): ks.append(int(np.flatnonzero(fric)[np.argmax(U[fric])]))
    ks = list(dict.fromkeys(ks))
    return [(float(P[k][0]), float(P[k][1]), N[k]) for k in ks] if len(ks) > 1 else None


def coeff_table(path, holds):
    """per-hold coefficients; writes a template with every hold 'unknown' when the file does not exist yet"""
    if not os.path.exists(path):
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        json.dump({"_doc": "type: jug|crimp|pinch|sloper|pocket|volume|unknown. dir_deg = direction of the force the hold gives the "
                           "climber in the wall plane (90 up, 0 right, 270 down). half_angle, cap (x body weight) override the type default.",
                   "default_by_type": DEFAULT_BY_TYPE, "holds": {k: {"type": "unknown"} for k in holds}},
                  open(path, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
        print(f"[coeffs] template written: {path}  (all holds 'unknown' = judged like jugs)")
    c = json.load(open(path, encoding="utf-8"))
    by_type = {t: {**DEFAULT_BY_TYPE[t], **c.get("default_by_type", {}).get(t, {})} for t in DEFAULT_BY_TYPE}   # file overrides, code fills keys the file predates (e.g. pull)
    by_type.update({t: v for t, v in c.get("default_by_type", {}).items() if t not in by_type})
    table = {}
    for k in holds:
        e = c.get("holds", {}).get(k, {}); t = e.get("type", "unknown")
        table[k] = {**by_type.get(t, by_type["unknown"]), **{x: e[x] for x in ("dir_deg", "half_angle", "cap", "pull", "pull8", "push8") if x in e}, "type": t}
        g = holds[k].get("grip") if isinstance(holds[k], dict) else None
        if g is not None and "pull8" in table[k] and "push8" in table[k]:   # per grip point: the most upward force a hand gets there (hand grip choice)
            N = g[1]; u = np.stack([np.cos(np.radians(DIR8)), np.sin(np.radians(DIR8))], 1); un = N @ u.T   # (M, 8) direction · normal
            cap = np.maximum(np.array(table[k]["pull8"])[None] * (un >= NORMAL_TOL["pull"]), np.array(table[k]["push8"])[None] * (un >= NORMAL_TOL["push"]))
            holds[k]["grip_up"] = (cap * np.clip(u[:, 1], 0, None)[None]).max(1)
    return table


# ---------------------------------------------------------------- kinematics (vectorised over a pelvis grid)
def make_grid(points, body):
    """pelvis samples (x, y, lean) covering ± leg around the given wall points"""
    P = np.array(points, float); L = body["leg"]
    X, Y, LN = np.meshgrid(np.arange(P[:, 0].min() - L, P[:, 0].max() + L, GRID["step"]),
                           np.arange(P[:, 1].min() - L, P[:, 1].max() + L, GRID["step"]), np.array(GRID["leans"], float), indexing="ij")
    return dict(x=X.ravel(), y=Y.ravel(), lean=LN.ravel())


def joints(body, g):
    """grid → joint positions, each (N, 2). lean deg in the wall plane, + = shoulders to the right"""
    r = np.radians(g["lean"]); up = np.stack([-np.sin(r), np.cos(r)], 1); right = np.stack([np.cos(r), np.sin(r)], 1)
    hip = np.stack([g["x"], g["y"]], 1); sh = hip + body["torso"] * up
    return {"LH": sh - body["shoulder_half"] * right, "RH": sh + body["shoulder_half"] * right,
            "LF": hip - body["hip_half"] * right, "RF": hip + body["hip_half"] * right, "hip": hip, "shoulder": sh, "lean": g["lean"]}


def nearest(hold, j):
    """nearest outline point of `hold` to each joint position j (N,2) → (N,2), and the planar distance (N,)"""
    d = np.hypot(j[:, None, 0] - hold["pts"][None, :, 0], j[:, None, 1] - hold["pts"][None, :, 1]); k = d.argmin(1)
    return hold["pts"][k], d[np.arange(len(j)), k]


def ik3(R, E, L1, L2, pref):
    """two-link IK in 3-D, vectorised: roots R (N,3), ends E (N,3), lengths L1/L2, preferred bend direction pref (N,3)
    → middle joint (N,3) and the joint angle between the two segments (N,) in degrees (180 = straight)"""
    v = E - R; d = np.linalg.norm(v, axis=1); dc = np.clip(d, abs(L1 - L2) + 1e-6, L1 + L2 - 1e-6); u = v / np.maximum(d, 1e-6)[:, None]
    a = (L1 * L1 - L2 * L2 + dc * dc) / (2 * dc); h = np.sqrt(np.maximum(L1 * L1 - a * a, 0.0))
    b = pref - (pref * u).sum(1)[:, None] * u; nb = np.linalg.norm(b, axis=1); b = np.where(nb[:, None] > 1e-6, b / np.maximum(nb, 1e-6)[:, None], np.array([0, 0, 1.0]))
    mid = R + a[:, None] * u + h[:, None] * b
    ang = np.degrees(np.arccos(np.clip((L1 * L1 + L2 * L2 - dc * dc) / (2 * L1 * L2), -1, 1)))
    return mid, ang


def limb_geom(body, J, limb, hold, end=None):
    """3-D limb for every pelvis sample: root (N,3), end on the wall (N,3), middle joint (N,3), joint angle (N,),
    hip flexion / abduction (N,) for legs (nan for arms). Axes: up = trunk, side = outward from the body midline, n = away from the wall"""
    L = body["arm"] if limb[1] == "H" else body["leg"]; s1, s2 = ARM_SPLIT if limb[1] == "H" else LEG_SPLIT
    r = np.radians(J["lean"]); up = np.stack([-np.sin(r), np.cos(r), np.zeros_like(r)], 1); right = np.stack([np.cos(r), np.sin(r), np.zeros_like(r)], 1)
    side = right * (1 if limb[0] == "R" else -1); n = np.array([0, 0, 1.0])
    R = np.c_[J[limb], np.full(len(r), body["z_hip"])]; end2, _, nrm, hook, usable = grip_nearest(hold, J[limb], limb[1], L)
    if end is not None: end2 = np.broadcast_to(np.asarray(end, float), end2.shape)   # a given contact point (chosen_grips: where the statics loads it)
    E = np.c_[end2, np.zeros(len(r))]
    w = BEND[limb[1]]; pref = w["side"] * side + w["n"] * n + w["up"] * up
    mid, ang = ik3(R, E, s1 * L, s2 * L, pref)
    if limb[1] == "F":
        t = (mid - R) / (s1 * L); flex = np.degrees(np.arccos(np.clip(-(t * up).sum(1), -1, 1)))   # 0 = thigh straight down the trunk
        abd = np.degrees(np.arcsin(np.clip((t * side).sum(1), -1, 1)))                                # + outward, − crossing the midline
    else: flex = abd = np.full(len(r), np.nan)
    return dict(root=R, end=E, mid=mid, angle=ang, flex=flex, abd=abd, d=np.linalg.norm(E - R, axis=1), L=L, nrm=nrm, hook=hook, side=usable)


def grip_side_ok(g, J, limb):
    """(N,) bool: the limb has a grip point it can take from the right side (see grip_nearest)"""
    return g["side"]


def limb_ok(body, J, limb, hold):
    """(N,) bool: from each pelvis sample, can `limb` be placed on `hold`: reach, wall-plane limits, then the 3-D joint limits"""
    g = limb_geom(body, J, limb, hold); L = g["L"]
    ok = (g["d"] >= REACH["min"] * L) & (g["d"] <= REACH["max"] * L) & grip_side_ok(g, J, limb)
    if limb[1] == "F":
        ok &= hold["y_top"] <= J["hip"][:, 1] + LIMIT["foot_above_hip"] * body["leg"]
        ok &= (g["angle"] >= LIMIT["knee_min"]) & (g["flex"] <= LIMIT["hip_flex_max"]) & (g["abd"] <= LIMIT["hip_abd_max"]) & (g["abd"] >= -LIMIT["hip_add_max"])
    else:
        ok &= hold["y"] >= J["hip"][:, 1] - LIMIT["hand_below_hip"] * body["arm"]
        ok &= g["angle"] >= LIMIT["elbow_min"]
    return ok


def feasible(stance, holds, body, J):
    """(N,) bool: pelvis samples from which every assigned limb reaches its hold"""
    m = np.ones(len(J["hip"]), bool)
    for l, h in stance.items():
        if h: m &= limb_ok(body, J, l, holds[h])
    if LIMIT.get("feet_below_hands") and m.any():   # per sample, on the CONTACT points (a long hold can be a hand hold at its top and a foot hold at its bottom)
        ends = {l: grip_nearest(holds[h], J[l], l[1], body["arm"] if l[1] == "H" else body["leg"])[0][:, 1] for l, h in stance.items() if h}
        for f in ("LF", "RF"):
            for hd in ("LH", "RH"):
                if f in ends and hd in ends: m &= ends[f] <= ends[hd]
    return m


def geom_of(body, J, i, stance, holds):
    """{limb: (root_xy, mid_xy)} of pelvis sample i — shoulder/elbow for hands, hip/knee for feet (wall-plane), for the torque limits"""
    Jn = {k: v[i:i + 1] for k, v in J.items()}; out = {}
    for l, h in stance.items():
        if h: g = limb_geom(body, Jn, l, holds[h]); out[l] = (g["root"][0, :2], g["mid"][0, :2])
    return out


# ---------------------------------------------------------------- statics
def com(body, Ji, stance, holds):
    """COM (x, y, z) for one pelvis sample Ji = {joint: (2,)}; limb endpoints at their holds (z = 0), trunk at z_hip, free limbs hanging.
    ponytail: limbs are straight lines root→end for the mass midpoint"""
    trunk = (Ji["hip"] + Ji["shoulder"]) / 2 + 0.1 * (Ji["shoulder"] - Ji["hip"]); parts = [(MASS["trunk"], np.r_[trunk, body["z_hip"]])]
    for l in LIMBS:
        j = np.r_[Ji[l], body["z_hip"]]
        end = np.r_[holds[stance[l]]["x"], holds[stance[l]]["y"], 0.0] if stance.get(l) else j + (0, -0.5 * (body["arm"] if l[1] == "H" else body["leg"]), 0)
        parts.append((MASS["arm"] if l[1] == "H" else MASS["leg"], (j + end) / 2))
    return sum(m * p for m, p in parts) / sum(m for m, _ in parts)


def static_margin(contacts, c, W, yaw_slack=0.0, detail=False):
    """3-D statics, best over each hand's alternative grip points (12th contact element, from hand_options): the climber takes a marked
    hold where it holds best. No alternatives → one LP (_static_one)."""
    alts = [ct[11] if len(ct) > 11 and ct[11] else [None] for ct in contacts]
    if all(len(a) == 1 for a in alts): return _static_one(contacts, c, W, yaw_slack, detail)
    best = None
    for combo in itertools.product(*alts):
        cs = [ct if a is None else (a[0], a[1], *ct[2:9], a[2], *ct[10:]) for ct, a in zip(contacts, combo)]
        r = _static_one(cs, c, W, yaw_slack, detail); m = r[0] if detail else r
        if best is None or m > best[0]: best = (m, r)
    return best[1]


def _static_one(contacts, c, W, yaw_slack=0.0, detail=False):
    """3-D statics. contacts [(x, y, dir_deg, half_angle, cap, kind, pull)] on the wall (z = 0); COM c = (x, y, z) with z = distance
    in front of the wall. Per contact: in-plane force inside the wedge (a·edge1 + b·edge2, a,b ≥ 0, a+b ≤ cap·W) and a wall-normal
    force fz: a foot is pushed OUT by the wall (0 ≤ fz ≤ normal·(a+b)), a hand can pull the body IN (fz ≥ -pull·W) or push out (≤ HAND_PUSH·W).
    ΣF = (0, s·W, 0) and ΣM about the COM = 0 (three axes) → largest s. The COM sitting in front of the wall is what makes the
    hands necessary: feet alone cannot cancel the peel-off moment. 0 if no equilibrium."""
    if not contacts: return 0.0
    cx, cy, cz = c
    # per contact: in-plane columns (direction, cap, mode) + one fz column. wedge hold: 2 columns (edges). 8-direction hold: 16 columns
    cols, blocks = [], []   # cols: (ux, uy, cap, mode) ; blocks: (col indices, fz index, kind, pull_cap, push_scale)
    for x, y, d, ha, cap, kind, pull, dirs8, jts, nrm, *hc in contacts:
        hc = hc[0] if hc else None                                 # optional 11th element: hand capacity in kgf (smear / demo tuples omit it)
        start = len(cols)
        allowed = (lambda ux, uy, mode: 1.0) if nrm is None else (lambda ux, uy, mode: 1.0 if ux * nrm[0] + uy * nrm[1] >= NORMAL_TOL["push" if mode == "push" or kind == "F" else "pull"] else 0.0)   # contact normal rule
        if kind == "S":                                            # smear: friction in any direction, bounded by mu × normal push
            for ang in DIR8: cols.append((np.cos(np.radians(ang)), np.sin(np.radians(ang)), SMEAR["cap"] * W, "smear"))
            blocks.append((list(range(start, len(cols))), None, "S", None, None, (x - cx, y - cy), (x, y)))
        elif dirs8 is None:
            for ang in (d + ha, d - ha):
                ux, uy = np.cos(np.radians(ang)), np.sin(np.radians(ang)); cols.append((ux, uy, cap * W * allowed(ux, uy, "pull"), "wedge"))   # a 2-D wedge = cone of its two edges
            blocks.append((list(range(start, start + 2)), jts, kind, pull * W, HAND_PUSH * W, (x - cx, y - cy), (x, y)))
        else:
            pull8, push8 = dirs8
            for k, ang in enumerate(DIR8):
                ux, uy = np.cos(np.radians(ang)), np.sin(np.radians(ang))
                if kind == "H": cols.append((ux, uy, pull8[k] * (CAP_BW * W if hc is None else hc) * allowed(ux, uy, "pull"), "pull"))   # hand pull = pull8 × grip strength (kgf) when measured, else × body weight. ponytail: hand push8 and the wedge holds (G01–G15) stay × W
                cols.append((ux, uy, push8[k] * CAP_BW * W * (FOOT8 if kind == "F" else 1.0) * allowed(ux, uy, "push"), "push"))
            blocks.append((list(range(start, len(cols))), jts, kind, None, None, (x - cx, y - cy), (x, y)))
    nc = len(cols); nv = nc + len(blocks) + 3                      # + fz per contact + yaw slack (+/-) + s
    A_eq = np.zeros((6, nv)); A_ub, b_ub, bounds = [], [], []
    for j, (ux, uy, capj, mode) in enumerate(cols): bounds.append((0, capj))
    for bi, (idx, jts, kind, pull_cap, push_cap, (dx, dy), (x, y)) in enumerate(blocks):
        iz = nc + bi
        for j in idx:
            ux, uy, capj, mode = cols[j]
            A_eq[0, j] += ux; A_eq[1, j] += uy; A_eq[3, j] += cz * uy; A_eq[4, j] += -cz * ux; A_eq[5, j] += dx * uy - dy * ux
        A_eq[2, iz] += 1; A_eq[3, iz] += dy; A_eq[4, iz] += -dx      # ΣFz and the moments of the normal force
        for (jx, jy, tau) in (jts or []):                              # joint torque limits: |moment of the contact force about the joint| ≤ tau
            row = np.zeros(nv)
            for j in idx: ux, uy, _, _ = cols[j]; row[j] = (x - jx) * uy - (y - jy) * ux   # in-plane force → moment about the wall normal through the joint
            A_ub += [row, -row]; b_ub += [tau, tau]
            row = np.zeros(nv); row[iz] = np.hypot(x - jx, y - jy); A_ub += [row, -row]; b_ub += [tau, tau]   # normal force × in-plane lever
        if kind == "S":        # smear: Σ in-plane ≤ mu·fz, 0 ≤ fz ≤ cap
            row = np.zeros(nv); row[iz] = -SMEAR["mu"]
            for j in idx: row[j] = 1
            A_ub.append(row); b_ub.append(0.0); bounds.append((0, SMEAR["cap"] * W))
        elif pull_cap is None:   # 8-direction hold: fz ≥ -Σpull (hook pulls the body in), fz ≤ normal·Σpush (press pushes it out)
            nb = contacts[bi][9]
            if kind == "F" and nb is not None:   # foot friction cone (10/29 v9): ±tangential ≤ FOOT_MU × normal component, in the wall plane
                tx, ty = -nb[1], nb[0]
                for sg in (1.0, -1.0):
                    row = np.zeros(nv)
                    for j in idx: ux, uy = cols[j][0], cols[j][1]; row[j] = sg * (ux * tx + uy * ty) - FOOT_MU * (ux * nb[0] + uy * nb[1])
                    A_ub.append(row); b_ub.append(0.0)
            row = np.zeros(nv); row[iz] = -1
            for j in idx:
                if cols[j][3] == "pull": row[j] = -1
            A_ub.append(row); b_ub.append(0.0)
            row = np.zeros(nv); row[iz] = 1
            for j in idx:
                if cols[j][3] == "push": row[j] = -FOOT["normal"]
            A_ub.append(row); b_ub.append(0.0); bounds.append((None, None))
        else:                  # wedge hold
            if kind == "F":
                row = np.zeros(nv); row[iz] = 1
                for j in idx: row[j] = -FOOT["normal"]
                A_ub.append(row); b_ub.append(0.0); bounds.append((0, None))
            else: bounds.append((-pull_cap, push_cap))
    A_eq[4, nv - 3] = 1; A_eq[4, nv - 2] = -1; bounds += [(0, yaw_slack), (0, yaw_slack)]   # residual yaw moment a quick move tolerates (DYN["yaw"])
    th = np.radians(WALL["overhang_deg"]); A_eq[1, -1] = -W * np.cos(th); A_eq[2, -1] = W * np.sin(th); bounds.append((0, S_MAX))   # gravity in the wall frame: (0, -cos, +sin) × W
    cost = np.zeros(nv); cost[-1] = -1
    r = linprog(cost, A_ub=np.array(A_ub) if A_ub else None, b_ub=np.array(b_ub) if b_ub else None, A_eq=A_eq, b_eq=np.zeros(6), bounds=bounds, method="highs")
    if not detail: return float(r.x[-1]) if r.success else 0.0
    if not r.success: return 0.0, []
    forces = []   # per contact: (x, y, fx, fy, fz, kind, normal, torque use) in kgf; fz > 0 = wall pushes the body out, < 0 = limb pulls the body in
    for bi, (idx, jts, kind, *_rest, (x, y)) in enumerate(blocks):
        fx = sum(cols[j][0] * r.x[j] for j in idx); fy = sum(cols[j][1] * r.x[j] for j in idx); fz = r.x[nc + bi]
        tq = [(abs(sum(((x - jx) * cols[j][1] - (y - jy) * cols[j][0]) * r.x[j] for j in idx)) / tau, abs(np.hypot(x - jx, y - jy) * fz) / tau) for (jx, jy, tau) in (jts or [])]
        forces.append((x, y, float(fx), float(fy), float(fz), kind, contacts[bi][9] if len(contacts[bi]) > 9 else None, tq))
    return float(r.x[-1]), forces


def contacts_of(stance, holds, coeffs, Ji=None, geom=None, body=None):
    """[(x, y, dir, half_angle, cap, kind, pull, dirs8, joints, normal)]; contact point = contact_point() from the limb's joint when Ji is
    given (outline normal → direction rule in the LP), else the outline mean (no normal). joints = [(jx, jy, tau_kgf_cm), ...] from geom
    (geom_of) → torque limits; None = no torque limit"""
    out = []
    for l, h in stance.items():
        if h:
            k = FOOT if l[1] == "F" else coeffs[h]; nrm = hook = None
            if Ji is not None: (x, y), nrm, hook = contact_point(holds[h], Ji[l], l[1], body and (body["arm"] if l[1] == "H" else body["leg"]))
            else: x, y = holds[h]["x"], holds[h]["y"]
            d8 = (coeffs[h]["pull8"], coeffs[h]["push8"]) if "pull8" in coeffs[h] and "push8" in coeffs[h] else None   # 8-direction hold model, hands and feet
            # ponytail: pull8/push8 stay per hold even when the grip point is a friction face — the hold model already folds the face's
            # (small) pull quality into pull8; zeroing it made every sloper-only stance fall off the wall (no inward force at all, 10/29)
            jts = None
            if geom and l in geom:
                root, mid = geom[l]; tr, tm = (TORQUE["shoulder"], TORQUE["elbow"]) if l[1] == "H" else (TORQUE["hip"], TORQUE["knee"])
                jts = [(float(root[0]), float(root[1]), tr * TORQUE_KGF_CM), (float(mid[0]), float(mid[1]), tm * TORQUE_KGF_CM)]
            hc = body["grip"][l] if body and body.get("grip") and l[1] == "H" else None   # hand capacity in kgf (10/29: pull8 × grip strength, not × body weight)
            alts = hand_options(holds[h], Ji[l], body["arm"] if body else None) if (Ji is not None and l[1] == "H") else None
            out.append((float(x), float(y), k["dir_deg"], k["half_angle"], k["cap"], l[1], k.get("pull", 0.0), d8, jts, nrm, hc, alts))
    return out


def chosen_grips(stance, holds, coeffs, body, Jn, yaw_slack=0.0):
    """{limb: (x, y)} where the statics loads each assigned limb at pelvis sample 0 of Jn (the best grip combination, static_margin).
    Drawings use it so the skeleton shows the grip the margin was computed with (10/29 v10: the hand was drawn at the most-upward
    point while the LP had chosen H08's side-pull). {} when there is no equilibrium."""
    Ji = {k: v[0] for k, v in Jn.items() if k != "lean"}; cs = contacts_of(stance, holds, coeffs, Ji, geom_of(body, Jn, 0, stance, holds), body)
    if any(not stance.get(f) for f in ("LF", "RF")): cs.append((float(Ji["hip"][0]), float(Ji["hip"][1] - SMEAR["drop"] * body["leg"]), 90, 0, 0, "S", 0.0, None, None, None))
    m, fs = static_margin(cs, com(body, Ji, stance, holds), body["weight"], yaw_slack, detail=True)
    return {l: (f[0], f[1]) for l, f in zip([l for l, h in stance.items() if h], fs)} if m > 0 else {}


def grade(m): return "safe" if m >= 1.2 else "marginal" if m >= 1.0 else "impossible"


# pose prior (10/28): what real climbers' poses look like, measured on the corpus' 4-known stances by pose_prior.py and stored next to
# this file. Per limb: extension d/L, vertical offset of the hand/foot from its shoulder/hip dy/L (+ = above), outward offset dx/L;
# plus trunk lean. The old "least stretched" comfort picked squashed poses (pelvis at hand height, 16–52 cm off the real pelvis on G16)
# because climbers hang on nearly straight arms and bend the legs — the opposite of minimal stretch.
POSE_FEATS = ["ext", "dy", "dx"]
_PRIOR_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "pose_prior.json")
PRIOR = json.load(open(_PRIOR_PATH, encoding="utf-8")) if os.path.exists(_PRIOR_PATH) else None   # None → old stretch heuristic


def pose_features(stance, holds, body, J):
    """{'H': [[ext, dy, dx] per hand], 'F': [[...] per foot]} — each an (N,) array over the pelvis samples J. dx is outward (+) for both sides"""
    out = {"H": [], "F": []}
    for l, h in stance.items():
        if not h: continue
        g = limb_geom(body, J, l, holds[h]); v = g["end"][:, :2] - g["root"][:, :2]; sgn = 1.0 if l[0] == "R" else -1.0
        out[l[1]].append([g["d"] / g["L"], v[:, 1] / g["L"], sgn * v[:, 0] / g["L"]])
    return out


def pose_z(stance, holds, body, J):
    """(N,) summed squared z-scores under PRIOR (lower = more like a real stance), (N,) worst |z| of any feature"""
    f = pose_features(stance, holds, body, J); z2 = np.zeros(len(J["lean"])); zmax = np.zeros(len(J["lean"]))
    for k in ("H", "F"):
        for lf in f[k]:
            for name, v in zip(POSE_FEATS, lf):
                mu, sd = PRIOR[k][name]; z = (v - mu) / sd; z2 += z * z; zmax = np.maximum(zmax, np.abs(z))
    mu, sd = PRIOR["lean"]; z = (J["lean"] - mu) / sd; return z2 + z * z, np.maximum(zmax, np.abs(z))


def comfort(stance, holds, body, J, idx):
    """how natural each feasible pelvis sample is. With PRIOR: −Σz² of the limb/lean features vs real stances. Without: limbs not near
    full stretch, trunk not leaning (the 10/27 heuristic — kept as the fallback). Higher = more natural"""
    Js = {k: v[idx] for k, v in J.items()}
    if PRIOR: return -pose_z(stance, holds, body, Js)[0]
    c = -0.2 * (Js["lean"] / 25.0) ** 2
    for l, h in stance.items():
        if h: g = limb_geom(body, Js, l, holds[h]); c = c - (g["d"] / g["L"]) ** 2
    return c


def judge(stance, holds, body, coeffs, J, statics=True, yaw_slack=0.0):
    """kinematic + static check of one stance; static = best over the GRID['static_samples'] most COMFORTABLE feasible pelvises
    (10/28: was evenly sampled — "some pelvis holds" became "a natural pelvis holds").
    statics=False (a limb of the start stance is unknown, so contacts are incomplete) → kinematics only, margin None"""
    idx = np.flatnonzero(feasible(stance, holds, body, J))
    if len(idx) and PRIOR and PRIOR.get("zmax"):   # a pelvis no real climber would use (any feature beyond zmax σ) is not a stance
        idx = idx[pose_z(stance, holds, body, {k: v[idx] for k, v in J.items()})[1] <= PRIOR["zmax"]]
    if not len(idx): return dict(kin=False, margin=0.0, pelvis=None, com=None)
    if not statics: i = idx[len(idx) // 2]; return dict(kin=True, margin=None, pelvis=(round(float(J["hip"][i, 0]), 1), round(float(J["hip"][i, 1]), 1), float(J["lean"][i])), com=None)
    best = (0.0, None, None); natural = None; order = idx[np.argsort(-comfort(stance, holds, body, J, idx))][: GRID["static_samples"]]
    free_foot = [l for l in ("LF", "RF") if not stance.get(l)]
    for i in order:
        Ji = {k: v[i] for k, v in J.items() if k != "lean"}; c = com(body, Ji, stance, holds); cs = contacts_of(stance, holds, coeffs, Ji, geom_of(body, J, i, stance, holds), body)
        if free_foot: cs.append((float(Ji["hip"][0]), float(Ji["hip"][1] - SMEAR["drop"] * body["leg"]), 90, 0, 0, "S", 0.0, None, None, None))   # the free foot smears the wall
        m = static_margin(cs, c, body["weight"], yaw_slack); pe = (round(float(J["hip"][i, 0]), 1), round(float(J["hip"][i, 1]), 1), float(J["lean"][i]))
        if m > best[0]: best = (m, pe, (round(float(c[0]), 1), round(float(c[1]), 1)))
        if natural is None and m >= 1.0: natural = (pe, (round(float(c[0]), 1), round(float(c[1]), 1)))   # the most natural pelvis that holds
    # margin = best over the natural samples (ranking); pelvis = the most natural one that holds (≥1), not the strongest — the strongest
    # tended to be an extreme lean that no climber would choose (10/28)
    return dict(kin=True, margin=round(best[0], 3), pelvis=natural[0] if natural else best[1], com=natural[1] if natural else best[2])


# ---------------------------------------------------------------- search
def reach_sets(stance, holds, body, J, any_hold):
    """{limb: [hold ids the limb can move to while the other assigned limbs stay]}"""
    out = {}
    for limb in LIMBS:
        others = {l: h for l, h in stance.items() if l != limb and h}; fo = feasible(others, holds, body, J)
        out[limb] = [hid for hid, h in holds.items() if hid != stance.get(limb) and (any_hold or h["route"]) and (fo & limb_ok(body, J, limb, h)).any()] if fo.any() else []
    return out


def complete(stance): return all(stance.get(l) for l in LIMBS)


def row(stance, new, holds, coeffs, end, during):
    """grade: unreachable (no pelvis fits) / kin_only (start stance incomplete → no statics) / safe, marginal, impossible"""
    if not end["kin"]: g = "unreachable"
    elif end["margin"] is None or during is None or during["margin"] is None: g = "kin_only"
    else: g = grade(min(end["margin"], during["margin"]))
    return dict(stance=" ".join(f"{l}={new.get(l) or '-'}" for l in LIMBS), kin=end["kin"], margin_end=end["margin"],
                margin_during=None if during is None else during["margin"], grade=g, pelvis=end["pelvis"], com=end["com"])


def search_moves(stance, holds, body, coeffs, J, reach):
    """every one-limb move from `stance`. during = the stance with that limb in the air (statics only when the start is complete)"""
    rows = []; st = complete(stance)
    for limb, hids in reach.items():
        for hid in hids:
            new = {**stance, limb: hid}; end = judge(new, holds, body, coeffs, J, statics=st)
            during = judge({**stance, limb: None}, holds, body, coeffs, J, statics=st, yaw_slack=DYN["yaw"]) if end["kin"] else None
            rows.append(dict(limb=limb, hold=hid, type=coeffs[hid]["type"] if limb[1] == "H" else "foot", kind=holds[hid]["kind"],
                             **row(stance, new, holds, coeffs, end, during)))
    return rows


def search_stances(stance, holds, body, coeffs, J, reach):
    """every combination of (current or reachable) holds over the four limbs, judged as a held stance"""
    opts = [([stance[l]] if stance.get(l) else [None]) + reach[l] for l in LIMBS]
    combos = list(itertools.product(*opts))
    if len(combos) > GRID["max_stances"]: print(f"[stances] {len(combos)} combinations, judging the first {GRID['max_stances']}"); combos = combos[:GRID["max_stances"]]
    rows = []
    for c in combos:
        new = dict(zip(LIMBS, c))
        if len({h for h in c if h}) < sum(1 for h in c if h) - 1: continue    # ponytail: at most two limbs on one hold
        end = judge(new, holds, body, coeffs, J, statics=complete(new)); r = row(stance, new, holds, coeffs, end, end if end["kin"] else None)
        r["changed"] = sum(1 for l in LIMBS if new[l] != stance.get(l)); rows.append(r)
    return rows


def funnel(rows, what="moves"):
    kin = sum(r["kin"] for r in rows); ok = sum(r["grade"] in ("safe", "marginal") for r in rows); na = sum(r["grade"] == "kin_only" for r in rows)
    st = f"static n/a {na} (start stance incomplete)" if na else f"static ok {ok} (safe {sum(r['grade'] == 'safe' for r in rows)}, marginal {ok - sum(r['grade'] == 'safe' for r in rows)})"
    return f"{what}: candidates {len(rows)} → kinematic {kin} → {st}"


# ---------------------------------------------------------------- output
def overlay(wall_jpg, holds, stance, rows, out_jpg):
    import cv2
    img = cv2.imdecode(np.fromfile(wall_jpg, np.uint8), cv2.IMREAD_COLOR)
    if img is None: return
    COLOR = {"safe": (0, 200, 0), "marginal": (0, 200, 255), "impossible": (0, 0, 220), "unreachable": (120, 120, 120)}
    best = {}
    for r in rows:
        if r["grade"] != "unreachable" and (r["hold"] not in best or (r["margin_end"] or 0) > (best[r["hold"]][1] or 0)): best[r["hold"]] = (r["grade"], r["margin_end"], r["limb"])
    for hid, h in holds.items():
        pts = h["poly_px"].astype(np.int32); p0 = tuple(int(v) for v in pts[0])
        if hid in stance.values():
            cv2.polylines(img, [pts], True, (255, 255, 255), 3); cv2.putText(img, [l for l, v in stance.items() if v == hid][0], p0, cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        elif hid in best:
            g, m, l = best[hid]; cv2.polylines(img, [pts], True, COLOR[g], 2); cv2.putText(img, f"{l} {m:.1f}", p0, cv2.FONT_HERSHEY_SIMPLEX, 0.45, COLOR[g], 1)
        elif h["route"]: cv2.polylines(img, [pts], True, COLOR["unreachable"], 1)
    cv2.imencode(".jpg", img)[1].tofile(out_jpg)


def write_csv(rows, path):
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]) if rows else ["stance"]); w.writeheader(); w.writerows(rows)


# ---------------------------------------------------------------- self-check
def demo():
    body = body_from(172, 175, 65)
    H = lambda x, y, kind="hold", route=True: dict(x=x, y=y, y_top=y, pts=np.array([[x, y]], float), kind=kind, route=route, poly_px=np.array([[x, y]]))
    holds = {"A": H(-35, 60), "B": H(35, 60), "C": H(-25, 150), "D": H(25, 150), "E": H(60, 190), "FAR": H(400, 400), "LOW": H(0, 20)}   # feet wider than the hands: one hand outside the feet span barn-doors
    coeffs = {k: {**DEFAULT_BY_TYPE["jug"], "type": "jug"} for k in holds}; coeffs["E"] = {**DEFAULT_BY_TYPE["crimp"], "type": "crimp"}
    stance = {"LH": "C", "RH": "D", "LF": "A", "RF": "B"}
    J = joints(body, make_grid([(h["x"], h["y"]) for h in holds.values()], body))
    assert judge(stance, holds, body, coeffs, J)["margin"] >= 1.0, "a square stance on jugs must hold"
    reach = reach_sets(stance, holds, body, J, any_hold=True)
    assert "FAR" not in sum(reach.values(), []), "a hold 3 m away is not reachable"
    assert "E" in reach["RH"], "RH → E must be reachable"
    rows = search_moves(stance, holds, body, coeffs, J, reach)
    assert any(r["limb"] == "RH" and r["hold"] == "E" and r["grade"] == "safe" for r in rows), "RH → E on a crimp with three jugs must hold"
    under = {k: {**DEFAULT_BY_TYPE["jug"], "type": "jug", "dir_deg": 270} for k in holds}   # every hold pushes the body DOWN
    assert judge({"LH": "C", "RH": "D", "LF": None, "RF": None}, holds, body, under, J)["margin"] < 1.0, "hanging from underclings alone cannot hold"
    assert judge({"LH": None, "RH": None, "LF": "A", "RF": "B"}, holds, body, coeffs, J)["margin"] < 1.0, "standing on two footholds with no hands peels off a vertical wall"
    slop = {k: {**DEFAULT_BY_TYPE["sloper"], "type": "sloper"} for k in holds}
    assert judge(stance, holds, body, slop, J)["margin"] < judge(stance, holds, body, coeffs, J)["margin"], "slopers must hold less than jugs"
    assert not feasible({"LH": "A", "RH": "B", "LF": "C", "RF": "D"}, holds, body, J).any(), "feet above the hands is not a climbing stance"
    i = int(np.flatnonzero(feasible(stance, holds, body, J))[0]); Ji = {k: v[i] for k, v in J.items() if k != "lean"}; c = com(body, Ji, stance, holds)
    assert static_margin(contacts_of(stance, holds, coeffs, Ji, geom_of(body, J, i, stance, holds)), c, body["weight"]) <= static_margin(contacts_of(stance, holds, coeffs, Ji), c, body["weight"]) + 1e-9, "torque limits can only lower the margin"
    ch = chosen_grips(stance, holds, coeffs, body, {k: v[i:i + 1] for k, v in J.items()})
    assert set(ch) == {l for l, h in stance.items() if h}, "the statics reports where it loads every assigned limb (drawings use it)"
    # contact normal rule on a square hold: a hand below it grips the top lip (normal up) and can hang; the same hand ABOVE it (undercling
    # position) gets only a downward reaction and cannot hang
    sq = dict(x=0, y=0, y_top=10, pts=densify(np.array([[-10, -10], [10, -10], [10, 10], [-10, 10]], float)), kind="hold", route=True); sq["nrm"] = outline_normals(sq["pts"])
    (p, n, _) = contact_point(sq, np.array([0.0, -50.0]), "H", 70); assert n[1] > 0.9 and p[1] > 9, f"hand from below must grip the top lip, got {p} {n}"
    (p, n, _) = contact_point(sq, np.array([0.0, 50.0]), "H", 70); assert n[1] < -0.9, f"hand from above must take the underside, got {p} {n}"
    (p, n, _) = contact_point(sq, np.array([0.0, 50.0]), "F", 90); assert n[1] > 0.9, "a foot stands on the top face"
    jug = {**DEFAULT_BY_TYPE["jug"], "type": "jug"}
    hang = lambda j: static_margin([(float(p[0]), float(p[1]), 90, 60, 1.0, "H", 1.0, None, None, n) for p, n, _ in [contact_point(sq, j, "H", 70)]], (0.0, float(j[1]), 0.0), 70.0)   # COM against the wall: one hand alone cannot cancel a peel moment, that is tested elsewhere
    assert hang(np.array([0.0, -50.0])) > 0.9 and hang(np.array([0.0, 50.0])) < 0.1, "hanging from the lip works, hanging below the underside does not"
    # grip edges: a hold whose only marked edge is a hook on its top lip can be taken from below, not from above; a friction top face is a
    # palm hold from below (sloper) and from above (mantle); a friction underside is no hand hold (10/29 v9 — hands pressed undersides)
    ident = lambda p: p; top_hook = dict(sq, grip=grip_edges([dict(kind="hook", polygon=[[-10, 10], [10, 10]])], ident, 1, 1, np.zeros(2)))
    top_fric = dict(sq, grip=grip_edges([dict(kind="friction", polygon=[[-10, 10], [10, 10]])], ident, 1, 1, np.zeros(2)))
    below = joints(body, dict(x=np.array([0.0]), y=np.array([-50.0 - body["torso"]]), lean=np.array([0.0]))); above = joints(body, dict(x=np.array([0.0]), y=np.array([40.0 - body["torso"]]), lean=np.array([0.0])))
    assert grip_side_ok(limb_geom(body, below, "RH", top_hook), below, "RH")[0] and not grip_side_ok(limb_geom(body, above, "RH", top_hook), above, "RH")[0], "a top lip is hooked from below only"
    assert grip_side_ok(limb_geom(body, above, "RH", top_fric), above, "RH")[0] and grip_side_ok(limb_geom(body, below, "RH", top_fric), below, "RH")[0], "a friction top face is a palm hold from below and from above"
    bot_fric = dict(sq, grip=grip_edges([dict(kind="friction", polygon=[[-10, -10], [10, -10]])], ident, 1, 1, np.zeros(2)))
    assert not grip_side_ok(limb_geom(body, below, "RH", bot_fric), below, "RH")[0], "a friction underside is no hand hold"
    side_hook = dict(sq, grip=grip_edges([dict(kind="friction", polygon=[[-10, 10], [10, 10]]), dict(kind="hook", polygon=[[10, -10], [10, 10]])], ident, 1, 1, np.zeros(2)))
    assert abs(limb_geom(body, below, "RH", side_hook)["end"][0, 1] - 10) < 1e-6, "an up-facing friction top beats a sideways hook (more upward force)"
    split = dict(sq, grip=grip_edges([dict(kind="friction", polygon=[[-10, 10], [0, 10]]), dict(kind="hook", polygon=[[0, 10], [10, 10]])], ident, 1, 1, np.zeros(2)))
    near = joints(body, dict(x=np.array([0.0]), y=np.array([-35.0 - body["torso"]]), lean=np.array([0.0])))   # both halves within reach
    assert limb_geom(body, near, "LH", split)["end"][0, 0] >= 0, "same upward force → the hook edge (the left hand is nearer the friction half)"
    # foot friction cone: one foot, COM straight above it (in the wall plane) → needs a vertical force. A flat top holds; a face tilted 60°
    # from horizontal (normal 30° above horizontal) passed the old ±60° gate but needs μ = tan 60° = 1.7 > FOOT_MU → slips
    foot = lambda n: (0.0, 0.0, 90, 0, 0, "F", 0.0, ([0.0] * 8, [1.0] * 8), None, np.array(n))
    assert static_margin([foot([0.0, 1.0])], (0.0, 50.0, 0.0), 70.0) > 1 and static_margin([foot([0.866, 0.5])], (0.0, 50.0, 0.0), 70.0) < 1e-6, "a foot on a steep face slips"
    assert abs(limb_geom(body, below, "RH", top_hook)["end"][0, 1] - 10) < 1e-6, "the hand sits on the marked edge, not on the nearest outline point"
    st = search_stances(stance, holds, body, coeffs, J, reach)
    print("demo ok |", funnel(rows), "|", funnel(st, "stances"))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("analysis_dir", nargs="?"); ap.add_argument("problem", nargs="?")
    ap.add_argument("--person"); ap.add_argument("--stance"); ap.add_argument("--from-failure"); ap.add_argument("--coeffs")
    ap.add_argument("--any-hold", action="store_true"); ap.add_argument("--all-stances", action="store_true"); ap.add_argument("--out"); ap.add_argument("--demo", action="store_true")
    a = ap.parse_args()
    if a.demo: return demo()
    A, g = a.analysis_dir, a.problem
    holds = load_holds(json.load(open(os.path.join(A, "holdmaps", g + ".json"), encoding="utf-8")))
    stance, person = {l: None for l in LIMBS}, a.person
    if a.from_failure:
        fa = json.load(open(os.path.join(A, "failures", a.from_failure + ".json"), encoding="utf-8")); person = person or fa["person"]
        att = next(x for x in fa["attempts"] if x.get("failure")); stance.update(att["failure"]["state"]); print("[stance] from failure:", stance, "| real target:", att["failure"].get("target"))
    if a.stance: stance.update(dict(kv.split("=") for kv in a.stance.split(",")))
    if not complete(stance): print(f"[stance] {sum(1 for v in stance.values() if not v)} limb(s) unknown → kinematics only, no statics (grade kin_only)")
    cl = next(r for r in csv.DictReader(open(os.path.join(A, "inventory", "climbers.csv"), encoding="utf-8-sig")) if list(r.values())[0] == person)
    body = body_row(cl); print(f"[body] {person} arm {body['arm']:.0f} leg {body['leg']:.0f} torso {body['torso']:.0f} cm")
    coeffs = coeff_table(a.coeffs or os.path.join(A, "holds", g + "_coeffs.json"), holds)
    J = joints(body, make_grid([(holds[h]["x"], holds[h]["y"]) for h in stance.values() if h] or [(h["x"], h["y"]) for h in holds.values()], body))
    reach = reach_sets(stance, holds, body, J, a.any_hold); print("[reach]", {l: len(v) for l, v in reach.items()})
    rows = search_moves(stance, holds, body, coeffs, J, reach)
    out = a.out or os.path.join(A, "stance", g); os.makedirs(out, exist_ok=True); stem = a.from_failure or "manual"
    write_csv(rows, os.path.join(out, stem + "_moves.csv")); overlay(os.path.join(A, "inventory", "groups", g + "_wall.jpg"), holds, stance, rows, os.path.join(out, stem + "_overlay.jpg"))
    print(funnel(rows)); unknown = sum(1 for r in rows if r["type"] == "unknown")
    if unknown: print(f"[coeffs] {unknown} hand candidates use 'unknown' holds (judged like jugs) → fill {g}_coeffs.json")
    for r in sorted(rows, key=lambda r: -(r["margin_end"] or 0))[:10]: print(" ", r["limb"], r["hold"], r["grade"], "end", r["margin_end"], "during", r["margin_during"], "pelvis", r["pelvis"])
    if a.all_stances:
        st = search_stances(stance, holds, body, coeffs, J, reach); write_csv(st, os.path.join(out, stem + "_stances.csv")); print(funnel(st, "stances"))
    print("wrote", out)


if __name__ == "__main__": main()
