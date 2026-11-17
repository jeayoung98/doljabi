"""Grade a next-move prediction on a wall file with a joint-limited climber.

python score.py ../shared/inputs/wall_dummy.xml predict_sample.json --overhang 15 --height 1.73 --ape 1.0 --mass 65 --flex 1.0 --out out

Wall file: MJCF with a body "wall" in the wall frame (metres; x right, y up along the main panel, z out of the
wall), holds = geoms named hold_*, obstacles = geoms that collide (wall_parts.py makes one from the PLY parts).
Prediction: {"start": {limb: [x,y,z]}, "moves": [{"limb", "to": [x,y,z], "prob"}]} in wall-frame cm.

Per move:
  snap     the point must lie within --snap m of a hold
  reach    IK inside the joint ranges puts all four limb ends on their holds without the body entering the wall
  hold     statics LP (friction cones at the contacts, limits on joint torques and hand force): t = worst
           load / limit, at the moment the limb lets go (old pose, 3 contacts), arrives (new pose, 3 contacts)
           and after (new pose, 4 contacts); t <= 1 means it can be held statically
Writes <out>/result.json, <out>/moves.png (final pose of every move) and <out>/moves.gif.
"""
import argparse
import json
import os
import re
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.optimize import least_squares, linprog
from scipy.spatial.transform import Rotation

import dynamics
import skin
import viewer
import wall_real
from pose_prior import PosePrior
from body import (DYN_MAX, CONTACT_NM, GRIP_TYPE, HOOK_BW, END_STRENGTH, END_TAPER, GRIP_BW, HAM_SLOPE, LIMBS, LOAD_BAND,
                  PASSIVE_DEG, PASSIVE_END, RF_DEG, RF_SLOPE, ROM, SLR_DEG, build_xml, cone, torque_limit,
                  SPREAD_DEG, SPREAD_SLOPE, SPREAD_MAX, LEGLINE_DEG, TRUNK_DEG, MIN_FORCE_BW)

G = 9.81
# Person-side coefficients (human.json overrides; see INTERFACE.md section 3).
HUMAN = {"height": 1.70, "ape": 1.0, "mass": 65.0, "flex": 1.0, "strength": 1.0, "grip_bw": GRIP_BW,
         "skin_mu": 0.9, "shoe_mu": 1.0, "hip_wall": 0.18, "contact_nm": dict(CONTACT_NM),
         "grip_turn_deg": {"H": 20, "F": 45}, "load_band": LOAD_BAND, "snap_cm": 8, "snap_max_cm": 30,
         "hand_w": 0.09, "foot_w": 0.10, "move_s": 4.0,
         # strength of the upper body (shoulder, elbow, wrist, grip) and the lower body (hip, knee, ankle) as
         # multipliers; None = the single `strength`. hip_d: where the pelvis sits off the wall at rest, m.
         "strength_upper": None, "strength_lower": None, "hip_d": 0.25, "foot_m": None}   # foot_m: foot length, m (None = 0.152 x height)
GRIP_TURN = {"H": np.radians(20), "F": np.radians(45)}  # free turn of a held hand / foot on its hold
W_PRIOR = 1.0       # weight of the real-pose prior in the IK (sqrt of -log density)
# A pose scoring above this on the prior (-log density) is rarer than 99% of real climbing poses: the move fails.
# Held-out real video poses: 99% <= 31, 99.9% <= 42, max 44. At 38-40 the sim still found legal-joint poses with
# everything near its limit at once (hip + lumbar + other hip stacked into a near-vertical leg), so the line sits
# at the 99th percentile. ponytail: one global line; per-region (legs / trunk) scores if it trips real moves.
POSE_NLL_FAIL = 33.0
NLL_IK = POSE_NLL_FAIL - 2   # the IK keeps poses under this, a little inside the fail line
HAM_TOL = np.radians(3)  # hamstring limit overshoot the IK may leave before the pose counts as impossible
PLAN_MARGIN = 1.0  # statics judges at the real limits, like the dynamics judge (the QP controller keeps its own 10% margin;
                   # an 80% margin here made 3-point reaches look impossible that work at the real limits)
COLOR = {"pass": [0.1, 0.75, 0.2], "borderline": [0.55, 0.35, 0.85], "dynamic": [0.95, 0.7, 0.0], "fail": [0.9, 0.1, 0.1]}
LABEL = {"pass": "통과", "borderline": "경계", "dynamic": "동적", "fail": "실패"}
P = "c_"  # prefix of every climber element in the merged model
# what Sim.hamstring() checks, in its order (left, right for each)
LIMIT_KO = (["무릎 편 채 다리를 너무 높이 듦 (햄스트링)"] * 2 + ["골반을 젖힌 채 무릎을 너무 접음 (허벅지 앞)"] * 2
            + ["두 다리를 너무 넓게 벌림", "두 발을 너무 넓게 벌림", "몸통을 너무 많이 굽힘"])
PART_KO = {"pelvis": "골반", "torso": "몸통", "uarm": "위팔", "farm": "아래팔", "hand": "손", "thigh": "허벅지",
           "shank": "정강이", "foot": "발"}
# Predicted pose keypoints (MediaPipe names) -> model point: body joint centre, or site:<name>.
KEYMAP = {"left_shoulder": "L_uarm", "right_shoulder": "R_uarm", "left_elbow": "L_farm", "right_elbow": "R_farm",
          "left_wrist": "L_hand", "right_wrist": "R_hand", "left_hip": "L_thigh", "right_hip": "R_thigh",
          "left_knee": "L_shank", "right_knee": "R_shank", "left_ankle": "L_foot", "right_ankle": "R_foot",
          "left_index": "site:LH", "right_index": "site:RH", "left_foot_index": "site:LF",
          "right_foot_index": "site:RF"}
BONES = {"왼 위팔": ("left_shoulder", "left_elbow"), "왼 아래팔": ("left_elbow", "left_wrist"),
         "오른 위팔": ("right_shoulder", "right_elbow"), "오른 아래팔": ("right_elbow", "right_wrist"),
         "왼 허벅지": ("left_hip", "left_knee"), "왼 정강이": ("left_knee", "left_ankle"),
         "오른 허벅지": ("right_hip", "right_knee"), "오른 정강이": ("right_knee", "right_ankle"),
         "어깨 너비": ("left_shoulder", "right_shoulder"), "골반 너비": ("left_hip", "right_hip")}
KEY_KO = {"left_shoulder": "왼 어깨", "right_shoulder": "오른 어깨", "left_elbow": "왼 팔꿈치",
          "right_elbow": "오른 팔꿈치", "left_wrist": "왼 손목", "right_wrist": "오른 손목", "left_hip": "왼 골반",
          "right_hip": "오른 골반", "left_knee": "왼 무릎", "right_knee": "오른 무릎", "left_ankle": "왼 발목",
          "right_ankle": "오른 발목", "left_index": "왼손", "right_index": "오른손", "left_foot_index": "왼발 끝",
          "right_foot_index": "오른발 끝"}
# predicted bone length off by > 15% -> warning (prediction noise, other body proportions); > 30% or a keypoint
# the body cannot reach within its joint ranges by > 8 cm -> the pose is impossible and is not followed
BONE_WARN, BONE_BAD, FIT_TOL = 0.15, 0.30, 0.08
AREA_REF = {"H": 0.006, "F": 0.0015}   # real wall: reference area of a hand / foot, m2 (60 / 15 cm2, shared/03)
GRIP_RING_DEG = (0, 30, 60, 80)    # a grip takes force anywhere within 90 deg of its pull direction: rings of edges
# How a grip's capacity falls when the force is off the hold's pull direction `dir` (shared/03 provisional: x cos of the angle):
# cos = capacity x cos(angle) (the shared rule), sqrt = x sqrt(cos), none = the same capacity anywhere within 80 deg of `dir`.
GRIP_MODE = os.environ.get("SIM2_GRIP", "cos")
# SIM2_SPLIT=even: after the min-max LP (worst load t*), a second LP keeps t <= t* and among those splits picks the one
# that spreads the effort: least sum of squared load ratios (joint torque / limit, hand pull / grip cap), the usual
# "least squared activation" choice of static optimisation in biomechanics. The verdict (t) is the same; only the force
# split per hand / foot changes, for comparing with measured splits. Default minmax = the one LP, as before.
SPLIT = os.environ.get("SIM2_SPLIT", "minmax")
SQ_KNOTS = np.r_[np.linspace(0.0, 1.0, 51), np.linspace(1.1, 2.0, 10)]   # tangent points of s^2 (LP for the quadratic)
# SIM2_SPREAD=adult: the legs-apart rule (body.SPREAD_DEG / SPREAD_MAX / LEGLINE_DEG, made from 7,956 climbing poses)
# scaled to untrained men. Its straight-leg limit 100 deg between the thighs = 2 x 50 deg hip abduction (body.ROM); men
# 30-40 y reach 38.5 deg passive abduction on average (Roaas & Andersson 1982, Acta Orthop Scand 53:205; range 15-55),
# so every spread limit x 38.5/50 = 0.77: thighs 77 deg straight / 100 deg max with bent knees, hip -> toe lines 89 deg.
# No measured value was found for abduction with the hips bent, so the bent-knee allowance is scaled the same way.
SPREAD_MODE = os.environ.get("SIM2_SPREAD", "file")
SPREAD_K = {"adult": 38.5 / 50.0}.get(SPREAD_MODE, 1.0)
# SIM2_GRIP=depth: the direction rule by grip depth (Amca & Aritan, ISBS 2015: on 3-4 cm holds a sloper angle up to 40 deg
# did not lower the max vertical finger force significantly; on 1-2 cm holds it did): deep grips (hand / finger / two
# phalanges) = cap40, shallow grips (one phalanx / less) = cos. cap40 = full capacity up to 40 deg off `dir` (the range
# the study tested), then down to 0 at 90 deg as cos((angle - 40) / 50 x 90 deg): 60 deg 0.81, 80 deg 0.31.
# (11/15: deep grips first used `none` = full capacity to 80 deg; that went past the evidence and made 3-point stances
# much easier, e.g. one hand off 1.75 -> 0.68 on real move 12's start.)
DEEP_GRIPS = ("hand", "finger", "two")
CAP_DEG = 40.0
# SIM2_COEF=adult | climber: the grip coefficient by depth from measured finger forces instead of the wall file's coef.
# Depth levels read as: one phalanx ~2 cm, less ~1 cm, two phalanges ~4 cm, whole fingers / hand = full grip.
# adult (untrained men): Gonzalez-Martin et al. 2025 (Appl Sci 15:7161, Table 2), male non-climbers (n 14, ~23 y):
#   20 mm edge half crimp 341.6 N vs handgrip 501.7 N in the same men -> 2 cm = 0.68 of the full grip.
#   1 cm: the climbers' 1 cm / 2 cm drop (below) applied to 0.68 -> 0.47 (estimate); 4 cm 0.85 (estimate, between).
# climber (advanced): Amca et al. 2012 (J Sports Sci 30:669) 350.8 N (1 cm) to 575.7 N (4 cm) -> 1 cm = 0.61;
#   4 vs 3 cm no significant drop, 3 vs 2 cm only on 20-30 deg slopers (Amca & Aritan, ISBS 2015);
#   male climbers' 20 mm / handgrip = 476.6 / 515.8 = 0.92 (Gonzalez-Martin 2025) -> 2 cm 0.88 (0.85-0.92), 4 cm 0.95.
# The one-hand pull itself is SIM2_GRIP_BW (adult men: handgrip 6.7 N/kg in the same paper -> 0.68 body weights).
COEF_MODE = {"lit": "adult"}.get(os.environ.get("SIM2_COEF", "file"), os.environ.get("SIM2_COEF", "file"))
LIT_COEF = {"adult": {"hand": 1.0, "finger": 1.0, "two": 0.85, "one": 0.68, "half": 0.47},
            "climber": {"hand": 1.0, "finger": 1.0, "two": 0.95, "one": 0.88, "half": 0.61}}


def grip_coef(g):
    """Grip coefficient of one grip of the wall file: its own coef, or by depth from the literature (SIM2_COEF)."""
    table = LIT_COEF.get(COEF_MODE)
    if table and g.get("depth") in table:
        return table[g["depth"]]
    return float(g["coef"])


def grip_mode(g):
    """Direction rule of one grip: SIM2_GRIP, or by depth when SIM2_GRIP=depth."""
    if GRIP_MODE == "depth":
        return "cap40" if g.get("depth") in DEEP_GRIPS else "cos"
    return GRIP_MODE
# Seating on a real hold (options, default off = the old behaviour):
# SIM2_SEAT   metres the hand / foot end point is moved out of the grip / face along the force axis, so the limb sits ON the
#             hold (the data's point is on the surface; the limb body would be half inside).
# SIM2_OWN_DEPTH  metres a hand / foot may sink into the hold it is on (default: any depth, the old rule).
SEAT = float(os.environ.get("SIM2_SEAT", "0"))
# SIM2_JAW_RULE=1 (11/17, 주하님): a hand always goes to the jaw (= GRIP_ONLY + PALM_LINE: palm centre on the jaw line, width parallel).
# When it does not reach, move() widens the climber in steps and reports which step solved it (info["stage"]):
#   level 0 기본, level 1 까치발 (ankle plantarflexion PF_TOE_DEG, source in physim/shared/09_턱_규칙.md),
#   level 2 홀드 윗면 (every foot stands on the top face of its hold). All three fail -> fail "턱에 손 안 닿음(까치발·홀드 윗면까지 시도)".
# The start pose uses the same steps (request.py). SIM2_TOP_FACE is switched on with it: wall_real adds each hold's top facet.
JAW_RULE = bool(os.environ.get("SIM2_JAW_RULE"))
PF_TOE_DEG = 60.0      # 까치발 ankle plantarflexion (body.ROM has 45; active 40-50 deg in tables, a toe stand also bends the toes)
TOE_TIP = 0.95         # 까치발: the foot touches with the end of the toes: the foot site goes from 0.70 to this x the foot length
STAGES = ["기본", "까치발", "홀드 윗면"]
GRIP_ONLY = bool(os.environ.get("SIM2_GRIP_ONLY"))   # see opts(): hands only on jaws (a face gives no force). JAW_RULE does not use it: faces add force, never a place
# for the hand (JAW_RULE: the other spots move() / choose_spots try for a hand are jaws only, never a face)
# SIM2_HANDFIT=1 (real wall, option): a hand takes a grip by its jaw: the fingertips sit on the jaw line (a_m - b_m) and the
# palm centre is HAND_BACK x the hand length back from it, on the side the hand pulls from (+dir, below a jug's lip); the
# fingers point from there to the jaw (the hand's long axis is pulled toward that direction, weight W_ALIGN). A hand on a
# face (no grip) lies on it, FACE_HAND_BACK out of the face.
HANDFIT = bool(os.environ.get("SIM2_HANDFIT")) or bool(os.environ.get("SIM2_HOOK"))
HAND_BACK, FACE_HAND_BACK, W_ALIGN = 0.4, 0.02, 20.0
# SIM2_HOOK=1 (real wall, option, 11/15; turns HANDFIT on): the hand hooks the grip from OUTSIDE the hold. HANDFIT puts
# the palm along +dir from the jaw line, but `dir` runs along the hold surface INTO the jaw (지원's notes 4-4), so on a
# rounded hold the palm ends up inside the stone: in the 3_손목수정 run 29 of 30 hands of the real moves had their middle
# line 1.5-8 cm inside their hold. Here the fingertips sit HOOK_IN[depth] past the jaw line along dir, and the palm centre
# (the hand site) is half a hand back from them, tilted HOOK_TILT deg from +dir toward the outward surface normal there
# (jaw line x dir, the sign facing away from the wall; the hold centre when the normal runs along the wall). The hand and
# its forearm may sink at most HOOK_DEPTH into the hold they are on (default rule: any depth).
HOOK = bool(os.environ.get("SIM2_HOOK"))
# SIM2_HOOK_MOVER=1 (with SIM2_HOOK, 11/16): only the hand that moves in this move is placed the HOOK way (fingertips in the jaw,
# palm out of the stone, own-hold depth limit). The other hands, and the start pose, keep the HANDFIT placement of out_handfit3
# (palm on +dir behind the jaw line), which gave the best real-move result. Sim.moving is set by move_one.
HOOK_MOVER = HOOK and bool(os.environ.get("SIM2_HOOK_MOVER"))
# SIM2_FOOT_SEAT=0.03 (m, 11/16): a foot's end point is moved out of its face along the face normal, so the sole sits ON the face.
# Without it the point is on the surface and the foot is 2-3 cm inside, which any depth limit (SIM2_OWN_DEPTH) turns into "start pose not solved".
FOOT_SEAT = float(os.environ.get("SIM2_FOOT_SEAT", "0"))
# SIM2_JAW_EDGES=<json from tools/jaw_edge.py> (with SIM2_HOOK): the fingertips go to the lip of the real hold mesh (the end of
# the surface seen from the grip, walking away from the pull) instead of the data's jaw line, which sits 1-7 cm short of it.
JAW_EDGES = json.loads(Path(os.environ["SIM2_JAW_EDGES"]).read_text(encoding="utf-8")) if os.environ.get("SIM2_JAW_EDGES") else {}
JAW_PAST = 0.005
# SIM2_GRIPFIX=<grips_fix.json> (real wall, 11/16): grips drawn by hand in tools/grip_editor. {"holds": {hold_id: {"status": "ok|fix|none|todo",
# "grips": [same fields as the sim.json grips]}}}: ok / fix -> the file's grips replace the hold's; none -> the hold has no grip (a hand
# presses a face); todo -> the original grips stay. Applied in make_sim.
GRIPFIX = os.environ.get("SIM2_GRIPFIX")
# SIM2_PALM_LINE=1 (real wall, 11/16, the jaw rule of 주하님): the middle of the hand (the hand site, the palm centre) sits ON the jaw line
# (a_m -> b_m; the target is the line's middle mid_m, no palm offset) and the hand's width axis (its local y, the way the fingers
# line up) is parallel to that line. The jaw line of 지원님's grips is right (it is the jaw: a pillar-shaped hold has it a little below
# the top), so the judgement may use it as it is. W_LAT weights the parallel pull (zero when parallel or anti-parallel).
PALM_LINE = bool(os.environ.get("SIM2_PALM_LINE"))   # (not part of JAW_RULE: the palm centre on the jaw makes real moves 03, 04 too heavy; HANDFIT puts the fingertips on it)
W_LAT = 15.0     # fingertips go this far past the lip, along the pull (m)
HOOK_IN = {"hand": 0.02, "finger": 0.015, "two": 0.01, "one": 0.006, "half": 0.003}
# SIM2_HOOK_TILT (deg, default 60) and SIM2_HOOK_PALM (palm centre from the fingertips, x hand length, default 0.5).
# 11/15 runs at 60 / 0.5: the palm sat ~8 cm out of the stone and the body further from the wall: real move 04's start
# pose went to load 1.48 (waist), real passes 6 -> 3. Offline mesh check: 60 / 0.35 still keeps all 7 hand holds' palm
# centres outside (H018 by 0.3 cm), 45 / 0.5 too (H018 by 0.4 cm); 30 / 0.35 leaves H018 2.9 cm in.
HOOK_TILT = float(os.environ.get("SIM2_HOOK_TILT", "60"))
HOOK_PALM = float(os.environ.get("SIM2_HOOK_PALM", "0.5"))
# SIM2_HOOK_DEPTH: that limit in metres, "off" = no limit on the own hold (placement only); SIM2_HOOK_ARM=0: limit the
# hand only, not its forearm. First server run (11/15, 2 cm, hand + forearm): real moves 04 and 07 lost their start pose.
HOOK_DEPTH = None if os.environ.get("SIM2_HOOK_DEPTH", "0.02") == "off" else float(os.environ.get("SIM2_HOOK_DEPTH", "0.02"))
HOOK_ARM = os.environ.get("SIM2_HOOK_ARM", "1") != "0"
# SIM2_WRISTFIX=1 (option): the hand's long axis is pulled softly (W_ALIGN_SOFT) toward the middle of the forearm
# direction and the HANDFIT finger direction, so the wrist bends about half way instead of to its limit
# (with the narrower wrist range in body.py).
WRISTFIX = bool(os.environ.get("SIM2_WRISTFIX"))
W_ALIGN_SOFT = 5.0
OWN_DEPTH = float(os.environ["SIM2_OWN_DEPTH"]) if os.environ.get("SIM2_OWN_DEPTH") else None


class Act(np.ndarray):
    """Indices of the active collision pairs, with the tolerance of each pair (own hold: OWN_DEPTH) in .tol (full length)."""
    tol = None
LIMITS_FILE = os.environ.get("SIM2_LIMITS") or None   # joint-limit json of sim 1 (--limits); None = the fixed table
REAL_WALL_SLACK = 0.02   # real wall only: the body may be this far into a wall panel, m (shared/03, provisional)
WALL_MU = 0.6       # bare wall panel vs shoe sole before combining (ponytail: until the wall data gives one)
FOOT_R = 0.035      # toe site to sole: how far the toe point sits off the wall when smearing, m
FOOT_KO = {"LF": "왼발", "RF": "오른발"}
FLAG_WALK = 3        # flagging candidates walked along the whole path
TECH_KO = {"smear": "스미어(벽면 딛기)", "flag": "플래그(다리로 균형)"}


# Plain-numpy rotation helpers: scipy Rotation validates its input on every call and was 56% of the run time.
def quat_of_rotvec(v):
    a = np.linalg.norm(v)
    if a < 1e-12:
        return np.array([1.0, *(0.5 * v)])
    return np.array([np.cos(a / 2), *(np.sin(a / 2) / a * v)])


def rotvec_of(R):
    """Rotation vector of a 3x3 rotation matrix (accurate away from 180 deg, enough for grip turns)."""
    v = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
    s = np.linalg.norm(v)                           # 2 sin(angle)
    ang = np.arctan2(s, np.trace(R) - 1)
    return v / 2 if s < 1e-9 else ang / s * v


WORLD = """<mujoco><visual><global offwidth="1280" offheight="960"/><headlight ambient=".4 .4 .4" diffuse=".55 .55 .55"/></visual>
  <asset><texture type="skybox" builtin="gradient" rgb1=".95 .96 .98" rgb2=".80 .84 .90" width="64" height="64"/>
    <texture name="grid" type="2d" builtin="checker" width="256" height="256" rgb1=".85 .85 .85" rgb2=".75 .75 .75"/>
    <material name="grid" texture="grid" texrepeat="8 8"/></asset>
  <worldbody><light pos="0 -3 6" dir="0 0.5 -1"/><geom name="floor" type="plane" size="6 6 .1" material="grid"/></worldbody>
</mujoco>"""


def lowest_y(m: mujoco.MjModel) -> float:
    """Lowest wall-frame y of any non-plane geom (the floor line), from the geoms' bounding boxes."""
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    ys = []
    for g in range(m.ngeom):
        if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_PLANE:
            continue
        c, h = m.geom_aabb[g, :3], m.geom_aabb[g, 3:]
        R = d.geom_xmat[g].reshape(3, 3)
        ys.append(d.geom_xpos[g, 1] + R[1] @ c - np.abs(R[1]) @ h)
    return min(ys)


def build(wall_path: Path | str, climber: dict, overhang_deg: float, floor_y_cm: float | None) -> mujoco.MjModel:
    """World z up. A wall file stays in its own frame (y up along the main panel, z out); it is tilted by the
    overhang (the panel's lean past vertical, toward the climber) so gravity is right, floor line at z = 0.
    A wall given as an MJCF string (wall_real) is already in world coordinates and is not moved."""
    # ponytail: MuJoCo cannot open non-ASCII paths on Windows, so load relative to the wall file's folder.
    # Only a wall file that names other files (meshes) is loaded from inside its folder: MuJoCo writes its log
    # into the working folder, and the shared inputs folder must not become one.
    cwd, in_world = os.getcwd(), isinstance(wall_path, str)
    text = wall_path if in_world else wall_path.read_text(encoding="utf-8")
    by_file = not in_world and "file=" in text
    if by_file:
        os.chdir(wall_path.parent)
    try:
        wall = mujoco.MjSpec.from_file(wall_path.name) if by_file else mujoco.MjSpec.from_string(text)
        world = mujoco.MjSpec.from_string(WORLD)
        frame = world.worldbody.add_frame()
        if not in_world:
            floor_y = lowest_y(wall.compile()) if floor_y_cm is None else floor_y_cm / 100
            th = np.radians(overhang_deg)
            a = np.pi / 2 + th                        # wall z -> world -y (climber side), wall y -> up, leaning by th
            frame.quat = [np.cos(a / 2), np.sin(a / 2), 0, 0]
            frame.pos = [0, floor_y * np.sin(th), -floor_y * np.cos(th)]
        frame.attach_body(wall.body("wall"), "", "")
        body = mujoco.MjSpec.from_string(build_xml(**climber))
        world.worldbody.add_frame().attach_body(body.body("pelvis"), P, "")
        # Grips for the dynamics: the limb site is welded to a pivot hanging from a mocap body (placed on the hold
        # when grabbed). The pivot turns on three hinges with dry friction = CONTACT_NM, so the grip resists twist
        # up to the cap and then rotates in place, like a hand or toe pivoting on a hold.
        for l in LIMBS:
            pivot = world.worldbody.add_body(name=f"grip_{l}", mocap=True).add_body(name=f"pivot_{l}")
            for k, ax in enumerate(np.eye(3)):
                pivot.add_joint(name=f"pivot_{l}{k}", type=mujoco.mjtJoint.mjJNT_HINGE, axis=ax,
                                frictionloss=CONTACT_NM[l[1]], damping=0.5, armature=0.01)
            pivot.add_geom(type=mujoco.mjtGeom.mjGEOM_SPHERE, size=[0.01, 0, 0], mass=0.05, contype=0,
                           conaffinity=0, rgba=[0, 0, 0, 0])
            pivot.add_site(name=f"grip_{l}")
            eq = world.add_equality()
            eq.name, eq.type, eq.objtype = f"grip_{l}", mujoco.mjtEq.mjEQ_WELD, mujoco.mjtObj.mjOBJ_SITE
            eq.name1, eq.name2, eq.active, eq.solref = P + l, f"grip_{l}", False, [0.01, 1]
        m = world.compile()
        m.opt.timestep, m.opt.integrator = 0.002, mujoco.mjtIntegrator.mjINT_IMPLICITFAST
        m.opt.jacobian = mujoco.mjtJacobian.mjJAC_DENSE
        return m
    finally:
        os.chdir(cwd)


_EDGES = {}    # id(polygon) -> (polygon, its edges, their squared lengths, x / y columns): computed once, not per call


def outside(q, poly):
    """How far the 2D point q is outside the convex polygon poly (k x 2, counter-clockwise); 0 inside."""
    c = _EDGES.get(id(poly))
    if c is None or c[0] is not poly:
        e = np.roll(poly, -1, 0) - poly
        c = _EDGES[id(poly)] = (poly, e, (e * e).sum(1), poly[:, 0].copy(), poly[:, 1].copy(), e[:, 0].copy(), e[:, 1].copy())
    _, e, e2, ax, ay, ex, ey = c
    a = poly
    if np.all(ex * (q[1] - ay) - ey * (q[0] - ax) >= 0):
        return 0.0
    t = np.clip(((q - a) * e).sum(1) / e2, 0, 1)
    return float(np.linalg.norm(a + t[:, None] * e - q, axis=1).min())


def in_plane(n):
    """(side, up) in the wall plane whose outward normal is n: side = horizontal, to the right when facing the
    wall; up = uphill along the wall (gravity is world -z).
    ponytail: undefined for a roof (n straight down); panels so far lean at most ~35 deg."""
    up = np.array([0, 0, 1.0]) - n[2] * n
    up /= np.linalg.norm(up)
    return np.cross(up, n), up


class Sim:
    def __init__(self, m: mujoco.MjModel, mass: float, strength: float, hip_wall: float = 0.18,
                 grip_bw: float = GRIP_BW):
        self.m, self.d = m, mujoco.MjData(m)
        mujoco.mj_forward(m, self.d)
        self.mass = mass
        self.level = 0                                # JAW_RULE step the sim is in (STAGES): see set_level
        self.jaw_free = set()                         # JAW_RULE: holds whose hand may also press the face (request.py: a start pose that jaws alone cannot hold)
        self.hip_min = hip_wall                       # closest the pelvis centre gets to the wall, m
        self.hold_info = {}                           # hold -> {mu, mu_is_pair, load_dir, problems, noise}
        self.smears = {}                              # virtual holds: a spot on the bare wall a foot smears on
        self.spots = {}                               # name -> (hold, world offset): a second limb beside the first
        self.extra = {}                               # name -> world centre: a hold known only by its coordinates
        names = [m.geom(i).name for i in range(m.ngeom)]
        climber = {i for i in range(m.ngeom) if m.body(m.geom_bodyid[i]).name.startswith(P)}
        self.holds = {n[5:]: i for i, n in enumerate(names) if n.startswith("hold")}
        self.obstacles = [i for i in range(m.ngeom) if i not in climber and i not in self.holds.values()
                          and (m.geom_contype[i] or m.geom_conaffinity[i])]   # visual-only meshes don't block
        w = self.d.body("wall")
        self.wall_pos, self.wall_R = w.xpos.copy(), w.xmat.reshape(3, 3).copy()   # frame of the wall file
        # The wall surface: its flat panels = the box geoms named wall* in the wall body, local z out of the wall.
        # Each is (a point on the outer face, 3x3 axes, its convex outline in the plane, counter-clockwise; None =
        # the whole plane). One panel = the old single plane. A real wall (wall_real) sets its panels in make_sim.
        self.wall_mu = None                           # {"H", "F"}: measured friction on the bare wall, if the wall has it
        self.panels = []
        for i in self.obstacles:
            if names[i].startswith("wall") and m.geom_type[i] == mujoco.mjtGeom.mjGEOM_BOX:
                R = self.d.geom_xmat[i].reshape(3, 3).copy()
                hx, hy = m.geom_size[i][:2]
                c = self.d.geom_xpos[i] + m.geom_size[i][2] * R[:, 2]
                poly = np.array([[-hx, -hy], [hx, -hy], [hx, hy], [-hx, hy]])
                if np.array_equal(R, self.wall_R) and abs((c - self.wall_pos) @ R[:, 2]) < 1e-9:
                    # The face is the wall frame's z = 0 plane (the dummy walls): take the frame's own numbers.
                    # The IK is sensitive to rounding: a 4e-16 m shift of this point moved loads by up to 0.13.
                    poly, c = poly + R[:, :2].T @ (c - self.wall_pos), self.wall_pos.copy()
                self.panels.append((c, R, poly))
        if not self.panels:                           # a wall file without panel boxes: its z = 0 plane
            self.panels = [(self.wall_pos.copy(), self.wall_R.copy(), None)]
        body = lambda g: m.body(m.geom_bodyid[g]).name[len(P):]
        solid = sorted(g for g in climber if m.geom_group[g] == 3)            # the physics capsules, not the skin
        ends = {g for g in solid if body(g).endswith(("_foot", "_hand"))}
        self.check = sorted(set(solid) - ends)       # body parts that must stay out of the wall and the holds
        self.end_limb = {g: body(g)[0] + body(g)[2].upper() for g in ends}       # L_hand -> LH
        hold_name = {g: k for k, g in self.holds.items()}
        # Collision pairs, fixed order (the IK needs a fixed-length residual), with what each may overlap:
        #   body part vs wall / floor / any hold: nothing
        #   hand / foot vs wall / floor / holds: 1 cm, and nothing at all with the hold it is on (it sits in it)
        #   body part vs body part: 3 cm (capsules are rough; touching is fine, passing through is not). Not
        #   parent-child (they meet at the joint), not hand/foot pairs (two limbs on one hold is a match).
        # ponytail: hand / foot pairs skipped; a hand through the other hand is not checked.
        par = m.body_parentid
        # hold pieces (wall_real hulls=True): geoms hpart_<hold>_<i>, solid; the hold's box then no longer collides
        part_of = {g: n[6:].rsplit("_", 1)[0] for g, n in enumerate(names) if n.startswith("hpart_")}
        hold_name.update(part_of)
        boxed = set(part_of.values())
        self.vis = {k: [g for g, n in enumerate(names) if m.geom_rgba[g][3] > 0 and (n == f'hold_{k}' or n == f'hvis_{k}'
                     or n.startswith(f'hpart_{k}_'))] for k in self.holds}   # the geoms that show hold k
        self.parts = {}                               # hold -> its hull geoms (path_point goes round these, not the box)
        for g, k in part_of.items():
            self.parts.setdefault(k, []).append(g)
        solids = self.obstacles + [g for k, g in self.holds.items() if k not in boxed]
        pairs = [(a, o, 0.0) for a in self.check for o in solids]
        pairs += [(a, o, 0.01) for a in sorted(ends) for o in solids]
        pairs += [(a, b, 0.03) for i, a in enumerate(solid) for b in solid[i + 1:]
                  if m.geom_bodyid[a] != m.geom_bodyid[b] and par[m.geom_bodyid[a]] != m.geom_bodyid[b]
                  and par[m.geom_bodyid[b]] != m.geom_bodyid[a] and not (a in ends and b in ends)]
        self.pairs = pairs
        self.pair_a, self.pair_b = np.array([a for a, _, _ in pairs]), np.array([b for _, b, _ in pairs])
        self.pair_tol = np.array([t for _, _, t in pairs])
        self.pair_hold = [(self.end_limb.get(a), hold_name.get(b)) for a, b, _ in pairs]
        # the forearm / shin that carries a hand / foot (real wall rule, shared/03 11/13: it skips the boxes the hand / foot may be in)
        arm_limb = {g: body(g)[0] + ("H" if body(g)[2:] == "farm" else "F") for g in solid if body(g)[2:] in ("farm", "shank")}
        self.pair_arm = [arm_limb.get(a) for a, _, _ in pairs]
        self.arm_skip = False
        self.ignore_wrist = False                     # real wall: wrist torque is not counted (set in make_sim)
        rb = m.geom_rbound.copy()
        rb[rb == 0] = np.inf                          # planes
        self.rb = rb
        self.pair_r2 = (rb[self.pair_a] + rb[self.pair_b] + 0.01) ** 2
        self.allow = {}                               # limb -> holds it may sit in besides its own (set per move)
        self.moving = set()                           # the limb moving in this move (SIM2_HOOK_MOVER), set by move_one
        self._opts = {}
        self.nest = {}                                # hold -> other holds whose box holds the spot grabbed on it
        self.detour = set()                           # holds the moving limb's path had to go over (this move)
        self.bend = 0.0                               # sideways bow of the moving limb's path, m (this move)
        # Dynamics: body parts collide with the wall, floor and holds (not each other); hands / feet are held
        # by grips. The body masks too: MuJoCo's first-pass filter reads those, and they were fixed at compile.
        m.geom_contype[self.check] = 2
        m.geom_conaffinity[solids] |= 2
        for g in self.check:
            m.body_contype[m.geom_bodyid[g]] |= 2
        for g in solids:
            m.body_conaffinity[m.geom_bodyid[g]] |= 2
        self.root = m.joint(P + "root")
        self.sid = {l: m.site(P + l).id for l in LIMBS}
        self.hand_len = 2 * abs(float(m.site_pos[self.sid["LH"]][2]))   # the site is at the middle of the hand
        self.bid = {b: m.body(P + b).id for b in ("pelvis", "torso", "L_thigh", "L_shank", "R_thigh", "R_shank", "L_uarm", "R_uarm",
                                                    "L_farm", "R_farm", "L_hand", "R_hand")}
        d0 = mujoco.MjData(m)                         # standing straight (all hinges 0): the trunk line to bend from
        mujoco.mj_kinematics(m, d0)
        self.trunk0 = self.trunk_line(d0)
        hinge = [j for j in range(m.njnt) if m.jnt_type[j] == mujoco.mjtJoint.mjJNT_HINGE and m.joint(j).name.startswith(P)]
        self.hq = np.array([m.jnt_qposadr[j] for j in hinge])
        self.hnames = [m.joint(j).name[len(P):].removeprefix("L_").removeprefix("R_") for j in hinge]
        self.lo = np.r_[[-np.inf] * 6, m.jnt_range[hinge, 0]]
        self.hi = np.r_[[np.inf] * 6, m.jnt_range[hinge, 1]]
        self.jr = np.array([m.jnt_dofadr[j] for j in hinge])  # climber hinge dofs (grip pivots come after)
        self.dof_lim = np.zeros(m.nv)
        self.dof_lim[self.jr] = [torque_limit(m.joint(j).name, strength) for j in hinge]
        self.ratio_pos = self.ratio_neg = np.ones(len(hinge))   # per hinge: capacity toward upper / lower limit vs dof_lim
        self.grip = grip_bw * mass * G * strength  # max pull per hand, N
        self.grip_bw = grip_bw
        # Real-climbing pose prior (pose_prior.py). Joint limits alone allow any legal-but-inhuman combination.
        prior_file = Path(__file__).with_name("pose_prior.npz")
        self.prior = PosePrior(prior_file, [m.joint(j).name[len(P):] for j in hinge]) if prior_file.exists() else None
        full = [m.joint(j).name[len(P):] for j in hinge]
        self.ham = [(s, 6 + full.index(s + "_knee")) for s in "LR"]
        self.leg_q = [(self.hq[full.index(s + "_hip_flex")], self.hq[full.index(s + "_knee")]) for s in "LR"]
        flex = self.hi[6 + full.index("L_hip_flex")] / np.radians(min(ROM["hip_flex"][1], 170))   # the climber's flex
        self.flex = flex
        self.slr = np.radians(SLR_DEG) * flex

    def hamstring(self, x=None):
        """How far (rad, >= 0) the pose is past each posture limit, in the order of LIMIT_KO: per side the thigh raised past
        what the hamstrings allow and the knee folded past what the front of the thigh allows, then the legs apart.
        Hamstrings: per side, how far the thigh is raised past what the hamstrings / adductors allow at that knee
        angle (>= 0). Raised = angle between the thigh and the pelvis's down axis, so flexion and abduction
        count together (a leg can't go up sideways past the limit either). x=None: the pose already set."""
        if x is not None:
            self.set_x(x)
        Rp = self.d.xmat[self.bid["pelvis"]].reshape(3, 3)
        out = []
        for s, k in self.ham:
            v = Rp.T @ (self.d.xpos[self.bid[s + "_shank"]] - self.d.xpos[self.bid[s + "_thigh"]])
            up = np.arccos(np.clip(-v[2] / np.linalg.norm(v), -1, 1))    # 0 = hanging straight down
            out.append(max(0.0, up - (self.slr + HAM_SLOPE * self.d.qpos[self.hq[k - 6]])))
        # same idea for the front of the thigh (hip extended -> less knee flexion); order as LIMIT_KO
        q = self.d.qpos
        out += [max(0.0, q[kn] - (np.radians(RF_DEG) * self.flex + RF_SLOPE * q[hf])) for hf, kn in self.leg_q]
        # legs apart: the angle between the thighs (more with bent knees), and between the hip -> toe lines
        hip = [self.d.xpos[self.bid[s + "_thigh"]] for s in "LR"]
        apart = lambda a, b: np.arccos(np.clip(a @ b / np.linalg.norm(a) / np.linalg.norm(b), -1, 1))
        thighs = apart(*(self.d.xpos[self.bid[s + "_shank"]] - h for s, h in zip("LR", hip)))
        knees = sum(q[kn] for _, kn in self.leg_q)
        out.append(max(0.0, thighs - self.flex * SPREAD_K * min(np.radians(SPREAD_MAX), np.radians(SPREAD_DEG) + SPREAD_SLOPE * knees)))
        out.append(max(0.0, apart(*(self.site(l) - h for l, h in zip(("LF", "RF"), hip))) - self.flex * SPREAD_K * np.radians(LEGLINE_DEG)))
        bend = np.arccos(np.clip(self.trunk_line(self.d) @ self.trunk0, -1, 1))
        out.append(max(0.0, bend - self.flex * np.radians(TRUNK_DEG)))
        return out

    def trunk_line(self, d):
        """Unit pelvis -> mid-shoulder direction in the pelvis frame."""
        v = d.xmat[self.bid["pelvis"]].reshape(3, 3).T @ (
            (d.xpos[self.bid["L_uarm"]] + d.xpos[self.bid["R_uarm"]]) / 2 - d.xpos[self.bid["pelvis"]])
        return v / np.linalg.norm(v)

    def apply_limits(self, path, strength):
        """Replace the fixed torque table by sim 1's muscle-model limits: json {joint: {tmax_pos, tmax_neg, ...}} (Nm
        at strength 1; joint = full name 'L_hip_flex' or the short name 'hip_flex'; joints not in the file keep the
        table). tmax_pos is the capacity toward the upper joint limit, tmax_neg toward the lower. dof_lim becomes the
        mean (the motors of dynamics.py are symmetric). `curve` and `range_deg` are not used yet."""
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        data = data.get("joints", data)
        hinge = [self.m.joint(self.m.dof_jntid[i]).name[len(P):] for i in self.jr]
        for i, full in enumerate(hinge):
            e = data.get(full) or data.get(self.hnames[i])
            if not e:
                continue
            up, dn = float(e["tmax_pos"]) * strength, float(e["tmax_neg"]) * strength
            self.dof_lim[self.jr[i]] = (up + dn) / 2
            self.ratio_pos = self.ratio_pos.copy(); self.ratio_neg = self.ratio_neg.copy()
            self.ratio_pos[i], self.ratio_neg[i] = up / self.dof_lim[self.jr[i]], dn / self.dof_lim[self.jr[i]]

    def joint_caps(self, d):
        """Per hinge at the pose in d: torque capacity toward the upper limit, toward the lower limit, and the
        passive torque of stretched tissue (signed, toward mid-range). See END_STRENGTH / PASSIVE_END in body.py."""
        q, lo, hi = d.qpos[self.hq], self.lo[6:], self.hi[6:]
        band = END_TAPER * (hi - lo)
        L = self.dof_lim[self.jr]
        taper = lambda dist: END_STRENGTH + (1 - END_STRENGTH) * np.clip(dist / band, 0, 1)
        ramp = lambda u: np.expm1(3 * np.clip(u, 0, 1)) / np.expm1(3)
        w = np.radians(PASSIVE_DEG)
        passive = PASSIVE_END * L * (ramp((lo + w - q) / w) * (lo != 0) - ramp((q - (hi - w)) / w))
        return L * self.ratio_pos * taper(hi - q), L * self.ratio_neg * taper(q - lo), passive

    # --- pose <-> x = [root pos, root rotvec, hinge angles]
    def set_x(self, x):
        q = self.d.qpos
        a = self.root.qposadr[0]
        q[a:a + 3] = x[:3]
        q[a + 3:a + 7] = quat_of_rotvec(x[3:6])
        q[self.hq] = x[6:]
        mujoco.mj_kinematics(self.m, self.d)
        mujoco.mj_comPos(self.m, self.d)

    def com(self):
        return self.d.subtree_com[self.bid["pelvis"]]

    def site(self, limb):
        return self.d.site_xpos[self.sid[limb]]

    def from_wall(self, p_cm):
        """Wall-frame cm (x right, y up the panel, z out) -> world metres."""
        return self.wall_pos + self.wall_R @ (np.asarray(p_cm, float) / 100)

    def base(self, name):
        """The hold a contact name stands for (a shared-hold spot 'a+RH' is on hold 'a')."""
        return self.spots[name][0] if name in self.spots else name

    def share(self, hold, limb):
        """A second hand / foot on a hold another limb already holds (a match): it goes beside the first, 0.8 of
        its own width to its own side (hands squeeze together), and its centre may hang 2 cm past the hold's edge.
        Returns (spot name, None), or (None, (hold width, width needed)) when the hold is too narrow.
        ponytail: the first limb stays on the centre; side by side horizontally along the wall only."""
        u = self.along(hold)[0]
        if hold in self.extra:                        # no shape known: assume a 12 cm hold
            half = 0.06
        else:
            g = self.holds[hold]
            half = float(np.abs(self.d.geom_xmat[g].reshape(3, 3).T @ u) @ self.m.geom_aabb[g][3:])
        d = 0.8 * HUMAN["hand_w" if limb[1] == "H" else "foot_w"]
        if d > half + 0.02:
            return None, (2 * half, 2 * (d - 0.02))
        name = f"{hold}+{limb}"
        self.spots[name] = (hold, (1 if limb[0] == "R" else -1) * d * u)
        return name, None

    def panel(self, p):
        """The wall panel that counts at world point p: (its outward normal, how far p is in front of its plane, m;
        negative = inside the wall). The rule the three sims share (shared/03): of the panels whose outline p
        projects into, the one whose plane is nearest; if p projects into none, the panel whose outline is nearest.
        ponytail: the normal jumps where two panels meet (no blending)."""
        c, R = self.panel_at(p)
        return R[:, 2], float((p - c) @ R[:, 2])

    def panel_at(self, p):
        """(point, axes) of the wall panel that counts at p; axes columns = right along the wall, up along it, out."""
        if len(self.panels) == 1:
            c, R, _ = self.panels[0]
        else:
            def gap(panel):                           # (p misses the outline, distance to the plane / the outline)
                c, R, poly = panel
                q = R.T @ (p - c)
                off = 0.0 if poly is None else outside(q[:2], poly)
                return off > 0, np.hypot(off, q[2])
            c, R, _ = min(self.panels, key=gap)
        return c, R

    def along(self, name):
        """(side, up) along the wall at a hold / spot: the axes of its panel, or, where the wall data gives the
        hold its own wall face, the horizontal and uphill directions in that face."""
        c, n = self.hold_frame(name)
        R = self.panel_at(c)[1]
        return (R[:, 0], R[:, 1]) if np.array_equal(n, R[:, 2]) else in_plane(n)

    def hold_frame(self, name):
        """(centre, outward wall normal there) of a hold, a smear spot, a match spot or a coordinates-only hold.
        The normal is that of the wall panel the hold sits on (a match spot: its hold's)."""
        if name in self.spots:
            hold, off = self.spots[name]
            c, n = self.hold_frame(hold)
            return c + off, n
        if name in self.smears:
            c = self.smears[name].copy()
        elif name in self.extra:
            c = self.extra[name].copy()
        else:
            c = self.d.geom(f"hold_{name}").xpos.copy()
            n = self.hold_info.get(name, {}).get("wall_normal")
            if n is not None:                         # the wall data gives the wall face at this hold (it can
                return c, np.asarray(n, float)        # differ from the panel: a hold on a volume, at a seam)
        return c, self.panel(c)[0].copy()

    def snap(self, xyz, problem=None):
        """Nearest usable hold to a predicted point (skips noise pieces and, with a problem, other problems'
        holds). Returns (hold or None, distance m, corrected): within snap_cm as is, up to snap_max_cm moved
        onto the nearest hold and flagged, beyond that None (the point is in the air)."""
        ok = {k: i for k, i in self.holds.items() if not self.hold_info.get(k, {}).get("noise")
              and (problem is None or problem in self.hold_info.get(k, {}).get("problems", [problem]))}
        dist = {k: np.linalg.norm(self.d.geom_xpos[i] - xyz) for k, i in ok.items()}
        k = min(dist, key=dist.get)
        if dist[k] <= HUMAN["snap_cm"] / 100:
            return k, dist[k], False
        return (k, dist[k], True) if dist[k] <= HUMAN["snap_max_cm"] / 100 else (None, dist[k], False)

    def set_level(self, k):
        """JAW_RULE step (STAGES). 1 = 까치발: ankle plantarflexion up to PF_TOE_DEG (scaled by the climber's flex) and the foot may
        turn that far on its toe; 2 = also 홀드 윗면: every foot goes to the top face of its hold (opts). 0 = back to the table."""
        if not hasattr(self, "_pf"):
            self._turn0 = float(GRIP_TURN["F"])
            self._toe = [(self.sid[l], float(self.m.site_pos[self.sid[l]][1])) for l in ("LF", "RF")]
            hinge = [j for j in range(self.m.njnt) if self.m.jnt_type[j] == mujoco.mjtJoint.mjJNT_HINGE and self.m.joint(j).name.startswith(P)]
            self._pf = [(6 + i, j, float(self.m.jnt_range[j, 0])) for i, j in enumerate(hinge) if self.m.joint(j).name.endswith("_ankle")]
        for i, j, lo0 in self._pf:
            self.m.jnt_range[j, 0] = self.lo[i] = lo0 * (PF_TOE_DEG / -ROM["ankle"][0] if k >= 1 else 1.0)
        GRIP_TURN["F"] = max(self._turn0, np.radians(PF_TOE_DEG)) if k >= 1 else self._turn0
        for sid, y0 in self._toe:                     # level 1: the contact point is the toe tip (y0 is 0.70 x foot)
            self.m.site_pos[sid][1] = y0 * (TOE_TIP / 0.70 if k >= 1 else 1.0)
        mujoco.mj_forward(self.m, self.d)
        if (self.level >= 2) != (k >= 2):
            self._opts.clear()
        self.level = k

    def opts(self, limb, hold):
        """Contact options of this limb on a hold with grip / push-face data (real wall), best guess first (the
        target spot and the starting choice); None for any other hold. shared/03: a hand may take a grip (pull
        up to weight x grip_bw x coef, less by cos of the angle off `dir`) or press a face; a foot only presses.
        A face: force along its normal within the friction cone, normal force <= weight x min(1, area / ref)."""
        info = self.hold_info.get(self.base(hold))
        if not info or info.get("grips") is None and info.get("push_faces") is None or hold in self.smears:
            return None
        key = (limb[1], self.base(hold))                  # (level >= 2 changes the feet: set_level clears this cache)
        if key not in self._opts:
            out = []
            if limb[1] == "H":
                pick = lambda g: -grip_coef(g)
                if HOOK:                                  # which grip the hand goes to: one it can hang on, not the best coef alone
                    # A hanging hand pulls its hold down and a little toward the climber. By coef alone H050's first grip
                    # was the undercut 9 cm below the hold centre (pull up): the hand went to the bottom of the jug. Rank by
                    # coef x (1 + cos(dir, down + 0.3 x out of the wall)) / 2: a top lip first, a side grip before an undercut.
                    _, nw0 = self.hold_frame(self.base(hold))
                    want = np.array([0.0, 0.0, -1.0]) + 0.3 * nw0
                    want /= np.linalg.norm(want)
                    pick = lambda g: -grip_coef(g) * (1 + float(np.asarray(g["dir"], float) @ want)) / 2
                for g in sorted(info.get("grips") or [], key=pick):
                    ax = -np.asarray(g["dir"], float)
                    line = np.asarray(g["b_m"], float) - np.asarray(g["a_m"], float)
                    line /= np.linalg.norm(line) + 1e-12
                    back = (ax @ line) * line - ax            # perpendicular to the jaw line, on the side the hand pulls (+dir): palm and forearm below a jug's lip
                    back /= np.linalg.norm(back) + 1e-12
                    back_fit = back.copy()                    # the HANDFIT direction, kept for SIM2_HOOK_MOVER
                    mid = np.asarray(g["mid_m"], float)
                    # the hook way (fingertips into the jaw, palm out of the stone) is computed for every grip: SIM2_HOOK picks it for
                    # the judgement, the viewer (SIM2_VIEW_HOOK) always draws the hand this way
                    nrm = np.cross(line, -ax)
                    nrm /= np.linalg.norm(nrm) + 1e-12
                    c0, nw = self.hold_frame(self.base(hold))
                    s = nrm @ nw if abs(nrm @ nw) >= 0.3 else nrm @ (mid - c0)
                    nrm = nrm if s >= 0 else -nrm
                    tilt = np.radians(HOOK_TILT)
                    back_hook = np.cos(tilt) * back + np.sin(tilt) * nrm
                    back_hook /= np.linalg.norm(back_hook) + 1e-12
                    tip_hook = mid - HOOK_IN.get(g.get("depth"), 0.01) * ax
                    edge = JAW_EDGES.get(str(self.base(hold)), {}).get(str(g.get("index")))
                    if edge:                                  # the lip found on the mesh
                        tip_hook = np.asarray(edge[:3], float) - JAW_PAST * ax
                    tip = mid
                    if HOOK:
                        back, tip = back_hook, tip_hook
                    out.append(dict(kind="grip", pos=mid, axis=-np.asarray(g["dir"], float), back=back, back_fit=back_fit, tip=tip, line=line,
                                    back_hook=back_hook, tip_hook=tip_hook,
                                    mu=None, cap=self.grip * grip_coef(g), rings=GRIP_RING_DEG, gmode=grip_mode(g),
                                    label=f"입구 {g.get('index', len(out))} (coef {grip_coef(g)})"))
            faces = []
            for i, f in enumerate(info.get("push_faces") or []):
                af = min(1.0, f["area_m2"] / AREA_REF[limb[1]])
                faces.append(dict(kind="face", pos=np.asarray(f["center_m"], float), axis=np.asarray(f["normal"], float),
                                  mu=float(self.wall_mu[limb[1]]), cap=self.mass * G * af, rings=None,
                                  label=f"면 {f.get('index', i)} (넓이 {1e4 * f['area_m2']:.0f} cm²)", af=af, facing=f.get("facing")))
            if GRIP_ONLY and limb[1] == "H" and out and self.base(hold) not in self.jaw_free:     # 11/17 (주하님): a hand on a hold that has a jaw takes a jaw, never a face
                faces = []
            if limb[1] == "F" and self.level >= 2:        # 홀드 윗면: the highest upward-facing face first
                up = [o for o in faces if o["axis"][2] > 0.3]
                out += sorted(up, key=lambda o: -o["pos"][2]) + [o for o in faces if o["axis"][2] <= 0.3]
            else:
                out += sorted([o for o in faces if o["facing"] != "top"], key=lambda o: (-o["af"], -o["axis"][2]))
            for o in out:
                o["axis"] = o["axis"] / np.linalg.norm(o["axis"])
            self._opts[key] = out
        return self._opts[key]

    def hook_on(self, limb):
        """Is this limb placed the HOOK way (all hands, or with SIM2_HOOK_MOVER only the one moving now)?"""
        return HOOK and (not HOOK_MOVER or limb in self.moving)

    def target(self, hold, limb=None):
        if hold in self.smears:                       # the smear spot is where the toe point already is
            return self.smears[hold].copy()
        o = self.opts(limb or ("LH" if (self.hold_info.get(self.base(hold)) or {}).get("grips") else "LF"), hold)
        if o:                                         # real wall: the spot of the best-guess grip / face
            p = o[0]["pos"] + SEAT * o[0]["axis"] + (self.spots[hold][1] if hold in self.spots else 0.0)   # (a match: beside the first limb)
            if FOOT_SEAT and (limb or "LH")[1] == "F":
                p = p + FOOT_SEAT * o[0]["axis"]
            if PALM_LINE and (limb or "LH")[1] == "H" and o[0]["kind"] == "grip":
                return p                                  # the palm centre on the jaw line: no offset
            if self.hook_on(limb or "LH") and (limb or "LH")[1] == "H" and o[0]["kind"] == "grip":    # the site is the middle of the hand
                p = p - o[0]["pos"] + o[0]["tip"] + HOOK_PALM * self.hand_len * o[0]["back"]
            elif HANDFIT and (limb or "LH")[1] == "H":
                p = p + (HAND_BACK * self.hand_len * (o[0]["back_fit"] if HOOK_MOVER else o[0]["back"]) if o[0]["kind"] == "grip"
                         else FACE_HAND_BACK * o[0]["axis"])
            return p
        c, n = self.hold_frame(hold)
        # limb end rests on the hold's outer face: 3 cm out of the centre of a dummy hold, the box depth of a real one
        return c + self.hold_info.get(self.base(hold), {}).get("face_m", 0.03) * n

    def active_pairs(self, contacts=None):
        """Indices of the pairs that count with these contacts: not a hand / foot against the hold it is on or
        may sit in (self.allow), not noise pieces."""
        on = {l: self.base(h) for l, h in (contacts or {}).items()}
        ok = {l: self.may_touch(l, on.get(l)) for l in LIMBS}
        keep, tol, depth = [], None, OWN_DEPTH
        hook = HOOK and HOOK_DEPTH is not None
        if depth is not None or hook:
            tol = self.pair_tol.copy()
        for i, (limb, hold) in enumerate(self.pair_hold):
            noise = hold is not None and self.hold_info.get(hold, {}).get("noise")
            arm = self.pair_arm[i]
            if hold is None or not (noise or (limb and hold in ok[limb]) or (
                    self.arm_skip and arm and hold in ok[arm])):
                keep.append(i)
            elif hook and not noise and (limb and limb[1] == "H" and hold in ok[limb] and (not HOOK_MOVER or limb in self.moving)
                                         or HOOK_ARM and arm and arm[1] == "H" and hold in ok[arm]
                                         and (not HOOK_MOVER or arm in self.moving)):
                keep.append(i)                        # SIM2_HOOK: a hand / forearm may sink into its own hold only HOOK_DEPTH
                tol[i] = max(tol[i], HOOK_DEPTH)
            elif depth is not None and limb and not noise and hold in ({on.get(limb)} | set(self.allow.get(limb, ())))                     and not (HOOK_MOVER and limb[1] == "H" and limb not in self.moving):   # (a hand placed the HANDFIT way sits deep in the stone: no limit)
                keep.append(i)                        # the hold it is on: it may sink in, but only `depth`
                tol[i] = max(tol[i], depth)
        act = np.array(keep, dtype=int).view(Act)
        act.tol = tol
        return act

    def may_touch(self, limb, on=None):
        """Holds this hand / foot may be inside: the one it is on, the ones allowed for this move (self.allow), and
        for each of those the holds whose box holds the grabbed spot (self.nest; only that limb, shared/03)."""
        mine = set(self.allow.get(limb, ())) | ({on} if on else set())
        return mine.union(*(self.nest.get(h, ()) for h in mine))

    def collisions(self, contacts=None, act=None):
        """Overlap past its allowance (m, >= 0) for every pair in self.pairs, in that order, at the pose set now.
        contacts: limb -> hold the limb is on (it may sit in that hold); self.allow adds more per limb.
        act: active_pairs(contacts), when the caller already has it (the IK calls this thousands of times)."""
        m, d = self.m, self.d
        act = self.active_pairs(contacts) if act is None else act
        if getattr(self, "_act_seen", None) is not act:          # the IK passes the same `act` thousands of times: slice once
            self._act_seen = act
            self._act_cache = (self.pair_a[act], self.pair_b[act], self.pair_r2[act])
            self._pa, self._pb = self.pair_a.tolist(), self.pair_b.tolist()
            self._pt = (getattr(act, "tol", None) if getattr(act, "tol", None) is not None else self.pair_tol).tolist()
        a, b, r2 = self._act_cache
        v = d.geom_xpos[a] - d.geom_xpos[b]
        out = np.zeros(len(self.pairs))
        pa, pb, pt, dist_fn = self._pa, self._pb, self._pt, mujoco.mj_geomDistance
        for i in act[np.einsum("ij,ij->i", v, v) < r2].tolist():   # bounding spheres overlap
            dist = dist_fn(m, d, pa[i], pb[i], 0.1, None)
            if -dist > pt[i]:
                out[i] = -dist - pt[i]
        return out

    def penetration(self, contacts=None):
        return float(self.collisions(contacts).max(initial=0.0))

    def geom_ko(self, g):
        name = self.m.geom(g).name
        if name.startswith("hold_"):
            return "홀드 " + name[5:]
        if g in self.obstacles:
            return "바닥" if name == "floor" else "벽"
        b = self.m.body(self.m.geom_bodyid[g]).name[len(P):]
        side = {"L": "왼 ", "R": "오른 "}.get(b[:1] if b[1:2] == "_" else "", "")
        return side + PART_KO.get(b.split("_")[-1], b)

    def hit(self, contacts=None):
        """What overlaps the most at the pose set now, in words, or None."""
        c = self.collisions(contacts)
        if c.max(initial=0.0) <= 0:
            return None
        i = int(c.argmax())
        return f"{self.geom_ko(self.pair_a[i])}-{self.geom_ko(self.pair_b[i])} {100 * c[i]:.0f} cm"

    def hit_geoms(self, contacts=None):
        """The two geoms that overlap the most at the pose set now (for drawing), or None."""
        c = self.collisions(contacts)
        if c.max(initial=0.0) <= 0:
            return None
        i = int(c.argmax())
        return int(self.pair_a[i]), int(self.pair_b[i])

    def blockers(self, limb, contacts=None, eps=0.01):
        """Holds the moving limb (its hand / foot and the two segments above it) touches, within eps, at the pose
        set now, besides the holds anyone is on: what a reach that fell short was pressed against."""
        chain = {"H": ("uarm", "farm", "hand"), "F": ("thigh", "shank", "foot")}[limb[1]]
        mine = {f"{P}{limb[0]}_{part}" for part in chain}
        used = {self.base(h) for h in (contacts or {}).values()} | self.allow.get(limb, set())
        out = []
        for i, (a, b) in enumerate(zip(self.pair_a, self.pair_b)):
            hold = self.pair_hold[i][1]
            if hold is None or hold in used or self.hold_info.get(hold, {}).get("noise") \
                    or self.m.body(self.m.geom_bodyid[a]).name not in mine:
                continue
            if np.linalg.norm(self.d.geom_xpos[a] - self.d.geom_xpos[b]) < self.rb[a] + self.rb[b] + eps \
                    and mujoco.mj_geomDistance(self.m, self.d, a, b, 0.1, None) < eps:
                out.append(self.geom_ko(b))
        return sorted(set(out))

    def path_point(self, limb, p0, p1, s):
        """Where the moving hand / foot is at s in [0, 1]: straight from p0 to p1, LIFT off the wall mid-way, bent
        sideways by self.bend (m along the wall's x; 0 unless the straight path failed), and pushed out over any
        hold it would pass through (the hold's box grown by the hand size; not its start and target holds).
        ponytail: over (along the wall normal) or one sideways bow; no real path planning."""
        p = (1 - s) * p0 + s * p1
        R = self.panel_at(p)[1]                       # off the wall panel the limb is passing
        n = R[:, 2]
        p = p + np.sin(np.pi * s) * (LIFT * n + self.bend * R[:, 0])
        r = 0.05                                      # hand / foot size around its end point
        free = self.may_touch(limb)
        for k, g in self.holds.items():
            if k in free or self.hold_info.get(k, {}).get("noise"):
                continue
            for g in self.parts.get(k, [g]):          # the hold's convex pieces (real wall), else its box
                R = self.d.geom_xmat[g].reshape(3, 3)
                half = self.m.geom_aabb[g][3:] + r
                q = R.T @ (p - self.d.geom_xpos[g]) - self.m.geom_aabb[g][:3]     # in the piece's box frame
                if np.all(np.abs(q) < half):          # inside: move out along the wall normal to the box face
                    nl = R.T @ n
                    t = min((np.sign(nl[i]) * half[i] - q[i]) / nl[i] for i in range(3) if abs(nl[i]) > 1e-9)
                    p = p + (t + 0.01) * n
                    self.detour.add(k)
        return p

    # --- reach
    def ik(self, x0, fixed: dict, free: dict | None = None, com_at=None, pelvis_at=None, w=300.0, orient=None,
           w_free=10.0, prior=True, style=True, hip_d=0.25, hint=None, w_hint=5.0, w_com=3.0, com_xy=None):
        """Limb ends in `fixed` (limb -> hold) stay on their holds and the body stays out of the wall (weight 300,
        effectively hard); `free` limbs (limb -> world point) only reach toward their point (weight 10), so an
        unreachable point leaves the fixed limbs where they are. Returns x, max fixed drift, max free miss, penetration."""
        tf = {l: self.target(h, l) for l, h in fixed.items()}
        # Gripped hands / feet keep roughly the orientation they had when they took the hold: free within
        # GRIP_TURN (a foot pivots on its toe, a hand shifts a little on a jug), past it 1 rad counts like 10 cm.
        # orient: limb -> 3x3, for fixed limbs only.
        ro = {l: R for l, R in (orient or {}).items() if l in fixed}
        fingers = {}                                  # HANDFIT: hand -> direction its fingers should point (wrist -> fingertips)
        if HANDFIT:
            for l, h in fixed.items():
                o = self.opts(l, h) if l[1] == "H" else None
                if o and o[0]["kind"] == "grip":
                    fingers[l] = -(o[0]["back"] if self.hook_on(l) or not HOOK_MOVER else o[0]["back_fit"])
        laterals = {}                                 # PALM_LINE: hand -> the jaw line its width axis should be parallel to
        if PALM_LINE:
            for l, h in fixed.items():
                o = self.opts(l, h) if l[1] == "H" else None
                if o and o[0]["kind"] == "grip":
                    laterals[l] = o[0]["line"]
        tp = free or {}
        c = np.mean(list(tf.values()) + list(tp.values()), 0)
        n, v_up = self.wall_axes(fixed.values())
        side = np.cross(v_up, n)
        com_at = c if com_at is None else com_at

        act = self.active_pairs(fixed)
        tr_free = {l: 1 + 2 * np.cos(GRIP_TURN[l[1]]) for l in ro}   # trace of a turn at the free limit
        zero3 = np.zeros(3)

        def res(x):
            self.set_x(x)
            r = [w * (self.site(l) - t) for l, t in tf.items()] + [w_free * (self.site(l) - p) for l, p in tp.items()]
            pen = self.collisions(fixed, act)
            torso = self.d.xmat[self.bid["torso"]].reshape(3, 3)
            pelvis = self.d.xpos[self.bid["pelvis"]]
            d_wall = self.panel(pelvis)[1]
            # Hard: the pelvis centre cannot come closer to the wall than hip_min (closer = flagging / kicking).
            extra = [[w * max(0.0, self.hip_min - d_wall)], w * np.array(self.hamstring())]   # hard: hamstrings
            if pelvis_at is not None:
                extra.append(3 * (pelvis - pelvis_at))
            for l, ln in laterals.items():            # the hand's width axis (local y of the hand site) parallel to the jaw line
                extra.append(W_LAT * np.cross(self.d.site_xmat[self.sid[l]].reshape(3, 3)[:, 1], ln))
            for l, fd in fingers.items():             # the hand's long axis (the site sits at -z of the hand) toward fd
                ax_h = -self.d.site_xmat[self.sid[l]].reshape(3, 3)[:, 2]
                if WRISTFIX:                          # half way between the forearm and the fingers' direction
                    fa = self.d.xpos[self.bid[l[0] + "_hand"]] - self.d.xpos[self.bid[l[0] + "_farm"]]
                    tg = fa / (np.linalg.norm(fa) + 1e-12) + fd
                    tg = tg / np.linalg.norm(tg) if np.linalg.norm(tg) > 0.3 else fd
                    extra.append(W_ALIGN_SOFT * (ax_h - tg))
                else:
                    extra.append(W_ALIGN * (ax_h - fd))
            for l, R in ro.items():
                Rd = R.T @ self.d.site_xmat[self.sid[l]].reshape(3, 3)
                if Rd[0, 0] + Rd[1, 1] + Rd[2, 2] >= tr_free[l]:     # inside the free turn: no pull
                    extra.append(zero3)
                    continue
                rv = rotvec_of(Rd)
                ang = np.linalg.norm(rv) + 1e-12
                extra.append(0.1 * w * max(0.0, ang - GRIP_TURN[l[1]]) * rv / ang)
            if self.prior is not None:
                nll = self.prior.nll(x[6:])
                # Hard, always: no pose past what real climbers were seen in (prior=False only drops the pull
                # toward typical poses, so a reach check still can't cheat with a pose nobody takes).
                extra.append([0.1 * w * max(0.0, nll - NLL_IK)])
                if prior:
                    extra.append([W_PRIOR * np.sqrt(nll + 1e-9)])
            if hint:                                  # predicted pose: pull each keypoint toward it
                extra += [w_hint * (self.keypoint(k) - q) for k, q in hint.items()]
            if style:                                 # placement wish: hips hip_d off the wall, centre of mass
                if com_xy is None:                    # at com_at sideways, or over the ground point com_xy,
                    com_r = [w_com * (self.com() - com_at) @ side]
                else:
                    off = self.com()[:2] - com_xy
                    com_r = [w_com * off[0], w_com * off[1]]
                extra += [[2 * (d_wall - hip_d)] + com_r,
                          0.5 * (torso[:, 2] - v_up), 0.5 * (torso[:, 1] + n)]         # trunk along the wall
            return np.concatenate(r + [w * pen, 0.03 * x[6:]] + extra)

        x0 = np.clip(x0, self.lo + 1e-6, self.hi - 1e-6)
        # tolerances 1e-5: mm-level accuracy is all the checks need (defaults 1e-8 cost ~2x the iterations)
        sol = least_squares(res, x0, bounds=(self.lo, self.hi), max_nfev=500, ftol=1e-5, xtol=1e-5, gtol=1e-5)
        self.set_x(sol.x)
        drift = max(np.linalg.norm(self.site(l) - t) for l, t in tf.items())
        miss = max([np.linalg.norm(self.site(l) - p) for l, p in tp.items()] + [0.0])
        return sol.x, drift, miss, self.penetration(fixed)

    def frame(self, x, contacts, phase, drift, pen, miss=0.0):
        """One checked waypoint: pose, loaded contacts, how well the contacts held, statics with those contacts.
        pen is measured here (body / hold / self overlap at this pose), whatever the caller passes."""
        lim = self.hamstring(x)                                    # sets the pose
        ham, ham_i = float(np.degrees(max(lim))), int(np.argmax(lim))
        pen, hit = self.penetration(contacts), self.hit(contacts)
        return {"x": x.copy(), "contacts": dict(contacts), "phase": phase, "drift": drift, "pen": pen, "hit": hit,
                "hit_geoms": self.hit_geoms(contacts) if hit else None,
                "miss": miss, "ham": ham, "ham_what": LIMIT_KO[ham_i],
                "nll": None if self.prior is None else float(self.prior.nll(x[6:])), **self.statics(x, contacts)}

    def keypoint(self, name):
        k = KEYMAP[name]
        return self.d.site(P + k[5:]).xpos if k.startswith("site:") else self.d.body(P + k).xpos

    def site_R(self, limb):
        return self.d.site_xmat[self.sid[limb]].reshape(3, 3).copy()

    def shift(self, x_from, x_to, contacts, steps, phase, orient=None, **kw):
        """Move the body from x_from to x_to with every contact held: pelvis led along a straight line, IK at each
        step, statics checked at each step (weight shift before a move, standing up after one)."""
        self.set_x(x_from)
        a = self.d.body(P + "pelvis").xpos.copy()
        self.set_x(x_to)
        b = self.d.body(P + "pelvis").xpos.copy()
        out, x = [], x_from
        for s in np.linspace(0, 1, steps + 1)[1:]:
            x, drift, _, pen = self.ik(x, contacts, pelvis_at=(1 - s) * a + s * b, orient=orient, **kw)
            out.append(self.frame(x, contacts, phase, drift, pen))
        return out

    def wall_axes(self, holds):
        """Mean outward normal of these holds and the up direction along the wall."""
        n = np.mean([self.hold_frame(h)[1] for h in holds], 0)
        n /= np.linalg.norm(n)
        up = np.array([0, 0, 1.0]) - n[2] * n
        return n, up / np.linalg.norm(up)

    def cone(self, limb, hold=None):
        """Friction cone (axis, mu) of the force a hold can put on this limb end.
        Axis: the hold's load_dir if the wall data gives one (the climber loads the hold along load_dir, so the
        hold pushes back along -load_dir); else a generic jug for hands (hold pulls the hand up and into the
        wall: on an overhang the feet push out and the hands must pull in) and a generic foothold for feet
        (hold top tilted 45 deg). mu: the hold's mu combined with skin (hands) or shoe rubber (feet) by the
        geometric mean sqrt(mu_person * mu_hold), unless it was measured as a hand-hold pair; without a hold
        mu, the generic 1.2 (jug) / 0.8. ponytail: one combination rule; replace with measured pairs."""
        info = self.hold_info.get(self.base(hold), {})
        n = self.wall_R[:, 2] if hold is None else self.hold_frame(hold)[1]
        o = self.opts(limb, hold) if hold is not None else None
        if o:                                         # real wall: the best-guess option (the controller's view)
            return o[0]["axis"].copy(), float(self.wall_mu[limb[1]])
        if hold in self.smears:                       # sole (or palm) against the bare wall: push only
            if self.wall_mu:                          # measured for hand / shoe on this wall: used as it is
                return n.copy(), float(self.wall_mu[limb[1]])
            return n.copy(), float(np.sqrt(HUMAN["skin_mu" if limb[1] == "H" else "shoe_mu"] * WALL_MU))
        up = np.array([0, 0, 1.0]) - n[2] * n
        up /= np.linalg.norm(up)
        a = up - n if limb[1] == "H" else n + up
        if info.get("load_dir") is not None:
            a = -(self.wall_R @ np.asarray(info["load_dir"], float))
        mu = 1.2 if limb[1] == "H" else 0.8
        if info.get("mu") is not None:
            person = HUMAN["skin_mu"] if limb[1] == "H" else HUMAN["shoe_mu"]
            hold_mu = info["mu"][limb[1]] if isinstance(info["mu"], dict) else info["mu"]   # {"H", "F"} or one value
            mu = hold_mu if info.get("mu_is_pair") else float(np.sqrt(person * hold_mu))
        return a / np.linalg.norm(a), mu

    def cones(self, limb, hold):
        """Every cone this contact can push / pull in, as ((axis, mu), counts toward the pull cap). A hand: its
        cone. A foot: its push cone, plus on a hold marked `hook` a hand-like pulling cone (heel / toe hook)."""
        out = [(self.cone(limb, hold), limb[1] == "H")]
        if limb[1] == "F" and self.hold_info.get(self.base(hold), {}).get("hook"):
            out.append(((self.cone(limb[0] + "H", hold)[0], self.cone(limb, hold)[1]), True))
        return out

    def pull_cap(self, limb, hold):
        """Max pulling force of this contact, N (None = no cap): a hand by hold type, a foot only when hooking."""
        info = self.hold_info.get(self.base(hold), {})
        if limb[1] == "H":
            return self.grip * GRIP_TYPE.get(info.get("type"), 1.0)
        return self.grip * HOOK_BW / self.grip_bw if info.get("hook") else None

    def initial_x(self, targets):
        c = np.mean([self.target(h) for h in targets.values()], 0)
        n = np.mean([self.hold_frame(h)[1] for h in targets.values()], 0)
        x = np.zeros(6 + len(self.hq))
        x[:3] = c + 0.35 * n
        start = {"shoulder_flex": 2.5, "hip_flex": 0.6, "knee": 0.9, "hip_abd": 0.4, "elbow": 0.3}  # arms up, knees bent
        x[6:] = [start.get(n, 0.0) for n in self.hnames]
        return x

    # --- hold: min t s.t. root wrench balanced, |tau_j| <= t * limit_j, hand pull <= t * grip
    def statics(self, x, contacts: dict):
        self.set_x(x)
        self.d.qvel[:] = 0
        mujoco.mj_forward(self.m, self.d)
        bias = self.d.qfrc_bias.copy()                # gravity only (qvel = 0)
        pick = {}
        best = self.balance(self.d, contacts, bias, PLAN_MARGIN, pick)
        for l, h in contacts.items():                 # shared/03: every grip / face of a hold is tried, the least
            o = self.opts(l, h)                       # effort wins, one per limb (one pass over the limbs)
            for i in range(1, len(o or ())):
                r = self.balance(self.d, contacts, bias, PLAN_MARGIN, {**pick, l: i})
                if r["t"] < best["t"] - 1e-9:
                    best, pick = r, {**pick, l: i}
        return best

    def contact_specs(self, l, h, idx=0):
        """What the contact of limb l on hold h can do, as (axis, mu, rings, cap, kind): force edges in a friction
        cone (mu) or in rings of angles off the axis (a grip), and the cap on the weighted edge sum (None = no
        cap; it scales with t like the joint limits). kind: grip (force / cos of its angle, the pull reduced
        off `dir`), face (normal part, area factor), pull (old generic hand / hook cap, edges as they are)."""
        o = self.opts(l, h)
        if o is not None:
            o = o[idx]
            return [(o["axis"], o["mu"], o["rings"], o["cap"], "grip:" + o["gmode"] if o["kind"] == "grip" else o["kind"])]
        return [(axis, mu, None, self.pull_cap(l, h) if is_pull else None, "pull") for (axis, mu), is_pull in self.cones(l, h)]

    def balance(self, d, contacts, bias, margin, pick=None):
        """LP: can contact forces in the friction cones (x margin), grip / twist caps and joint torques within
        limits produce the generalized force `bias` (gravity for statics; M qacc + bias for a moving body)?
        Minimises t = worst joint torque or hand pull / its limit; t <= 1 means yes."""
        nv = self.m.nv
        for l, h in contacts.items():
            if self.opts(l, h) == []:                 # a hold with data but no grip / face this limb can use
                return {"t": float("inf"), "worst": f"{l}: 잡거나 누를 면 없음"}
        cols, owner, edges, mcols, along, caps = [], [], [], [], [], []
        for l, h in contacts.items():
            jac, jacr = np.zeros((3, nv)), np.zeros((3, nv))
            mujoco.mj_jacSite(self.m, d, jac, jacr, self.m.site(P + l).id)
            for axis, mu, rings, cap, kind in self.contact_specs(l, h, (pick or {}).get(l, 0)):
                axis = axis / np.linalg.norm(axis)
                es = [axis] if rings is None and mu == 0 else (
                    [e for th in rings for e in (cone(axis, np.tan(np.radians(th))) if th else [axis])] if rings
                    else cone(axis, margin * mu))
                first = len(cols)
                for e in es:
                    cols.append(jac.T @ e)
                    owner.append(l)
                    edges.append(e)
                    along.append(e @ axis)
                if cap is not None:                   # row: sum(w * edge force) <= t * cap
                    ca = np.maximum(np.array(along[first:]), 1e-3)
                    gm = kind.split(":")[1] if kind.startswith("grip") else None   # grip:<cos|sqrt|none|cap40>
                    over = np.clip((np.degrees(np.arccos(np.clip(ca, -1, 1))) - CAP_DEG) / (90 - CAP_DEG), 0, 1)
                    cap40 = 1 / np.maximum(np.cos(over * np.pi / 2), 1e-3)
                    w = {"cos": 1 / ca, "sqrt": 1 / np.sqrt(ca), "none": np.ones(len(es)), "cap40": cap40}[gm] if gm else \
                        {"face": np.array(along[first:]), "pull": np.ones(len(es))}[kind]
                    caps.append((first, len(cols), w, cap))
            mcols += list(jacr.T.T)                   # contact moments about x, y, z
        k = len(cols)
        Gm = np.array(cols + mcols).T                 # generalized force per unit edge force / unit moment
        owner, edges = np.array(owner), np.array(edges)
        km = Gm.shape[1]
        jr = self.jr
        # muscles supply tau = bias - passive - contact forces; capacity depends on the joint angle and direction
        L_up, L_dn, passive = self.joint_caps(d)
        bias = bias.copy()
        bias[jr] -= passive
        if getattr(self, "_jnames", None) is None:
            self._jnames = [self.m.joint(self.m.dof_jntid[i]).name[len(P):] for i in jr]
        jk = np.array([not (self.ignore_wrist and "wrist" in n) for n in self._jnames])   # joints whose torque counts
        A_ub = np.r_[np.c_[-Gm[jr][jk], -L_up[jk]], np.c_[Gm[jr][jk], -L_dn[jk]]]
        b_ub = np.r_[-bias[jr][jk], bias[jr][jk]]
        for first, last, w, cap in caps:              # edges are unit vectors, so their weighted sum bounds the force
            row = np.zeros(km + 1)
            row[first:last], row[km] = w, -cap
            A_ub = np.r_[A_ub, [row]]
            b_ub = np.r_[b_ub, 0]
        along = np.array(along)
        for l in contacts:                            # shared/02: a held hand / foot carries >= MIN_FORCE_BW body weights
            A_ub = np.r_[A_ub, [np.r_[-(owner == l).astype(float) * along, np.zeros(km - k), 0.0]]]
            b_ub = np.r_[b_ub, -MIN_FORCE_BW * self.mass * G]
        # ponytail: a point contact cannot stop the body swinging round the line through the other two
        # contacts (barn door); allow a small grip / toe moment per contact, fixed caps, not scaled by strength.
        mcap = [margin * CONTACT_NM[l[1]] for l in contacts for _ in range(3)]
        c = np.r_[np.full(k, 1e-4), np.zeros(km - k), 1.0]
        A_eq = np.c_[Gm[:6], np.zeros(6)]
        bounds = [(0, None)] * k + [(-c_, c_) for c_ in mcap] + [(0, None)]
        r = linprog(c, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=bias[:6], bounds=bounds, method="highs")
        if r.status != 0:
            return {"t": float("inf"), "worst": "균형 불가"}
        sol, split_info = r.x, None
        if getattr(self, "split", SPLIT) == "even":
            sol, split_info = self.even_split(sol, A_ub, b_ub, A_eq, bias[:6], bounds, Gm[jr][jk], L_up[jk], L_dn[jk],
                                              bias[jr][jk], caps)
        lam, t = sol[:k], sol[km]
        tau = bias - Gm @ sol[:km]
        ratio = np.maximum(tau[jr] / L_up, -tau[jr] / L_dn) * jk      # (an ignored joint shows 0)
        worst = self.m.joint(self.m.dof_jntid[jr[ratio.argmax()]]).name[len(P):]
        forces = {l: round(float(np.linalg.norm(edges[owner == l].T @ lam[owner == l]) / (self.mass * G)), 2)
                  for l in contacts}
        out = {"t": round(float(t), 2), "worst": worst, "force_bw": forces, "tau": tau[jr].copy()}
        if getattr(self, "_jpart", None) is None:     # which body part (LA RA LL RL T) each hinge belongs to
            names = [self.m.joint(self.m.dof_jntid[i]).name[len(P):] for i in jr]
            self._jpart = [(n[0] + ("A" if n[2:].startswith(("shoulder", "elbow", "wrist")) else "L"))
                           if n[:2] in ("L_", "R_") else "T" for n in names]
        load = {}
        for part, r_ in zip(self._jpart, ratio):      # joint torque / limit, the worst of each part (for the viewer's colours)
            load[part] = max(load.get(part, 0.0), round(max(float(r_), 0.0), 2))
        out["limb_load"] = load
        used = {l: self.opts(l, h)[(pick or {}).get(l, 0)]["label"] for l, h in contacts.items() if self.opts(l, h)}
        if used:
            out["contact"] = used
        if split_info:
            out["split"] = split_info
        return out

    @staticmethod
    def even_split(sol, A_ub, b_ub, A_eq, b_eq, bounds, G, Lu, Ld, bj, caps):
        """SIM2_SPLIT=even, second LP: the same constraints with t held at the min-max t*, then the least sum of s_i^2
        over the load ratios s_i (one per counted joint: tau / limit up or down; one per grip cap: pull / cap).
        s_i^2 is bounded below by its tangent lines at SQ_KNOTS (z_i >= 2 p s_i - p^2). Returns (solution, a one-line
        report); the min-max sol unchanged if the LP fails."""
        km = len(bounds) - 1
        t_star = float(sol[km])
        nj, nc = G.shape[0], len(caps)
        ns = nj + nc
        n0 = km + 1
        nvar = n0 + 2 * ns
        pad = lambda A: np.c_[A, np.zeros((A.shape[0], 2 * ns))]
        rows, rhs = [pad(A_ub)], [b_ub]
        j = np.arange(nj)
        up = np.zeros((nj, nvar))                     # tau = bj - G lam <= Lu s
        up[:, :km], up[j, n0 + j] = -G, -Lu
        dn = np.zeros((nj, nvar))                     # -tau <= Ld s
        dn[:, :km], dn[j, n0 + j] = G, -Ld
        rows += [up, dn]
        rhs += [-bj, bj]
        for i, (first, last, w, cap) in enumerate(caps):
            row = np.zeros(nvar)
            row[first:last], row[n0 + nj + i] = w, -cap
            rows.append(row[None])
            rhs.append([0.0])
        for p in SQ_KNOTS:                            # 2 p s_i - z_i <= p^2
            tan = np.zeros((ns, nvar))
            tan[np.arange(ns), n0 + np.arange(ns)] = 2 * p
            tan[np.arange(ns), n0 + ns + np.arange(ns)] = -1
            rows.append(tan)
            rhs.append(np.full(ns, p * p))
        c = np.zeros(nvar)
        c[n0 + ns:] = 1.0
        bnd = list(bounds[:km]) + [(0, t_star * 1.001 + 1e-6)] + [(0, None)] * (2 * ns)
        r = linprog(c, A_ub=np.vstack(rows), b_ub=np.concatenate([np.ravel(v) for v in rhs]), A_eq=pad(A_eq), b_eq=b_eq,
                    bounds=bnd, method="highs")
        if r.status != 0:
            return sol, f"even failed (status {r.status}: {r.message}), min-max split kept"

        def sumsq(x):                                 # the objective, evaluated exactly, for a report
            tau = bj - G @ x[:km]
            s = [np.maximum.reduce([np.divide(tau, Lu, out=np.zeros(nj), where=Lu > 1e-9),
                                    np.divide(-tau, Ld, out=np.zeros(nj), where=Ld > 1e-9), np.zeros(nj)])]
            s += [np.array([w @ x[first:last] / cap for first, last, w, cap in caps])]
            return float(np.sum(np.concatenate(s) ** 2))

        out = r.x[:n0].copy()
        out[km] = t_star                              # the verdict stays the min-max one
        return out, (f"even ok: sum of squared loads {sumsq(sol):.3f} -> {sumsq(out):.3f}, "
                     f"max force change {np.max(np.abs(out[:km] - sol[:km])):.1f} N")


REACH_STEPS, SHIFT_STEPS = 8, 4
BEND = 0.35        # sideways bow tried when the path over a hold falls short, m (each side)
W_COM = 30.0       # IK weight of a chosen centre-of-mass position (the default wish is 3)
# (A bounded, Huber-style pull was tried on 11/11 to keep an unreachable target from dragging held limbs: it made
# the body stop short of placements it could reach - sample move 5 went borderline -> dynamic - so it is linear.)
LIFT = 0.12        # the moving limb arcs this far off the wall mid-path, m
DRIFT_MAX = 0.015  # a held contact may slide this much before the path counts as impossible, m
PEN_MAX = 0.01      # a hand / foot or the body may overlap a solid this much, m
# SIM2_TOL_CM=2.5 (11/17, option): the slide of a held limb (DRIFT_MAX) and the overlap (PEN_MAX) may be this many cm instead of 1.5 / 1 (hold mesh error ~ +-1 cm)
if os.environ.get("SIM2_TOL_CM"):
    DRIFT_MAX = PEN_MAX = float(os.environ["SIM2_TOL_CM"]) / 100
MISS_MAX = 0.03    # the moving limb must end this close to its hold, m


def endurance_s(u):
    """How long a static effort at fraction u of maximum can be held, seconds (Rohmert's curve: 6 s at 100%,
    ~50 s at 60%, ~2.5 min at 30%, no limit under 15%). Efforts past the maximum count as 2 s.
    ponytail: one curve for every muscle, no recovery between moves (a boulder problem is short); a
    critical-power model with rests if routes get long."""
    if u <= 0.15:
        return np.inf
    return max(2.0, 60 * (-1.5 + 2.1 / u - 0.6 / u ** 2 + 0.1 / u ** 3))


def borderline_why(t, joint):
    return f"한계 {100 * (t - 1):.0f}% 초과 ({joint}) · 한계값 오차 범위 안"


def worst(frames):
    return max(frames, key=lambda f: f["t"]) if frames else {"t": 0.0, "worst": "-"}


def com_targets(sim: Sim, keep: dict, side):
    """Where to try the centre of mass while only `keep` holds the body, as ik() keyword sets.
    Three contacts or more: five positions sideways around their centre. Two point contacts: gravity has to pass
    through the line between them (they can't stop a turn about that line), so five ground points under that line."""
    pts = [sim.target(h) for h in keep.values()]
    if len(pts) == 2:
        return [{"com_xy": ((1 - s) * pts[0] + s * pts[1])[:2]} for s in (0.2, 0.35, 0.5, 0.65, 0.8)]
    c = np.mean(pts, 0)
    return [{"com_at": c + shift * side} for shift in (-0.24, -0.12, 0.0, 0.12, 0.24)]


def place(sim: Sim, x, stance, keep, limb, hold, orient, x_reach):
    """Most stable body placement for this move: try pelvis-to-wall distances and sideways centre-of-mass shifts,
    score each by the worse statics load of letting go (old pose, 3 contacts) and arriving (limb on the new hold,
    3 contacts). Being open / one-sided / off the support triangle costs load, so it loses here by itself.
    The centre of mass is asked for firmly (W_COM): with the default soft wish the body never got under the one
    holding hand, and a plain three-point stance looked impossible.
    ponytail: a 3 x 5 grid at the two critical moments only; a finer or continuous search if verdicts hinge on it."""
    n, v_up = sim.wall_axes(stance.values())
    side = np.cross(v_up, n)
    targets = com_targets(sim, keep, side)
    best = (np.inf, 0.25, targets[len(targets) // 2])
    for d in (sim.hip_min, sim.hip_min + 0.08, sim.hip_min + 0.16):
        for com in targets:
            xp = sim.ik(x, stance, hip_d=d, orient=orient, prior=False, w_com=W_COM, **com)[0]
            t_go = sim.statics(xp, keep)["t"]
            if t_go >= best[0]:                       # letting go is already worse than the best placement
                continue
            xa, _, miss, _ = sim.ik(x_reach, keep, {limb: sim.target(hold)}, hip_d=d, orient=orient,
                                    w_free=300.0, prior=False, w_com=W_COM, **com)
            t_arrive = sim.statics(xa, keep)["t"] if miss < MISS_MAX else np.inf
            score = max(t_go, t_arrive)
            if score < best[0]:
                best = (score, d, com)
    return best[1], best[2]


def pose_check(sim: Sim, x, contacts: dict, hint: dict) -> dict:
    """Is the predicted pose one this body can take? Bone lengths against the model's, then the closest pose
    inside the joint ranges with the limbs on their holds: keypoints it cannot reach are reported."""
    notes, warns = [], []
    sim.set_x(x)
    bones = {}
    for name, (a, b) in BONES.items():
        if a in hint and b in hint:
            model = np.linalg.norm(sim.keypoint(a) - sim.keypoint(b))
            bones[name] = round(100 * (np.linalg.norm(hint[a] - hint[b]) / model - 1))
            if abs(bones[name]) > 100 * BONE_BAD:
                notes.append(f"{name} 길이 {bones[name]:+d}%")
            elif abs(bones[name]) > 100 * BONE_WARN:
                warns.append(f"{name} 길이 {bones[name]:+d}%")
    xf = sim.ik(x, contacts, w=10.0, prior=False, style=False, hint=hint, w_hint=30.0)[0]
    err = {k: np.linalg.norm(sim.keypoint(k) - q) for k, q in hint.items()}
    worst = max(err, key=err.get)
    if err[worst] > FIT_TOL:
        bad = [f"{KEY_KO[k]} {100 * e:.0f} cm" for k, e in sorted(err.items(), key=lambda t: -t[1]) if e > FIT_TOL]
        notes.append("관절 한계 안에서 못 맞춤: " + ", ".join(bad[:3]))
    return {"ok": not notes, "notes": notes, "warnings": warns, "bone_diff_pct": bones,
            "fit_rms_cm": round(100 * float(np.sqrt(np.mean(np.square(list(err.values()))))), 1),
            "worst": KEY_KO[worst], "worst_cm": round(100 * err[worst], 1)}


TRY_SPOTS = 3      # a move that does not reach is tried on this many other grips / faces of the hold (nearest first)
TOE_GAIN_CM = 7.0   # JAW_RULE: height a 까치발 adds over the table pose (ankle 60 deg + toe tip at 95% vs 45 deg at 70%, foot 24 cm: 6.5 cm)
LADDER_MAX_CM = 35  # JAW_RULE: a hand further than this from its jaw is a fail without the 까치발 / 윗면 steps (a hold is not higher than that)


def ladder_reach_cm(sim: Sim, stance: dict):
    """The most the 까치발 / 홀드 윗면 steps can add to a hand's reach, cm: the toe gain plus how much higher the top of a hold a foot
    stands on is than where the foot stands now. A move that falls short by more than this (+3 cm slack) is a fail without them."""
    gain = 0.0
    for l, h in stance.items():
        o = sim.opts(l, h) if l[1] == "F" else None
        info = sim.hold_info.get(sim.base(h)) if o else None
        up = [f for f in (info or {}).get("push_faces") or [] if f["normal"][2] > 0.3]
        if up:
            gain = max(gain, 100 * (max(f["center_m"][2] for f in up) - float(o[0]["pos"][2])))
    return TOE_GAIN_CM + gain


def move(sim: Sim, x, stance: dict, limb: str, hold: str, hint=None):
    """JAW_RULE (11/17): a hand move that does not reach is tried again at the next step (STAGES: 까치발, then 홀드 윗면); the
    first step that does not fail with `reach` is the result (info["stage"]). All steps fail: fail, why "턱에 손 안 닿음(...)".
    The sim stays in the step that worked (the next move of this candidate starts from that pose); grade_candidate resets it."""
    r = move_at(sim, x, stance, limb, hold, hint)
    if not JAW_RULE or limb[1] != "H":
        return r
    o = sim.opts(limb, hold)
    r[1]["stage"] = STAGES[sim.level] if not o or o[0]["kind"] == "grip" else "턱 없는 홀드(면)"
    if r[1]["verdict"] != "fail" or r[1].get("code") != "reach":
        return r
    lvl0, miss0 = sim.level, r[1]["reach_miss_cm"]
    cap = min(LADDER_MAX_CM, ladder_reach_cm(sim, stance) + 3)
    if miss0 > cap:                                   # no toe or hold top makes up for this much (a failing move costs 3x the time)
        r[1]["stage"] = "실패(윗면까지)"
        r[1]["why"] = f"턱에 손 안 닿음: {miss0} cm 모자람 (까치발·홀드 윗면으로 얻는 높이는 최대 약 {cap:.0f} cm라 시도 안 함)"
        return r
    global TRY_SPOTS
    spots, TRY_SPOTS = TRY_SPOTS, 1                   # the steps look at the nearest other grip only (time)
    try:
        for lvl in range(lvl0 + 1, 3):
            sim.set_level(lvl)
            r2 = move_at(sim, x, stance, limb, hold, hint)
            r2[1]["stage"] = STAGES[lvl]
            if r2[1]["verdict"] == "dynamic":         # reaches only at the body's limit AND only as a dyno: not credited (11/17 주하님; sure_1)
                r2[1].update(verdict="fail", code="reach", stage="실패(윗면까지)",
                             why=f"턱에 손 안 닿음: {STAGES[lvl]}로 닿지만 동적 동작이 필요한 한계 자세 (기본은 {miss0} cm 모자람) · " + r2[1]["why"])
                return r2
            if r2[1]["verdict"] != "fail" or r2[1].get("code") != "reach":
                r2[1]["why"] = f"{STAGES[lvl]}로 닿음 (기본은 {miss0} cm 모자람)" + (" · " + r2[1]["why"] if r2[1]["why"] else "")
                return r2
            if r2[1]["reach_miss_cm"] < r[1]["reach_miss_cm"]:
                r = r2
    finally:
        TRY_SPOTS = spots
    sim.set_level(lvl0)
    r[1]["stage"] = "실패(윗면까지)"
    r[1]["why"] = f"턱에 손 안 닿음(까치발·홀드 윗면까지 시도): {r[1]['reach_miss_cm']} cm 모자람"
    return r


def move_at(sim: Sim, x, stance: dict, limb: str, hold: str, hint=None):
    """move_one on the hold's best-guess spot; when that does not reach and the hold has other grips / faces
    (real wall, shared/03: the sim uses the one that works), the nearest others are tried and the best result kept."""
    frames, info = move_one(sim, x, stance, limb, hold, hint)
    o = sim.opts(limb, hold)
    if not o or len(o) < 2 or info["verdict"] != "fail" or info.get("code") != "reach":
        return frames, info
    sim.set_x(x)
    shoulder = sim.d.xpos[sim.bid[limb[0] + "_uarm"]].copy()
    orig, best = list(o), (frames, info)
    for alt in sorted([c for c in orig[1:] if c["kind"] == "grip" or not (JAW_RULE and limb[1] == "H")],
                      key=lambda c: np.linalg.norm(c["pos"] - shoulder))[:TRY_SPOTS]:
        o[:] = [alt] + [c for c in orig if c is not alt]   # target() reads o[0]
        r = move_one(sim, x, stance, limb, hold, hint)
        r[1]["spot"] = alt["label"]
        if r[1]["verdict"] != "fail":
            return r                                      # this spot works: it stays first
        if (r[1].get("reach_miss_cm") or 0) < (best[1].get("reach_miss_cm") or 0):
            best = r
    o[:] = orig
    return best


def move_one(sim: Sim, x, stance: dict, limb: str, hold: str, hint=None):
    """Check one move as a path. Phases, every waypoint solved by IK with the loaded contacts held and checked by
    statics with exactly those contacts:
      prepare  all four on, shift the body to the most stable placement for this move (place)
      reach    three on, the limb travels to the hold along an arc off the wall
      settle   all four on, stand into the climbing posture for the new stance
    Returns the frames and the verdict."""
    keep = {l: h for l, h in stance.items() if l != limb}
    new = {**stance, limb: hold}
    # each hand / foot may sit in the hold it is on even when unloaded (a flagged foot coming back), the moving
    # one also in its target; every other hold is solid
    sim.allow = {l: {sim.base(h)} for l, h in stance.items()} \
        | {limb: {sim.base(h) for h in (stance.get(limb), hold) if h}}   # (the limb may start in the air)
    sim.detour, sim.bend = set(), 0.0
    sim.set_x(x)
    orient = {l: sim.site_R(l) for l in stance}       # how each hand / foot sits on its hold now
    sim.moving = {limb}                               # (SIM2_HOOK_MOVER) the moving hand's spot is the hook one ...
    p1 = sim.target(hold, limb)
    sim.moving = set()                                # ... but the pose before the move (prepare) is the start pose: HANDFIT
    # 1. Can the hold be reached at all? Only joint limits, the wall, the held limbs and the pelvis-wall minimum
    #    count (no style wish, no pose prior), so stretching up with the hips in is allowed.
    #    Walked along the arc in steps: one jump from the start pose gets the IK stuck short of the hold.
    #    IK from one start can get stuck short of the hold, so it is tried a few ways (with the placement wish
    #    at two hip distances, and without it) and the closest reach counts.
    p_start = sim.site(limb).copy()

    def reach_try(**opt):
        xr, mr = x, np.inf
        for s in np.linspace(0, 1, REACH_STEPS + 1)[1:]:
            p = sim.path_point(limb, p_start, p1, s)
            xr, _, mr, _ = sim.ik(xr, keep, {limb: p}, orient=orient, prior=False, **opt)
        return mr, xr

    tries = []
    for opt in (dict(hip_d=sim.hip_min), dict(hip_d=sim.hip_min + 0.1), dict(style=False)):
        tries.append((reach_try(**opt), 0.0))
        if tries[-1][0][0] < MISS_MAX:                # it reaches: the other ways are not needed
            break
    went_round = min(t[0][0] for t in tries) >= MISS_MAX and bool(sim.detour)
    if went_round:                                    # going over a hold fell short: go round it
        for sim.bend in (BEND, -BEND):
            tries.append((reach_try(style=False), sim.bend))
            if tries[-1][0][0] < MISS_MAX:
                break
    guide = None
    if sim.arm_skip and min(t[0][0] for t in tries) >= MISS_MAX:   # (real wall only: on the dummy wall it flips fails to passes) stepping along the arc got stuck: one jump to the hold, and the steps
        # (the weak pull of the tries above settles for a compromise with the held limbs; pulling as hard as they are held
        # shows whether any pose reaches without sliding them), then lean toward that pose
        xj, dj, mj, pj = sim.ik(x, keep, {limb: p1}, orient=orient, prior=False, style=False, w_free=300.0)
        if mj < 0.01 and dj < 0.003 and pj < 0.005:       # (tight: with the usual 3 cm / 1.5 cm slack this lets a reach that should fail pass)
            tries.append(((mj, xj), 0.0))
            guide = xj
    (miss0, x_far), sim.bend = min(tries, key=lambda t: t[0][0])
    reachable = miss0 < MISS_MAX
    # 2. Most stable placement (only worth searching when the hold is reachable).
    hip_d, com = place(sim, x, stance, keep, limb, hold, orient, x_far) if reachable else (0.25, {})
    kw = dict(hip_d=hip_d, w_com=W_COM if com else 3.0, **com)
    x_prep = sim.ik(x, stance, orient=orient, **kw)[0]
    prep = sim.shift(x, x_prep, stance, SHIFT_STEPS, "prepare", orient, **kw)
    if worst(prep)["t"] > 1:                          # the weight shift itself can't be held: let go from here
        prep, x_prep = [], x
    sim.set_x(x_prep)
    p0 = sim.site(limb).copy()
    sim.moving = {limb}                               # from here (reach, settle) the moving hand is placed the hook way

    def reach_path(prior, kw=kw):
        out, xs = [sim.frame(x_prep, keep, "reach", 0.0, 0.0)], x_prep
        for i, s in enumerate(np.linspace(0, 1, REACH_STEPS + 1)[1:]):
            p = sim.path_point(limb, p0, p1, s)
            if reachable:                             # follow the path exactly; prior picks the human pose around it
                x0 = xs if guide is None else xs + (guide - xs) / (REACH_STEPS - i)   # a step toward the pose that reaches
                xs, drift, miss, pen = sim.ik(x0, keep, {limb: p}, orient=orient, w_free=300.0, prior=prior, **kw)
            else:                                     # only reach toward it, to show how close it gets
                xs, drift, miss, pen = sim.ik(xs, keep, {limb: p}, orient=orient, prior=False, style=False)
            out.append(sim.frame(xs, keep, "reach", drift, pen, miss))
        return out, xs

    reach, xs = reach_path(prior=True)
    if reachable and reach[-1]["miss"] >= MISS_MAX:   # the prior led the chain astray: redo without it
        reach, xs = reach_path(prior=False)
    slid = lambda fs: max(f["drift"] for f in fs)
    if reachable and slid(reach) > DRIFT_MAX:
        # The chosen placement can't follow the path to the end: the limb is pulled to its waypoint as hard as the
        # held ones to their holds, so they slide instead. Walk it again with the body free to go where the reach
        # needs it (no centre-of-mass target); the load on that path then decides, not a slide the sim caused.
        loose, xs_loose = reach_path(prior=False, kw=dict(hip_d=hip_d))
        if slid(loose) < slid(reach):
            reach, xs = loose, xs_loose
    miss = reach[-1]["miss"] if reachable else miss0
    flush_miss = None
    if not reachable:                                 # would it reach with the hips right against the wall?
        h, sim.hip_min = sim.hip_min, 0.09            # pelvis capsule radius ~ flush
        x_flush, _, flush_miss, _ = sim.ik(x_far, keep, {limb: p1}, orient=orient, prior=False, style=False)
        sim.hip_min = h
        if sim.prior is not None and sim.prior.nll(x_flush[6:]) > POSE_NLL_FAIL:
            flush_miss = None                         # only reaches in a pose nobody takes: no technique saves it
    settle = []
    if miss < MISS_MAX:
        sim.set_x(xs)
        orient = {**orient, limb: sim.site_R(limb)}   # the new grip keeps the orientation it arrived with
        # the predicted pose (if any) is where the body settles, as far as the body and the holds allow
        x_set, skw = sim.ik(xs, new, orient=orient, hip_d=hip_d, hint=hint)[0], dict(hip_d=hip_d)
        # That wish centres the body on all four contacts. A contact that can only push (a palm or sole on the
        # bare wall) pulls it off the placement that held on three, so that placement is kept when it holds better.
        x_alt = sim.ik(xs, new, orient=orient, hint=hint, **kw)[0]
        if sim.statics(x_alt, new)["t"] < sim.statics(x_set, new)["t"]:
            x_set, skw = x_alt, kw
        settle = sim.shift(xs, x_set, new, SHIFT_STEPS, "settle", orient, hint=hint, **skw)
        for f in settle:
            f["hint"] = hint
    frames = prep + reach + settle
    drift = max(f["drift"] for f in frames)
    pen = max(f["pen"] for f in frames)
    wr, ws = worst(reach), worst(settle)
    if miss >= MISS_MAX and flush_miss is not None and flush_miss < MISS_MAX:
        verdict, why = "fail", (f"골반을 벽에 {100 * sim.hip_min:.0f} cm보다 붙여야 닿음 "
                                f"({100 * miss:.0f} cm 모자람) → 플래깅·차기 같은 기술 필요")
    elif miss >= MISS_MAX:
        block = set()                                 # was a hold in the way anywhere on the try?
        for fr in reach:
            sim.set_x(fr["x"])
            block |= set(sim.blockers(limb, keep))
        notes = [f"{'·'.join(sorted(block))}에 막힘"] if block else []
        notes += [f"{'·'.join('홀드 ' + k for k in sorted(sim.detour))}을 "
                  + ("넘는 경로·옆으로 도는 경로 모두 안 닿음" if went_round else "넘어가는 경로")] if sim.detour else []
        verdict, why = "fail", f"닿지 않음 ({', '.join([f'{100 * miss:.0f} cm 모자람', '나머지 세 점 고정'] + notes)})"
    elif drift > DRIFT_MAX or pen > PEN_MAX:
        hit = max(frames, key=lambda f: f["pen"])["hit"]
        # held limbs sliding = the body can't span these contacts at once (the IK gives a little everywhere)
        verdict, why = "fail", " / ".join(([f"몸을 끝까지 뻗어도 손발을 동시에 못 잡음 (잡은 손발이 {100 * drift:.1f} cm 밀림)"]
                                           if drift > DRIFT_MAX else []) + ([f"관통: {hit}"] if pen > PEN_MAX else []))
    elif ws["t"] > LOAD_BAND:
        verdict, why = "fail", f"잡은 뒤 못 버팀 ({ws['worst']}, t={ws['t']})"
    elif np.isfinite(wr["t"]) and wr["t"] > DYN_MAX:
        verdict, why = "fail", f"세 점으로 한계의 {wr['t']:.1f}배 필요 — 동적으로도 {DYN_MAX:.0f}배까지만 ({wr['worst']})"
    elif wr["t"] > LOAD_BAND:
        verdict, why = "dynamic", f"세 점으로 정적 불가 → 동적 동작 필요 ({wr['worst']}, t={wr['t']})"
    elif max(wr["t"], ws["t"]) > 1:
        w = wr if wr["t"] >= ws["t"] else ws
        verdict, why = "borderline", borderline_why(w["t"], w["worst"])
    else:
        verdict, why = "pass", ""
    if verdict == "dynamic" and FLAGGING and limb in stance:   # can a smearing or flagging foot make it static?
        alt = flag_move(sim, x_prep, stance, keep, limb, hold, new, orient, kw, hip_d, hint)
        if alt is not None:
            a_reach, a_settle, t_back, f, mode = alt
            a_frames = prep + a_reach + a_settle
            a_wr, a_ws = worst(a_reach), worst(a_settle)
            t_worst = max(a_wr["t"], a_ws["t"], t_back)
            a_drift, a_pen = max(fr["drift"] for fr in a_frames), max(fr["pen"] for fr in a_frames)
            tech = f"{FOOT_KO[f]} {TECH_KO[mode]}"
            if t_worst > LOAD_BAND or a_drift > DRIFT_MAX or a_pen > PEN_MAX:
                why += f" · {tech}로도 정적 불가 (t={t_worst})"
            else:                                     # the technique makes it static: that path is the move now
                verdict, why = ("pass", f"{tech}로 정적 가능") if t_worst <= 1 else \
                    ("borderline", f"{tech}로 " + borderline_why(t_worst, a_wr["worst"]))
                frames, reach, settle, wr, ws, drift, pen = a_frames, a_reach, a_settle, a_wr, a_ws, a_drift, a_pen
    ham = max(frames, key=lambda f: f["ham"])
    odd = max(frames, key=lambda f: f["nll"] or 0)
    checked = verdict
    if verdict != "fail":                             # the body itself must be one a person can take
        if ham["ham"] > np.degrees(HAM_TOL):
            verdict, why = "fail", f"{ham['ham_what']}, 한계 {ham['ham']:.0f}° 초과"
        elif (odd["nll"] or 0) > POSE_NLL_FAIL:
            verdict, why = "fail", (f"사람이 못 하는 자세 (자세 점수 {odd['nll']:.0f}, "
                                    f"실제 클라이머는 {POSE_NLL_FAIL:.0f} 이하)")
    code = verdict_code(verdict, checked, miss, drift, pen, max(wr["t"], ws["t"]))
    follow = None
    if hint and settle:                               # how far the settled body is from the predicted pose
        sim.set_x(settle[-1]["x"])
        follow = round(100 * float(np.sqrt(np.mean([np.sum((sim.keypoint(k) - q) ** 2) for k, q in hint.items()]))), 1)
    info = {"pose_follow_cm": follow, "reach_miss_cm": round(100 * miss, 1), "max_drift_cm": round(100 * drift, 1),
            "penetration_cm": round(100 * pen, 1), "prepared": bool(prep), "t_prepare": worst(prep)["t"],
            "t_reach": wr["t"], "t_settle": ws["t"], "force_bw_reach": wr.get("force_bw"),
            "hip_wall_cm": round(100 * hip_d), "flush_miss_cm": None if flush_miss is None else round(100 * flush_miss, 1),
            "pose_nll": None if odd["nll"] is None else round(odd["nll"], 1), "ham_over_deg": round(ham["ham"], 1),
            "path_over": sorted(sim.detour), "path_bend_cm": round(100 * sim.bend),
            "verdict": verdict, "code": code, "why": why}
    return frames, info


def verdict_code(verdict, before_body_check, miss, drift, pen, t):
    """Why a move is not a plain pass, as one of the five codes of the request format (None for a pass)."""
    if verdict == "pass":
        return None
    if verdict == "fail" and before_body_check != "fail":
        return "joint_range"                          # hamstrings / pose nobody takes
    if miss >= MISS_MAX or (verdict == "fail" and pen <= PEN_MAX and drift > DRIFT_MAX):
        return "reach"
    if verdict == "fail" and pen > PEN_MAX:
        return "penetration"
    return "strength" if np.isfinite(t) else "balance"


def release(sim: Sim, x, stance: dict, limb: str):
    """Take a hand / foot off its hold and keep it off (a stance with that limb in the air): can the others hold
    the body? The body first shifts to the placement with the lowest load on the remaining contacts (centre of
    mass tried at five positions sideways), then the limb lifts off. Returns frames and verdict like move().
    ponytail: sideways shifts only, the free limb just hangs where it left."""
    keep = {l: h for l, h in stance.items() if l != limb}
    sim.allow = {l: {sim.base(h)} for l, h in stance.items()}
    sim.detour, sim.bend = set(), 0.0
    sim.set_x(x)
    orient = {l: sim.site_R(l) for l in stance}
    p0 = sim.site(limb).copy()
    n, v_up = sim.wall_axes(stance.values())
    side = np.cross(v_up, n)
    best = (np.inf, None)
    for com in com_targets(sim, keep, side):
        xp = sim.ik(x, stance, orient=orient, prior=False, w_com=W_COM, **com)[0]
        t = sim.statics(xp, keep)["t"]
        if t < best[0]:
            best = (t, com)
    kw = dict(w_com=W_COM, **best[1]) if best[1] is not None else {}
    x_prep = sim.ik(x, stance, orient=orient, **kw)[0]
    prep = sim.shift(x, x_prep, stance, SHIFT_STEPS, "prepare", orient, **kw)
    if worst(prep)["t"] > 1:
        prep, x_prep = [], x
    ori = {l: R for l, R in orient.items() if l != limb}
    off, xs = [], x_prep
    for s in (0.5, 1.0):
        xs, drift, _, pen = sim.ik(xs, keep, {limb: p0 + s * LIFT * n}, orient=ori, **kw)
        off.append(sim.frame(xs, keep, "reach", drift, pen))
    frames = prep + off
    drift, pen, w = max(f["drift"] for f in frames), max(f["pen"] for f in frames), worst(off)
    if drift > DRIFT_MAX or pen > PEN_MAX:
        hit = max(frames, key=lambda f: f["pen"])["hit"]
        verdict, why = "fail", " / ".join(([f"손발 이탈 {100 * drift:.0f} cm"] if drift > DRIFT_MAX else [])
                                          + ([f"관통: {hit}"] if pen > PEN_MAX else []))
    elif w["t"] > LOAD_BAND:
        verdict, why = "fail", f"{limb}을 떼면 나머지로 못 버팀 ({w['worst']}, t={w['t']})"
        # Letting go can't be held from where the body is, but the hang it swings into may be: the limb free,
        # the body wherever the remaining contacts carry it best. Then the stance is real, the way in is dynamic.
        hang = []
        for com in com_targets(sim, keep, side):
            xh, dh, _, ph = sim.ik(xs, keep, orient=ori, prior=False, w_com=W_COM, **com)
            hang.append((sim.statics(xh, keep)["t"], xh, dh, ph))
        th, xh, dh, ph = min(hang, key=lambda h: h[0])
        if th <= LOAD_BAND and dh <= DRIFT_MAX and ph <= PEN_MAX:
            frames.append(sim.frame(xh, keep, "reach", dh, ph))
            verdict, why = "dynamic", f"{limb}을 떼는 순간은 못 버티고 몸이 흔들려 나감 · 매달린 자세는 버팀 (t={round(th, 2)})"
    elif w["t"] > 1:
        verdict, why = "borderline", borderline_why(w["t"], w["worst"])
    else:
        verdict, why = "pass", ""
    ham, odd, checked = max(frames, key=lambda f: f["ham"]), max(frames, key=lambda f: f["nll"] or 0), verdict
    if verdict != "fail":
        if ham["ham"] > np.degrees(HAM_TOL):
            verdict, why = "fail", f"{ham['ham_what']}, 한계 {ham['ham']:.0f}° 초과"
        elif (odd["nll"] or 0) > POSE_NLL_FAIL:
            verdict, why = "fail", f"사람이 못 하는 자세 (자세 점수 {odd['nll']:.0f})"
    info = {"reach_miss_cm": 0.0, "max_drift_cm": round(100 * drift, 1), "penetration_cm": round(100 * pen, 1),
            "t_prepare": worst(prep)["t"], "t_reach": w["t"], "t_settle": w["t"],
            "pose_nll": None if odd["nll"] is None else round(odd["nll"], 1), "ham_over_deg": round(ham["ham"], 1),
            "verdict": verdict, "code": verdict_code(verdict, checked, 0.0, drift, pen, w["t"]), "why": why}
    return frames, info


def flag_move(sim: Sim, x_prep, stance, keep, limb, hold, new, orient, kw, hip_d, hint):
    """The reach can't be held on three points. Take one foot off its hold and either smear it on the bare wall
    or flag it (no contact; the leg is a counterweight). Smear spots are tried around the foot's hold (sideways
    25 / 45 cm, level or 25 cm lower) - balance comes from putting the foot far out, opposite the reach; flagging
    tries the centre of mass shifted sideways. Candidates are ranked by the worse statics load of letting go and
    of arriving; the best FLAG_WALK are walked along the whole path (a good start and end can still break in the
    middle) and the one with the lowest load over the path wins. The foot then goes back to its hold (checked on
    the other three contacts). None if nothing could be walked.
    ponytail: one foot changes technique per move; coarse spot grid; smear spot fixed for the whole reach."""
    p0 = sim.target(stance[limb], limb)
    p1 = sim.target(hold, limb)
    side = sim.along(hold)[0]
    cands = []

    def score(support, ori, opt):
        xa, _, miss, _ = sim.ik(x_prep, support, {limb: p1}, orient=ori, w_free=300.0, **opt)
        if miss >= MISS_MAX:
            return np.inf, None
        xr = sim.ik(x_prep, support, {limb: p0}, orient=ori, w_free=300.0, **opt)[0]
        return max(sim.statics(xr, support)["t"], sim.statics(xa, support)["t"]), xr

    for f in (l for l in keep if l[1] == "F"):
        rest = {l: h for l, h in keep.items() if l != f}
        ori = {l: R for l, R in orient.items() if l != f}
        base = sim.target(keep[f])
        f_side, f_up = sim.along(keep[f])
        for dx in (-0.45, -0.25, 0.25, 0.45):
            for dy in (-0.25, 0.0):
                spot = base + dx * f_side + dy * f_up
                n, off = sim.panel(spot)
                spot += (FOOT_R - off) * n            # sole on the wall surface
                name = f"smear{len(sim.smears)}_{f}"
                sim.smears[name] = spot
                support = {**rest, f: name}
                t, xr = score(support, ori, kw)
                cands.append((t, f, "smear", support, ori, xr, kw))
        c_rest = np.mean([sim.target(h) for h in rest.values()], 0)
        for shift in (-0.15, 0.0, 0.15):
            opt = {**{k: v for k, v in kw.items() if k != "com_xy"}, "com_at": c_rest + shift * side}
            t, xr = score(rest, ori, opt)
            cands.append((t, f, "flag", rest, ori, xr, opt))

    def walk(c):
        _, f, mode, support, ori, xr, opt = c
        reach, xs = [sim.frame(xr, support, "reach", 0.0, 0.0)], xr
        for s_ in np.linspace(0, 1, REACH_STEPS + 1)[1:]:
            p = sim.path_point(limb, p0, p1, s_)
            xs, drift, miss, pen = sim.ik(xs, support, {limb: p}, orient=ori, w_free=300.0, **opt)
            reach.append(sim.frame(xs, support, "reach", drift, pen, miss))
        if reach[-1]["miss"] >= MISS_MAX:
            return None
        for fr in reach:
            fr["tech"] = (f, mode)
        # the hand has the hold: the foot comes back to its hold on the other three contacts, then settle on four
        sim.set_x(xs)
        ori_new = {**ori, limb: sim.site_R(limb)}
        back = {l: h for l, h in new.items() if l != f}
        x_set = sim.ik(xs, new, orient=ori_new, hip_d=hip_d, hint=hint)[0]
        t_back = sim.statics(x_set, back)["t"]
        settle = sim.shift(xs, x_set, new, SHIFT_STEPS, "settle", ori_new, hip_d=hip_d, hint=hint)
        for fr in settle:
            fr["hint"] = hint
        return reach, settle, t_back, f, mode

    walked = [w for w in (walk(c) for c in sorted((c for c in cands if np.isfinite(c[0])),
                                                  key=lambda c: c[0])[:FLAG_WALK]) if w]
    if not walked:
        return None
    return min(walked, key=lambda w: max(worst(w[0])["t"], worst(w[1])["t"], w[2]))


REACH_TIMES = (1.5, 0.8, 0.5, 0.3)  # s for the reach, slow (static-ish) to fast (dynamic)


def run_stronger(sim: Sim, x, stance, frames, limb, hold):
    """Retry the move at every speed with motor torques and grip limit raised to LOAD_BAND x (judge too)."""
    m, cr, lim, grip = sim.m, sim.m.actuator_ctrlrange.copy(), sim.dof_lim.copy(), sim.grip
    m.actuator_ctrlrange[:] = cr * LOAD_BAND
    sim.dof_lim, sim.grip = lim * LOAD_BAND, grip * LOAD_BAND
    try:
        tries = []
        for T in REACH_TIMES:
            tries.append({**dynamics.run(sim, x, stance, frames, limb, hold, T, record=True), "strength": LOAD_BAND})
            if tries[-1]["ok"]:
                break
        return tries
    finally:
        m.actuator_ctrlrange[:], sim.dof_lim, sim.grip = cr, lim, grip


RANK = {"pass": 3, "borderline": 2, "dynamic": 1, "fail": 0}
FLAGGING = True      # when a move is dynamic, try a smearing / flagging foot (off when contacts are given as fixed)
FOOT_ADJUST = True   # when a move is dynamic or just out of reach, try moving a foot first (not in the prediction)
FOOT_STEP = 0.7      # how far from its hold that foot may step, m
FOOT_SHORT = 0.6     # a reach this far short or less may be fixed by a foot step, m
FOOT_TRIES = 2       # candidate foot steps graded in full, best first


def foot_adjust(sim: Sim, x, stance, limb, hold, hint, info, usable):
    """The predicted move can't be done as it stands: would a climber first step one foot to another hold?
    Candidates: either foot (not the moving limb) to any usable free hold within FOOT_STEP of where it stands
    and below the hands. Each is scored quickly by the statics load of arriving on the new hold with that foot
    already moved; the best FOOT_TRIES are then graded in full: the foot step as a move of its own (it must pass
    or be borderline), then the predicted move from the new stance. Taken only if the verdict gets better.
    Returns (frames of both moves, the predicted move's verdict info, foot, its hold) or None.
    ponytail: one foot step, one-step lookahead; the quick score looks only at the arrival pose."""
    p1 = sim.target(hold, limb)
    top = min(sim.target(stance[l])[2] for l in ("LH", "RH")) - 0.1      # height: 10 cm under the lower hand
    taken = {sim.base(s) for s in stance.values()} | {sim.base(hold)}
    cands = []
    for f in (l for l in ("LF", "RF") if l != limb):
        here = sim.target(stance[f], f)
        keep = {l: h for l, h in stance.items() if l not in (limb, f)}
        for k in usable(f):
            c = sim.target(k, f)
            if k in taken or np.linalg.norm(c - here) > FOOT_STEP or c[2] > top:
                continue
            support = {**keep, f: k}
            sim.allow = {l: {sim.base(h)} for l, h in support.items()}
            sim.allow[limb] = {sim.base(stance[limb]), sim.base(hold)}
            xa, _, miss, _ = sim.ik(x, support, {limb: p1}, w_free=300.0, prior=False)
            if miss < MISS_MAX:
                cands.append((sim.statics(xa, support)["t"], f, k))
    # (a candidate that only makes the hold reachable, load unknown, still counts: reachable beats out of reach)
    for _, f, k in sorted(cands)[:FOOT_TRIES]:
        step, step_info = move(sim, x, stance, f, k)
        if RANK[step_info["verdict"]] < RANK["borderline"]:
            continue
        frames, new = move(sim, step[-1]["x"], {**stance, f: k}, limb, hold, hint)
        if RANK[new["verdict"]] > RANK[info["verdict"]]:
            new["extra_foot"] = {"limb": f, "hold": k, "verdict": step_info["verdict"]}
            new["before_adjust"] = {"verdict": info["verdict"], "why": info["why"]}
            new["why"] = (f"{FOOT_KO[f]}을 홀드 {k}로 먼저 옮김 (예측에 없는 발 이동) · " + new["why"]).rstrip(" ·")
            return step + frames, new, f, k
    return None


def check_dynamics(sim: Sim, x, stance, frames, limb, hold, static_verdict):
    """Run the move in MuJoCo at each reach speed until one works. Slowest works -> pass, a faster one -> dynamic,
    none -> fail with the slowest attempt's reason. The GIF shows the successful (or slowest) simulation."""
    tries = []
    for T in REACH_TIMES:
        r = dynamics.run(sim, x, stance, frames, limb, hold, T, record=True)
        tries.append(r)
        if r["ok"]:
            break
    ok = tries[-1]["ok"]
    shown = tries[-1] if ok else tries[0]
    strong = [] if ok else run_stronger(sim, x, stance, frames, limb, hold)
    if strong and strong[-1]["ok"]:                   # works only for a climber 15% stronger
        verdict = "borderline"
        why = f"근력 +{100 * (LOAD_BAND - 1):.0f}%면 가능(뻗기 {strong[-1]['reach_t']}s) · 기본: {tries[0]['why']}"
        tries, shown = tries + strong, strong[-1]
    elif ok and len(tries) == 1:
        verdict, why = "pass", "" if static_verdict == "pass" else "천천히 해도 됨 (정적 검사보다 관대)"
    elif ok:
        verdict, why = "dynamic", f"빠르게({tries[-1]['reach_t']}s) 해야 가능 · 느리면: {tries[0]['why']}"
    else:
        verdict, why = "fail", f"동역학 실패: {tries[0]['why']} (모든 속도에서 실패)"
    return {"verdict": verdict, "why": why, "static_verdict": static_verdict,
            "dyn_tries": [{"reach_t": r["reach_t"], "ok": r["ok"], "why": r["why"], "max_torque": round(r["max_ratio"], 2), "worst_t": r.get("worst_t"), "strength": r.get("strength", 1.0)}
                          for r in tries],
            "dyn_frames": shown["frames"]}


def grade(sim: Sim, pred: dict, dyn: bool = False):
    """Returns result rows and the film: (frame, row) for every checked waypoint, in order."""
    stance, problem, fixes = {}, pred.get("problem"), []
    # "feet": "any" = feet may use any hold (only the hands are bound to the problem's holds)
    prob = lambda l: None if l[1] == "F" and pred.get("feet") == "any" else problem

    def usable(l):                                    # holds this limb may use (same filter as snap)
        return [k for k in sim.holds if not sim.hold_info.get(k, {}).get("noise")
                and (prob(l) is None or prob(l) in sim.hold_info.get(k, {}).get("problems", [prob(l)]))]
    for l in LIMBS:
        h, dist, corrected = sim.snap(sim.from_wall(pred["start"][l]), prob(l))
        if h is None:
            raise SystemExit(f"start {l}: in the air, nearest hold {100 * dist:.0f} cm away")
        if corrected:
            fixes.append(f"{l} {100 * dist:.0f} cm")
        stance[l] = h
    x = sim.ik(sim.initial_x(stance), stance, w=10)[0]   # soft first: stiff weights from a cold start get stuck
    x, drift, _, pen = sim.ik(x, stance)
    f0 = sim.frame(x, stance, "start", drift, pen)
    rows = [{"move": 0, "limb": "-", "hold": "start", "max_drift_cm": round(100 * drift, 1),
             "penetration_cm": round(100 * pen, 1), "t_settle": f0["t"], "worst": f0["worst"],
             "start_corrected": fixes,
             "verdict": "fail" if drift >= DRIFT_MAX or pen >= PEN_MAX or f0["t"] > LOAD_BAND
                        else "borderline" if f0["t"] > 1 else "pass"}]
    film = [(f0, None)]
    # Fatigue: each checked frame of a move is held for move_s / frames seconds at its load t (the worst muscle's
    # share of its maximum, at best); time / endurance adds up over the route, and past 1 the climber is spent.
    fatigue = 0.0
    for i, mv in enumerate(pred["moves"], 1):
        limb = mv["limb"]
        h, dist, corrected = sim.snap(sim.from_wall(mv["to"]), prob(limb))
        row = {"move": i, "limb": limb, "hold": h, "snap_cm": round(100 * dist, 1), "corrected": corrected,
               "prob": mv.get("prob")}
        if h is None:
            rows.append({**row, "verdict": "fail",
                         "why": f"허공 좌표 (가장 가까운 홀드 {100 * dist:.0f} cm, 말이 안 되는 값)"})
            film.append((sim.frame(x, stance, "air", 0.0, 0.0), rows[-1]))    # shown (a still), nothing moves
            continue
        hold = h                                      # the contact name: the hold, or a spot beside its occupant
        shared = [l for l, s in stance.items() if l != limb and sim.base(s) == h]
        if shared:
            hold, short = sim.share(h, limb)
            row["match"] = shared
            if hold is None:
                rows.append({**row, "verdict": "fail",
                             "why": f"홀드 {h}에 {'·'.join(shared)}이(가) 있어 자리가 없음 "
                                    f"(홀드 폭 {100 * short[0]:.0f} cm, 필요 {100 * short[1]:.0f} cm)"})
                film.append((sim.frame(x, stance, "air", 0.0, 0.0), rows[-1]))
                continue
        hint = {k: sim.from_wall(v) for k, v in (mv.get("pose") or {}).items() if k in KEYMAP}
        check = pose_check(sim, x, {**stance, limb: hold}, hint) if hint else None
        # an impossible predicted pose is not followed (the sim picks its own); the move itself is still graded
        frames, info = move(sim, x, stance, limb, hold, hint if check and check["ok"] else None)
        short = info["verdict"] == "fail" and 100 * MISS_MAX <= info["reach_miss_cm"] <= 100 * FOOT_SHORT
        if FOOT_ADJUST and not dyn and (info["verdict"] == "dynamic" or short):
            alt = foot_adjust(sim, x, stance, limb, hold, hint if check and check["ok"] else None, info, usable)
            if alt:
                frames, info, foot, foot_hold = alt
                stance = {**stance, foot: foot_hold}  # the foot really moved
        if check:
            info["pose_check"] = check
            if not check["ok"]:
                info["why"] = "예측 자세 이상: " + " · ".join(check["notes"]) + " → 시뮬 자체 자세로 채점 · " \
                    + info.get("why", "")
            elif check["warnings"]:
                info["why"] = "예측 자세 참고: " + " · ".join(check["warnings"]) + " · " + info.get("why", "")
            for f in frames:                          # show the prediction over the move's last frames
                if f["phase"] == "settle" or f is frames[-1]:
                    f["hint"] = hint
        shown = frames
        if dyn and info["verdict"] != "fail":         # the static path holds up: now do it with real dynamics
            dyn_info = check_dynamics(sim, x, stance, frames, limb, hold, info["verdict"])
            shown = dyn_info.pop("dyn_frames")
            info = {**info, **dyn_info}
        if info["verdict"] != "fail" and HUMAN["move_s"] > 0:
            dt = HUMAN["move_s"] / len(frames)
            # load capped at 100%: past it is the borderline band's business (limit-value error), and a dynamic
            # move (t = inf) counts as all-out
            spent = sum(dt / endurance_s(min(f["t"], 1.0)) for f in frames)
            if fatigue + spent > 1:
                info["verdict"] = "fail"
                info["why"] = (f"누적 피로로 못 버팀 (피로 {fatigue + spent:.2f} > 1, 이 동작 {spent:.2f}) · "
                               + info.get("why", "")).rstrip(" ·")
            else:
                fatigue += spent
            info["fatigue"] = round(fatigue, 2)
            info["fatigue_move"] = round(spent, 2)
        if corrected:
            info["why"] = f"좌표 보정됨 ({100 * dist:.0f} cm 옮김) · " + info.get("why", "")
        rows.append({**row, **info})
        film += [(f, rows[-1]) for f in shown]
        if info["verdict"] != "fail":                 # a failed move does not change the stance
            # ponytail: the next move restarts from the static settle pose at rest, not the simulated end state.
            x, stance = frames[-1]["x"], {**stance, limb: hold}
        else:
            film.append(({**sim.frame(x, stance, "back", 0.0, 0.0)}, rows[-1]))  # back to the stance
    if pred.get("top") is not None:                   # finish: both hands on the top hold, held
        th, dist, _ = sim.snap(sim.from_wall(pred["top"]), problem)
        hands = {l: sim.base(stance[l]) for l in ("LH", "RH")}
        if th is None:
            ok, why = False, f"탑 좌표가 허공 (가장 가까운 홀드 {100 * dist:.0f} cm)"
        else:
            ok = all(v == th for v in hands.values())
            why = "완등: 탑 홀드에 두 손" if ok else \
                f"완등 아님: 탑 홀드 {th}에 두 손이 모이지 않음 (왼손 {hands['LH']}, 오른손 {hands['RH']})"
        rows.append({"move": len(rows), "limb": "-", "hold": th, "finish": True,
                     "verdict": "pass" if ok else "fail", "why": why})
        film.append((sim.frame(x, stance, "air", 0.0, 0.0), rows[-1]))
    return rows, film


def overlay(scn, pts, red=np.array([1, 0.15, 0.15, 1], np.float32)):
    """Predicted pose as red dots and bones on top of the rendered scene (or any points, in another colour)."""
    for q in pts.values():
        if scn.ngeom < scn.maxgeom:
            mujoco.mjv_initGeom(scn.geoms[scn.ngeom], mujoco.mjtGeom.mjGEOM_SPHERE, np.array([0.022, 0, 0]),
                                np.asarray(q, float), np.eye(3).ravel(), red)
            scn.ngeom += 1
    for a, b in BONES.values():
        if a in pts and b in pts and scn.ngeom < scn.maxgeom:
            g = scn.geoms[scn.ngeom]
            mujoco.mjv_initGeom(g, mujoco.mjtGeom.mjGEOM_CAPSULE, np.zeros(3), np.zeros(3), np.zeros(9), red)
            mujoco.mjv_connector(g, mujoco.mjtGeom.mjGEOM_CAPSULE, 0.008, np.asarray(pts[a], float),
                                 np.asarray(pts[b], float))
            scn.ngeom += 1


def render(sim: Sim, film, out: Path, look="gray", highlight=()):
    """Draws only checked waypoints (no blending between poses), so every frame is one the grader examined.
    look / highlight: the body's colour mode and the parts shown in colour (skin.apply_look)."""
    m = sim.m
    skin.apply_look(m, look, highlight)
    r = mujoco.Renderer(m, 480, 400)
    font = ImageFont.truetype("C:/Windows/Fonts/malgun.ttf", 16) if Path("C:/Windows/Fonts/malgun.ttf").exists() else None
    base_rgba = m.geom_rgba.copy()

    def shot(f, row):
        contacts = f["contacts"]
        if "qpos" in f:                               # a simulated (dynamics) frame
            sim.d.qpos[:] = f["qpos"]
        else:
            sim.set_x(f["x"])
        mujoco.mj_forward(m, sim.d)
        m.geom_rgba[:] = base_rgba
        for g in f.get("hit_geoms") or ():            # what overlaps: both parts in red
            name = m.geom(g).name
            num = re.match(r"(?:hold_|hvis_|hpart_)(\d+)", name)
            shown_g = (sim.vis.get(num.group(1), []) if num else [g] if m.geom_rgba[g][3] > 0 else
                       [k for k in range(m.ngeom) if m.geom_bodyid[k] == m.geom_bodyid[g] and base_rgba[k][3] > 0])
            m.geom_rgba[shown_g] = [1, 0, 0, 1]
        for hname in map(sim.base, contacts.values()):
            if hname in sim.holds:
                m.geom_rgba[sim.vis[hname]] = [0.2, 0.5, 1, 1]
        if row and row.get("hold") in sim.holds:
            m.geom_rgba[sim.vis[row["hold"]]] = COLOR[row["verdict"]] + [1]
        views = []
        for az, el in ((90, -5), (180, -5)):            # behind the climber, from the side
            cam = mujoco.MjvCamera()
            cam.lookat[:] = sim.d.body(P + "pelvis").xpos + [0, 0.3, 0.5]
            cam.distance, cam.azimuth, cam.elevation = 4.2, az, el
            r.update_scene(sim.d, cam)
            if f.get("hint"):
                overlay(r.scene, f["hint"])
            spots = {h: sim.smears[h] for h in contacts.values() if h in sim.smears}
            if spots:                                 # smear spots: green
                overlay(r.scene, spots, np.array([0.1, 0.85, 0.2, 1], np.float32))
            marks = (row or {}).get("marks") or {}
            if marks.get("pts"):                      # a wall point as given (red), joined to where the sim put it
                overlay(r.scene, {f"o{i}": p for i, p in enumerate(marks["pts"])})
            for a_, b_ in marks.get("lines", ()):     # closest approach -> target hold (reach), given -> placed point
                if r.scene.ngeom < r.scene.maxgeom:
                    g_ = r.scene.geoms[r.scene.ngeom]
                    mujoco.mjv_initGeom(g_, mujoco.mjtGeom.mjGEOM_CAPSULE, np.zeros(3), np.zeros(3), np.zeros(9),
                                        np.array([1, 0.85, 0, 1], np.float32))
                    mujoco.mjv_connector(g_, mujoco.mjtGeom.mjGEOM_CAPSULE, 0.012, np.asarray(a_, float), np.asarray(b_, float))
                    r.scene.ngeom += 1
            views.append(r.render())
        img = Image.fromarray(np.concatenate(views, 1))
        dr = ImageDraw.Draw(img)
        if row is None:
            txt = "시작 자세"
        else:
            txt = f"{row['move']}. {row['limb']} → {row['hold']}  {LABEL[row['verdict']]}  {row.get('why', '')}"
        dr.rectangle([0, 0, img.width, 48], fill=(255, 255, 255))
        dr.text((8, 3), txt, fill=tuple(int(255 * c * 0.8) for c in COLOR[row["verdict"]]) if row else (0, 0, 0), font=font)
        if "qpos" in f:
            sub = (f"동역학 시뮬 (뻗기 {f['reach_t']}s) · {f['time']:.2f}s · 그립 {''.join(sorted(contacts)) or '없음'}"
                   f" · 최대 토크 {100 * f['ratio']:.0f}% ({f['worst']})")
        else:
            t = "∞" if f["t"] == float("inf") else f"{f['t']:.2f}"
            sub = f"정적 검사 · {len(contacts)}점 지지 · 부하 t={t} ({f['worst']}) · 손발 이탈 {100 * f['drift']:.1f} cm"
        dr.text((8, 25), sub, fill=(90, 90, 90), font=font)
        return img

    stills, frames = [], []
    for k, (f, row) in enumerate(film):
        frames.append(shot(f, row))
        nxt = film[k + 1] if k + 1 < len(film) else None
        end = nxt is None or nxt[1] is not row or nxt[0].get("phase") == "back"
        if f.get("phase") != "back" and end:              # end of the move (the revert frame is not a still)
            frames += [frames[-1]] * 6
            stills.append(frames[-1])
    frames[0].save(out / "moves.gif", save_all=True, append_images=frames[1:], duration=90, loop=0)
    cols = 2
    w, h = stills[0].size
    sheet = Image.new("RGB", (w * cols, h * ((len(stills) + cols - 1) // cols)), "white")
    for i, im in enumerate(stills):
        sheet.paste(im, ((i % cols) * w, (i // cols) * h))
    sheet.save(out / "moves.png")


FILM_KEYS = ("x", "qpos", "contacts", "phase", "t", "worst", "drift", "hint", "time", "ratio", "reach_t")


def film_save(sim: Sim, film, rows, path: Path):
    """What render() and the viewer need of each checked frame, so a run can be redrawn without grading again."""
    frames = [{**{k: f[k] for k in FILM_KEYS if k in f},
               "row": None if row is None else next(i for i, r in enumerate(rows) if r is row)} for f, row in film]
    dump = lambda o: o.tolist() if isinstance(o, np.ndarray) else o.item()
    path.write_text(json.dumps({"frames": frames, "smears": sim.smears, "spots": sim.spots}, default=dump),
                    encoding="utf-8")


def film_load(sim: Sim, path: Path, rows):
    saved = json.loads(path.read_text(encoding="utf-8"))
    sim.smears = {k: np.array(v) for k, v in saved["smears"].items()}
    sim.spots = {k: (hold, np.array(off)) for k, (hold, off) in saved["spots"].items()}
    film = []
    for f in saved["frames"]:
        row = None if f["row"] is None else rows[f["row"]]
        f = {k: (np.array(v) if k in ("x", "qpos") else v) for k, v in f.items() if k != "row"}
        if f.get("hint"):
            f["hint"] = {k: np.array(v) for k, v in f["hint"].items()}
        if f.get("t") is None:                        # JSON has no inf
            f["t"] = float("inf")
        film.append((f, row))
    return film


def apply_human(values: dict):
    """Merge person-side coefficients into HUMAN and the module constants that use them."""
    global LOAD_BAND
    for k, v in values.items():
        if k not in HUMAN:
            raise SystemExit(f"human.json: unknown key {k!r} (known: {', '.join(HUMAN)})")
        HUMAN[k] = {**HUMAN[k], **v} if isinstance(HUMAN[k], dict) else v
    CONTACT_NM.update(HUMAN["contact_nm"])             # shared with body.py / the LP
    GRIP_TURN.update({k: np.radians(v) for k, v in HUMAN["grip_turn_deg"].items()})
    LOAD_BAND = HUMAN["load_band"]


def load_holds(path: Path) -> dict:
    """Hold data in the sim's own format: {"hold_001": {mu, mu_is_pair, load_dir, problems, noise, type, hook}}
    (wall frame; load_dir a unit vector; type scales the hand pull cap, hook lets a foot pull). The wall teammate's format gets converted to this by a small adapter."""
    raw = json.loads(path.read_text(encoding="utf-8"))
    return {k.removeprefix("hold_"): v for k, v in raw.items()}


def make_sim(wall: Path, overhang: float, floor_y=None, holds: Path | None = None) -> Sim:
    """Climber from the current HUMAN on the wall: a wall MJCF in its own frame (tilted by `overhang`), or the
    shared real-wall file <problem>.sim.json (world coordinates; overhang / floor_y / holds are not used)."""
    real = wall_real.load(wall, hulls=not os.environ.get("SIM2_BOXES"), shape=os.environ.get("SIM2_SHAPE", "hulls")) if wall.suffix == ".json" else None
    h = HUMAN
    if any(isinstance(v, list) for v in h.values()):
        raise SystemExit("human.json has [lo, hi] ranges: run sweep.py for those")
    climber = dict(height=h["height"], ape=h["ape"], mass=h["mass"], flex=h["flex"], strength=h["strength"], foot_m=h.get("foot_m"))
    sim = Sim(build(real[0] if real else wall.resolve(), climber, overhang, floor_y), h["mass"], h["strength"],
              h["hip_wall"], h["grip_bw"])
    if real:
        sim.m.opt.gravity[:] = real[1]["gravity"]
        sim.arm_skip = True
        sim.ignore_wrist = not os.environ.get("SIM2_WRIST")      # the mannequin has no fingers: grip numbers decide, not the wrist
        sim.lookup = real[1]["lookup"]               # request hold id (source_id, else hold_id) -> the sim's hold name
        sim.panels, sim.wall_mu, sim.hold_info = real[1]["panels"], real[1]["wall_mu"], real[1]["holds"]
        if GRIPFIX:
            fix = json.loads(Path(GRIPFIX).read_text(encoding="utf-8"))["holds"]
            by_id = {i["hold_id"]: k for k, i in sim.hold_info.items()}
            n_fix = {"ok": 0, "fix": 0, "none": 0, "todo": 0}
            for hid, e in fix.items():
                k, st = by_id.get(hid), e.get("status", "todo")
                if k is None or st not in n_fix:
                    continue
                n_fix[st] += 1
                if st in ("ok", "fix") and e.get("grips"):
                    sim.hold_info[k]["grips"] = [{"index": i, **g} for i, g in enumerate(e["grips"])]
                elif st == "none" or (st in ("ok", "fix") and not e.get("grips")):
                    sim.hold_info[k]["grips"] = []
            print("SIM2_GRIPFIX:", n_fix, flush=True)
        # Rules the three sims share on the real wall (shared/03, provisional): the body may be REAL_WALL_SLACK into
        # the wall panels (the panel outlines are hulls, a little too large at the seams), and a hand / foot may
        # be inside a neighbouring hold box that holds the spot it grabs.
        on_wall = np.array([sim.m.geom(b).name.startswith("wall_") for b in sim.pair_b])
        sim.pair_tol[on_wall] = np.maximum(sim.pair_tol[on_wall], REAL_WALL_SLACK)
        for k, info in sim.hold_info.items():
            if info["no_contact"]:
                continue
            spots = [o["pos"] for limb in ("LH", "LF") for o in sim.opts(limb, k) or ()] or [sim.target(k)]   # any grip / face
            inside = lambda g, p: np.all(np.abs(sim.d.geom_xmat[g].reshape(3, 3).T @ (p - sim.d.geom_xpos[g])) <= sim.m.geom_size[g])
            sim.nest[k] = {o for o, g in sim.holds.items() if o != k and any(inside(g, p) for p in spots)}
    if os.environ.get("SIM2_GRIP_BW"):                # experiment: one-hand pull limit in body weights (default grip_bw 0.8)
        sim.grip = float(os.environ["SIM2_GRIP_BW"]) * h["mass"] * G * h["strength"]
    if LIMITS_FILE:                                   # option: joint limits from sim 1's muscle model
        sim.apply_limits(LIMITS_FILE, h["strength"])
    # ponytail: the split reaches the statics limits and the grip, not the dynamics motors (still `strength`)
    for mult, parts in ((h["strength_upper"], ("shoulder", "elbow", "wrist")), (h["strength_lower"], ("hip", "knee", "ankle"))):
        if mult is not None:
            sim.dof_lim[sim.jr[[n.startswith(parts) for n in sim.hnames]]] *= mult / h["strength"]
    if h["strength_upper"] is not None:
        sim.grip *= h["strength_upper"] / h["strength"]
    sim._opts.clear()                                 # grip caps are built from sim.grip: rebuilt after the strength / grip_bw changes above
    if holds and not real:
        sim.hold_info = load_holds(holds)
    return sim


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("wall", type=Path)
    ap.add_argument("pred", type=Path)
    ap.add_argument("--boxes", action="store_true", help="real wall: old rule, holds as boxes and only the hand / foot skips a box")
    ap.add_argument("--holds-shape", choices=["box", "hulls", "mesh"], default="hulls",
                    help="real wall, drawing only: boxes, convex pieces, or the problem holds' original meshes")
    ap.add_argument("--limits", type=Path, help="joint limits json of sim 1 (replaces the fixed torque table)")
    ap.add_argument("--human", type=Path, help="person-side coefficients (see INTERFACE.md); flags below override")
    ap.add_argument("--holds", type=Path, help="per-hold data (mu, load_dir, problems, noise) in the sim format")
    for k in ("height", "ape", "mass", "flex", "strength", "hip_wall"):
        ap.add_argument("--" + k.replace("_", "-"), type=float)
    ap.add_argument("--overhang", type=float, default=15.0, help="main panel lean past vertical, deg (LiDAR)")
    ap.add_argument("--floor-y", type=float, help="wall-frame y of the floor, cm (default: lowest wall geom)")
    ap.add_argument("--out", type=Path, default=Path("out"))
    # ponytail: experimental; the stage-1 controller still fails moves a climber can do (see dynamics.py).
    ap.add_argument("--dynamics", action="store_true", help="also run each move in MuJoCo (experimental)")
    ap.add_argument("--look", default="gray", choices=list(skin.LOOKS),
                    help="body colour in the GIF: gray (see-through light grey), white, limbs (arms / legs coloured)")
    ap.add_argument("--highlight", default="", help=f"parts shown in colour in the GIF, e.g. LA,RL ({', '.join(skin.PARTS)})")
    ap.add_argument("--replay", action="store_true",
                    help="no grading: redraw the GIF and viewer from <out>/result.json + film.json (e.g. another --look)")
    a = ap.parse_args()
    if a.limits:
        os.environ["SIM2_LIMITS"] = str(a.limits.resolve())     # also read by the worker processes
        globals()["LIMITS_FILE"] = os.environ["SIM2_LIMITS"]
    if a.boxes:
        os.environ["SIM2_BOXES"] = "1"
    os.environ["SIM2_SHAPE"] = a.holds_shape
    if a.replay:
        saved = json.loads((a.out / "result.json").read_text(encoding="utf-8"))
        apply_human(saved["human"])
        sim = make_sim(a.wall, a.overhang, a.floor_y, a.holds)
        rows, film = saved["moves"], film_load(sim, a.out / "film.json", saved["moves"])
    else:
        apply_human(json.loads(a.human.read_text(encoding="utf-8")) if a.human else {})
        apply_human({k: getattr(a, k) for k in ("height", "ape", "mass", "flex", "strength", "hip_wall")
                     if getattr(a, k) is not None})
        sim = make_sim(a.wall, a.overhang, a.floor_y, a.holds)
        pred = json.loads(a.pred.read_text(encoding="utf-8"))
        rows, film = grade(sim, pred, a.dynamics)
        a.out.mkdir(parents=True, exist_ok=True)
        dump = lambda o: o.tolist() if isinstance(o, np.ndarray) else o.item()
        (a.out / "result.json").write_text(json.dumps({"human": HUMAN, "moves": rows}, indent=1, ensure_ascii=False,
                                                    default=dump), encoding="utf-8")
        film_save(sim, film, rows, a.out / "film.json")
        for r in rows:
            print({k: v for k, v in r.items() if k not in ("force_bw_reach",)})
    render(sim, film, a.out, a.look, [p for p in a.highlight.split(",") if p])
    viewer.export(sim, film, rows, a.out)


if __name__ == "__main__":
    main()
