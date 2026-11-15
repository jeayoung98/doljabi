"""Impossible-move test: predictions a grader must not pass.

python make_impossible.py  ->  predict_impossible.json   (then: python score.py ../shared/inputs/wall_dummy.xml predict_impossible.json)
From the dummy start stance (both hands ~-93 cm, feet ~-207 cm):
  1. LH -> 40 cm out from the wall, in front of hold c               in the air            -> fail
  2. LH -> far, 2.6 m above the hand                                  too far               -> fail
  3. RF -> e, the foot 245 cm up, above both hands                    foot over the head    -> fail
  4. RF -> b (a fine move) with the predicted right knee bent backwards     pose rejected, sim's own pose graded
  5. LF -> d (a fine move) with the predicted left shin 35% too long        pose rejected, sim's own pose graded
Moves 1-3 fail, so 4-5 still start from the start stance.
"""
import json
from pathlib import Path

import numpy as np

import score
from score import KEYMAP, Sim, build

HERE = Path(__file__).parent
INPUTS = HERE.parent / "shared" / "inputs"   # files the three sims share (physim/shared/inputs)
sim = Sim(build((INPUTS / "wall_dummy.xml").resolve(), dict(height=1.73, mass=60), 15, None), 60, 1.0)
start = json.loads((HERE / "predict_sample.json").read_text())["start"]
cm = lambda p: [round(float(c), 1) for c in 100 * sim.wall_R.T @ (np.asarray(p) - sim.wall_pos)]
hold_cm = lambda k: cm(sim.d.geom(f"hold_{k}").xpos)

ok_moves = [{"limb": "RF", "to": hold_cm("b")}, {"limb": "LF", "to": hold_cm("d")}]
_, film = score.grade(sim, {"start": start, "moves": ok_moves})
ends = {row["move"]: f["x"] for f, row in film if row and f["phase"] == "settle"}   # last settled pose per move


def mirror(kp, a, mid, b):
    """Bend the joint the wrong way: mirror the middle point across the line through its neighbours."""
    axis = (kp[b] - kp[a]) / np.linalg.norm(kp[b] - kp[a])
    foot = kp[a] + ((kp[mid] - kp[a]) @ axis) * axis
    kp[mid] = 2 * foot - kp[mid]


poses = []
for i in (1, 2):
    sim.set_x(ends[i])
    kp = {k: sim.keypoint(k).copy() for k in KEYMAP}
    if i == 1:
        mirror(kp, "right_hip", "right_knee", "right_ankle")
    else:
        kn, an = kp["left_knee"], kp["left_ankle"]
        step = 0.35 * (an - kn)                         # shin 35% longer, the foot goes with it
        kp["left_ankle"], kp["left_foot_index"] = an + step, kp["left_foot_index"] + step
    poses.append({k: cm(p) for k, p in kp.items()})

air = np.add(hold_cm("c"), [0, 0, 40])
moves = [{"limb": "LH", "to": [round(float(v), 1) for v in air], "case": "허공 좌표"},
         {"limb": "LH", "to": hold_cm("far"), "case": "너무 먼 홀드"},
         {"limb": "RF", "to": hold_cm("e"), "case": "발을 머리 위로"},
         {**ok_moves[0], "pose": poses[0], "case": "무릎 역방향 자세"},
         {**ok_moves[1], "pose": poses[1], "case": "정강이 35% 늘어난 자세"}]
(HERE / "predict_impossible.json").write_text(json.dumps({"problem": None, "start": start, "moves": moves},
                                                         indent=1, ensure_ascii=False), encoding="utf-8")
print("wrote predict_impossible.json")
