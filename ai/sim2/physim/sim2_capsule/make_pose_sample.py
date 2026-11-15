"""Test prediction with poses, in the temporary INTERFACE.md format, until the next-move model sends real ones.

python make_pose_sample.py  ->  predict_pose_sample.json
  1. RF -> b   pose = what the sim itself settles into, + 2 cm noise           (should be followed)
  2. LF -> d   same                                                             (should be followed)
  3. RH -> a   "to" 15 cm off the hold; pose with the right forearm stretched 20 cm and the elbow bent the
               wrong way                                                        (snapped + pose flagged)
  4. LH        "to" 40 cm away from every hold                                  (in the air)
"""
import json
from pathlib import Path

import numpy as np

import score
from score import KEYMAP, LIMBS, Sim, build

HERE = Path(__file__).parent
INPUTS = HERE.parent / "shared" / "inputs"   # files the three sims share (physim/shared/inputs)
sim = Sim(build((INPUTS / "wall_dummy.xml").resolve(), dict(height=1.73, mass=60), 15, None), 60, 1.0)
base = json.loads((HERE / "predict_sample.json").read_text())
cm = lambda p: [round(float(c), 1) for c in 100 * sim.wall_R.T @ (np.asarray(p) - sim.wall_pos)]
hold_cm = lambda k: cm(sim.d.geom(f"hold_{k}").xpos)
moves = [{"limb": "RF", "to": hold_cm("b")}, {"limb": "LF", "to": hold_cm("d")},
         {"limb": "RH", "to": list(np.add(hold_cm("a"), [15, 0, 0]))}]
rows, film = score.grade(sim, {"start": base["start"], "moves": moves})
rng = np.random.default_rng(0)
ends = {}                                              # last settled pose of each move
for f, row in film:                                    # settled pose, or the last frame if the move failed
    if row and f["phase"] != "back" and (f["phase"] == "settle" or row["move"] not in ends
                                          or ends[row["move"]][1] != "settle"):
        ends[row["move"]] = (f["x"], f["phase"])
print([(r["move"], r["verdict"], r.get("why", "")[:60]) for r in rows])
for i, mv in enumerate(moves, 1):
    sim.set_x(ends[i][0])
    kp = {k: sim.keypoint(k).copy() for k in KEYMAP}
    if i == 3:                                         # break it: stretch the forearm, bend the elbow backwards
        sh, el, wr = kp["right_shoulder"], kp["right_elbow"], kp["right_wrist"]
        kp["right_wrist"] = wr + 0.20 * (wr - el) / np.linalg.norm(wr - el)
        axis = (kp["right_wrist"] - sh) / np.linalg.norm(kp["right_wrist"] - sh)
        foot = sh + ((el - sh) @ axis) * axis          # mirror the elbow across the shoulder-wrist line
        kp["right_elbow"] = 2 * foot - el
        kp["right_index"] = kp["right_wrist"] + 0.08 * axis
    mv["pose"] = {k: list(np.add(cm(p), rng.normal(0, 2.0, 3).round(1))) for k, p in kp.items()}
air = np.add(hold_cm("c"), [0, 0, 40])                 # 40 cm out from the wall in front of a hold
moves.append({"limb": "LH", "to": [round(float(v), 1) for v in air]})
out = {"problem": None, "start": base["start"], "moves": moves}
(HERE / "predict_pose_sample.json").write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
print("wrote predict_pose_sample.json", [(r["move"], r["verdict"]) for r in rows])
