"""python test_request.py — the 11/11 request format: person values, contacts, missing holds, reason codes."""
import json
from pathlib import Path

import numpy as np

import request
import score
from score import HUMAN

HERE = Path(__file__).parent
INPUTS = HERE.parent / "shared" / "inputs"   # files the three sims share (physim/shared/inputs)

# body: wingspan becomes a ratio, upper / lower strength pass through, unknown keys are dropped
h = request.body_to_human({"name": "x", "height_m": 1.72, "wingspan_m": 1.73, "mass_kg": 61.0, "strength_upper": 0.5})
assert h == {"height": 1.72, "mass": 61.0, "ape": 1.73 / 1.72, "strength_upper": 0.5}, h
people = json.loads((INPUTS / "people.json").read_text(encoding="utf-8"))
assert request.body_to_human(people["jaeyoung"])["height"] == 1.72

# upper-body strength halves the shoulder limit and the grip, not the hip
base = score.make_sim(INPUTS / "wall_dummy.xml", 15)
score.apply_human({"strength_upper": 0.5})
weak = score.make_sim(INPUTS / "wall_dummy.xml", 15)
score.apply_human({"strength_upper": None})
lim = lambda s, part: s.dof_lim[s.jr[[n.startswith(part) for n in s.hnames]]]
assert np.allclose(lim(weak, "shoulder"), 0.5 * lim(base, "shoulder")) and np.allclose(lim(weak, "hip"), lim(base, "hip"))
assert abs(weak.grip - 0.5 * base.grip) < 1e-9

# contacts: air -> no contact; wall -> a spot on the wall surface; hold ids as names; ids not in the map
sim, walls = base, {}
hold = lambda k: {"type": "hold", "id": k}
p = sim.wall_pos + sim.wall_R @ np.array([-0.45, -2.05, 0.10])          # 10 cm off the wall
st = request.stance_of(sim, {"lh": hold("s1"), "rh": hold(7), "lf": {"type": "wall", "point": p.tolist()},
                             "rf": {"type": "air"}}, [], "stop", walls)
assert st["LH"] == "s1" and st["RH"] == "7" and "RF" not in st and st["LF"] in sim.smears
spot = sim.smears[st["LF"]]
assert abs((spot - sim.wall_pos) @ sim.wall_R[:, 2] - score.FOOT_R) < 1e-9          # pulled onto the wall
assert abs(list(walls.values())[0][1] - 0.10) < 1e-9                                 # and how far off it was
req = {"current": {"stance": {"lh": hold("s1")}}, "candidates": [{"id": 0, "stance": {"lh": hold(999)}}]}
assert request.missing_holds(req, set(sim.holds)) == ["999"]
assert request.stance_of(sim, {"lh": hold(999)}, ["999"], "air", {}) == {}           # air: the limb has no contact
assert request.stance_of(sim, {"lh": hold(999)}, ["999"], "skip", {}) is None        # skip: the candidate is dropped

# a hand on the bare wall uses skin friction, a foot shoe friction; a hold by coordinates has a target
assert abs(sim.cone("LH", st["LF"])[1] - np.sqrt(HUMAN["skin_mu"] * score.WALL_MU)) < 1e-9
assert abs(sim.cone("LF", st["LF"])[1] - np.sqrt(HUMAN["shoe_mu"] * score.WALL_MU)) < 1e-9
sim.extra["n1"] = p
assert np.allclose(sim.target("n1"), p + 0.03 * sim.wall_R[:, 2])

# a second limb on an occupied hold sits beside it; several changed limbs go feet first
name, why = request.seat(sim, {"LH": "s1"}, "RH", "s1")
assert name == "s1+RH" and why is None and request.seat(sim, {"LH": "s1"}, "RH", "s2") == ("s2", None)
assert [l for l in request.STEP_ORDER if l in ("RH", "LF")] == ["LF", "RH"]

# reason codes
vc = score.verdict_code
assert vc("pass", "pass", 0, 0, 0, 0.5) is None and vc("fail", "fail", 0.4, 0, 0, np.inf) == "reach"
assert vc("fail", "fail", 0, 0, 0.05, 0.5) == "penetration" and vc("fail", "pass", 0, 0, 0, 0.5) == "joint_range"
assert vc("dynamic", "dynamic", 0, 0, 0, np.inf) == "balance" and vc("borderline", "borderline", 0, 0, 0, 1.1) == "strength"
# which order of moving the limbs is kept: better verdict first, then the lower effort; no effort is worst
k = request.order_key
row = lambda v, e: {"verdict": v, "effort": e}
assert k(row("pass", 0.9)) > k(row("borderline", 0.5)) > k(row("dynamic", None)) > k(row("fail", None))
assert k(row("pass", 0.6)) > k(row("pass", 0.9)) and k(row("borderline", 1.05)) > k(row("borderline", None))
print("ok")
