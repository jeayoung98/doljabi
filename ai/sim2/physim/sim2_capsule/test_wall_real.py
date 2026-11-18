"""Self-check of the real wall as the grader loads it (../shared/inputs/1102-01-P2.sim.json): python test_wall_real.py
The wall distance must be the same number as the shared reference (shared/tools/wall_geom.py), since this sim has
its own copy of that rule."""
import sys
from pathlib import Path

import numpy as np

import score

HERE = Path(__file__).parent
SHARED = HERE.parent / "shared"
sys.path.insert(0, str(SHARED / "tools"))
from wall_geom import WallGeom  # noqa: E402

sim = score.make_sim(SHARED / "inputs" / "1102-01-P2.sim.json", None)
ref = WallGeom(SHARED / "inputs" / "1102-01-P2.sim.json")

# what was loaded
grab = sorted((k for k, h in sim.hold_info.items() if not h["no_contact"]), key=int)
assert len(sim.panels) == 5 and len(sim.holds) == 114 and len(grab) == 11, (len(sim.panels), len(sim.holds), grab)
assert sim.wall_mu == {"H": 0.7, "F": 1.06} and np.allclose(sim.m.opt.gravity, [0, 0, -9.81], atol=1e-6)
assert sim.cone("LH", "97")[1] == 0.7 and sim.cone("LF", "132")[1] == 1.06          # measured pairs, used as they are

# wall distance: same panel-choice rule as the shared reference, at points all over the wall, in front and inside
rng = np.random.default_rng(0)
pts = np.column_stack([rng.uniform(-2.8, 2.9, 4000), rng.uniform(-1.5, 1.3, 4000), rng.uniform(-0.2, 4.6, 4000)])
mine = np.array([sim.panel(p)[1] for p in pts])
_, theirs = ref.wall_dist(pts)
assert np.abs(mine - theirs).max() < 1e-5, np.abs(mine - theirs).max()      # 0.01 mm: the file is rounded to 6 digits

# a hold's wall face comes from the data (it can differ from the panel), the limb end sits on the box's outer face
c, n = sim.hold_frame("41")
assert np.allclose(n, sim.hold_info["41"]["wall_normal"]) and not np.allclose(n, sim.panel(c)[0], atol=0.05)
# contact model (shared/03): a hand's spot is its best grip's mid_m, a foot's the biggest face's centre; a hand tries
# grips first, then faces; a foot only faces; the force caps follow coef / area
g = sorted(sim.hold_info["97"]["grips"], key=lambda g: -g["coef"])[0]
assert np.allclose(sim.target("97", "LH"), g["mid_m"]) and np.allclose(sim.opts("LH", "97")[0]["axis"], -np.asarray(g["dir"]))
assert abs(sim.opts("LH", "97")[0]["cap"] - sim.grip * g["coef"]) < 1e-9
fo, ho = sim.opts("RF", "97"), sim.opts("RH", "97")
assert all(o["kind"] == "face" for o in fo) and len(ho) == len(fo) + len(sim.hold_info["97"]["grips"])
assert all(o["cap"] <= sim.mass * score.G + 1e-9 and o["mu"] == 1.06 for o in fo) and ho[-1]["mu"] == 0.7
assert sim.opts("LH", "999x") is None

# a request names a hold by source_id (the number sent) first, else hold_id; the sim's own hold number (97) is neither
lk = sim.lookup
assert (lk["116"], lk["110"], lk["H097"], lk["H132"], lk["160"]) == ("97", "84", "97", "132", "132") and "97" not in lk


# request.resolve (01): wall contact by near+dx/dy, an unknown foot spot (near null / hold id null) and number lookup
import request
H = lambda n: {"type": "hold", "id": n}
rq = {"current": {"stance": {"lh": H(110), "rh": H(110), "lf": H(99), "rf": H(160)}},
      "candidates": [{"id": 0, "stance": {"lh": H(106), "rh": H(110), "lf": {"type": "wall", "near": 106, "dx_cm": -35, "dy_cm": 0},
                                           "rf": {"type": "wall", "near": None}}},
                     {"id": 1, "stance": {"lh": H(106), "rh": H(110), "lf": H(None), "rf": {"type": "air"}}}]}
request.resolve(rq, sim)
s0, s1 = rq["candidates"][0]["stance"], rq["candidates"][1]["stance"]
assert s0["lh"]["id"] == "70" and s0["lf"]["near"] == {"hold": "70", "right_m": -0.35, "up_m": 0.0}     # 106 -> H070
assert s0["rf"]["point"] and s0["rf"]["guess"] == "발 자리 추정" and s1["lf"]["type"] == "wall" and s1["lf"]["guess"] == "형식 밖 입력"
assert s1["rf"]["type"] == "air" and len(rq["_notes"]) >= 2

# real-wall rules: 2 cm of slack against the wall panels, and a limb may be inside a neighbouring box that holds its spot
on_wall = np.array([sim.m.geom(b).name.startswith("wall_") for b in sim.pair_b])
assert on_wall.any() and sim.pair_tol[on_wall].min() == score.REAL_WALL_SLACK and sim.pair_tol[~on_wall].min() == 0
nested = {k: v for k, v in sim.nest.items() if v}
for k, others in nested.items():
    with_k = set(sim.active_pairs({"LH": k}))
    hand = [i for i, (limb, hold) in enumerate(sim.pair_hold) if limb == "LH" and hold in others]
    fore = [i for i, (limb, hold) in enumerate(sim.pair_hold) if sim.pair_arm[i] == "LH" and hold in others]
    rest = [i for i, (limb, hold) in enumerate(sim.pair_hold) if limb is None and not sim.pair_arm[i] and hold in others]
    # shared/03 11/13: skipped for that hand and its forearm only; upper arm, thigh, trunk still count
    assert hand and fore and not with_k & set(hand) and not with_k & set(fore) and set(rest) <= with_k
print("ok: panels 5, holds 114, grabbable", ", ".join(grab), "| holds whose grab spot is inside another box:",
      {k: sorted(v) for k, v in nested.items()})
