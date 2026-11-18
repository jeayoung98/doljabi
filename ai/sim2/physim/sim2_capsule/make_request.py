"""A sample request in the 11/11 format on the dummy wall (hold ids are the dummy's hold names).

python make_request.py  ->  request_sample.json here (the copy the sims read is ../shared/inputs/; replace it only with 주하's OK)
  then  python request.py ../shared/inputs/wall_dummy.xml ../shared/inputs/request_sample.json --person jaeyoung --out out_request [--gif]
Candidates from the start stance (hands s1 / s2, feet f1 / f2):
  0  rh -> a                 one hand move
  1  rh -> s1                match: the left hand is already there
  2  lf -> air               left foot off, three contacts
  3  lf -> wall point        left foot on the bare wall, 25 cm left of its hold
  4  lh -> far               2.6 m up: out of reach
  5  (same as current)       no change
  6  rf -> b, lf -> d        two limbs change
  7  rh -> n1                a hold given only by coordinates (extra_holds)
"""
import json
from pathlib import Path

import numpy as np

import score
from score import Sim, build

HERE = Path(__file__).parent
INPUTS = HERE.parent / "shared" / "inputs"   # files the three sims share (physim/shared/inputs)
sim = Sim(build((INPUTS / "wall_dummy.xml").resolve(), dict(height=1.72, mass=61), 15, None), 61, 1.0)
world = lambda x, y: [round(float(v), 3) for v in sim.wall_pos + sim.wall_R @ np.array([x, y, 0.0])]   # wall m -> scene
hold = lambda k: {"type": "hold", "id": k}
cur = {"lh": hold("s1"), "rh": hold("s2"), "lf": hold("f1"), "rf": hold("f2")}
req = {"wall": "dummy", "body": {"height_m": 1.72, "wingspan_m": 1.73, "mass_kg": 61.0},
       "extra_holds": {"n1": world(0.5, -0.7)},
       "current": {"stance": cur},
       "candidates": [
           {"id": 0, "stance": {**cur, "rh": hold("a")}},
           {"id": 1, "stance": {**cur, "rh": hold("s1")}},
           {"id": 2, "stance": {**cur, "lf": {"type": "air"}}},
           {"id": 3, "stance": {**cur, "lf": {"type": "wall", "point": world(-0.45, -2.05)}}},
           {"id": 4, "stance": {**cur, "lh": hold("far")}},
           {"id": 5, "stance": dict(cur)},
           {"id": 6, "stance": {**cur, "rf": hold("b"), "lf": hold("d")}},
           {"id": 7, "stance": {**cur, "rh": hold("n1")}}]}
(HERE / "request_sample.json").write_text(json.dumps(req, indent=1, ensure_ascii=False), encoding="utf-8")
print("wrote request_sample.json")
