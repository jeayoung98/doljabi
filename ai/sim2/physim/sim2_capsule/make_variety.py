"""Varied and odd candidates on the dummy wall, to look at how the body moves. Writes request files here.
usage: python make_variety.py   (the copies the sims read are in ../shared/inputs/; replace them only with 주하's OK)
  variety_arms.json   hands / arms: normal, crossing, match, hand down to a foot hold, palm on the wall, one arm
  variety_legs.json   feet / legs: high foot, foot on a hand's hold, crossed legs, wide split, both feet off
  variety_body_*.json the same three candidates for different bodies (short, tall, weak arms, stiff, heavy + weak)
"""
import json
from pathlib import Path

import numpy as np

import score
from score import Sim, build

OUT = Path(__file__).parent
sim = Sim(build((OUT.parent / "shared" / "inputs" / "wall_dummy.xml").resolve(), dict(height=1.72, mass=61), 15, None), 61, 1.0)
world = lambda x, y: [round(float(v), 3) for v in sim.wall_pos + sim.wall_R @ np.array([x, y, 0.0])]
hold = lambda k: {"type": "hold", "id": k}
wall = lambda x, y: {"type": "wall", "point": world(x, y)}
air = {"type": "air"}
cur = {"lh": hold("s1"), "rh": hold("s2"), "lf": hold("f1"), "rf": hold("f2")}
jy = {"height_m": 1.72, "wingspan_m": 1.73, "mass_kg": 61.0}


def write(name, body, cands):
    req = {"wall": "dummy", "body": body, "current": {"stance": cur},
           "candidates": [{"id": i, "stance": {**cur, **ch}} for i, ch in cands]}
    (OUT / f"variety_{name}.json").write_text(json.dumps(req, ensure_ascii=False), encoding="utf-8")


write("arms", jy, [
    ("팔1 평범", {"rh": hold("a")}),
    ("팔2 왼손을 오른쪽 끝으로 교차", {"lh": hold("x1")}),
    ("팔3 오른손을 왼쪽 위로 교차", {"rh": hold("x2")}),
    ("팔4 두 손 매칭", {"rh": hold("s1")}),
    ("팔5 손을 발 홀드로", {"rh": hold("f2")}),
    ("팔6 손바닥 벽 짚기", {"rh": wall(0.65, -1.0)}),
    ("팔7 한 팔 떼기", {"lh": air}),
    ("팔8 두 손 다 위로", {"lh": hold("c"), "rh": hold("a")}),
])
write("legs", jy, [
    ("발1 평범", {"rf": hold("b")}),
    ("발2 발을 손보다 위로", {"rf": hold("a")}),
    ("발3 손 있는 홀드에 발", {"rf": hold("s2")}),
    ("발4 다리 교차", {"lf": hold("b")}),
    ("발5 벽 딛고 다리 벌리기", {"lf": wall(-0.9, -2.0), "rf": wall(0.9, -2.0)}),
    ("발6 두 발 다 떼기", {"lf": air, "rf": air}),
    ("발7 오른발 왼쪽 위로 하이스텝", {"rf": hold("d")}),
    ("발8 한 손 한 발만", {"rh": air, "lf": air}),
])
bodies = {"작은키155": {"height_m": 1.55, "wingspan_m": 1.50, "mass_kg": 48.0},
          "큰키190": {"height_m": 1.90, "wingspan_m": 1.98, "mass_kg": 80.0},
          "팔힘절반": {**jy, "strength_upper": 0.5},
          "뻣뻣함": {**jy, "flex": 0.6},
          "무겁고약함": {"height_m": 1.72, "wingspan_m": 1.73, "mass_kg": 95.0, "strength": 0.7}}
for name, body in bodies.items():
    write(f"body_{name}", body, [
        (f"{name} 왼손 높이", {"lh": hold("c")}),
        (f"{name} 두 발 떼기", {"lf": air, "rf": air}),
        (f"{name} 하이스텝", {"rf": hold("d")}),
    ])
print("wrote", sorted(p.name for p in OUT.glob("variety_*.json")))
