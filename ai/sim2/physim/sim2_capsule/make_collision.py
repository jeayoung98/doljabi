"""Collision test: the dummy wall plus two obstacles, and the same two moves on both walls.

python make_collision.py  ->  wall_collision.xml, predict_collision.json
  then  python score.py ../shared/inputs/wall_dummy.xml predict_collision.json --out out_col_plain
        python score.py wall_collision.xml predict_collision.json --out out_col
  1. RH s2 -> a    a 12 cm bump sits on the straight path          the hand should go over it
  2. LH s1 -> c    a 40 cm deep volume between the hand and c      no going through it
"""
import json
from pathlib import Path

HERE = Path(__file__).parent
INPUTS = HERE.parent / "shared" / "inputs"   # files the three sims share (physim/shared/inputs)
xml = (INPUTS / "wall_dummy.xml").read_text()
blocks = ('      <geom name="hold_bump" type="ellipsoid" pos="0.275 -0.675 0.03" size="0.07 0.07 0.09" '
          'contype="0" conaffinity="0" rgba=".3 .5 .9 1"/>\n'
          '      <geom name="hold_vol" type="box" pos="-0.2 -0.35 0.2" size="0.25 0.12 0.2" '
          'contype="0" conaffinity="0" rgba=".3 .5 .9 1"/>\n')
xml = xml.replace('      <geom name="hold_far"', blocks + '      <geom name="hold_far"', 1)
(HERE / "wall_collision.xml").write_text(xml)
start = json.loads((HERE / "predict_sample.json").read_text())["start"]
moves = [{"limb": "RH", "to": [35.0, -45.0, 2.5], "case": "경로 위 혹 넘어가기"},
         {"limb": "LH", "to": [-15.0, -10.0, 2.5], "case": "40 cm 볼륨 통과 금지"}]
(HERE / "predict_collision.json").write_text(json.dumps({"problem": None, "start": start, "moves": moves},
                                                        indent=1, ensure_ascii=False), encoding="utf-8")
print("wrote wall_collision.xml, predict_collision.json")
