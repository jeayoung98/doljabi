"""Match / finish test on the dummy wall, plus a wall where the top hold is too narrow for two hands.

python make_match.py  ->  predict_match.json, wall_narrow.xml
  then  python score.py ../shared/inputs/wall_dummy.xml  predict_match.json --out out_match          (match, finish)
        python score.py wall_narrow.xml predict_match.json --out out_match_narrow   (no room for the second hand)
  1. RH s2 -> s1   the left hand is already on s1: the right hand goes beside it
  top = s1         both hands on it -> finished
"""
import json
from pathlib import Path

HERE = Path(__file__).parent
INPUTS = HERE.parent / "shared" / "inputs"   # files the three sims share (physim/shared/inputs)
start = json.loads((HERE / "predict_sample.json").read_text())["start"]
pred = {"problem": None, "top": [-25.0, -95.0, 2.5], "start": start,
        "moves": [{"limb": "RH", "to": [-25.0, -95.0, 2.5], "case": "왼손이 있는 홀드에 오른손 매칭"}]}
(HERE / "predict_match.json").write_text(json.dumps(pred, indent=1, ensure_ascii=False), encoding="utf-8")
xml = (INPUTS / "wall_dummy.xml").read_text()
wide = '<geom name="hold_s1" type="ellipsoid" pos="-0.25 -0.95 0.025" size="0.06 0.045 0.03"'
assert wide in xml
(HERE / "wall_narrow.xml").write_text(xml.replace(wide, wide.replace('size="0.06 ', 'size="0.03 ')))   # 6 cm wide
print("wrote predict_match.json, wall_narrow.xml")
