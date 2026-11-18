"""Foot-adjustment test on the dummy wall: a hand move that only works after stepping a foot up.

python make_footstep.py  ->  predict_footstep.json
  then  python score.py ../shared/inputs/wall_dummy.xml predict_footstep.json --out out_footstep
  1. RF f2 -> b   a normal foot move
  2. RH s2 -> e   125 cm above the hand with the left foot still on its start hold: out of reach
The prediction skips the left-foot move. The sim should step the left foot up (onto d) first and then reach.
Expected (11/10): search on -> move 2 "dynamic" after "왼발을 홀드 d로 먼저 옮김"; search off -> fail, 43 cm short.
Compare with the search off:
  python -c "import score, sys; score.FOOT_ADJUST = False; sys.argv = ['score.py', '../shared/inputs/wall_dummy.xml',
             'predict_footstep.json', '--human', '../shared/inputs/human.json', '--out', 'out_footstep_off']; score.main()"
"""
import json
from pathlib import Path

HERE = Path(__file__).parent
start = json.loads((HERE / "predict_sample.json").read_text())["start"]
pred = {"problem": None, "start": start,
        "moves": [{"limb": "RF", "to": [30.0, -165.0, 2.5]},
                  {"limb": "RH", "to": [40.0, 35.0, 2.5], "case": "왼발을 안 올리고 125 cm 위 홀드로"}]}
(HERE / "predict_footstep.json").write_text(json.dumps(pred, indent=1, ensure_ascii=False), encoding="utf-8")
print("wrote predict_footstep.json")
