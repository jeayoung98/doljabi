"""Writes the requests of the eye-check GIF set for the v3 wall (problem P2, 정재영's body) to out/gif_set/<name>/request.json.
Start: both hands H084, left foot H130, right foot H132 (the real start of the climb in real_moves.json, mapped by source_id).
Names: pass_* / dyn_* / fail_* = what the grader should say."""
import json
from pathlib import Path

import numpy as np

import score

HERE = Path(__file__).parent
sim = score.make_sim(HERE.parent / "shared" / "inputs" / "1102-01-P2.sim.json", None)
H = lambda n: {"type": "hold", "id": f"H{int(n):03d}"}      # hold_id (a request may also use the sent number = source_id)
START = {"lh": H(84), "rh": H(84), "lf": H(130), "rf": H(132)}


def st(**kw):
    return {**START, **{k: (v if isinstance(v, dict) else H(v)) for k, v in kw.items()}}


c, R, _ = sim.panels[1]                                   # the low wall panel: a spot on it, 30 cm behind / 40 cm in front of it
spot = c + 0.2 * R[:, 0] + 0.2 * R[:, 1]
wall = lambda off: {"type": "wall", "point": [round(float(v), 3) for v in spot + off * R[:, 2]]}
far_r = {"type": "wall", "point": [0.9, sim.hold_frame("132")[0][1], 0.4]}      # right foot 90 cm to the right of the volume

SET = {
    "pass_01_왼손H084에서H070": st(lh=70),                        # real move 1
    "pass_02_오른손H084에서H059": st(rh=59),                      # real move 2
    "pass_03_왼손H070에서H059": ({**st(lh=59), "_from": st(lh=70)}),   # real move 4 (starts with LH on H070)
    "pass_04_오른손H059에서H051": ({**st(rh=51), "_from": st(rh=59)}),  # real move 6
    "dyn_01_오른손H084에서H070": st(rh=70),
    "dyn_02_오른손H084에서H097": st(rh=97),
    "fail_01_먼홀드H018": st(rh=18),
    "fail_02_벽뒤30cm발접촉": st(lf=wall(-0.30)),
    "fail_03_허공40cm발접촉": st(lf=wall(0.40)),
    "fail_04_손을발홀드H130로": st(rh=130),
    "fail_05_다리과벌림": st(rf=far_r),
}
out = HERE / "out" / "gif_set"
for name, cand in SET.items():
    cur = cand.pop("_from", START)
    req = {"wall": "1102-01-P2", "current": {"stance": cur}, "candidates": [{"id": name, "stance": cand}]}
    d = out / name
    d.mkdir(parents=True, exist_ok=True)
    (d / "request.json").write_text(json.dumps(req, ensure_ascii=False, indent=1), encoding="utf-8")
print(len(SET), "requests ->", out)
