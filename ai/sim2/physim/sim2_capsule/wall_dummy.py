"""Stand-in for the teammate's wall until the real files arrive, in the teammate's wall frame:
x right (facing the wall), y up ALONG the main panel, z out of the wall (toward the climber), z = 0 main panel,
origin ~ wall centre. The MJCF is in metres; predictions are in cm (as the teammate's files).

Writes wall_dummy.xml (body "wall"; holds = geoms named hold_*; obstacles = geoms that collide) and
predict_sample.json (last move deliberately out of reach). The overhang is NOT in the file: pass --overhang.
"""
import json
from pathlib import Path

import mujoco
import numpy as np

HERE = Path(__file__).parent
# (x, y) in metres on the main panel, wall frame
HOLDS = {"s1": (-0.25, -0.95), "s2": (0.20, -0.90), "f1": (-0.20, -2.05), "f2": (0.25, -2.10),
         "a": (0.35, -0.45), "b": (0.30, -1.65), "c": (-0.15, -0.10), "d": (-0.25, -1.50),
         "e": (0.40, 0.35), "far": (-0.70, 1.70), "x1": (0.80, -0.70), "x2": (-0.80, 0.10)}
MOVES = [("RH", "a"), ("RF", "b"), ("LH", "c"), ("LF", "d"), ("RH", "e"), ("LH", "far")]


def wall_xml() -> str:
    holds = "\n".join(
        f'      <geom name="hold_{k}" type="ellipsoid" pos="{x} {y} 0.025" size="0.06 0.045 0.03" contype="0" conaffinity="0" rgba=".95 .6 .1 1"/>'
        for k, (x, y) in HOLDS.items())
    return f"""<mujoco model="wall_dummy">
  <worldbody>
    <body name="wall">
      <geom name="wall_face" type="box" pos="0 0 -0.05" size="2 2.5 0.05" rgba=".8 .75 .65 1"/>
{holds}
    </body>
  </worldbody>
</mujoco>"""


if __name__ == "__main__":
    (HERE / "wall_dummy.xml").write_text(wall_xml(), encoding="utf-8")
    m = mujoco.MjModel.from_xml_string(wall_xml())
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    rng = np.random.default_rng(0)
    cm = lambda k: [round(float(c), 1) for c in 100 * d.geom(f"hold_{k}").xpos + rng.normal(0, 1.0, 3)]  # ~1 cm noise
    pred = {"start": {"LH": cm("s1"), "RH": cm("s2"), "LF": cm("f1"), "RF": cm("f2")},
            "moves": [{"limb": l, "to": cm(k), "prob": round(float(rng.uniform(0.4, 0.9)), 2)} for l, k in MOVES]}
    (HERE / "predict_sample.json").write_text(json.dumps(pred, indent=1), encoding="utf-8")
    print(json.dumps(pred))
