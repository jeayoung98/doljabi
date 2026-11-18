"""등반자 모델 자체 점검: T자세 손끝 스팬 = 윙스팬, 벌림(abd) 상한이 몸 바깥쪽, 근력 배율이 토크에 곱해짐.

python -I check_climber.py
"""
import mujoco
from climber import climber

H, M, SPAN = 1.62, 55, 1.65
m = mujoco.MjModel.from_xml_string(climber("W", H, M, SPAN, 0.7, 0.8)); d = mujoco.MjData(m)
jid = lambda s: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, f"W_{s}")
pos = lambda kind, s: (d.site_xpos if kind == "site" else d.xpos)[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE if kind == "site" else mujoco.mjtObj.mjOBJ_BODY, f"W_{s}")]

# 오른쪽 = +x. 오른팔·오른다리는 abd 하한, 왼쪽은 상한으로 가장 많이 벌린다
for j, site, body, out in [("shR_abd", "gripR", "uarmR", 1), ("shL_abd", "gripL", "uarmL", -1), ("hipR_abd", "toeR", "thighR", 1), ("hipL_abd", "toeL", "thighL", -1)]:
    lo, hi = m.jnt_range[jid(j)]
    d.qpos[:] = m.qpos0; d.qpos[m.jnt_qposadr[jid(j)]] = lo if out > 0 else hi; mujoco.mj_forward(m, d)
    assert (pos("site", site)[0] - pos("body", body)[0]) * out > 0.02, j

d.qpos[:] = m.qpos0; d.qpos[m.jnt_qposadr[jid("shR_abd")]], d.qpos[m.jnt_qposadr[jid("shL_abd")]] = -1.5708, 1.5708
mujoco.mj_forward(m, d)
hand = 0.108 * (SPAN - 0.259 * H) / 0.88   # grip 은 손 중간이라 손 길이 절반씩 더한다
assert abs(pos("site", "gripR")[0] - pos("site", "gripL")[0] + hand - SPAN) < 0.005

gear = lambda a: m.actuator_gear[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_ACTUATOR, f"W_{a}"), 0]
assert (gear("shR_flex"), gear("hipR_flex"), gear("waist_flex")) == (56, 128, 150)
print("OK")
