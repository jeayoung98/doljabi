"""키·몸무게로 크기를 맞춘 등반자 MJCF (캡슐 몸, 경첩 관절, 관절별 토크 모터).

python -I climber.py <이름> <키 m> <몸무게 kg> <출력.xml> [윙스팬 m] [상체 근력 배율] [하체 근력 배율]
분절 길이 = 키 비율 (Drillis & Contini), 질량 = 몸무게 비율 (Winter). 구형 관절은 경첩 3개 (MJX 에서 모터 붙이기 쉬움).
팔 분절은 손끝 스팬이 윙스팬이 되게 줄인다 (기본 윙스팬 = 키). 근력 배율은 토크 상한에 곱한다: 상체 = 어깨·팔꿈치·손목, 하체 = 고관절·무릎·발목.
"""
import sys

# ponytail: 토크 상한은 문헌 대략값 (성인 남성). 사람별 측정(악력·매달리기)은 근력 배율로 넣는다
TAU = {"waist": 150, "shoulder": 80, "elbow": 70, "wrist": 15, "hip": 160, "knee": 150, "ankle": 100}
UPPER, LOWER = ("shoulder", "elbow", "wrist"), ("hip", "knee", "ankle")

def climber(name, H, M, span=None, arm_str=1.0, leg_str=1.0):
    # 손끝 스팬(어깨폭 + 양팔 위팔·아래팔·손) = 윙스팬. Drillis 팔 비율 그대로면 1.14 × 키로 리치가 13% 과대
    a = ((span or H) - 0.259 * H) / (2 * (0.186 + 0.146 + 0.108))
    tau = {k: v * (arm_str if k in UPPER else leg_str if k in LOWER else 1.0) for k, v in TAU.items()}
    L = dict(trunk=0.288 * H, neck=0.052 * H, head=0.13 * H, uarm=0.186 * a, farm=0.146 * a, hand=0.108 * a,
             thigh=0.245 * H, shank=0.246 * H, foot=0.152 * H, sh_w=0.259 * H, hip_w=0.191 * H)
    m = dict(pelvis=0.142 * M, chest=0.355 * M, head=0.081 * M, uarm=0.028 * M, farm=0.016 * M, hand=0.006 * M,
             thigh=0.100 * M, shank=0.0465 * M, foot=0.0145 * M)
    r = 0.045 * H / 1.7   # 기본 캡슐 반지름
    acts = []
    def hinges(prefix, kind, axes_ranges):
        out = []
        for ax, (lo, hi), tag in axes_ranges:
            j = f"{name}_{prefix}_{tag}"
            out.append(f'<joint name="{j}" type="hinge" axis="{ax}" range="{lo} {hi}"/>')
            acts.append(f'<motor name="{j}" joint="{j}" gear="{tau[kind]:g}" ctrlrange="-1 1"/>')
        return "".join(out)
    def arm(s):  # s = +1 오른쪽, -1 왼쪽. 팔은 아래로 늘어진 자세가 0
        p = "R" if s > 0 else "L"
        return (f'<body name="{name}_uarm{p}" pos="{s * L["sh_w"] / 2:.4f} 0 {L["trunk"] * 0.62:.4f}">'
                + hinges(f"sh{p}", "shoulder", [("1 0 0", (-3.1, 1.0), "flex"), ("0 1 0", (-3.1 if s > 0 else -0.5, 0.5 if s > 0 else 3.1), "abd"), ("0 0 1", (-1.5, 1.5), "rot")])
                + f'<geom type="capsule" fromto="0 0 0 0 0 {-L["uarm"]:.4f}" size="{r * .8:.4f}" mass="{m["uarm"]:.3f}"/>'
                + f'<body name="{name}_farm{p}" pos="0 0 {-L["uarm"]:.4f}">' + hinges(f"el{p}", "elbow", [("1 0 0", (-2.6, 0), "flex")])
                + f'<geom type="capsule" fromto="0 0 0 0 0 {-L["farm"]:.4f}" size="{r * .7:.4f}" mass="{m["farm"]:.3f}"/>'
                + f'<body name="{name}_hand{p}" pos="0 0 {-L["farm"]:.4f}">' + hinges(f"wr{p}", "wrist", [("1 0 0", (-1.2, 1.2), "flex"), ("0 1 0", (-0.5, 0.5), "dev")])
                + f'<geom type="capsule" fromto="0 0 0 0 0 {-L["hand"] * .6:.4f}" size="{r * .6:.4f}" mass="{m["hand"]:.3f}" conaffinity="5"/>'
                + f'<site name="{name}_grip{p}" pos="0 0 {-L["hand"] * .5:.4f}" size=".015"/></body></body></body>')
    def leg(s):
        p = "R" if s > 0 else "L"
        return (f'<body name="{name}_thigh{p}" pos="{s * L["hip_w"] / 2:.4f} 0 0">'
                + hinges(f"hip{p}", "hip", [("1 0 0", (-2.4, 0.5), "flex"), ("0 1 0", (-1.3 if s > 0 else -0.4, 0.4 if s > 0 else 1.3), "abd"), ("0 0 1", (-0.8, 0.8), "rot")])
                + f'<geom type="capsule" fromto="0 0 0 0 0 {-L["thigh"]:.4f}" size="{r * 1.2:.4f}" mass="{m["thigh"]:.3f}"/>'
                + f'<body name="{name}_shank{p}" pos="0 0 {-L["thigh"]:.4f}">' + hinges(f"kn{p}", "knee", [("1 0 0", (0, 2.6), "flex")])
                + f'<geom type="capsule" fromto="0 0 0 0 0 {-L["shank"]:.4f}" size="{r * .9:.4f}" mass="{m["shank"]:.3f}"/>'
                + f'<body name="{name}_foot{p}" pos="0 0 {-L["shank"]:.4f}">' + hinges(f"an{p}", "ankle", [("1 0 0", (-0.9, 0.6), "flex"), ("0 1 0", (-0.4, 0.4), "inv")])
                + f'<geom type="capsule" fromto="0 -.02 -.03 0 {L["foot"] * .75:.4f} -.03" size="{r * .6:.4f}" mass="{m["foot"]:.3f}" conaffinity="5"/>'   # 발끝 = +y = 벽 쪽. 손·발만 홀드(4)와 부딪힘
                + f'<site name="{name}_toe{p}" pos="0 {L["foot"] * .7:.4f} -.03" size=".015"/></body></body></body>')
    hip_z = 0.53 * H
    body = (f'<body name="{name}_pelvis" childclass="{name}" pos="0 -1 {hip_z:.4f}"><freejoint name="{name}_root"/>'
            f'<geom type="capsule" fromto="{-L["hip_w"] / 2:.4f} 0 0 {L["hip_w"] / 2:.4f} 0 0" size="{r * 1.4:.4f}" mass="{m["pelvis"]:.3f}"/>'
            f'<site name="{name}_hip" size=".02"/>'
            + leg(1) + leg(-1)
            + f'<body name="{name}_chest" pos="0 0 {r:.4f}">'
            + hinges("waist", "waist", [("1 0 0", (-0.6, 1.2), "flex"), ("0 1 0", (-0.5, 0.5), "side"), ("0 0 1", (-0.7, 0.7), "rot")])
            + f'<geom type="capsule" fromto="0 0 0 0 0 {L["trunk"] * .62:.4f}" size="{r * 1.9:.4f}" mass="{m["chest"]:.3f}"/>'
            + f'<geom type="sphere" pos="0 0 {L["trunk"] * .62 + L["neck"] + L["head"] * .45:.4f}" size="{L["head"] * .45:.4f}" mass="{m["head"]:.3f}"/>'
            + arm(1) + arm(-1) + '</body></body>')
    # 자기 몸끼리는 안 부딪힘 (contype 2 & conaffinity 1), 벽·홀드·바닥(기본 1/1)과는 부딪힘
    # 관절 범위는 rad. compiler 를 안 쓰면 MJCF 기본(degree)으로 읽혀 따로 열 때 몸이 거의 굳는다
    return (f'<mujoco model="{name}"><compiler angle="radian"/><default><default class="{name}"><geom friction="1 .01 .001" contype="2" conaffinity="1" rgba=".25 .5 .85 1"/></default></default>'
            f'<worldbody>{body}</worldbody><actuator>{"".join(acts)}</actuator></mujoco>')

if __name__ == "__main__":
    name, H, M, out = sys.argv[1], float(sys.argv[2]), float(sys.argv[3]), sys.argv[4]
    span, arm_str, leg_str = (list(map(float, sys.argv[5:8])) + [None, 1.0, 1.0][len(sys.argv[5:8]):])
    open(out, "w", encoding="utf-8").write(climber(name, H, M, span, arm_str, leg_str))
    print("wrote", out)
