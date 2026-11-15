"""손바닥 목표가 홀드 메시 안에 드는지 오프라인으로 재기 (SIM2_HOOK 기울기·거리 고르기용, 11/15).
usage: python3 hand_in_stone.py <보기 폴더(예: 결과/결과보기/3_손목수정)> <physim/shared/inputs/1102-01-P2.sim.json>
보기 폴더의 wall.js 메시와 실제 동작 마지막 프레임의 손 홀드를 쓴다. 순수 파이썬. 출력: 기울기·거리별로 홀드마다 손바닥 중심이
돌 속(+) / 밖(-) 몇 cm. 손 고르기는 score.py SIM2_HOOK 과 같은 규칙(coef x (1+cos(dir, 아래+0.3x벽바깥))/2)."""
import json, math, sys
V, SIMJ = sys.argv[1], sys.argv[2]
def load_js(p, key):
    t = open(p, encoding="utf-8").read(); return json.loads(t[t.index("=") + 1:].rstrip().rstrip(";"))
W = load_js(V + "/wall.js", "PV_WALL")
sim = json.load(open(SIMJ))
sub = lambda a, b: [a[i] - b[i] for i in range(3)]; add = lambda a, b: [a[i] + b[i] for i in range(3)]
mul = lambda a, s: [x * s for x in a]; dot = lambda a, b: sum(a[i] * b[i] for i in range(3))
cross = lambda a, b: [a[1]*b[2]-a[2]*b[1], a[2]*b[0]-a[0]*b[2], a[0]*b[1]-a[1]*b[0]]
norm = lambda a: mul(a, 1 / (math.sqrt(dot(a, a)) + 1e-12))
unit_ = norm
def qrot(q, v):  # q = w,x,y,z
    w, x, y, z = q; u = [x, y, z]; t = mul(cross(u, v), 2); return add(add(v, mul(t, w)), cross(u, t))
tri = {}
for g in W["geoms"]:
    if g["name"].startswith("hvis_"):
        m = W["meshes"][g["mesh"]]; p = g["pose"]; vs = m["vert"]; P = [add(qrot(p[3:7], vs[i:i+3]), p[:3]) for i in range(0, len(vs), 3)]
        f = m["face"]; tri[g["name"][5:]] = ([P[f[i]] for i in range(0, len(f), 3)], [P[f[i+1]] for i in range(0, len(f), 3)], [P[f[i+2]] for i in range(0, len(f), 3)], p[:3])
def ray(o, d, T):
    A, B, C, _ = T; hits = []
    for a, b, c in zip(A, B, C):
        e1, e2 = sub(b, a), sub(c, a); h = cross(d, e2); det = dot(e1, h)
        if abs(det) < 1e-12: continue
        s = sub(o, a); u = dot(s, h) / det
        if u < 0 or u > 1: continue
        q = cross(s, e1); v = dot(d, q) / det
        if v < 0 or u + v > 1: continue
        t = dot(e2, q) / det
        if t > 1e-9: hits.append(t)
    return hits
DIRS = [norm(d) for d in ([1,0,0],[-1,0,0],[0,1,0],[0,-1,0],[0,0,1],[0,0,-1],[1,1,1],[1,-1,1],[-1,1,1],[-1,-1,1],[1,1,-1],[1,-1,-1],[-1,1,-1],[-1,-1,-1])]
def depth(p, T):  # >0: inside by that much (nearest hit), <0: outside, clearance
    ins, mind = 0, 9.0
    for d in DIRS:
        h = ray(p, d, T); ins += len(h) % 2; mind = min([mind] + h)
    return mind if ins > len(DIRS) / 2 else -mind
out = W["out"]
HOOK_IN = {"hand": 0.02, "finger": 0.015, "two": 0.01, "one": 0.006, "half": 0.003}
HL = 0.18
holds = {str(h["num"]): h for h in sim["holds"]}
def palms(num, TILT=60, F=0.5):
    h = holds[num]; _w = unit_([0.3*out[0], 0.3*out[1], -1 + 0.3*out[2]]); gs = sorted(h.get("grips") or [], key=lambda g: -g.get("coef", 0) * (1 + dot(g["dir"], _w)) / 2)
    if not gs: return None
    g = gs[0]; d = norm(g["dir"]); ax = mul(d, -1); line = norm(sub(g["b_m"], g["a_m"])); mid = g["mid_m"]
    back = norm(sub(mul(line, dot(ax, line)), ax))
    old = add(mid, mul(back, 0.4 * HL))
    nrm = norm(cross(line, d)); c0 = tri[num][3]
    s = dot(nrm, out) if abs(dot(nrm, out)) >= 0.3 else dot(nrm, sub(mid, c0))
    if s < 0: nrm = mul(nrm, -1)
    t = math.radians(TILT); nb = norm(add(mul(back, math.cos(t)), mul(nrm, math.sin(t))))
    tip = add(mid, mul(d, HOOK_IN.get(g.get("depth"), 0.01)))
    new = add(tip, mul(nb, F * HL))
    return old, new, g.get("depth")
used = set()
for f in sorted(__import__("glob").glob(V + "/data/real*.js")):
    t = open(f, encoding="utf-8").read(); d = json.loads(t[t.index("]=") + 2:].rstrip().rstrip(";")); c = d["frames"][-1]["contacts"]
    used |= {c["LH"], c["RH"]}
R = 0.043
print("tilt  F   | palm clearance per hold (cm, - = outside)            | worst  | palm-to-jaw-line cm")
for TILT in (0, 15, 30, 45, 60):
    for F in (0.35, 0.5):
        vals = []
        for num in sorted(used, key=lambda x: int(x) if x.isdigit() else 999):
            if num in tri and num in holds and palms(num):
                o, n, dep = palms(num, TILT, F); vals.append(depth(n, tri[num]))
        print(f"{TILT:4} {F:4} | " + " ".join(f"{100*v:+5.1f}" for v in vals) + f" | {100*max(vals):+5.1f}")
