"""하얀색문제 14개 홀드: 유형(사람 라벨, 정답) + 사진 판단(입술 위치) -> 8방향 pull/push.
각도: 화면 기준, 0 = D(아래), 90 = L, 180 = U, 270 = R.  ψ = 면이 바라보는 쪽(바깥 법선),  그 면이 받는 힘 방향 φ = ψ + 180."""
import cv2, json, math, numpy as np, sys
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
plt.rcParams["font.family"] = "Malgun Gothic"; plt.rcParams["axes.unicode_minus"] = False
root, out_json, out_png = sys.argv[1:4]
c = json.load(open(root + "/1026암장/8]/하얀색문제.json", encoding="utf-8"))
img = cv2.imdecode(np.fromfile(root + "/1026암장/8]/20261026_211555.jpg", np.uint8), cv2.IMREAD_COLOR)

# 유형별 면 등급 (hook = 당김, press = 밈, beta = 버티는 각도 폭)
FACE = {
    "jug_lip":    dict(hook=3.0, press=2.0, beta=60, note="손이 안쪽으로 말려 들어감(인컷 입술)"),
    "crimp_lip":  dict(hook=1.5, press=0.8, beta=40, note="손가락 끝 한 마디만 걸림, 손 안 들어감"),
    "crimp_lip2": dict(hook=1.0, press=0.6, beta=40, note="보조 엣지"),
    "sloper_face":dict(hook=0.8, press=2.0, beta=35, note="걸림 없음, 손바닥 마찰. 누르기(맨틀·팜)가 더 셈"),
    "chip_top":   dict(hook=0.4, press=1.5, beta=45, hbeta=30, note="손끝으로 잠깐 걸 수 있음(pull ±30°), 주로 발 디딤(위 면을 아래로 누름)"),
}
BODY = {"jug": (0.6, 0.8), "crimp": (0.3, 0.4), "sloper": (0.5, 1.0), "chip": (0.0, 0.5)}   # 나머지 외곽(hook, press), beta 30
U, L, D, R = 180, 90, 0, 270
J = {  # 홀드별 판단: (면 종류, ψ 범위(도) 또는 고정 ψ, 근거)
    1: [("sloper_face", (150, 210), "위쪽 둥근 테두리"), ("sloper_face", (240, 300), "오른쪽 긴 테두리"), ("sloper_face", 45, "안쪽 오목면(왼쪽 아래를 봄)")],
    2: [("sloper_face", (130, 230), "위쪽 오목한 골")],
    3: [("crimp_lip", (150, 215), "위 끝 평평하게 잘린 엣지"), ("crimp_lip2", (60, 120), "왼쪽 긴 엣지(4번과 짝)")],
    4: [("crimp_lip", (240, 300), "오른쪽 긴 엣지(아래쪽 그림자)")],
    5: [("jug_lip", (170, 235), "오른쪽 위 대각선 입술")],
    6: [("chip_top", (135, 225), "위 면")], 7: [("chip_top", (135, 225), "위 면")], 8: [("chip_top", (135, 225), "위 면")], 9: [("chip_top", (135, 225), "위 면")],
    10: [("crimp_lip", (60, 120), "왼쪽 엣지(11번과 짝)")], 11: [("crimp_lip", (240, 300), "오른쪽 엣지(그림자 진 쪽)")],
    12: [("crimp_lip", (145, 215), "위쪽 엣지")], 13: [("crimp_lip", (145, 215), "위쪽 엣지(오른쪽으로 올라감)")],
    14: [("sloper_face", (150, 210), "위쪽 둥근 끝"), ("sloper_face", 250, "오른쪽 오목한 홈")],
}
B = ["D", "DL", "L", "UL", "U", "UR", "R", "DR"]; th = np.arange(360)
wrap = lambda d: (d + 180) % 360 - 180
def edges(P):                                   # 외곽 변마다 (바깥 법선 ψ, 길이)
    cen = P.mean(0); out = []
    for i in range(len(P)):
        a, b = P[i], P[(i + 1) % len(P)]; d = b - a; Ln = np.linalg.norm(d)
        if Ln < 1e-6: continue
        n = np.array([d[1], -d[0]]) / Ln
        if np.dot((a + b) / 2 - cen, n) < 0: n = -n
        out.append((math.degrees(math.atan2(-n[0], n[1])) % 360, Ln))
    return out
def lobe(phi, g, beta): dd = wrap(th - phi); return g * np.clip(np.cos(np.pi / 2 * dd / beta), 0, None) * (abs(dd) < beta)
res = []
for a in c["annotations"]:
    t = a["attributes"]["hold_type"]; P = np.array(a["segmentation"][0]).reshape(-1, 2); E = edges(P)
    pull, push = np.zeros(360), np.zeros(360); faces = []; used = np.zeros(len(E), bool)
    for kind, rng, why in J[a["id"]]:
        f = FACE[kind]
        if isinstance(rng, tuple):
            sel = [i for i, (ps, _) in enumerate(E) if wrap(ps - rng[0]) >= 0 and wrap(ps - rng[1]) <= 0]
            w = np.array([E[i][1] for i in sel]); v = np.array([[math.cos(math.radians(E[i][0])), math.sin(math.radians(E[i][0]))] for i in sel])
            psi = math.degrees(math.atan2(*(v * w[:, None]).sum(0)[::-1])) % 360; used[sel] = True
        else: psi = rng
        phi = (psi + 180) % 360
        pull = np.maximum(pull, lobe(phi, f["hook"], f.get("hbeta", f["beta"]))); push = np.maximum(push, lobe(phi, f["press"], f["beta"]))
        faces.append(dict(face=kind, why=why, psi=round(psi), phi=round(phi), hook=f["hook"], press=f["press"], beta=f["beta"]))
    bh, bp = BODY[t]
    for i, (ps, _) in enumerate(E):                # 나머지 외곽 = 몸통 면
        if used[i]: continue
        pull = np.maximum(pull, lobe((ps + 180) % 360, bh, 30)); push = np.maximum(push, lobe((ps + 180) % 360, bp, 30))
    b8 = lambda p: [round(float(np.mean(p[[(k * 45 + j) % 360 for j in range(-22, 23)]])), 2) for k in range(8)]
    res.append(dict(id=a["id"], hold_type=t, faces=faces, pull8=dict(zip(B, b8(pull))), push8=dict(zip(B, b8(push))), _p=(pull, push), _P=P, _b=a["bbox"]))
json.dump({"image": "20261026_211555.jpg", "source": "1026암장/8]/하얀색문제.json", "angle": "화면 기준 0=D 90=L 180=U 270=R, 8방향 = 45도 칸 평균",
           "face_grades": FACE, "body_grades": BODY, "holds": [{k: v for k, v in r.items() if not k.startswith("_")} for r in res]},
          open(out_json, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
for r in res: print(r["id"], r["hold_type"], "pull", list(r["pull8"].values()), "push", list(r["push8"].values()))

fig = plt.figure(figsize=(18, 19), dpi=90); rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
for k, r in enumerate(res):
    row, col = divmod(k, 4); X, Y = col * 0.25, 0.95 - (row + 1) * 0.228 + 0.03
    x, y, w, h = r["_b"]; m = max(w, h) * 0.3 + 10; x0, y0 = int(max(0, x - m)), int(max(0, y - m))
    ax = fig.add_axes([X + 0.005, Y + 0.01, 0.105, 0.2]); ax.imshow(rgb[y0:int(y + h + m), x0:int(x + w + m)]); ax.axis("off")
    Q = r["_P"] - [x0, y0]; ax.plot(*np.vstack([Q, Q[:1]]).T, color="yellow", lw=1)
    for f in r["faces"]:
        cx, cy = Q.mean(0); L_ = max(w, h) * 0.45; rad = math.radians(f["phi"])
        ax.annotate("", xy=(cx + L_ * -math.sin(rad), cy + L_ * math.cos(rad)), xytext=(cx, cy), arrowprops=dict(arrowstyle="-|>", color="#e53935" if f["hook"] >= f["press"] else "#1e88e5", lw=2))
    ax.set_title(f'{r["id"]} {r["hold_type"]}', fontsize=11)
    pa = fig.add_axes([X + 0.125, Y + 0.035, 0.11, 0.15], projection="polar"); pa.set_theta_zero_location("S"); pa.set_theta_direction(-1)
    for p8, cl, off in ((list(r["pull8"].values()), "#e53935", -10), (list(r["push8"].values()), "#1e88e5", 10)):
        pa.bar(np.radians(np.arange(8) * 45 + off), p8, width=np.radians(18), color=cl, alpha=.75)
    top = max(1.0, max(list(r["pull8"].values()) + list(r["push8"].values())) * 1.1); tk = [t_ for t_ in (0.5, 1, 2, 3) if t_ < top]; pa.set_ylim(0, top); pa.set_rorigin(-top * 0.08); pa.set_yticks(tk); pa.set_yticklabels([f"{t_:g}" for t_ in tk], fontsize=7, color="#888"); pa.set_rlabel_position(202); pa.set_xticks(np.radians(np.arange(8) * 45)); pa.set_xticklabels(B, fontsize=8)
    fig.text(X + 0.125, Y - 0.005, "      " + " ".join(f"{b:>4}" for b in B) + "\npull  " + " ".join(f"{v:4.2f}" for v in r["pull8"].values()) + "\npush  " + " ".join(f"{v:4.2f}" for v in r["push8"].values()), fontsize=8, ha="center", va="top", family="Consolas", color="#333")
fig.text(0.01, 0.99, "하얀색문제 14개 홀드 — 8방향 당김(빨강)·밈(파랑) 세기 (홀드마다 눈금 다름, 숫자로 비교)   (방향 = 손·발이 홀드에 거는 힘, 화면 기준 D=아래)   화살표 = 판단한 주요 면이 받는 힘 방향", fontsize=13, va="top")
from matplotlib.patches import Patch
fig.legend(handles=[Patch(color="#e53935", label="당김 pull"), Patch(color="#1e88e5", label="밈 push")], loc="upper right", bbox_to_anchor=(0.99, 0.985), ncol=2, fontsize=11, frameon=False)
fig.savefig(out_png); print("saved")
