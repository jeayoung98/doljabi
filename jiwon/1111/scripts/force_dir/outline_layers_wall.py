"""3D 벽 모델의 문제 홀드로 '외곽선 힘방향 단계 계수' 지정 화면을 만든다 (01 벽 = out/mesh3d/bkred_1102/final).
예전 화면(outline_layers.py, 사진 한 장 + 라벨 JSON)과 계산은 같고, 달라지는 점:
  - 그림: 홀드마다 가장 정면에서 찍힌 실제 사진을 골라, 그 홀드가 붙은 벽면(wall_point, wall_normal)에 맞춰 편 것. 그림의 아래 = 벽면을 따라 내려가는 중력 방향.
  - 외곽선: 3D 메시에서 그 홀드 조각의 테두리를 같은 벽면에 내린 것 (cm 단위가 정확).
  - 홀드 종류가 아직 없으므로 화면에서 고른다 (1차 판단은 --suggest cfg 의 type). 걸리는 깊이도 고를 수 있다 (저장만, 계산에는 아직 안 씀).
  - 저장 JSON 에 홀드별 벽면 좌표축(u 오른쪽, v 위, n 벽 밖)이 들어가서, 나중에 8방향을 3D 방향으로 바꿀 수 있다.
사용: python scripts/force_dir/outline_layers_wall.py --problem-id 1102-01-P2 --out-html out/1102-01-P2_빨강_외곽선힘방향_단계계수.html [--suggest scripts/force_dir/cfg_bkred_red_layers.py] [--sheet 확인그림.jpg]
"""
import argparse, base64, json, os, runpy, sys
import cv2, numpy as np, trimesh
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from outline_base import edges
from outline_layers import COEF

ap = argparse.ArgumentParser(); ap.add_argument("--final", default="out/mesh3d/bkred_1102/final/"); ap.add_argument("--problem-id", required=True)
ap.add_argument("--out-html", required=True); ap.add_argument("--suggest", default=None); ap.add_argument("--sheet", default=None, help="홀드 그림을 한 장에 모은 확인 그림")
a = ap.parse_args(); D = a.final
SUG = runpy.run_path(a.suggest)["SUGGEST"] if a.suggest else {}
J = json.load(open(D + f"sim_export/problems/{a.problem_id}.json", encoding="utf-8")); prob, wall = J["problem"], J["wall"]
up = np.array(wall["floor_plane"]["normal"], float); up /= np.linalg.norm(up); off = wall["floor_plane"]["offset_cm"]
CJ = json.load(open(D + "sim_export/cameras_wall_cm.json", encoding="utf-8")); root = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(D))), CJ["image_root"])
m = trimesh.load(D + "wall_cm_full.ply", process=False); V = np.asarray(m.vertices); F = np.asarray(m.faces); lab = np.load(D + "face_hold_label.npy")
med_area = float(np.median([np.pi / 4 * h["width_cm"] * h["height_cm"] for h in J["holds"]]))
IMG = {}


def photo(name):
    if name not in IMG: IMG[name] = cv2.imdecode(np.fromfile(os.path.join(root, name), np.uint8), cv2.IMREAD_COLOR)
    return IMG[name]


def project(X, im):                                      # 벽 좌표 cm → 사진 픽셀 (OPENCV 왜곡 포함), 카메라 앞인지
    cam = CJ["cameras"][im["camera"]]; fx, fy, cx, cy, k1, k2, p1, p2 = cam["params"]
    Xc = X @ np.array(im["R"]).T + np.array(im["t_cm"]); z = Xc[:, 2]; x, y = Xc[:, 0] / z, Xc[:, 1] / z; r2 = x * x + y * y; rad = 1 + k1 * r2 + k2 * r2 * r2
    return np.stack([fx * (x * rad + 2 * p1 * x * y + p2 * (r2 + 2 * x * x)) + cx, fy * (y * rad + p1 * (r2 + 2 * y * y) + 2 * p2 * x * y) + cy], 1), z > 1


holds, sheet = [], []
for h in sorted((h for h in J["holds"] if h["role"] == "target"), key=lambda h: -(np.array(h["center_cm"]) @ up)):
    k = int(h["hold_id"][1:]); n = np.array(h["wall_normal"], float); n /= np.linalg.norm(n)
    v = up - (up @ n) * n; v /= np.linalg.norm(v); u = np.cross(v, n); o = np.array(h["wall_point_cm"], float)      # 벽면 좌표축: u 오른쪽, v 벽면을 따라 위, n 벽 밖
    X = V[F[np.where(lab == k)[0]]].reshape(-1, 3); O2 = np.stack([(X - o) @ u, (X - o) @ v], 1)                  # 홀드 조각의 삼각형 꼭짓점, 벽면에 똑바로 내린 좌표
    mg = max(np.ptp(O2[:, 0]), np.ptp(O2[:, 1])) * 0.45 + 5; bx = np.array([[O2[:, 0].min() - mg, O2[:, 1].min() - mg], [O2[:, 0].max() + mg, O2[:, 1].min() - mg], [O2[:, 0].max() + mg, O2[:, 1].max() + mg], [O2[:, 0].min() - mg, O2[:, 1].max() + mg]])
    cen = np.array(h["center_cm"], float); best = None
    for im in CJ["images"]:                              # 가장 정면에서, 홀드와 둘레가 사진 안에 다 들어오는 사진
        C = np.array(im["center_cm"]); d = C - cen; dist = np.linalg.norm(d); cs = float(d @ n / dist)
        cam = CJ["cameras"][im["camera"]]; px, front = project(np.concatenate([X[:: max(1, len(X) // 300)], o + bx[:, :1] * u + bx[:, 1:] * v]), im)
        inside = front.all() and (px[:, 0] > 5).all() and (px[:, 0] < cam["width"] - 5).all() and (px[:, 1] > 5).all() and (px[:, 1] < cam["height"] - 5).all()
        if not inside or cs < 0.3: continue
        sc = cs ** 4 * min(1.0, 300 / dist)
        if best is None or sc > best[0]: best = (sc, im, cs, dist)
    assert best, h["hold_id"] + ": 쓸 수 있는 사진 없음"
    _, im, cs, dist = best; pic = photo(im["name"]); cam = CJ["cameras"][im["camera"]]; C = np.array(im["center_cm"])
    ray = X - C; Xp = C + ray * (((o - C) @ n) / (ray @ n))[:, None]; S2 = np.stack([(Xp - o) @ u, (Xp - o) @ v], 1)   # 그 사진에서 보이는 자리를 벽면에 내린 좌표 → 그림과 외곽선이 딱 맞음
    mg = max(np.ptp(S2[:, 0]), np.ptp(S2[:, 1])) * 0.35 + 5; x0, x1, y0, y1 = S2[:, 0].min() - mg, S2[:, 0].max() + mg, S2[:, 1].min() - mg, S2[:, 1].max() + mg
    s = 520 / max(x1 - x0, y1 - y0); Wp, Hp = int((x1 - x0) * s), int((y1 - y0) * s)
    gu, gv = np.meshgrid(x0 + (np.arange(Wp) + 0.5) / s, y1 - (np.arange(Hp) + 0.5) / s); G = o + gu.reshape(-1, 1) * u + gv.reshape(-1, 1) * v
    px, _ = project(G, im); sx, sy = pic.shape[1] / cam["width"], pic.shape[0] / cam["height"]
    crop = cv2.remap(pic, (px[:, 0] * sx).reshape(Hp, Wp).astype(np.float32), (px[:, 1] * sy).reshape(Hp, Wp).astype(np.float32), cv2.INTER_LINEAR)
    mask = np.zeros((Hp, Wp), np.uint8); cv2.fillPoly(mask, list(np.stack([(S2[:, 0] - x0) * s, (y1 - S2[:, 1]) * s], 1).reshape(-1, 3, 2).round().astype(np.int32)), 255)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8)); cnt = max(cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0], key=cv2.contourArea)
    Q = cv2.approxPolyDP(cnt, max(2.0, 0.6 * s), True).reshape(-1, 2).astype(float); P = np.stack([x0 + Q[:, 0] / s, y1 - Q[:, 1] / s], 1); E = edges(Q)   # 0.6cm 안에서 단순화한 외곽선
    area = abs(float(cv2.contourArea(P.astype(np.float32)))); sg = SUG.get(k); sug = {}
    for kind, sel in (sg["parts"] if sg else []):
        ks = sel["edges"] if "edges" in sel else [j for j, (i, psi, Ln) in enumerate(E) if (psi - sel["rng"][0]) % 360 <= (sel["rng"][1] - sel["rng"][0]) % 360]
        for j in ks: sug[j] = kind
    over = float(np.degrees(np.arcsin(np.clip(-(n @ up), -1, 1)))); hgt = float(cen @ up - off)
    lbl = h["hold_id"] + (f" ({h['source_id']})" if h.get("source_id") else "")
    tags = [t for t, c in (("시작", h["hold_id"] in prob["start_hold_ids"]), ("탑", h["hold_id"] in prob["top_hold_ids"])) if c]
    holds.append(dict(id=k, hold_id=h["hold_id"], label=lbl, type=(sg or {}).get("type", "jug"), type_suggested=bool(sg and "type" in sg), suggest=sug, suggest_why=sg["why"] if sg else "", suggest_conf=sg["conf"] if sg else "",
                      note=" · ".join(tags + [f"바닥에서 {hgt:.0f}cm", f"{h['width_cm']:.0f}×{h['height_cm']:.0f}cm", f"돌출 {h['protrusion_cm']:.0f}cm", f"벽 오버행 {over:.0f}°", "볼륨" if h["is_volume"] else "홀드"]),
                      rel_area=round(area / med_area, 2), area_cm2=round(area), img="data:image/jpeg;base64," + base64.b64encode(cv2.imencode(".jpg", crop, [cv2.IMWRITE_JPEG_QUALITY, 88])[1]).decode(),
                      W=Wp, H=Hp, scale=round(s, 4), crop=[round(x0, 2), round(y1, 2)], photo=im["name"], photo_angle=round(float(np.degrees(np.arccos(cs)))), overhang=round(over, 1), height_cm=round(hgt),
                      frame=dict(origin_cm=o.round(2).tolist(), u=u.round(4).tolist(), v=v.round(4).tolist(), n=n.round(4).tolist()),
                      edges=[dict(i=i, a=[round(Q[i][0], 1), round(Q[i][1], 1)], b=[round(Q[(i + 1) % len(Q)][0], 1), round(Q[(i + 1) % len(Q)][1], 1)], psi=round(psi, 1), L=round(Ln / s, 2)) for i, psi, Ln in E]))
    print(lbl, "사진", im["name"], "정면에서 %.0f°" % np.degrees(np.arccos(cs)), "거리 %.0fcm" % dist, "변", len(E), "넓이 %.0fcm2 (%.1f배)" % (area, area / med_area))
    if a.sheet:
        t = crop.copy(); cv2.polylines(t, [Q.astype(np.int32).reshape(-1, 1, 2)], True, (0, 255, 255), 2)
        for j, (i, psi, Ln) in enumerate(E):
            if j % 3 == 0: mid = ((Q[i] + Q[(i + 1) % len(Q)]) / 2).astype(int); cv2.putText(t, str(j), tuple(int(x) for x in mid), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 3, cv2.LINE_AA); cv2.putText(t, str(j), tuple(int(x) for x in mid), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1, cv2.LINE_AA)
        c = np.full((560, 540, 3), 255, np.uint8); c[30:30 + t.shape[0], 10:10 + t.shape[1]] = t[:530, :520]; cv2.putText(c, h["hold_id"] + " " + str(h.get("source_id")), (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2); sheet.append(c)

if a.sheet:
    while len(sheet) % 5: sheet.append(np.full_like(sheet[0], 255))
    cv2.imencode(".jpg", np.vstack([np.hstack(sheet[i:i + 5]) for i in range(0, len(sheet), 5)]), [cv2.IMWRITE_JPEG_QUALITY, 85])[1].tofile(a.sheet)

# ---- 화면: 예전 단계 계수 화면에 '종류·깊이 고르기'와 3D 좌표축 저장을 더한다 (예전 템플릿 파일은 그대로 둠)
tpl = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "outline_layers_template.html"), encoding="utf-8").read()
def rep(a_, b_):
    global tpl
    assert tpl.count(a_) == 1, (tpl.count(a_), a_[:60]); tpl = tpl.replace(a_, b_)
TYPES = list(COEF["quality"]); DEPTH = ["", "한 마디 미만", "한 마디", "두 마디", "손 전체"]
rep('const KEY = "outline_layers_" + DATA.problem + "_v1";', 'const KEY = "outline_layers_wall_" + DATA.problem_id + "_v1";\nconst TYPES = %s, DEPTH = %s;' % (json.dumps(TYPES), json.dumps(DEPTH, ensure_ascii=False)))
rep('S.ok ??= {};', 'S.ok ??= {}; S.type ??= {}; S.depth ??= {};\nconst TY = h => S.type[h.id] ?? h.type;')
rep('const C = S.coef, q = C.quality[h.type], b = C.beta[h.type], rl = R(h.id)', 'const C = S.coef, q = C.quality[TY(h)], b = C.beta[TY(h)], rl = R(h.id)')
rep('<h2>${h.id}번 · ${h.type}</h2>', '<h2>${h.label}</h2><label class="small">종류 <select data-type>${TYPES.map(t => `<option ${t === TY(h) ? "selected" : ""}>${t}</option>`).join("")}</select></label>'
    '<label class="small">걸리는 깊이 <select data-depth>${DEPTH.map(t => `<option value="${t}" ${t === (S.depth[h.id] || "") ? "selected" : ""}>${t || "안 정함"}</option>`).join("")}</select></label>')
rep('${h.note ? `<span class="small">노트 "${h.note}"</span>` : ""}', '<span class="small">${h.note} · 사진 ${h.photo.split("/").pop()} (정면에서 ${h.photo_angle}°)</span>')
rep('${h.id} ${h.type}</a>`).join("");', '${h.label.replace(/^H0*/, "H")} ${TY(h)}</a>`).join("");')
rep('document.addEventListener("input", e => {\n  const t = e.target;', 'document.addEventListener("change", e => { const t = e.target, sec = t.closest(".hold"); if (!sec) return; const id = +sec.dataset.h;\n'
    '  if (t.matches("[data-type]")) { S.type[id] = t.value; persist(); renderHold(id); nav(); } else if (t.matches("[data-depth]")) { S.depth[id] = t.value; persist(); } });\n'
    'document.addEventListener("input", e => {\n  const t = e.target;')
rep('return {id: h.id, hold_type: h.type, rel_area: h.rel_area,', 'return {id: h.id, hold_id: h.hold_id, label: h.label, hold_type: TY(h), hold_type_by_human: S.type[h.id] !== undefined, grip_depth: S.depth[h.id] || null, frame: h.frame, overhang_deg: h.overhang, height_cm: h.height_cm, photo: h.photo, rel_area: h.rel_area, area_cm2: h.area_cm2,')
rep('image: [h.edges[k].a, h.edges[k].b].map(p => [Math.round((p[0] / h.scale + h.crop[0]) * 10) / 10, Math.round((p[1] / h.scale + h.crop[1]) * 10) / 10])})),',
    'uv_cm: [h.edges[k].a, h.edges[k].b].map(p => [Math.round((h.crop[0] + p[0] / h.scale) * 10) / 10, Math.round((h.crop[1] - p[1] / h.scale) * 10) / 10])})),')
rep('const out = {problem: DATA.problem, image: DATA.image,', 'const out = {problem: DATA.problem, problem_id: DATA.problem_id, wall_id: DATA.wall_id, gravity_unit_in_wall_frame: DATA.gravity, image: DATA.image,')
rep('방향 = 손·발이 홀드에 거는 힘(화면 기준, D=아래).', '방향 = 손·발이 홀드에 거는 힘(그림 기준, D=아래). <b>그림은 실제 사진을 그 홀드가 붙은 벽면에 맞춰 편 것</b>이라, 아래(D)는 벽면을 따라 내려가는 중력 방향이에요. 홀드마다 <b>종류</b>와 <b>걸리는 깊이</b>를 고를 수 있어요(깊이는 저장만 하고 계산에는 아직 안 써요).')
data = dict(problem=prob["name"], problem_id=prob["problem_id"], wall_id=wall["wall_id"], gravity=wall["gravity_unit_in_wall_frame"], image="1102-01 벽 3D", source=D + f"sim_export/problems/{a.problem_id}.json", excluded=[],
            method="outline_layers_wall_v1", angle="홀드가 붙은 벽면 기준 0=D(벽면을 따라 아래) 90=L 180=U 270=R, 방향 = 손·발이 홀드에 거는 힘. 3D 방향 = -cos(각)·v - sin(각)·u (frame 의 u, v)", coef=COEF, holds=holds)
os.makedirs(os.path.dirname(os.path.abspath(a.out_html)), exist_ok=True)
open(a.out_html, "w", encoding="utf-8").write(tpl.replace("/*DATA*/null", json.dumps(data, ensure_ascii=False)))
print("wrote", a.out_html, len(holds), "holds", round(os.path.getsize(a.out_html) / 2**20, 1), "MB")
