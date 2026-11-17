"""추가분 1(모서리)의 자동 판정을 사람이 검수하는 퀴즈 화면을 만든다. 예전 '홀드 유형 검증 퀴즈'(out/expert_quiz)와 같은 형식: 한 번에 한 문제, 숫자 키로 답, 브라우저에 자동 저장, CSV 로 내보내기.
  문제 하나 = 모서리의 한 방향("이 모서리를 왼쪽으로 감아 당길 수 있나?") 또는 맞잡기("두 면을 양쪽에서 맞잡을 수 있나?").
  그림 세 장: ① 감는 면 쪽에서 본 3D ② 벽 정면에서 본 3D ③ 실제 사진. 노란 선 = 그 모서리, 화살표 = 당기는 방향.
  자동 판정은 답하기 전에는 안 보이고, 답한 뒤에 같이 보인다 (자동 판정에 끌려가지 않게).
  낼 문제: 볼록한 모서리의 방향 가운데 감는 면이 벽에서 45° 넘게 돌아선 것(그보다 덜 선 면은 '벽 쪽으로 누르기'라 묻지 않음) + 두 면이 90° 넘게 꺾인 모서리의 맞잡기.
읽는 것: final_wall4_addendum1_edges/edges_<문제>.json, final_wall4_addendum1_edges_review/<홀드>.npz (edges4.py 가 만듦), final_wall4 (읽기만), final/sim_export/cameras_wall_cm.json + 사진
쓰는 것: final_wall4_addendum1_edges_review/edges_quiz.html
사용: python scripts/mesh3d/edges_quiz_build.py
"""
import base64, json, os
import numpy as np, cv2

B = "out/mesh3d/bkred_1102/"; D = B + "final_wall4/"; ADD = B + "final_wall4_addendum1_edges/"; REV = B + "final_wall4_addendum1_edges_review/"; PID = "1102-01-P2"; SZ = 440
E = json.load(open(ADD + f"edges_{PID}.json", encoding="utf-8")); P = json.load(open(D + f"sim_export/problems/{PID}.json", encoding="utf-8")); byh = {h["hold_id"]: h for h in P["holds"]}; R = E["rules"]
up = np.array(P["wall"]["floor_plane"]["normal"], float); up /= np.linalg.norm(up); off = P["wall"]["floor_plane"]["offset_cm"]
CJ = json.load(open(B + "final/sim_export/cameras_wall_cm.json", encoding="utf-8")); ROOT = "out/mesh3d/" + CJ["image_root"]; PH = {}
FCOL = dict(front=(205, 201, 192), up=(45, 115, 235), left=(55, 170, 90), right=(245, 150, 35), down=(220, 55, 70), back=(120, 90, 150))
KO = dict(front="앞면", up="윗면", left="왼쪽 옆면", right="오른쪽 옆면", down="밑면", back="뒷면")
IMG = []


def put(img):      # RGB 그림 → IMG 목록 번호
    IMG.append([base64.b64encode(cv2.imencode(".webp", img[..., ::-1], [cv2.IMWRITE_WEBP_QUALITY, 80])[1]).decode(), img.shape[1], img.shape[0]]); return len(IMG) - 1


def render(V, F, col, d, uph):
    """정사영 그림. d = 카메라가 있는 쪽(단위 벡터). 돌려주는 것: 그림, 점을 그림 좌표로 옮기는 함수, 방향 벡터를 그림의 (x, y) 로 옮기는 함수, cm 당 픽셀"""
    d = d / np.linalg.norm(d); x = np.cross(uph, d); x /= np.linalg.norm(x); y = np.cross(d, x); c = V.mean(0); X = np.stack([(V - c) @ x, (V - c) @ y, (V - c) @ d], 1)
    lo, hi = X[:, :2].min(0) - 4, X[:, :2].max(0) + 4; s = SZ / max(hi - lo); Wp, Hp = int((hi[0] - lo[0]) * s), int((hi[1] - lo[1]) * s); img = np.full((Hp, Wp, 3), 246, np.uint8)
    px = np.stack([(X[:, 0] - lo[0]) * s, (hi[1] - X[:, 1]) * s], 1); tri = V[F]; n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]); n /= (np.linalg.norm(n, axis=1, keepdims=True) + 1e-12)
    L = d + 0.35 * y - 0.25 * x; L /= np.linalg.norm(L); sh = 0.5 + 0.5 * np.abs(n @ L)       # 받은 3D 는 삼각형 방향이 섞여 있어 앞뒤를 가리지 않고 밝기를 줌
    for f in np.argsort(X[F].mean(1)[:, 2]): cv2.fillConvexPoly(img, px[F[f]].round().astype(np.int32), tuple(int(v) for v in np.clip(col[f] * sh[f], 0, 255)))
    return img, (lambda Q: np.stack([((np.asarray(Q) - c) @ x - lo[0]) * s, (hi[1] - (np.asarray(Q) - c) @ y) * s], -1)), (lambda v: np.array([v @ x, -(v @ y)])), s


def cam_project(X, im):
    cam = CJ["cameras"][im["camera"]]; fx, fy, cx, cy, k1, k2, p1, p2 = cam["params"]
    Xc = X @ np.array(im["R"]).T + np.array(im["t_cm"]); z = Xc[:, 2]; x, y = Xc[:, 0] / z, Xc[:, 1] / z; r2 = x * x + y * y; rad = 1 + k1 * r2 + k2 * r2 * r2
    return np.stack([fx * (x * rad + 2 * p1 * x * y + p2 * (r2 + 2 * x * x)) + cx, fy * (y * rad + p1 * (r2 + 2 * y * y) + 2 * p2 * x * y) + cy], 1), z > 1


def photo(h, V):
    """홀드를 가장 정면에서 찍은 실제 사진을 그 홀드의 벽면에 맞춰 편 그림 + 3D 점을 그 그림 좌표로 옮기는 함수"""
    n = np.array(h["wall_normal"], float); n /= np.linalg.norm(n); o = np.array(h["wall_point_cm"], float); v = up - (up @ n) * n; v /= np.linalg.norm(v); u = np.cross(v, n)
    O2 = np.stack([(V - o) @ u, (V - o) @ v], 1); mg = max(np.ptp(O2[:, 0]), np.ptp(O2[:, 1])) * 0.4 + 5
    bx = np.array([[O2[:, 0].min() - mg, O2[:, 1].min() - mg], [O2[:, 0].max() + mg, O2[:, 1].min() - mg], [O2[:, 0].max() + mg, O2[:, 1].max() + mg], [O2[:, 0].min() - mg, O2[:, 1].max() + mg]]); cen = V.mean(0); best = None
    for im in CJ["images"]:
        C = np.array(im["center_cm"]); dd = C - cen; dist = np.linalg.norm(dd); cs = float(dd @ n / dist); cam = CJ["cameras"][im["camera"]]
        px, fr = cam_project(np.concatenate([V[:: max(1, len(V) // 300)], o + bx[:, :1] * u + bx[:, 1:] * v]), im)
        if not (fr.all() and (px[:, 0] > 5).all() and (px[:, 0] < cam["width"] - 5).all() and (px[:, 1] > 5).all() and (px[:, 1] < cam["height"] - 5).all()) or cs < 0.3: continue
        sc = cs ** 4 * min(1.0, 300 / dist)
        if best is None or sc > best[0]: best = (sc, im, cs)
    if best is None: return None
    _, im, cs = best; C = np.array(im["center_cm"]); cam = CJ["cameras"][im["camera"]]
    def onplane(Q): Q = np.atleast_2d(np.asarray(Q, float)); ray = Q - C; Xp = C + ray * (((o - C) @ n) / (ray @ n))[:, None]; return np.stack([(Xp - o) @ u, (Xp - o) @ v], 1)
    S2 = onplane(V); mg = max(np.ptp(S2[:, 0]), np.ptp(S2[:, 1])) * 0.22 + 4; x0, x1, y0, y1 = S2[:, 0].min() - mg, S2[:, 0].max() + mg, S2[:, 1].min() - mg, S2[:, 1].max() + mg
    s = SZ / max(x1 - x0, y1 - y0); Wp, Hp = int((x1 - x0) * s), int((y1 - y0) * s); gu, gv = np.meshgrid(x0 + (np.arange(Wp) + 0.5) / s, y1 - (np.arange(Hp) + 0.5) / s); G = o + gu.reshape(-1, 1) * u + gv.reshape(-1, 1) * v
    if im["name"] not in PH: PH[im["name"]] = cv2.imdecode(np.fromfile(ROOT + im["name"], np.uint8), cv2.IMREAD_COLOR)
    pic = PH[im["name"]]; px, _ = cam_project(G, im); sx, sy = pic.shape[1] / cam["width"], pic.shape[0] / cam["height"]
    crop = cv2.remap(pic, (px[:, 0] * sx).reshape(Hp, Wp).astype(np.float32), (px[:, 1] * sy).reshape(Hp, Wp).astype(np.float32), cv2.INTER_LINEAR)[..., ::-1]
    return put(np.ascontiguousarray(crop)), (lambda Q: np.stack([(onplane(Q)[:, 0] - x0) * s, (y1 - onplane(Q)[:, 1]) * s], 1)), im["name"].split("/")[-1], round(float(np.degrees(np.arccos(cs))))


def overlay(to2d, vec2, s, path, mid, dr):
    """그림 위에 얹을 것: 모서리 선(점들), 화살표 시작·끝. 방향이 화면 안팎을 향하면(그림에서 짧게 보이면) 화살표 대신 점으로 표시"""
    pts = np.round(to2d(path), 1).tolist(); o = {"p": pts}
    if dr is not None:
        v = vec2(np.asarray(dr, float)); m = to2d(np.array([mid]))[0]; o["a"] = np.round(m, 1).tolist()
        if np.linalg.norm(v) < 0.3: o["dot"] = 1
        else: w = v * s * 11; w = w * max(1.0, 60 / np.linalg.norm(w)); o["b"] = np.round(m + w, 1).tolist()      # 화살표는 그림에서 적어도 60px
    return o


Q = []; order = sorted(E["holds"], key=lambda k: -(np.array(byh[k]["center_cm"]) @ up))
for hid in order:
    r = E["holds"][hid]; h = byh[hid]; Z = np.load(REV + hid + ".npz"); V, F, lab = Z["V"].astype(float), Z["F"], Z["lab"]; wn = np.array(h["wall_normal"], float); wn /= np.linalg.norm(wn)
    base = np.array([FCOL[f["facing"]] for f in r["faces"]] + [(232, 232, 232)], float); col = base[lab]
    fimg, f2d, fvec, fs = render(V, F, col, wn, up); fi = put(fimg); ph = photo(h, V); side = {}
    name = (r["source_id"] or hid) + (" (%s)" % hid if r["source_id"] else ""); hgt = round(float(np.array(h["center_cm"]) @ up - off))
    def side_view(k):
        if k not in side:
            nh = np.array(r["faces"][k]["normal"], float); back = nh @ wn < -0.2; d = (nh + 0.25 * (nh - (nh @ wn) * wn)) if back else (wn + 1.3 * nh)      # 뒷면은 벽 쪽에서 들여다본 모습 (벽은 안 그림)
            c2 = base.copy(); gray = c2.mean(1, keepdims=True); c2 = 0.45 * c2 + 0.55 * (gray * 0 + 215); c2[k] = base[k]; uph = up if abs(d @ up) / np.linalg.norm(d) < 0.9 else wn
            im_, t2, v2, s2 = render(V, F, c2[lab], d, uph); side[k] = (put(im_), t2, v2, s2, bool(back))
        return side[k]
    for e in r["edges"]:
        path = np.array(e["path_cm"], float); mid = path[len(path) // 2]; eid = e["edge_id"].split("-")[-1]
        common = dict(hold=hid, name=name, surface=r["surface"], edge=e["edge_id"], eid=eid, len=round(e["length_cm"]), height=e["height_cm"], fold=round(e["angle_deg"]), round=e["round_cm"], hold_h=hgt, prot=h["protrusion_cm"],
                      base="입구 %d개" % r["n_base_grips"] if r["n_base_grips"] else ("턱 없음" if r["no_grip"] else "입구 없음"))
        for pi, p in enumerate(e["pulls"]):
            if p["hook_wall_angle_deg"] < 45: continue
            si, t2, v2, s2, back = side_view(p["hook_face"]); dr = np.array(p["dir"], float)
            Q.append(dict(common, kind="pull", pull_i=pi, dir=p["dir_ko"], hook=KO[r["faces"][p["hook_face"]]["facing"]], hook_col="#%02x%02x%02x" % FCOL[r["faces"][p["hook_face"]]["facing"]], wall=round(p["hook_wall_angle_deg"]), depth=p["hook_depth_cm"],
                          need=p["need_friction_along_wall"], hkind=p["hook_kind"], auto=bool(p["pull_capable"]), why=p["why_not"], back=back,
                          v=[[si, overlay(t2, v2, s2, path, mid, dr)], [fi, overlay(f2d, fvec, fs, path, mid, dr)], [ph[0], overlay(ph[1], None, 1, path, mid, None)] if ph else None],
                          photo=[ph[2], ph[3]] if ph else None))
            if ph:      # 사진 위 화살표: 모서리 가운데와, 거기서 당기는 방향으로 11cm 간 점을 각각 사진으로 옮김
                a_, b_ = ph[1](np.array([mid]))[0], ph[1](np.array([mid + dr * 11]))[0]; ov = Q[-1]["v"][2][1]; ov["a"] = np.round(a_, 1).tolist()
                if np.linalg.norm(b_ - a_) < 12: ov["dot"] = 1
                else: w = b_ - a_; ov["b"] = np.round(a_ + w * max(1.0, 60 / np.linalg.norm(w)), 1).tolist()
        if e["convex"] and e["angle_deg"] >= 90:
            k = e["faces"][1]; si, t2, v2, s2, back = side_view(k)
            Q.append(dict(common, kind="pinch", faces=[KO[r["faces"][x]["facing"]] for x in e["faces"]], depths=e["face_depth_cm"], need=e["pinch_need_friction"], auto=bool(e["pinch_capable"]), why=e["pinch_why_not"], back=back,
                          v=[[si, overlay(t2, v2, s2, path, mid, None)], [fi, overlay(f2d, fvec, fs, path, mid, None)], [ph[0], overlay(ph[1], None, 1, path, mid, None)] if ph else None], photo=[ph[2], ph[3]] if ph else None))
for n, q in enumerate(Q, 1): q["n"] = n

HTML = r"""<!doctype html>
<html lang="ko">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>모서리 검수 퀴즈</title>
<style>
:root { --bg: #f3f2ef; --panel: #fbfbf9; --ink: #1d2422; --muted: #5f6964; --line: #d9dad4; --accent: #1f6b52; --accent-ink: #fff; --accent-soft: #dcebe4; --mark: #e0482f;
  --sans: "Malgun Gothic", "Apple SD Gothic Neo", system-ui, sans-serif; --mono: Consolas, ui-monospace, monospace; }
@media (prefers-color-scheme: dark) { :root { --bg: #151918; --panel: #1d2220; --ink: #e8ece9; --muted: #9aa49f; --line: #333b38; --accent: #5fbf98; --accent-ink: #0e1513; --accent-soft: #23362f; --mark: #ff7a5c; color-scheme: dark; } }
body { margin: 0; background: var(--bg); color: var(--ink); font: 15px/1.6 var(--sans); padding: 20px 16px 40px; }
.wrap { max-width: 1080px; margin: 0 auto; display: grid; gap: 16px; }
header { display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: 8px 16px; }
h1 { font-size: 20px; font-weight: 600; margin: 0; }
.who { display: flex; gap: 8px; align-items: center; font-size: 14px; }
.who input { font: inherit; padding: 4px 8px; border: 1px solid var(--line); border-radius: 6px; background: var(--panel); color: var(--ink); width: 140px; }
.count { font: 500 14px var(--mono); color: var(--muted); }
.bar { height: 4px; background: var(--line); border-radius: 2px; overflow: hidden; } .bar i { display: block; height: 100%; width: 0; background: var(--accent); }
details { background: var(--panel); border: 1px solid var(--line); border-radius: 10px; padding: 8px 14px; font-size: 14px; }
details summary { cursor: pointer; font-weight: 600; } details p { margin: 6px 0; }
details table { border-collapse: collapse; width: 100%; margin: 8px 0; } details td, details th { border-top: 1px solid var(--line); padding: 4px 6px; text-align: left; vertical-align: top; }
.work { display: grid; grid-template-columns: minmax(0, 1.25fr) minmax(0, 1fr); gap: 20px; align-items: start; }
@media (max-width: 760px) { .work { grid-template-columns: minmax(0, 1fr); } }
.pics { display: grid; gap: 8px; } .two { display: grid; grid-template-columns: 1fr 1fr; gap: 8px; align-items: start; }
.pic { width: 100%; height: auto; display: block; border-radius: 10px; background: #f6f6f6; border: 1px solid var(--line); }
.cap { font-size: 12px; color: var(--muted); } #v0 { max-height: 400px; } #v1, #v2 { max-height: 300px; }
.qbox { background: var(--panel); border: 1px solid var(--line); border-radius: 10px; padding: 12px 14px; display: grid; gap: 6px; }
.qbox .h { font: 500 13px var(--mono); color: var(--muted); } .qbox .q { font-size: 18px; font-weight: 600; line-height: 1.4; } .qbox .q b { color: var(--mark); }
.facts { display: flex; flex-wrap: wrap; gap: 6px; font-size: 13px; } .facts span { border: 1px solid var(--line); border-radius: 999px; padding: 1px 9px; background: var(--bg); }
.sw { display: inline-block; width: 10px; height: 10px; border-radius: 2px; border: 1px solid #0004; vertical-align: -1px; margin-right: 4px; }
.pad { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 8px; margin-top: 10px; }
.opt { display: grid; grid-template-columns: auto 1fr; gap: 2px 10px; text-align: left; padding: 9px 12px; border-radius: 10px; border: 1px solid var(--line); background: var(--panel); color: var(--ink); font: inherit; cursor: pointer; }
.opt:hover { border-color: var(--accent); } .opt.on { background: var(--accent-soft); border-color: var(--accent); }
.opt kbd { grid-row: span 2; align-self: center; font: 500 12px var(--mono); color: var(--muted); border: 1px solid var(--line); border-radius: 5px; padding: 1px 6px; }
.opt .t { font-weight: 600; } .opt .d { font-size: 12.5px; color: var(--muted); line-height: 1.4; }
.auto { font-size: 13.5px; border-radius: 8px; padding: 7px 10px; border: 1px dashed var(--line); color: var(--muted); margin-top: 10px; } .auto b { color: var(--ink); } .auto.diff { border-color: var(--mark); } .auto.diff b.v { color: var(--mark); }
.nav { display: flex; gap: 8px; flex-wrap: wrap; margin-top: 12px; align-items: center; }
button.b { font: inherit; font-size: 14px; padding: 6px 12px; border-radius: 8px; border: 1px solid var(--line); background: transparent; color: var(--ink); cursor: pointer; }
button.main { font: inherit; font-weight: 600; padding: 9px 16px; border-radius: 8px; border: 0; background: var(--accent); color: var(--accent-ink); cursor: pointer; }
.result { border-top: 1px solid var(--line); padding-top: 14px; display: grid; gap: 10px; }
.tally { display: flex; flex-wrap: wrap; gap: 6px; font: 13px var(--mono); } .tally span { border: 1px solid var(--line); border-radius: 999px; padding: 2px 10px; background: var(--panel); }
.msg { font-size: 13px; color: var(--muted); margin: 0; }
textarea { width: 100%; box-sizing: border-box; min-height: 80px; font: 12px/1.5 var(--mono); background: var(--panel); color: var(--ink); border: 1px solid var(--line); border-radius: 8px; padding: 8px; display: none; }
textarea.memo { display: block; min-height: 44px; font: 13px/1.5 var(--sans); margin-top: 8px; }
</style>
</head>
<body>
<div class="wrap">
  <header>
    <h1>모서리 검수 퀴즈 (<span id="tot"></span>문제)</h1>
    <div class="who"><label for="who">답한 사람</label><input id="who" placeholder="이름"><span class="count" id="count"></span></div>
  </header>
  <div class="bar"><i id="bar"></i></div>

  <details open>
    <summary>판단 기준 (먼저 한 번 읽어 주세요)</summary>
    <p>01 벽 빨강 문제 홀드에서 자동으로 뽑은 <b>모서리</b>가 실제로 잡히는지 확인하는 퀴즈입니다. <b>노란 선</b>이 그 모서리, <b>화살표</b>가 당기는 방향입니다. 화살표 대신 <b>동그라미</b>가 있으면 방향이 화면 안쪽·바깥쪽이라 그 그림에서는 안 보이는 것입니다.</p>
    <table>
      <tr><th>문제 종류</th><th>뜻</th></tr>
      <tr><td>감아 당기기</td><td>손가락이 모서리를 넘어가 <b>건너편 면(색이 진한 면)</b>을 누르면서 화살표 방향으로 당기는 것. 한 모서리에 방향이 둘이라 문제도 따로 나옵니다 (한쪽만 될 수 있음)</td></tr>
      <tr><td>맞잡기</td><td>모서리의 두 면을 엄지와 손가락으로 양쪽에서 맞누르는 것 (핀치)</td></tr>
    </table>
    <table>
      <tr><th>그림</th><th>내용</th></tr>
      <tr><td>큰 그림</td><td>감는 면이 잘 보이는 쪽에서 본 3D. 감는 면만 제 색이고 나머지는 흐리게 칠했습니다. "벽 쪽에서 본 모습"이라고 적힌 것은 홀드 뒤(벽 쪽)에서 들여다본 것입니다</td></tr>
      <tr><td>왼쪽 아래</td><td>벽 정면에서 본 3D. 색 = 면이 보는 쪽 (회색 앞면 · 파랑 윗면 · 초록 왼쪽 · 주황 오른쪽 · 빨강 밑면 · 보라 뒷면)</td></tr>
      <tr><td>오른쪽 아래</td><td>실제 사진 (그 홀드의 벽면에 맞춰 편 것). 3D 는 정리한 모양이라 사진과 몇 cm 어긋날 수 있습니다. <b>실제로 잡히는지는 사진을 기준으로</b> 판단해 주세요</td></tr>
    </table>
    <p class="msg">숫자 키 1–4 로 고르면 다음 문제로 넘어갑니다. ←/→ 로 이전·다음. <b>자동 판정은 답을 고른 뒤에 보입니다.</b> 답은 이 브라우저에 자동 저장되니 창을 닫았다 열어도 이어서 할 수 있습니다.</p>
  </details>

  <section class="work">
    <div class="pics">
      <svg class="pic" id="v0"></svg><div class="cap" id="c0"></div>
      <div class="two">
        <div><svg class="pic" id="v1"></svg><div class="cap">벽 정면에서 본 3D</div></div>
        <div><svg class="pic" id="v2"></svg><div class="cap" id="c2"></div></div>
      </div>
    </div>
    <div>
      <div class="qbox">
        <div class="h" id="qh"></div>
        <div class="q" id="qq"></div>
        <div class="facts" id="qf"></div>
      </div>
      <div class="pad" id="pad"></div>
      <div class="auto" id="auto"></div>
      <textarea class="memo" id="memo" placeholder="메모 (선택): 왜 그렇게 봤는지, 모양이 실제와 다른 점 등"></textarea>
      <div class="nav"><button class="b" id="prev">← 이전</button><button class="b" id="next">다음 →</button><button class="b" id="todo">안 푼 문제로</button><button class="b" id="diffb">자동 판정과 다른 문제로</button></div>
    </div>
  </section>

  <section class="result">
    <div class="tally" id="tally"></div>
    <div class="nav"><button class="main" id="export">CSV 파일로 내보내기</button><button class="b" id="copy">CSV 복사</button></div>
    <p class="msg" id="exmsg">중간에 내보내도 됩니다. 다 고른 뒤 내보낸 CSV 파일을 주면 추가분에 반영합니다.</p>
    <textarea id="csvbox" readonly aria-label="CSV 내용"></textarea>
  </section>
</div>
<script>
const Q = /*Q*/[];
const IMG = /*IMG*/[];
const META = /*META*/{};
const OPTS = { pull: [["y", "당길 수 있음", "손가락이 걸리고 그 방향으로 버틴다"], ["n", "못 당김", "면이 완만하거나 얕아서 미끄러진다"], ["u", "모르겠음", "그림으로 판단 불가"], ["x", "모서리가 아님", "잘못 뽑힌 선 (실제로는 모서리가 없다)"]],
               pinch: [["y", "맞잡을 수 있음", "양쪽에서 눌러 쥘 수 있다"], ["n", "못 맞잡음", "너무 완만하거나 두꺼워서 빠진다"], ["u", "모르겠음", "그림으로 판단 불가"], ["x", "모서리가 아님", "잘못 뽑힌 선"]] };
const NAMES = { y: "yes", n: "no", u: "unknown", x: "not_edge" }, KO = { y: "가능", n: "불가", u: "모르겠음", x: "모서리 아님" };
const STORE = "edges_quiz_" + META.problem_id + "_" + META.made_at;
let A = {}, T = {}, W = {}, M = {}, i = 0, who = "", shownAt = Date.now();
try { const s = JSON.parse(localStorage.getItem(STORE) || "null"); if (s) { A = s.A || {}; T = s.T || {}; W = s.W || {}; M = s.M || {}; i = Math.min(s.i || 0, Q.length - 1); who = s.who || ""; } } catch (e) {}
const $ = id => document.getElementById(id);
$("who").value = who; $("tot").textContent = Q.length;
function save() { try { localStorage.setItem(STORE, JSON.stringify({ A, T, W, M, i, who })); } catch (e) {} }
function pic(el, v) {
  if (!v) { el.setAttribute("viewBox", "0 0 300 200"); el.innerHTML = '<text x="150" y="100" text-anchor="middle" font-size="14" fill="#888">이 홀드가 다 들어온 사진이 없음</text>'; return; }
  const [ii, o] = v, [b64, w, h] = IMG[ii]; el.setAttribute("viewBox", "0 0 " + w + " " + h); const pts = o.p.map(p => p.join(",")).join(" ");
  let s = '<image href="data:image/webp;base64,' + b64 + '" x="0" y="0" width="' + w + '" height="' + h + '"/>';
  s += '<polyline points="' + pts + '" fill="none" stroke="#000" stroke-width="7" stroke-linecap="round" stroke-linejoin="round" opacity=".75"/><polyline points="' + pts + '" fill="none" stroke="#ffd60a" stroke-width="3.6" stroke-linecap="round" stroke-linejoin="round"/>';
  if (o.a && o.b) { const [ax, ay] = o.a, [bx, by] = o.b, L = Math.hypot(bx - ax, by - ay), ux = (bx - ax) / L, uy = (by - ay) / L, hx = bx - ux * 13, hy = by - uy * 13;
    const head = [bx, by, hx - uy * 7, hy + ux * 7, hx + uy * 7, hy - ux * 7].map(n => n.toFixed(1)).join(" ");
    for (const [c, sw, ex] of [["#fff", 7.5, 1.5], ["#e0482f", 4, 0]]) s += '<line x1="' + ax + '" y1="' + ay + '" x2="' + hx + '" y2="' + hy + '" stroke="' + c + '" stroke-width="' + sw + '" stroke-linecap="round"/><polygon points="' + head + '" fill="' + c + '" stroke="' + c + '" stroke-width="' + ex * 2 + '" stroke-linejoin="round"/>'; }
  else if (o.a && o.dot) s += '<circle cx="' + o.a[0] + '" cy="' + o.a[1] + '" r="9" fill="#e0482f" stroke="#fff" stroke-width="3"/><circle cx="' + o.a[0] + '" cy="' + o.a[1] + '" r="2.5" fill="#fff"/>';
  el.innerHTML = s;
}
function render() {
  const q = Q[i], n = q.n, a = A[n];
  pic($("v0"), q.v[0]); pic($("v1"), q.v[1]); pic($("v2"), q.v[2]);
  $("c0").textContent = (q.kind === "pull" ? "감는 면(" + q.hook + ")이 보이는 쪽에서 본 3D" : "한쪽 면이 보이는 쪽에서 본 3D") + (q.back ? " — 벽 쪽에서 본 모습" : "") + " · 진한 색 = " + (q.kind === "pull" ? "감는 면" : "맞잡는 면 하나");
  $("c2").textContent = q.photo ? "실제 사진 (" + q.photo[0] + ", 정면에서 " + q.photo[1] + "°)" : "실제 사진 없음";
  $("qh").textContent = "#" + n + " / " + Q.length + " · " + q.name + " · " + (q.surface === "volume" ? "볼륨" : "홀드") + " · 모서리 " + q.eid;
  $("qq").innerHTML = q.kind === "pull" ? "노란 모서리를 넘어 <span class='sw' style='background:" + q.hook_col + "'></span>" + q.hook + "을 감아 <b>" + q.dir.replace(" 당김", "") + "</b> 당길 수 있나요?" : "노란 모서리의 두 면(" + q.faces.join(" · ") + ")을 양쪽에서 <b>맞잡을</b> 수 있나요?";
  const f = ["모서리 길이 " + q.len + "cm", "벽에서 " + q.height + "cm 떠 있음", "두 면이 " + q.fold + "° 꺾임", "둥글기 " + q.round + "cm"];
  if (q.kind === "pull") f.push("감는 면이 벽에서 " + q.wall + "° 섬", "손가락이 들어갈 깊이 " + q.depth + "cm"); else f.push("두 면의 깊이 " + q.depths.join(" / ") + "cm");
  f.push("홀드 돌출 " + q.prot + "cm", "바닥에서 " + q.hold_h + "cm", "전달분: " + q.base);
  $("qf").innerHTML = f.map(x => "<span>" + x + "</span>").join("");
  $("pad").innerHTML = OPTS[q.kind].map(([k, t, d], j) => '<button class="opt' + (a === k ? " on" : "") + '" data-k="' + k + '"><kbd>' + (j + 1) + '</kbd><span class="t">' + t + '</span><span class="d">' + d + '</span></button>').join("");
  $("pad").querySelectorAll(".opt").forEach(b => b.addEventListener("click", () => pick(b.dataset.k)));
  const au = $("auto");
  if (!a) { au.className = "auto"; au.innerHTML = "자동 판정은 답을 고른 뒤에 보입니다."; }
  else { const same = (a === "y") === q.auto && (a === "y" || a === "n"); au.className = "auto" + (same ? "" : " diff");
    au.innerHTML = "고른 답: <b>" + KO[a] + "</b> · 자동 판정: <b class='v'>" + (q.auto ? "가능" : "불가") + "</b>" + (q.why.length ? " (" + q.why.join("; ") + ")" : "") + " · " + (a === "u" || a === "x" ? "비교 안 함" : same ? "같음" : "<b class='v'>다름</b>") +
      "<br>" + (q.kind === "pull" ? "벽과 나란히 당길 때 필요한 마찰 " + q.need + " (손 마찰 " + META.mu + ")" + (q.hkind === "incut" ? " · 면이 벽 쪽으로 꺾여 들어가 걸림" : "") : "맞잡을 때 필요한 마찰 " + q.need + " (손 마찰 " + META.mu + ")"); }
  $("memo").value = M[n] || "";
  const done = Object.keys(A).length; $("count").textContent = done + " / " + Q.length; $("bar").style.width = (100 * done / Q.length) + "%";
  const t = {}; Object.values(A).forEach(k => t[k] = (t[k] || 0) + 1); let same = 0, diff = 0;
  Q.forEach(x => { const k = A[x.n]; if (k === "y" || k === "n") ((k === "y") === x.auto ? same++ : diff++); });
  $("tally").innerHTML = Object.keys(KO).map(k => "<span>" + KO[k] + " " + (t[k] || 0) + "</span>").join("") + "<span>자동 판정과 같음 " + same + "</span><span>다름 " + diff + "</span>";
  shownAt = Date.now();
}
function pick(k) {
  const n = Q[i].n; T[n] = Math.round(((T[n] || 0) + (Date.now() - shownAt) / 1000) * 10) / 10; const first = !A[n]; A[n] = k; W[n] = new Date().toISOString();
  if (first && ((k === "y") === Q[i].auto) && (k === "y" || k === "n")) i = Math.min(i + 1, Q.length - 1);      // 자동 판정과 같으면 바로 다음 문제로, 다르면 그 자리에서 자동 판정을 보여 줌
  save(); render();
}
$("prev").addEventListener("click", () => { i = Math.max(0, i - 1); save(); render(); });
$("next").addEventListener("click", () => { i = Math.min(Q.length - 1, i + 1); save(); render(); });
$("todo").addEventListener("click", () => { const j = Q.findIndex(x => !A[x.n]); if (j >= 0) { i = j; save(); render(); } });
$("diffb").addEventListener("click", () => { const is = x => (A[x.n] === "y" || A[x.n] === "n") && (A[x.n] === "y") !== x.auto; let j = Q.findIndex((x, k) => k > i && is(x)); if (j < 0) j = Q.findIndex(is); if (j >= 0) { i = j; save(); render(); } });
$("who").addEventListener("input", e => { who = e.target.value.trim(); save(); });
$("memo").addEventListener("input", e => { const n = Q[i].n; if (e.target.value) M[n] = e.target.value; else delete M[n]; save(); });
document.addEventListener("keydown", e => {
  if (e.target.tagName === "INPUT" || e.target.tagName === "TEXTAREA") return;
  const d = parseInt(e.key, 10); if (d >= 1 && d <= 4) { pick(OPTS[Q[i].kind][d - 1][0]); e.preventDefault(); }
  if (e.key === "ArrowLeft") $("prev").click(); if (e.key === "ArrowRight") $("next").click();
});
function csv() {
  const head = ["item_no", "hold_id", "name", "surface", "edge_id", "kind", "pull_index", "direction", "hook_face", "hook_wall_angle_deg", "fold_angle_deg", "height_cm", "depth_cm", "length_cm", "auto", "answer", "answer_ko", "same_as_auto", "memo", "seconds", "answered_at", "annotator", "addendum_made_at"];
  const rows = Q.map(q => { const n = q.n, a = A[n]; return [n, q.hold, q.name, q.surface, q.edge, q.kind, q.kind === "pull" ? q.pull_i : "", q.kind === "pull" ? q.dir : "맞잡기", q.kind === "pull" ? q.hook : q.faces.join("+"), q.kind === "pull" ? q.wall : "", q.fold, q.height, q.kind === "pull" ? q.depth : Math.min(...q.depths), q.len,
    q.auto ? "yes" : "no", a ? NAMES[a] : "", a ? KO[a] : "", (a === "y" || a === "n") ? ((a === "y") === q.auto ? 1 : 0) : "", M[n] || "", T[n] ?? "", W[n] || "", who, META.made_at]; });
  return "﻿" + [head].concat(rows).map(r => r.map(v => /[",\n]/.test(String(v)) ? '"' + String(v).replace(/"/g, '""') + '"' : v).join(",")).join("\r\n");
}
$("export").addEventListener("click", () => {
  const blob = new Blob([csv()], { type: "text/csv;charset=utf-8" }); const a = document.createElement("a");
  a.href = URL.createObjectURL(blob); a.download = "edges_quiz_answers_" + (who || "noname") + "_" + new Date().toISOString().slice(0, 10) + ".csv";
  document.body.appendChild(a); a.click(); a.remove(); $("exmsg").textContent = "내보냈습니다. 다운로드 폴더의 " + a.download + " 파일을 주세요.";
});
$("copy").addEventListener("click", () => {
  const ta = $("csvbox"); ta.value = csv(); ta.style.display = "block";
  const done = () => { $("exmsg").textContent = "CSV 를 복사했습니다. 메모장 등에 붙여 .csv 로 저장해도 됩니다."; };
  if (navigator.clipboard && navigator.clipboard.writeText) navigator.clipboard.writeText(ta.value).then(done, () => { ta.focus(); ta.select(); $("exmsg").textContent = "아래 내용이 선택됐습니다. Ctrl+C 로 복사하세요."; });
  else { ta.focus(); ta.select(); }
});
render();
</script>
</body>
</html>
"""
meta = dict(problem_id=PID, made_at=E["made_at"], mu=R["hand_friction"], pull_wall_angle=R["pull_min_hook_wall_angle_deg"], pinch_fold_angle=R["pinch_min_fold_angle_deg"])
html = HTML.replace("/*Q*/[]", json.dumps(Q, ensure_ascii=False)).replace("/*IMG*/[]", json.dumps(IMG)).replace("/*META*/{}", json.dumps(meta, ensure_ascii=False))
open(REV + "edges_quiz.html", "w", encoding="utf-8").write(html)
npull = sum(q["kind"] == "pull" for q in Q)
print("퀴즈 %d문제 (감아 당기기 %d, 맞잡기 %d) · 자동 판정 가능 %d / 불가 %d · 그림 %d장 · %.1f MB → %s" % (len(Q), npull, len(Q) - npull, sum(q["auto"] for q in Q), sum(not q["auto"] for q in Q), len(IMG), len(html) / 2**20, REV + "edges_quiz.html"))
