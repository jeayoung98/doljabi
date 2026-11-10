"""문제 하나의 힘 방향 판단 -> 8방향 pull/push 계산 + 검수 HTML.
  python force_review.py <프로젝트 루트> <판단 설정 .py> <출력 json> <출력 html>
각도: 화면 기준 0 = D(아래), 90 = L, 180 = U, 270 = R.  ψ = 면이 바라보는 쪽,  φ = ψ + 180 = 그 면이 받는 힘 방향."""
import base64, json, math, runpy, sys
import cv2, numpy as np

root, cfg_path, out_json, out_html = sys.argv[1:5]
CFG = runpy.run_path(cfg_path)
FACE = {  # 유형별 면 등급 (hook = pull, press = push, beta = 버티는 폭, hbeta = pull 만 다른 폭)
    "jug_lip":       dict(ko="jug 입술", hook=3.0, press=2.0, beta=60),
    "crimp_lip":     dict(ko="crimp 엣지", hook=1.5, press=0.8, beta=40),
    "crimp_lip2":    dict(ko="crimp 보조 엣지", hook=1.0, press=0.6, beta=40),
    "sloper_face":   dict(ko="sloper 면", hook=0.8, press=2.0, beta=35),
    "chip_top":      dict(ko="chip 위 면", hook=0.4, press=1.5, beta=45, hbeta=30),
    "pocket_hole":   dict(ko="pocket 구멍 아래 벽", hook=1.5, press=0.5, beta=60),
    "volume_face":   dict(ko="volume 큰 면", hook=0.3, press=2.5, beta=50),
    "volume_under":  dict(ko="volume 아래 면", hook=0.3, press=1.0, beta=50),
    "volume_ridge":  dict(ko="volume 능선", hook=1.0, press=1.5, beta=40),
}
BODY = {"jug": (0.6, 0.8), "crimp": (0.3, 0.4), "sloper": (0.5, 1.0), "chip": (0.0, 0.5), "pocket": (0.6, 0.4), "volume": (0.3, 1.0), "pinch": (0.5, 0.8)}
B = ["D", "DL", "L", "UL", "U", "UR", "R", "DR"]; th = np.arange(360)
wrap = lambda d: (d + 180) % 360 - 180

def edges(P):                                   # 외곽 변마다 (시작점 번호, 바깥 법선 ψ, 길이)
    cen = P.mean(0); out = []
    for i in range(len(P)):
        a, b = P[i], P[(i + 1) % len(P)]; d = b - a; Ln = np.linalg.norm(d)
        if Ln < 1e-6: continue
        n = np.array([d[1], -d[0]]) / Ln
        if np.dot((a + b) / 2 - cen, n) < 0: n = -n
        out.append((i, math.degrees(math.atan2(-n[0], n[1])) % 360, Ln))
    return out
def lobe(phi, g, beta): dd = wrap(th - phi); return g * np.clip(np.cos(np.pi / 2 * dd / beta), 0, None) * (abs(dd) < beta)
b8 = lambda p: [round(float(np.mean(p[[(k * 45 + j) % 360 for j in range(-22, 23)]])), 2) for k in range(8)]

c = json.load(open(root + "/" + CFG["SOURCE"], encoding="utf-8"))
img = cv2.imdecode(np.fromfile(root + "/" + CFG["IMAGE"], np.uint8), cv2.IMREAD_COLOR)
assert img.shape[:2] == (c["images"][0]["height"], c["images"][0]["width"]), img.shape
holds = []
for a in c["annotations"]:
    hid, t = a["id"], a["attributes"]["hold_type"]
    if hid in CFG.get("EXCLUDE", {}): print(hid, "제외:", CFG["EXCLUDE"][hid]); continue
    P = np.array(a["segmentation"][0]).reshape(-1, 2); E = edges(P)
    x, y, w, h = a["bbox"]; m = max(w, h) * 0.35 + 15
    x0, y0, x1, y1 = int(max(0, x - m)), int(max(0, y - m)), int(min(img.shape[1], x + w + m)), int(min(img.shape[0], y + h + m))
    s = 520 / max(x1 - x0, y1 - y0); cr = cv2.resize(img[y0:y1, x0:x1], None, fx=s, fy=s, interpolation=cv2.INTER_CUBIC if s > 1 else cv2.INTER_AREA)
    T = lambda p: [round((p[0] - x0) * s, 1), round((p[1] - y0) * s, 1)]
    pull, push = np.zeros(360), np.zeros(360); used = set(); faces = []
    for f in CFG["J"][hid]["faces"]:
        g = FACE[f["kind"]]; segs = []
        if "rng" in f:
            sel = [i for i, ps, _ in E if wrap(ps - f["rng"][0]) >= 0 and wrap(ps - f["rng"][1]) <= 0]
            assert sel, (hid, f["kind"], f["rng"])
            wv = np.array([[math.cos(math.radians(ps)) * L, math.sin(math.radians(ps)) * L] for i, ps, L in E if i in sel]).sum(0)
            psi = math.degrees(math.atan2(wv[1], wv[0])) % 360; used |= set(sel)
            segs = [[T(P[i]), T(P[(i + 1) % len(P)])] for i in sel]
            mid = np.mean([(P[i] + P[(i + 1) % len(P)]) / 2 for i in sel], 0)
        else: psi, mid = f["psi"], np.array(f.get("anchor", P.mean(0)))
        phi = (psi + 180) % 360
        pull = np.maximum(pull, lobe(phi, g["hook"], g.get("hbeta", g["beta"]))); push = np.maximum(push, lobe(phi, g["press"], g["beta"]))
        faces.append(dict(kind=f["kind"], kind_ko=g["ko"], psi=round(psi), phi=round(phi), hook=g["hook"], press=g["press"], beta=g["beta"],
                          segs=segs, mid=T(mid), manual="rng" not in f, obs=f["obs"], reason=f["reason"], alt=f.get("alt", "")))
    bh, bp = BODY[t]
    for i, ps, _ in E:                             # 나머지 외곽 = 몸통 면
        if i not in used: pull = np.maximum(pull, lobe((ps + 180) % 360, bh, 30)); push = np.maximum(push, lobe((ps + 180) % 360, bp, 30))
    jpg = base64.b64encode(cv2.imencode(".jpg", cr, [cv2.IMWRITE_JPEG_QUALITY, 85])[1]).decode()
    holds.append(dict(id=hid, type=t, conf=CFG["J"][hid]["conf"], note=a["attributes"].get("note", ""), img="data:image/jpeg;base64," + jpg, W=cr.shape[1], H=cr.shape[0],
                      outline=[T(p) for p in P], faces=faces, pull8=dict(zip(B, b8(pull))), push8=dict(zip(B, b8(push)))))
    print(hid, t, "pull", b8(pull), "push", b8(push))

meta = dict(problem=CFG["PROBLEM"], image=c["images"][0]["file_name"], source=CFG["SOURCE"], angle="화면 기준 0=D 90=L 180=U 270=R, 8방향 = 45도 칸 평균",
            face_grades={k: {kk: vv for kk, vv in v.items() if kk != "ko"} for k, v in FACE.items()}, body_grades=BODY)
json.dump(dict(meta, holds=[{k: v for k, v in h.items() if k not in ("img", "outline", "segs", "W", "H")} | {"faces": [{k: v for k, v in f.items() if k not in ("segs", "mid")} for f in h["faces"]]} for h in holds]),
          open(out_json, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
tpl = open(cfg_path.rsplit("/", 1)[0].rsplit("\\", 1)[0] + "/review_template.html", encoding="utf-8").read()
html = tpl.replace("/*DATA*/null", json.dumps(dict(meta, holds=holds), ensure_ascii=False))
open(out_html, "w", encoding="utf-8").write(html); print("wrote", out_html, round(len(html) / 1e6, 2), "MB")
