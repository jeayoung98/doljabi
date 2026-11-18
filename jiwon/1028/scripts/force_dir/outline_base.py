"""외곽선 힘방향 '기본' : 외곽선 모양 + 사람 유형 라벨만으로 8방향 pull/push (중력·초크·그림자·입술 위치 판단 없음).
  python scripts/force_dir/outline_base.py --problem 하얀색문제 --json "1026암장/8]/하얀색문제.json" --image "1026암장/8]/20261026_211555.jpg"
      [--exclude 5] --out-html out/하얀색문제_외곽선힘방향_기본.html --out-json out/force8_하얀색문제_기본.json
계산 (화면 기준 0=D 90=L 180=U 270=R, 방향 = 손·발이 홀드에 거는 힘):
  외곽선 변 i 의 바깥 법선 ψ_i, 길이 L_i.  θ 방향 힘은 ψ ≈ θ+180 인 변(반대쪽을 보는 면)이 받는다.
  S(θ) = Σ L_i · cos(90°·d/β) (|d|<β, d = ψ_i+180-θ)  ->  모양 비율 g(θ) = S(θ) / max S   (0~1, 홀드 크기 정보 없음)
  pull(θ) = 유형 pull 세기 × g_pull(θ),  push(θ) = 유형 push 세기 × g_push(θ)   (β 는 유형별 pull·push 따로)
  8방향 = 각 45도 칸 평균. 계수는 HTML 에서 바로 고칠 수 있고, 아래 COEF 가 기본값."""
import argparse, base64, json, math, os
import cv2, numpy as np

COEF = {  # 유형: pull 세기, push 세기, pull 버티는 폭 β, push β  (처음 값, 실측 전)
    "jug":    dict(pull=3.0, push=2.0, bpull=60, bpush=60),
    "crimp":  dict(pull=1.5, push=0.8, bpull=40, bpush=40),
    "sloper": dict(pull=0.8, push=2.0, bpull=35, bpush=35),
    "chip":   dict(pull=0.4, push=1.5, bpull=30, bpush=45),
    "pocket": dict(pull=1.5, push=0.5, bpull=60, bpush=60),
    "pinch":  dict(pull=1.5, push=1.0, bpull=45, bpush=45),
    "volume": dict(pull=0.3, push=2.5, bpull=50, bpush=50),
}
B = ["D", "DL", "L", "UL", "U", "UR", "R", "DR"]

def edges(P):
    cen = P.mean(0); out = []
    for i in range(len(P)):
        a, b = P[i], P[(i + 1) % len(P)]; d = b - a; Ln = float(np.linalg.norm(d))
        if Ln < 1e-6: continue
        n = np.array([d[1], -d[0]]) / Ln
        if np.dot((a + b) / 2 - cen, n) < 0: n = -n
        out.append((i, math.degrees(math.atan2(-n[0], n[1])) % 360, Ln))
    return out

def geom8(E, beta):
    th = np.arange(360); S = np.zeros(360)
    for _, psi, L in E:
        d = (psi + 180 - th + 180) % 360 - 180
        S += L * np.clip(np.cos(np.pi / 2 * d / beta), 0, None) * (abs(d) < beta)
    g = S / S.max()
    return [round(float(np.mean(g[[(k * 45 + j) % 360 for j in range(-22, 23)]])), 3) for k in range(8)]

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--root", default="."); ap.add_argument("--problem", required=True); ap.add_argument("--json", required=True)
    ap.add_argument("--image", required=True); ap.add_argument("--exclude", type=int, nargs="*", default=[]); ap.add_argument("--out-html", required=True); ap.add_argument("--out-json", required=True)
    a = ap.parse_args()
    c = json.load(open(os.path.join(a.root, a.json), encoding="utf-8"))
    img = cv2.imdecode(np.fromfile(os.path.join(a.root, a.image), np.uint8), cv2.IMREAD_COLOR)
    assert img.shape[:2] == (c["images"][0]["height"], c["images"][0]["width"]), img.shape
    holds, rows = [], []
    for an in c["annotations"]:
        hid, t = an["id"], an["attributes"]["hold_type"]
        if hid in a.exclude: continue
        P = np.array(an["segmentation"][0]).reshape(-1, 2); E = edges(P)
        x, y, w, h = an["bbox"]; m = max(w, h) * 0.35 + 15
        x0, y0, x1, y1 = int(max(0, x - m)), int(max(0, y - m)), int(min(img.shape[1], x + w + m)), int(min(img.shape[0], y + h + m))
        s = 520 / max(x1 - x0, y1 - y0); cr = cv2.resize(img[y0:y1, x0:x1], None, fx=s, fy=s, interpolation=cv2.INTER_CUBIC if s > 1 else cv2.INTER_AREA)
        T = lambda p: [round((p[0] - x0) * s, 1), round((p[1] - y0) * s, 1)]
        jpg = base64.b64encode(cv2.imencode(".jpg", cr, [cv2.IMWRITE_JPEG_QUALITY, 85])[1]).decode()
        holds.append(dict(id=hid, type=t, note=an["attributes"].get("note", ""), img="data:image/jpeg;base64," + jpg, W=cr.shape[1], H=cr.shape[0],
                          edges=[dict(a=T(P[i]), b=T(P[(i + 1) % len(P)]), psi=round(psi, 1), L=round(L, 1)) for i, psi, L in E]))
        k = COEF[t]; gp, gs = geom8(E, k["bpull"]), geom8(E, k["bpush"])
        rows.append(dict(id=hid, hold_type=t, geom8_pull=dict(zip(B, gp)), geom8_push=dict(zip(B, gs)),
                         pull8={d: round(k["pull"] * v, 2) for d, v in zip(B, gp)}, push8={d: round(k["push"] * v, 2) for d, v in zip(B, gs)}))
    meta = dict(problem=a.problem, image=c["images"][0]["file_name"], source=a.json, excluded=a.exclude, method="outline_base_v1",
                angle="화면 기준 0=D 90=L 180=U 270=R, 방향 = 손·발이 홀드에 거는 힘", uses="외곽선 모양 + 사람 유형 라벨만 (중력·초크·그림자·입술 위치 판단 없음)")
    json.dump(dict(meta, coef=COEF, holds=rows), open(os.path.join(a.root, a.out_json), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    tpl = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "outline_base_template.html"), encoding="utf-8").read()
    html = tpl.replace("/*DATA*/null", json.dumps(dict(meta, coef=COEF, holds=holds), ensure_ascii=False))
    open(os.path.join(a.root, a.out_html), "w", encoding="utf-8").write(html)
    print("wrote", a.out_html, a.out_json, len(holds), "holds")
    for r in rows: print(r["id"], r["hold_type"], "pull", list(r["pull8"].values()), "push", list(r["push8"].values()))

if __name__ == "__main__":
    main()
