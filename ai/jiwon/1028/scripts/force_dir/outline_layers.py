"""외곽선 힘방향 '단계 계수' 페이지: 0~1 계수를 단계별로 곱한다 (계산은 HTML 에서, 계수는 페이지에서 고침).
  홀드 능력 = ① 기하 × ② 면 역할 × ③ 면 품질 × ④ 크기,   중력 반영 = 홀드 능력 × ⑤ 중력 방향
  ① 기하   : θ 방향 힘을 받는 외곽선 변(바깥 법선 ψ ≈ θ+180)의 길이 비율 (β 안에서 각도가 벌어질수록 줄임)
  ② 면 역할 : 사람이 표시한 '쓰는 부분'(저그 입구·크림프 엣지 등) 변 = 1, 나머지 몸통 = 0.2, 아무것도 표시 안 했으면 모든 변 0.5
  ③ 면 품질 : 유형별 pull / push (사람 유형 라벨)
  ⑥ 걸림   : 쓰는 부분을 '걸림면'으로 표시한 변은 pull 품질 = max(유형 pull, 걸림 계수) (예: C 안쪽처럼 감싸는 슬로퍼 면)
  ④ 크기   : min(1, sqrt(rule_rel_area / 기준))  (rule_rel_area = 그 사진의 중간 홀드 대비 넓이)
  ⑤ 중력   : 방향별 고정값 (홀드 능력과 따로 저장)
  python scripts/force_dir/outline_layers.py --problem 보라홀드문제 --json "1026암장/5/보라홀드문제.json" --image "1026암장/5/20261026_201622.jpg" --exclude 5 \
      --out-html out/보라홀드문제_외곽선힘방향_단계계수.html"""
import argparse, json, os, runpy
import cv2, numpy as np
from outline_base import edges
import base64

COEF = {
    "quality": {"jug": [1.0, 0.6], "pocket": [0.6, 0.2], "crimp": [0.5, 0.3], "pinch": [0.5, 0.4], "sloper": [0.25, 0.8], "volume": [0.1, 1.0], "chip": [0.1, 0.5]},   # [pull, push]
    "beta": {"jug": [60, 60], "pocket": [60, 60], "crimp": [40, 40], "pinch": [45, 45], "sloper": [35, 35], "volume": [50, 50], "chip": [30, 45]},                   # [pull, push] 도
    "role": {"used": 1.0, "body": 0.2, "unknown": 0.5},
    "hook": {"pull": 0.7},     # ⑥ 걸림면으로 표시한 변의 pull 품질 (유형 pull 품질보다 낮으면 유형 값 사용)
    "size_ref": 1.0,
    "gravity": {"pull": [1.0, 0.85, 0.6, 0.4, 0.3, 0.4, 0.6, 0.85], "push": [1.0, 0.85, 0.6, 0.4, 0.3, 0.4, 0.6, 0.85]},                                           # D DL L UL U UR R DR
}

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--root", default="."); ap.add_argument("--problem", required=True); ap.add_argument("--json", required=True)
    ap.add_argument("--image", required=True); ap.add_argument("--exclude", type=int, nargs="*", default=[]); ap.add_argument("--out-html", required=True)
    ap.add_argument("--suggest", default=None, help="쓰는 부분 1차 판단 cfg (.py 의 SUGGEST)")
    a = ap.parse_args()
    SUG = runpy.run_path(a.suggest)["SUGGEST"] if a.suggest else {}
    c = json.load(open(os.path.join(a.root, a.json), encoding="utf-8"))
    img = cv2.imdecode(np.fromfile(os.path.join(a.root, a.image), np.uint8), cv2.IMREAD_COLOR)
    assert img.shape[:2] == (c["images"][0]["height"], c["images"][0]["width"]), img.shape
    holds = []
    for an in c["annotations"]:
        hid, t = an["id"], an["attributes"]["hold_type"]
        if hid in a.exclude: continue
        P = np.array(an["segmentation"][0]).reshape(-1, 2); E = edges(P)
        x, y, w, h = an["bbox"]; m = max(w, h) * 0.35 + 15
        x0, y0, x1, y1 = int(max(0, x - m)), int(max(0, y - m)), int(min(img.shape[1], x + w + m)), int(min(img.shape[0], y + h + m))
        s = 520 / max(x1 - x0, y1 - y0); cr = cv2.resize(img[y0:y1, x0:x1], None, fx=s, fy=s, interpolation=cv2.INTER_CUBIC if s > 1 else cv2.INTER_AREA)
        T = lambda p: [round((p[0] - x0) * s, 1), round((p[1] - y0) * s, 1)]
        jpg = base64.b64encode(cv2.imencode(".jpg", cr, [cv2.IMWRITE_JPEG_QUALITY, 85])[1]).decode()
        sug, sg = {}, SUG.get(hid)
        for kind, sel in (sg["parts"] if sg else []):
            ks = sel["edges"] if "edges" in sel else [k for k, (i, psi, L) in enumerate(E)
                                                     if (psi - sel["rng"][0]) % 360 <= (sel["rng"][1] - sel["rng"][0]) % 360]
            for k in ks: sug[k] = kind
        holds.append(dict(suggest=sug, suggest_why=sg["why"] if sg else "", suggest_conf=sg["conf"] if sg else "",id=hid, type=t, note=an["attributes"].get("note", ""), rel_area=an["attributes"].get("rule_rel_area"),
                          img="data:image/jpeg;base64," + jpg, W=cr.shape[1], H=cr.shape[0], scale=s, crop=[x0, y0],
                          edges=[dict(i=i, a=T(P[i]), b=T(P[(i + 1) % len(P)]), psi=round(psi, 1), L=round(L, 1)) for i, psi, L in E]))
    data = dict(problem=a.problem, image=c["images"][0]["file_name"], source=a.json, excluded=a.exclude, method="outline_layers_v1",
                angle="화면 기준 0=D 90=L 180=U 270=R, 방향 = 손·발이 홀드에 거는 힘", coef=COEF, holds=holds)
    tpl = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "outline_layers_template.html"), encoding="utf-8").read()
    open(os.path.join(a.root, a.out_html), "w", encoding="utf-8").write(tpl.replace("/*DATA*/null", json.dumps(data, ensure_ascii=False)))
    print("wrote", a.out_html, len(holds), "holds")

if __name__ == "__main__":
    main()
