"""3D 겨냥도 힘 방향 라벨링 페이지 (1단계: 다면체). 단일 HTML, 서버 없이 열림.
홀드마다 바닥 다각형(외곽선을 줄인 것, 높이 0)이 들어가 있고, 사람이 사진 위에 꼭지점을 찍고 높이를 주면
볼록 껍질로 면·모서리가 자동으로 생긴다. 면·모서리·꼭지점마다 pull/push 를 가능·약함·불가로 표시하면
3D 마찰 원뿔로 8방향 pull/push(0~1)를 계산하고 외곽선 결과와 비교한다.
  python scripts/force_dir/sketch3d_build.py --problem 보라홀드문제 --json "1026암장/5/보라홀드문제.json" --image "1026암장/5/20261026_201622.jpg" \
      --outline-result out/보라홀드문제_외곽선힘방향_단계계수_결과.json --out-html out/보라홀드문제_3D겨냥도_라벨링.html"""
import argparse, base64, json, os
import cv2, numpy as np

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--root", default="."); ap.add_argument("--problem", required=True); ap.add_argument("--json", required=True)
    ap.add_argument("--image", required=True); ap.add_argument("--outline-result", required=True); ap.add_argument("--out-html", required=True)
    ap.add_argument("--simplify", type=float, default=0.025, help="바닥 다각형 단순화 정도 (둘레 대비)")
    a = ap.parse_args()
    c = json.load(open(os.path.join(a.root, a.json), encoding="utf-8"))
    R = json.load(open(os.path.join(a.root, a.outline_result), encoding="utf-8")); res = {h["id"]: h for h in R["holds"]}
    img = cv2.imdecode(np.fromfile(os.path.join(a.root, a.image), np.uint8), cv2.IMREAD_COLOR)
    assert img.shape[:2] == (c["images"][0]["height"], c["images"][0]["width"]), img.shape
    holds = []
    for an in c["annotations"]:
        hid, t = an["id"], an["attributes"]["hold_type"]
        if hid not in res: continue
        P = np.array(an["segmentation"][0], dtype=np.float32).reshape(-1, 2)
        x, y, w, h = an["bbox"]; m = max(w, h) * 0.35 + 15
        x0, y0, x1, y1 = int(max(0, x - m)), int(max(0, y - m)), int(min(img.shape[1], x + w + m)), int(min(img.shape[0], y + h + m))
        s = 520 / max(x1 - x0, y1 - y0); cr = cv2.resize(img[y0:y1, x0:x1], None, fx=s, fy=s, interpolation=cv2.INTER_CUBIC if s > 1 else cv2.INTER_AREA)
        T = lambda p: [round(float((p[0] - x0) * s), 1), round(float((p[1] - y0) * s), 1)]
        base = cv2.approxPolyDP(P.reshape(-1, 1, 2), a.simplify * cv2.arcLength(P.reshape(-1, 1, 2), True), True).reshape(-1, 2)
        if len(base) < 4: base = cv2.approxPolyDP(P.reshape(-1, 1, 2), a.simplify * 0.4 * cv2.arcLength(P.reshape(-1, 1, 2), True), True).reshape(-1, 2)
        jpg = base64.b64encode(cv2.imencode(".jpg", cr, [cv2.IMWRITE_JPEG_QUALITY, 85])[1]).decode()
        holds.append(dict(id=hid, type=t, note=an["attributes"].get("note", ""), img="data:image/jpeg;base64," + jpg, W=cr.shape[1], H=cr.shape[0],
                          scale=s, crop=[x0, y0], outline=[T(p) for p in P], base=[T(p) for p in base], size=round(float(max(w, h) * s), 1),
                          why=res[hid].get("why", ""), outline_pull=res[hid]["pull8"], outline_push=res[hid]["push8"]))
    data = dict(problem=a.problem, image=c["images"][0]["file_name"], source=a.json, outline_result=a.outline_result, excluded=R["excluded"],
                gravity=R["coef"]["gravity"], holds=holds)
    tpl = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "sketch3d_template.html"), encoding="utf-8").read()
    open(os.path.join(a.root, a.out_html), "w", encoding="utf-8").write(tpl.replace("/*DATA*/null", json.dumps(data, ensure_ascii=False)))
    print("wrote", a.out_html, len(holds), "holds, base vertices", [len(h["base"]) for h in holds])

if __name__ == "__main__":
    main()
