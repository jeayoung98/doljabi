"""3D 면 힘 방향 라벨링 페이지 v2 (단일 HTML, 서버 없이 열림).
외곽선 단계 계수 결과(마찰면·걸림면 변)를 접촉 면으로 묶어 미리 채우고, 면마다 τ(벽 기준 기울기)·깊이·폭은 유형 기본값(추정)으로 넣는다.
사람은 면마다 τ·깊이·폭을 확인·수정하고, 페이지가 3D 마찰 원뿔로 8방향 pull/push(0~1)를 계산한다. 외곽선 결과와 나란히 비교한다.
  python scripts/force_dir/face3d_build.py --problem 보라홀드문제 --json "1026암장/5/보라홀드문제.json" --image "1026암장/5/20261026_201622.jpg" \
      --outline-result out/보라홀드문제_외곽선힘방향_단계계수_결과.json --out-html out/보라홀드문제_3D면힘방향_라벨링.html"""
import argparse, base64, json, math, os
import cv2, numpy as np
from outline_base import edges

# 유형·면 종류별 처음 추정값 (τ 도, 깊이, 폭) — 페이지에서 사람이 확인·수정
DEFAULT = {
    ("jug", "h"): (120, "two", "4"),   ("jug", "f"): (55, "hand", "hand"),
    ("crimp", "h"): (110, "one", "4"), ("crimp", "f"): (90, "one", "4"),
    ("pocket", "h"): (110, "one", "2"), ("pocket", "f"): (90, "one", "2"),
    ("pinch", "h"): (100, "two", "hand"), ("pinch", "f"): (90, "two", "hand"),
    ("sloper", "h"): (100, "two", "hand"), ("sloper", "f"): (55, "hand", "hand"),
    ("volume", "h"): (90, "two", "hand"), ("volume", "f"): (45, "hand", "hand"),
    ("chip", "h"): (90, "half", "foot"), ("chip", "f"): (50, "half", "foot"),
}

def chains(ks, n):
    """변 번호들을 외곽선을 따라 이어진 덩어리로 (끝이 처음으로 이어지는 경우 포함)"""
    s = sorted(ks); out = []
    for k in s:
        if out and k == out[-1][-1] + 1: out[-1].append(k)
        else: out.append([k])
    if len(out) > 1 and out[0][0] == 0 and out[-1][-1] == n - 1: out[0] = out.pop() + out[0]
    return out

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--root", default="."); ap.add_argument("--problem", required=True); ap.add_argument("--json", required=True)
    ap.add_argument("--image", required=True); ap.add_argument("--outline-result", required=True); ap.add_argument("--out-html", required=True)
    a = ap.parse_args()
    c = json.load(open(os.path.join(a.root, a.json), encoding="utf-8"))
    R = json.load(open(os.path.join(a.root, a.outline_result), encoding="utf-8")); res = {h["id"]: h for h in R["holds"]}
    img = cv2.imdecode(np.fromfile(os.path.join(a.root, a.image), np.uint8), cv2.IMREAD_COLOR)
    assert img.shape[:2] == (c["images"][0]["height"], c["images"][0]["width"]), img.shape
    holds = []
    for an in c["annotations"]:
        hid, t = an["id"], an["attributes"]["hold_type"]
        if hid not in res: continue                                    # 외곽선 결과에서 제외된 홀드는 빼기
        P = np.array(an["segmentation"][0]).reshape(-1, 2); E = edges(P)
        x, y, w, h = an["bbox"]; m = max(w, h) * 0.35 + 15
        x0, y0, x1, y1 = int(max(0, x - m)), int(max(0, y - m)), int(min(img.shape[1], x + w + m)), int(min(img.shape[0], y + h + m))
        s = 520 / max(x1 - x0, y1 - y0); cr = cv2.resize(img[y0:y1, x0:x1], None, fx=s, fy=s, interpolation=cv2.INTER_CUBIC if s > 1 else cv2.INTER_AREA)
        T = lambda p: [round((p[0] - x0) * s, 1), round((p[1] - y0) * s, 1)]
        kinds = {u["edge"]: ("h" if u["kind"] == "걸림면" else "f") for u in res[hid]["used_edges"]}
        patches = []
        for kind in ("h", "f"):
            for ch in chains([k for k, v in kinds.items() if v == kind], len(E)):
                wv = np.array([[math.cos(math.radians(E[k][1])) * E[k][2], math.sin(math.radians(E[k][1])) * E[k][2]] for k in ch]).sum(0)
                psi = round(math.degrees(math.atan2(wv[1], wv[0])) % 360)
                pts = [T(P[E[ch[0]][0]])] + [T(P[(E[k][0] + 1) % len(P)]) for k in ch]
                tau, depth, width = DEFAULT.get((t, kind), (55, "one", "4"))
                patches.append(dict(pts=pts, psi=psi, tau=tau, depth=depth, width=width, kind=kind, confirmed=False, memo="",
                                    src=f"외곽선 결과의 {'걸림면' if kind == 'h' else '마찰면'} 변 {len(ch)}개에서 만듦 · τ·깊이·폭은 {t} {'걸림면' if kind == 'h' else '마찰면'} 기본값(추정)"))
        jpg = base64.b64encode(cv2.imencode(".jpg", cr, [cv2.IMWRITE_JPEG_QUALITY, 85])[1]).decode()
        holds.append(dict(id=hid, type=t, note=an["attributes"].get("note", ""), img="data:image/jpeg;base64," + jpg, W=cr.shape[1], H=cr.shape[0],
                          outline=[T(p) for p in P], cen=T(P.mean(0)), scale=s, crop=[x0, y0], patches=patches, why=res[hid].get("why", ""),
                          outline_pull=res[hid]["pull8"], outline_push=res[hid]["push8"]))
    data = dict(problem=a.problem, image=c["images"][0]["file_name"], source=a.json, outline_result=a.outline_result, excluded=R["excluded"],
                gravity=R["coef"]["gravity"], defaults={f"{k[0]}/{k[1]}": v for k, v in DEFAULT.items()}, holds=holds)
    tpl = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "face3d_template.html"), encoding="utf-8").read()
    open(os.path.join(a.root, a.out_html), "w", encoding="utf-8").write(tpl.replace("/*DATA*/null", json.dumps(data, ensure_ascii=False)))
    print("wrote", a.out_html, len(holds), "holds", sum(len(h["patches"]) for h in holds), "patches")

if __name__ == "__main__":
    main()
