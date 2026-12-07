"""가장 강한 당김 방향 자동 계산(라벨 아님): hold 외곽선의 긴 축에 수직이면서 아래를 향하는 방향.
  python scripts/auto_direction.py --coco data/prelabel/empty_walls_v2.json --out data/labels/auto_direction.json [--viz out/auto_direction --images data/raw/empty_walls]
hold 마다 attributes 에 추가:
  auto_dir8  : D / DL / DR / LR / none.  / 모양 -> DR, \\ 모양 -> DL, | 모양 -> LR(좌우 중 어느 쪽인지 모름), 둥글면(elong < --elong) none
  auto_elong : 긴 축 / 짧은 축 비율.  auto_phi : 당김 방향 각도(0 = 정아래, + = 오른쪽, 도)
입술이 축의 어느 쪽인지는 모른다 → 항상 아래쪽을 고른다. U 계열은 나오지 않는다(언더클링 판별은 별도).
사진 원근(비스듬히 찍은 벽)은 보정하지 않는다.
"""
import argparse, json, math, os, numpy as np, cv2

def axis(poly):
    p = np.array(poly).reshape(-1, 2); x0, y0 = p.min(0) - 2; q = np.round(p - [x0, y0]).astype(np.int32)
    m = np.zeros((q[:, 1].max() + 3, q[:, 0].max() + 3), np.uint8); cv2.fillPoly(m, [q], 1)
    mo = cv2.moments(m, True); mu20, mu02, mu11 = mo["mu20"], mo["mu02"], mo["mu11"]
    a = 0.5 * math.atan2(2 * mu11, mu20 - mu02); tr, det = mu20 + mu02, math.sqrt(4 * mu11 ** 2 + (mu20 - mu02) ** 2)
    elong = math.sqrt((tr + det) / max(tr - det, 1e-9))
    n = np.array([-math.sin(a), math.cos(a)]); n = n if n[1] >= 0 else -n            # 아래를 향한 법선
    return elong, math.degrees(math.atan2(n[0], n[1]))

def dir8(elong, phi, thr):
    if elong < thr: return "none"
    f = abs(phi)
    return "D" if f < 22.5 else ("DR" if phi > 0 else "DL") if f <= 67.5 else "LR"

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--coco", required=True); ap.add_argument("--out", required=True); ap.add_argument("--elong", type=float, default=1.5)
    ap.add_argument("--viz", default=None); ap.add_argument("--images", default=None); a = ap.parse_args()
    c = json.load(open(a.coco, encoding="utf-8")); cnt = {}
    for x in c["annotations"]:
        if x["category_id"] != 1 or not x.get("segmentation"): continue
        elong, phi = axis(max(x["segmentation"], key=len)); d = dir8(elong, phi, a.elong)
        x.setdefault("attributes", {}).update({"auto_dir8": d, "auto_elong": round(elong, 3), "auto_phi": round(phi, 1)}); cnt[d] = cnt.get(d, 0) + 1
    json.dump(c, open(a.out, "w", encoding="utf-8"), ensure_ascii=False)
    print(f"wrote {a.out}  auto_dir8: {cnt}")
    if not a.viz: return
    os.makedirs(a.viz, exist_ok=True); by = {}
    for x in c["annotations"]: by.setdefault(x["image_id"], []).append(x)
    col = {"D": (0, 200, 0), "DL": (255, 140, 0), "DR": (255, 0, 255), "LR": (0, 220, 255), "none": (150, 150, 150)}
    for im in c["images"]:
        img = cv2.imdecode(np.fromfile(os.path.join(a.images, im["file_name"]), np.uint8), cv2.IMREAD_COLOR)   # cv2.imread 는 Windows 한글 경로를 못 읽음
        s = max(1.0, max(img.shape[:2]) / 1920)                                                          # 4K 세로 사진은 선을 굵게
        for x in by.get(im["id"], []):
            if x["category_id"] != 1: continue
            at = x["attributes"]; p = np.array(max(x["segmentation"], key=len)).reshape(-1, 2); c0 = p.mean(0); d = at["auto_dir8"]
            cv2.polylines(img, [p.astype(np.int32)], True, col[d], max(1, int(2 * s)))
            if d == "none": continue
            ph = math.radians(at["auto_phi"]); L = 28 * s; v = np.array([math.sin(ph), math.cos(ph)])
            if d == "LR": cv2.arrowedLine(img, tuple(c0.astype(int)), tuple((c0 - v * L).astype(int)), col[d], max(1, int(2 * s)), tipLength=0.35)
            cv2.arrowedLine(img, tuple(c0.astype(int)), tuple((c0 + v * L).astype(int)), col[d], max(1, int(2 * s)), tipLength=0.35)
        cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 85])[1].tofile(os.path.join(a.viz, im["file_name"]))
    print("viz ->", a.viz)

if __name__ == "__main__": main()
