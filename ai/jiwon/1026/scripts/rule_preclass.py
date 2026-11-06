"""규칙 선분류(라벨 아님, 사람이 확인할 제안): 아주 작음 -> chip(코딱지), 나머지 -> rest.
  python scripts/rule_preclass.py --coco data/labels/rule_preclass.json --out data/labels/rule_preclass.json [--viz out/rule_preclass --images data/raw/empty_walls]
hold(category 1) 마다 attributes 에 추가:
  rule_type      : chip / rest
  rule_rel_area  : 같은 사진 hold 면적 중앙값 대비 배수
  rule_solidity  : 면적 / 볼록 껍질 면적 (기록용)
  rule_nverts    : 볼록 껍질을 둘레 3% 오차로 단순화한 꼭짓점 수 (기록용)
chip: rel_area <= --chip-area   (10/26 v3 확인 정답 267개 기준 재현율 0.86·정밀도 0.50)
volume 은 10/26 부터 규칙이 아니라 Mask R-CNN(scripts/holdvol_maskrcnn.py apply --out-coco) 의 auto_volume 을 쓴다.
pinch 규칙(길쭉함 >= 2.0)은 정밀도 0.11 이라 뺐다. 길쭉함은 방향(auto_dir8)에만 쓴다.
"""
import argparse, json, os, collections, numpy as np, cv2

def shape(seg):
    p = np.array(seg, np.float32).reshape(-1, 2); hull = cv2.convexHull(p)
    area = cv2.contourArea(p); ha = max(cv2.contourArea(hull), 1e-6)
    ap = cv2.approxPolyDP(hull, 0.03 * cv2.arcLength(hull, True), True)
    return area, area / ha, len(ap)

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--coco", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--chip-area", type=float, default=0.3); ap.add_argument("--viz", default=None); ap.add_argument("--images", default=None); a = ap.parse_args()
    c = json.load(open(a.coco, encoding="utf-8")); by = collections.defaultdict(list)
    for x in c["annotations"]:
        if x["category_id"] == 1: by[x["image_id"]].append(x)
    cnt = collections.Counter()
    for iid, H in by.items():
        S = [shape(max(x["segmentation"], key=len)) for x in H]; med = np.median([s[0] for s in S])
        for x, (area, sol, nv) in zip(H, S):
            at = x.setdefault("attributes", {}); rel = area / med; t = "chip" if rel <= a.chip_area else "rest"
            at.update({"rule_type": t, "rule_rel_area": round(float(rel), 2), "rule_solidity": round(float(sol), 3), "rule_nverts": int(nv)}); cnt[t] += 1
    json.dump(c, open(a.out, "w", encoding="utf-8"), ensure_ascii=False)
    print(f"wrote {a.out}  rule_type: {dict(cnt)}  (chip: area<={a.chip_area})")
    if not a.viz: return
    os.makedirs(a.viz, exist_ok=True); col = {"chip": (0, 200, 255), "rest": (160, 160, 160)}
    for im in c["images"]:
        img = cv2.imdecode(np.fromfile(os.path.join(a.images, im["file_name"]), np.uint8), cv2.IMREAD_COLOR)   # cv2.imread 는 Windows 한글 경로를 못 읽음
        s = max(1.0, max(img.shape[:2]) / 1920)
        for x in by.get(im["id"], []):
            t = x["attributes"]["rule_type"]; p = np.array(max(x["segmentation"], key=len)).reshape(-1, 2).astype(np.int32)
            cv2.polylines(img, [p], True, col[t], max(1, int((3 if t != "rest" else 1) * s)))
        cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 85])[1].tofile(os.path.join(a.viz, im["file_name"]))
    print("viz ->", a.viz)

if __name__ == "__main__": main()
