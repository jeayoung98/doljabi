"""입술 위/아래 밝기 규칙 검증: COCO 세그멘테이션에서 두 클래스(예: undercling vs downhold)의 홀드 내부 밝기 단면을 비교.
  python scripts/lip_shading_check.py --coco data/public/panclimb/train/_annotations.coco.json --images data/public/panclimb/train --pos undercling --neg downhold
홀드마다 외곽선 주축을 구해(길쭉함 >= --elong) 아래를 향한 법선 방향, 둥글면 세로 방향으로 밝기(L*) 단면을 잰다.
지표: half_diff(아래 절반 - 위 절반), edge_diff(아래 20% 띠 - 위 20% 띠), wall_diff(홀드 바로 아래 벽 - 바로 위 벽). AUC 는 pos 가 클수록 1.
"""
import argparse, json, math, os, collections, numpy as np, cv2
from sklearn.metrics import roc_auc_score

def features(L, poly, elong_thr):
    H, W = L.shape; p = np.round(np.array(poly).reshape(-1, 2)).astype(np.int32)
    m = np.zeros((H, W), np.uint8); cv2.fillPoly(m, [p], 1)
    ys, xs = np.nonzero(m)
    if len(xs) < 30: return None
    mo = cv2.moments(m, True); mu20, mu02, mu11 = mo["mu20"], mo["mu02"], mo["mu11"]
    a = 0.5 * math.atan2(2 * mu11, mu20 - mu02); tr, det = mu20 + mu02, math.sqrt(4 * mu11 ** 2 + (mu20 - mu02) ** 2)
    elong = math.sqrt((tr + det) / max(tr - det, 1e-9))
    n = np.array([-math.sin(a), math.cos(a)]) if elong >= elong_thr else np.array([0.0, 1.0])
    n = n if n[1] >= 0 else -n; c = np.array([xs.mean(), ys.mean()])
    t = (xs - c[0]) * n[0] + (ys - c[1]) * n[1]; v = L[ys, xs]; z = (v - v.mean()) / (v.std() + 1e-6)
    q1, q3 = np.quantile(t, [0.2, 0.8])
    ring = cv2.dilate(m, np.ones((15, 15), np.uint8)) - m; ry, rx = np.nonzero(ring)
    tw = (rx - c[0]) * n[0] + (ry - c[1]) * n[1]; wv = L[ry, rx]
    return {"elong": elong, "half_diff": float(z[t > 0].mean() - z[t < 0].mean()), "edge_diff": float(z[t >= q3].mean() - z[t <= q1].mean()),
            "wall_diff": float(wv[tw > 0].mean() - wv[tw < 0].mean()) if (tw > 0).any() and (tw < 0).any() else 0.0, "area": len(xs)}

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--coco", required=True); ap.add_argument("--images", required=True)
    ap.add_argument("--pos", default="undercling"); ap.add_argument("--neg", default="downhold"); ap.add_argument("--elong", type=float, default=1.5)
    ap.add_argument("--one-per-source", action="store_true", help="Roboflow 증강 사본(xxx_jpg.rf.HASH.jpg) 중 원본당 1장만"); a = ap.parse_args()
    c = json.load(open(a.coco, encoding="utf-8")); cats = {x["id"]: x["name"] for x in c["categories"]}
    if a.one_per_source:
        seen, keep = set(), []
        for im in sorted(c["images"], key=lambda i: i["file_name"]):
            src = im["file_name"].split(".rf.")[0]
            if src not in seen: seen.add(src); keep.append(im)
        ids = {i["id"] for i in keep}; c["images"] = keep; c["annotations"] = [x for x in c["annotations"] if x["image_id"] in ids]
        print(f"one-per-source: {len(keep)} images")
    print("classes:", dict(collections.Counter(cats[x["category_id"]] for x in c["annotations"])))
    by = collections.defaultdict(list)
    for x in c["annotations"]:
        if cats[x["category_id"]] in (a.pos, a.neg) and isinstance(x.get("segmentation"), list) and x["segmentation"]: by[x["image_id"]].append(x)
    rows = []
    for im in c["images"]:
        if im["id"] not in by: continue
        img = cv2.imdecode(np.fromfile(os.path.join(a.images, im["file_name"]), np.uint8), cv2.IMREAD_COLOR)   # cv2.imread 는 Windows 한글 경로를 못 읽음
        if img is None: print("skip", im["file_name"]); continue
        L = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)[:, :, 0].astype(np.float32)
        for x in by[im["id"]]:
            f = features(L, max(x["segmentation"], key=len), a.elong)
            if f: f["pos"] = int(cats[x["category_id"]] == a.pos); rows.append(f)
    P = [r for r in rows if r["pos"]]; N = [r for r in rows if not r["pos"]]
    print(f"{a.pos}: {len(P)}  {a.neg}: {len(N)}")
    if not P or not N: return
    y = [r["pos"] for r in rows]
    for k in ("half_diff", "edge_diff", "wall_diff", "elong", "area"):
        print(f"  {k:9s} {a.pos} {np.mean([r[k] for r in P]):9.2f}  {a.neg} {np.mean([r[k] for r in N]):9.2f}  AUC({a.pos} high) {roc_auc_score(y, [r[k] for r in rows]):.2f}")
    print("  rule '아래쪽이 더 밝으면 pos' (edge_diff>0):", f"{a.pos} {np.mean([r['edge_diff'] > 0 for r in P]):.2f}  {a.neg} {np.mean([r['edge_diff'] > 0 for r in N]):.2f}")

if __name__ == "__main__": main()
