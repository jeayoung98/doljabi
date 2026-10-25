"""학습한 홀드 crop 분류기를 우리 COCO 의 hold 에 적용(라벨 아님, 자동 속성).
  python scripts/holdcls_apply.py --coco data/labels/auto_direction.json --images data/raw/empty_walls --model weights/holdcls_resnet50.pt --out data/labels/auto_holdcls.json [--viz out/auto_holdcls]
hold 마다 attributes 에 추가:
  auto_cls / auto_cls_conf : PanClimb 12클래스 중 최고 확률 클래스와 확률
  auto_hold_type           : 우리 hold_type 으로 대응(crimp/jug/pinch/pocket/sloper/volume). ledge·jib·downhold·sidepull·undercling·tape 는 unknown
  auto_dir8_final          : auto_dir8(외곽선 축, 항상 아래쪽) 에 분류 결과를 반영. undercling 이면 위로 뒤집음(D->U, DL->UR, DR->UL, none->U),
                             sidepull 인데 축이 없으면(none) LR. 나머지는 auto_dir8 그대로
"""
import argparse, json, os, sys, collections, numpy as np, cv2, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from holdcls_train import crop, to_tensor, prep, build

TYPES = {"crimp", "jug", "pinch", "pocket", "sloper", "volume"}
FLIP_UP = {"D": "U", "DL": "UR", "DR": "UL", "LR": "LR", "none": "U"}

def final_dir(d8, cls):
    if cls == "undercling": return FLIP_UP[d8]
    if cls == "sidepull" and d8 == "none": return "LR"
    return d8

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--coco", required=True); ap.add_argument("--images", required=True); ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True); ap.add_argument("--viz", default=None); a = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"; ck = torch.load(a.model, map_location="cpu"); names = ck["classes"]
    m = build(len(names)); m.load_state_dict(ck["state_dict"]); m.to(dev).eval()
    c = json.load(open(a.coco, encoding="utf-8")); by = collections.defaultdict(list)
    for x in c["annotations"]:
        if x["category_id"] == 1: by[x["image_id"]].append(x)
    imgs = {}
    for im in c["images"]:
        img = cv2.imdecode(np.fromfile(os.path.join(a.images, im["file_name"]), np.uint8), cv2.IMREAD_COLOR)   # cv2.imread 는 Windows 한글 경로를 못 읽음
        imgs[im["id"]] = img; anns = by[im["id"]]
        if not anns: continue
        X = np.stack([crop(img, x["bbox"]) for x in anns])
        with torch.no_grad(), torch.autocast("cuda", enabled=dev == "cuda"): P = m(prep(to_tensor(X, dev), False)).float().softmax(1).cpu().numpy()
        for x, p in zip(anns, P):
            k = int(p.argmax()); cls = names[k]; at = x.setdefault("attributes", {})
            at.update({"auto_cls": cls, "auto_cls_conf": round(float(p[k]), 3), "auto_hold_type": cls if cls in TYPES else "unknown",
                       "auto_dir8_final": final_dir(at.get("auto_dir8", "none"), cls)})
    json.dump(c, open(a.out, "w", encoding="utf-8"), ensure_ascii=False)
    allh = [x["attributes"] for v in by.values() for x in v]
    print(f"wrote {a.out}  holds {len(allh)}")
    print("auto_cls:", dict(collections.Counter(h["auto_cls"] for h in allh).most_common()))
    print("auto_dir8_final:", dict(collections.Counter(h["auto_dir8_final"] for h in allh).most_common()))
    if not a.viz: return
    os.makedirs(a.viz, exist_ok=True)
    for im in c["images"]:
        img = imgs[im["id"]].copy(); s = max(1.0, max(img.shape[:2]) / 1920)
        for x in by[im["id"]]:
            at = x["attributes"]; p = np.array(max(x["segmentation"], key=len)).reshape(-1, 2).astype(np.int32)
            col = (0, 0, 255) if at["auto_cls"] == "undercling" else (0, 200, 0) if at["auto_hold_type"] != "unknown" else (180, 180, 180)
            cv2.polylines(img, [p], True, col, max(1, int(2 * s)))
            t = f"{at['auto_cls']} {at['auto_dir8_final']}"; org = (int(p[:, 0].min()), max(12, int(p[:, 1].min()) - 4))
            cv2.putText(img, t, org, cv2.FONT_HERSHEY_SIMPLEX, 0.45 * s, (0, 0, 0), max(2, int(3 * s))); cv2.putText(img, t, org, cv2.FONT_HERSHEY_SIMPLEX, 0.45 * s, (255, 255, 255), max(1, int(s)))
        cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 85])[1].tofile(os.path.join(a.viz, im["file_name"]))
    print("viz ->", a.viz)

if __name__ == "__main__": main()
