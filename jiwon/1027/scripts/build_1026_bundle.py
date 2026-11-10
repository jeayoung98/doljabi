"""1026암장 유형 실험용 서버 묶음 만들기 (원본 사진 대신 홀드 crop 만 보낸다).
  python scripts/build_1026_bundle.py      -> out/server_1026/
  hold_1026_crops.npz : jpg(128x128 BGR crop, holdcls_train.crop 과 같은 방식) 바이트를 이어 붙인 data + offsets
  hold_1026_meta.csv  : crop 마다 wall, image, view(rep|prop), hold_key(같은 물리 홀드 = 같은 키), type, conf ...
  holdcls_resnet50.pt : PanClimb 12클래스로 미리 학습한 초기 가중치(이전 실험과 같은 출발점)
  overlays/           : EDA 용 옮긴 라벨 겹침 그림 몇 장(축소)
대상: type_confirmed 이고 유형이 7종(jug crimp sloper pinch pocket volume chip)인 홀드. 옮긴 사진은 prop_conf high/mid 만.
"""
import os, sys, json, glob, shutil, csv, numpy as np, cv2
sys.path.insert(0, os.path.dirname(__file__))
import propagate_labels as P
from holdcls_train import crop

TYPES = ["jug", "crimp", "sloper", "pinch", "pocket", "volume", "chip"]
LAB = "data/labels/field_1026"; OUT = "out/server_1026"

def main():
    os.makedirs(os.path.join(OUT, "overlays"), exist_ok=True)
    allc = json.load(open(os.path.join(LAB, "field_1026_all.json"), encoding="utf-8")); wall = {im["file_name"]: im["wall"] for im in allc["images"]}
    items = []                                                                             # (path, coco, view)
    for img, js in P.SRC.items():
        c = json.load(open(os.path.join(LAB, js), encoding="utf-8")); d = next(k.split("/")[1] for k in wall if k.endswith("/" + img))
        items.append((f"{P.ROOT}/{d}/{img}", c, "rep"))
    for p in sorted(glob.glob(os.path.join(LAB, "*", "*.json"))):
        d = os.path.basename(os.path.dirname(p))
        if d.startswith("src"): continue
        c = json.load(open(p, encoding="utf-8")); items.append((f"{P.ROOT}/{d}/{c['images'][0]['file_name']}", c, "prop"))
    blobs, rows = [], []
    for k, (path, c, view) in enumerate(items):
        img = P.imread(path); H, W = img.shape[:2]; rep = c["images"][0].get("propagated_from", os.path.basename(path))
        for a in c["annotations"]:
            at = a["attributes"]; t = at.get("hold_type")
            if not at.get("type_confirmed") or t not in TYPES: continue
            if view == "prop" and at.get("prop_conf") not in ("high", "mid"): continue
            src_id = a["id"] if view == "rep" else at["prop_src_id"]
            blobs.append(cv2.imencode(".jpg", crop(img, a["bbox"]), [cv2.IMWRITE_JPEG_QUALITY, 92])[1].tobytes())
            rows.append({"idx": len(rows), "wall": wall[path], "image": path.split("/", 1)[1], "view": view, "hold_key": f"{rep}#{src_id}", "type": t,
                         "conf": at.get("prop_conf", "rep"), "ncc": at.get("prop_ncc", ""), "bbox_w": round(a["bbox"][2]), "bbox_h": round(a["bbox"][3]),
                         "area_frac": round(a["area"] / (W * H), 6), "rel_area": at.get("rule_rel_area", "")})
        print(f"{k + 1}/{len(items)} {path} -> {len(rows)}", flush=True)
    off = np.cumsum([0] + [len(b) for b in blobs]).astype(np.int64)
    np.savez(os.path.join(OUT, "hold_1026_crops.npz"), data=np.frombuffer(b"".join(blobs), np.uint8), offsets=off)
    with open(os.path.join(OUT, "hold_1026_meta.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    shutil.copy2("weights/holdcls_resnet50.pt", os.path.join(OUT, "holdcls_resnet50.pt"))
    for d in ["1", "2", "4", "5", "6", "7"]:                                                      # 폴더마다 한 장
        f = sorted(glob.glob(f"out/propagate/{d}/*.jpg"))[0]; im = P.imread(f)
        P.imwrite(os.path.join(OUT, "overlays", f"{d}_{os.path.basename(f)}"), cv2.resize(im, (1000, 750)))
    print("crops", len(rows), "MB", round(off[-1] / 1e6, 1))

if __name__ == "__main__":
    main()
