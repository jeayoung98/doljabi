"""공개 홀드 데이터 3종을 우리 형식(COCO, guide v3 속성 이름) 하나로 모아 검토 페이지(/review 의 "공개 데이터")에서 고치게 한다.
  C:/Users/SSAFY/miniforge3/envs/computer_vision/python.exe scripts/public_merge.py            # 모으기 -> data/public/merged/
  C:/Users/SSAFY/miniforge3/envs/computer_vision/python.exe scripts/public_merge.py --collect  # 검토본 합치기 -> data/labels/public_reviewed.json
- Kaggle tomasslama 사람 라벨 19장: 폴리곤 hold/volume. 유형 없음 -> hold 는 제안 없음, volume 은 제안 volume.
- PanClimb: 폴리곤 12클래스. train 은 원본 110장 x 밝기 증강 3 이라 원본마다 첫 사본만. jib -> chip, tape 는 홀드가 아니라 뺌,
  ledge·undercling·sidepull·downhold 는 우리 유형과 1:1 이 아니라 제안 없음(원본 라벨은 src_label 에 남김).
- Kaggle Spaziani 실사진 160장(합성 image_* 제외): 박스뿐이라 네모 외곽선(box_only), 6클래스는 그대로 제안.
모든 홀드는 type_confirmed false, 원본 라벨은 auto_type(제안)으로만 넣는다. 사람이 검토 페이지에서 확정한 것만 라벨.
사진은 EXIF 회전을 반영해 data/public/merged/images/<출처>_<이름>.jpg 로 다시 저장(라벨 좌표와 같은 방향).
"""
import argparse, collections, glob, json, os, re, numpy as np, cv2

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PUB = os.path.join(ROOT, "data", "public"); OUT = os.path.join(PUB, "merged"); REVIEW = os.path.join(ROOT, "data", "labels", "public_review")
TYPES = ["jug", "crimp", "sloper", "pinch", "pocket", "volume", "chip"]
PAN_MAP = {t: t for t in TYPES if t != "chip"} | {"jib": "chip"}               # 나머지(ledge·undercling·sidepull·downhold)는 제안 없음
SPZ_NAMES = ["crimp", "jug", "pinch", "pocket", "sloper", "volume"]            # holdcls_finetune.py 와 같음

def imread(p): return cv2.imdecode(np.fromfile(p, np.uint8), cv2.IMREAD_COLOR)   # EXIF 회전 반영, 한글 경로 대응

def ann(poly, dataset, label, box_only=False):
    p = np.asarray(poly, np.float64).reshape(-1, 2); x0, y0 = p.min(0); x1, y1 = p.max(0)
    a = 0.5 * abs(np.dot(p[:, 0], np.roll(p[:, 1], -1)) - np.dot(p[:, 1], np.roll(p[:, 0], -1)))
    t = PAN_MAP.get(label) if dataset == "panclimb" else label if label in TYPES else None
    return {"category_id": 1, "bbox": [round(float(v), 1) for v in (x0, y0, x1 - x0, y1 - y0)], "area": round(float(a), 1),
            "segmentation": [p.round(1).flatten().tolist()], "iscrowd": 0,
            "attributes": {"hold_type": t or "unknown", "type_confirmed": False, "type_guide": "v3", "source": "spaziani_box" if box_only else dataset,
                           "auto_type": t, "auto_type_by": "src" if t else None, "src_dataset": dataset, "src_label": label, "box_only": box_only}}

def rle_poly(rle):
    from pycocotools import mask as mu
    m = mu.decode(mu.frPyObjects(rle, *rle["size"]) if isinstance(rle["counts"], list) else rle)
    cs, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    return cv2.approxPolyDP(max(cs, key=cv2.contourArea), 1.0, True).reshape(-1).tolist() if cs else None

def save_img(img, name):
    cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 95])[1].tofile(os.path.join(OUT, "images", name)); return img.shape[:2]

def tomasslama():
    d = os.path.join(PUB, "kaggle_hold_seg"); c = json.load(open(os.path.join(d, "coco_holds_volumes.json"), encoding="utf-8"))
    by = collections.defaultdict(list)
    for a in c["annotations"]: by[a["image_id"]].append(a)
    for im in c["images"]:
        name = "tms_" + os.path.splitext(im["file_name"])[0].replace("/", "_") + ".jpg"; H, W = save_img(imread(os.path.join(d, im["file_name"])), name)
        assert (W, H) == (im["width"], im["height"]), (name, W, H, im["width"], im["height"])
        yield name, W, H, [ann(a["segmentation"][0], "tomasslama", "volume" if a["category_id"] == 2 else "hold") for a in by[im["id"]]]

def panclimb():
    seen = set()
    for s in ("train", "valid", "test"):
        d = os.path.join(PUB, "panclimb", s); c = json.load(open(os.path.join(d, "_annotations.coco.json"), encoding="utf-8"))
        cats = {k["id"]: k["name"] for k in c["categories"]}; by = collections.defaultdict(list)
        for a in c["annotations"]: by[a["image_id"]].append(a)
        for im in c["images"]:
            stem = re.split(r"_[A-Za-z]{3,4}\.rf\.", im["file_name"])[0]           # Roboflow: <원본>_jpg|JPG|webp.rf.<hash>.jpg
            if stem in seen: continue                                           # 밝기 증강 사본
            seen.add(stem); name = f"pan_{stem}.jpg"; H, W = save_img(imread(os.path.join(d, im["file_name"])), name); out = []
            for a in by[im["id"]]:
                lab = cats[a["category_id"]]
                if lab in ("tape", "holds"): continue
                seg = a.get("segmentation")
                if isinstance(seg, dict): seg = rle_poly(seg)                    # 3개만 RLE
                elif seg: seg = max(seg, key=len)
                if seg and len(seg) >= 6: out.append(ann(seg, "panclimb", lab))
                else: x, y, w, h = a["bbox"]; out.append(ann([x, y, x + w, y, x + w, y + h, x, y + h], "panclimb", lab, True))
            yield name, W, H, out

def spaziani():
    for s in ("train", "valid", "test"):
        d = os.path.join(PUB, "kaggle_spaziani", "Final_Dataset", s)
        for fn in sorted(os.listdir(os.path.join(d, "images"))):
            if fn.startswith("image_"): continue                                # 합성
            name = "spz_" + re.split(r"_(?:jpe?g|png)\.rf\.", fn)[0] + ".jpg"; H, W = save_img(imread(os.path.join(d, "images", fn)), name); out = []
            for line in open(os.path.join(d, "labels", os.path.splitext(fn)[0] + ".txt")):
                k, cx, cy, w, h = line.split(); cx, w = float(cx) * W, float(w) * W; cy, h = float(cy) * H, float(h) * H
                x0, y0, x1, y1 = cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2
                out.append(ann([x0, y0, x1, y0, x1, y1, x0, y1], "spaziani", SPZ_NAMES[int(k)], True))
            yield name, W, H, out

def merge():
    os.makedirs(os.path.join(OUT, "images"), exist_ok=True)
    c = {"images": [], "annotations": [], "categories": [{"id": 1, "name": "hold"}, {"id": 2, "name": "volume"}]}
    for src, gen in (("tomasslama", tomasslama), ("panclimb", panclimb), ("spaziani", spaziani)):
        n0, a0 = len(c["images"]), len(c["annotations"]); cnt = collections.Counter()
        for name, W, H, anns in gen():
            iid = len(c["images"]) + 1; c["images"].append({"id": iid, "file_name": name, "width": W, "height": H, "src_dataset": src})
            for a in anns: a.update(id=len(c["annotations"]) + 1, image_id=iid); c["annotations"].append(a); cnt[a["attributes"]["auto_type"] or "-"] += 1
        print(f"{src}: 사진 {len(c['images']) - n0}, 홀드 {len(c['annotations']) - a0}, 제안 {dict(cnt)}", flush=True)
    json.dump(c, open(os.path.join(OUT, "merged.json"), "w", encoding="utf-8"), ensure_ascii=False)
    print(f"-> {os.path.relpath(OUT, ROOT)}/merged.json  사진 {len(c['images'])}  홀드 {len(c['annotations'])}")

def collect(out):
    """검토 페이지 저장본(data/labels/public_review)이 있으면 그것, 없으면 처음 모은 것으로 하나의 COCO."""
    c = json.load(open(os.path.join(OUT, "merged.json"), encoding="utf-8")); by = collections.defaultdict(list)
    for a in c["annotations"]: by[a["image_id"]].append(a)
    res = {"images": [], "annotations": [], "categories": c["categories"]}; nrev = 0; cnt = collections.Counter()
    for im in c["images"]:
        f = os.path.join(REVIEW, im["file_name"][:-4] + ".json"); anns = by[im["id"]]
        if os.path.exists(f): anns = json.load(open(f, encoding="utf-8"))["annotations"]; nrev += 1
        iid = len(res["images"]) + 1; res["images"].append({**im, "id": iid, "reviewed": os.path.exists(f)})
        for a in anns:
            at = {k: v for k, v in a.get("attributes", {}).items() if k != "_orig"}
            res["annotations"].append({**a, "id": len(res["annotations"]) + 1, "image_id": iid, "attributes": at})
            if at.get("type_confirmed"): cnt[at["hold_type"]] += 1
    json.dump(res, open(out, "w", encoding="utf-8"), ensure_ascii=False)
    print(f"-> {os.path.relpath(out, ROOT)}  사진 {len(res['images'])} (검토 {nrev})  홀드 {len(res['annotations'])}  확정 유형 {dict(cnt)}")

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--collect", action="store_true")
    ap.add_argument("--out", default=os.path.join(ROOT, "data", "labels", "public_reviewed.json")); a = ap.parse_args()
    collect(a.out) if a.collect else merge()
