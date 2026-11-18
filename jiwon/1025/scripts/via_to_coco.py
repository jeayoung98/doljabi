"""VGG Image Annotator(VIA) json -> COCO (Kaggle tomasslama/indoor-climbing-gym-hold-segmentation 용).
  python scripts/via_to_coco.py --root data/public/kaggle_hold_seg --out data/public/kaggle_hold_seg/coco_holds_volumes.json
<root>/{bh,bh-phone,sm}-annotation.json 에서 region 이 있는 이미지만. file_name 은 "bh/0000.jpg" 처럼 root 기준 상대 경로.
region_attributes.hold_type: hold -> category 1, volume -> 2 (우리 schema 와 같은 번호). polygon / rect 지원.
"""
import argparse, json, os, collections
from PIL import Image, ExifTags
ORI = next(k for k, v in ExifTags.TAGS.items() if v == "Orientation")

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--root", required=True); ap.add_argument("--out", required=True); a = ap.parse_args()
    cats = [{"id": 1, "name": "hold"}, {"id": 2, "name": "volume"}]; cid = {"hold": 1, "volume": 2}
    coco = {"images": [], "annotations": [], "categories": cats}; aid = 1; skipped = collections.Counter()
    for sub in ("bh", "bh-phone", "sm"):
        d = json.load(open(os.path.join(a.root, f"{sub}-annotation.json"), encoding="utf-8")); meta = d.get("_via_img_metadata", d)
        for v in meta.values():
            if not v.get("regions"): continue
            fn = f"{sub}/{v['filename']}"; im = Image.open(os.path.join(a.root, fn)); w, h = im.size
            if im.getexif().get(ORI, 1) in (5, 6, 7, 8): w, h = h, w      # VIA 는 브라우저가 EXIF 대로 세운 이미지 기준 (cv2.imdecode 도 세워서 읽음)
            pts = [c for r in v["regions"] for k in ("all_points_x", "all_points_y") for c in r["shape_attributes"].get(k, [])]
            mx = max(c for r in v["regions"] for c in r["shape_attributes"].get("all_points_x", [0])); my = max(c for r in v["regions"] for c in r["shape_attributes"].get("all_points_y", [0]))
            k = 2.0 if pts and mx <= w / 2 and my <= h / 2 else 1.0              # bh-phone 2장은 절반 해상도에서 라벨됨
            if k != 1.0: print(f"  {fn}: coords fit {w // 2}x{h // 2} -> scaled x{k}")
            iid = len(coco["images"]) + 1; coco["images"].append({"id": iid, "file_name": fn, "width": w, "height": h, "gym": sub})
            for r in v["regions"]:
                s = r["shape_attributes"]; t = r.get("region_attributes", {}).get("hold_type")
                if t not in cid: skipped[f"type {t}"] += 1; continue
                if s["name"] == "polygon": xs, ys = s["all_points_x"], s["all_points_y"]
                elif s["name"] == "rect": xs = [s["x"], s["x"] + s["width"], s["x"] + s["width"], s["x"]]; ys = [s["y"], s["y"], s["y"] + s["height"], s["y"] + s["height"]]
                else: skipped[f"shape {s['name']}"] += 1; continue
                if len(xs) < 3: skipped["<3 points"] += 1; continue
                xs, ys = [x * k for x in xs], [y * k for y in ys]
                seg = [float(c) for p in zip(xs, ys) for c in p]; x0, y0, x1, y1 = min(xs), min(ys), max(xs), max(ys)
                area = 0.5 * abs(sum(xs[i] * ys[i - 1] - xs[i - 1] * ys[i] for i in range(len(xs))))
                coco["annotations"].append({"id": aid, "image_id": iid, "category_id": cid[t], "bbox": [x0, y0, x1 - x0, y1 - y0], "area": area,
                                            "segmentation": [seg], "iscrowd": 0, "attributes": {"source": "kaggle_tomasslama"}}); aid += 1
    json.dump(coco, open(a.out, "w", encoding="utf-8"), ensure_ascii=False)
    c = collections.Counter(x["category_id"] for x in coco["annotations"])
    print(f"wrote {a.out}: images {len(coco['images'])}  hold {c[1]}  volume {c[2]}  skipped {dict(skipped)}")

if __name__ == "__main__": main()
