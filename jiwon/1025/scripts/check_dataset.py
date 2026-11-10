"""데이터 점검: EXIF 회전, 해상도, COCO 요약(이미지/박스 수, 클래스 분포, 박스 크기 분포).
  python scripts/check_dataset.py --images data/public/roboflow_v12/train --coco data/public/roboflow_v12/train/_annotations.coco.json
Roboflow v12 는 EXIF 회전 라벨 오류가 보고돼 있다(climbML). 회전 태그가 1이 아닌 이미지를 목록으로 남긴다.
"""
import argparse, json, os, glob, collections
from PIL import Image, ExifTags
ORI = next(k for k, v in ExifTags.TAGS.items() if v == "Orientation")

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--images", required=True); ap.add_argument("--coco", default=None); a = ap.parse_args()
    files = sorted(set(sum([glob.glob(os.path.join(a.images, e)) for e in ("*.jpg", "*.jpeg", "*.png", "*.JPG")], [])))  # Windows 는 대소문자 무시라 중복 제거
    rot, sizes = [], collections.Counter()
    for f in files:
        try:
            im = Image.open(f); sizes[im.size] += 1; ex = im.getexif()
            if ex.get(ORI, 1) != 1: rot.append((os.path.basename(f), ex.get(ORI)))
        except Exception as e: print("ERR", f, e)
    print(f"images: {len(files)}  sizes: {sizes.most_common(5)}")
    print(f"EXIF rotated (not 1): {len(rot)}"); [print("  ", r) for r in rot[:30]]
    if a.coco:
        c = json.load(open(a.coco)); cats = {x["id"]: x["name"] for x in c["categories"]}
        per_cls = collections.Counter(cats[x["category_id"]] for x in c["annotations"])
        ws = sorted(x["bbox"][2] for x in c["annotations"]); n = len(ws)
        print(f"coco images {len(c['images'])}  anns {n}  per image {n/max(len(c['images']),1):.1f}")
        print("classes:", dict(per_cls))
        if n: print("box width px p10/p50/p90:", ws[n//10], ws[n//2], ws[9*n//10])
        missing = [i["file_name"] for i in c["images"] if not os.path.exists(os.path.join(a.images, i["file_name"]))]
        print("missing files:", len(missing), missing[:5])

if __name__ == "__main__": main()
