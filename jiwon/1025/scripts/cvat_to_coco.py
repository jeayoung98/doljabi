"""CVAT for images 1.1 XML export -> COCO json (guide v2: 방향 4방향 변환).
  python scripts/cvat_to_coco.py --xml data/pilot/annotator_A_cvat_1025.xml --out data/labels/done.json --images G04_053_FD0.jpg
  --images 를 주면 그 이미지만, 없으면 전부. 대각선 dir_* 는 가장 가까운 주방향으로(DL/DR->D, UL/UR->U).
  방향이 하나라도 있으면 dir_unknown=false. 방향이 없으면 원래 dir_unknown 값을 유지.
"""
import argparse, json, xml.etree.ElementTree as ET, numpy as np
DIRS8 = ["D","DL","L","UL","U","UR","R","DR"]; DIRS4 = ["D","L","U","R"]
TO4 = {"D":"D","DL":"D","DR":"D","L":"L","R":"R","U":"U","UL":"U","UR":"U"}
CATS = [{"id": 1, "name": "hold"}, {"id": 2, "name": "volume"}, {"id": 3, "name": "tape"}, {"id": 4, "name": "other"}]

def convert_attrs(label, at):
    if label != "hold": return {k: v for k, v in at.items() if k == "occluded"}
    on = {TO4[d] for d in DIRS8 if at.get(f"dir_{d}") == "true"}
    out = {"hold_type": at.get("hold_type", "unknown"), "occluded": at.get("occluded", "false"), "standable": at.get("standable", "unknown")}
    out.update({f"dir_{d}": "true" if d in on else "false" for d in DIRS4})
    out["dir_unknown"] = "false" if on else at.get("dir_unknown", "false")
    return out

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--xml", required=True); ap.add_argument("--out", required=True); ap.add_argument("--images", nargs="*"); a = ap.parse_args()
    cid = {c["name"]: c["id"] for c in CATS}; coco = {"images": [], "annotations": [], "categories": CATS}; aid = 1
    for img in ET.parse(a.xml).getroot().iter("image"):
        if a.images and img.get("name") not in a.images: continue
        iid = len(coco["images"]) + 1
        coco["images"].append({"id": iid, "file_name": img.get("name"), "width": int(img.get("width")), "height": int(img.get("height"))})
        for s in img:
            at = {x.get("name"): (x.text or "") for x in s.findall("attribute")}
            if s.tag == "polygon":
                p = np.array([[float(v) for v in xy.split(",")] for xy in s.get("points").split(";")])
                x1, y1, x2, y2 = p[:, 0].min(), p[:, 1].min(), p[:, 0].max(), p[:, 1].max()
                seg = [p.ravel().tolist()]; area = 0.5 * abs(np.dot(p[:, 0], np.roll(p[:, 1], 1)) - np.dot(p[:, 1], np.roll(p[:, 0], 1)))
            elif s.tag == "box":
                x1, y1, x2, y2 = (float(s.get(k)) for k in ("xtl", "ytl", "xbr", "ybr"))
                seg = [[x1, y1, x2, y1, x2, y2, x1, y2]]; area = (x2 - x1) * (y2 - y1)
            else: continue
            coco["annotations"].append({"id": aid, "image_id": iid, "category_id": cid[s.get("label")], "bbox": [float(x1), float(y1), float(x2 - x1), float(y2 - y1)],
                "area": float(area), "segmentation": seg, "iscrowd": 0, "attributes": convert_attrs(s.get("label"), at)}); aid += 1
    json.dump(coco, open(a.out, "w", encoding="utf-8"), ensure_ascii=False)
    print(f"wrote {a.out}: images {len(coco['images'])}  annotations {len(coco['annotations'])}")

if __name__ == "__main__": main()
