# 우리 라벨(검토 도구 COCO) <-> X-AnyLabeling(사진마다 JSON) 변환 (11/09)
#
# to-xal  : COCO + 사진 폴더 -> 작업 폴더(사진 복사 + 사진별 JSON + attributes.json + labels.txt)
# from-xal: 작업 폴더 -> COCO (검토 도구가 내보내는 모양 그대로, 새 파일로만 씀)
#
# X-AnyLabeling 쪽 규칙
#   라벨: hold / downhold / volume / tape, 확인 안 한 자동 제안은 "volume?" / "tape?"
#   속성: hold -> 종류(빈칸=안 봄, ?=모르겠음, jug ...), tape -> 역할(빈칸/start/top)
#   사진 단위 "검토 끝"(checked=true) 이면 그 사진의 모양은 모두 확인한 것으로 친다. 끝에 ? 붙은 라벨은 예외.
#   검토 끝이 아니어도, 원래 도구에서 확정했던 것이 같은 종류로 남아 있으면 확정을 유지한다.
# 되돌릴 때 원래 라벨의 source·score·auto_type 등은 외곽선 겹침으로 찾아 붙인다(X-AnyLabeling 이 모르는 키를 지울 수 있어서).
#
# 예) .venv\Scripts\python.exe scripts\xal_convert.py to-xal --coco datasets\벽라벨_1차\벽라벨_1차_자동.json --images datasets\벽라벨_1차 --out datasets\xal_시험 --only IMG_7089.jpg
#     .venv\Scripts\python.exe scripts\xal_convert.py from-xal --dir datasets\xal_시험 --coco datasets\벽라벨_1차\벽라벨_1차_자동.json --out datasets\xal_시험\xal_결과.json
import argparse
import json
import os
import shutil
import sys

import cv2
import numpy as np

sys.stdout.reconfigure(encoding="utf-8")

HOLD_TYPES = ["jug", "crimp", "sloper", "pinch", "pocket", "chip"]
LABELS = ["hold", "downhold", "volume", "tape", "volume?", "tape?"]
# 11/10 사용자가 X-AnyLabeling 에서 쓴 라벨(속성 칸이 이 판에서 안 떠서 라벨 이름으로 표시):
#   jug·crimp·sloper·pinch·pocket·chip = 그 종류의 홀드, "?" = 홀드인데 종류 모름(사용자: 99% 홀드)
#   tape_start / tape_top = 시작 / 끝 테이프, tape = 역할 모름(애매)
TAPE_ROLE_LABELS = {"tape_start": "start", "tape_top": "top"}
PENDING = {"volume?", "tape?"}  # 확인 안 한 자동 제안. "?" 혼자는 제안이 아니라 '종류 모름 홀드'
# 속성 파일을 올리면 여기 키에 없는 라벨로 바꿀 때 X-AnyLabeling 이 '잘못된 라벨'로 보고 비슷한 라벨로 되돌린다 → 라벨 6개 모두 넣는다
ATTRS = {
    "hold": {"종류": ["", "?"] + HOLD_TYPES},
    "downhold": {},
    "volume": {},
    "tape": {"역할": ["", "start", "top"]},
    "volume?": {},
    "tape?": {"역할": ["", "start", "top"]},
    "__widget_types__": {"hold": {"종류": "combobox"}, "tape": {"역할": "radiobutton"}, "tape?": {"역할": "radiobutton"}},
}
XAL_VERSION = "4.3.2"
# 실행 설정(--config 로 넘김): 한국어 화면, 점수 숫자 숨김, 라벨별 색, 숫자 키 1~4 = 다각형 + 라벨
XAL_CONFIG = """language: ko_KR
auto_save: true
store_data: false
show_scores: false
show_attributes: false
labels: [hold, downhold, volume, tape, tape_start, tape_top, "?", jug, crimp, sloper, pinch, pocket, chip, "volume?", "tape?"]
shape_color: manual
label_colors:
  hold: [70, 150, 255]
  downhold: [255, 130, 0]
  volume: [40, 200, 70]
  tape: [255, 220, 0]
  "volume?": [170, 255, 170]
  "tape?": [255, 100, 220]
  jug: [255, 0, 0]
  crimp: [160, 60, 255]
  sloper: [0, 230, 230]
  pinch: [150, 90, 40]
  pocket: [255, 255, 255]
  chip: [110, 110, 110]
  tape_start: [0, 255, 255]
  tape_top: [255, 0, 255]
digit_shortcuts:
  1: {mode: polygon, label: hold}
  2: {mode: polygon, label: downhold}
  3: {mode: polygon, label: volume}
  4: {mode: polygon, label: tape}
  5: {mode: polygon, label: tape_start}
  6: {mode: polygon, label: tape_top}
"""


def to_label(at):
    # 검토 도구가 내보낸 파일은 제안이 hold_type 에 들어 있고, prelabel_walls.py 원본은 hold_type 이 빈칸이고 제안이 auto_type 에 있다
    t, ok = at.get("hold_type") or at.get("auto_type") or "unknown", bool(at.get("type_confirmed"))
    if t in ("tape", "volume"):
        return (t if ok else t + "?"), ({"역할": at.get("tape_role") or ""} if t == "tape" else {})
    if t == "downhold":
        return "downhold", {}
    if t == "nothold":
        return None, {}
    kind = t if (ok and t in HOLD_TYPES) else ("?" if ok and t == "unknown" else "")
    return "hold", {"종류": kind}


def cmd_to_xal(a):
    d = json.load(open(a.coco, encoding="utf-8"))
    os.makedirs(a.out, exist_ok=True)
    by_img = {}
    for x in d["annotations"]:
        by_img.setdefault(x["image_id"], []).append(x)
    n_img = 0
    for im in d["images"]:
        name = os.path.basename(im["file_name"])
        if a.only and name not in a.only:
            continue
        src = os.path.join(a.images, name)
        dst = os.path.join(a.out, name)
        if not os.path.exists(dst):
            shutil.copy2(src, dst)
        shapes = []
        for x in by_img.get(im["id"], []):
            lab, at = to_label(x.get("attributes", {}))
            if lab is None:
                continue
            for poly in x["segmentation"]:
                pts = np.asarray(poly, float).reshape(-1, 2).round(1).tolist()
                # 점수는 화면에 "hold · 0.91" 로 떠서 지저분해 기본으로 뺀다(되돌릴 때 원래 라벨에서 다시 붙음)
                score = x.get("attributes", {}).get("score") if a.keep_score else None
                shapes.append({"label": lab, "score": score, "points": pts, "group_id": None,
                               "description": None, "difficult": False, "shape_type": "polygon", "flags": {}, "attributes": at})
        out = {"version": XAL_VERSION, "flags": {}, "shapes": shapes, "imagePath": name, "imageData": None,
               "imageHeight": im["height"], "imageWidth": im["width"], "description": None, "checked": False}
        dj = os.path.splitext(dst)[0] + ".json"
        if os.path.exists(dj) and not a.force:
            print("이미 있음, 건너뜀(덮어쓰려면 --force):", dj)
            continue
        json.dump(out, open(dj, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
        n_img += 1
        print(f"{name}: 모양 {len(shapes)}개 -> {dj}")
    json.dump(ATTRS, open(os.path.join(a.out, "attributes.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    open(os.path.join(a.out, "labels.txt"), "w", encoding="utf-8").write("\n".join(LABELS) + "\n")
    open(os.path.join(a.out, "xal_설정.yaml"), "w", encoding="utf-8").write(XAL_CONFIG)
    print(f"사진 {n_img}장, attributes.json·labels.txt·xal_설정.yaml 도 {a.out} 에 씀")


def mask(pts, w, h, s=0.25):
    m = np.zeros((int(h * s) + 1, int(w * s) + 1), np.uint8)
    cv2.fillPoly(m, [np.round(np.asarray(pts, float) * s).astype(np.int32)], 1)
    return m.astype(bool)


def cmd_from_xal(a):
    orig = json.load(open(a.coco, encoding="utf-8")) if a.coco else None
    o_img = {os.path.basename(i["file_name"]): i for i in orig["images"]} if orig else {}
    o_ann = {}
    if orig:
        for x in orig["annotations"]:
            o_ann.setdefault(x["image_id"], []).append(x)
    out = {"images": [], "annotations": [], "categories": [{"id": 1, "name": "hold"}, {"id": 2, "name": "volume"}, {"id": 3, "name": "tape"}, {"id": 4, "name": "other"}]}
    aid = 1
    files = sorted(f for f in os.listdir(a.dir) if f.endswith(".json") and f not in ("attributes.json",) and not f.startswith("xal_"))
    for f in files:
        j = json.load(open(os.path.join(a.dir, f), encoding="utf-8"))
        if "shapes" not in j:
            continue
        name, w, h = j["imagePath"], j["imageWidth"], j["imageHeight"]
        checked = j.get("checked") is True
        forced = not checked and bool(a.also_checked) and name in a.also_checked
        checked = checked or forced
        iid = len(out["images"]) + 1
        im_out = {**{k: v for k, v in o_img.get(name, {}).items() if k not in ("id",)},
                  "id": iid, "file_name": name, "width": w, "height": h, "checked": checked}
        if forced:
            im_out["checked_note"] = "X-AnyLabeling 검토 통과 표시 없음, 사용자가 검토 끝으로 치라고 함(--also-checked)"
        out["images"].append(im_out)
        olds = o_ann.get(o_img[name]["id"], []) if name in o_img else []
        old_m = [(x, mask(np.asarray(x["segmentation"][0]).reshape(-1, 2), w, h)) for x in olds]
        used = set()
        stat = {"같음": 0, "고침": 0, "새로": 0, "?남음": 0}
        for s in j["shapes"]:
            if s.get("shape_type") not in ("polygon", None) or len(s["points"]) < 3:
                print(f"  {name}: 다각형 아닌 모양 건너뜀 ({s.get('shape_type')}, {s['label']})")
                continue
            lab, at = s["label"], s.get("attributes") or {}
            pend = lab in PENDING
            unk = False
            if lab == "?":
                base, t, unk = "hold", "unknown", True
            elif lab in HOLD_TYPES:
                base, t = "hold", lab
            elif lab in TAPE_ROLE_LABELS:
                base, t = "tape", "tape"
            else:
                base = lab.rstrip("?")
                if base not in ("hold", "downhold", "volume", "tape"):
                    print(f"  {name}: 모르는 라벨 '{lab}' -> hold 로 둠")
                    base = "hold"
                if base == "hold":
                    # 'hold' 의 종류 속성은 to-xal 이 옛 도구에서 확정된 것만 넣었다(빈칸 = 안 봄, ? = 모름)
                    k = at.get("종류") or ""
                    t = k if k in HOLD_TYPES else "unknown"
                    unk = k == "?"
                else:
                    t = base
            pts = np.asarray(s["points"], float)
            m = mask(pts, w, h)
            best, bi = None, 0.0
            for x, om in old_m:
                if x["id"] in used:
                    continue
                inter = (m & om).sum()
                if inter:
                    iou = inter / (m | om).sum()
                    if iou > bi:
                        best, bi = x, iou
            prev = dict(best["attributes"]) if best is not None and bi >= 0.5 else {}
            if prev:
                op = np.asarray(best["segmentation"][0], float).reshape(-1, 2)
                same_geom = op.shape == pts.shape and np.allclose(op, pts, atol=0.06)  # 점 개수가 다르면 고친 것
            else:
                same_geom = False
            if prev:
                used.add(best["id"])
                stat["같음" if same_geom else "고침"] += 1
            else:
                stat["새로"] += 1
            stat["?남음"] += pend
            x0, y0 = pts.min(0)
            x1, y1 = pts.max(0)
            area = float(cv2.contourArea(pts.astype(np.float32)))
            # 사진을 '검토 끝'으로 표시했거나, 원래 확정된 것이 그대로면 확정
            decided = (checked and not pend) or (bool(prev.get("type_confirmed")) and prev.get("hold_type") == t and not pend)
            if base == "hold" and t == "unknown" and not unk:
                decided = False  # 옛 형식 그대로: 종류 안 본 홀드 = unknown + false, 사용자가 고른 ? = unknown + true
            # 테이프 역할: 라벨(tape_start/top)이 먼저. 'tape' 의 역할 속성은 옛 도구에서 사용자가 확정한 것과 같을 때만 믿는다
            # (자동 제안 tape? 의 높이 추정 역할이 라벨만 바꾸면 속성에 남기 때문)
            if lab in TAPE_ROLE_LABELS:
                role = TAPE_ROLE_LABELS[lab]
            elif t == "tape" and not pend and prev.get("type_confirmed") and prev.get("hold_type") == "tape" \
                    and (at.get("역할") or "") == (prev.get("tape_role") or ""):
                role = prev.get("tape_role") or ""
            else:
                role = ""
            attrs = {**prev,
                     "hold_type": t, "type_confirmed": decided,
                     "class_from": "xal", "xal_label": lab,
                     "source": prev.get("source", "xal_new"), "score": prev.get("score", s.get("score")),
                     "edited": bool(prev.get("edited")) or not same_geom,
                     "downhold": t == "downhold", "tape_role": role if t == "tape" else "",
                     "type_unknown_marked": unk}
            attrs.setdefault("color", "")
            if prev and "src_ann_id" not in prev:
                attrs["src_ann_id"] = best["id"]  # 원래 COCO 의 라벨 번호(예: 지원 라벨 #515)
            cat = 3 if t == "tape" else (2 if t == "volume" else 1)
            out["annotations"].append({"id": aid, "image_id": iid, "category_id": cat,
                                       "bbox": [round(x0, 1), round(y0, 1), round(x1 - x0, 1), round(y1 - y0, 1)], "area": round(area, 1),
                                       "segmentation": [pts.flatten().round(1).tolist()], "iscrowd": 0, "attributes": attrs})
            aid += 1
        stat["지움"] = len(olds) - len(used)
        print(f"{name}: 검토 끝={checked}, 모양 {sum(1 for x in out['annotations'] if x['image_id'] == iid)}개 / 원래 {len(olds)}개, {stat}")
    if os.path.exists(a.out) and not a.force:
        sys.exit(f"이미 있음(덮어쓰려면 --force): {a.out}")
    json.dump(out, open(a.out, "w", encoding="utf-8"), ensure_ascii=False)
    print("->", a.out)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    sp = p.add_subparsers(dest="cmd", required=True)
    t = sp.add_parser("to-xal")
    t.add_argument("--coco", required=True)
    t.add_argument("--images", required=True)
    t.add_argument("--out", required=True)
    t.add_argument("--only", nargs="*")
    t.add_argument("--force", action="store_true")
    t.add_argument("--keep-score", action="store_true", help="자동 모델 점수를 화면에 보이게 남김")
    f = sp.add_parser("from-xal")
    f.add_argument("--dir", required=True)
    f.add_argument("--coco", help="원래 COCO(속성 이어 붙이기용)")
    f.add_argument("--out", required=True)
    f.add_argument("--force", action="store_true")
    f.add_argument("--also-checked", nargs="*", help="검토 통과 표시가 없어도 검토 끝으로 칠 사진 이름(예: 20261026_214801_f00014.jpg)")
    a = p.parse_args()
    cmd_to_xal(a) if a.cmd == "to-xal" else cmd_from_xal(a)
