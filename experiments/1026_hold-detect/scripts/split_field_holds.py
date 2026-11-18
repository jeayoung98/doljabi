"""매칭 결과(physical_holds.csv)와 벽 분할(HANDOFF, 11/04 B안)로 대표 사진 외곽선마다 test / dev / exclude 를 정한다.

- 외곽선마다 실제로 붙어 있는 구조물(struct)을 먼저 정하고, 그 구조물이 테스트 벽인지 개발 벽인지로 나눈다.
  사진이 어느 벽을 찍은 것인지가 아니라 홀드가 어느 벽에 붙어 있는지가 기준이다.
  - 탑 사진(W1026_1, W1026_5)은 탑 본체 영역(MAIN_REGION) 안이면 탑, 오른쪽 배경은 갈색띠 벽,
    왼쪽 배경은 라벨 사진 어디에도 따로 없는 별도 벽(other)이다.
  - 사용자가 사진·영상으로 확인한 홀드는 STRUCT_FIX 로 덮어쓴다.
- 테스트 벽 홀드가 개발 사진에 찍혀 있으면 그 개발 사진 외곽선은 뺀다(반대도 같다). 경계·별도 벽·오라벨도 뺀다.
- 사진마다 종류가 갈린 홀드는 사용자 답(TYPE_FIX)으로 종류를 정하거나 종류 평가에서 뺀다(type_eval=False).
- 라벨이 붙어 버린 다운홀드(DOWNHOLD)는 종류 평가에서 빼고 downhold=True 로 표시한다(검출 평가 땐 무시 영역).
- 근처 사진 101장(field_1026_all.json)의 자동 복사 라벨은 원본 대표 라벨의 결과를 그대로 따른다.
  원본 id = 그 대표 사진 라벨의 첫 id + prop_src_id - 1 (11/04 확인: 7099개 종류 100% 일치).
- 결과: field_split.csv, 확인 그림 split_<사진>.jpg (초록 test, 파랑 dev, 빨강 제외)
- match_field_holds.py 를 먼저 돌려야 한다. 결과는 datasets/_cache/field1026 에 쓴다 (덮어쓴다).

실행: .venv\\Scripts\\python.exe scripts\\split_field_holds.py
"""
import collections
import csv
import json
import os
import sys

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

sys.stdout.reconfigure(encoding="utf-8")

SRC = "H:/내 드라이브/돌잡이_영상/07_팀원간공유자료/01_1026암장홀드라벨링지원정리"
CACHE = "C:/ssafy/ai/datasets/_cache/field1026"
# 벽 분할 B안 (11/04 확정): 테스트 = 갈색띠 벽 + 분홍노랑 벽, 개발 = 탑 + 번호표 벽
TEST_STRUCTS = {"band", "pink"}
DEV_STRUCTS = {"tower", "number"}
WALL_STRUCT = {"W1026_1": "tower", "W1026_5": "tower", "W1026_2": "band", "W1026_6": "pink", "W1026_7": "number"}
STRUCT_NAME = {"tower": "탑", "band": "갈색띠 벽", "pink": "분홍노랑 벽", "number": "번호표 벽",
               "other": "별도 벽", "boundary": "경계", "none": "오라벨"}
# 탑 사진에서 탑 본체가 차지하는 영역 (원본 4000x3000 좌표). 밖은 배경의 다른 벽.
MAIN_REGION = {
    "20261026_201622.jpg": [(700, 0), (3300, 0), (3240, 280), (2960, 1200), (2660, 1700), (2660, 3000), (700, 3000)],
    "20261026_201701.jpg": [(850, 0), (2900, 0), (2900, 1600), (2560, 1800), (2560, 3000), (1290, 3000),
                            (1280, 2380), (990, 1880), (850, 1700)],
}
BACKGROUND_SPLIT_X = 2000   # 탑 사진 배경: 이보다 오른쪽은 갈색띠 벽(매칭으로 확인), 왼쪽은 별도 벽
# 사용자 확인(11/04 확인 페이지 + 영상 20261026_204732, 20261026_202928, 4묶음 사진)
STRUCT_FIX = {
    38: ("other", "탑 왼쪽 뒤 별도 벽 (영상 204732)"),
    49: ("tower", "나무 막대 옆, 탑 면 모서리선 안쪽 (영상 202928)"),
    63: ("tower", "나무 막대 옆, 탑 면 모서리선 안쪽 (영상 202928)"),
    301: ("tower", "49번과 같은 홀드"),
    302: ("tower", "63번과 같은 홀드"),
    303: ("boundary", "탑과 갈색띠 벽 모서리에 걸친 볼륨 면"),
    307: ("boundary", "303 위 홀드, 모서리에 걸침"),
    # 4묶음 대표 사진 왼쪽 아래 = 같은 모서리 볼륨 (옆 로고 삼각 볼륨 252 위치로 확인). 탑 사진 라벨과 짝을 못 지어 테스트에서 뺀다.
    247: ("boundary", "모서리 회색 볼륨 (탑 사진 303·306과 같은 볼륨)"),
    246: ("boundary", "모서리 볼륨 위 홀드"),
    229: ("boundary", "모서리 볼륨 위 홀드"),
    248: ("boundary", "모서리 볼륨 위 홀드"),
    223: ("boundary", "모서리 볼륨 바로 옆 홀드"),
    278: ("none", "천장 조명을 홀드로 잘못 라벨"),
}
# 사진마다 종류가 갈린 홀드 15개에 대한 사용자 답. 같은 실물 외곽선 전부에 적용. None = 종류 평가에서 뺀다.
TYPE_FIX = [
    ((108, 155), "jug"),
    ((110, 158, 213), "chip"),
    ((37, 290), "sloper"),
    ((111, 159, 295), "jug"),
    ((49, 301), "crimp"),
    ((63, 302), "crimp"),
    ((187, 267, 342), "sloper"),          # 187 unknown 은 화면이 잘려서 붙인 것
    ((109, 157, 269, 347), "sloper"),
    ((105, 152, 207, 348), "sloper"),
    ((130, 179, 227, 353), "pocket"),
    ((43, 294), None),                    # crimp/jug, 사용자도 모르겠음
    ((47, 299), None),                    # sloper/jug
    ((62, 300), None),                    # chip/pocket
    ((27, 319), None),                    # pinch/volume
    ((100, 146, 198, 349), None),         # unknown/jug
]
# 라벨이 붙어 버린 다운홀드(내려올 때 쓰는 홀드, 사용자 11/04 지적). 라벨 규칙상 '홀드 아님'이라
# 종류 평가에서 빼고(type_eval=False), 검출 평가 때는 정답도 오답도 아닌 무시 영역으로 쓴다(downhold=True).
DOWNHOLD = {
    358: "분홍노랑 벽 오른쪽 위 회색 (volume 으로 라벨됨)",
    434: "번호표 벽 빨간 S 오른쪽 회색 (루트 번호표가 꽂혀 있지만 다운홀드, 사용자 확인)",
    435: "번호표 벽 빨간 S 오른쪽 회색",
    441: "번호표 벽 빨간 S 오른쪽 회색",
    446: "번호표 벽 빨간 S 오른쪽 회색",
}
TYPES = ["jug", "crimp", "sloper", "chip", "pinch", "pocket"]
COLORS = {"test": (0, 220, 0), "dev": (40, 140, 255), "exclude": (255, 40, 40)}


def inside(name, ann):
    region = MAIN_REGION.get(name)
    if region is None:
        return True
    x, y, w, h = ann["bbox"]
    contour = np.array(region, np.float32).reshape(-1, 1, 2)
    return cv2.pointPolygonTest(contour, (x + w / 2, y + h / 2), False) >= 0


def struct_of(r, ann):
    if r["ann_id"] in STRUCT_FIX:
        return STRUCT_FIX[r["ann_id"]]
    photo = WALL_STRUCT[r["wall"]]
    if photo != "tower" or r["in_main"]:
        return photo, ""
    x, _, w, _ = ann["bbox"]
    if x + w / 2 > BACKGROUND_SPLIT_X:
        return "band", "탑 사진 오른쪽 배경"
    return "other", "탑 사진 왼쪽 배경"


def main():
    rv = json.load(open(os.path.join(SRC, "field_1026_reviewed.json"), encoding="utf-8"))
    images = {im["id"]: im for im in rv["images"]}
    phys = {(r["image"], int(r["ann_id"])): int(r["phys_id"])
            for r in csv.DictReader(open(os.path.join(CACHE, "match", "physical_holds.csv"), encoding="utf-8-sig"))}

    recs = []
    for a in rv["annotations"]:
        im = images[a["image_id"]]
        name = os.path.basename(im["file_name"])
        r = {"image": name, "group": im["file_name"].split("/")[1], "ann_id": a["id"], "wall": im["wall"],
             "photo_split": "test" if WALL_STRUCT[im["wall"]] in TEST_STRUCTS else "dev",
             "phys_id": phys[(name, a["id"])], "hold_type": a["attributes"]["hold_type"],
             "in_main": inside(name, a), "poly": a["segmentation"][0]}
        r["struct"], r["struct_note"] = struct_of(r, a)
        recs.append(r)
    by_id = {r["ann_id"]: r for r in recs}
    by_phys = collections.defaultdict(list)
    for r in recs:
        by_phys[r["phys_id"]].append(r)

    # 같은 실물로 묶였는데 구조물이 다르면 매칭이나 규칙이 틀린 것 -> 확인 필요
    for p, rs in by_phys.items():
        ss = {r["struct"] for r in rs} - {"other", "none", "boundary"}
        if len(ss) > 1:
            print("!! 구조물이 섞인 실물:", p, [(r["image"], r["ann_id"], r["struct"]) for r in rs])

    for r in recs:
        r["type_final"], r["type_eval"] = r["hold_type"], r["hold_type"] in TYPES
    for ids, t in TYPE_FIX:
        groups = {by_id[i]["phys_id"] for i in ids}
        if len(groups) != 1 or {r["ann_id"] for r in by_phys[groups.pop()]} != set(ids):
            print("!! TYPE_FIX 묶음이 매칭 결과와 다름:", ids)
        for i in ids:
            by_id[i]["type_final"], by_id[i]["type_eval"] = t or "unknown", t is not None
    for r in recs:
        r["downhold"] = r["ann_id"] in DOWNHOLD
        if r["downhold"]:
            r["type_eval"] = False
    mixed = [p for p, rs in by_phys.items() if len({r["type_final"] for r in rs}) > 1]
    if mixed:
        print("!! 종류가 아직 갈리는 실물:", mixed)

    for r in recs:
        s, side = r["struct"], r["photo_split"]
        if s in TEST_STRUCTS:
            r["use"], r["reason"] = ("test", "") if side == "test" else ("exclude", "테스트 벽이 개발 사진에 찍힘")
        elif s in DEV_STRUCTS:
            r["use"], r["reason"] = ("dev", "") if side == "dev" else ("exclude", "개발 벽이 테스트 사진에 찍힘")
        else:
            r["use"], r["reason"] = "exclude", STRUCT_NAME[s] + (": " + r["struct_note"] if r["struct_note"] else "")

    cols = ["image", "group", "ann_id", "wall", "photo_split", "phys_id", "struct", "struct_note", "in_main",
            "hold_type", "type_final", "type_eval", "downhold", "use", "reason"]
    with open(os.path.join(CACHE, "field_split.csv"), "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(recs)

    font = ImageFont.load_default(size=26)
    for name in sorted({r["image"] for r in recs}):
        rows = [r for r in recs if r["image"] == name]
        with Image.open(os.path.join(SRC, f"{rows[0]['group']} (1)", name)) as im:
            im = im.convert("RGB")
        k = 0.5
        im = im.resize((int(im.width * k), int(im.height * k)))
        d = ImageDraw.Draw(im)
        if name in MAIN_REGION:
            pts = [(x * k, y * k) for x, y in MAIN_REGION[name]]
            d.line(pts + [pts[0]], fill=(255, 255, 255), width=2)
        for r in rows:
            xy = [(r["poly"][i] * k, r["poly"][i + 1] * k) for i in range(0, len(r["poly"]), 2)]
            d.line(xy + [xy[0]], fill=COLORS[r["use"]], width=3)
            if r["use"] == "exclude":
                cx = sum(p[0] for p in xy) / len(xy)
                cy = sum(p[1] for p in xy) / len(xy)
                d.text((cx - 14, cy - 14), str(r["ann_id"]), fill=COLORS["exclude"], font=font, stroke_width=3,
                       stroke_fill="black")
        im.save(os.path.join(CACHE, f"split_{name[:-4]}.jpg"), quality=88)

    print("외곽선 use:", dict(collections.Counter((r["photo_split"], r["use"]) for r in recs)))
    print("제외 이유:", dict(collections.Counter(r["reason"] for r in recs if r["use"] == "exclude")))
    for use in ("test", "dev"):
        rows = [r for r in recs if r["use"] == use]
        uniq = {}
        for r in rows:
            uniq.setdefault(r["phys_id"], r)
        c = collections.Counter(r["type_final"] for r in uniq.values() if r["type_eval"])
        rest = collections.Counter(r["type_final"] for r in uniq.values() if not r["type_eval"])
        print(f"{use}: 외곽선 {len(rows)}, 실물 {len(uniq)} | 종류 평가용 "
              + " ".join(f"{t} {c[t]}" for t in TYPES) + f" (합 {sum(c.values())}) | 종류 평가 제외 {dict(rest)}"
              + f" | 다운홀드 {sum(r['downhold'] for r in rows)}")


if __name__ == "__main__":
    main()
