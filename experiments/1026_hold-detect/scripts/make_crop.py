"""종류 분류용 홀드 크롭. 학습·평가·추론이 같이 쓰는 make_crop() 과, 오픈데이터·우리 사진 크롭 만들기.

make_crop() 규칙 (HANDOFF '파이프라인 약속', 기본값 11/04 사용자 확정):
1. 홀드 상자(XYXY, 픽셀)를 각 변으로 PAD(20%)씩 넓힌다.
2. 외곽선 밖 배경은 지우지 않는다.
3. 늘이지 않는다. 넓힌 상자를 가운데에 두고 빈 곳(과 사진 밖)을 회색 FILL 로 채운 정사각형을 SIZE(224)로 만든다.
4. 원래 크기는 rel_size = sqrt(상자 넓이 / 사진 넓이) 로 목록에만 기록한다.
- 색 순서는 들어온 그대로 둔다. 여기서 만든 크롭 파일은 보통 JPEG(RGB)라, 추론 때 메모리에서 바로 넣을 땐 RGB 로 맞춘다.
- 추론 때는 검출 모델이 낸 외곽선(또는 상자)을 box_from_points() 로 상자로 바꿔 넣는다. 학습 라벨도 외곽선에서 같은 방법으로 상자를 만든다.

크롭 만들기 (아래 실행):
- 오픈데이터: 종류 라벨이 있는 5개. ascent-spraywall 은 hold/volume 뿐이라 뺀다. 클래스 이름은 원래 그대로(묶기는 나중에).
- 우리 사진: datasets/_cache/field1026/field_split.csv 의 test/dev 만 자른다(exclude 는 안 자름).
  대표 사진 7장은 test·dev 모두, 근처 사진(자동 복사 라벨)은 원본 라벨이 dev 인 것만 자른다(테스트 점수는 대표 사진으로만).
- 중복 묶음(dup_group): 오픈데이터는 find_duplicates.py type 의 pairs.csv 에서 유사도 >= SAME 인 사진을 잇는다.
  우리 사진은 같은 실물(phys_id)로 묶는다.
- v2 콜라주(640x640, 제품 사진 2x2, 11/05):
  - 조각(320x320) 하나를 사진 한 장으로 보고 자른다. 여백이 옆 조각으로 넘어가지 않고 회색이 된다.
    목록의 x1~y2, img_w, img_h, rel_size 는 조각 기준이고, 어느 조각인지는 tile(q0~q3) 열에 있다.
  - 같은 제품 사진이 여러 콜라주에 반복되므로 v2_collage_tiles.py 의 keep=1 조각만 자른다(tile_group 열).
  - 콜라주의 dup_group(o151, o152)은 배경 무늬 때문에 생긴 묶음이라 같은 사진 판단에 쓰지 않는다.
- 나누는 묶음(split_group, 11/05): (a)에서 오픈데이터를 훈련셋·검증셋으로 나눌 때 이 단위로 같은 쪽에 둔다.
  - 오픈데이터: dup_group 을 기본으로, v2 콜라주는 전부 하나(v2_collage), v2 원본 중 촬영 날짜가 파일 이름에 있는
    사진은 날짜마다 하나(v2_YYYYMMDD, 같은 벽을 연달아 찍은 것)로 더 잇는다.
    그리고 scene_groups.py 의 같은 장면 짝(같은 동영상·녹화, 같은 이름, SIFT 로 확인한 같은 장면)도 잇는다.
  - 우리 사진: dup_group(같은 실물)과 같다. 벽 단위는 struct 열을 쓴다.
- 빼는 크롭(drop, 11/05): drop 열이 비어 있지 않은 크롭은 훈련셋·검증셋 어디에도 쓰지 않는다. 목록에는 이유와 함께 남긴다.
  - same_photos.py 가 찾은 '데이터셋끼리 겹친 같은 사진'에서
    - v2 쪽 사진: 다른 데이터셋과 같은 사진이면 뺀다. v2 이름이 클래스 번호 그대로 한 칸 밀려 있다(orack 과 겹친 25장).
    - orack·cseg·test1 끼리 같은 사진: 6종으로 묶일 상자가 가장 많은 한 장만 남기고 나머지를 뺀다
      (같으면 orack > cseg > test1 순). 6종 라벨이 거의 같은 복사본이라서다.
- 결과: datasets/_cache/crops/ 아래 open/<데이터셋>/<클래스>/*.jpg, field/<test|dev>/<종류>/*.jpg, 목록 crops.csv
- 출력 폴더가 이미 있으면 멈춘다. 다시 만들려면 --force (crops 폴더를 지우고 새로 만든다).

실행: .venv\\Scripts\\python.exe scripts\\find_duplicates.py type   (먼저 한 번)
      .venv\\Scripts\\python.exe scripts\\v2_collage_tiles.py         (먼저 한 번)
      .venv\\Scripts\\python.exe scripts\\scene_groups.py             (먼저 한 번)
      .venv\\Scripts\\python.exe scripts\\same_photos.py              (먼저 한 번, scene_groups 다음)
      .venv\\Scripts\\python.exe scripts\\make_crop.py [--force]
- 방법 고르기의 여백 비교(11/05): --pad 0.1 --out datasets/_cache/crops_pad10 처럼 여백과 출력 폴더를 바꿔 따로 만든다.
  상자·목록·나누는 묶음은 같고 그림만 다르다. 기본(옵션 없이)은 PAD(20%) 와 datasets/_cache/crops.
"""
import collections
import csv
import glob
import json
import math
import os
import re
import shutil
import sys

import cv2
import numpy as np
import yaml

PAD = 0.2
SIZE = 224
FILL = (114, 114, 114)

DATASETS = "C:/ssafy/ai/datasets"
OPEN = {"v2": "orackgarock_v2", "orack": "orackgarock", "cai": "climbing-ai-dataset",
        "cseg": "climbing-segmentation", "test1": "test-1"}
FIELD_SRC = "H:/내 드라이브/돌잡이_영상/07_팀원간공유자료/01_1026암장홀드라벨링지원정리"
FIELD_SPLIT = "C:/ssafy/ai/datasets/_cache/field1026/field_split.csv"
PAIRS = "C:/ssafy/ai/datasets/_cache/dedup_type/pairs.csv"
SAME = 0.97          # find_duplicates/plan_split 과 같은 기준
TILES_CSV = "C:/ssafy/ai/datasets/_cache/v2_tiles/tiles.csv"
SCENE_CSV = "C:/ssafy/ai/datasets/_cache/scene/scene_links.csv"
SAME_CSV = "C:/ssafy/ai/datasets/_cache/scene/same_photos.csv"
SIX_LIKE = {"jug", "jugs", "crimp", "sloper", "pinch", "pocket", "poket", "jib", "chip"}   # 같은 사진 중 남길 것 고를 때만 씀
KEEP_ORDER = {"orack": 0, "cseg": 1, "test1": 2, "cai": 3, "v2": 4}
COLLAGE, TILE = 640, 320
TILE_XY = {"q0": (0, 0), "q1": (320, 0), "q2": (0, 320), "q3": (320, 320)}
OUT = "C:/ssafy/ai/datasets/_cache/crops"
CROP_PAD = PAD       # 실행 때 --pad 로 바꾼다(여백 비교용). make_crop() 의 기본값은 그대로 PAD
JPEG_Q = 95


def box_from_points(xs, ys):
    """외곽선 점들(픽셀) -> (x1, y1, x2, y2)."""
    return float(min(xs)), float(min(ys)), float(max(xs)), float(max(ys))


def make_crop(img, box, pad=PAD, size=SIZE, fill=FILL):
    """img: HxWx3 uint8, box: (x1, y1, x2, y2) 픽셀. 반환: size x size x 3 uint8."""
    h, w = img.shape[:2]
    x1, y1, x2, y2 = map(float, box)
    bw, bh = x2 - x1, y2 - y1
    if bw <= 0 or bh <= 0:
        raise ValueError(f"빈 상자: {box}")
    x1, x2 = x1 - pad * bw, x2 + pad * bw
    y1, y2 = y1 - pad * bh, y2 + pad * bh
    side = max(x2 - x1, y2 - y1)
    sx, sy = (x1 + x2) / 2 - side / 2, (y1 + y2) / 2 - side / 2      # 정사각형 왼쪽 위 (원본 좌표)
    k = size / side
    canvas = np.empty((size, size, 3), np.uint8)
    canvas[:] = fill
    ix1, iy1 = max(0, int(math.floor(x1))), max(0, int(math.floor(y1)))
    ix2, iy2 = min(w, int(math.ceil(x2))), min(h, int(math.ceil(y2)))
    if ix2 <= ix1 or iy2 <= iy1:
        return canvas
    patch = img[iy1:iy2, ix1:ix2]
    pw = max(1, int(round((ix2 - ix1) * k)))
    ph = max(1, int(round((iy2 - iy1) * k)))
    patch = cv2.resize(patch, (pw, ph), interpolation=cv2.INTER_AREA if k < 1 else cv2.INTER_LINEAR)
    ox = min(max(int(round((ix1 - sx) * k)), 0), size - 1)
    oy = min(max(int(round((iy1 - sy) * k)), 0), size - 1)
    pw, ph = min(pw, size - ox), min(ph, size - oy)
    canvas[oy:oy + ph, ox:ox + pw] = patch[:ph, :pw]
    return canvas


def longpath(p):
    """윈도우 경로 길이 제한(260자)을 넘는 파일 이름도 열 수 있게 한다."""
    return "\\\\?\\" + os.path.abspath(p) if os.name == "nt" else p


def read_image(path):
    data = np.fromfile(longpath(path), np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
    if img is None:
        raise IOError(f"사진을 못 읽음: {path}")
    return img


def write_jpg(path, img):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, JPEG_Q])
    if not ok:
        raise IOError(path)
    buf.tofile(longpath(path))


def safe(name):
    return "".join(c if c.isalnum() or c in "-_" else "_" for c in name)


def open_groups():
    """오픈데이터 사진 -> 중복 묶음 id. 유사도 >= SAME 인 짝을 잇는다."""
    parent = {}

    def find(x):
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    with open(PAIRS, encoding="utf-8-sig") as fh:
        for row in csv.DictReader(fh):
            if float(row["sim"]) >= SAME:
                a = (row["src_a"], row["split_a"], row["file_a"])
                b = (row["src_b"], row["split_b"], row["file_b"])
                parent[find(a)] = find(b)
    return find


def load_tiles():
    """(image, tile) -> (tile_group, keep). v2_collage_tiles.py 결과."""
    with open(TILES_CSV, encoding="utf-8-sig") as fh:
        return {(r["image"], r["tile"]): (r["tile_group"], r["keep"] == "1") for r in csv.DictReader(fh)}


def split_groups(rows):
    """오픈데이터 행에 split_group 을 붙인다(위 설명). 우리 사진은 dup_group 그대로."""
    parent = {}

    def find(x):
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    dup_of = {}
    for r in rows:
        if r["source"] == "field1026":
            continue
        dup_of[r["image"]] = r["dup_group"]
        g = find(r["dup_group"])
        if r["source"] == "v2":
            if r.get("tile"):
                parent[g] = find("v2_collage")
            else:
                m = re.match(r"(\d{8})_\d{6}", os.path.basename(r["image"]))
                if m:
                    parent[g] = find(f"v2_{m.group(1)}")
    with open(SCENE_CSV, encoding="utf-8-sig") as fh:                  # 같은 장면 짝
        for s in csv.DictReader(fh):
            a, b = dup_of.get(s["image_a"]), dup_of.get(s["image_b"])
            if a and b:
                parent[find(a)] = find(b)
    members = collections.defaultdict(set)
    for x in list(parent):
        members[find(x)].add(x)
    name = {}
    for root, mem in members.items():
        special = sorted(m for m in mem if not re.fullmatch(r"o\d+", m))
        name[root] = "+".join(special) if special else min(mem, key=lambda m: int(m[1:]))
    for r in rows:
        r["split_group"] = r["dup_group"] if r["source"] == "field1026" else name[find(r["dup_group"])]


def mark_drops(rows, counts):
    """데이터셋끼리 겹친 같은 사진의 크롭에 drop 이유를 적는다(위 설명)."""
    src_of, six = {}, collections.Counter()
    for r in rows:
        if r["source"] != "field1026":
            src_of[r["image"]] = r["source"]
            if r["cls"].lower() in SIX_LIKE:
                six[r["image"]] += 1
    drop, parent = {}, {}

    def find(x):
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    with open(SAME_CSV, encoding="utf-8-sig") as fh:
        for s in csv.DictReader(fh):
            a, b = s["image_a"], s["image_b"]
            if a not in src_of or b not in src_of:
                continue
            if "v2" in (src_of[a], src_of[b]):
                v = a if src_of[a] == "v2" else b
                drop[v] = "v2 이름 밀림(클래스 번호), 같은 사진의 다른 데이터셋 쪽 사용"
                continue
            parent[find(a)] = find(b)
    groups = collections.defaultdict(list)
    for k in list(parent):
        groups[find(k)].append(k)
    for m in groups.values():
        keep = max(m, key=lambda k: (six[k], -KEEP_ORDER[src_of[k]], k))
        for k in m:
            if k != keep and k not in drop:
                drop[k] = f"같은 사진 복사본, {src_of[keep]} 쪽 사용"
    for r in rows:
        r["drop"] = drop.get(r["image"], "") if r["source"] != "field1026" else ""
        if r["drop"]:
            counts[f"오픈: drop 표시 ({r['drop'][:12]})"] += 1


def crop_open(rows, counts):
    find = open_groups()
    tiles = load_tiles()
    gid = {}
    for src, folder in OPEN.items():
        root = os.path.join(DATASETS, folder)
        names = yaml.safe_load(open(os.path.join(root, "data.yaml"), encoding="utf-8"))["names"]
        if isinstance(names, dict):
            names = [names[k] for k in sorted(names)]
        n_img = 0
        for split in ("train", "valid", "test"):
            for f in sorted(glob.glob(os.path.join(root, split, "images", "*"))):
                base = os.path.basename(f)
                lbl = os.path.join(root, split, "labels", os.path.splitext(base)[0] + ".txt")
                if not os.path.exists(longpath(lbl)):
                    counts["오픈: 라벨 파일 없음"] += 1
                    continue
                lines = [ln.split() for ln in open(longpath(lbl), encoding="utf-8") if ln.strip()]
                if not lines:
                    continue
                img = read_image(f)
                h, w = img.shape[:2]
                root_key = find((src, split, base))
                group = gid.setdefault(root_key, f"o{len(gid)}")
                for k, p in enumerate(lines):
                    cls = names[int(p[0])]
                    v = [float(x) for x in p[1:]]
                    xs, ys = [x * w for x in v[0::2]], [y * h for y in v[1::2]]
                    if len(v) == 4:                      # 상자 형식(cx, cy, w, h)이면
                        cx, cy, bw, bh = v[0] * w, v[1] * h, v[2] * w, v[3] * h
                        box = (cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2)
                    else:
                        box = box_from_points(xs, ys)
                    if box[2] - box[0] < 2 or box[3] - box[1] < 2:
                        counts["오픈: 2픽셀보다 작은 상자 건너뜀"] += 1
                        continue
                    image = f"{folder}/{split}/{base}"
                    src_img, iw, ih, tile, tile_group = img, w, h, "", ""
                    if src == "v2" and (w, h) == (COLLAGE, COLLAGE):     # 콜라주: 조각을 사진 한 장으로
                        cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
                        tile = ("q0", "q1", "q2", "q3")[(cx >= TILE) + 2 * (cy >= TILE)]
                        tile_group, keep = tiles[(image, tile)]
                        if not keep:
                            counts["오픈 v2 콜라주: 같은 제품 사진 반복이라 건너뜀"] += 1
                            continue
                        x0, y0 = TILE_XY[tile]
                        src_img, iw, ih = img[y0:y0 + TILE, x0:x0 + TILE], TILE, TILE
                        clipped = (max(0.0, box[0] - x0), max(0.0, box[1] - y0),
                                   min(float(TILE), box[2] - x0), min(float(TILE), box[3] - y0))
                        if clipped != (box[0] - x0, box[1] - y0, box[2] - x0, box[3] - y0):
                            counts["오픈 v2 콜라주: 상자가 이음선을 넘어 조각 안으로 자름"] += 1
                        box = clipped
                    rel = f"open/{src}/{safe(cls)}/{src}_{split}_{n_img:05d}_{k:03d}.jpg"
                    write_jpg(os.path.join(OUT, rel), make_crop(src_img, box, pad=CROP_PAD))
                    rows.append({"crop": rel, "source": src, "orig_split": split, "image": image,
                                 "label_id": k, "cls": cls, "use": "open", "dup_group": group,
                                 "tile": tile, "tile_group": tile_group,
                                 "x1": round(box[0], 1), "y1": round(box[1], 1), "x2": round(box[2], 1),
                                 "y2": round(box[3], 1), "img_w": iw, "img_h": ih,
                                 "rel_size": round(math.sqrt((box[2] - box[0]) * (box[3] - box[1]) / (iw * ih)), 5)})
                    counts[f"오픈 {src}"] += 1
                n_img += 1
        print(f"  {src}: 사진 {n_img}, 크롭 {counts[f'오픈 {src}']}", flush=True)


def crop_field(rows, counts):
    split = {int(r["ann_id"]): r for r in csv.DictReader(open(FIELD_SPLIT, encoding="utf-8-sig"))}
    rv = json.load(open(os.path.join(FIELD_SRC, "field_1026_reviewed.json"), encoding="utf-8"))
    al = json.load(open(os.path.join(FIELD_SRC, "field_1026_all.json"), encoding="utf-8"))
    rep_name = {im["id"]: os.path.basename(im["file_name"]) for im in rv["images"]}
    first_id = {}
    for a in rv["annotations"]:
        n = rep_name[a["image_id"]]
        first_id[n] = min(first_id.get(n, a["id"]), a["id"])

    jobs = collections.defaultdict(list)       # 사진 경로 -> [(외곽선, 원본 대표 라벨 id, 근처 사진이면 라벨 정보)]
    for a in rv["annotations"]:
        im = next(i for i in rv["images"] if i["id"] == a["image_id"])
        group = im["file_name"].split("/")[1]
        path = os.path.join(FIELD_SRC, f"{group} (1)", os.path.basename(im["file_name"]))
        jobs[path].append((a, a["id"], None))
    al_img = {im["id"]: im for im in al["images"]}
    for a in al["annotations"]:
        at = a["attributes"]
        if "prop_src_id" not in at:
            continue                                # 대표 사진은 reviewed.json 쪽으로 이미 넣었다
        im = al_img[a["image_id"]]
        src_id = first_id[at["propagated_from"]] + at["prop_src_id"] - 1
        group = im["file_name"].split("/")[1]
        path = os.path.join(FIELD_SRC, f"{group} (1)", os.path.basename(im["file_name"]))
        jobs[path].append((a, src_id, at))

    for path, items in sorted(jobs.items()):
        img = None
        for a, src_id, prop in items:
            s = split[src_id]
            if s["use"] == "exclude":
                counts["우리: 제외(exclude)"] += 1
                continue
            if prop is not None and s["use"] != "dev":
                counts["우리: 근처 사진 중 테스트 쪽 건너뜀"] += 1
                continue
            if img is None:
                img = read_image(path)
            h, w = img.shape[:2]
            seg = a["segmentation"][0]
            box = box_from_points(seg[0::2], seg[1::2])
            if box[2] - box[0] < 2 or box[3] - box[1] < 2:
                counts["우리: 2픽셀보다 작은 상자 건너뜀"] += 1
                continue
            name = os.path.splitext(os.path.basename(path))[0]
            tag = f"p{a['id']}" if prop is not None else f"{a['id']}"
            rel = f"field/{s['use']}/{safe(s['type_final'])}/{name}_{tag}.jpg"
            write_jpg(os.path.join(OUT, rel), make_crop(img, box, pad=CROP_PAD))
            rows.append({"crop": rel, "source": "field1026", "orig_split": s["use"],
                         "image": os.path.relpath(path, FIELD_SRC).replace("\\", "/"), "label_id": a["id"],
                         "cls": s["hold_type"] if prop is None else prop["hold_type"],
                         "type_final": s["type_final"], "type_eval": s["type_eval"], "downhold": s["downhold"],
                         "use": s["use"], "struct": s["struct"], "phys_id": s["phys_id"], "rep_ann_id": src_id,
                         "propagated": prop is not None, "prop_conf": prop["prop_conf"] if prop else "",
                         "dup_group": f"f{s['phys_id']}",
                         "x1": round(box[0], 1), "y1": round(box[1], 1), "x2": round(box[2], 1), "y2": round(box[3], 1),
                         "img_w": w, "img_h": h,
                         "rel_size": round(math.sqrt((box[2] - box[0]) * (box[3] - box[1]) / (w * h)), 5)})
            counts[f"우리 {s['use']}{' 근처' if prop else ' 대표'}"] += 1
    print(f"  우리 사진: {len(jobs)}장", flush=True)


def main():
    global OUT, CROP_PAD
    sys.stdout.reconfigure(encoding="utf-8")
    if "--pad" in sys.argv:
        CROP_PAD = float(sys.argv[sys.argv.index("--pad") + 1])
    if "--out" in sys.argv:
        OUT = os.path.abspath(sys.argv[sys.argv.index("--out") + 1]).replace("\\", "/")
    print(f"여백 {CROP_PAD:.0%}, 출력 {OUT}", flush=True)
    if not os.path.exists(PAIRS):
        sys.exit(f"중복 짝 파일이 없다: {PAIRS}\n먼저 .venv\\Scripts\\python.exe scripts\\find_duplicates.py type")
    if not os.path.exists(TILES_CSV):
        sys.exit(f"콜라주 조각 파일이 없다: {TILES_CSV}\n먼저 .venv\\Scripts\\python.exe scripts\\v2_collage_tiles.py")
    if not os.path.exists(SCENE_CSV):
        sys.exit(f"같은 장면 짝 파일이 없다: {SCENE_CSV}\n먼저 .venv\\Scripts\\python.exe scripts\\scene_groups.py")
    if not os.path.exists(SAME_CSV):
        sys.exit(f"같은 사진 짝 파일이 없다: {SAME_CSV}\n먼저 .venv\\Scripts\\python.exe scripts\\same_photos.py")
    if os.path.exists(OUT):
        if "--force" not in sys.argv:
            sys.exit(f"출력 폴더가 이미 있다: {OUT} (다시 만들려면 --force)")
        shutil.rmtree(OUT)
    rows, counts = [], collections.Counter()
    print("오픈데이터 크롭")
    crop_open(rows, counts)
    print("우리 사진 크롭")
    crop_field(rows, counts)
    split_groups(rows)
    mark_drops(rows, counts)
    cols = ["crop", "source", "orig_split", "image", "label_id", "cls", "type_final", "type_eval", "downhold", "use",
            "struct", "phys_id", "rep_ann_id", "propagated", "prop_conf", "dup_group", "split_group", "drop",
            "tile", "tile_group", "x1", "y1", "x2", "y2", "img_w", "img_h", "rel_size"]
    with open(os.path.join(OUT, "crops.csv"), "w", newline="", encoding="utf-8-sig") as fh:
        wr = csv.DictWriter(fh, fieldnames=cols)
        wr.writeheader()
        wr.writerows(rows)
    print("\n개수:", dict(counts))
    print("크롭 목록:", os.path.join(OUT, "crops.csv"), f"({len(rows)}개)")


if __name__ == "__main__":
    main()
