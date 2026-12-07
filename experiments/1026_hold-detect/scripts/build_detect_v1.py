"""split_plan.csv 대로 검출 학습용 데이터셋 detect_v1 을 만든다.

- 같은 사진 후보(same_photo_candidate = Y)는 뺀다.
- 사진은 짧은 이름(v2_00001.jpg, ascent_00001.jpg)으로 복사한다 (윈도우 경로 길이 제한 회피).
- 라벨은 외곽선 좌표는 그대로 두고 클래스 번호만 hold(0) / volume(1) 로 바꾼다.
- 원래 이름과의 대응표는 name_map.csv 로 남긴다. 원본 데이터셋 폴더는 읽기만 한다.

실행: .venv\\Scripts\\python.exe scripts\\build_detect_v1.py
"""
import csv
import os
import shutil
import sys

sys.stdout.reconfigure(encoding="utf-8")

SOURCES = {
    "v2": "C:/ssafy/ai/datasets/orackgarock_v2",
    "ascent": "C:/ssafy/ai/datasets/ascent-spraywall",
}
CLASS_MAP = {
    "v2": {0: 0, 1: 0, 2: 0, 3: 0, 4: 0, 5: 1},   # Crimp Jug Pinch Poket Sloper -> hold, Volum -> volume
    "ascent": {0: 0, 1: 1},                        # hold, volume
}
PLAN = "C:/ssafy/ai/datasets/_cache/dedup/split_plan.csv"
OUT = "C:/ssafy/ai/datasets/detect_v1"


def longpath(p):
    return "\\\\?\\" + os.path.abspath(p) if os.name == "nt" else p


def main():
    if os.path.exists(OUT):
        sys.exit(f"이미 있음: {OUT} — 덮어쓰지 않는다")
    rows = list(csv.DictReader(open(PLAN, encoding="utf-8-sig")))
    dropped = [r for r in rows if r["same_photo_candidate"] == "Y"]
    keep = [r for r in rows if r["same_photo_candidate"] != "Y"]
    for sp in ("train", "valid"):
        os.makedirs(os.path.join(OUT, sp, "images"))
        os.makedirs(os.path.join(OUT, sp, "labels"))

    counter = {s: 0 for s in SOURCES}
    no_label = 0
    with open(os.path.join(OUT, "name_map.csv"), "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.writer(fh)
        w.writerow(["new_name", "new_split", "src", "orig_split", "orig_file", "group"])
        for r in keep:
            src, root = r["src"], SOURCES[r["src"]]
            counter[src] += 1
            stem, ext = os.path.splitext(r["file"])
            new = f"{src}_{counter[src]:05d}"
            sp = r["new_split"]
            shutil.copyfile(longpath(os.path.join(root, r["orig_split"], "images", r["file"])),
                            os.path.join(OUT, sp, "images", new + ext.lower()))
            lbl = os.path.join(root, r["orig_split"], "labels", stem + ".txt")
            lines = []
            if os.path.exists(longpath(lbl)):
                for line in open(longpath(lbl), encoding="utf-8"):
                    p = line.split()
                    if p:
                        lines.append(" ".join([str(CLASS_MAP[src][int(p[0])])] + p[1:]))
            else:
                no_label += 1
            with open(os.path.join(OUT, sp, "labels", new + ".txt"), "w", encoding="utf-8") as lf:
                lf.write("\n".join(lines) + ("\n" if lines else ""))
            w.writerow([new + ext.lower(), sp, src, r["orig_split"], r["file"], r["group"]])

    with open(os.path.join(OUT, "data.yaml"), "w", encoding="utf-8") as fh:
        fh.write(f"path: {OUT}\ntrain: train/images\nval: valid/images\nnc: 2\nnames:\n  0: hold\n  1: volume\n")

    print(f"뺀 같은 사진: {len(dropped)}장 ({sorted({r['new_split'] for r in dropped})})")
    print(f"라벨 파일 없던 사진: {no_label}장")
    for sp in ("train", "valid"):
        imgs = os.listdir(os.path.join(OUT, sp, "images"))
        lbls = os.listdir(os.path.join(OUT, sp, "labels"))
        by = {s: sum(f.startswith(s + "_") for f in imgs) for s in SOURCES}
        print(f"{sp}: 사진 {len(imgs)}장 (v2 {by['v2']} / ascent {by['ascent']}), 라벨 파일 {len(lbls)}개")


if __name__ == "__main__":
    main()
