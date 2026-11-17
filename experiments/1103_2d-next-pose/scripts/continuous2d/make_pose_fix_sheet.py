"""관절 정답 찍기 시트 (7단계 '관절이 얼마나 맞나'용, 11/04)

- 쓰는 영상(split이 안씀이 아님) 중 무작위 40개에서 라벨 구간(seg) 프레임을 하나씩 고른다 (시드 0)
  지울 표시(valid=False)가 붙은 프레임도 그대로 섞는다: RTMW가 얼마나 자주 틀리는지 + 정리 규칙이 잡는지를 같이 보려고
- 사람 주변을 잘라 HTML 한 파일에 넣는다 (사진도 HTML 안에). 점은 7단계 정리 뒤 좌표 23점 + 귀 2점
- 틀린 점만 끌어서 고치거나, 안 보이는 점은 '안 보임'으로 표시. 손 안 댄 점은 맞은 것으로 본다
- 프레임마다 입력용/검증용을 미리 반씩 나눠 key.csv에 적어 둔다 (시트에는 안 보임). 같은 점으로 기준을 맞추고 채점하지 않으려고
  (C:\\ssafy\\ai\\scripts\\make_type_check.py 시트와 같은 방식: 브라우저에 자동 저장, 다 하면 CSV로 받기)

결과: out/pose_fix_v2/관절_정답_시트.html, key.csv
"""
import base64
import json
import random
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
VIDEO_DIR = Path(r"H:\내 드라이브\돌잡이_영상\03_작업완료")
OUT = ROOT / "out" / "pose_fix_v2"
N_FRAMES = 40
SEED = 0
MAX_SIDE = 900   # 시트에 넣는 잘라 낸 사진의 긴 변
EARS = (3, 4)    # 133점 번호 (왼귀, 오른귀)
NAMES = ["코", "왼어깨", "오른어깨", "왼팔꿈치", "오른팔꿈치", "왼손목", "오른손목", "왼엉덩이", "오른엉덩이",
         "왼무릎", "오른무릎", "왼발목", "오른발목", "왼뒤꿈치", "오른뒤꿈치", "왼발끝", "오른발끝",
         "왼엄지", "왼검지", "왼새끼", "오른엄지", "오른검지", "오른새끼", "왼귀", "오른귀"]
SIDE = ["c"] + ["l" if n.startswith("왼") else "r" for n in NAMES[1:]]
BONES = [(1, 2), (1, 3), (3, 5), (2, 4), (4, 6), (1, 7), (2, 8), (7, 8), (7, 9), (9, 11), (8, 10), (10, 12),
         (11, 13), (11, 15), (13, 15), (12, 14), (12, 16), (14, 16), (5, 17), (5, 18), (5, 19), (6, 20), (6, 21), (6, 22),
         (0, 23), (0, 24)]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    split = pd.read_csv(ROOT / "doljabi_label_result_split.csv")
    use = split[~split.split.str.startswith("안씀")]
    names = {Path(n).stem: n for n in use.file_name.unique()}
    stems = sorted(s for s in names if (ROOT / "out" / "pose_clean" / (s + ".npz")).exists())
    rng = random.Random(SEED)
    pick = rng.sample(stems, N_FRAMES)
    roles = ["입력용"] * (N_FRAMES // 2) + ["검증용"] * (N_FRAMES - N_FRAMES // 2)
    rng.shuffle(roles)
    items, keys = [], []
    for q, (stem, role) in enumerate(zip(pick, roles), 1):
        z = np.load(ROOT / "out" / "pose_clean" / (stem + ".npz"))
        raw = np.load(ROOT / "out" / "pose_rtmw" / (stem + ".npz"))
        seg = [p["piece"] for p in json.loads(str(z["pieces"])) if p["kind"] == "seg"]
        idx = np.flatnonzero(np.isin(z["piece"], seg))
        i = int(idx[rng.randrange(len(idx))])
        kp = z["kp"][i].astype(float)
        ears = raw["kps"][i][list(EARS)].astype(float)
        # 7단계에서 몸 전체 좌우를 바꾼 프레임이면 귀도 같이 바꿈
        if np.allclose(kp[1], raw["kps"][i][6]) and not np.allclose(kp[1], raw["kps"][i][5]):
            ears = ears[::-1]
        pts = np.vstack([kp, ears])
        cap = cv2.VideoCapture(str(VIDEO_DIR / names[stem]))
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(z["frame"][i]))
        ok, fr = cap.read()
        cap.release()
        H, W = fr.shape[:2]
        x0, y0 = pts[:, 0].min(), pts[:, 1].min()
        x1, y1 = pts[:, 0].max(), pts[:, 1].max()
        cx, cy, s = (x0 + x1) / 2, (y0 + y1) / 2, 0.75 * max(x1 - x0, y1 - y0, 0.15 * H)
        X0, Y0 = int(max(0, cx - s)), int(max(0, cy - s))
        X1, Y1 = int(min(W, cx + s)), int(min(H, cy + s))
        crop = fr[Y0:Y1, X0:X1]
        sc = MAX_SIDE / max(crop.shape[:2])
        crop = cv2.resize(crop, (int(crop.shape[1] * sc), int(crop.shape[0] * sc)), interpolation=cv2.INTER_AREA)
        b64 = base64.b64encode(cv2.imencode(".jpg", crop, [cv2.IMWRITE_JPEG_QUALITY, 88])[1]).decode()
        local = [[round((x - X0) * sc, 1), round((y - Y0) * sc, 1)] for x, y in pts]
        items.append({"q": q, "img": b64, "pts": local})
        keys.append(dict(q=q, 용도=role, 영상=names[stem], 프레임=int(z["frame"][i]), valid=bool(z["valid"][i]),
                         drop=int(z["drop"][i]), view=str(z["view"]), x0=X0, y0=Y0, scale=sc,
                         **{f"원래x_{j}": round(float(pts[j, 0]), 1) for j in range(len(NAMES))},
                         **{f"원래y_{j}": round(float(pts[j, 1]), 1) for j in range(len(NAMES))}))
        print(q, stem, int(z["frame"][i]), role, flush=True)
    pd.DataFrame(keys).to_csv(OUT / "key.csv", index=False, encoding="utf-8-sig")
    tpl = (Path(__file__).parent / "pose_fix_template.html").read_text(encoding="utf-8")
    page = (tpl.replace("__NAMES__", json.dumps(NAMES, ensure_ascii=False))
               .replace("__SIDE__", json.dumps(SIDE))
               .replace("__BONES__", json.dumps(BONES))
               .replace("__ITEMS__", json.dumps(items)))
    (OUT / "관절_정답_시트.html").write_text(page, encoding="utf-8")
    print("done", len(items), flush=True)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
