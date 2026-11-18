"""검증셋(탑·번호표 벽) 대표 3장에 새로 단 라벨을 근처 사진(같은 묶음, 43장)으로 옮긴다 (11/06).

- 새 라벨: 대표 사진 최종 라벨(`field_1026_dev3_테이프자동.json`)에서 원래 라벨 번호(src_ann_id)가 없는 것
  = 다운홀드 후보·새로 그린 다운홀드, 빠졌던 홀드, 테이프·번호표.
- 기존 라벨의 유형 바뀜(예: 430·431 jug→다운홀드, #515 볼륨)은 근처 사진의 복사본(prop_src_id 로 연결)에 그대로 적용한다.
- 옮기는 법: 근처 사진에는 기존 라벨이 이미 복사돼 있다(팀 작업). 새 라벨 주변의 기존 라벨 가운데점 짝(대표 ↔ 근처)으로
  그 근처만의 원근 변환(호모그래피, RANSAC)을 구해 외곽선을 옮긴다. 벽이 여러 면이라 사진 전체 하나의 변환은 안 쓴다.
- 확인: 옮긴 자리 둘레(상자를 50% 넓힘)를 대표 사진 쪽으로 되돌려 대표 사진 같은 자리와 밝기 상관(NCC)을 잰다.
  NCC >= 0.5 이고 사진 안에 80% 이상 들어오면 받아들인다. 아니면 버린다(학습 데이터 만들 때 그 자리는 회색 칠 후보로).
결과: datasets/_cache/field_detect/near_new_labels.json, 확인 그림 datasets/_cache/field_detect/check/옮김_*.jpg
실행: .venv\\Scripts\\python.exe scripts\\propagate_new_labels.py
"""
import collections
import json
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from make_crop import FIELD_SRC, longpath, read_image  # noqa: E402

FINAL = "C:/Users/SSAFY/Downloads/07_팀원간공유자료/01_1026암장홀드라벨링지원정리/검증셋3장_라벨링/field_1026_dev3_테이프자동.json"
OUT = "C:/ssafy/ai/datasets/_cache/field_detect"
GROUPS = {"1": "20261026_201701.jpg", "5": "20261026_201622.jpg", "7": "20261026_211437(0).jpg"}
K = 10
NCC_MIN = 0.5


def centroid(p):
    m = cv2.moments(p.astype(np.float32))
    return np.array([m["m10"] / m["m00"], m["m01"] / m["m00"]]) if m["m00"] else p.mean(0)


def ncc(a, b):
    a = a.astype(np.float32) - a.mean()
    b = b.astype(np.float32) - b.mean()
    den = np.sqrt((a * a).sum() * (b * b).sum())
    return float((a * b).sum() / den) if den > 0 else 0.0


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    final = json.load(open(FINAL, encoding="utf-8"))
    al = json.load(open(os.path.join(FIELD_SRC, "field_1026_all.json"), encoding="utf-8"))
    rv = json.load(open(os.path.join(FIELD_SRC, "field_1026_reviewed.json"), encoding="utf-8"))
    # 근처 라벨의 원래 대표 라벨 번호 (make_crop 과 같은 계산)
    rep_name = {im["id"]: os.path.basename(im["file_name"]) for im in rv["images"]}
    first_id = {}
    for a in rv["annotations"]:
        n = rep_name[a["image_id"]]
        first_id[n] = min(first_id.get(n, a["id"]), a["id"])
    near = collections.defaultdict(dict)                      # 근처 사진 경로 -> {src_id: 외곽선}
    al_img = {im["id"]: im for im in al["images"]}
    for a in al["annotations"]:
        at = a["attributes"]
        if "prop_src_id" not in at:
            continue
        im = al_img[a["image_id"]]
        g = im["file_name"].split("/")[1]
        if g not in GROUPS:
            continue
        p = os.path.join(FIELD_SRC, f"{g} (1)", os.path.basename(im["file_name"]))
        sid = first_id[at["propagated_from"]] + at["prop_src_id"] - 1
        near[p][sid] = np.array(a["segmentation"][0], np.float32).reshape(-1, 2)
    fid = {im["file_name"]: im["id"] for im in final["images"]}
    result = {"note": "대표 사진 새 라벨을 근처 사진으로 옮긴 것. type_change 는 기존 라벨 번호(src_ann_id)별 새 유형", "images": {}}
    stats = collections.Counter()
    for g, rname in GROUPS.items():
        anns = [a for a in final["annotations"] if a["image_id"] == fid[rname]]
        old = {a["attributes"]["src_ann_id"]: np.array(a["segmentation"][0], np.float32).reshape(-1, 2)
               for a in anns if a["attributes"].get("src_ann_id")}
        new = [a for a in anns if not a["attributes"].get("src_ann_id") and a["attributes"].get("hold_type") != "nothold"]
        type_change = {}
        for a in anns:
            at = a["attributes"]
            if at.get("src_ann_id") and (at.get("hold_type") == "downhold" or at.get("orig_hold_type")):
                type_change[at["src_ann_id"]] = at["hold_type"]
        rep_img = cv2.cvtColor(read_image(os.path.join(FIELD_SRC, f"{g} (1)", rname)), cv2.COLOR_BGR2GRAY)
        old_c = {k: centroid(v) for k, v in old.items()}
        for p in sorted(x for x in near if os.path.basename(os.path.dirname(x)).split(" ")[0] == g):
            nimg = cv2.cvtColor(read_image(p), cv2.COLOR_BGR2GRAY)
            Hn, Wn = nimg.shape
            pairs = [(old_c[k], centroid(v)) for k, v in near[p].items() if k in old_c]
            src = np.array([a for a, b in pairs], np.float32)
            dst = np.array([b for a, b in pairs], np.float32)
            outs, rejected = [], []                          # rejected: 자리는 구했지만 모양이 안 맞은 것(학습 때 회색으로 가림)
            for a in new:
                at = a["attributes"]
                poly = np.array(a["segmentation"][0], np.float32).reshape(-1, 2)
                c = centroid(poly)
                idx = np.argsort(np.hypot(*(src - c).T))[:K]
                if len(idx) < 5:
                    stats["짝 부족"] += 1
                    continue
                H, inl = cv2.findHomography(src[idx], dst[idx], cv2.RANSAC, 25.0)
                if H is None or inl.sum() < 5:
                    stats["변환 실패"] += 1
                    continue
                q = cv2.perspectiveTransform(poly.reshape(-1, 1, 2), H).reshape(-1, 2)
                inside = ((q[:, 0] >= 0) & (q[:, 0] < Wn) & (q[:, 1] >= 0) & (q[:, 1] < Hn)).mean()
                if inside < 0.8:
                    stats["사진 밖"] += 1
                    if inside > 0:                           # 사진 가장자리에 일부만 보임 → 그 부분도 회색으로 가림
                        rejected.append({"hold_type": at.get("hold_type"), "ncc": None, "segmentation": [q.round(1).flatten().tolist()]})
                    continue
                x0, y0 = poly.min(0)
                x1, y1 = poly.max(0)
                mw, mh = (x1 - x0) * 0.5 + 10, (y1 - y0) * 0.5 + 10
                X0, Y0 = int(max(0, x0 - mw)), int(max(0, y0 - mh))
                X1, Y1 = int(min(rep_img.shape[1], x1 + mw)), int(min(rep_img.shape[0], y1 + mh))
                T = np.array([[1, 0, X0], [0, 1, Y0], [0, 0, 1]], np.float64)       # 대표 패치 좌표 -> 대표 사진
                back = cv2.warpPerspective(nimg, H @ T, (X1 - X0, Y1 - Y0), flags=cv2.WARP_INVERSE_MAP | cv2.INTER_LINEAR)
                score = ncc(rep_img[Y0:Y1, X0:X1], back)
                if score < NCC_MIN:
                    stats["모양 안 맞음"] += 1
                    rejected.append({"hold_type": at.get("hold_type"), "ncc": round(score, 2), "segmentation": [q.round(1).flatten().tolist()]})
                    continue
                stats["옮김"] += 1
                outs.append({"hold_type": at.get("hold_type"), "tape_role": at.get("tape_role", ""), "ncc": round(score, 2),
                             "from": at.get("cand_id") or at.get("auto_tape_id") or "직접 그림",
                             "segmentation": [q.round(1).flatten().tolist()]})
            result["images"][p] = {"group": g, "rep": rname, "new": outs, "rejected": rejected, "n_new_rep": len(new),
                                   "type_change": {str(k): v for k, v in type_change.items() if k in near[p]}}
            print(f"{os.path.basename(p)} (묶음 {g}): 새 라벨 {len(new)}개 중 {len(outs)}개 옮김", flush=True)
    json.dump(result, open(f"{OUT}/near_new_labels.json", "w", encoding="utf-8"), ensure_ascii=False)
    print("합계:", dict(stats))


if __name__ == "__main__":
    main()
