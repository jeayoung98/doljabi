"""파일럿 일치도: 두 사람의 CVAT COCO export 를 박스 IoU>=0.5 로 매칭해 클래스 κ, 방향 Jaccard, unknown 비율 계산.
  python scripts/agreement.py --a data/pilot/annotator_A.json --b data/pilot/annotator_B.json
"""
import argparse, json, numpy as np
from sklearn.metrics import cohen_kappa_score
DIRS = ["D","DL","L","UL","U","UR","R","DR"]
TO4 = {"D":"D","DL":"D","DR":"D","L":"L","R":"R","U":"U","UL":"U","UR":"U"}   # guide v2: 대각선 -> 가장 가까운 주방향(45° 는 D/U)
def iou(a, b):
    ax1, ay1, aw, ah = a; bx1, by1, bw, bh = b; ix = max(0, min(ax1+aw, bx1+bw) - max(ax1, bx1)); iy = max(0, min(ay1+ah, by1+bh) - max(ay1, by1))
    i = ix*iy; return i / (aw*ah + bw*bh - i + 1e-9)
def dirs(att): return {TO4[d] for d in DIRS if str(att.get(f"dir_{d}", "false")).lower() == "true"}
def load(p):
    c = json.load(open(p)); by = {}
    for x in c["annotations"]: by.setdefault(x["image_id"], []).append(x)
    return {i["file_name"]: by.get(i["id"], []) for i in c["images"]}
def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--a", required=True); ap.add_argument("--b", required=True); a = ap.parse_args()
    A, B = load(a.a), load(a.b); ta, tb, jac, unkA, unkB, matched, totalA, totalB = [], [], [], 0, 0, 0, 0, 0
    for fn in A.keys() & B.keys():
        la, lb = A[fn], B[fn]; totalA += len(la); totalB += len(lb); used = set()
        for x in la:
            best, bj = 0, None
            for j, y in enumerate(lb):
                if j in used: continue
                v = iou(x["bbox"], y["bbox"])
                if v > best: best, bj = v, j
            if best < 0.5: continue
            used.add(bj); y = lb[bj]; matched += 1
            aa, ab = x.get("attributes", {}), y.get("attributes", {})
            ta.append(aa.get("hold_type", "unknown")); tb.append(ab.get("hold_type", "unknown"))
            da, db = dirs(aa), dirs(ab); unkA += not da; unkB += not db
            if da or db: jac.append(len(da & db) / len(da | db))
    print(f"boxes A {totalA}  B {totalB}  matched(IoU>=.5) {matched}  box agreement {2*matched/max(totalA+totalB,1):.2f}")
    if ta: print(f"hold_type kappa {cohen_kappa_score(ta, tb):.3f}  exact {np.mean(np.array(ta)==np.array(tb)):.2f}")
    if jac: print(f"direction Jaccard mean {np.mean(jac):.3f}  (n={len(jac)})  unknown A {unkA/max(matched,1):.2f} B {unkB/max(matched,1):.2f}")
    print("direction: guide v2 4방향(D/L/U/R) 기준 비교. rule: kappa<0.6 -> 클래스 기준표 재작성")
if __name__ == "__main__": main()
