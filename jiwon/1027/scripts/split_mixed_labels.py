"""한 JSON 에 여러 사진의 홀드가 섞여 저장된 경우(라벨러가 같은 파일 이름으로 이어 저장), 홀드마다 어느 사진 것인지 가린다.
  점수 = 윤곽선이 사진의 경계(Canny)와 겹치는 비율 + 윤곽 안/밖 색 차이(Lab). 후보 사진 중 점수가 가장 높은 사진으로 보내고,
  1·2등 차이가 작으면 'ambiguous' 로 남긴다.
  python scripts/split_mixed_labels.py --json <섞인.json> --photos 1026암장/1/a.jpg 1026암장/2/b.jpg ... --out data/labels/field_1026/src_split
"""
import argparse, json, os, sys, collections, numpy as np, cv2
sys.path.insert(0, os.path.dirname(__file__)); from propagate_labels import imread, resize, poly_of, coco

S = 0.25
def prep(p):
    im = resize(imread(p), S); g = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
    e = cv2.dilate(cv2.Canny(cv2.GaussianBlur(g, (3, 3), 0), 40, 120), np.ones((5, 5), np.uint8))
    return e, cv2.cvtColor(im, cv2.COLOR_BGR2LAB).astype(np.float32)

def score(a, e, lab):
    q = (poly_of(a) * S).astype(np.int32); m = np.zeros(e.shape, np.uint8); cv2.fillPoly(m, [q], 1)
    b = np.zeros_like(m); cv2.polylines(b, [q], True, 1, 1)
    ring = cv2.dilate(m, np.ones((9, 9), np.uint8)) - m
    if m.sum() < 4 or ring.sum() < 4: return (e[b > 0] > 0).mean() if b.any() else 0.0
    cd = np.linalg.norm(lab[m > 0].mean(0) - lab[ring > 0].mean(0))
    return 0.5 * (e[b > 0] > 0).mean() + 0.5 * min(1.0, cd / 40)

def assign(anns, photos, margin=0.08):
    P = {p: prep(p) for p in photos}; out = []
    for a in anns:
        sc = sorted(((score(a, *P[p]), p) for p in photos), reverse=True)
        out.append((sc[0][1], sc[0][0], sc[0][0] - sc[1][0], sc[0][0] - sc[1][0] < margin))
    return out

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--json"); ap.add_argument("--photos", nargs="+"); ap.add_argument("--out")
    ap.add_argument("--margin", type=float, default=0.08); a = ap.parse_args()
    c = json.load(open(a.json, encoding="utf-8")); res = assign(c["annotations"], a.photos, a.margin)
    os.makedirs(a.out, exist_ok=True); by = collections.defaultdict(list); amb = 0
    for x, (p, s, mg, isamb) in zip(c["annotations"], res):
        if isamb: amb += 1; continue
        by[p].append(dict(x, attributes=dict(x["attributes"], split_score=round(s, 3), split_margin=round(mg, 3))))
    for p, anns in by.items():
        f = os.path.basename(p); notes = c["images"][0].get("notes") if f == c["images"][0]["file_name"] else None
        for i, x in enumerate(anns, 1): x["id"] = i
        json.dump(coco(f, 4000, 3000, anns, notes, {"split_from": os.path.basename(a.json)}), open(os.path.join(a.out, os.path.splitext(f)[0] + ".json"), "w", encoding="utf-8"), ensure_ascii=False)
        print(f, len(anns))
    print("ambiguous (dropped)", amb)

if __name__ == "__main__":
    main()
