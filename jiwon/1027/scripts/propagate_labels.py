"""현장 확인 정답(대표 사진 1장)을 같은 벽의 다른 각도 사진으로 옮겨 문제-정답 쌍을 늘린다.
  python scripts/propagate_labels.py            (1026암장 전체, 결과: data/labels/field_1026/, out/propagate/)
방법
  1) 전역 정렬: 대표 사진과 대상 사진의 SIFT 특징점을 맞추고 RANSAC 호모그래피(벽≈평면)를 구한다.
  2) 홀드별 보정: 벽은 볼륨·오버행 때문에 완전한 평면이 아니라서, 호모그래피로 옮긴 대표 사진 조각을
     대상 사진 주변에서 템플릿 매칭(NCC)으로 찾아 홀드마다 위치를 다시 맞춘다.
  3) 이웃 검사: 매칭이 약하거나(NCC 낮음) 주변 홀드들과 혼자 다르게 움직이면 이웃 이동량 중앙값으로 대신하고 표시한다.
  4) 사진 밖으로 나간 홀드는 뺀다. 각 홀드에 prop_ncc / prop_conf(high·mid·low) 를 남긴다.
같은 벽 사진끼리는 학습/평가에서 반드시 같은 쪽에 둔다(wall = W1026_<폴더>).
"""
import argparse, json, os, glob, shutil, collections, numpy as np, cv2

ROOT = "1026암장"
# 대표 사진 -> 가장 최신 현장 확인 JSON (--out 기준 경로). src/ 는 Downloads 원본 복사본.
# 폴더 1 의 '수정_2026-10-27' 파일은 사진 3장(201701·201248·201338), 폴더 4 의 (1) 파일은 201456+201622 홀드가
# 섞여 있어 split_mixed_labels.py 로 나눈 것을 쓴다(201622 는 더 나중 파일 (2) 를 씀).
SRC = {"20261026_201701.jpg": "src_split/20261026_201701.json",
       "20261026_201248.jpg": "src_split/20261026_201248.json",
       "20261026_201338.jpg": "src_split/20261026_201338.json",
       "20261026_201456.jpg": "src_split/20261026_201456.json",
       "20261026_201622.jpg": "src/hold_types_2026-10-27 (2).json",
       "20261026_211309.jpg": "src/hold_types_2026-10-27 (3).json",
       "20261026_211437(0).jpg": "src/hold_types_2026-10-27 (4).json"}
COLORS = {"jug": (0, 200, 0), "crimp": (0, 0, 255), "sloper": (255, 160, 0), "pinch": (255, 0, 255), "pocket": (0, 255, 255),
          "volume": (128, 128, 128), "chip": (0, 140, 255), "unknown": (255, 255, 255), "not_hold": (0, 0, 0)}

def imread(p): return cv2.imdecode(np.fromfile(p, np.uint8), cv2.IMREAD_COLOR)
def imwrite(p, img): os.makedirs(os.path.dirname(p), exist_ok=True); cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 85])[1].tofile(p)
def resize(img, s): return cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
def gray(img): return cv2.createCLAHE(2.0, (8, 8)).apply(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY))

SIFT = cv2.SIFT_create(nfeatures=8000)
def feats(img, s):
    k, d = SIFT.detectAndCompute(gray(resize(img, s)), None); return np.float32([p.pt for p in k]) / s, d

def homography(fa, fb):
    """대표(a) -> 대상(b) 호모그래피(원본 해상도 좌표), 인라이어 수, 인라이어 비율."""
    (pa, da), (pb, db) = fa, fb
    m = cv2.FlannBasedMatcher({"algorithm": 1, "trees": 5}, {"checks": 64}).knnMatch(da, db, k=2)
    g = [x[0] for x in m if len(x) == 2 and x[0].distance < 0.75 * x[1].distance]
    if len(g) < 30: return None, 0, 0.0
    H, inl = cv2.findHomography(pa[[x.queryIdx for x in g]], pb[[x.trainIdx for x in g]], cv2.RANSAC, 10.0)
    if H is None: return None, 0, 0.0
    return H, int(inl.sum()), float(inl.mean())

def poly_of(a): return np.float32(a["segmentation"][0]).reshape(-1, 2)

def refine(rep_s, tgt_s, H, polys, s):
    """홀드마다 (dx, dy, ncc) 를 원본 해상도 단위로 돌려준다. 축소 영상(s 배)에서 템플릿 매칭."""
    S = np.diag([s, s, 1.0]); Hs = S @ H @ np.linalg.inv(S)
    h, w = tgt_s.shape[:2]
    W = cv2.warpPerspective(rep_s, Hs, (w, h)); V = cv2.warpPerspective(np.full(rep_s.shape[:2], 255, np.uint8), Hs, (w, h))
    Wg, Tg = gray(W), gray(tgt_s); out = []
    for P in polys:
        q = cv2.perspectiveTransform(P[None] * s, Hs)[0]; x0, y0 = q.min(0); x1, y1 = q.max(0)
        pad = max(12, 0.3 * max(x1 - x0, y1 - y0)); R = int(min(80, max(25, 0.6 * max(x1 - x0, y1 - y0))))
        a0, b0, a1, b1 = int(x0 - pad), int(y0 - pad), int(x1 + pad), int(y1 + pad)
        if a0 < 0 or b0 < 0 or a1 > w or b1 > h or (V[b0:b1, a0:a1] > 0).mean() < 0.95: out.append((0.0, 0.0, -1.0)); continue
        T = Wg[b0:b1, a0:a1]; c0, d0 = max(0, a0 - R), max(0, b0 - R); c1, d1 = min(w, a1 + R), min(h, b1 + R)
        Sr = Tg[d0:d1, c0:c1]
        if Sr.shape[0] < T.shape[0] or Sr.shape[1] < T.shape[1] or T.std() < 3: out.append((0.0, 0.0, -1.0)); continue
        r = cv2.matchTemplate(Sr, T, cv2.TM_CCOEFF_NORMED); _, v, _, (lx, ly) = cv2.minMaxLoc(r)
        out.append(((c0 + lx - a0) / s, (d0 + ly - b0) / s, float(v)))
    return out

def smooth(cents, sh, s):
    """약한 매칭이나 이웃과 혼자 다른 이동은 이웃(최대 6개) 이동량 중앙값으로 바꾼다. 반환: 최종 이동, 사유."""
    sh = np.array(sh, float); good = sh[:, 2] >= 0.6; fin, why = sh[:, :2].copy(), [""] * len(sh)
    for i in range(len(sh)):
        idx = [j for j in np.argsort(((cents - cents[i]) ** 2).sum(1)) if j != i and good[j]][:6]
        med = np.median(sh[idx, :2], 0) if idx else np.zeros(2)
        dev = np.hypot(*(sh[i, :2] - med)) * s                         # 축소 영상 픽셀 단위
        if sh[i, 2] < 0.45 or (dev > 15 and sh[i, 2] < 0.8):
            fin[i] = med; why[i] = "neighbor"
    return fin, why

def conf_of(v, why):
    if why == "neighbor": return "low" if v < 0.3 else "mid"
    return "high" if v >= 0.7 else "mid"

def draw(img, anns, s=0.5):
    v = resize(img, s)
    for a in anns:
        at = a["attributes"]; p = (poly_of(a) * s).astype(np.int32)
        col = COLORS.get(at.get("hold_type"), (255, 255, 255)) if at.get("type_confirmed") else (200, 200, 200)
        th = {"high": 2, "mid": 2, "low": 1}.get(at.get("prop_conf"), 3)
        cv2.polylines(v, [p], True, col, th, cv2.LINE_AA)
        if at.get("prop_conf") == "low": cv2.circle(v, tuple(p.mean(0).astype(int)), 6, (0, 0, 255), -1)
    return v

def coco(img_name, w, h, anns, notes=None, extra=None):
    im = {"id": 1, "file_name": img_name, "width": w, "height": h}
    if notes is not None: im["notes"] = notes
    if extra: im.update(extra)
    return {"images": [im], "annotations": anns, "categories": [{"id": 1, "name": "hold"}, {"id": 2, "name": "volume"}, {"id": 3, "name": "tape"}, {"id": 4, "name": "other"}]}

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--downloads", default=os.path.expanduser("~/Downloads"))
    ap.add_argument("--out", default="data/labels/field_1026"); ap.add_argument("--viz", default="out/propagate")
    ap.add_argument("--min-inliers", type=int, default=150); ap.add_argument("--min-ratio", type=float, default=0.25)
    a = ap.parse_args()
    os.makedirs(os.path.join(a.out, "src"), exist_ok=True)
    folders = {d: sorted(set(f for f in os.listdir(os.path.join(ROOT, d)) if f.lower().endswith(".jpg"))) for d in os.listdir(ROOT) if os.path.isdir(os.path.join(ROOT, d))}
    where = {f: d for d, fs in folders.items() for f in fs}
    reps = {}
    for img, js in SRC.items():
        dst = os.path.join(a.out, js)
        if not os.path.exists(dst): shutil.copy2(os.path.join(a.downloads, os.path.basename(js)), dst)
        c = json.load(open(dst, encoding="utf-8")); assert c["images"][0]["file_name"] == img
        reps[img] = (where[img], c)
    FS, rows, merged = 0.4, [], {"images": [], "annotations": [], "categories": None}
    feat_cache = {}
    def F(d, f):
        if (d, f) not in feat_cache: feat_cache[(d, f)] = feats(imread(os.path.join(ROOT, d, f)), FS)
        return feat_cache[(d, f)]
    # 같은 물리 벽 묶기: 대표 사진끼리 특징점이 충분히 맞으면 같은 벽(학습/평가 분할 단위)
    wall = {r: r for r in reps}
    def root(r):
        while wall[r] != r: r = wall[r]
        return r
    rl = list(reps)
    for i, r1 in enumerate(rl):
        for r2 in rl[i + 1:]:
            _, n, ratio = homography(F(reps[r1][0], r1), F(reps[r2][0], r2))
            if n >= a.min_inliers and ratio >= a.min_ratio: wall[root(r2)] = root(r1)
    wid = {r: "W1026_" + reps[root(r)][0] for r in reps}; print("walls", wid, flush=True)
    def add_merged(c, d, f, extra):
        iid = len(merged["images"]) + 1; im = dict(c["images"][0], id=iid, file_name=f"{ROOT}/{d}/{f}", **extra)
        merged["images"].append(im); merged["categories"] = c["categories"]
        for x in c["annotations"]: merged["annotations"].append(dict(x, id=len(merged["annotations"]) + 1, image_id=iid))
    # 대표 사진이 없는 폴더도 다른 폴더 대표와 같은 벽인지 시험(특징점이 충분히 맞을 때만 옮김)
    for d in sorted(folders, key=lambda x: int("".join(ch for ch in x if ch.isdigit()) or 0)):
        own = [r for r, (rd, _) in reps.items() if rd == d]
        cands = own or list(reps)
        for f in folders[d]:
            if f in reps:
                c = reps[f][1]; add_merged(c, d, f, {"source": "field_verified", "wall": wid[f]}); rows.append((d, f, f, "rep", 0, 0, len(c["annotations"]), 0, 0, 0, 0)); continue
            best = None
            for r in cands:
                H, n, ratio = homography(F(reps[r][0], r), F(d, f))
                if H is not None and (best is None or n > best[1]): best = (r, n, ratio, H)
            if best is None or best[1] < a.min_inliers or best[2] < a.min_ratio:
                rows.append((d, f, best[0] if best else "-", "skip", best[1] if best else 0, best[2] if best else 0, 0, 0, 0, 0, 0)); continue
            r, n, ratio, H = best; rd, rc = reps[r]
            rep0, tgt0 = imread(os.path.join(ROOT, rd, r)), imread(os.path.join(ROOT, d, f)); h, w = tgt0.shape[:2]
            A = rc["annotations"]; P = [poly_of(x) for x in A]
            s = 0.5; sh = refine(resize(rep0, s), resize(tgt0, s), H, P, s)
            Q = [cv2.perspectiveTransform(p[None], H)[0] for p in P]; cents = np.array([q.mean(0) for q in Q])
            fin, why = smooth(cents, sh, s); anns, cnt = [], collections.Counter()
            for k, (x, q) in enumerate(zip(A, Q)):
                q = (q + fin[k]).astype(np.float32); inside = ((q[:, 0] >= 0) & (q[:, 0] < w) & (q[:, 1] >= 0) & (q[:, 1] < h)).mean()
                if inside < 0.9: cnt["out"] += 1; continue
                q[:, 0] = q[:, 0].clip(0, w - 1); q[:, 1] = q[:, 1].clip(0, h - 1)
                x0, y0 = q.min(0); x1, y1 = q.max(0); cf = conf_of(sh[k][2], why[k]); cnt[cf] += 1
                at = dict(x["attributes"], propagated_from=r, prop_src_id=x["id"], prop_ncc=round(sh[k][2], 3), prop_conf=cf, prop_fix=why[k] or "template")
                anns.append({"id": len(anns) + 1, "image_id": 1, "category_id": x["category_id"], "bbox": [float(x0), float(y0), float(x1 - x0), float(y1 - y0)],
                             "area": float(cv2.contourArea(q)), "segmentation": [np.round(q, 1).ravel().tolist()], "iscrowd": 0, "attributes": at})
            notes = rc["images"][0].get("notes")
            if notes:
                pts = cv2.perspectiveTransform(np.float32([[nt["x"], nt["y"]] for nt in notes])[None], H)[0]
                notes = [dict(nt, x=float(p[0]), y=float(p[1])) for nt, p in zip(notes, pts) if 0 <= p[0] < w and 0 <= p[1] < h]
            extra = {"propagated_from": r, "homography_inliers": n, "inlier_ratio": round(ratio, 3)}
            c = coco(f, w, h, anns, notes, extra)
            os.makedirs(os.path.join(a.out, d), exist_ok=True)
            json.dump(c, open(os.path.join(a.out, d, os.path.splitext(f)[0] + ".json"), "w", encoding="utf-8"), ensure_ascii=False)
            add_merged(c, d, f, {"source": "propagated", "wall": wid[r]})
            imwrite(os.path.join(a.viz, d, os.path.splitext(f)[0] + ".jpg"), draw(tgt0, anns))
            rows.append((d, f, r, "ok", n, ratio, len(anns), cnt["high"], cnt["mid"], cnt["low"], cnt["out"]))
            print(f"[{d}] {f} <- {r}  inliers {n} ({ratio:.2f})  holds {len(anns)}  high {cnt['high']} mid {cnt['mid']} low {cnt['low']} out {cnt['out']}", flush=True)
    json.dump(merged, open(os.path.join(a.out, "field_1026_all.json"), "w", encoding="utf-8"), ensure_ascii=False)
    with open(os.path.join(a.out, "report.csv"), "w", encoding="utf-8-sig") as fh:
        fh.write("folder,image,from,status,inliers,inlier_ratio,holds,high,mid,low,out\n")
        for r in rows: fh.write(",".join(str(round(x, 3)) if isinstance(x, float) else str(x) for x in r) + "\n")
    st = collections.Counter(r[3] for r in rows); print("summary", dict(st), "images in merged", len(merged["images"]), "holds", len(merged["annotations"]))

if __name__ == "__main__":
    main()
