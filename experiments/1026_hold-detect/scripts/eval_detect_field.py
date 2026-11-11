"""검출 모델을 우리 암장 검증셋(탑·번호표 벽) 사진으로 잰다 (11/05).

- 테스트셋(갈색띠·분홍노랑 벽) 사진은 읽지 않는다.
  개발 사진에 찍힌 테스트 벽·별도 벽 부분은 무시 영역으로 빼고, 그림에서도 회색으로 덮는다.
- 정밀도·재현율: 대표 사진 3장(201701·201622 탑, 211437(0) 번호표 벽), 사람이 검토한 라벨.
  - 정답: field_split.csv 의 use=dev 외곽선. hold_type=volume 은 volume, 나머지(다운홀드 포함)는 hold.
    (11/05 결정: 다운홀드도 검출에서는 홀드로 잡는다. 등반 때 잡으면 안 되는 홀드는 루트 단계에서 뺀다)
  - 무시 영역: use=exclude 중 오라벨이 아닌 것(테스트 벽·별도 벽·경계).
    그 벽의 라벨 없는 부분도 가리려고, 이유별로 외곽선들을 감싸는 볼록 껍질도 무시 영역에 넣는다.
    무시 영역에 절반 이상 들어간 예측은 세지 않는다. 오라벨(천장 조명)은 정답도 무시도 아니다.
  - 라벨이 빠진 홀드(라벨 때 뺀 다운홀드, 번호표 벽 TOP 5 등)를 잡으면 틀린 검출로 세어진다.
    → 정밀도는 실제보다 낮게 나온다. 그림으로 확인한다.
  - 볼륨은 홀드 정답 영역을 뺀 나머지끼리 비교한다(학습의 overlap_mask=True 와 같은 기준).
  - 매칭: 종류(hold/volume)별로 신뢰도 높은 예측부터, 아직 안 맞은 정답과 외곽선 IoU >= 0.5 면 맞힘.
    AP50 은 신뢰도 0.001 부터 전부, 정밀도·재현율은 신뢰도 >= 0.25(Ultralytics 기본) 기준.
  - 볼륨 위 홀드: 홀드 넓이의 절반 이상이 볼륨 정답 안에 있는 홀드.
- 재현율만: 근처 사진(같은 묶음, 자동 복사 라벨). 대표 사진에 없던 영역은 라벨이 없어 틀린 검출은 못 센다.
- 마스크는 가로세로 절반(2000x1500)으로 그려 비교한다.

결과: datasets/_cache/eval_detect/<이름>/report.txt, 대표 사진 그림
      (초록 맞힌 홀드, 파랑 맞힌 볼륨, 빨강 놓친 정답, 노랑 틀린 검출, 회색 무시 영역; 신뢰도 >= 0.25 기준)
실행: .venv\\Scripts\\python.exe scripts\\eval_detect_field.py [--weights ...best.pt] [--imgsz 640] [--long 1920] [--name 이름]
  --long 1920: 실제 입력(동작 모델 쪽 벽 사진, 긴 변 대부분 1920)과 같은 크기로 먼저 줄여서 잰다. 홀드 크기 조건이 실제와 비슷해진다.
"""
import argparse
import collections
import csv
import json
import os
import sys
import time

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from make_crop import FIELD_SPLIT, FIELD_SRC, longpath, read_image  # noqa: E402

ROOT = "C:/ssafy/ai"
S = 0.5                    # 마스크 비교 배율
CONF = 0.25
IOU_T = 0.5
CLS = ["hold", "volume"]
SIZE_BINS = [(0, 50), (50, 100), (100, 200), (200, 1e9)]   # 정답 홀드 크기 sqrt(넓이), 원본 픽셀


class M:
    """잘라 둔 마스크: 상자(x0, y0, x1, y1) + 그 안의 bool 배열."""

    def __init__(self, full=None, x0=0, y0=0, arr=None):
        if full is not None:
            ys, xs = np.nonzero(full)
            if len(xs) == 0:
                self.area = 0
                return
            x0, y0, x1, y1 = xs.min(), ys.min(), xs.max() + 1, ys.max() + 1
            arr = full[y0:y1, x0:x1]
        self.x0, self.y0, self.arr = int(x0), int(y0), arr
        self.x1, self.y1 = self.x0 + arr.shape[1], self.y0 + arr.shape[0]
        self.area = int(arr.sum())

    def minus(self, full):
        return M(x0=self.x0, y0=self.y0, arr=self.arr & ~full[self.y0:self.y1, self.x0:self.x1])

    def inside(self, full):
        return (self.arr & full[self.y0:self.y1, self.x0:self.x1]).sum() / max(self.area, 1)


def inter(a, b):
    x0, y0, x1, y1 = max(a.x0, b.x0), max(a.y0, b.y0), min(a.x1, b.x1), min(a.y1, b.y1)
    if x1 <= x0 or y1 <= y0 or a.area == 0 or b.area == 0:
        return 0
    return int((a.arr[y0 - a.y0:y1 - a.y0, x0 - a.x0:x1 - a.x0] & b.arr[y0 - b.y0:y1 - b.y0, x0 - b.x0:x1 - b.x0]).sum())


def iou(a, b):
    i = inter(a, b)
    return i / (a.area + b.area - i) if i else 0.0


def raster(polys, shape):
    m = np.zeros(shape, np.uint8)
    for p in polys:
        pts = np.round(np.asarray(p, np.float32).reshape(-1, 2) * S).astype(np.int32)
        if len(pts) >= 3:
            cv2.fillPoly(m, [pts], 1)
    return m.astype(bool)


def mask_of(polys, shape):
    """외곽선들(원본 좌표) → 그 상자만큼만 그린 M. 사진 전체 크기로 그리는 것보다 훨씬 빠르다."""
    pts = [np.round(np.asarray(p, np.float32).reshape(-1, 2) * S).astype(np.int32) for p in polys]
    pts = [q for q in pts if len(q) >= 3]
    if not pts:
        return M(full=np.zeros((1, 1), bool))
    allp = np.concatenate(pts)
    x0, y0 = max(int(allp[:, 0].min()), 0), max(int(allp[:, 1].min()), 0)
    x1, y1 = min(int(allp[:, 0].max()) + 1, shape[1]), min(int(allp[:, 1].max()) + 1, shape[0])
    if x1 <= x0 or y1 <= y0:
        return M(full=np.zeros((1, 1), bool))
    arr = np.zeros((y1 - y0, x1 - x0), np.uint8)
    cv2.fillPoly(arr, [q - [x0, y0] for q in pts], 1)
    return M(x0=x0, y0=y0, arr=arr.astype(bool))


def coco_polys(a):
    return [s for s in a["segmentation"] if len(s) >= 6]


def load_field():
    split = {int(r["ann_id"]): r for r in csv.DictReader(open(FIELD_SPLIT, encoding="utf-8-sig"))}
    rv = json.load(open(os.path.join(FIELD_SRC, "field_1026_reviewed.json"), encoding="utf-8"))
    al = json.load(open(os.path.join(FIELD_SRC, "field_1026_all.json"), encoding="utf-8"))

    def path(im):
        return os.path.join(FIELD_SRC, f"{im['file_name'].split('/')[1]} (1)", os.path.basename(im["file_name"]))
    reps = {}
    for im in rv["images"]:
        anns = [a for a in rv["annotations"] if a["image_id"] == im["id"]]
        if {split[a["id"]]["photo_split"] for a in anns} != {"dev"}:
            continue                                   # 테스트 대표 사진은 읽지 않는다
        reps[path(im)] = [(a, split[a["id"]]) for a in anns]
    dev_groups = {os.path.basename(os.path.dirname(p)) for p in reps}
    first_id = {}
    rep_name = {im["id"]: os.path.basename(im["file_name"]) for im in rv["images"]}
    for a in rv["annotations"]:
        n = rep_name[a["image_id"]]
        first_id[n] = min(first_id.get(n, a["id"]), a["id"])
    near = collections.defaultdict(list)
    al_img = {im["id"]: im for im in al["images"]}
    for a in al["annotations"]:
        at = a["attributes"]
        if "prop_src_id" not in at:
            continue
        im = al_img[a["image_id"]]
        p = path(im)
        if os.path.basename(os.path.dirname(p)) not in dev_groups:
            continue
        s = split[first_id[at["propagated_from"]] + at["prop_src_id"] - 1]
        if s["use"] == "dev":
            near[p].append((a, s))
    return reps, near


def predict(model, img, imgsz, shape, long_side=None):
    """예측 마스크를 비교 해상도(shape)의 M 으로. masks.xy(외곽선)는 떨어진 조각을 선으로 이어 붙여서 쓰지 않고,
    모델 입력 크기의 마스크(masks.data)를 상자 부분만 잘라 늘린다.
    long_side: 사진을 먼저 긴 변 이 크기로 줄여서 넣는다(실제 입력 크기 흉내). 결과는 원본 좌표로 되돌린다."""
    f = 1.0
    if long_side and max(img.shape[:2]) > long_side:
        f = long_side / max(img.shape[:2])
        img = cv2.resize(img, (round(img.shape[1] * f), round(img.shape[0] * f)), interpolation=cv2.INTER_AREA)
    r = model.predict(img, imgsz=imgsz, conf=0.001, iou=0.7, max_det=1000, verbose=False)[0]
    out = []
    if r.masks is None:
        return out
    md = r.masks.data                                   # N x h x w (모델 입력 크기, 레터박스 포함)
    h_in, w_in = md.shape[1:]
    H, W = img.shape[:2]
    g = min(h_in / H, w_in / W)
    px, py = (w_in - round(W * g)) / 2, (h_in - round(H * g)) / 2
    xyxy = r.boxes.xyxy.cpu().numpy()
    confs = r.boxes.conf.cpu().numpy()
    clss = r.boxes.cls.cpu().numpy().astype(int)
    for i in range(len(confs)):
        x0, y0, x1, y1 = xyxy[i]                          # 넣은 사진 좌표
        tx0, ty0 = max(int(np.floor(x0 / f * S)), 0), max(int(np.floor(y0 / f * S)), 0)
        tx1, ty1 = min(int(np.ceil(x1 / f * S)), shape[1]), min(int(np.ceil(y1 / f * S)), shape[0])
        mx0, my0 = max(int(np.floor(x0 * g + px)), 0), max(int(np.floor(y0 * g + py)), 0)
        mx1, my1 = min(int(np.ceil(x1 * g + px)), w_in), min(int(np.ceil(y1 * g + py)), h_in)
        if tx1 <= tx0 or ty1 <= ty0 or mx1 <= mx0 or my1 <= my0:
            continue
        crop = md[i, my0:my1, mx0:mx1].float().cpu().numpy()
        arr = cv2.resize(crop, (tx1 - tx0, ty1 - ty0), interpolation=cv2.INTER_LINEAR) > 0.5
        m = M(x0=tx0, y0=ty0, arr=arr)
        if m.area:
            out.append((float(confs[i]), int(clss[i]), m))
    return out


def evaluate_photo(img_shape, gt, preds, ignore_full, hold_full):
    """gt: [(cls, M 원래, M 비교용, sqrt넓이 원본px, 볼륨위)], preds: [(conf, cls, M 원래)] → 기록."""
    rec = {"pred": [], "gt_hit": [False] * len(gt), "gt_hit_any": [False] * len(gt)}
    for k in range(2):
        g_idx = [i for i, g in enumerate(gt) if g[0] == k]
        used = set()
        order = sorted([j for j, p in enumerate(preds) if p[1] == k], key=lambda j: -preds[j][0])
        for j in order:
            c, _, pm = preds[j]
            pmc = pm.minus(hold_full) if k == 1 else pm
            best, bi = 0.0, -1
            for i in g_idx:
                if i in used:
                    continue
                v = iou(pmc, gt[i][2])
                if v > best:
                    best, bi = v, i
            if best >= IOU_T:
                used.add(bi)
                rec["pred"].append((k, c, "tp", j))
                if c >= CONF:
                    rec["gt_hit"][bi] = True
            elif ignore_full is not None and pm.inside(ignore_full) >= 0.5:
                rec["pred"].append((k, c, "ignore", j))
            else:
                rec["pred"].append((k, c, "fp", j))
    for i, g in enumerate(gt):                       # 종류 상관없이 잡혔는지
        rec["gt_hit_any"][i] = any(p[0] >= CONF and iou(p[2], g[1]) >= IOU_T for p in preds)
    return rec


def ap(confs_tp, n_gt):
    if n_gt == 0 or not confs_tp:
        return float("nan")
    s = sorted(confs_tp, key=lambda t: -t[0])
    tp = np.cumsum([t[1] for t in s])
    fp = np.cumsum([1 - t[1] for t in s])
    rec, prec = tp / n_gt, tp / np.maximum(tp + fp, 1)
    mrec = np.concatenate([[0], rec, [rec[-1]]])
    mpre = np.concatenate([[1], prec, [0]])
    mpre = np.maximum.accumulate(mpre[::-1])[::-1]
    idx = np.where(mrec[1:] != mrec[:-1])[0]
    return float(np.sum((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1]))


def build_gt(anns, shape, use_ignore):
    holds, vols, ign = [], [], collections.defaultdict(list)
    for a, s in anns:
        polys = coco_polys(a)
        if not polys:
            continue
        if s["use"] == "dev":
            (vols if s["hold_type"] == "volume" else holds).append(polys)
        elif use_ignore and s["use"] == "exclude" and not s["reason"].startswith("오라벨"):
            ign[s["reason"].split(":")[0]].append(polys)
    hold_full = raster([p for ps in holds for p in ps], shape)
    vol_raw = [raster(ps, shape) for ps in vols]
    gt = []
    for ps in holds:
        m = mask_of(ps, shape)
        if m.area:
            on_vol = any(m.inside(v) >= 0.5 for v in vol_raw)
            gt.append((0, m, m, np.sqrt(m.area) / S, on_vol))
    for v in vol_raw:
        m = M(v)
        if m.area:
            mc = m.minus(hold_full)
            gt.append((1, m, mc, np.sqrt(m.area) / S, False))
    ignore_full = None
    if use_ignore and ign:
        ignore_full = np.zeros(shape, np.uint8)
        for reason, plist in ign.items():
            pts = np.concatenate([np.asarray(p, np.float32).reshape(-1, 2) for ps in plist for p in ps]) * S
            hull = cv2.convexHull(np.round(pts).astype(np.int32))
            cv2.fillPoly(ignore_full, [hull], 1)
            for ps in plist:
                for p in ps:
                    cv2.fillPoly(ignore_full, [np.round(np.asarray(p, np.float32).reshape(-1, 2) * S).astype(np.int32)], 1)
        ignore_full = ignore_full.astype(bool)
    return gt, hold_full, ignore_full


def draw(img, gt, preds, rec, ignore_full, out):
    small = cv2.resize(img, (int(img.shape[1] * S), int(img.shape[0] * S)), interpolation=cv2.INTER_AREA)
    if ignore_full is not None:
        small[ignore_full] = (0.15 * small[ignore_full] + 0.85 * 128).astype(np.uint8)

    def contour(m, color, th):
        full = np.zeros(small.shape[:2], np.uint8)
        full[m.y0:m.y1, m.x0:m.x1] = m.arr
        cs, _ = cv2.findContours(full, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(small, cs, -1, color, th)
    for k, c, kind, j in rec["pred"]:
        if kind == "fp" and c >= CONF:
            contour(preds[j][2], (0, 230, 255), 2)
    for i, g in enumerate(gt):
        color = ((0, 200, 0) if g[0] == 0 else (255, 120, 0)) if rec["gt_hit"][i] else (0, 0, 255)
        contour(g[1], color, 3 if g[0] == 1 else 2)
    cv2.putText(small, "green hold ok / blue volume ok / red missed / yellow false det / gray ignored",
                (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 3)
    ok, buf = cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, 88])
    buf.tofile(longpath(out))


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap_ = argparse.ArgumentParser()
    ap_.add_argument("--weights", default=f"{ROOT}/runs/detect_v1_640/weights/best.pt")
    ap_.add_argument("--imgsz", type=int, default=640)
    ap_.add_argument("--name", default=None)
    ap_.add_argument("--long", type=int, default=None, help="사진을 긴 변 이 크기로 줄여서 넣는다(실제 입력은 대부분 1920)")
    args = ap_.parse_args()
    name = args.name or (f"{os.path.basename(os.path.dirname(os.path.dirname(args.weights)))}_im{args.imgsz}"
                         + (f"_long{args.long}" if args.long else ""))
    out_dir = f"{ROOT}/datasets/_cache/eval_detect/{name}"
    os.makedirs(out_dir, exist_ok=True)
    from ultralytics import YOLO
    model = YOLO(args.weights)
    reps, near = load_field()
    log = []

    def say(*a):
        s = " ".join(str(x) for x in a)
        print(s, flush=True)
        log.append(s)
    say(f"[검출 평가] 모델 {args.weights}, 입력 {args.imgsz}, 사진 긴 변 {args.long or '원본(4000)'}, 대표 사진 {len(reps)}장(검증셋 탑·번호표 벽), 근처 사진 {len(near)}장")
    t0 = time.time()

    # 대표 사진: 정밀도·재현율
    pool = {0: [], 1: []}
    n_gt = collections.Counter()
    gt_rows = []                      # (사진, cls, 크기, 볼륨위, 맞힘, 종류무관 맞힘)
    fp_hi = collections.Counter()
    fp_cat = collections.Counter()
    per_photo = []
    for p, anns in sorted(reps.items()):
        img = read_image(p)
        shape = (int(img.shape[0] * S), int(img.shape[1] * S))
        gt, hold_full, ignore_full = build_gt(anns, shape, True)
        preds = predict(model, img, args.imgsz, shape, args.long)
        rec = evaluate_photo(shape, gt, preds, ignore_full, hold_full)
        for k, c, kind, j in rec["pred"]:
            if kind != "ignore":
                pool[k].append((c, kind == "tp"))
            if kind == "fp" and c >= CONF:
                fp_hi[k] += 1
        for i, g in enumerate(gt):
            n_gt[g[0]] += 1
            gt_rows.append((os.path.basename(p), g[0], g[3], g[4], rec["gt_hit"][i], rec["gt_hit_any"][i]))
        # 틀린 검출 대략 나누기(자동, 눈으로 본 것과 맞춰 볼 것):
        #   벽 밖 = 정답 외곽선 전체를 감싼 볼록 껍질 밖(천장·뒤쪽 벽·사람 등)
        #   정답과 겹침 = 예측 넓이의 30% 이상이 어떤 정답과 겹침(중복, 홀드↔볼륨 헷갈림, 외곽선이 크게 어긋남)
        #   회색 = 벽 위, 채도 평균 < 45 (라벨 때 뺀 다운홀드일 가능성. 다운홀드는 대부분 회색 작은 홀드)
        #   벽 위 기타 = 번호표·라벨 빠진 색 홀드 등
        small = cv2.resize(img, (shape[1], shape[0]), interpolation=cv2.INTER_AREA)
        sat = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)[:, :, 1]
        allpts = np.concatenate([np.round(np.asarray(p, np.float32).reshape(-1, 2) * S).astype(np.int32)
                                 for a, s in anns if s["use"] == "dev" for p in coco_polys(a)])
        wall = np.zeros(shape, np.uint8)
        cv2.fillPoly(wall, [cv2.convexHull(allpts)], 1)
        wall = wall.astype(bool)
        for k, c, kind, j in rec["pred"]:
            if kind != "fp" or c < CONF:
                continue
            pm = preds[j][2]
            if pm.inside(wall) < 0.5:
                cat = "벽 밖"
            elif any(inter(pm, g[1]) >= 0.3 * pm.area for g in gt):
                cat = "정답과 겹침"
            elif sat[pm.y0:pm.y1, pm.x0:pm.x1][pm.arr].mean() < 45:
                cat = "회색"
            else:
                cat = "벽 위 기타"
            fp_cat[(k, cat)] += 1
        tp_ph = collections.Counter(k for k, c, kind, j in rec["pred"] if kind == "tp" and c >= CONF)
        fp_ph = collections.Counter(k for k, c, kind, j in rec["pred"] if kind == "fp" and c >= CONF)
        per_photo.append((os.path.basename(p), {k: (tp_ph[k], sum(1 for g in gt if g[0] == k), fp_ph[k]) for k in (0, 1)}))
        draw(img, gt, preds, rec, ignore_full, os.path.join(out_dir, os.path.splitext(os.path.basename(p))[0] + ".jpg"))

    say("\n== 대표 사진 3장 (사람이 검토한 라벨) ==")
    for k in (0, 1):
        hits = [r for r in gt_rows if r[1] == k]
        tp = sum(r[4] for r in hits)
        fp = fp_hi[k]
        P = tp / max(tp + fp, 1)
        R = tp / max(len(hits), 1)
        say(f"{CLS[k]}: 정답 {len(hits)}개, AP50 {ap(pool[k], n_gt[k]):.3f} | 신뢰도>={CONF}: 맞힘 {tp}, 놓침 {len(hits) - tp}, "
            f"틀린 검출 {fp} → 재현율 {R * 100:.1f}%, 정밀도 {P * 100:.1f}%, F1 {2 * P * R / max(P + R, 1e-9):.3f}")
        say(f"   종류 상관없이 잡힌 정답(홀드↔볼륨 헷갈림 포함): {sum(r[5] for r in hits)}/{len(hits)}")
    for ph, d in per_photo:
        say(f"  {ph}: " + ", ".join(f"{CLS[k]} 맞힘 {d[k][0]}/{d[k][1]} 틀린 검출 {d[k][2]}" for k in (0, 1)))
    say("틀린 검출 대략 나누기(자동): " + "; ".join(
        f"{CLS[k]} " + ", ".join(f"{cat} {fp_cat[(k, cat)]}" for cat in ("벽 밖", "정답과 겹침", "회색", "벽 위 기타"))
        for k in (0, 1)))
    hv = [r for r in gt_rows if r[1] == 0 and r[3]]
    say(f"볼륨 위 홀드: {sum(r[4] for r in hv)}/{len(hv)} 맞힘")
    say("홀드 크기별 재현율 (크기 = sqrt(넓이), 원본 4000x3000 픽셀. 입력 640 이면 1/6.25 로 줄어든다):")
    for lo, hi in SIZE_BINS:
        b = [r for r in gt_rows if r[1] == 0 and lo <= r[2] < hi]
        if b:
            say(f"  {lo:.0f}~{hi if hi < 1e8 else '':>3}px: {sum(r[4] for r in b)}/{len(b)} ({sum(r[4] for r in b) / len(b) * 100:.0f}%)")

    # 근처 사진: 재현율만
    say(f"\n== 근처 사진 {len(near)}장 (자동 복사 라벨, 재현율만) ==")
    nrows = []
    for p, anns in sorted(near.items()):
        img = read_image(p)
        shape = (int(img.shape[0] * S), int(img.shape[1] * S))
        gt, hold_full, _ = build_gt(anns, shape, False)
        preds = predict(model, img, args.imgsz, shape, args.long)
        rec = evaluate_photo(shape, gt, preds, None, hold_full)
        for i, g in enumerate(gt):
            nrows.append((g[0], g[3], g[4], rec["gt_hit"][i]))
    for k in (0, 1):
        b = [r for r in nrows if r[0] == k]
        if b:
            say(f"{CLS[k]}: {sum(r[3] for r in b)}/{len(b)} ({sum(r[3] for r in b) / len(b) * 100:.1f}%)")
    hv = [r for r in nrows if r[0] == 0 and r[2]]
    if hv:
        say(f"볼륨 위 홀드: {sum(r[3] for r in hv)}/{len(hv)}")
    for lo, hi in SIZE_BINS:
        b = [r for r in nrows if r[0] == 0 and lo <= r[1] < hi]
        if b:
            say(f"  홀드 {lo:.0f}~{hi if hi < 1e8 else '':>3}px: {sum(r[3] for r in b)}/{len(b)} ({sum(r[3] for r in b) / len(b) * 100:.0f}%)")
    say(f"\n{time.time() - t0:.0f}초. 그림: {out_dir}")
    with open(os.path.join(out_dir, "report.txt"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(log))


if __name__ == "__main__":
    main()
