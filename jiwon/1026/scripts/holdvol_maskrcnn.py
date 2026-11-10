"""hold·volume 인스턴스 분할 (torchvision Mask R-CNN, COCO 사전학습에서 미세조정).
  학습: python scripts/holdvol_maskrcnn.py train --out weights/holdvol_maskrcnn.pt
  적용: python scripts/holdvol_maskrcnn.py apply --model weights/holdvol_maskrcnn.pt --viz out/holdvol [--out-coco data/labels/rule_preclass.json]
       --out-coco: hold 에 auto_volume / auto_volume_score 를 붙이고, hold 목록에 없던 모델 볼륨은 category 2(source=maskrcnn)로 추가
  검출: python scripts/holdvol_maskrcnn.py detect   (라벨 없는 Kaggle 원본 사진 -> unlabeled_detections.json, 준지도 학습 재료)
학습 데이터: Kaggle tomasslama 사람 라벨 19장(data/public/kaggle_hold_seg/coco_holds_volumes.json) + 우리 053(G04_053_v2.json).
  053 의 volume = category 2 도형 + 사람이 hold_type=volume 으로 확인한 hold. not_hold 는 뺀다. 053 은 --ours-repeat 번 반복.
적용: 우리 13장 전부. 평가 벽 G05 는 사람이 v3 퀴즈에서 volume 으로 확인한 hold 를 정답으로 볼륨 재현율을 잰다(목록에 없는 볼륨은 못 잼).
"""
import argparse, json, os, sys, collections, math, random, numpy as np, cv2, torch, torchvision
from torchvision.models.detection import maskrcnn_resnet50_fpn, MaskRCNN_ResNet50_FPN_Weights
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torchvision.models.detection.mask_rcnn import MaskRCNNPredictor

NAMES = {1: "hold", 2: "volume"}

def imread(p): return cv2.imdecode(np.fromfile(p, np.uint8), cv2.IMREAD_COLOR)   # EXIF 회전 반영, Windows 한글 경로 대응

def load_kaggle(root):
    c = json.load(open(os.path.join(root, "coco_holds_volumes.json"), encoding="utf-8")); by = collections.defaultdict(list)
    for a in c["annotations"]: by[a["image_id"]].append((a["category_id"], a["segmentation"][0]))
    return [(os.path.join(root, im["file_name"]), by[im["id"]]) for im in c["images"]]

def load_ours(coco, images, wall):
    c = json.load(open(coco, encoding="utf-8")); im = next(i for i in c["images"] if i["file_name"] == wall); out = []
    for a in c["annotations"]:
        if a["image_id"] != im["id"]: continue
        t = a.get("attributes", {}).get("hold_type")
        if t == "not_hold": continue
        cat = 2 if a["category_id"] == 2 or t == "volume" else 1 if a["category_id"] == 1 else None
        if cat: out.append((cat, max(a["segmentation"], key=len)))
    return [(os.path.join(images, wall), out)]

def target(img, anns, dev):
    H, W = img.shape[:2]; boxes, labels, masks = [], [], []
    for cat, seg in anns:
        p = np.array(seg, np.float32).reshape(-1, 2); m = np.zeros((H, W), np.uint8); cv2.fillPoly(m, [p.round().astype(np.int32)], 1)
        ys, xs = np.nonzero(m)
        if len(xs) < 4: continue
        boxes.append([xs.min(), ys.min(), xs.max() + 1, ys.max() + 1]); labels.append(cat); masks.append(m)
    return {"boxes": torch.tensor(boxes, dtype=torch.float32, device=dev), "labels": torch.tensor(labels, dtype=torch.int64, device=dev),
            "masks": torch.from_numpy(np.stack(masks)).to(dev)}

def to_t(img, dev): return torch.from_numpy(img[:, :, ::-1].copy()).permute(2, 0, 1).float().div(255).to(dev)

def build(pretrained=True):
    m = maskrcnn_resnet50_fpn(weights=MaskRCNN_ResNet50_FPN_Weights.COCO_V1 if pretrained else None, box_detections_per_img=300)
    m.roi_heads.box_predictor = FastRCNNPredictor(m.roi_heads.box_predictor.cls_score.in_features, 3)
    m.roi_heads.mask_predictor = MaskRCNNPredictor(256, 256, 3); return m

def prep_sample(img, anns, max_side):
    s = max_side / max(img.shape[:2])                                       # 큰 사진은 미리 줄여 메모리 절약
    if s < 1: img = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA); anns = [(c, [v * s for v in seg]) for c, seg in anns]
    return img, anns

def train(a):
    dev = "cuda"; random.seed(0); torch.manual_seed(0)
    data = load_kaggle(a.kaggle) + load_ours(a.ours, a.images, "G04_053_FD0.jpg") * a.ours_repeat
    cache = {}
    for p, anns in data:
        if p not in cache: cache[p] = prep_sample(imread(p), anns, a.max_side)
    n_vol = sum(c == 2 for p, anns in data[:len(data) - a.ours_repeat + 1] for c, _ in anns)
    print(f"train images {len(data)} (kaggle 19 + 053 x{a.ours_repeat}), unique volumes {n_vol}")
    m = build().to(dev); params = [q for q in m.parameters() if q.requires_grad]
    opt = torch.optim.SGD(params, lr=a.lr, momentum=0.9, weight_decay=1e-4); steps = a.epochs * len(data)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=steps, pct_start=0.1)
    m.train(); k = 0
    for ep in range(a.epochs):
        random.shuffle(data); tot = collections.Counter()
        for p, _ in data:
            img, anns = cache[p]
            if random.random() < 0.5: img = img[:, ::-1].copy(); anns = [(c, [img.shape[1] - v if i % 2 == 0 else v for i, v in enumerate(seg)]) for c, seg in anns]
            img = np.clip(img.astype(np.float32) * random.uniform(0.75, 1.25), 0, 255).astype(np.uint8)
            losses = m([to_t(img, dev)], [target(img, anns, dev)]); loss = sum(losses.values())
            opt.zero_grad(); loss.backward(); opt.step(); sch.step(); k += 1
            for n, v in losses.items(): tot[n] += v.item()
        print(f"epoch {ep + 1:2d}/{a.epochs}  " + "  ".join(f"{n.replace('loss_', '')} {v / len(data):.3f}" for n, v in tot.items()), flush=True)
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True); torch.save({"state_dict": m.state_dict(), "max_side": a.max_side}, a.out); print("saved", a.out)

def mask_iou(a, b): i = np.logical_and(a, b).sum(); return i / max(np.logical_or(a, b).sum(), 1)

def write_volumes(c, res, cover_thr=0.5):
    """hold 에 auto_volume(모델 볼륨이 hold 면적의 cover_thr 이상 덮음)·auto_volume_score 를 붙이고,
    어떤 hold 와도 겹치지 않는 모델 볼륨은 category 2 (source=maskrcnn) 로 새로 넣는다. 이전 실행이 넣은 것은 지우고 다시."""
    c["annotations"] = [x for x in c["annotations"] if x.get("attributes", {}).get("source") != "maskrcnn"]
    aid = max([x["id"] for x in c["annotations"]] + [0]) + 1; added = flagged = 0
    for im in c["images"]:
        lab, sc, M, s = res[im["file_name"]]; V = [(mk, v) for l, v, mk in zip(lab, sc, M) if l == 2]; H, W = M.shape[1:] if len(M) else (1, 1)
        used = [np.zeros((H, W), bool) for _ in V]
        for x in c["annotations"]:
            if x["image_id"] != im["id"]: continue
            g = np.zeros((H, W), np.uint8); cv2.fillPoly(g, [(np.array(max(x["segmentation"], key=len)).reshape(-1, 2) * s).round().astype(np.int32)], 1); g = g.astype(bool)
            cov = [(g & mk).sum() / max(g.sum(), 1) for mk, _ in V]; j = int(np.argmax(cov)) if cov else -1
            if j >= 0: used[j] |= g                                                    # hold 든 사람이 그린 볼륨(category 2)이든 이미 있는 도형
            if x["category_id"] != 1: continue
            hit = j >= 0 and cov[j] >= cover_thr; at = x.setdefault("attributes", {})
            at.update({"auto_volume": bool(hit), "auto_volume_score": round(float(V[j][1]), 3) if hit else 0.0}); flagged += hit
        for (mk, v), u in zip(V, used):
            if (mk & u).sum() / max(mk.sum(), 1) >= 0.3: continue                       # 이미 hold 로 있는 볼륨
            cs, _ = cv2.findContours(mk.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if not cs: continue
            p = cv2.approxPolyDP(max(cs, key=cv2.contourArea), 2.0, True).reshape(-1, 2) / s
            if len(p) < 3: continue
            x0, y0 = p.min(0); x1, y1 = p.max(0)
            c["annotations"].append({"id": aid, "image_id": im["id"], "category_id": 2, "bbox": [float(x0), float(y0), float(x1 - x0), float(y1 - y0)],
                                     "area": float(cv2.contourArea(p.astype(np.float32))), "segmentation": [p.ravel().astype(float).tolist()], "iscrowd": 0,
                                     "attributes": {"source": "maskrcnn", "auto_volume_score": round(float(v), 3)}}); aid += 1; added += 1
    return flagged, added

def apply(a):
    dev = "cuda"; ck = torch.load(a.model, map_location="cpu"); m = build(False); m.load_state_dict(ck["state_dict"]); m.to(dev).eval()
    c = json.load(open(a.coco, encoding="utf-8")); os.makedirs(a.viz, exist_ok=True); res = {}
    for im in c["images"]:
        img0 = imread(os.path.join(a.images, im["file_name"])); img, _ = prep_sample(img0, [], ck["max_side"]); s = img.shape[1] / img0.shape[1]
        with torch.no_grad(): o = m([to_t(img, dev)])[0]
        keep = o["scores"].cpu().numpy() >= a.score; lab = o["labels"].cpu().numpy()[keep]; sc = o["scores"].cpu().numpy()[keep]
        M = (o["masks"][keep, 0] > 0.5).cpu().numpy(); res[im["file_name"]] = (lab, sc, M, s)
        vis = img.copy(); t = max(1, round(2 * img.shape[1] / 1600))
        for l, v, mk in zip(lab, sc, M):
            cs, _ = cv2.findContours(mk.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if l == 2:
                ov = vis.copy(); ov[mk] = (0.5 * ov[mk] + 0.5 * np.array([255, 140, 0])).astype(np.uint8); vis = ov
                cv2.drawContours(vis, cs, -1, (255, 140, 0), 3 * t); x, y = cs[0].reshape(-1, 2).min(0) if cs else (0, 0)
                cv2.putText(vis, f"volume {v:.2f}", (int(x), max(14, int(y) - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.5 * t, (0, 0, 0), 3 * t); cv2.putText(vis, f"volume {v:.2f}", (int(x), max(14, int(y) - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.5 * t, (255, 200, 120), t)
            else: cv2.drawContours(vis, cs, -1, (0, 220, 0), t)
        cv2.imencode(".jpg", vis, [cv2.IMWRITE_JPEG_QUALITY, 85])[1].tofile(os.path.join(a.viz, im["file_name"]))
        print(f"{im['file_name']:20s} hold {int((lab == 1).sum()):3d}  volume {int((lab == 2).sum()):2d}")
    # G05: 사람이 volume 으로 확인한 hold 를 얼마나 volume 으로 잡았나
    if a.eval_coco:
        e = json.load(open(a.eval_coco, encoding="utf-8")); im = e["images"][0]; lab, sc, M, s = res[im["file_name"]]
        H, W = M.shape[1:] if len(M) else (int(im["height"] * s), int(im["width"] * s)); hit = tot = 0
        for x in e["annotations"]:
            at = x.get("attributes", {})
            if x["category_id"] != 1 or at.get("hold_type") != "volume" or at.get("type_confirmed") is False: continue
            g = np.zeros((H, W), np.uint8); cv2.fillPoly(g, [(np.array(max(x["segmentation"], key=len)).reshape(-1, 2) * s).round().astype(np.int32)], 1); tot += 1
            best = max([mask_iou(g.astype(bool), mk) for l, mk in zip(lab, M) if l == 2] or [0]); hit += best >= 0.5
        nv = int((lab == 2).sum())
        print(f"\nG05 human-confirmed volumes {tot}: found as volume (mask IoU>=0.5) {hit}  | model volumes on G05 {nv}")
    print("viz ->", a.viz)
    if a.out_coco:
        f, n = write_volumes(c, res); json.dump(c, open(a.out_coco, "w", encoding="utf-8"), ensure_ascii=False)
        print(f"wrote {a.out_coco}: holds with auto_volume {f}, new volume shapes (not in hold list) {n}")

def detect(a):
    """라벨 없는 사진 폴더들에서 hold/volume 을 찾아 COCO 로 저장(준지도 학습용 재료). 200장마다 저장하고, 다시 돌리면 이어서 한다."""
    dev = "cuda"; ck = torch.load(a.model, map_location="cpu"); m = build(False); m.load_state_dict(ck["state_dict"]); m.to(dev).eval()
    files = sorted(f"{d}/{f}" for d in a.dirs for f in os.listdir(os.path.join(a.root, d)) if f.lower().endswith((".jpg", ".jpeg", ".png")))
    c = json.load(open(a.out, encoding="utf-8")) if os.path.exists(a.out) else {"images": [], "annotations": [], "categories": [{"id": 1, "name": "hold"}, {"id": 2, "name": "volume"}]}
    done = {i["file_name"] for i in c["images"]}; aid = max([x["id"] for x in c["annotations"]] + [0]) + 1
    todo = [f for f in files if f not in done]; print(f"images {len(files)}, already {len(done)}, to do {len(todo)}", flush=True)
    for k, fn in enumerate(todo, 1):
        img0 = imread(os.path.join(a.root, fn))
        if img0 is None: continue
        img, _ = prep_sample(img0, [], ck["max_side"]); s = img.shape[1] / img0.shape[1]
        with torch.no_grad(): o = m([to_t(img, dev)])[0]
        iid = len(c["images"]) + 1; c["images"].append({"id": iid, "file_name": fn, "width": img0.shape[1], "height": img0.shape[0]})
        for l, v, mk in zip(o["labels"].cpu().numpy(), o["scores"].cpu().numpy(), (o["masks"][:, 0] > 0.5).cpu().numpy()):
            if v < a.score: continue
            cs, _ = cv2.findContours(mk.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if not cs: continue
            p = cv2.approxPolyDP(max(cs, key=cv2.contourArea), 1.5, True).reshape(-1, 2) / s
            if len(p) < 3: continue
            x0, y0 = p.min(0); x1, y1 = p.max(0)
            c["annotations"].append({"id": aid, "image_id": iid, "category_id": int(l), "bbox": [float(x0), float(y0), float(x1 - x0), float(y1 - y0)],
                                     "area": float(cv2.contourArea(p.astype(np.float32))), "segmentation": [p.ravel().astype(float).tolist()], "iscrowd": 0,
                                     "attributes": {"source": "maskrcnn", "score": round(float(v), 3)}}); aid += 1
        if k % 200 == 0 or k == len(todo):
            json.dump(c, open(a.out, "w", encoding="utf-8"), ensure_ascii=False)
            n = collections.Counter(x["category_id"] for x in c["annotations"]); print(f"{len(c['images'])}/{len(files)} images  hold {n[1]}  volume {n[2]}", flush=True)

def main():
    ap = argparse.ArgumentParser(); sp = ap.add_subparsers(dest="cmd", required=True)
    d = sp.add_parser("detect"); d.add_argument("--model", default="weights/holdvol_maskrcnn.pt"); d.add_argument("--root", default="data/public/kaggle_hold_seg")
    d.add_argument("--dirs", nargs="+", default=["bh", "bh-phone", "sm"]); d.add_argument("--score", type=float, default=0.5)
    d.add_argument("--out", default="data/public/kaggle_hold_seg/unlabeled_detections.json")
    t = sp.add_parser("train"); t.add_argument("--kaggle", default="data/public/kaggle_hold_seg"); t.add_argument("--ours", default="data/labels/G04_053_v2.json")
    t.add_argument("--images", default="data/raw/empty_walls"); t.add_argument("--ours-repeat", type=int, default=4); t.add_argument("--epochs", type=int, default=24)
    t.add_argument("--lr", type=float, default=0.005); t.add_argument("--max-side", type=int, default=1600); t.add_argument("--out", default="weights/holdvol_maskrcnn.pt")
    p = sp.add_parser("apply"); p.add_argument("--model", default="weights/holdvol_maskrcnn.pt"); p.add_argument("--coco", default="data/labels/rule_preclass.json")
    p.add_argument("--images", default="data/raw/empty_walls"); p.add_argument("--viz", default="out/holdvol"); p.add_argument("--score", type=float, default=0.5)
    p.add_argument("--eval-coco", default="data/labels/G05_104_types.json")
    p.add_argument("--out-coco", default=None, help="--coco 에 auto_volume 과 새 볼륨 도형을 넣어 저장 (보통 --coco 와 같은 파일)"); a = ap.parse_args()
    {"train": train, "apply": apply, "detect": detect}[a.cmd](a)

if __name__ == "__main__": main()
