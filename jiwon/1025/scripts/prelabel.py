"""초벌 라벨 생성: 공개 YOLO(onnx) 박스 -> (선택) MobileSAM 외곽선 -> COCO json (CVAT import용).

사용:
  python scripts/prelabel.py --images data/raw/empty_walls --onnx weights/yolov8n-freeclimbs.onnx --out data/prelabel/empty_walls.json
  python scripts/prelabel.py ... --sam weights/mobile_sam.pt   # 외곽선까지
onnx 모델은 단일 클래스(hold) 공개 가중치(jwlarocque/yolov8n-freeclimbs-detect-2). AGPL이라 기준선·초벌 전용.
"""
import argparse, json, os, sys, glob
import numpy as np, cv2

def letterbox(img, size):
    h, w = img.shape[:2]; s = size / max(h, w)
    nh, nw = int(round(h * s)), int(round(w * s))
    r = cv2.resize(img, (nw, nh)); pad = np.full((size, size, 3), 114, np.uint8)
    pad[:nh, :nw] = r; return pad, s

def nms(boxes, scores, iou_thr):
    x1, y1, x2, y2 = boxes.T; areas = (x2 - x1) * (y2 - y1); order = scores.argsort()[::-1]; keep = []
    while order.size:
        i = order[0]; keep.append(i)
        xx1 = np.maximum(x1[i], x1[order[1:]]); yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]]); yy2 = np.minimum(y2[i], y2[order[1:]])
        inter = np.clip(xx2 - xx1, 0, None) * np.clip(yy2 - yy1, 0, None)
        iou = inter / (areas[i] + areas[order[1:]] - inter + 1e-9)
        order = order[1:][iou < iou_thr]
    return keep

def detect(sess, img, size, conf, iou):
    inp, s = letterbox(img, size)
    x = inp[:, :, ::-1].transpose(2, 0, 1)[None].astype(np.float32) / 255.0
    out = sess.run(None, {sess.get_inputs()[0].name: x})[0]
    out = out[0]; out = out.T if out.shape[0] < out.shape[1] else out   # (N, 4+nc)
    xywh, cls = out[:, :4], out[:, 4:]; score = cls.max(1); cid = cls.argmax(1)
    m = score >= conf; xywh, score, cid = xywh[m], score[m], cid[m]
    if not len(xywh): return np.zeros((0, 4)), np.zeros(0), np.zeros(0, int)
    xyxy = np.stack([xywh[:, 0] - xywh[:, 2] / 2, xywh[:, 1] - xywh[:, 3] / 2, xywh[:, 0] + xywh[:, 2] / 2, xywh[:, 1] + xywh[:, 3] / 2], 1) / s
    k = nms(xyxy, score, iou); return xyxy[k], score[k], cid[k]

def sam_polygons(predictor, img, boxes):
    predictor.set_image(img[:, :, ::-1]); polys = []
    for b in boxes:
        masks, _, _ = predictor.predict(box=b.astype(np.float32), multimask_output=False)
        m = masks[0].astype(np.uint8); x1, y1, x2, y2 = [int(round(v)) for v in b]
        crop = np.zeros_like(m); crop[max(y1,0):y2, max(x1,0):x2] = 1; m = m * crop
        cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not cs: polys.append(None); continue
        c = max(cs, key=cv2.contourArea); c = cv2.approxPolyDP(c, 1.5, True).reshape(-1, 2)
        polys.append(c.astype(float).ravel().tolist() if len(c) >= 3 else None)
    return polys

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--images", required=True); ap.add_argument("--onnx", required=True)
    ap.add_argument("--out", required=True); ap.add_argument("--sam", default=None); ap.add_argument("--size", type=int, default=2560)
    ap.add_argument("--conf", type=float, default=0.25); ap.add_argument("--iou", type=float, default=0.45); a = ap.parse_args()
    import onnxruntime as ort; sess = ort.InferenceSession(a.onnx, providers=["CPUExecutionProvider"])
    predictor = None
    if a.sam:
        import torch; from mobile_sam import sam_model_registry, SamPredictor
        sam = sam_model_registry["vit_t"](checkpoint=a.sam); sam.eval(); predictor = SamPredictor(sam)
    files = sorted(set(sum([glob.glob(os.path.join(a.images, e)) for e in ("*.jpg", "*.jpeg", "*.png", "*.JPG")], [])))  # Windows 는 대소문자 무시라 중복 제거
    coco = {"images": [], "annotations": [], "categories": [{"id": 1, "name": "hold"}, {"id": 2, "name": "volume"}, {"id": 3, "name": "tape"}, {"id": 4, "name": "other"}]}
    aid = 1
    for iid, f in enumerate(files, 1):
        img = cv2.imdecode(np.fromfile(f, np.uint8), cv2.IMREAD_COLOR)  # cv2.imread 는 Windows 한글 경로를 못 읽음
        if img is None: print("skip", f); continue
        h, w = img.shape[:2]; boxes, scores, _ = detect(sess, img, a.size, a.conf, a.iou)
        polys = sam_polygons(predictor, img, boxes) if predictor else [None] * len(boxes)
        coco["images"].append({"id": iid, "file_name": os.path.basename(f), "width": w, "height": h})
        for b, s, p in zip(boxes, scores, polys):
            x1, y1, x2, y2 = [float(v) for v in b]; bw, bh = x2 - x1, y2 - y1
            seg = [p] if p else [[x1, y1, x2, y1, x2, y2, x1, y2]]
            coco["annotations"].append({"id": aid, "image_id": iid, "category_id": 1, "bbox": [x1, y1, bw, bh], "area": bw * bh,
                "segmentation": seg, "iscrowd": 0, "score": float(s), "attributes": {"hold_type": "unknown", "dir_unknown": "false", "occluded": "false", "standable": "unknown"}})  # guide v2: unknown 은 사람이 보고 켠다
            aid += 1
        print(f"{os.path.basename(f)}: {len(boxes)} boxes" + (" +polys" if predictor else ""))
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True); json.dump(coco, open(a.out, "w"), ensure_ascii=False)
    print("wrote", a.out, len(coco["annotations"]), "annotations")

if __name__ == "__main__": main()
