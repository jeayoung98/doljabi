"""사진 업로드 -> 홀드 외곽선 자동 검출 -> 바로 유형 라벨링 하는 로컬 웹 페이지 서버.
  C:/Users/SSAFY/miniforge3/envs/computer_vision/python.exe scripts/hold_labeler.py      # http://127.0.0.1:8766
외곽선: weights/holdvol_maskrcnn.pt (hold·volume Mask R-CNN). 빠진 홀드는 페이지에서 클릭하면 MobileSAM 이 외곽선을 만든다.
유형 제안(라벨 아님, 사람이 확인): Mask R-CNN volume -> 규칙 chip(rel_area<=0.3) -> 유형 분류기(holdcls_types_v3_053G01.pt) 순서. schema.json hold_type_rules 와 같음.
저장: data/raw/web_uploads/<이름>.jpg (EXIF 회전 반영한 사진), data/labels/web_labeler/<이름>.json (COCO, G05_104_types.json 과 같은 속성 이름).
  같은 이름 사진을 다시 올리면 저장된 라벨을 불러온다(이어서 하기).
"""
import argparse, json, os, re, sys, threading, time, urllib.parse, numpy as np, cv2, torch, torch.nn as nn, torchvision
from http.server import ThreadingHTTPServer, BaseHTTPRequestHandler

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, os.path.join(ROOT, "scripts"))
from holdcls_train import crop, to_tensor, prep
import holdvol_maskrcnn as hv

PAGE = os.path.join(ROOT, "scripts", "hold_labeler.html"); REVIEW_PAGE = os.path.join(ROOT, "scripts", "hold_reviewer.html")   # /review: 만든 JSON 다시 보고 고치기
NOTES_PAGE = os.path.join(ROOT, "scripts", "hold_notes.html")                                          # /notes: 노트 HTML(사진+점 메모) 보며 라벨링
UPLOADS = os.path.join(ROOT, "data", "raw", "web_uploads"); LABELS = os.path.join(ROOT, "data", "labels", "web_labeler")
REVIEW = os.path.join(ROOT, "data", "labels", "web_review")                                # 검토 페이지 자동 저장 (라벨링 페이지 저장본은 건드리지 않음)
PUBLIC = os.path.join(ROOT, "data", "public", "merged")                                    # scripts/public_merge.py 로 모은 공개 데이터 (/review 의 "공개 데이터")
PUBLIC_REVIEW = os.path.join(ROOT, "data", "labels", "public_review")                     # 공개 데이터 검토본 (web_review 와 섞지 않음)
CHIP_REL_AREA = 0.3

class Models:
    def __init__(self, a):
        self.dev = "cuda" if torch.cuda.is_available() else "cpu"; self.score = a.score; self.lock = threading.Lock()
        ck = torch.load(a.maskrcnn, map_location="cpu"); self.det = hv.build(False); self.det.load_state_dict(ck["state_dict"]); self.det.to(self.dev).eval()
        self.max_side = ck["max_side"]
        ck = torch.load(a.cls, map_location="cpu"); self.types = ck["classes"]
        self.cls = torchvision.models.resnet50(); self.cls.fc = nn.Linear(self.cls.fc.in_features, len(self.types))
        self.cls.load_state_dict(ck["state_dict"]); self.cls.to(self.dev).eval()
        from mobile_sam import sam_model_registry, SamPredictor
        sam = sam_model_registry["vit_t"](checkpoint=a.sam); sam.to(self.dev).eval(); self.sam = SamPredictor(sam); self.sam_name = None
        self.images = {}                                                    # name -> BGR (최근 것만 몇 장)

    def image(self, name):
        if name not in self.images:
            img = hv.imread(img_path(name))
            if img is None: raise FileNotFoundError(name)
            if len(self.images) >= 4: self.images.pop(next(iter(self.images)))
            self.images[name] = img
        return self.images[name]

    def classify(self, img, bboxes):
        if not bboxes: return []
        X = np.stack([crop(img, b) for b in bboxes])
        with torch.no_grad(): P = self.cls(prep(to_tensor(X, self.dev), False)).float().softmax(1).cpu().numpy()
        return P

    def detect(self, name):
        img0 = self.image(name)
        img, _ = hv.prep_sample(img0, [], self.max_side); s = img.shape[1] / img0.shape[1]
        with self.lock, torch.no_grad(): o = self.det([hv.to_t(img, self.dev)])[0]
        out, kept = [], []
        BI =torchvision.ops.box_iou(o["boxes"], o["boxes"]).cpu().numpy()
        for n, (l, v, mk) in enumerate(zip(o["labels"].cpu().numpy(), o["scores"].cpu().numpy(), (o["masks"][:, 0] > 0.5).cpu().numpy())):   # 점수 높은 순
            if v < self.score: continue
            # 같은 물체를 hold·volume 둘로 낸 것 -> 점수 높은 것만 (거의 같은 외곽선 두 개는 클릭으로 못 고름)
            if any(BI[n, k] > 0.5 and hv.mask_iou(mk, km) > 0.7 for k, km in kept): continue
            kept.append((n, mk)); p = mask_poly(mk, 1.5)
            if p is None: continue
            out.append({"poly": (p / s).round(1).tolist(), "det": "volume" if l == 2 else "hold", "score": round(float(v), 3)})
        for h in out: h["bbox"] = bbox(h["poly"]); h["area"] = poly_area(h["poly"])
        with self.lock: P = self.classify(img0, [h["bbox"] for h in out])
        med = float(np.median([h["area"] for h in out if h["det"] == "hold"] or [1]))
        for h, p in zip(out, P): suggest(h, p, self.types, med)
        return out

    def segment(self, name, x, y, med):
        img = self.image(name)
        with self.lock:
            if self.sam_name != name: self.sam.set_image(img[:, :, ::-1]); self.sam_name = name
            masks, scores, _ = self.sam.predict(point_coords=np.array([[x, y]], np.float32), point_labels=np.array([1]), multimask_output=True)
        H, W = img.shape[:2]; ok = [k for k in range(len(masks)) if masks[k].sum() < 0.05 * H * W]   # 벽 전체·큰 면은 빼고 점수 높은 것
        k = max(ok, key=lambda k: scores[k]) if ok else int(np.argmin([m.sum() for m in masks]))
        p = mask_poly(masks[k], 1.0)
        if p is None: return None
        h = {"poly": p.round(1).tolist(), "det": "sam", "score": round(float(scores[k]), 3)}; h["bbox"] = bbox(h["poly"]); h["area"] = poly_area(h["poly"])
        with self.lock: P = self.classify(img, [h["bbox"]])
        suggest(h, P[0], self.types, med or h["area"]); return h

def mask_poly(mk, eps):
    cs, _ = cv2.findContours(mk.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cs: return None
    p = cv2.approxPolyDP(max(cs, key=cv2.contourArea), eps, True).reshape(-1, 2).astype(np.float64)
    return p if len(p) >= 3 else None

def bbox(poly):
    p = np.array(poly); x0, y0 = p.min(0); x1, y1 = p.max(0); return [round(float(x0), 1), round(float(y0), 1), round(float(x1 - x0), 1), round(float(y1 - y0), 1)]

def poly_area(poly): return round(float(cv2.contourArea(np.array(poly, np.float32))), 1)

def suggest(h, p, types, med):
    """schema hold_type_rules 순서: Mask R-CNN volume -> 규칙 chip -> 분류기."""
    h["rel_area"] = round(h["area"] / max(med, 1), 2); top = np.argsort(-p)[:3]
    h["probs"] = [[types[k], round(float(p[k]), 3)] for k in top]
    if h["det"] == "volume": h["suggest"], h["suggest_by"] = "volume", "maskrcnn"
    elif h["rel_area"] <= CHIP_REL_AREA: h["suggest"], h["suggest_by"] = "chip", "rule"
    else: h["suggest"], h["suggest_by"] = types[top[0]], "model"

def img_path(name):
    f = os.path.join(UPLOADS, name)
    return f if os.path.isfile(f) else os.path.join(PUBLIC, "images", name)

def load_public():
    """merged.json -> {사진 이름: 사진 1장 COCO}."""
    f = os.path.join(PUBLIC, "merged.json")
    if not os.path.exists(f): return {}
    c = json.load(open(f, encoding="utf-8")); out = {}
    for im in c["images"]: out[im["file_name"]] = {"images": [{**im, "id": 1}], "annotations": [], "categories": c["categories"]}
    names = {im["id"]: im["file_name"] for im in c["images"]}
    for a in c["annotations"]: out[names[a["image_id"]]]["annotations"].append({**a, "image_id": 1})
    return out

def review_dir(name): return PUBLIC_REVIEW if name in H.PUB else REVIEW

def safe_name(n):
    stem = re.sub(r'[\\/:*?"<>|\s]+', "_", os.path.splitext(os.path.basename(n))[0]).strip("._") or "image"
    return stem + ".jpg"

def from_coco(c):
    """저장된 COCO -> 페이지 상태(이어서 하기)."""
    holds = []
    for x in c["annotations"]:
        at = x.get("attributes", {})
        holds.append({"poly": np.array(x["segmentation"][0]).reshape(-1, 2).tolist(), "bbox": x["bbox"], "area": x["area"],
                      "det": at.get("source", "hold"), "score": at.get("score", 0), "suggest": at.get("auto_type"), "suggest_by": at.get("auto_type_by"),
                      "probs": at.get("auto_type_probs", []), "rel_area": at.get("rule_rel_area"), "edited": at.get("edited", False),
                      "type": at.get("hold_type") if at.get("type_confirmed") else None})
    return holds

class H(BaseHTTPRequestHandler):
    M = None; PUB = {}

    def log_message(self, fmt, *args): pass

    def send(self, code, body, ctype="application/json; charset=utf-8"):
        if not isinstance(body, bytes): body = json.dumps(body, ensure_ascii=False).encode("utf-8")
        self.send_response(code); self.send_header("Content-Type", ctype); self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store"); self.end_headers(); self.wfile.write(body)

    def body(self): return self.rfile.read(int(self.headers.get("Content-Length", 0)))

    def do_GET(self):
        u = urllib.parse.urlparse(self.path); path = urllib.parse.unquote(u.path)
        if path in ("/", "/index.html"): return self.send(200, open(PAGE, "rb").read(), "text/html; charset=utf-8")
        if path in ("/review", "/review/"): return self.send(200, open(REVIEW_PAGE, "rb").read(), "text/html; charset=utf-8")
        if path in ("/notes", "/notes/"): return self.send(200, open(NOTES_PAGE, "rb").read(), "text/html; charset=utf-8")
        if path == "/api/public":                                          # 공개 데이터 목록 + 검토 진행
            out = []
            for n, c in self.PUB.items():
                f = os.path.join(PUBLIC_REVIEW, n[:-4] + ".json"); r = json.load(open(f, encoding="utf-8")) if os.path.exists(f) else None
                out.append({"name": n, "src": c["images"][0].get("src_dataset", ""), "n": len((r or c)["annotations"]),
                            "done": sum(1 for a in r["annotations"] if a.get("attributes", {}).get("type_confirmed")) if r else 0})
            return self.send(200, out)
        if path.startswith("/api/public/"):
            c = self.PUB.get(os.path.basename(path))
            return self.send(200, c) if c else self.send(404, {"error": "not found"})
        if path.startswith("/uploads/"):
            f = img_path(os.path.basename(path))
            if os.path.isfile(f): return self.send(200, open(f, "rb").read(), "image/jpeg")
        self.send(404, {"error": "not found"})

    def do_POST(self):
        u = urllib.parse.urlparse(self.path); q = dict(urllib.parse.parse_qsl(u.query)); t0 = time.time()
        try:
            if u.path == "/api/detect":                                     # body = 원본 파일 바이트
                name = safe_name(q.get("name", "image.jpg")); saved = os.path.join(LABELS, name[:-4] + ".json")
                img = cv2.imdecode(np.frombuffer(self.body(), np.uint8), cv2.IMREAD_COLOR)   # EXIF 회전 반영
                if img is None: return self.send(400, {"error": "사진을 읽지 못했습니다"})
                os.makedirs(UPLOADS, exist_ok=True); cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 95])[1].tofile(os.path.join(UPLOADS, name))
                self.M.images.pop(name, None); self.M.sam_name = None if self.M.sam_name == name else self.M.sam_name
                H_, W_ = img.shape[:2]
                if os.path.exists(saved):
                    c = json.load(open(saved, encoding="utf-8")); im = c["images"][0]
                    if (im["width"], im["height"]) == (W_, H_):
                        return self.send(200, {"name": name, "width": W_, "height": H_, "holds": from_coco(c), "restored": True})
            elif u.path == "/api/redetect":                                 # 저장된 라벨을 버리고 다시 검출 (사진은 이미 올라가 있음)
                name = safe_name(q["name"]); H_, W_ = self.M.image(name).shape[:2]
            if u.path in ("/api/detect", "/api/redetect"):
                holds = self.M.detect(name)
                print(f"detect {name} {W_}x{H_}: {len(holds)} ({time.time() - t0:.1f}s)", flush=True)
                return self.send(200, {"name": name, "width": W_, "height": H_, "holds": holds, "restored": False})
            if u.path == "/api/upload":                                     # 검토 페이지: 사진만 올림(검출 안 함). body 없으면 이미 올라간 사진 사용
                name = safe_name(q.get("name", "image.jpg")); f = os.path.join(UPLOADS, name); b = self.body()
                if b:
                    img = cv2.imdecode(np.frombuffer(b, np.uint8), cv2.IMREAD_COLOR)   # EXIF 회전 반영 (라벨링 페이지와 같은 좌표)
                    if img is None: return self.send(400, {"error": "사진을 읽지 못했습니다"})
                    os.makedirs(UPLOADS, exist_ok=True); cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 95])[1].tofile(f)
                    self.M.images.pop(name, None); self.M.sam_name = None if self.M.sam_name == name else self.M.sam_name
                elif not os.path.exists(img_path(name)): return self.send(404, {"error": f"{name} 사진이 서버에 없습니다. JSON 과 같이 사진도 골라 주세요"})
                H_, W_ = self.M.image(name).shape[:2]; rf = os.path.join(review_dir(name), name[:-4] + ".json")
                review = json.load(open(rf, encoding="utf-8")) if os.path.exists(rf) else None
                return self.send(200, {"name": name, "width": W_, "height": H_, "review": review,
                                       "review_time": time.strftime("%m/%d %H:%M", time.localtime(os.path.getmtime(rf))) if review else None})
            if u.path == "/api/segment":
                r = json.loads(self.body()); h = self.M.segment(safe_name(r["name"]), float(r["x"]), float(r["y"]), r.get("med"))
                return self.send(200, {"hold": h})
            if u.path == "/api/classify":                                   # 사람이 고친 외곽선으로 유형 제안 다시
                r = json.loads(self.body()); img = self.M.image(safe_name(r["name"]))
                h = {"bbox": r["bbox"], "area": r["area"], "det": r.get("det", "manual")}
                with self.M.lock: P = self.M.classify(img, [h["bbox"]])
                suggest(h, P[0], self.M.types, r.get("med") or h["area"])
                return self.send(200, {k: h[k] for k in ("suggest", "suggest_by", "probs", "rel_area")})
            if u.path == "/api/save":                                      # body = 사진 1장 COCO
                c = json.loads(self.body()); name = safe_name(c["images"][0]["file_name"]); d = review_dir(name) if q.get("dir") == "review" else LABELS
                os.makedirs(d, exist_ok=True); f = os.path.join(d, name[:-4] + ".json"); tmp = f + ".tmp"
                json.dump(c, open(tmp, "w", encoding="utf-8"), ensure_ascii=False); os.replace(tmp, f)
                return self.send(200, {"saved": os.path.relpath(f, ROOT).replace("\\", "/"), "n": len(c["annotations"])})
            self.send(404, {"error": "not found"})
        except Exception as e:
            import traceback; traceback.print_exc(); self.send(500, {"error": f"{type(e).__name__}: {e}"})

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--port", type=int, default=8766); ap.add_argument("--score", type=float, default=0.4)
    ap.add_argument("--maskrcnn", default=os.path.join(ROOT, "weights/holdvol_maskrcnn.pt")); ap.add_argument("--cls", default=os.path.join(ROOT, "weights/holdcls_types_v3_053G01.pt"))
    ap.add_argument("--sam", default=os.path.join(ROOT, "weights/mobile_sam.pt")); a = ap.parse_args()
    print("loading models ...", flush=True); H.M = Models(a); H.PUB = load_public(); print(f"public: {len(H.PUB)} images", flush=True)
    print(f"ready: http://127.0.0.1:{a.port}  (device {H.M.dev}, score>={a.score})", flush=True)
    ThreadingHTTPServer(("127.0.0.1", a.port), H).serve_forever()

if __name__ == "__main__":
    main()
