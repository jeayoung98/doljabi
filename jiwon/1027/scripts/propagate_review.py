"""옮긴 라벨(propagate_labels.py 결과) 검수 페이지 서버.
  C:/Users/SSAFY/miniforge3/envs/computer_vision/python.exe scripts/propagate_review.py      # http://127.0.0.1:8767
검수 결과: data/labels/field_1026/review.json  {사진: {"status": "ok"|"reject", "bad": [홀드 id...]}}
검수 반영본: data/labels/field_1026/field_1026_reviewed.json  (정답 사진 + 'ok' 사진, 틀림 표시한 홀드 제외) - 저장할 때마다 새로 씀
"""
import argparse, json, os, sys, glob, threading, urllib.parse, numpy as np, cv2
from http.server import ThreadingHTTPServer, BaseHTTPRequestHandler

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, os.path.join(ROOT, "scripts"))
import propagate_labels as P

LAB = os.path.join(ROOT, "data", "labels", "field_1026"); PAGE = os.path.join(ROOT, "scripts", "propagate_review.html")
REVIEW = os.path.join(LAB, "review.json"); OUT = os.path.join(LAB, "field_1026_reviewed.json"); CACHE = os.path.join(ROOT, "out", "propagate", "_web")
IMG_SIDE = 2000; LOCK = threading.Lock()

def load():
    """정답 사진(rep)과 옮긴 사진 목록. key = '폴더/파일이름'."""
    where = {f: d for d in os.listdir(os.path.join(ROOT, P.ROOT)) if os.path.isdir(os.path.join(ROOT, P.ROOT, d))
             for f in os.listdir(os.path.join(ROOT, P.ROOT, d))}
    reps = {}
    for img, js in P.SRC.items():
        reps[img] = {"key": f"{where[img]}/{img}", "coco": json.load(open(os.path.join(LAB, js), encoding="utf-8"))}
    photos = []
    for p in sorted(glob.glob(os.path.join(LAB, "*", "*.json"))):
        d = os.path.basename(os.path.dirname(p))
        if d.startswith("src"): continue
        c = json.load(open(p, encoding="utf-8")); im = c["images"][0]
        photos.append({"key": f"{d}/{im['file_name']}", "folder": d, "coco": c, "rep": im["propagated_from"]})
    order = lambda x: (int("".join(ch for ch in x["folder"] if ch.isdigit()) or 0), x["key"])
    return reps, sorted(photos, key=order)

REPS, PHOTOS = load()

def slim(c):
    return [{"id": a["id"], "poly": a["segmentation"][0], "type": a["attributes"].get("hold_type"), "confirmed": bool(a["attributes"].get("type_confirmed")),
             "conf": a["attributes"].get("prop_conf"), "ncc": a["attributes"].get("prop_ncc"), "src": a["attributes"].get("prop_src_id")} for a in c["annotations"]]

def read_review(): return json.load(open(REVIEW, encoding="utf-8")) if os.path.exists(REVIEW) else {}

def export(rv):
    """정답 사진 + 'ok' 로 검수한 옮긴 사진(틀림 표시 홀드 제외)을 COCO 하나로."""
    wall = {}
    allc = os.path.join(LAB, "field_1026_all.json")
    if os.path.exists(allc):
        for im in json.load(open(allc, encoding="utf-8"))["images"]: wall[im["file_name"].split("/", 1)[1]] = im.get("wall")
    out = {"images": [], "annotations": [], "categories": None}
    def add(key, c, bad, src):
        iid = len(out["images"]) + 1; im = dict(c["images"][0], id=iid, file_name=f"{P.ROOT}/{key}", wall=wall.get(key), source=src)
        out["images"].append(im); out["categories"] = c["categories"]
        for a in c["annotations"]:
            if a["id"] in bad: continue
            out["annotations"].append(dict(a, id=len(out["annotations"]) + 1, image_id=iid))
    for r in REPS.values(): add(r["key"], r["coco"], set(), "field_verified")
    for p in PHOTOS:
        v = rv.get(p["key"])
        if v and v.get("status") == "ok": add(p["key"], p["coco"], set(v.get("bad", [])), "propagated_reviewed")
    json.dump(out, open(OUT, "w", encoding="utf-8"), ensure_ascii=False)
    return len(out["images"]), len(out["annotations"])

def small_jpg(key):
    os.makedirs(CACHE, exist_ok=True); cp = os.path.join(CACHE, key.replace("/", "__"))
    if not os.path.exists(cp):
        img = P.imread(os.path.join(ROOT, P.ROOT, key)); s = IMG_SIDE / max(img.shape[:2])
        cv2.imencode(".jpg", P.resize(img, s), [cv2.IMWRITE_JPEG_QUALITY, 85])[1].tofile(cp)
    return open(cp, "rb").read()

class H(BaseHTTPRequestHandler):
    def log_message(self, *a): pass
    def send(self, body, ctype="application/json; charset=utf-8", code=200):
        if isinstance(body, (dict, list)): body = json.dumps(body, ensure_ascii=False).encode("utf-8")
        self.send_response(code); self.send_header("Content-Type", ctype); self.send_header("Content-Length", str(len(body))); self.end_headers(); self.wfile.write(body)
    def do_GET(self):
        u = urllib.parse.urlparse(self.path); q = urllib.parse.parse_qs(u.query)
        if u.path == "/": return self.send(open(PAGE, "rb").read(), "text/html; charset=utf-8")
        if u.path == "/api/list":
            rv = read_review()
            return self.send({"photos": [{"key": p["key"], "folder": p["folder"], "rep": p["rep"], "w": p["coco"]["images"][0]["width"],
                                          "inliers": p["coco"]["images"][0].get("homography_inliers"), "holds": slim(p["coco"])} for p in PHOTOS],
                              "reps": {k: {"key": r["key"], "w": r["coco"]["images"][0]["width"], "holds": slim(r["coco"])} for k, r in REPS.items()},
                              "review": rv})
        if u.path == "/img":
            key = q["k"][0]
            if ".." in key or not key.lower().endswith(".jpg"): return self.send({"error": "bad"}, code=400)
            return self.send(small_jpg(key), "image/jpeg")
        self.send({"error": "not found"}, code=404)
    def do_POST(self):
        if self.path != "/api/save": return self.send({"error": "not found"}, code=404)
        d = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        with LOCK:
            rv = read_review()
            if d.get("status"): rv[d["key"]] = {"status": d["status"], "bad": sorted(set(d.get("bad", [])))}
            else: rv.pop(d["key"], None)
            json.dump(rv, open(REVIEW, "w", encoding="utf-8"), ensure_ascii=False, indent=1); n = export(rv)
        self.send({"ok": True, "exported_images": n[0], "exported_holds": n[1]})

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--port", type=int, default=8767); a = ap.parse_args()
    print(f"http://127.0.0.1:{a.port}  photos {len(PHOTOS)}", flush=True)
    ThreadingHTTPServer(("127.0.0.1", a.port), H).serve_forever()
