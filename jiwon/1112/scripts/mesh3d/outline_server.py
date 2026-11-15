"""홀드 외곽선 확인·수정 도구 서버 (outline_tool.html). 예전 홀드 라벨러(scripts/hold_labeler.py)의 모델을 그대로 씀.
  C:/Users/SSAFY/miniforge3/envs/computer_vision/python.exe -X utf8 scripts/mesh3d/outline_server.py   # http://127.0.0.1:8776
- GET  /                      outline_tool.html (final 폴더 파일도 그대로 내줌: front_photo.jpg, front_outlines.json ...)
- POST /api/segment {u, v}    정면 사진 픽셀을 클릭 → MobileSAM 외곽선(픽셀) + 유형 제안
- POST /api/classify {poly}   외곽선(픽셀) → 유형 제안 (holdcls 분류기, 규칙: chip·volume)
- GET  /api/load              저장된 수정본 (outlines_<wall>.json)
- POST /api/save              수정본 저장 → out/mesh3d/bkred_1102/outlines_1102-01.json
- POST /api/rebuild           run_bkred_final.sh 를 백그라운드로 실행 (빌드 → 고해상도 → 외곽선 → zip)
- GET  /api/rebuild           실행 중인지 + 로그 끝부분
- GET  /match                 받은 3D(Tripo) 조각 ↔ 우리 홀드 짝 맞추기 (match_tool.html, 자료 tripo/match_*.jpg·json, 저장 tripo/pairs.json)
- GET  /3d                    3D 보기 + 문제 편집 (problem_viewer3d.html, 데이터 final/viewer3d.bin·json)
- POST /api/save_problems     3D 문제 편집 저장 {problems, problem_defs, problems_rev} (문제 소속·문제 목록만 바꿈)
문제 소속은 두 도구가 같이 쓰므로 problems_rev 로 맞춤: 저장할 때 rev 가 다르면(다른 도구가 먼저 바꿈) 서버 것을 지킴
"""
import argparse, json, os, shutil, subprocess, sys, threading, time, urllib.parse, mimetypes, numpy as np, cv2
from http.server import ThreadingHTTPServer, BaseHTTPRequestHandler

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
B = os.path.join(ROOT, "out", "mesh3d", "bkred_1102"); FINAL = os.path.join(B, "final"); SAVE = os.path.join(B, "outlines_1102-01.json")
LOG = os.path.join(B, "rebuild.log"); TOOL = os.path.join(ROOT, "scripts", "mesh3d", "outline_tool.html")
VIEW3D = os.path.join(ROOT, "scripts", "mesh3d", "problem_viewer3d.html"); SAVE_LOCK = threading.Lock(); PAINT = {"proc": None, "piece": None, "started": 0}
MATCH = os.path.join(ROOT, "scripts", "mesh3d", "match_tool.html"); TRIPO = os.path.normpath(os.path.join(B, "tripo")); PAIRS = os.path.join(TRIPO, "pairs.json")
SAVE3D = os.path.join(B, "outlines3d_1102-01.json"); LABELS3D = os.path.join(B, "relief_labels_1102-01.u16")   # 3D 위에 그린 외곽선 + 꼭짓점별 홀드 번호


def read_save():
    return json.load(open(SAVE, encoding="utf-8")) if os.path.exists(SAVE) else {"polygons": [], "types": []}


def write_save(d):
    tmp = SAVE + ".tmp"; json.dump(d, open(tmp, "w", encoding="utf-8"), ensure_ascii=False, indent=1); os.replace(tmp, SAVE)
M = None; REB = {"proc": None, "started": None}
import glob as _g                                                    # HEIC 타일 그리드를 읽으려면 최신 ffmpeg (conda 의 ffmpeg 는 512px 타일 하나만 읽음)
FFMPEG = (_g.glob(os.path.expanduser("~/AppData/Local/Microsoft/WinGet/Packages/Gyan.FFmpeg*/ffmpeg-*/bin/ffmpeg.exe")) or ["ffmpeg"])[-1]


def load_models(a):
    global M
    import hold_labeler as hl
    M = hl.Models(a); M.hl = hl; refresh_image()
    print("models ready on", M.dev, flush=True)


def refresh_image():
    img = cv2.imdecode(np.fromfile(os.path.join(FINAL, "front_photo.jpg"), np.uint8), cv2.IMREAD_COLOR)   # 한글 경로라 imread 대신
    M.images = {"front": img}; M.sam_name = None


class H(BaseHTTPRequestHandler):
    def log_message(self, *a): pass

    def send(self, code, body, ctype="application/json; charset=utf-8"):
        if not isinstance(body, (bytes, bytearray)): body = json.dumps(body, ensure_ascii=False).encode("utf-8")
        self.send_response(code); self.send_header("Content-Type", ctype); self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store"); self.end_headers(); self.wfile.write(body)

    def do_GET(self):
        path = urllib.parse.unquote(urllib.parse.urlparse(self.path).path)
        if path in ("/", "/index.html", "/outline_tool.html"): return self.send(200, open(TOOL, "rb").read(), "text/html; charset=utf-8")
        if path in ("/3d", "/3d/", "/problem_viewer3d.html"): return self.send(200, open(VIEW3D, "rb").read(), "text/html; charset=utf-8")
        if path in ("/match", "/match/"): return self.send(200, open(MATCH, "rb").read(), "text/html; charset=utf-8")   # 받은 3D(Tripo) 조각 ↔ 우리 홀드 짝 맞추기
        if path == "/api/apply_paint":                                      # 다시 자르기가 도는 중인지
            pr = PAINT["proc"]; run = bool(pr and pr.poll() is None); lg = os.path.join(TRIPO, "paint", "apply.log"); tail = open(lg, encoding="utf-8", errors="replace").read()[-400:] if os.path.exists(lg) else ""
            return self.send(200, {"running": run, "piece": PAINT["piece"], "code": None if (run or not pr) else pr.returncode, "sec": int(time.time() - PAINT["started"]) if pr else 0, "tail": tail})
        if path == "/api/load_pairs": return self.send(200, json.load(open(PAIRS, encoding="utf-8")) if os.path.exists(PAIRS) else {"pairs": None})
        if path.startswith("/tripo/"):
            f = os.path.normpath(os.path.join(TRIPO, path[len("/tripo/"):]))
            if f.startswith(TRIPO) and os.path.isfile(f): return self.send(200, open(f, "rb").read(), mimetypes.guess_type(f)[0] or "application/octet-stream")
            return self.send(404, {"error": "not found"})
        if path == "/api/load":
            return self.send(200, json.load(open(SAVE, encoding="utf-8")) if os.path.exists(SAVE) else {"polygons": [], "types": []})
        if path == "/api/load3d":
            return self.send(200, json.load(open(SAVE3D, encoding="utf-8")) if os.path.exists(SAVE3D) else {"ops": []})
        if path == "/api/rebuild":
            p = REB["proc"]; tail = open(LOG, encoding="utf-8", errors="replace").read()[-3000:] if os.path.exists(LOG) else ""
            return self.send(200, {"running": bool(p and p.poll() is None), "code": None if not p else p.poll(), "started": REB["started"], "log": tail,
                                   "models": M is not None})
        f = os.path.normpath(os.path.join(FINAL, path.lstrip("/")))
        if f.startswith(FINAL) and os.path.isfile(f):
            return self.send(200, open(f, "rb").read(), mimetypes.guess_type(f)[0] or "application/octet-stream")
        self.send(404, {"error": "not found"})

    def do_POST(self):
        u = urllib.parse.urlparse(self.path); path = u.path; q = dict(urllib.parse.parse_qsl(u.query))
        try:
            raw = self.rfile.read(int(self.headers.get("Content-Length", 0)))
            if path == "/api/ref_upload":                                    # 참고 사진 추가 (HEIC 포함) → ref_<이름>.jpg + refs.json
                import tempfile, re
                stem = re.sub(r"[^\w.-]", "_", os.path.splitext(os.path.basename(q.get("name", "photo")))[0])
                src = os.path.join(tempfile.mkdtemp(), "in" + os.path.splitext(q.get("name", ".jpg"))[1]); open(src, "wb").write(raw)
                heic = os.path.splitext(src)[1].lower() in (".heic", ".heif")
                img = None if heic else cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
                if img is None:                                              # HEIC 는 ffmpeg 로 (OpenCV 는 512px 미리보기만 읽음)
                    tmp = src + ".jpg"; subprocess.run([FFMPEG, "-loglevel", "error", "-y", "-i", src, "-q:v", "2", tmp], check=True, stdin=subprocess.DEVNULL)
                    img = cv2.imdecode(np.fromfile(tmp, np.uint8), cv2.IMREAD_COLOR)
                if img is None: return self.send(400, {"error": "사진을 읽지 못했습니다"})
                sc = min(1.0, 2400 / max(img.shape[:2])); img = cv2.resize(img, None, fx=sc, fy=sc, interpolation=cv2.INTER_AREA)
                ok, enc = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 90]); fn = f"ref_{stem}.jpg"
                for d in (B, FINAL):
                    enc.tofile(os.path.join(d, fn)); rf = os.path.join(d, "refs.json")
                    refs = json.load(open(rf, encoding="utf-8")) if os.path.exists(rf) else []
                    refs = [r for r in refs if r["file"] != fn] + [{"name": stem, "file": fn}]
                    json.dump(refs, open(rf, "w", encoding="utf-8"), ensure_ascii=False)
                return self.send(200, {"name": stem, "file": fn, "size": [img.shape[1], img.shape[0]]})
            body = json.loads(raw or b"{}")
            if path == "/api/save_paint":                                   # 조각 칠하기 도구 (paint.html): 꼭짓점별 부분 번호 → tripo/paint/paint_<조각>.json
                pc = int(q["piece"]); f = os.path.join(TRIPO, "paint", f"paint_{pc}.json"); tmp = f + ".tmp"; body["saved_at"] = time.strftime("%Y-%m-%dT%H:%M:%S")
                with SAVE_LOCK: json.dump(body, open(tmp, "w", encoding="utf-8")); os.replace(tmp, f)
                return self.send(200, {"saved": pc})
            if path == "/api/apply_paint":                                  # 칠한 대로 그 조각만 다시 잘라 벽 만들기 화면 자료에 반영 (ONLY_PIECES, 5~10분)
                if PAINT["proc"] and PAINT["proc"].poll() is None: return self.send(409, {"error": "이미 실행 중"})
                pc = int(q["piece"]); shutil.copy(PAIRS, os.path.join(TRIPO, "pairs_backup_paint_" + time.strftime("%m%d_%H%M%S") + ".json"))
                PAINT["proc"] = subprocess.Popen([sys.executable, "-X", "utf8", "-u", "scripts/mesh3d/tripo_candidates.py"], cwd=ROOT, stdout=open(os.path.join(TRIPO, "paint", "apply.log"), "w", encoding="utf-8"), stderr=subprocess.STDOUT, env={**os.environ, "PYTHONIOENCODING": "utf-8", "ONLY_PIECES": str(pc)})
                PAINT["piece"] = pc; PAINT["started"] = time.time(); return self.send(200, {"started": pc})
            if path == "/api/save":                                         # 외곽선 도구
                with SAVE_LOCK:
                    cur = read_save(); rev = cur.get("problems_rev", 0); stale = body.get("problems_rev") != rev
                    if stale: body["problems"] = cur.get("problems", [])        # 3D 쪽에서 먼저 바꾼 문제 소속은 지킴
                    elif body.get("problems") != cur.get("problems"): rev += 1
                    if "problem_defs" in cur: body["problem_defs"] = cur["problem_defs"]
                    body["problems_rev"] = rev; body["saved_at"] = time.strftime("%Y-%m-%dT%H:%M:%S"); write_save(body)
                return self.send(200, {"saved": os.path.relpath(SAVE, ROOT).replace("\\", "/"), "n": len(body.get("polygons", [])),
                                       "problems_rev": rev, "problems_stale": stale, "problems": body["problems"] if stale else None})
            if path == "/api/save_pairs":                                   # 짝 맞추기 도구
                body["saved_at"] = time.strftime("%Y-%m-%dT%H:%M:%S"); tmp = PAIRS + ".tmp"
                with SAVE_LOCK: json.dump(body, open(tmp, "w", encoding="utf-8"), ensure_ascii=False, indent=1); os.replace(tmp, PAIRS)
                return self.send(200, {"saved": len(body.get("pairs", []))})
            if path == "/api/save_relief":                                  # 3D 위에 그린 외곽선(ops) + 그 결과 꼭짓점별 홀드 번호
                import base64
                lb = base64.b64decode(body.pop("labels_b64", "") or "")
                try: cur_sig = json.load(open(os.path.join(FINAL, "viewer3d.json"), encoding="utf-8")).get("base_sig")
                except Exception: cur_sig = None
                stale = bool(cur_sig and body.get("base_sig") and body["base_sig"] != cur_sig)   # 화면이 예전 메시를 들고 있음 (그 사이 다시 내보냄): 번호는 안 받고 작업 기록만 받음 → 화면이 새로고침
                with SAVE_LOCK:
                    if "grips" not in body and os.path.exists(SAVE3D):        # 예전 화면(입구 기능 전)이 저장해도 그어 둔 입구는 지킴
                        try:
                            g_ = json.load(open(SAVE3D, encoding="utf-8")).get("grips")
                            if g_ is not None: body["grips"] = g_
                        except Exception: pass
                    if lb and not stale: open(LABELS3D + ".tmp", "wb").write(lb); os.replace(LABELS3D + ".tmp", LABELS3D)
                    body["saved_at"] = time.strftime("%Y-%m-%dT%H:%M:%S"); tmp = SAVE3D + ".tmp"
                    json.dump(body, open(tmp, "w", encoding="utf-8"), ensure_ascii=False, indent=1); os.replace(tmp, SAVE3D)
                return self.send(200, {"saved": len(body.get("ops", [])), "labels": len(lb) // 2, "stale": stale})
            if path == "/api/save_problems":                                # 3D 문제 편집
                with SAVE_LOCK:
                    cur = read_save(); rev = cur.get("problems_rev", 0)
                    if body.get("problems_rev") != rev:
                        return self.send(409, {"error": "다른 곳에서 먼저 바뀜", "problems_rev": rev, "problems": cur.get("problems", []),
                                               "problem_defs": cur.get("problem_defs")})
                    cur["problems"] = body["problems"]; cur["problem_defs"] = body["problem_defs"]; cur["problems_rev"] = rev + 1
                    cur["client_saved_at"] = int(time.time() * 1000); cur["saved_at"] = time.strftime("%Y-%m-%dT%H:%M:%S"); write_save(cur)
                return self.send(200, {"problems_rev": rev + 1, "n": len(body["problems"])})
            if path == "/api/rebuild":
                if REB["proc"] and REB["proc"].poll() is None: return self.send(409, {"error": "이미 실행 중"})
                bash = "C:/Program Files/Git/bin/bash.exe" if os.path.exists("C:/Program Files/Git/bin/bash.exe") else "bash"
                REB["proc"] = subprocess.Popen([bash, "scripts/mesh3d/run_bkred_final.sh"], cwd=ROOT, stdout=open(LOG, "w", encoding="utf-8"),
                                               stderr=subprocess.STDOUT, env={**os.environ, "PYTHONIOENCODING": "utf-8"})
                REB["started"] = time.strftime("%H:%M:%S"); return self.send(200, {"started": REB["started"]})
            if path == "/api/apply_problems":                                 # 문제 소속만 반영 (3D 안 건드림, 몇 초)
                if REB["proc"] and REB["proc"].poll() is None: return self.send(409, {"error": "다시 만들기가 도는 중이라 끝난 뒤에 해 주세요"})
                r = subprocess.run([sys.executable, "-X", "utf8", "scripts/mesh3d/apply_problems.py"], cwd=ROOT, capture_output=True, text=True, encoding="utf-8")
                log = r.stdout + r.stderr; code = r.returncode
                if code == 0 and os.path.exists(os.path.join(FINAL, "relief_mesh.npz")):   # 3D 화면 메시 기준으로 홀드 모양·직접 그린 홀드까지 sim 파일에
                    r2 = subprocess.run([sys.executable, "-X", "utf8", "scripts/mesh3d/apply_relief.py"], cwd=ROOT, capture_output=True, text=True, encoding="utf-8")
                    log = r2.stdout + r2.stderr if r2.returncode == 0 else log + "\n" + r2.stdout + r2.stderr; code = r2.returncode
                return self.send(200 if code == 0 else 500, {"log": log[-3000:], "code": code})
            if M is None: return self.send(503, {"error": "모델 불러오는 중"})
            if path == "/api/reload_image": refresh_image(); return self.send(200, {"ok": True})
            if path == "/api/segment":
                h = M.segment("front", float(body["u"]), float(body["v"]), float(body.get("med") or 0))
                return self.send(200, {"hold": h})
            if path == "/api/classify":
                poly = body["poly"]; h = {"poly": poly, "det": body.get("det", "hold")}
                h["bbox"] = M.hl.bbox(poly); h["area"] = M.hl.poly_area(poly)
                with M.lock: P = M.classify(M.images["front"], [h["bbox"]])
                M.hl.suggest(h, P[0], M.types, float(body.get("med") or h["area"]))
                return self.send(200, {"suggest": h["suggest"], "suggest_by": h["suggest_by"], "probs": h["probs"]})
            self.send(404, {"error": "not found"})
        except Exception as e:
            import traceback; traceback.print_exc(); self.send(500, {"error": f"{type(e).__name__}: {e}"})


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--port", type=int, default=8776); ap.add_argument("--score", type=float, default=0.4)
    ap.add_argument("--maskrcnn", default=os.path.join(ROOT, "weights/holdvol_maskrcnn.pt"))
    ap.add_argument("--cls", default=os.path.join(ROOT, "weights/holdcls_types_v3_053G01.pt"))
    ap.add_argument("--sam", default=os.path.join(ROOT, "weights/mobile_sam.pt")); a = ap.parse_args()
    threading.Thread(target=load_models, args=(a,), daemon=True).start()       # 페이지는 바로 열리고 모델은 뒤에서
    print(f"ready: http://127.0.0.1:{a.port}", flush=True)
    ThreadingHTTPServer(("127.0.0.1", a.port), H).serve_forever()


if __name__ == "__main__":
    main()
