"""hold_segment 결과의 홀드 덩어리를 원본 사진에 다시 투영해, 홀드마다 '가장 잘 보이는 사진' 크롭을 만든다.
사람이(또는 내가) 진짜 홀드인지, 그림자·테이프인지, 합쳐지거나 나뉘었는지 확인하는 용도.
결과: <seg>/crops.png (홀드별 크롭 + 투영한 점 윤곽)
"""
import argparse, json, os
import numpy as np
import cv2
from PIL import Image, ImageDraw, ImageFont
from hold_relief import qvec2rot

ap = argparse.ArgumentParser()
ap.add_argument("--seg", required=True); ap.add_argument("--sparse-txt", required=True)
ap.add_argument("--images", required=True); ap.add_argument("--cols", type=int, default=6)
ap.add_argument("--npz", default="holds_points.npz"); ap.add_argument("--json", default="holds.json", help="hold_lift 결과면 lift_points.npz / lift.json")
a = ap.parse_args()

cams = {}
for l in open(os.path.join(a.sparse_txt, "cameras.txt")):
    if l.startswith("#") or not l.strip(): continue
    t = l.split(); cams[t[0]] = (int(t[2]), int(t[3]), np.array(t[4:], float))
views = []
L = [l for l in open(os.path.join(a.sparse_txt, "images.txt")) if not l.startswith("#")]
for l in L[::2]:
    t = l.split(); views.append((t[9], qvec2rot(np.array(t[1:5], float)), np.array(t[5:8], float), cams[t[8]]))


def project(X, R, tv, cam):
    W, H, (fx, fy, cx, cy, k1, k2, p1, p2) = cam
    Xc = X @ R.T + tv; z = Xc[:, 2]
    x, y = Xc[:, 0] / z, Xc[:, 1] / z; r2 = x*x + y*y; rad = 1 + k1*r2 + k2*r2*r2
    u = fx * (x*rad + 2*p1*x*y + p2*(r2 + 2*x*x)) + cx; v = fy * (y*rad + p1*(r2 + 2*y*y) + 2*p2*x*y) + cy
    ok = (z > 0) & (u >= 0) & (v >= 0) & (u < W) & (v < H)
    return np.stack([u, v], 1), z, ok


D = np.load(os.path.join(a.seg, a.npz))
P = D["P"]; holds = json.load(open(os.path.join(a.seg, a.json), encoding="utf-8"))
T = 300; tiles = []
try: font = ImageFont.truetype("malgun.ttf", 22)
except OSError: font = ImageFont.load_default(20)
for h in holds:
    X = P[D["idx_" + h["id"]]]
    best = None
    for name, R, tv, cam in views:       # 점이 다 보이고, 화면에서 크게 보이는 사진
        uv, z, ok = project(X, R, tv, cam)
        if ok.mean() < 0.9: continue
        score = np.ptp(uv[ok], 0).max()
        if best is None or score > best[0]: best = (score, name, uv[ok])
    tile = Image.new("RGB", (T, T + 28), "white"); d = ImageDraw.Draw(tile)
    if best:
        _, name, uv = best
        img = Image.open(os.path.join(a.images, name)).convert("RGB")
        x0, y0 = uv.min(0); x1, y1 = uv.max(0); s = max(x1 - x0, y1 - y0) * 0.9 + 40
        cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
        box = [int(cx - s), int(cy - s), int(cx + s), int(cy + s)]
        crop = img.crop(box).resize((T, T))
        m = np.zeros((T, T), np.uint8)
        q = ((uv - [box[0], box[1]]) * T / (2 * s)).astype(int)
        q = q[(q[:, 0] >= 0) & (q[:, 1] >= 0) & (q[:, 0] < T) & (q[:, 1] < T)]
        m[q[:, 1], q[:, 0]] = 255; m = cv2.dilate(m, np.ones((7, 7), np.uint8))
        cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        arr = np.array(crop); cv2.drawContours(arr, cs, -1, (0, 255, 255), 2); crop = Image.fromarray(arr)
        tile.paste(crop, (0, 28))
    d.text((4, 2), f"{h['id']}  n{h['n']}  " + (f"h{h['max_h']:.2f}" if "max_h" in h else f"size{h['size']:.2f}"), fill="black", font=font)
    tiles.append(tile)
cols = a.cols; rows = (len(tiles) + cols - 1) // cols
sheet = Image.new("RGB", (cols * (T + 6), rows * (T + 34)), "white")
for i, t in enumerate(tiles): sheet.paste(t, ((i % cols) * (T + 6), (i // cols) * (T + 34)))
sheet.save(os.path.join(a.seg, "crops.png")); print("saved", len(tiles))
