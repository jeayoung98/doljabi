"""결과 JSON + 라벨 JSON + 사진 -> 전달용 그림 2장
  전체.jpg   : 사진 전체에 홀드 외곽선·번호·쓰는 부분(빨강 마찰면, 보라 걸림면), 제외 홀드는 회색
  홀드별.png : 홀드마다 크롭 + 8방향 pull/push(홀드 능력) 원형 그래프 + 숫자
  python scripts/force_dir/layers_figures.py <결과 json> <라벨 json> <사진> <출력 폴더>"""
import json, math, os, sys
import cv2, numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
plt.rcParams["font.family"] = "Malgun Gothic"; plt.rcParams["axes.unicode_minus"] = False

res_p, lab_p, img_p, out = sys.argv[1:5]; os.makedirs(out, exist_ok=True)
R = json.load(open(res_p, encoding="utf-8")); L = json.load(open(lab_p, encoding="utf-8"))
img = cv2.imdecode(np.fromfile(img_p, np.uint8), cv2.IMREAD_COLOR)
DIR = ["D", "DL", "L", "UL", "U", "UR", "R", "DR"]; KCOL = {"마찰면": (53, 57, 229), "걸림면": (170, 36, 142)}   # BGR
res = {h["id"]: h for h in R["holds"]}; ann = {a["id"]: a for a in L["annotations"]}
LABEL_SHIFT = json.loads(os.environ.get("LABEL_SHIFT", "{}"), object_pairs_hook=lambda kv: {int(k): v for k, v in kv})   # 번호가 겹칠 때 {"홀드": [dx, dy]}

# 전체.jpg
ov = img.copy(); xs, ys = [], []
for hid, a in ann.items():
    P = np.array(a["segmentation"][0]).reshape(-1, 2); xs += list(P[:, 0]); ys += list(P[:, 1])
    if hid not in res: cv2.polylines(ov, [P.astype(np.int32)], True, (160, 160, 160), 4); continue
    cv2.polylines(ov, [P.astype(np.int32)], True, (0, 230, 255), 4)
    for u in res[hid]["used_edges"]:
        (x1, y1), (x2, y2) = u["image"]; cv2.line(ov, (int(x1), int(y1)), (int(x2), int(y2)), (255, 255, 255), 16); cv2.line(ov, (int(x1), int(y1)), (int(x2), int(y2)), KCOL[u["kind"]], 10)
for hid, a in ann.items():                             # 번호: 큰 홀드는 가운데, 작은 홀드는 오른쪽 옆
    x, y, w, h = a["bbox"]; t = str(hid) if hid in res else f"{hid}x"
    (tw, th), _ = cv2.getTextSize(t, cv2.FONT_HERSHEY_SIMPLEX, 2.2, 6)
    c = np.array(a["segmentation"][0]).reshape(-1, 2).mean(0)
    pos = (int(c[0] - tw / 2), int(c[1] + th / 2)) if max(w, h) > 150 else (int(x + w + 10), int(y + h / 2 + th / 2))
    dx, dy = LABEL_SHIFT.get(hid, (0, 0)); pos = (pos[0] + dx, pos[1] + dy)
    cv2.putText(ov, t, pos, cv2.FONT_HERSHEY_SIMPLEX, 2.2, (0, 0, 0), 14); cv2.putText(ov, t, pos, cv2.FONT_HERSHEY_SIMPLEX, 2.2, (255, 255, 255), 5)
m = 250; x0, x1 = max(0, int(min(xs)) - m), min(img.shape[1], int(max(xs)) + m + 150); y0, y1 = max(0, int(min(ys)) - m), min(img.shape[0], int(max(ys)) + m)
cr = ov[y0:y1, x0:x1]; s = 1800 / max(cr.shape[:2]); cr = cv2.resize(cr, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
bar = np.full((70, cr.shape[1], 3), 255, np.uint8)
from PIL import Image, ImageDraw, ImageFont
pb = Image.fromarray(cv2.cvtColor(bar, cv2.COLOR_BGR2RGB)); dr = ImageDraw.Draw(pb); f = ImageFont.truetype("C:/Windows/Fonts/malgunbd.ttf", 26)
dr.text((12, 18), f"{R['problem']} — 노랑: 홀드 외곽선, 빨강: 쓰는 부분(마찰면), 보라: 쓰는 부분(걸림면), 회색 x: 제외 {R['excluded']}", font=f, fill=(20, 20, 20))
full = np.vstack([cv2.cvtColor(np.array(pb), cv2.COLOR_RGB2BGR), cr]); cv2.imencode(".jpg", full, [cv2.IMWRITE_JPEG_QUALITY, 90])[1].tofile(os.path.join(out, "전체.jpg"))

# 홀드별.png
ids = [h["id"] for h in R["holds"]]; cols = 4; rows = math.ceil(len(ids) / cols)
fig = plt.figure(figsize=(18, 4.3 * rows), dpi=90); rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
for n, hid in enumerate(ids):
    a, h = ann[hid], res[hid]; r, c = divmod(n, cols); X, Y = c / cols, 1 - (r + 1) / rows
    x, y, w, hh = a["bbox"]; mg = max(w, hh) * 0.3 + 15; cx0, cy0 = int(max(0, x - mg)), int(max(0, y - mg))
    ax = fig.add_axes([X + 0.003, Y + 0.2 / rows, 0.11, 0.72 / rows]); ax.imshow(rgb[cy0:int(y + hh + mg), cx0:int(x + w + mg)]); ax.axis("off")
    P = np.array(a["segmentation"][0]).reshape(-1, 2) - [cx0, cy0]; ax.plot(*np.vstack([P, P[:1]]).T, color="yellow", lw=1)
    for u in h["used_edges"]:
        (p1, p2) = u["image"]; ax.plot([p1[0] - cx0, p2[0] - cx0], [p1[1] - cy0, p2[1] - cy0], color="#e53935" if u["kind"] == "마찰면" else "#8e24aa", lw=4, solid_capstyle="round")
    ax.set_title(f"{hid}번 · {h['hold_type']}", fontsize=12)
    pa = fig.add_axes([X + 0.125, Y + 0.25 / rows, 0.11, 0.62 / rows], projection="polar"); pa.set_theta_zero_location("S"); pa.set_theta_direction(-1)
    pv, sv = [h["pull8"][d] for d in DIR], [h["push8"][d] for d in DIR]
    pa.bar(np.radians(np.arange(8) * 45 - 9), pv, width=np.radians(17), color="#e53935", alpha=.85); pa.bar(np.radians(np.arange(8) * 45 + 9), sv, width=np.radians(17), color="#1e88e5", alpha=.85)
    pa.set_ylim(0, 1); pa.set_yticks([0.5, 1]); pa.set_yticklabels(["0.5", "1"], fontsize=6, color="#999"); pa.set_xticks(np.radians(np.arange(8) * 45)); pa.set_xticklabels(DIR, fontsize=8)
    fig.text(X + 0.125, Y + 0.04 / rows, "      " + " ".join(f"{d:>4}" for d in DIR) + "\npull  " + " ".join(f"{v:4.2f}" for v in pv) + "\npush  " + " ".join(f"{v:4.2f}" for v in sv),
             fontsize=7.5, family="Consolas", ha="center", va="bottom")
fig.suptitle(f"{R['problem']} 홀드별 8방향 — 빨강 pull · 파랑 push (홀드 능력, 중력 없음, 0~1) / 사진의 빨강 선 = 마찰면, 보라 선 = 걸림면", fontsize=14, y=0.995)
fig.savefig(os.path.join(out, "홀드별.png")); print("wrote", out)
