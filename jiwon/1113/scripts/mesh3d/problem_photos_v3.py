"""문제별 사진 4장: 실제 벽 사진 위에 그 문제에 든 홀드만 윤곽과 최종 이름을 붙인다 (주하에게 준 3판 최종 zip 과 같은 이름).
  이름 = hold_id (주하 파일에서 홀드를 찾는 ID), 이름(source_id)이 있으면 괄호로 같이. 초록 = 시작, 빨강 = 탑, 노랑 = 그 밖의 문제 홀드.
  사진 = 벽 만들기 화면의 '사진 겹쳐 보기'에 쓰는, 벽 면으로 편 사진 (tripo/overlay/*_left.png, *_right.png 와 그 자리 json).
  홀드 윤곽 = final_wall4_v3/parts/<hold_id>.ply (겉으로 보이는 면만)를 사진 면에 수직으로 내린 것. 색이 뚜렷한 홀드는 사진 속 그 색 덩어리에 맞춰 평행 이동
  (찾는 범위 9cm + 사진 면에서 솟은 높이의 0.9배, 최대 32cm: 볼륨 위에 얹힌 홀드는 원근 때문에 20cm 가까이 어긋남). 검정·회색·흰색 홀드는 옮기지 않음.
  (사진 찍은 자리를 거꾸로 구해 원근으로 비추는 방식도 해 봤지만 오른쪽 벽 사진에서 찍은 자리가 틀리게 나와 큰 둥근 볼륨이 늘어져 뺐음)
  문제마다 그 문제 홀드가 가장 많이 들어 있는 사진 한 장을 쓰고, 그 사진에 없는 홀드는 그림 위 글에 적는다.
읽는 것: out/mesh3d/bkred_1102/final_wall4_v3/ (읽기만).  만드는 것: out/mesh3d/bkred_1102/문제사진_최종/문제_<이름>.jpg
사용: python scripts/mesh3d/problem_photos_v3.py"""
import json, os
import numpy as np, cv2, trimesh
from PIL import Image, ImageDraw, ImageFont

B = "out/mesh3d/bkred_1102/"; D = B + "final_wall4_v3/"; OUT = B + "문제사진_최종/"; os.makedirs(OUT, exist_ok=True)
W = json.load(open(D + "sim_export/holds_wall_cm.json", encoding="utf-8")); H = {h["hold_id"]: h for h in W["holds"]}; PR = json.load(open(D + "sim_export/problems.json", encoding="utf-8"))["problems"]
FONT = lambda s: ImageFont.truetype("C:/Windows/Fonts/malgunbd.ttf", s)
PHOTOS = []
for fit in ("IMG_0066_left.json", "IMG_7208_right.json"):
    J = json.load(open(B + "tripo/overlay/" + fit, encoding="utf-8")); im = cv2.imdecode(np.fromfile(B + "tripo/" + J["img"], np.uint8), cv2.IMREAD_UNCHANGED)
    alpha = im[:, :, 3] > 0 if im.shape[2] == 4 else im.sum(2) > 15; rgb = im[:, :, :3]; Hh, Ww = rgb.shape[:2]; fr = {k: np.array(v, float) for k, v in J["fr"].items()}; hgt = J["w"] * Hh / Ww * J.get("sy", 1.0)
    assert abs(J.get("rot", 0)) < 1e-9
    def to_px(X, cam=None, J=J, fr=fr, Ww=Ww, Hh=Hh, hgt=hgt):      # cam = (ca, cb, ch, ta, tb): 사진 찍은 자리(사진 면 좌표·높이 cm)와 사진 맞춤의 남은 평행 이동. 없으면 면에 수직으로 내림
        a = (X - fr["o"]) @ fr["e1"]; b = (X - fr["o"]) @ fr["e2"]
        if cam is not None: a, b = central(a, b, (X - fr["o"]) @ fr["n"], cam)
        return np.stack([((a - J["x"]) / J["w"] + 0.5) * Ww, (0.5 - (b - J["y"]) / hgt) * Hh], 1)
    def abh(X, fr=fr): return np.stack([(X - fr["o"]) @ fr["e1"], (X - fr["o"]) @ fr["e2"], (X - fr["o"]) @ fr["n"]], 1)
    lab = cv2.cvtColor(rgb, cv2.COLOR_BGR2LAB).astype(np.float32)
    PHOTOS.append(dict(abh=abh, name=fit.rsplit("_", 1)[0] + (" (왼쪽 벽)" if "left" in fit else " (오른쪽 벽)"), rgb=rgb, alpha=alpha, to_px=to_px, W=Ww, H=Hh, n=fr["n"] / np.linalg.norm(fr["n"]), lab=lab, ppc=Ww / J["w"]))
def central(a, b, h, cam):      # 점 (a, b, 높이 h) 을 사진 찍은 자리에서 사진 면으로 비춘 자리 (원근)
    ca, cb, ch, ta, tb = cam; k = ch / np.maximum(ch - h, 1.0); return ca + (a - ca) * k + ta, cb + (b - cb) * k + tb
def snap(hid, mk, ph, others, Rcm=9.0):
    """사진 면으로 편 사진은 자리 맞춤이 완벽하지 않아 홀드 윤곽이 몇 cm 어긋날 수 있다 → 색이 뚜렷한 홀드는 사진 속 그 색 덩어리에 윤곽이 가장 잘 겹치도록 8cm 안에서 평행 이동.
    점수 = 윤곽 안의 '홀드 색과 닮은 정도' 평균 − 윤곽 둘레 띠의 평균. 검정·회색·흰색처럼 색이 옅은 홀드는 벽과 구별이 안 돼 옮기지 않는다.
    others = 같은 그림의 다른 문제 홀드 자리: 거기 색은 점수에 안 넣어 옆의 같은 색 홀드로 넘어가지 않게 한다."""
    PAL = dict(red=[200, 52, 48], black=[66, 66, 70], gray=[128, 128, 132], yellow=[236, 196, 60], orange=[236, 140, 50], green=[98, 150, 80], blue=[62, 104, 188], mint=[120, 200, 190], pink=[236, 140, 170], white=[232, 232, 226], purple=[140, 90, 190])
    c = np.array(PAL.get(H[hid]["color"], [128, 128, 128]), np.uint8)[::-1]      # 홀드 색 이름의 대표색 (메시 색은 우리 3D 홀드에서 칙칙하게 나옴)
    cl = cv2.cvtColor(c.reshape(1, 1, 3), cv2.COLOR_BGR2LAB).astype(np.float32)[0, 0]
    if np.hypot(cl[1] - 128, cl[2] - 128) < 25: return mk, (0, 0)      # 색이 옅은 홀드(검정·회색·흰색)는 옮기지 않음
    R = int(Rcm * ph["ppc"]); ys, xs = np.nonzero(mk); a0, a1 = max(0, ys.min() - R - 12), min(ph["H"], ys.max() + R + 12); b0, b1 = max(0, xs.min() - R - 12), min(ph["W"], xs.max() + R + 12)
    L = ph["lab"][a0:a1, b0:b1]; sim = np.exp(-np.hypot(L[..., 1] - cl[1], L[..., 2] - cl[2]) / 18.0).astype(np.float32)      # 색(a, b)만 봄 (밝기는 그림자·초크로 흔들림)
    sim[others[a0:a1, b0:b1] > 0] = 0
    t0, t1 = max(0, ys.min() - 12), min(ph["H"], ys.max() + 13); s0, s1 = max(0, xs.min() - 12), min(ph["W"], xs.max() + 13); M = mk[t0:t1, s0:s1].astype(np.float32)
    ring = (cv2.dilate(M, np.ones((15, 15), np.uint8)) > 0).astype(np.float32) - M; T = M / M.sum() - ring / max(1.0, ring.sum())
    sc = cv2.matchTemplate(sim, T.astype(np.float32), cv2.TM_CCORR); oy, ox = t0 - a0, s0 - b0
    base = sc[oy, ox] if 0 <= oy < sc.shape[0] and 0 <= ox < sc.shape[1] else -1
    yy, xx = np.mgrid[0:sc.shape[0], 0:sc.shape[1]]; sc[np.hypot(yy - oy, xx - ox) > R] = -9; j = np.unravel_index(np.argmax(sc), sc.shape); dy, dx = j[0] - oy, j[1] - ox
    if sc[j] - base < 0.04: return mk, (0, 0)
    return np.roll(np.roll(mk, dy, 0), dx, 1), (dx / ph["ppc"], -dy / ph["ppc"])
MESH = {}
def mask_of(hid, ph, cam=None):
    if hid not in MESH: m = trimesh.load(D + H[hid]["file"], process=False); MESH[hid] = (np.asarray(m.vertices), np.asarray(m.faces))
    V, F = MESH[hid]; p = ph["to_px"](V, cam); mk = np.zeros((ph["H"], ph["W"]), np.uint8)
    for t in p[F].round().astype(np.int32): cv2.fillConvexPoly(mk, t, 1)
    return mk
SHORT = {p["problem_id"]: p["name"].split(" (")[0] for p in PR}; made = []
from scipy.optimize import least_squares
CHOICE = {}
for p in PR:      # 1) 문제마다 사진 고르기: 사진에 든 홀드가 많은 사진, 같으면 사진 면이 홀드 자리의 벽과 더 나란한 사진
    tg = p["target_hold_ids"]; best = None
    for pi, ph in enumerate(PHOTOS):
        mks = {hid: mask_of(hid, ph) for hid in tg}; inside = [hid for hid in tg if mks[hid].sum() > 50 and (mks[hid] & ph["alpha"]).sum() > 0.8 * mks[hid].sum()]
        al = float(np.mean([abs(np.dot(ph["n"], H[hid]["wall_normal"])) for hid in tg]))
        if best is None or (len(inside), al) > (len(best[1]), best[2]): best = (pi, inside, al)
    CHOICE[p["problem_id"]] = best[:2]
for p in PR:      # 2) 그리기: 사진 면에 수직으로 내린 윤곽, 색이 뚜렷한 홀드는 사진 속 색 덩어리에 맞춤 (사진 면에서 많이 솟은 홀드일수록 원근 때문에 많이 어긋나므로 더 넓게 찾음)
    tg = p["target_hold_ids"]; pi, inside = CHOICE[p["problem_id"]]; ph = PHOTOS[pi]; cam = None; missing = [hid for hid in tg if hid not in inside]; moved = []
    mks = {hid: mask_of(hid, ph, cam) for hid in tg}; orig = {hid: mks[hid].copy() for hid in inside}
    for hid in inside:
        oth = np.zeros_like(orig[hid]); [np.maximum(oth, orig[o], out=oth) for o in inside if o != hid and H[o]["color"] == H[hid]["color"]]
        hmax = float(ph["abh"](MESH[hid][0])[:, 2].max()); mks[hid], (dx, dy) = snap(hid, mks[hid], ph, oth, Rcm=min(32.0, 9.0 + 0.9 * max(0.0, hmax)))
        if dx or dy: moved.append("%s %.1fcm" % (hid, np.hypot(dx, dy)))
    print("   %s: 사진 색에 맞춰 옮긴 홀드: %s" % (p["name"], ", ".join(moved) or "없음"))
    ys, xs = np.nonzero(np.any(np.stack([mks[h] for h in inside]), 0)); pad = 90; x0, x1 = max(0, xs.min() - pad), min(ph["W"], xs.max() + pad); y0, y1 = max(0, ys.min() - pad - 50), min(ph["H"], ys.max() + pad)
    img = ph["rgb"][y0:y1, x0:x1].copy(); img = (img * 0.62).astype(np.uint8); img[~ph["alpha"][y0:y1, x0:x1]] = 0
    for hid in inside: m = mks[hid][y0:y1, x0:x1] > 0; img[m] = ph["rgb"][y0:y1, x0:x1][m]      # 문제 홀드만 밝게
    sc = max(1.0, 1100 / max(img.shape[:2])); img = cv2.resize(img, None, fx=sc, fy=sc, interpolation=cv2.INTER_CUBIC) if sc > 1 else img
    role = lambda hid: "start" if hid in p["start_hold_ids"] else "top" if hid in p["top_hold_ids"] else ""
    COL = {"start": (60, 220, 90), "top": (235, 60, 60), "": (250, 225, 40)}
    for hid in inside:
        m = cv2.resize(mks[hid][y0:y1, x0:x1], (img.shape[1], img.shape[0]), interpolation=cv2.INTER_NEAREST); cn, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE); cv2.drawContours(img, cn, -1, COL[role(hid)][::-1], 3, cv2.LINE_AA)
    pim = Image.fromarray(img[:, :, ::-1]); dr = ImageDraw.Draw(pim); f = FONT(24); fs = FONT(19); boxes = []; LINES = []; LABELS = []
    SM = {h_: cv2.resize(mks[h_][y0:y1, x0:x1], (img.shape[1], img.shape[0]), interpolation=cv2.INTER_NEAREST) for h_ in inside}
    CP = {}
    for h_, m_ in SM.items():
        cn_, _ = cv2.findContours(m_, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE); q_ = np.concatenate([c.reshape(-1, 2) for c in cn_]) if cn_ else np.zeros((1, 2)); CP[h_] = q_[:: max(1, len(q_) // 300)].astype(float)
    def near(h_, b):      # 이름표 네모에서 그 홀드 윤곽까지 가장 가까운 거리
        q_ = CP[h_]; dx_ = np.maximum(0, np.maximum(b[0] - q_[:, 0], q_[:, 0] - b[2])); dy_ = np.maximum(0, np.maximum(b[1] - q_[:, 1], q_[:, 1] - b[3])); return float(np.hypot(dx_, dy_).min())
    OBST = cv2.dilate(cv2.resize(np.any(np.stack([mks[h][y0:y1, x0:x1] for h in inside]), 0).astype(np.uint8), (img.shape[1], img.shape[0]), interpolation=cv2.INTER_NEAREST), np.ones((9, 9), np.uint8)).astype(np.int64)
    for hid in sorted(inside, key=lambda h: H[h]["center_cm"][1], reverse=True):
        h = H[hid]; m = cv2.resize(mks[hid][y0:y1, x0:x1], (img.shape[1], img.shape[0]), interpolation=cv2.INTER_NEAREST); yy, xx = np.nonzero(m)
        t = hid + (" (%s)" % h["source_id"] if h.get("source_id") else "") + {"start": " 시작", "top": " 탑", "": ""}[role(hid)]
        tw, th = dr.textbbox((0, 0), t, font=f)[2:]; X0, X1, Y0, Y1 = int(xx.min()), int(xx.max()), int(yy.min()), int(yy.max()); cx, cy = (X0 + X1) // 2, (Y0 + Y1) // 2; cand = []
        for r in range(6, 260, 12):      # 홀드 가장자리에서 가까운 곳부터: 위, 아래, 오른쪽, 왼쪽, 네 모서리
            cand += [(cx - tw // 2, Y0 - th - r, r), (cx - tw // 2, Y1 + r, r), (X1 + r, cy - th // 2, r), (X0 - tw - r, cy - th // 2, r), (X1 + r // 2, Y0 - th - r // 2, r + 3), (X0 - tw - r // 2, Y0 - th - r // 2, r + 3), (X1 + r // 2, Y1 + r // 2, r + 3), (X0 - tw - r // 2, Y1 + r // 2, r + 3)]
        def cost(x_, y_, r):      # 문제 홀드(자기 자신 포함)를 가리는 넓이 + 다른 이름표와 겹침 + 홀드에서 먼 정도
            x_, y_ = int(x_), int(y_); b = [x_ - 5, y_ - 3, x_ + tw + 5, y_ + th + 5]
            if b[0] < 2 or b[2] > pim.width - 2 or b[1] < 76 or b[3] > pim.height - 2: return 1e12, b
            dm = near(hid, b); do = min([near(o_, b) for o_ in inside if o_ != hid] or [1e9])      # 다른 홀드에 더 가까우면 헷갈림
            return 3.0 * OBST[b[1]:b[3], b[0]:b[2]].sum() + 1e9 * sum(not (b[2] < o[0] or b[0] > o[2] or b[3] < o[1] or b[1] > o[3]) for o in boxes) + 4.0 * r + (2e5 if do < dm + 12 else 0), b
        bb = min((cost(*c_) for c_ in cand), key=lambda q: q[0])[1]; boxes.append(bb); bx = [bb[0] + 5, bb[1] + 3, bb[2] - 5, bb[3] - 5]
        cn, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE); cp = np.concatenate([c.reshape(-1, 2) for c in cn]); lx, ly = min(max(cp[:, 0].mean(), bb[0]), bb[2]), min(max(cp[:, 1].mean(), bb[1]), bb[3])
        k = int(np.argmin(np.hypot(cp[:, 0] - lx, cp[:, 1] - ly))); ex, ey = cp[k]; px_, py_ = min(max(ex, bb[0]), bb[2]), min(max(ey, bb[1]), bb[3])
        if np.hypot(ex - px_, ey - py_) > 10: LINES.append(((px_, py_), (int(ex), int(ey)), COL[role(hid)]))      # 이름표에서 홀드 가장자리까지 선
        LABELS.append((bb, bx, t, COL[role(hid)]))
    for (a_, b_, col) in LINES: dr.line([a_, b_], fill=(0, 0, 0), width=6); dr.line([a_, b_], fill=col, width=3)
    for (bb, bx, t, col) in LABELS: dr.rectangle(bb, fill=(0, 0, 0)); dr.text((bx[0], bx[1]), t, font=f, fill=col)
    head = "%s — %d개 (%s)" % (p["name"], len(tg), p["problem_id"]); dr.rectangle([0, 0, pim.width, 72], fill=(20, 20, 20)); dr.rectangle([0, 0, 14, 72], fill=tuple(int(p["display_color"][i:i + 2], 16) for i in (1, 3, 5)) if p["display_color"] != "#000000" else (90, 90, 90))
    dr.text((24, 5), head, font=FONT(26), fill=(255, 255, 255)); note = "초록 = 시작 · 빨강 = 탑 · 글자 = hold_id (이름)"; dr.text((24, 42), note, font=fs, fill=(210, 210, 210))
    if missing:
        t = "이 사진에 없는 홀드: " + ", ".join(missing); dr.rectangle([0, pim.height - 34, pim.width, pim.height], fill=(20, 20, 20)); dr.text((12, pim.height - 30), t, font=fs, fill=(255, 200, 120))
    fn = OUT + "문제_%s.jpg" % SHORT[p["problem_id"]].replace(" ", ""); pim.save(fn, quality=90); made.append(fn)
    print("%s: 사진 %s, 홀드 %d개 중 사진에 %d개%s → %s" % (p["name"], ph["name"], len(tg), len(inside), (" (없음: %s)" % missing) if missing else "", fn))
