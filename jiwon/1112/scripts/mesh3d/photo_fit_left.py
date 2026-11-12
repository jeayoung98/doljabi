"""사진(1500x2000) 위 짝점 ↔ 4번 벽(지금 놓인 홀드)의 점 → 왼쪽 벽 면 위 좌표로 사진 자리·크기·회전·세로비 맞춤"""
import json, numpy as np, sys
from scipy.optimize import least_squares
from wall_state import effective, Wall
S = sys.argv[1]; Z = np.load(S + "/wall_planes.npz"); n = Z["n1"]; o = Z["c1"]; e2 = np.array([0, 1.0, 0]) - n[1] * n; e2 /= np.linalg.norm(e2); e1 = np.cross(e2, n)
P = effective(); Wl = Wall(); byid = {h["id"]: k for k, h in Wl.H.items()}
def vis(k):
    X, f = Wl.placed(k, P["picks"][str(k)], P["xforms"].get(str(k))); fv, v = Wl.visible(X, f); return X[v] if v.sum() >= 20 else X
PH = {"H018": (637, 380), "H050": (583, 713), "H051": (693, 693), "H025": (367, 547), "H039": (487, 580), "H058": (327, 740), "H029": (629, 547), "H059": (560, 900),
      "H042": (1000, 603), "H094": (500, 1227), "H130": (633, 1473), "H108": (807, 1273), "H097": (911, 1240), "L41": (320, 1140), "H072": (1040, 987), "R21": (880, 947)}
alias = {"L41": "왼쪽 벽 조각 41", "R21": "오른쪽 벽 조각 21"}
pts, img, nm = [], [], []
for h, (px, py) in PH.items():
    k = byid.get(alias.get(h, h)); 
    if k is None or str(k) not in P["picks"]: print("없음", h); continue
    Xv = vis(k); c = Xv.mean(0); d = (c - o) @ n; pts.append(c); img.append((px, py)); nm.append(h); print(f"{h:5s} 가운데 {np.round(c,0)} 왼쪽 벽 면에서 {d:+.0f}cm")
X32 = vis(byid["H032"]); tl = X32[np.argmax(-X32[:, 0] + X32[:, 1])]; tr = X32[np.argmax(X32[:, 0] + 0.3 * X32[:, 1])]; bt = X32[np.argmin(X32[:, 1])]
for h, c, q in (("K2-왼위", tl, (731, 384)), ("K2-오위", tr, (1149, 457)), ("K2-아래", bt, (911, 800))): pts.append(c); img.append(q); nm.append(h); print(f"{h} {np.round(c,0)} 면에서 {(c - o) @ n:+.0f}")
pts = np.array(pts); img = np.array(img, float); uv = np.stack([(pts - o) @ e1, (pts - o) @ e2], 1); Wi, Hi = 1500, 2000; asp = Hi / Wi
def model(p, ij):
    x, y, w, sy, rot = p; lx = (ij[:, 0] / Wi - 0.5) * w; ly = (0.5 - ij[:, 1] / Hi) * w * asp * sy; c, s = np.cos(rot), np.sin(rot); return np.stack([x + c * lx - s * ly, y + s * lx + c * ly], 1)
r = least_squares(lambda p: (model(p, img) - uv).ravel(), [uv[:, 0].mean(), uv[:, 1].mean(), 300, 1, 0], loss="soft_l1", f_scale=5)
res = np.linalg.norm(model(r.x, img) - uv, axis=1); print("맞춘 값 x,y,w,sy,rot(도)", np.round(r.x[:4], 2), round(np.degrees(r.x[4]), 2)); 
for a, b in zip(nm, res): print(f"  {a:8s} 차 {b:5.1f}cm")
A = np.c_[img, np.ones(len(img))]; M, *_ = np.linalg.lstsq(A, uv, rcond=None); print("아핀이면 차 중앙값", np.median(np.linalg.norm(A @ M - uv, axis=1)).round(1))
json.dump(dict(x=float(r.x[0]), y=float(r.x[1]), w=float(r.x[2]), sy=float(r.x[3]), rot=float(r.x[4]), fr=dict(o=o.tolist(), e1=e1.tolist(), e2=e2.tolist(), n=n.tolist())), open(S + "/photo_fit.json", "w"))
# ---- 원근까지: 사진 → 왼쪽 벽 면 (u,v) 투영 변환(호모그래피)으로 사진을 펴서 새 그림으로 저장 → 화면은 그 그림을 면 위에 그대로(회전·세로비 없이) 놓음
import cv2
Hm, inl = cv2.findHomography(img, uv, cv2.RANSAC, 9.0); inl = inl.ravel().astype(bool); pr = cv2.perspectiveTransform(img[None].astype(np.float64), Hm)[0]; rr = np.linalg.norm(pr - uv, axis=1)
print("호모그래피: 믿은 점", inl.sum(), "/", len(inl), "차 중앙값", np.median(rr).round(1)); [print(f"  {a:8s} 차 {b:5.1f}cm {'' if ok else '(안 믿음)'}") for a, b, ok in zip(nm, rr, inl)]
cor = cv2.perspectiveTransform(np.array([[[0, 0], [Wi, 0], [Wi, Hi], [0, Hi]]], np.float64), Hm)[0]; print("사진 네 귀퉁이 → 면", np.round(cor, 0).tolist())
u0, u1 = max(cor[:, 0].min(), -330), min(cor[:, 0].max(), 260); v0, v1 = max(cor[:, 1].min(), -280), min(cor[:, 1].max(), 300); PPC = 3.0
T = np.array([[PPC, 0, -u0 * PPC], [0, -PPC, v1 * PPC], [0, 0, 1]]); ow, oh = int((u1 - u0) * PPC), int((v1 - v0) * PPC)
src = cv2.imread("out/mesh3d/bkred_1102/tripo/overlay/IMG_0066.jpg"); src = cv2.cvtColor(src, cv2.COLOR_BGR2BGRA); out = cv2.warpPerspective(src, T @ Hm, (ow, oh), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0, 0))
cv2.imwrite("out/mesh3d/bkred_1102/tripo/overlay/IMG_0066_left.png", out); print("편 그림", ow, oh, "u", round(u0), round(u1), "v", round(v0), round(v1))
json.dump(dict(img="overlay/IMG_0066_left.png", x=float((u0 + u1) / 2), y=float((v0 + v1) / 2), w=float(u1 - u0), sy=1.0, rot=0.0, fr=dict(o=o.tolist(), e1=e1.tolist(), e2=e2.tolist(), n=n.tolist())), open(S + "/photo_fit_h.json", "w"))
chk = cv2.cvtColor(out, cv2.COLOR_BGRA2BGR).copy()
for a, q, ok in zip(nm, uv, inl): p_ = (int((q[0] - u0) * PPC), int((v1 - q[1]) * PPC)); cv2.circle(chk, p_, 9, (0, 255, 0) if ok else (0, 0, 255), 3); cv2.putText(chk, a, (p_[0] + 10, p_[1]), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 4); cv2.putText(chk, a, (p_[0] + 10, p_[1]), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 0), 2)
cv2.imwrite(S + "/photo_left_chk.jpg", cv2.resize(chk, (ow // 2, oh // 2)))
