"""사진 한 장을 벽 한 면(정면 z=0 = 오른쪽 벽판, 또는 --left = 왼쪽 벽판)으로 편다: 사진 위 짝점(홀드 가운데) ↔ 4번 벽 홀드의 보이는 가운데 → 호모그래피 → 편 그림 + 자리 json.
사용: python photo_fit_plane.py <사진 jpg> <짝점 json> <출력 이름>   (짝점 json = {"H072": [310, 930], ...}, 사진은 overlay/ 안)"""
import sys, json, numpy as np, cv2
from wall_state import effective, Wall
src, pts_f, name = sys.argv[1:4]; OV = "out/mesh3d/bkred_1102/tripo/overlay/"; PH = json.load(open(pts_f, encoding="utf-8"))
o, e1, e2, n = np.zeros(3), np.array([1.0, 0, 0]), np.array([0, 1.0, 0]), np.array([0, 0, 1.0])      # 오른쪽 벽판 = 우리 좌표 정면
P = effective(); Wl = Wall(); byid = {h["id"]: k for k, h in Wl.H.items()}; alias = lambda h: {"R10": "오른쪽 벽 조각 10", "R26": "오른쪽 벽 조각 26", "R17": "오른쪽 벽 조각 17", "R3": "오른쪽 벽 조각 3"}.get(h, h)
img, uv, nm = [], [], []
for h, q in PH.items():
    k = byid.get(alias(h)); key = P["picks"].get(str(k)) if k else None
    if not key: print("4번에 없음", h); continue
    X, f = Wl.placed(k, key, P["xforms"].get(str(k))); fv, v = Wl.visible(X, f); c = (X[v] if v.sum() >= 10 else X).mean(0); img.append(q); uv.append([(c - o) @ e1, (c - o) @ e2]); nm.append(h)
img = np.array(img, float); uv = np.array(uv); Hm, inl = cv2.findHomography(img, uv, cv2.RANSAC, 10.0); inl = inl.ravel().astype(bool); rr = np.linalg.norm(cv2.perspectiveTransform(img[None], Hm)[0] - uv, axis=1)
print("믿은 점", inl.sum(), "/", len(inl), "차 중앙값", np.median(rr[inl]).round(1)); [print(f"  {a:6s} 차 {b:5.1f}cm {'' if ok else '(안 믿음)'}") for a, b, ok in zip(nm, rr, inl)]
im = cv2.imread(OV + src); Hi, Wi = im.shape[:2]; cor = cv2.perspectiveTransform(np.array([[[0, 0], [Wi, 0], [Wi, Hi], [0, Hi]]], np.float64), Hm)[0]; print("귀퉁이 → 면", np.round(cor).tolist())
u0, u1 = max(cor[:, 0].min(), -330), min(cor[:, 0].max(), 300); v0, v1 = max(cor[:, 1].min(), -280), min(cor[:, 1].max(), 300); PPC = 3.0
T = np.array([[PPC, 0, -u0 * PPC], [0, -PPC, v1 * PPC], [0, 0, 1]]); ow, oh = int((u1 - u0) * PPC), int((v1 - v0) * PPC)
out = cv2.warpPerspective(cv2.cvtColor(im, cv2.COLOR_BGR2BGRA), T @ Hm, (ow, oh), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0, 0)); cv2.imwrite(OV + name + ".png", out)
json.dump(dict(img="overlay/" + name + ".png", x=float((u0 + u1) / 2), y=float((v0 + v1) / 2), w=float(u1 - u0), sy=1.0, rot=0.0, fr=dict(o=o.tolist(), e1=e1.tolist(), e2=e2.tolist(), n=n.tolist())), open(OV + name + ".json", "w"))
chk = cv2.cvtColor(out, cv2.COLOR_BGRA2BGR)
for a, q, ok in zip(nm, uv, inl): p_ = (int((q[0] - u0) * PPC), int((v1 - q[1]) * PPC)); cv2.circle(chk, p_, 9, (0, 255, 0) if ok else (0, 0, 255), 3); cv2.putText(chk, a, (p_[0] + 10, p_[1]), 0, 0.9, (255, 255, 255), 4); cv2.putText(chk, a, (p_[0] + 10, p_[1]), 0, 0.9, (0, 0, 0), 2)
cv2.imwrite(OV + name + "_check.jpg", cv2.resize(chk, (ow // 2, oh // 2))); print("편 그림", ow, oh)
