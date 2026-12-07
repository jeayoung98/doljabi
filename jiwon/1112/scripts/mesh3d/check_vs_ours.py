"""4번 벽에 넣은 홀드(손 조정 포함)가 1번(우리 3D)의 같은 홀드와 자리·크기가 비슷한지 전부 잰다 (11/12 사용자: '전체적인 위치·크기 조정, 1번과 비슷하게 체크해 줘').
홀드마다 벽 정면에서 본 윤곽을 우리 것과 겹쳐 보고, 가장 잘 겹치게 하려면 얼마나 옮기고(가로·세로 cm) 몇 배로 해야 하는지를 구한다. 짝이 없는 받은 조각(우리 홀드 번호가 없는 것)은 비교할 상대가 없어 건너뜀.
만드는 것: tripo/check/vs_ours.json (홀드별 숫자), vs_ours.png (벽 전체: 우리 윤곽 = 가는 검은 선, 넣은 것 = 색 채움, 어긋난 것은 빨간 화살표)
사용: python check_vs_ours.py"""
import json, os, numpy as np, cv2
from scipy.spatial.transform import Rotation
T = "out/mesh3d/bkred_1102/tripo/"; O_ = T + "composite/"; c = json.load(open(O_ + "cand.json", encoding="utf-8")); CV = np.fromfile(O_ + "cand_v.bin", np.float32).reshape(-1, 3); CF = np.fromfile(O_ + "cand_f.bin", np.uint32).reshape(-1, 3); H = {h["k"]: h for h in c["holds"]}; from wall_state import effective, Wall; P = effective(); WL = Wall()      # 화면이 아직 적용하지 않은 맞춤까지 더한 상태 + 벽 위로 보이는 부분만 비교 (11/12 사용자: 벽 뒤로 밀어 넣어 높이를 맞춘 홀드가 있음)
def world(k, key, xf=None):
    h = H[k]; r = h["cands"][key]; abh = CV[r["v0"]:r["v0"] + r["nv"]].astype(float); o, e1, e2, n = (np.array(h[x]) for x in ("o", "e1", "e2", "n")); f = CF[r["f0"]:r["f0"] + r["nf"]].astype(int); f = f - (f.min() if f.min() >= r["v0"] else 0); L = abh[:, :1] * e1 + abh[:, 1:2] * e2 + abh[:, 2:] * n
    if xf: L = Rotation.from_quat(xf.get("q", [0, 0, 0, 1])).apply(L * np.array(xf.get("s", [1, 1, 1]))) + np.array(xf.get("p", [0, 0, 0]))
    X = o + L; return X, WL.visible(X, f)[0]      # 11/12 사용자: 1번·4번 둘 다 벽 위에 보이는 부분끼리만 비교
SC = 2.0; rows = []; skipped = []
for ks, key in sorted(P["picks"].items(), key=lambda kv: int(kv[0])):
    k = int(ks)
    if k not in H or key not in H[k]["cands"]: continue
    if "O" not in H[k]["cands"]: skipped.append(H[k]["id"]); continue
    X, fx = world(k, key, P["xforms"].get(ks)); Y, fy = world(k, "O"); lo = np.minimum(X.min(0), Y.min(0))[:2] - 45; hi = np.maximum(X.max(0), Y.max(0))[:2] + 45; W_, H_ = [int(v) for v in np.ceil((hi - lo) * SC)]
    def mask(Z, f): m = np.zeros((H_, W_), np.uint8); q = ((Z[:, :2] - lo) * SC).astype(np.int32); cv2.fillPoly(m, [t for t in q[f]], 1); return m
    mx, my = mask(X, fx), mask(Y, fy); cx = ((X[:, :2].mean(0) - lo) * SC)
    def iou(s, tx, ty): m = cv2.warpAffine(mx, np.array([[s, 0, cx[0] * (1 - s) + tx * SC], [0, s, cx[1] * (1 - s) + ty * SC]]), (W_, H_), flags=cv2.INTER_NEAREST); return (m & my).sum() / max(1, (m | my).sum())
    v0 = iou(1, 0, 0); best = (v0, 1.0, 0.0, 0.0)
    for s in np.arange(0.6, 1.45, 0.05):
        for tx in np.arange(-40, 40.1, 4):
            for ty in np.arange(-40, 40.1, 4):
                v = iou(s, tx, ty)
                if v > best[0]: best = (v, s, tx, ty)
    _, s0, tx0, ty0 = best
    for s in np.arange(s0 - 0.04, s0 + 0.041, 0.02):
        for tx in np.arange(tx0 - 3, tx0 + 3.1, 1):
            for ty in np.arange(ty0 - 3, ty0 + 3.1, 1):
                v = iou(s, tx, ty)
                if v > best[0]: best = (v, s, tx, ty)
    v, s, tx, ty = best; dz = float(np.percentile(X[:, 2], 95) - np.percentile(Y[:, 2], 95))
    rows.append(dict(k=k, id=H[k]["id"], src=key, name=H[k].get("src") or "", adjusted=ks in P["xforms"] and any(abs(a) > 1e-6 for a in P["xforms"][ks].get("p", [0, 0, 0])), dx=-float(tx), dy=-float(ty), dist=float(np.hypot(tx, ty)), size=round(1 / float(s), 2), dz=round(dz, 1), iou0=round(float(v0), 2), iou1=round(float(v), 2), c=X.mean(0).round(1).tolist(), co=Y.mean(0).round(1).tolist()))
os.makedirs(T + "check", exist_ok=True); json.dump(rows, open(T + "check/vs_ours.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
d = np.array([r["dist"] for r in rows]); sz = np.array([r["size"] for r in rows]); print(f"비교한 홀드 {len(rows)}개 (우리 번호가 없는 받은 조각 {len(skipped)}개는 건너뜀)")
print(f"  자리: 5cm 안 {int((d <= 5).sum())}개, 5~10cm {int(((d > 5) & (d <= 10)).sum())}개, 10~20cm {int(((d > 10) & (d <= 20)).sum())}개, 20cm 넘음 {int((d > 20).sum())}개 | 가운데값 {np.median(d):.0f}cm")
print(f"  크기: 우리 것의 0.9~1.1배 {int(((sz >= 0.9) & (sz <= 1.1)).sum())}개, 1.1배 넘게 큼 {int((sz > 1.1).sum())}개, 0.9배보다 작음 {int((sz < 0.9).sum())}개")
print("  홀드             넣은 것  어긋남(가로,세로)cm  크기(배)  깊이차  겹침(지금→맞추면)  손조정")
for r in sorted(rows, key=lambda r: -r["dist"]): print(f"  {r['id']:6s} {r['name']:4s} {r['src']}   ({r['dx']:+5.0f},{r['dy']:+5.0f}) {r['dist']:4.0f}   {r['size']:.2f}   {r['dz']:+5.1f}   {r['iou0']:.2f} → {r['iou1']:.2f}   {'O' if r['adjusted'] else '-'}")
# ---- 그림
allv = np.concatenate([np.array(r["co"])[None, :2] for r in rows]); lo = allv.min(0) - 60; hi = allv.max(0) + 60; S2 = 3.0; W_, H_ = [int(v) for v in np.ceil((hi - lo) * S2)]; im = np.full((H_, W_, 3), 245, np.uint8)
def px(Z): q = (Z[:, :2] - lo) * S2; q[:, 1] = H_ - 1 - q[:, 1]; return q.astype(np.int32)
for ks, key in P["picks"].items():
    k = int(ks)
    if k not in H or key not in H[k]["cands"]: continue
    X, fx = world(k, key, P["xforms"].get(ks)); m = np.zeros((H_, W_), np.uint8); cv2.fillPoly(m, [t for t in px(X)[fx]], 1); col = np.array(P["colors"].get(ks) or H[k]["rgb"])[::-1]; im[m > 0] = (0.45 * im[m > 0] + 0.55 * col).astype(np.uint8)
for r in rows:
    Y, fy = world(r["k"], "O"); m = np.zeros((H_, W_), np.uint8); cv2.fillPoly(m, [t for t in px(Y)[fy]], 1); cn, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE); cv2.drawContours(im, cn, -1, (0, 0, 0), 1)
    a_ = px(np.array([r["c"]]))[0]; b_ = px(np.array([[r["c"][0] - r["dx"], r["c"][1] - r["dy"], 0]]))[0]
    if r["dist"] > 5: cv2.arrowedLine(im, tuple(int(v) for v in a_), tuple(int(v) for v in b_), (0, 0, 230), 2, tipLength=0.25)
    cv2.putText(im, r["name"] or r["id"], (int(a_[0]) - 14, int(a_[1]) + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 3); cv2.putText(im, r["name"] or r["id"], (int(a_[0]) - 14, int(a_[1]) + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 0), 1)
cv2.imwrite(T + "check/vs_ours.png", im); print("그림:", T + "check/vs_ours.png")
