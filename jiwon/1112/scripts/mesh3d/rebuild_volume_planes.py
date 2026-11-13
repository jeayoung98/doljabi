"""볼륨 조각을 평면 면들로 다시 만든다 (11/12 사용자: 오른쪽 벽 조각 21 '홀드 모양도 다 튀어나오고 구멍도 뚫렸잖아, 지금 위치·크기 감안해서 다시 만들어야지').
위에 붙어 있던 홀드를 떼어 내며 생긴 구멍·찢어진 조각을 없애려고, 지금 모양(받은 3D)의 윗면 높이 지도에서 평평한 면들을 RANSAC 으로 찾고
윗면 = 성한 칸은 그대로, 구멍·튀어나온 칸은 가장 가까운 성한 면의 평면으로 메움, 바닥 윤곽 = 지금 윤곽의 볼록 껍질 로 새 메시를 만든다.
같은 자리 좌표(abh)로 만들어 'M' 후보로 넣으므로 지금 손 조정(자리·크기·각도)이 그대로 적용됨.
사용: python rebuild_volume_planes.py 5121 [--src R]"""
import sys, json, os, numpy as np, cv2
from scipy import ndimage
from wall_state import Wall, O_, T
k = int(sys.argv[1]); SRC = sys.argv[sys.argv.index("--src") + 1] if "--src" in sys.argv else "R"
Wl = Wall(); h = Wl.H[k]; r = h["cands"][SRC]; ab = Wl.CV[r["v0"]:r["v0"] + r["nv"]].astype(float); F = Wl.CF[r["f0"]:r["f0"] + r["nf"]].astype(int); F = F - (F.min() if F.min() >= r["v0"] else 0)
CS = 0.5; lo = ab[:, :2].min(0) - 2; sh = (np.ceil((ab[:, :2].max(0) + 2 - lo) / CS) + 1).astype(int)
tri = ab[F]; rg = np.random.default_rng(0); ar = np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1) / 2; N = 2_000_000; fi = rg.choice(len(F), N, p=ar / ar.sum()); r1 = np.sqrt(rg.random(N)); r2 = rg.random(N); w = np.stack([1 - r1, r1 * (1 - r2), r1 * r2], 1); Q = (tri[fi] * w[:, :, None]).sum(1)
tt = np.full(sh[::-1], -1e9); ij = ((Q[:, :2] - lo) / CS).astype(int); np.maximum.at(tt, (ij[:, 1], ij[:, 0]), Q[:, 2]); has = tt > -1e8
mask = ndimage.binary_fill_holes(ndimage.binary_closing(has, iterations=2)); hull = cv2.convexHull(np.argwhere(mask)[:, ::-1].astype(np.int32)); fp = np.zeros_like(mask, np.uint8); cv2.fillPoly(fp, [hull], 1); fp = fp.astype(bool)
tf_ = np.where(has, tt, 0.0); clo = ndimage.grey_closing(tf_, size=int(12 / CS)); opn = ndimage.grey_opening(np.where(has, tt, tf_.max()), size=int(6 / CS))
bad = has & (((clo - tf_) > 2.0) | ((tf_ - opn) > 2.0)); bad = ndimage.binary_dilation(bad, iterations=int(1.5 / CS)) & fp; print(f"구멍·튀어나온 칸 {bad.sum() * CS * CS:.0f}cm² (전체 {fp.sum() * CS * CS:.0f}cm²)")      # 큰 닫기로 메운 높이보다 2cm 넘게 낮은 칸 = 구멍, 열기보다 2cm 넘게 높은 칸 = 튀어나온 조각
bad = bad & ("--hf" not in sys.argv)      # 작은 홀드는 그 자체가 솟은 덩이라 구멍·조각 찾기를 안 씀
good = has & ~bad
yy, xx = np.nonzero(good); A = np.c_[lo[0] + (xx + 0.5) * CS, lo[1] + (yy + 0.5) * CS]; Z = tt[yy, xx]; free = np.ones(len(Z), bool); planes = []
for _ in range(0 if "--hf" in sys.argv else 10):                                               # 평평한 면 차례로 찾기
    idx = np.nonzero(free)[0]
    if len(idx) < 400: break
    best = None
    for _ in range(1500):
        s = idx[rg.choice(len(idx), 3, replace=False)]; M_ = np.c_[A[s], np.ones(3)]
        if abs(np.linalg.det(M_)) < 1e-3: continue
        c = np.linalg.solve(M_, Z[s]); inl = np.abs(A[idx] @ c[:2] + c[2] - Z[idx]) < 0.5
        if best is None or inl.sum() > best[0]: best = (inl.sum(), c, idx[inl])
    if best[0] < 400: break
    sel = best[2]; c, *_ = np.linalg.lstsq(np.c_[A[sel], np.ones(len(sel))], Z[sel], rcond=None); planes.append(c); free[np.abs(A @ c[:2] + c[2] - Z) < 0.6] = False
    print(f"  면 {len(planes)}: 점 {len(sel)}, 기울기 {np.degrees(np.arctan(np.hypot(*c[:2]))):.0f}°")
if "--hf" in sys.argv:                                            # 작은 홀드(평면 면이 아닌 것): 윗면 높이 지도 그대로, 빈 칸만 이웃으로 메우고 살짝 고름 → 밑의 찢어진 테두리·속 구멍 없음
    _, (iy, ix) = ndimage.distance_transform_edt(~good, return_indices=True); tf2 = np.where(good, tt, tt[iy, ix]); tf2 = ndimage.median_filter(tf2, size=3); planes = [np.array([0.0, 0.0, 0.0])]
PL = np.array(planes); GX, GY = np.meshgrid(lo[0] + (np.arange(sh[0]) + 0.5) * CS, lo[1] + (np.arange(sh[1]) + 0.5) * CS)
PV = PL[:, 0][:, None, None] * GX + PL[:, 1][:, None, None] * GY + PL[:, 2][:, None, None]; res = np.abs(PV - np.where(good, tt, np.nan)[None]); lab = np.where(good, np.nanargmin(np.where(np.isnan(res), 1e9, res), 0), -1); okl = good & (np.take_along_axis(res, np.maximum(lab, 0)[None], 0)[0] < 1.2)
_, (iy, ix) = ndimage.distance_transform_edt(~okl, return_indices=True); lab_f = lab[iy, ix]; plane_h = np.take_along_axis(PV, lab_f[None], 0)[0]      # 구멍·빈 칸은 가장 가까운 '평면에 잘 맞는 칸'의 그 평면 높이
top = np.where(good, tt, plane_h) if "--hf" not in sys.argv else tf2; top = np.where(fp, np.maximum(top, 0.3), np.nan)
d = (top - np.where(has, tt, np.nan))[has & fp]; print(f"평면 {len(PL)}개 | 지금 윗면과 차: 1cm 안 {np.mean(np.abs(d) < 1):.0%}, 3cm 넘게 높음(구멍 메움) {np.mean(d > 3):.1%}, 3cm 넘게 낮음(튀어나온 것 없앰) {np.mean(d < -3):.1%}")
# ---- 메시: 윗면 칸 꼭짓점 + 바깥 테두리에서 바닥(h = BASE)까지 옆면
BASE = float(min(ab[:, 2].min(), -1.0)); ys_, xs_ = np.nonzero(fp); vid = -np.ones(fp.shape, int); vid[ys_, xs_] = np.arange(len(ys_)); nT = len(ys_)
VT = np.c_[GX[ys_, xs_], GY[ys_, xs_], top[ys_, xs_]]; c00 = fp[:-1, :-1] & fp[1:, :-1] & fp[:-1, 1:] & fp[1:, 1:]; jy, jx = np.nonzero(c00)
Ft = np.concatenate([np.stack([vid[jy, jx], vid[jy, jx + 1], vid[jy + 1, jx + 1]], 1), np.stack([vid[jy, jx], vid[jy + 1, jx + 1], vid[jy + 1, jx]], 1)])
e_ = np.concatenate([Ft[:, [0, 1]], Ft[:, [1, 2]], Ft[:, [2, 0]]]); _, inv_, cnt_ = np.unique(np.sort(e_, 1), axis=0, return_inverse=True, return_counts=True); be = e_[cnt_[np.ravel(inv_)] == 1]
bv = np.unique(be); cn_, _ = cv2.findContours(fp.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE); ct = max(cn_, key=len)[:, 0].astype(float)      # 바깥 테두리 꼭짓점을 매끈한 윤곽선 위로 옮김 (칸 계단 없애기)
ct = np.stack([ndimage.gaussian_filter1d(ct[:, 0], 3, mode="wrap"), ndimage.gaussian_filter1d(ct[:, 1], 3, mode="wrap")], 1); ctw = np.c_[lo[0] + (ct[:, 0] + 0.5) * CS, lo[1] + (ct[:, 1] + 0.5) * CS]
from scipy.spatial import cKDTree as _KD
_, ni = _KD(ctw).query(VT[bv, :2]); VT[bv, :2] = ctw[ni]
VB = VT.copy(); VB[:, 2] = BASE; V = np.r_[VT, VB]; Fs = np.concatenate([np.stack([be[:, 0], be[:, 0] + nT, be[:, 1] + nT], 1), np.stack([be[:, 0], be[:, 1] + nT, be[:, 1]], 1)])
Fb = Ft[:, ::-1] + nT; FF = np.r_[Ft, Fs, Fb].astype(np.int64)
tri2 = V[FF]; fn = np.cross(tri2[:, 1] - tri2[:, 0], tri2[:, 2] - tri2[:, 0]); print("윗면 법선 위쪽 비율", round(float((fn[:len(Ft), 2] > 0).mean()), 3), "| 꼭짓점", len(V), "면", len(FF))
nv0 = os.path.getsize(O_ + "cand_v.bin") // 12; nf0 = os.path.getsize(O_ + "cand_f.bin") // 12
with open(O_ + "cand_v.bin", "ab") as f_: f_.write(V.astype(np.float32).tobytes())
with open(O_ + "cand_f.bin", "ab") as f_: f_.write(FF.astype(np.uint32).tobytes())
cc_ = np.fromfile(O_ + "cand_c.bin", np.uint8, count=r["nv"] * 3, offset=r["v0"] * 3).reshape(-1, 3); col = np.median(cc_, 0).astype(np.uint8) if len(cc_) else np.array(h.get("rgb") or [150, 150, 150], np.uint8); print("색", col.tolist())      # 원래 후보의 꼭짓점 색 가운데값
with open(O_ + "cand_c.bin", "ab") as f_: f_.write(np.tile(col, (len(V), 1)).tobytes())
CD = json.load(open(O_ + "cand.json", encoding="utf-8")); hh = next(x for x in CD["holds"] if x["k"] == k); hh["cands"]["M"] = dict(v0=nv0, nv=len(V), f0=nf0, nf=len(FF), h0=0, iou=1.0); json.dump(CD, open(O_ + "cand.json", "w", encoding="utf-8"), ensure_ascii=False)
np.savez_compressed(os.environ.get("SCRATCH", ".") + f"/vol_planes_{k}.npz", V=V, F=FF, top=top, has=has, tt=tt, lo=lo)
print(f"→ 화면 자료 자리 {k} 에 'M' 후보로 넣음 (같은 자리 좌표, 지금 손 조정 그대로)")
