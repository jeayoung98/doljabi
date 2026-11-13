"""원본 점 구름(merged_photo_video.ply)에서 홀드 겉모양을 뽑아 만들고, 사진에서 보이는 속(위로 열린 손 넣는 구멍)을 판다.
(11/12 사용자: 버킷 모양을 그냥 지어서 넣었더니 '이따구로 하면 어떡하냐, 메시·점 구름 뽑은 거 비교해서 만들어야지')
 - 겉: 홀드 바닥면 좌표(u 가로, v 위 = 중력 반대, h 벽에서 높이)로 점 구름을 0.4cm 칸에 모아, 칸마다 가장 높은 점 = 겉면 높이 t(u,v). 윤곽 = 점이 있는 칸.
       점 구름이 성긴 홀드(--like H080)는 점이 촘촘한 비슷한 홀드의 겉모양을 본으로 쓰고, 그 홀드 점 구름에서 잰 윗 테두리(흰 초크 자리)에 맞춰 크기를 줄임.
 - 속: 사진처럼 위쪽이 열려 손이 들어가는 구멍. 겉면에서 --lip(앞 테두리 두께) 만큼, 둘레에서 --side 만큼 안쪽, 벽에서 --base 위를 비우고 위로 뚫음. 깊이는 --depth (세로 길이 비율), 1.5cm 보다 얇은 틈은 안 팜.
 - 놓는 자리: 점 구름 자리 그대로(= 우리 3D 의 그 홀드 자리). 4번 벽 화면 자료(composite/)의 'M' 후보로 넣고, 손 조정은 없앰(xf_patches.json 은 따로).
사용: python model_from_cloud.py H080 | H079 --like H080 --scale 0.92,0.86,0.97 --lipc 2.0,4.7 | N1 --at 23,-148 --r 5 --color mint --depth 0 --name "민트" --rgb 120,200,190
      (--depth 0 = 속을 안 팜)            python model_from_cloud.py H079 --like H080 --scale 0.92,0.86,0.97 --lipc 2.0,4.7"""
import sys, json, os, numpy as np, open3d as o3d
from scipy import ndimage
from skimage.measure import marching_cubes
from wall_state import Wall, O_, T
args = sys.argv[1:]; hid = args[0]; k = int(hid[1:]) + (8900 if hid[0] == "N" else 0); opt = lambda nm, d: type(d)(args[args.index(nm) + 1]) if nm in args else d      # N1, N2… = 우리 3D 에 번호가 없는 새 홀드 (화면 자리 8901…)
AT = [float(x) for x in opt("--at", "").split(",")] if "--at" in args else None; AR = opt("--r", 6.0); COLOR = opt("--color", "")      # --at x,y --r cm: 우리 3D 번호 대신 그 자리 둘레에서 점을 고름, --color mint|blue|black: 그 색 점만
B = "out/mesh3d/bkred_1102/"; fr = json.load(open(B + "final/frame.json", encoding="utf-8")); Rf = np.array([fr["right_world"], fr["up_world"], fr["plane_normal_world"]]); Wl = Wall()
G = np.array(json.load(open(B + "final/sim_export/holds_wall_cm.json", encoding="utf-8"))["wall"]["gravity_unit_in_wall_frame"]); M = np.load(B + "final/relief_mesh.npz"); RV, RL = M["V"].astype(float), M["L"].astype(int)
_PC = []
def cloud():
    if not _PC: pc = o3d.io.read_point_cloud(B + "merged_photo_video.ply"); _PC.append(((np.asarray(pc.points) - fr["plane_point_world"]) @ Rf.T * fr["cm_per_unit"] - fr["origin_offset_cm"], (np.asarray(pc.colors) * 255).astype(np.uint8)))
    return _PC[0]
def cand_pts(kk, key):                                           # --pts-cand O: 점 구름 대신 화면 자료의 그 후보 모양(우리 3D 등) 꼭짓점을 점으로 씀 (11/13 사용자 'H1003 우리 3D 모양 참고')
    CDp = json.load(open(O_ + "cand.json", encoding="utf-8")); hp = next(h for h in CDp["holds"] if h["k"] == kk); cp = hp["cands"][key]
    Vp = np.fromfile(O_ + "cand_v.bin", np.float32, cp["nv"] * 3, offset=cp["v0"] * 12).reshape(-1, 3).astype(float); Xp = np.array(hp["o"]) + Vp[:, :1] * np.array(hp["e1"]) + Vp[:, 1:2] * np.array(hp["e2"]) + Vp[:, 2:] * np.array(hp["n"])
    return Xp, np.full((len(Xp), 3), 130, np.uint8)
def frame_of(kk):                                                  # 그 홀드 자리의 벽면과 방향 (우리 3D 의 그 홀드 꼭짓점 기준)
    Vk = RV[RL == kk] if AT is None else np.array([[AT[0] + AR * np.cos(t), AT[1] + AR * np.sin(t), float(Wl.wz([AT[0], AT[1]])[0])] for t in np.linspace(0, 2 * np.pi, 240)] + [[AT[0], AT[1], float(Wl.wz([AT[0], AT[1]])[0])]]); c = Vk.mean(0); wp = Wl.W[Wl.kt.query_ball_point(c[:2], 16.0)] if "--plane-label" not in args else RV[(RL == int(opt("--plane-label", ""))) & (np.linalg.norm(RV[:, :2] - c[:2], axis=1) < 14.0)]; wc = wp.mean(0); n = np.linalg.svd(wp - wc)[2][2]; n = n if n[2] > 0 else -n; up = -G - (-G @ n) * n; up /= np.linalg.norm(up); e1 = np.cross(up, n); e1 /= np.linalg.norm(e1)
    loc = lambda X: np.stack([(X - wc) @ e1, (X - wc) @ up, (X - wc) @ n], 1); return wc, e1, up, n, loc, loc(Vk)
def hold_points(kk):                                              # 그 홀드의 점: 우리 3D 의 그 홀드 윤곽(+2.5cm) 안, 벽에서 0.8cm 넘게 위, 빨간 테이프·이웃 홀드 색 빼고
    wc, e1, up, n, loc, vk = frame_of(kk); P, C = cloud() if "--pts-cand" not in args else cand_pts(kk, opt("--pts-cand", "O")); sel = np.linalg.norm(P - (wc + n * 4), axis=1) < 26; q = loc(P[sel]); col = C[sel].astype(int)
    CS = 0.4; lo = vk[:, :2].min(0) - 6; sh = (np.ceil((vk[:, :2].max(0) + 6 - lo) / CS) + 1).astype(int); fp = np.zeros(sh[::-1], bool); ij = ((vk[:, :2] - lo) / CS).astype(int); fp[ij[:, 1], ij[:, 0]] = True
    fp = ndimage.binary_dilation(ndimage.binary_fill_holes(ndimage.binary_closing(fp, iterations=3)), iterations=int((2.5 if AT is None else 0.5) / CS)); qi = ((q[:, :2] - lo) / CS).astype(int); ok = (qi >= 0).all(1) & (qi[:, 0] < sh[0]) & (qi[:, 1] < sh[1]); inside = np.zeros(len(q), bool); inside[ok] = fp[qi[ok, 1], qi[ok, 0]]
    red = (col[:, 0] > col[:, 1] + 60) & (col[:, 0] > col[:, 2] + 60); yel = (col[:, 0] > 150) & (col[:, 1] > 120) & (col[:, 2] < 90); m = inside & (q[:, 2] > 0.8) & (~red | (COLOR == "pink")) & (~yel | (COLOR == "yellow"))
    if COLOR: r_, g_, b_ = col[:, 0], col[:, 1], col[:, 2]; m &= dict(mint=(g_ > r_ + 15) & (b_ > r_ + 10) & (g_ > b_ - 12), blue=(b_ > r_ + 35) & (b_ > g_ + 5), bluewhite=((b_ > r_ + 35) & (b_ > g_ + 5)) | (col.min(1) > 160), pink=(r_ > g_ + 35) & (r_ > 120), yellow=(r_ > 150) & (g_ > 110) & (b_ < 110), black=(col.max(1) < 95) | (col.min(1) > 160))[COLOR]
    return q[m], col[m], (wc, e1, up, n), vk
def surface(q, CS=0.4):                                           # 칸마다 가장 높은 점 → 겉면 높이, 윤곽
    lo = q[:, :2].min(0) - 3; sh = (np.ceil((q[:, :2].max(0) + 3 - lo) / CS) + 1).astype(int); t = np.full(sh[::-1], -1.0); ij = ((q[:, :2] - lo) / CS).astype(int); np.maximum.at(t, (ij[:, 1], ij[:, 0]), q[:, 2])
    has = t > 0; it = 4 if has.mean() > 0.25 else int(np.ceil(1.2 / CS)); fp = ndimage.binary_fill_holes(ndimage.binary_erosion(ndimage.binary_dilation(has, iterations=it), iterations=it - 1));      # 점이 성기면(칸의 25% 미만) 더 넓게 이어 붙임 lab, nl = ndimage.label(fp); fp = lab == (1 + np.argmax(ndimage.sum(fp, lab, range(1, nl + 1))))
    iy, ix = ndimage.distance_transform_edt(~has, return_indices=True)[1]; tf = np.where(has, t, t[iy, ix]); tf = ndimage.median_filter(tf, size=5); tf = ndimage.gaussian_filter(tf, 1.0 / CS)
    fp = ndimage.gaussian_filter(fp.astype(float), 0.8 / CS) > 0.5; return lo, CS, tf, fp
def lip_center(q, col):                                           # 윗 테두리(흰 초크 자리)의 가운데와 폭
    w = (col.min(1) > 165) & (q[:, 2] > 2.0); p = q[w]
    if len(p) < 5: return np.array([np.median(q[:, 0]), np.percentile(q[:, 1], 70)]), float(np.ptp(q[:, 0])), 0      # 흰 테두리가 없는 홀드
    return np.array([np.percentile(p[:, 0], 50), np.percentile(p[:, 1], 70)]), float(np.percentile(p[:, 0], 97) - np.percentile(p[:, 0], 3)), int(w.sum())
q, col, (wc, e1, up, n), vk = hold_points(k); lc, lw, nw = lip_center(q, col); print(f"{hid}: 홀드 점 {len(q)}개, 흰 테두리 점 {nw}개 (폭 {lw:.1f}cm, 가운데 u {lc[0]:+.1f} v {lc[1]:+.1f})")
if "--like" in args:                                              # 점이 성긴 홀드: 촘촘한 홀드의 겉모양을 본으로, 흰 테두리 가운데를 맞추고 크기만 바꿈
    if "--lipc" in args: lc = np.array([float(x) for x in opt("--lipc", "").split(",")])      # 점이 너무 성겨 흰 테두리 가운데가 한쪽으로 쏠릴 때 직접 줌 (u,v)
    k2 = int(opt("--like", "")[1:]); q2, col2, _, _ = hold_points(k2); lc2, lw2, _ = lip_center(q2, col2); sx, sy, sz = [float(x) for x in opt("--scale", "1,1,1").split(",")]
    q = np.stack([lc[0] + (q2[:, 0] - lc2[0]) * sx, lc[1] + (q2[:, 1] - lc2[1]) * sy, q2[:, 2] * sz], 1); print(f"  점이 성겨서 H{k2:03d} 의 겉모양을 본으로 씀 (배율 가로 {sx} 세로 {sy} 높이 {sz}, 본의 흰 테두리 폭 {lw2:.1f} → {lw2 * sx:.1f}cm, 이 홀드 점 구름에서 잰 폭 {lw:.1f}cm)")
c2_ = q[:, :2] - q[:, :2].mean(0); ev_, EV_ = np.linalg.eigh(c2_.T @ c2_); AX = EV_[:, 1] * np.sign(EV_[1, 1] or 1); print(f"  점 구름 윤곽의 긴 축: 위에서 {np.degrees(np.arctan2(AX[0], AX[1])):+.0f}° (−면 왼쪽으로 기움), 긴/짧은 {np.sqrt(ev_[1] / max(ev_[0], 1e-9)):.2f}")
if "--open" in args:                                              # 손 넣는 구멍이 열리는 쪽 (벽면 위 각도: 90 = 위, 180 = 왼쪽, 225 = 왼쪽 아래). auto = 긴 축에 수직인 두 쪽 가운데 왼쪽 아래 (11/12 사용자: 파랑 H124 는 왼쪽 아래 대각선으로 손가락이 들어감)
    ov = opt("--open", "auto"); nr_ = np.array([AX[1], -AX[0]]); nr_ = nr_ if nr_[0] + nr_[1] < 0 else -nr_; ang = float(np.degrees(np.arctan2(nr_[1], nr_[0]))) if ov == "auto" else float(ov)
    d2 = np.array([np.cos(np.radians(ang)), np.sin(np.radians(ang))]); upn = d2[0] * e1 + d2[1] * up; e1n = np.cross(upn, n); e1n /= np.linalg.norm(e1n)
    q = np.c_[q[:, 0] * (e1 @ e1n) + q[:, 1] * (up @ e1n), q[:, 0] * (e1 @ upn) + q[:, 1] * (up @ upn), q[:, 2]]; e1, up = e1n, upn; print(f"  구멍이 열리는 쪽: 벽면 위 {ang:.0f}° (90 = 위, 180 = 왼쪽)")
if "--size" in args:                                              # 점이 너무 성겨 윤곽도 못 믿을 때: 그 자리(점들의 가운데)에 사진에서 잰 크기(가로,세로 cm)의 둥근 네모 윤곽
    SW, SH = [float(x) for x in opt("--size", "").split(",")]; cq = np.median(q[:, :2], 0) if len(q) >= 10 else np.zeros(2); CS = 0.25; lo = cq - np.array([SW, SH]) / 2 - 3; gx, gy = np.meshgrid(np.arange(int((SW + 6) / CS)), np.arange(int((SH + 6) / CS)))
    uu_, vv_ = lo[0] + (gx + 0.5) * CS - cq[0], lo[1] + (gy + 0.5) * CS - cq[1]; fp = (np.abs(uu_ / (SW / 2)) ** 3 + np.abs(vv_ / (SH / 2)) ** 3) <= 1.0; tf = np.zeros(fp.shape); print(f"  윤곽은 사진 크기 {SW}×{SH}cm, 자리는 점 {len(q)}개의 가운데")
else: lo, CS, tf, fp = surface(q)
if "--dome" in args:                                             # 점이 너무 성겨 높이를 못 믿을 때: 윤곽만 점 구름에서, 높이는 둥근 덩이 (높이 = --dome cm, 0 이면 점 높이의 90%)
    HT = opt("--dome", 0.0) or float(np.clip(np.percentile(q[:, 2], 90), 2.5, 5.0)); dd = ndimage.distance_transform_edt(fp) * CS; tf = np.where(fp, HT * np.sqrt(np.clip(1 - (1 - np.clip(dd / max(dd.max(), 1e-6), 0, 1)) ** 2.2, 0, 1)), 0.0); tf = ndimage.gaussian_filter(tf, 0.3 / CS)
FAC = np.zeros(fp.shape, bool)
if "--facet" in args:                                             # 확실히 꺾이는 면: 사진에서 꺾이는 선 아래쪽 영역(u,v 다각형)을 점 구름에 평면으로 맞추고, 윗면과 만나는 선이 날카롭게 (11/12 사용자: H099 아랫면에 확실히 꺾이는 면이 있음)
    from matplotlib.path import Path
    poly = [tuple(float(x) for x in pt.split(",")) for pt in opt("--facet", "").split(";")]; inF = Path(poly).contains_points(q[:, :2]); A_ = np.c_[q[inF, :2], np.ones(inF.sum())]; inl_ = np.ones(inF.sum(), bool)
    for _ in range(4): fco = np.linalg.lstsq(A_[inl_], q[inF, 2][inl_], rcond=None)[0]; r_ = np.abs(A_ @ fco - q[inF, 2]); inl_ = r_ < max(0.3, 2.5 * np.median(r_[inl_]))
    GY, GX = np.mgrid[:fp.shape[0], :fp.shape[1]]; GU, GV = lo[0] + (GX + 0.5) * CS, lo[1] + (GY + 0.5) * CS; PL = fco[0] * GU + fco[1] * GV + fco[2]
    qo = q[~inF]; tt = np.full(fp.shape, -1.0); ij_ = ((qo[:, :2] - lo) / CS).astype(int); okk = (ij_ >= 0).all(1) & (ij_[:, 0] < fp.shape[1]) & (ij_[:, 1] < fp.shape[0]); np.maximum.at(tt, (ij_[okk, 1], ij_[okk, 0]), qo[okk, 2])
    hz = tt > 0; iy_, ix_ = ndimage.distance_transform_edt(~hz, return_indices=True)[1]; top = ndimage.gaussian_filter(ndimage.median_filter(np.where(hz, tt, tt[iy_, ix_]), size=5), 1.0 / CS)      # 꺾이는 면 밖의 점들로만 만든 윗면 (꺾인 곳이 뭉개지지 않게)
    inP = Path(poly).contains_points(np.c_[GU.ravel(), GV.ravel()]).reshape(fp.shape); FAC = ndimage.binary_dilation(inP, iterations=int(2.0 / CS)); tf = np.where(FAC, np.minimum(top, PL), top); fp = fp & (tf > 0.2)
    print(f"  꺾이는 면: 점 {inF.sum()}개(맞은 {inl_.sum()}), 기울기 {np.degrees(np.arctan(np.hypot(fco[0], fco[1]))):.0f}°, 잔차 {np.median(r_[inl_]):.2f}cm")
if "--fit-outline" in args:                                       # 윤곽을 둥근 네모로 맞춤 (점 구름 윤곽의 긴 축 방향·길이 그대로, 모서리 둥글기 = 지수 n, 2 = 타원, 클수록 네모) (11/12 사용자: H062·H063 '가로로 긴 네모에 가까운 동그란 모양')
    NX = opt("--fit-outline", 3.0); yy_, xx_ = np.nonzero(fp); P2 = np.stack([lo[0] + (xx_ + 0.5) * CS, lo[1] + (yy_ + 0.5) * CS], 1); c2 = P2.mean(0); ev2, EV2 = np.linalg.eigh(np.cov((P2 - c2).T)); a2, b2 = EV2[:, 1], EV2[:, 0]
    sa, sb = (P2 - c2) @ a2, (P2 - c2) @ b2; A2, B2 = (np.percentile(sa, 99) - np.percentile(sa, 1)) / 2, (np.percentile(sb, 99) - np.percentile(sb, 1)) / 2; ca, cb = (np.percentile(sa, 99) + np.percentile(sa, 1)) / 2, (np.percentile(sb, 99) + np.percentile(sb, 1)) / 2
    GY2, GX2 = np.mgrid[:fp.shape[0], :fp.shape[1]]; Q2 = np.stack([lo[0] + (GX2 + 0.5) * CS, lo[1] + (GY2 + 0.5) * CS], -1) - c2; fp = (np.abs((Q2 @ a2 - ca) / A2) ** NX + np.abs((Q2 @ b2 - cb) / B2) ** NX) <= 1.0
    print(f"  윤곽을 둥근 네모로: {2 * A2:.1f} × {2 * B2:.1f}cm, 긴 축 위에서 {np.degrees(np.arctan2(a2[0], a2[1])):+.0f}°, 지수 {NX}")
if "--outline-size" in args:                                      # 윤곽을 사진에서 본 달걀꼴로: 긴 길이,짧은 길이,긴 축 각도(위에서, -면 왼쪽으로 기움)[,지수]. 가운데는 점 구름 점들의 가운데 (11/12 사용자: H064 오른쪽 위 파랑 '모양이 사진이랑 다름')
    OS_ = [float(x) for x in opt("--outline-size", "").split(",")]; th_ = np.radians(OS_[2]); NX_ = OS_[3] if len(OS_) > 3 else 2.2; a3 = np.array([np.sin(th_), np.cos(th_)]); b3 = np.array([a3[1], -a3[0]]); c3 = q[:, :2].mean(0)
    GY3, GX3 = np.mgrid[:fp.shape[0], :fp.shape[1]]; Q3 = np.stack([lo[0] + (GX3 + 0.5) * CS, lo[1] + (GY3 + 0.5) * CS], -1) - c3; fp = (np.abs((Q3 @ a3) / (OS_[0] / 2)) ** NX_ + np.abs((Q3 @ b3) / (OS_[1] / 2)) ** NX_) <= 1.0
    print(f"  윤곽을 달걀꼴로: {OS_[0]} × {OS_[1]}cm, 긴 축 위에서 {OS_[2]:+.0f}°, 지수 {NX_}")
if "--outline-poly" in args:                                      # 사용자가 그린 윤곽(u,v 다각형, 벽면 위 cm, 가운데 = 그 자리 중심)을 그대로 (11/12 사용자: H064 오른쪽 위 파랑 '이렇게 생겼음' 그림)
    from matplotlib.path import Path as _Path
    PL_ = np.array([[float(x) for x in pt.split(",")] for pt in opt("--outline-poly", "").split(";")])
    if "--poly-xy" in args: PX_ = np.c_[PL_, Wl.wz(PL_)]; PL_ = np.stack([(PX_ - wc) @ e1, (PX_ - wc) @ up], 1)      # 다각형이 벽 x,y(cm) 좌표로 주어졌을 때 (사진에서 딴 윤곽)
    hi_ = lo + np.array(fp.shape[::-1]) * CS; pL_ = np.maximum(np.ceil((lo - (PL_.min(0) - 2)) / CS), 0).astype(int); pR_ = np.maximum(np.ceil(((PL_.max(0) + 2) - hi_) / CS), 0).astype(int)      # 윤곽이 점 범위보다 크면 칸을 넓힘 (점이 듬성한 홀드에서 윤곽이 잘리던 것)
    tf = np.pad(tf, ((pL_[1], pR_[1]), (pL_[0], pR_[0])), mode="edge"); fp = np.pad(fp, ((pL_[1], pR_[1]), (pL_[0], pR_[0]))); FAC = np.pad(FAC, ((pL_[1], pR_[1]), (pL_[0], pR_[0]))); lo = lo - pL_ * CS
    GY4, GX4 = np.mgrid[:fp.shape[0], :fp.shape[1]]
    fp = _Path(PL_).contains_points(np.stack([lo[0] + (GX4.ravel() + 0.5) * CS, lo[1] + (GY4.ravel() + 0.5) * CS], 1)).reshape(fp.shape); print(f"  윤곽을 그림대로: 꼭짓점 {len(PL_)}개, 가로 {np.ptp(PL_[:, 0]):.1f} · 세로 {np.ptp(PL_[:, 1]):.1f}cm")
if "--dome" in args and any(x in args for x in ("--outline-poly", "--outline-size", "--fit-outline")):      # 윤곽을 바꿨으면 둥근 덩이 높이도 새 윤곽으로 다시 (전에는 옛 윤곽 기준이라 새 윤곽 가장자리가 조각났음)
    dd = ndimage.distance_transform_edt(fp) * CS; tf = np.where(fp, HT * np.sqrt(np.clip(1 - (1 - np.clip(dd / max(dd.max(), 1e-6), 0, 1)) ** 2.2, 0, 1)), 0.0)
if "--smooth-outline" in args: fp = ndimage.gaussian_filter(fp.astype(float), opt("--smooth-outline", 1.0) / CS) > 0.5; tf = np.where(fp, np.maximum(tf, 0.3), 0.0)      # 외곽선의 잔 울퉁불퉁을 없앰
if "--edge-smooth" in args:      # 가장자리 띠(윤곽에서 --taper+1cm 안쪽)의 높이를 고르게 → 윗면과 옆면 만나는 테두리가 울퉁불퉁하지 않게 (11/12 사용자 H053 '외곽선 울퉁불퉁한 거 줄여줘')
    ES = opt("--edge-smooth", 1.5); de2_ = ndimage.distance_transform_edt(fp) * CS; ts_ = ndimage.gaussian_filter(np.where(fp, tf, 0.0), ES / CS) / np.maximum(ndimage.gaussian_filter(fp.astype(float), ES / CS), 1e-6); b_ = np.clip(1 - de2_ / (opt("--taper", 2.5) + 1.0), 0, 1); tf = np.where(fp, b_ * ts_ + (1 - b_) * tf, 0.0)
tf0_ = tf.copy()
if "--taper" in args:                                            # 가장자리를 둥글게 낮춤 (슬로퍼처럼 벽까지 비스듬히): 윤곽에서 --taper cm 안쪽까지 높이를 줄임. 점 구름이 한쪽에서 끊겨 절벽처럼 서는 것을 막음
    TP = opt("--taper", 2.5); de_ = ndimage.distance_transform_edt(fp) * CS; GV_ = lo[1] + (np.arange(fp.shape[0])[:, None] + 0.5) * CS + 0 * fp; VT_ = np.where(fp, GV_, -1e9).max(0)[None, :]; TOPB = GV_ > VT_ - opt("--depth", 0.55) * np.ptp(GV_[fp]) - 1.0      # 손 넣는 구멍이 있는 위쪽 띠는 낮추지 않음 (구멍이 위로 열려야 하므로)
    tf = np.where(fp, np.where(FAC | (TOPB & (opt("--depth", 0.55) > 0)), tf, tf * np.sqrt(np.clip((de_ - 0.9 * CS) / TP, 0, 1) * (2 - np.clip((de_ - 0.9 * CS) / TP, 0, 1)))), 0.0)      # 꺾이는 면은 그대로 벽까지
if "--taper" in args and "--keep-cloud" in args:      # 점 구름이 실제로 있는 칸은 낮추지 않음 → 점이 없는 옆면(가려진 쪽)만 벽까지 둥글게 (11/12 사용자 H053 '메시 보고 모양 다시')
    qi_ = ((q[:, :2] - lo) / CS).astype(int); ok_ = (qi_ >= 0).all(1) & (qi_[:, 0] < fp.shape[1]) & (qi_[:, 1] < fp.shape[0]); sup_ = np.zeros(fp.shape, bool); sup_[qi_[ok_, 1], qi_[ok_, 0]] = True; sup_ = ndimage.binary_closing(sup_, iterations=2); w_ = ndimage.gaussian_filter(sup_.astype(float), opt("--keep-blur", 0.6) / CS); tf = np.where(fp, np.maximum(tf, w_ * tf0_ + (1 - w_) * tf), 0.0)
if "--hmax" in args: tf = np.where(fp, tf * min(1.0, opt("--hmax", 2.0) / max(float(tf[fp].max()), 1e-6)), 0.0)      # 튀어나온 높이를 최대 --hmax cm 로 (점 구름 높낮이 모양은 비율 그대로 낮춤) (11/12 사용자 H062·H063 '2cm로 낮춰')
BACK = np.full(fp.shape, -0.5)
if "--lean" in args:                                              # 윗부분이 벽에서 떨어져 기울어진 홀드 (11/12 사용자 H099 옆 단면 그림): 아래쪽(비율 LF 까지)만 벽에 붙고, 그 위는 뒷면이 기울기 SL 로 벽에서 멀어지되 겉면에서 LL 두께는 남김 → 윗부분은 벽과 틈이 있는 판, 손이 위에서 들어감
    LF, LL, SL = [float(x) for x in opt("--lean", "0.4,1.4,0.6").split(",")]; GVv = lo[1] + (np.arange(fp.shape[0])[:, None] + 0.5) * CS + 0 * fp; vmin_, vmax_ = GVv[fp].min(), GVv[fp].max(); VC = vmin_ + LF * (vmax_ - vmin_)
    BACK = np.where(GVv > VC, np.minimum((GVv - VC) * SL, tf - LL), -0.5); BACK = np.maximum(BACK, -0.5)
    cut = fp & (GVv > VC + 0.5 * (vmax_ - VC)) & (tf - LL < 1.0); fp = fp & ~cut                                   # 위 끝의 얇은 띠(겉면이 벽 쪽으로 내려온 곳)는 잘라 틈이 위로 열리게
    gap = BACK[fp & (GVv > VC)]; print(f"  뒷면: 아래 {LF:.0%}(v ≤ {VC:+.1f})만 벽에 붙고 그 위는 {np.degrees(np.arctan(SL)):.0f}° 로 벽에서 떨어짐(겉 두께 {LL}cm 남김), 벽과의 틈 가운데값 {np.median(gap):.1f}cm 최대 {gap.max():.1f}cm, 위 끝 얇은 띠 {cut.sum() * CS * CS:.0f}cm² 잘라 냄")
ys, xs = np.nonzero(fp); uu = lo[0] + (xs + 0.5) * CS; vv = lo[1] + (ys + 0.5) * CS; print(f"  겉모양: 가로 {np.ptp(uu):.1f} · 세로 {np.ptp(vv):.1f}cm, 가장 높은 곳 {tf[fp].max():.1f}cm")
# ---- 속 파기: 위로 열린 구멍
LIP, SIDE, BASE, DEP = opt("--lip", 1.8), opt("--side", 1.5), opt("--base", -1.0), opt("--depth", 0.55)      # base < 0: 구멍 뒤에 판이 없고 벽이 바로 구멍의 뒷면 (11/12 사용자: 뒷벽 없애고 벽에 바로 붙이는 형식)
dedge = ndimage.distance_transform_edt(fp) * CS; Hh = float(np.ptp(vv)); vtop_col = np.full(fp.shape[1], -1e9);
for x in np.unique(xs): vtop_col[x] = vv[xs == x].max()
VG = lo[1] + (np.arange(fp.shape[0]) + 0.5)[:, None] * CS + 0 * xs.max(); vtop = vtop_col[None, :]; inner = (dedge > SIDE) | ((VG > vtop - SIDE - 0.01) & (ndimage.distance_transform_edt(fp | (VG > vtop)) * CS > SIDE))     # 위쪽 가장자리는 막지 않음(열림)
cav2 = inner & (VG > vtop - DEP * Hh) & (tf - LIP - max(BASE, 0.0) > opt("--minslot", 1.5))      # --minslot: 이보다 얇은 틈은 안 팜
gh = np.arange(-1.5, tf[fp].max() + 1.5, CS); Hg = gh[None, None, :]; T3 = tf[:, :, None]
solid = fp[:, :, None] & (Hg <= T3) & (Hg >= BACK[:, :, None]); cav = cav2[:, :, None] & (Hg > BASE) & (Hg < T3 - LIP)
top_open = (VG > vtop - 0.01)[:, :, None] & (Hg > BASE) & (Hg < T3 - LIP) & ndimage.binary_dilation(cav2, iterations=2)[:, :, None]                           # 위 가장자리를 뚫어 구멍을 밖으로 엶
if "--frac" in args or True:                                       # 높이를 칸 단위로 자르지 않고 칸 안의 비율로 채움 → 겉면에 층(계단 무늬)이 안 생김 (11/12 사용자: H086 '왜 이렇게 층이 생김')
    fT = np.clip((T3 - Hg) / CS + 0.5, 0, 1); fB = np.clip((Hg - BACK[:, :, None]) / CS + 0.5, 0, 1); fC = np.clip((T3 - LIP - Hg) / CS + 0.5, 0, 1) * np.clip((Hg - BASE) / CS + 0.5, 0, 1)
    open2d = (cav2 | ((VG > vtop - 0.01) & ndimage.binary_dilation(cav2, iterations=2)))[:, :, None]; occ = (fp[:, :, None] * fT * fB * (1 - open2d * fC)).astype(np.float32)
else: occ = (solid & ~cav & ~top_open).astype(np.float32)
occ = np.pad(occ, 3); occ = ndimage.gaussian_filter(occ, opt("--blur", 0.45) / CS); lb_, nb_ = ndimage.label(occ > 0.5); occ = np.where(lb_ == 1 + np.argmax(ndimage.sum(occ > 0.5, lb_, range(1, nb_ + 1))), occ, 0.0) if nb_ > 1 else occ; verts, faces, _, _ = marching_cubes(occ, 0.5, spacing=(CS, CS, CS)); verts -= 3 * CS
loc = np.stack([lo[0] + verts[:, 1] + 0.5 * CS, lo[1] + verts[:, 0] + 0.5 * CS, gh[0] + verts[:, 2]], 1); lab, nl = ndimage.label(occ > 0.5)
cw = cav2.sum() * CS * CS; print(f"  속: 구멍 넓이 {cw:.0f}cm² (정면에서), 깊이 위에서 {DEP * Hh:.1f}cm 까지, 앞 테두리 {LIP} · 옆 {SIDE}cm 남김, {'벽쪽 판 ' + str(BASE) + 'cm' if BASE > 0 else '뒤는 벽이 바로 막음(판 없음)'} | 덩어리 {nl}개")
if "--hmesh" in args:                                             # 높이 지도 두 장(윗면 T, 아랫면 B)에서 바로 메시: 칸 덩어리를 거치지 않아 겉면에 층이 안 생김 (11/12 사용자 H086 '층 없애 줘'). 속 주머니(--depth)는 못 만들고, 가장자리 밑 손가락 홈(--slot)은 됨
    import cv2
    from scipy.spatial import cKDTree as _KD
    Bm = np.maximum(BACK, -0.5)
    if "--slot" in args:                                          # 가장자리 밑 손가락 홈: 방향(벽면 위 각도)을 보는 가장자리에서 안쪽 SD cm 까지, 가장자리에서 높이 SH 로 띄우고 안쪽으로 갈수록 벽에 닿게 (11/12 사용자 H086 노란 표시 자리)
        SA, SH, SD, SCOS = [float(x) for x in opt("--slot", "").split(",")]; dvec = np.array([np.cos(np.radians(SA)), np.sin(np.radians(SA))])
        gy, gx = np.gradient(ndimage.gaussian_filter(fp.astype(float), 1.0 / CS)); nrm = -np.stack([gx, gy], -1); nrm /= np.linalg.norm(nrm, axis=-1, keepdims=True) + 1e-9      # 바깥 방향
        edge = fp & ~ndimage.binary_erosion(fp); sel_e = edge & ((nrm @ dvec) > SCOS); dd, (iy, ix) = ndimage.distance_transform_edt(~sel_e, return_indices=True); dd = dd * CS
        lift = np.where(fp & (dd < SD), np.minimum(SH, tf - LIP) * (1 - dd / SD), -0.5)
        if "--slot-full" in args: raw_ = np.where(fp & (dd < SD), SH * np.clip(1 - dd / SD, 0, 1) ** 0.5, 0.0); lift = np.where(raw_ > 0, np.minimum(raw_, tf - LIP), -0.5)      # 홈 쪽 뒷면을 안쪽 깊이까지 거의 같은 높이로 벽에서 띄움 (겉면은 점 구름 그대로, 두께 LIP 이상) (11/13 사용자: '손가락 들어가려면 벽에서 떨어져 나와야')
        Bm = np.maximum(Bm, lift); print(f"  손가락 홈: {SA:.0f}° 쪽 가장자리 {sel_e.sum() * CS:.0f}cm 길이, 가장자리에서 높이 {SH}cm · 안쪽 {SD}cm")
    if "--hole-xy" in args:                                       # 도넛 구멍: 벽 x,y 의 원(반지름 r) 안을 깊이 d 만큼 둥글게 파냄 (바닥은 뒷면 위 0.4cm 까지) (11/13 사용자: H073 오른쪽 검정 도넛)
        HV_ = [float(x) for x in opt("--hole-xy", "").split(",")]; hx_, hy_, hr_, hd_ = HV_[:4]; hry_ = HV_[4] if len(HV_) > 4 else hr_; hp_ = np.array([hx_, hy_, float(Wl.wz([hx_, hy_])[0])]); hu_, hv_ = (hp_ - wc) @ e1, (hp_ - wc) @ up
        GYh, GXh = np.mgrid[:fp.shape[0], :fp.shape[1]]; rr_ = np.hypot((lo[0] + (GXh + 0.5) * CS - hu_) / hr_, (lo[1] + (GYh + 0.5) * CS - hv_) / hry_); prof_ = np.clip(1 - rr_ ** 4, 0, 1)      # 타원 구멍 (5번째 값 = 세로 반지름)
        tf = np.where(fp, np.maximum(tf - hd_ * prof_, np.where(prof_ > 0, Bm + 0.4, tf)), tf); print(f"  구멍: 가운데 ({hx_}, {hy_}) 반지름 {hr_}cm 깊이 {hd_}cm")
    fs_ = fp & (tf - Bm > 0.15); lbh, nbh = ndimage.label(fs_); fs_ = lbh == 1 + np.argmax(ndimage.sum(fs_, lbh, range(1, nbh + 1))) if nbh > 1 else fs_; ys_, xs_ = np.nonzero(fs_); vid = -np.ones(fp.shape, int); vid[ys_, xs_] = np.arange(len(ys_)); GU_ = lo[0] + (xs_ + 0.5) * CS; GV_ = lo[1] + (ys_ + 0.5) * CS
    c00 = fs_[:-1, :-1] & fs_[1:, :-1] & fs_[:-1, 1:] & fs_[1:, 1:]; jy, jx = np.nonzero(c00); Ft = np.concatenate([np.stack([vid[jy, jx], vid[jy, jx + 1], vid[jy + 1, jx + 1]], 1), np.stack([vid[jy, jx], vid[jy + 1, jx + 1], vid[jy + 1, jx]], 1)])
    e_ = np.concatenate([Ft[:, [0, 1]], Ft[:, [1, 2]], Ft[:, [2, 0]]]); _, inv_, cnt_ = np.unique(np.sort(e_, 1), axis=0, return_inverse=True, return_counts=True); be_ = e_[cnt_[np.ravel(inv_)] == 1]; bv_ = np.unique(be_)
    cps = []
    for c in cv2.findContours(fs_.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0]:
        c = c[:, 0].astype(float); kw = 9
        if len(c) >= 3 * kw: cc = np.concatenate([c[-kw:], c, c[:kw]]); c = np.stack([np.convolve(cc[:, d_], np.ones(kw) / kw, mode="same")[kw:-kw] for d_ in (0, 1)], 1)
        c = np.concatenate([c, c[:1]]); cps.append(np.concatenate([c[i] + (c[i + 1] - c[i]) * np.linspace(0, 1, 4)[:3, None] for i in range(len(c) - 1)]))
    cps = np.concatenate(cps); sn = cps[_KD(cps).query(np.stack([xs_[bv_], ys_[bv_]], 1).astype(float))[1]]; GU_[bv_] = lo[0] + (sn[:, 0] + 0.5) * CS; GV_[bv_] = lo[1] + (sn[:, 1] + 0.5) * CS      # 가장자리 꼭짓점을 매끈한 윤곽선 위로
    nrm_ = lambda A: ndimage.gaussian_filter(np.where(fs_, A, 0.0), 0.7 / CS) / np.maximum(ndimage.gaussian_filter(fs_.astype(float), 0.7 / CS), 1e-6); Tz = nrm_(tf)[ys_, xs_]; Tz = np.where("--taper" in args, np.minimum(Tz, tf[ys_, xs_] + 0.05), Tz) if False else (np.minimum(Tz, np.maximum(tf[ys_, xs_], 0.0) + 0.05) if "--taper" in args else Tz); Bz = np.minimum(nrm_(Bm)[ys_, xs_], Tz - 0.15); nV = len(ys_)      # 가장자리 높이를 이웃과 고르게 (윗면·옆면 만나는 곳이 톱니처럼 되지 않게)
    if "--rim-smooth" in args:                                     # 가장자리 꼭짓점 높이(윗면·아랫면)를 윤곽선을 따라 반경 R cm 안에서 평균 → 높은 테두리가 톱니처럼 안 되게 (11/13 사용자 H064 오른쪽 위 파랑)
        RS_ = opt("--rim-smooth", 1.0); PB_ = np.stack([GU_[bv_], GV_[bv_]], 1); kb_ = _KD(PB_); Tb_, Bb_ = Tz[bv_].copy(), Bz[bv_].copy()
        for _ in range(3): nb_ = kb_.query_ball_point(PB_, RS_); Tb_ = np.array([Tb_[j].mean() for j in nb_]); Bb_ = np.array([Bb_[j].mean() for j in nb_])
        Tz[bv_] = Tb_; Bz[bv_] = np.minimum(Bb_, Tb_ - 0.15)
    top = np.stack([GU_, GV_, Tz], 1); bot = np.stack([GU_, GV_, Bz], 1); loc = np.concatenate([top, bot]); faces = np.concatenate([Ft, Ft[:, ::-1] + nV, np.stack([be_[:, 0], be_[:, 1] + nV, be_[:, 1]], 1), np.stack([be_[:, 0], be_[:, 0] + nV, be_[:, 1] + nV], 1)])      # 옆면도 바깥을 보게
    print(f"  높이 지도 메시: 꼭짓점 {len(loc)}, 면 {len(faces)}")
Vw = wc + loc[:, :1] * e1 + loc[:, 1:2] * up + loc[:, 2:] * n; tri = Vw[faces]; fn = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
if ((tri.mean(1) - Vw.mean(0)) * fn).sum() < 0: faces = faces[:, ::-1]
np.savez(f"{os.environ.get('SCRATCH', '.')}/fromcloud_{k}.npz", loc=loc, faces=faces, q=q, col=col if len(col) == len(q) else np.full((len(q), 3), 200), frame=np.array([wc, e1, up, n]))
CD = json.load(open(O_ + "cand.json", encoding="utf-8"))
if k not in Wl.H:                                                   # 새 홀드: 화면 자료에 자리를 만듦
    CD["holds"] = [h for h in CD["holds"] if h["k"] != k] + [dict(k=k, id=opt("--name", f"새 홀드 {hid}"), virtual=True, auto=None, src=None, problems=[], rgb=[int(x) for x in opt("--rgb", "150,150,150").split(",")], o=np.round(wc, 3).tolist(), e1=np.round(e1, 5).tolist(), e2=np.round(up, 5).tolist(), n=np.round(n, 5).tolist(), grid=dict(a0=0.0, b0=0.0, step=0.5, w=1, h=1), cands={}, default=None, unit=None, base=0, skirt=[0, 0], keep=False)]
    json.dump(CD, open(O_ + "cand.json", "w", encoding="utf-8"), ensure_ascii=False); Wl.H[k] = CD["holds"][-1]
H = Wl.H[k]; ho, h1, h2, hn = (np.array(H[x]) for x in ("o", "e1", "e2", "n")); ab = np.stack([(Vw - ho) @ h1, (Vw - ho) @ h2, (Vw - ho) @ hn], 1)
os.makedirs(T + "modeled", exist_ok=True); np.savez_compressed(T + f"modeled/{hid}.npz", V=Vw.astype(np.float32), F=faces.astype(np.int32), abh=ab.astype(np.float32), k=k, planes=np.zeros((0, 4)), placed=True)
nv0 = os.path.getsize(O_ + "cand_v.bin") // 12; nf0 = os.path.getsize(O_ + "cand_f.bin") // 12
with open(O_ + "cand_v.bin", "ab") as f_: f_.write(ab.astype(np.float32).tobytes())
with open(O_ + "cand_f.bin", "ab") as f_: f_.write(faces.astype(np.uint32).tobytes())
with open(O_ + "cand_c.bin", "ab") as f_: f_.write(np.zeros((len(ab), 3), np.uint8).tobytes())
CD = json.load(open(O_ + "cand.json", encoding="utf-8")); next(h for h in CD["holds"] if h["k"] == k)["cands"]["M"] = dict(v0=nv0, nv=len(ab), f0=nf0, nf=len(faces), h0=0, iou=1.0); json.dump(CD, open(O_ + "cand.json", "w", encoding="utf-8"), ensure_ascii=False)
print(f"  메시 꼭짓점 {len(ab)}, 면 {len(faces)} → 화면 자료 자리 {k} 'M' (점 구름 자리 그대로, 가운데 {np.round(Vw.mean(0), 1).tolist()})")
