"""사진을 보고 작은 홀드를 새로 만든다 (우리 3D 에 너무 납작하거나 뭉개져서 나온 홀드, 받은 3D 에 없거나 깨진 홀드용).
윤곽·자리·방향은 우리 3D 의 그 홀드(번호 Hxxx 의 꼭짓점)를 따르고, 높이 모양은 둥근 덩이로 만든다: 옆은 가파르게 서고 위는 둥글게, 볼트 구멍 0~2개, --wedge 를 주면 위쪽(벽에서 위)이 높고 아래로 낮아지는 턱 모양.
(11/12 사용자: 'R9 위 노란 홀드 하나 만들어 줘', 'R7 밑 검정 2개, 그 아래 노랑·초록 2개 있어야 해, 만들어 줘')
 --on H130:L   4번 벽에 넣은 그 볼륨(손 조정 포함)의 면을 찾아 그 면 위에, 면 방향대로 앉힘 (볼륨 위 홀드)
 --on wall     깨끗한 벽 면 위에 앉힘
 --shift a,b   4번 벽의 이웃 홀드들이 우리 3D 와 다른 자리에 있을 때 그만큼 옮김 (벽 좌표 가로·세로 cm; --on H: 일 때는 홀드 바닥면 좌표)
 --new         화면 자료에 이 홀드 자리가 없으면(다른 홀드에 합쳐진 번호) 새 자리(8000+번호)를 만듦. --rgb r,g,b 로 색
만드는 것: tripo/modeled/<홀드>.npz (V 벽 좌표 cm, F, abh) + 화면 자료(composite/)의 'M' 후보.
사용: python model_blob.py H121 --height 4.0 --holes 2 --on H130:L --shift 10.8,-2.7
      python model_blob.py H080 --height 5.5 --wedge 0.55 --holes 1 --on wall --shift 11,-13"""
import sys, json, os, numpy as np, cv2
from scipy import ndimage
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation
from wall_state import effective      # pairs.json + 화면이 아직 적용하지 않은 맞춤(xf_patches) — 볼륨이 놓일 자리 기준
B = "out/mesh3d/bkred_1102/"; T_ = B + "tripo/"; O_ = T_ + "composite/"; CS = 0.2
args = sys.argv[1:]; hid = args[0]; k = int(hid[1:]); opt = lambda nm, d: type(d)(args[args.index(nm) + 1]) if nm in args else d
CD = json.load(open(O_ + "cand.json", encoding="utf-8")); HH = {h["id"]: h for h in CD["holds"]}; PJ = effective(); WALL = np.load(O_ + "wall_clean.npz")["V"].astype(float); ktw = cKDTree(WALL[:, :2])
M = np.load(B + "final/relief_mesh.npz"); V, F, L = M["V"].astype(float), M["F"], M["L"].astype(int); Vk = V[L == k]; assert len(Vk) >= 8, f"우리 3D 에 {hid} 꼭짓점이 거의 없음"
shift = np.array([float(x) for x in opt("--shift", "0,0").split(",")]); NEW = "--new" in args; onw = opt("--on", "wall")
def wall_plane(xy, r=10.0):                                        # 그 자리 깨끗한 벽의 평면 (한 점, 바깥 방향)
    i = ktw.query_ball_point(xy, r); p = WALL[i]; c = p.mean(0); nn = np.linalg.svd(p - c)[2][2]; nn = nn if nn[2] > 0 else -nn; return c, nn
if NEW:                                                            # 새 자리: 옮긴 자리의 벽 면을 바닥으로
    cw, n = wall_plane(Vk[:, :2].mean(0) + shift); e1 = np.array([1.0, 0, 0]) - n[0] * n; e1 /= np.linalg.norm(e1); e2 = np.cross(n, e1); c3 = np.append(Vk[:, :2].mean(0) + shift, 0.0); o = c3 + ((cw - c3) @ n) / n[2] * np.array([0, 0, 1.0]); sh3 = np.append(shift, 0.0)
    slot = 8000 + k; H = dict(k=slot, id=f"{hid} (새로 만든 것)", virtual=True, auto=None, src=None, problems=[], rgb=[int(x) for x in opt("--rgb", "150,150,150").split(",")], o=np.round(o, 3).tolist(), e1=np.round(e1, 5).tolist(), e2=np.round(e2, 5).tolist(), n=np.round(n, 5).tolist(), grid=dict(a0=0.0, b0=0.0, step=0.5, w=1, h=1), cands={}, default=None, unit=None, base=0, skirt=[0, 0], keep=False)
    CD["holds"] = [h for h in CD["holds"] if h["k"] != slot] + [H]
else: H = HH[hid]; slot = H["k"]; o, e1, e2, n = (np.array(H[x]) for x in ("o", "e1", "e2", "n")); sh3 = np.zeros(3) if ":" in onw else np.append(shift, 0.0)
# ---- 윤곽: 우리 3D 의 그 홀드를 바닥면에서 본 모양 (새 자리면 옮긴 뒤)
P = Vk + sh3 - o; a, b = P @ e1, P @ e2; a0, b0 = a.min() - 3, b.min() - 3; W_, H_ = int((a.max() + 3 - a0) / CS) + 1, int((b.max() + 3 - b0) / CS) + 1
foot = np.zeros((H_, W_), np.uint8); tri = V[F[(L[F] == k).all(1)]] + sh3 - o; q = np.stack([(tri @ e1 - a0) / CS, (tri @ e2 - b0) / CS], -1).astype(np.int32); cv2.fillPoly(foot, [t for t in q], 1)
fs = cv2.GaussianBlur(ndimage.binary_closing(foot, iterations=3).astype(np.float32), (0, 0), 1.0 / CS) > 0.5; lab_, nl = ndimage.label(fs); fs = lab_ == (1 + np.argmax(ndimage.sum(fs, lab_, range(1, nl + 1)))); A0 = int(ndimage.binary_closing(foot, iterations=3).sum())
while fs.sum() < 0.98 * A0: fs = ndimage.binary_dilation(fs)          # 윤곽을 다듬으면서 줄어든 만큼 다시 넓힘 (11/12 검사: 만든 홀드가 우리 것의 0.74~0.88배로 작았음)
RHO = None
if "--shape" in args:                                             # 윤곽을 우리 3D 대신 둥근 네모(긴 쪽, 짧은 쪽 cm, 벽에서 위 방향으로부터 기운 각도)로: 사진에서 모양이 뚜렷한데 우리 윤곽이 뭉개진 홀드용
    SL, SW, SA = [float(x) for x in opt("--shape", "").split(",")][:3]; yy0, xx0 = np.nonzero(fs); upr = np.array([e1[1], e2[1]]); upr /= np.linalg.norm(upr); th = np.radians(SA); ua = np.array([upr[0] * np.cos(th) + upr[1] * np.sin(th), -upr[0] * np.sin(th) + upr[1] * np.cos(th)]); gx0, gy0 = np.meshgrid(np.arange(W_), np.arange(H_))
    uu = ((gx0 - xx0.mean()) * ua[0] + (gy0 - yy0.mean()) * ua[1]) * CS; vv = (-(gx0 - xx0.mean()) * ua[1] + (gy0 - yy0.mean()) * ua[0]) * CS; RHO = (np.abs(uu / (SL / 2)) ** 4 + np.abs(vv / (SW / 2)) ** 4) ** 0.25; fs = RHO <= 1.0
d = ndimage.distance_transform_edt(fs) * CS; dm = float(d.max())
ys, xs = np.nonzero(fs); c0 = np.array([xs.mean(), ys.mean()]); ax = np.linalg.svd(np.stack([xs - c0[0], ys - c0[1]], 1), full_matrices=False)[2][0]; gx, gy = np.meshgrid(np.arange(W_), np.arange(H_)); s_ = ((gx - c0[0]) * ax[0] + (gy - c0[1]) * ax[1]) * CS; half = float(np.abs(s_[fs]).max())       # s_: 긴 축 방향 좌표(cm)
HT = opt("--height", 4.0); FLAT = opt("--flat", 2.2); WED = opt("--wedge", 0.0); NH = opt("--holes", 2); prof = np.sqrt(np.clip(1 - (1 - np.clip(d / dm, 0, 1)) ** FLAT, 0, 1))                    # 옆은 가파르게 서고 위는 둥근 단면 (--flat 이 클수록 윗면이 평평)
lump = (1.0 - 0.14 * np.exp(-(s_ / (0.22 * half)) ** 2) - 0.10 * np.clip(s_ / half, 0, 1)) if NH == 2 else np.ones_like(s_)                             # 구멍 둘짜리는 가운데가 살짝 잘록한 두 봉우리 (사진 모양)
upv = np.array([e1[1], e2[1]]); upv /= np.linalg.norm(upv); tc = (gx - c0[0]) * upv[0] + (gy - c0[1]) * upv[1]; tn = (tc[fs].max() - tc) / max(1e-6, tc[fs].max() - tc[fs].min()); lump = lump * (1 - WED * np.clip(tn, 0, 1))      # 턱 모양: 벽에서 위쪽이 높고 아래로 갈수록 낮아짐
hr = cv2.GaussianBlur((HT * prof * lump * fs).astype(np.float32), (0, 0), 0.35 / CS)
DISH = opt("--dish", 0.0)
if DISH and RHO is not None: hr -= (DISH * np.clip(1 - (RHO / 0.72) ** 2, 0, 1) ** 2).astype(np.float32)      # 윗면 가운데가 얕게 파이고 둘레에 턱이 남는 모양
for sg in {0: [], 1: [0.0], 2: [-0.42, 0.40]}[NH]:                  # 볼트 구멍
    cc = c0 + sg * half / CS * ax; hr -= 0.7 * np.exp(-(((gx - cc[0]) ** 2 + (gy - cc[1]) ** 2) * CS * CS) / 0.3 ** 2)
hr = np.where(fs, np.clip(hr, 0.3, None), 0.0); ga, gb = a0 + (gx + 0.5) * CS, b0 + (gy + 0.5) * CS; print(f"{hid}: 윤곽 넓이 {fs.sum() * CS * CS:.0f}cm², 긴 쪽 {2 * half:.1f}cm, 짧은 쪽 {2 * dm:.1f}cm, 높이 {hr.max():.1f}cm")
# ---- 메시: 칸마다 윗면, 둘레는 밑(−1.5cm)까지 세워 닫음 (model_hold.py 와 같은 방식)
vid = -np.ones((H_, W_), int); vid[ys, xs] = np.arange(len(ys)); top = np.stack([ga[ys, xs], gb[ys, xs], hr[ys, xs]], 1); c00 = fs[:-1, :-1] & fs[1:, :-1] & fs[:-1, 1:] & fs[1:, 1:]; jy, jx = np.nonzero(c00)
Ft = np.concatenate([np.stack([vid[jy, jx], vid[jy, jx + 1], vid[jy + 1, jx + 1]], 1), np.stack([vid[jy, jx], vid[jy + 1, jx + 1], vid[jy + 1, jx]], 1)])
e = np.concatenate([Ft[:, [0, 1]], Ft[:, [1, 2]], Ft[:, [2, 0]]]); _, inv, cnt = np.unique(np.sort(e, 1), axis=0, return_inverse=True, return_counts=True); be = e[cnt[np.ravel(inv)] == 1]; bv = np.unique(be); cps = []
for c in cv2.findContours(fs.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0]:
    c = c[:, 0].astype(float); kw = 13
    if len(c) >= 3 * kw: cc = np.concatenate([c[-kw:], c, c[:kw]]); c = np.stack([np.convolve(cc[:, d_], np.ones(kw) / kw, mode="same")[kw:-kw] for d_ in (0, 1)], 1)
    c = np.concatenate([c, c[:1]]); cps.append(np.concatenate([c[i] + (c[i + 1] - c[i]) * np.linspace(0, 1, 5)[:4, None] for i in range(len(c) - 1)]))
cps = np.concatenate(cps); top[bv, :2] = (cps[cKDTree(cps).query(np.stack([(top[bv, 0] - a0) / CS - 0.5, (top[bv, 1] - b0) / CS - 0.5], 1))[1]] + 0.5) * CS + [a0, b0]
m = -np.ones(len(top), int); m[bv] = len(top) + np.arange(len(bv)); low = top[bv].copy(); low[:, 2] = -1.5; Vm = np.concatenate([top, low]); Fm = np.concatenate([Ft, np.stack([be[:, 0], be[:, 1], m[be[:, 1]]], 1), np.stack([be[:, 0], m[be[:, 1]], m[be[:, 0]]], 1)])
if ((np.cross(Vm[Fm[:, 1]] - Vm[Fm[:, 0]], Vm[Fm[:, 2]] - Vm[Fm[:, 0]])[:len(Ft), 2]).sum() < 0) == (np.cross(e1, e2) @ n > 0): Fm = Fm[:, ::-1]                # 면이 바깥을 보게
ctr = np.array([a0 + (c0[0] + 0.5) * CS, b0 + (c0[1] + 0.5) * CS]); Vl = Vm.copy(); Vl[:, :2] -= ctr                    # 홀드 가운데 기준 좌표
# ---- 놓을 자리: 볼륨 면 또는 깨끗한 벽 면에 앉힘
tgt = ctr + (shift if ":" in onw else 0.0); rr = 0.45 * min(2 * dm, 2 * half)
if ":" in onw:
    hid2, key2 = onw.split(":"); H2 = HH[hid2]; c2 = H2["cands"][key2]; g = np.fromfile(O_ + "cand_v.bin", np.float32, c2["nv"] * 3, offset=c2["v0"] * 12).reshape(-1, 3).astype(float); f2 = np.fromfile(O_ + "cand_f.bin", np.uint32, c2["nf"] * 3, offset=c2["f0"] * 12).reshape(-1, 3).astype(int); f2 = f2 - (c2["v0"] if f2.min() >= c2["v0"] else 0)
    o2, a2, b2, n2 = (np.array(H2[x]) for x in ("o", "e1", "e2", "n")); Lc = g[:, :1] * a2 + g[:, 1:2] * b2 + g[:, 2:] * n2; xf = PJ["xforms"].get(str(H2["k"]))
    if xf: Lc = Rotation.from_quat(xf.get("q", [0, 0, 0, 1])).apply(Lc * np.array(xf.get("s", [1, 1, 1]))) + np.array(xf.get("p", [0, 0, 0]))
    X2 = o2 + Lc - o; x2 = np.stack([X2 @ e1, X2 @ e2, X2 @ n], 1); T3 = x2[f2]; near = (np.abs(T3[:, :, 0].mean(1) - tgt[0]) < 12) & (np.abs(T3[:, :, 1].mean(1) - tgt[1]) < 12); T3 = T3[near]
    gq = np.array([[tgt[0] + u, tgt[1] + v] for u in np.arange(-rr, rr + 0.01, 0.4) for v in np.arange(-rr, rr + 0.01, 0.4) if u * u + v * v <= rr * rr]); hits = []
    for p in gq:                                                   # 위에서 내려다본 선이 볼륨에 처음 닿는 높이
        v0, v1, v2 = T3[:, 0, :2] - p, T3[:, 1, :2] - p, T3[:, 2, :2] - p; d0 = v0[:, 0] * v1[:, 1] - v0[:, 1] * v1[:, 0]; d1 = v1[:, 0] * v2[:, 1] - v1[:, 1] * v2[:, 0]; d2 = v2[:, 0] * v0[:, 1] - v2[:, 1] * v0[:, 0]; ins = ((d0 >= 0) & (d1 >= 0) & (d2 >= 0)) | ((d0 <= 0) & (d1 <= 0) & (d2 <= 0)); ar_ = d0 + d1 + d2; ok = ins & (np.abs(ar_) > 1e-9)
        if ok.any(): hits.append([p[0], p[1], ((d1[ok] * T3[ok, 0, 2] + d2[ok] * T3[ok, 1, 2] + d0[ok] * T3[ok, 2, 2]) / ar_[ok]).max()])
    hits = np.array(hits); what = f"{hid2}({key2}) 면"
else: Wn = WALL[ktw.query_ball_point((o + tgt[0] * e1 + tgt[1] * e2)[:2], rr + 3.0)] - o; hits = np.stack([Wn @ e1, Wn @ e2, Wn @ n], 1); what = "깨끗한 벽"
Q = np.c_[hits[:, :2], np.ones(len(hits))]; inl = np.ones(len(hits), bool)
for _ in range(4): co = np.linalg.lstsq(Q[inl], hits[inl, 2], rcond=None)[0]; res = np.abs(Q @ co - hits[:, 2]); inl = res < max(0.4, 2 * np.median(res[inl]))
h0 = float(co @ [tgt[0], tgt[1], 1]); mN = -co[0] * e1 - co[1] * e2 + n; mN /= np.linalg.norm(mN); Os = o + tgt[0] * e1 + tgt[1] * e2 + h0 * n; print(f"  {what} 위에 앉힘: 그 자리 면 높이 {h0:+.1f}cm, 면 기울기 {np.degrees(np.arccos(np.clip(mN @ n, -1, 1))):.0f}°, 면에 맞은 점 {inl.sum()}/{len(hits)}")
u = e1 - (e1 @ mN) * mN; u /= np.linalg.norm(u); v = np.cross(mN, u); v = v if v @ e2 > 0 else -v; Vw = Os + Vl[:, :1] * u + Vl[:, 1:2] * v + (Vl[:, 2:] - 0.3) * mN; ab = np.stack([(Vw - o) @ e1, (Vw - o) @ e2, (Vw - o) @ n], 1)     # 면에 0.3cm 묻어 틈이 안 보이게
os.makedirs(T_ + "modeled", exist_ok=True); np.savez_compressed(T_ + f"modeled/{hid}.npz", V=Vw.astype(np.float32), F=Fm.astype(np.int32), abh=ab.astype(np.float32), k=slot, planes=np.zeros((0, 4)), placed=True)
nv0 = os.path.getsize(O_ + "cand_v.bin") // 12; nf0 = os.path.getsize(O_ + "cand_f.bin") // 12
with open(O_ + "cand_v.bin", "ab") as f_: f_.write(ab.astype(np.float32).tobytes())
with open(O_ + "cand_f.bin", "ab") as f_: f_.write(Fm.astype(np.uint32).tobytes())
with open(O_ + "cand_c.bin", "ab") as f_: f_.write(np.zeros((len(ab), 3), np.uint8).tobytes())
H["cands"]["M"] = dict(v0=nv0, nv=len(ab), f0=nf0, nf=len(Fm), h0=0, iou=1.0); json.dump(CD, open(O_ + "cand.json", "w", encoding="utf-8"), ensure_ascii=False); print(f"  메시 꼭짓점 {len(ab)}, 면 {len(Fm)} → 화면 자료 자리 {slot} 에 'M' 후보로 넣음 (tripo/modeled/{hid}.npz), 놓인 자리 {np.round(Vw.mean(0), 0).tolist()}")
