"""홀드 하나를 깔끔하게 다시 모델링: 우리 3D 의 그 홀드 높이 모양을 따르되 윤곽·표면을 매끈하게 다듬고, 옆을 곧게 세우고 윗모서리를 굴린 뒤, 밑동을 벽까지 닫은 메시를 만든다.
쓰임: 받은 3D 에도 우리 3D 에도 모양이 제대로 안 나온 각진 홀드 (11/11 사용자: R7 빨강 세모 홀드를 사진 모양대로).
만드는 것: out/mesh3d/bkred_1102/tripo/modeled/<홀드>.npz (V 벽 좌표 cm, F) + 확인용 그림 <홀드>.png (우리 높이 지도 | 만든 모양 | 차이)
  → tripo_candidates.py 가 이 폴더를 읽어 그 홀드의 'M'(새로 만든 모양) 후보로 넣는다. --inject 를 주면 지금 화면 자료(composite/)에도 바로 넣는다.
사용: python model_hold.py H070 [--smooth 0.8] [--fillet 1.0] [--inject]
"""
import sys, json, os, numpy as np, cv2
from scipy import ndimage

B = "out/mesh3d/bkred_1102/"; T_ = B + "tripo/"; O_ = T_ + "composite/"; CS = 0.25
args = sys.argv[1:]; hid = args[0]; opt = lambda nm, d: type(d)(args[args.index(nm) + 1]) if nm in args else d
CD = json.load(open(O_ + "cand.json", encoding="utf-8")); H = next(h for h in CD["holds"] if h["id"] == hid); k = H["k"]; o, e1, e2, n = (np.array(H[x]) for x in ("o", "e1", "e2", "n"))
M = np.load(B + "final/relief_mesh.npz"); V, F, L = M["V"].astype(float), M["F"], M["L"].astype(int)
P = V[L == k] - o; a, b, h = P @ e1, P @ e2, P @ n; a0, b0 = a.min() - 3, b.min() - 3; W_, H_ = int((a.max() + 3 - a0) / CS) + 1, int((b.max() + 3 - b0) / CS) + 1
tri = V[F[(L[F] == k).all(1)]] - o; rg = np.random.default_rng(0); ar = np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1); nn = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]) @ n
up = nn > 0.15 * ar                                                # 위를 보는 면만 (턱 밑·옆으로 선 면은 뺌)
pick = rg.choice(np.where(up)[0], 40000, p=ar[up] / ar[up].sum()); r1 = np.sqrt(rg.random(len(pick))); r2 = rg.random(len(pick)); S = (1 - r1)[:, None] * tri[pick, 0] + (r1 * (1 - r2))[:, None] * tri[pick, 1] + (r1 * r2)[:, None] * tri[pick, 2]
sa, sb, sh = S @ e1, S @ e2, S @ n; hm = np.full((H_, W_), -1.0); np.maximum.at(hm, (((sb - b0) / CS).astype(int), ((sa - a0) / CS).astype(int)), sh); foot = ndimage.binary_closing(hm > -0.5, iterations=3); hm = np.where(hm > -0.5, hm, 0.0)
Hmax = float(np.percentile(sh, 99)); print(f"{hid}: 넓이 {foot.sum() * CS * CS:.0f}cm², 폭 {a.max() - a.min():.1f} × {b.max() - b.min():.1f}cm, 높이 {Hmax:.1f}cm")
# ---- 모양: 우리 3D 의 높이 모양을 그대로 따르되 깔끔하게 — 윤곽을 매끈하게, 표면의 잔 울퉁불퉁함을 없애고(가운데값 → 부드럽게), 옆은 곧게 세우고 윗모서리만 둥글게
# (평면들을 찾아 '면들의 최솟값'으로 짓는 방법도 해 봤으나 우리 표면이 ±1cm 울퉁불퉁해서 나란한 층이 여러 면으로 잡혀 불안정했음)
SM = opt("--smooth", 0.8); FIL = opt("--fillet", 1.0)
fs = cv2.GaussianBlur(foot.astype(np.float32), (0, 0), 1.2 / CS) > 0.5; iy, ix = ndimage.distance_transform_edt(~foot, return_indices=True)[1]; hfill = hm[iy, ix]          # 윤곽 밖은 가장 가까운 높이로 채워 두고 다듬음 → 가장자리가 처지지 않음
hsm = cv2.GaussianBlur(ndimage.median_filter(hfill, size=int(1.5 / CS) | 1).astype(np.float32), (0, 0), SM / CS); d = ndimage.distance_transform_edt(fs) * CS
hr = np.where(fs, np.clip(hsm - np.where(d < FIL, FIL - np.sqrt(np.clip(FIL * FIL - (FIL - d) ** 2, 0, None)), 0.0), 0.25, None), 0.0); res = np.abs(hr - hm)[foot & fs & (d > FIL)]
print(f"  우리 3D 와의 높이 차이(가장자리 빼고): 가운데값 {np.median(res):.2f}cm, 90% {np.percentile(res, 90):.2f}cm | 가장 높은 곳 {hr.max():.1f}cm"); ga, gb = np.meshgrid(a0 + (np.arange(W_) + 0.5) * CS, b0 + (np.arange(H_) + 0.5) * CS); planes = []
# ---- 메시: 칸마다 윗면, 둘레는 벽 밑(−1.5cm)까지 세워 닫음
vid = -np.ones((H_, W_), int); ys, xs = np.nonzero(fs); vid[ys, xs] = np.arange(len(ys)); top = np.stack([ga[ys, xs], gb[ys, xs], hr[ys, xs]], 1); c00 = fs[:-1, :-1] & fs[1:, :-1] & fs[:-1, 1:] & fs[1:, 1:]; jy, jx = np.nonzero(c00)
Ft = np.concatenate([np.stack([vid[jy, jx], vid[jy, jx + 1], vid[jy + 1, jx + 1]], 1), np.stack([vid[jy, jx], vid[jy + 1, jx + 1], vid[jy + 1, jx]], 1)])
e = np.concatenate([Ft[:, [0, 1]], Ft[:, [1, 2]], Ft[:, [2, 0]]]); _, inv, cnt = np.unique(np.sort(e, 1), axis=0, return_inverse=True, return_counts=True); be = e[cnt[np.ravel(inv)] == 1]; bv = np.unique(be)
cps = []                                                           # 가장자리 꼭짓점을 매끈하게 다듬은 윤곽선 위로 옮김 (격자 그대로면 옆면에 계단 줄무늬가 생김)
for c in cv2.findContours(fs.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0]:
    c = c[:, 0].astype(float); kw = 13
    if len(c) >= 3 * kw: cc = np.concatenate([c[-kw:], c, c[:kw]]); c = np.stack([np.convolve(cc[:, d_], np.ones(kw) / kw, mode="same")[kw:-kw] for d_ in (0, 1)], 1)
    c = np.concatenate([c, c[:1]]); cps.append(np.concatenate([c[i] + (c[i + 1] - c[i]) * np.linspace(0, 1, 5)[:4, None] for i in range(len(c) - 1)]))
cps = np.concatenate(cps); from scipy.spatial import cKDTree
top[bv, :2] = (cps[cKDTree(cps).query(np.stack([(top[bv, 0] - a0) / CS - 0.5, (top[bv, 1] - b0) / CS - 0.5], 1))[1]] + 0.5) * CS + [a0, b0]
m = -np.ones(len(top), int); m[bv] = len(top) + np.arange(len(bv)); low = top[bv].copy(); low[:, 2] = -1.5
Vm = np.concatenate([top, low]); Fm = np.concatenate([Ft, np.stack([be[:, 0], be[:, 1], m[be[:, 1]]], 1), np.stack([be[:, 0], m[be[:, 1]], m[be[:, 0]]], 1)]); Vw = o + Vm[:, :1] * e1 + Vm[:, 1:2] * e2 + Vm[:, 2:] * n
os.makedirs(T_ + "modeled", exist_ok=True); np.savez_compressed(T_ + f"modeled/{hid}.npz", V=Vw.astype(np.float32), F=Fm.astype(np.int32), abh=Vm.astype(np.float32), k=k, planes=np.array(planes)); print(f"  메시: 꼭짓점 {len(Vm)}, 면 {len(Fm)} → tripo/modeled/{hid}.npz")
def vis(g): return cv2.applyColorMap(np.clip(g / Hmax * 255, 0, 255).astype(np.uint8), cv2.COLORMAP_VIRIDIS)[::-1]
d = cv2.applyColorMap(np.clip(np.abs(hr - hm) / 2.0 * 255, 0, 255).astype(np.uint8), cv2.COLORMAP_INFERNO)[::-1]; cv2.imwrite(T_ + f"modeled/{hid}.png", cv2.resize(np.hstack([vis(hm), vis(hr), d]), None, fx=4, fy=4, interpolation=cv2.INTER_NEAREST))
if "--inject" in args:                                             # 지금 화면 자료에 바로 넣기: 후보 'M' 을 cand_v/f/c.bin 끝에 붙이고 cand.json 에 적음 (같은 홀드를 다시 넣으면 새 것으로 가리킴)
    wall = np.load(O_ + "wall_clean.npz")["V"]; dz = float(wall[np.argmin((wall[:, 0] - o[0]) ** 2 + (wall[:, 1] - o[1]) ** 2), 2] - o[2]); ab = Vm.copy(); ab[:, 2] += dz * n[2]
    for key in ("L", "R"):                                         # 그 자리에 받은 홀드가 있으면 그 홀드가 놓인 자리로 옮겨 둠 (받은 홀드들로 만든 벽에서는 우리 3D 자리와 10cm 넘게 다를 수 있음 → 바꿔 끼우기 쉽게)
        if key in H["cands"]: c_ = H["cands"][key]; g = np.fromfile(O_ + "cand_v.bin", np.float32, c_["nv"] * 3, offset=c_["v0"] * 12).reshape(-1, 3); sh_ = g[g[:, 2] > 0.3][:, :2].mean(0) - ab[ab[:, 2] > 0.3][:, :2].mean(0); ab[:, :2] += sh_; print(f"  받은 홀드({key}) 자리로 옮김: {sh_.round(1)}cm"); break
    nv0 = os.path.getsize(O_ + "cand_v.bin") // 12; nf0 = os.path.getsize(O_ + "cand_f.bin") // 12
    with open(O_ + "cand_v.bin", "ab") as f_: f_.write(ab.astype(np.float32).tobytes())
    with open(O_ + "cand_f.bin", "ab") as f_: f_.write(Fm.astype(np.uint32).tobytes())
    with open(O_ + "cand_c.bin", "ab") as f_: f_.write(np.zeros((len(ab), 3), np.uint8).tobytes())
    H["cands"]["M"] = dict(v0=nv0, nv=len(ab), f0=nf0, nf=len(Fm), h0=0, iou=1.0); json.dump(CD, open(O_ + "cand.json", "w", encoding="utf-8"), ensure_ascii=False); print(f"  화면 자료에 넣음 (벽에 앉히려고 깊이 {dz:+.1f}cm)")
