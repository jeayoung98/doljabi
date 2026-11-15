"""'버킷' 홀드(겉은 둥근 U자, 위쪽에 손이 들어가는 구멍이 파인 홀드)를 새로 만든다.
(11/12 사용자: 검정 A 문제 시작 홀드 H079·H080 — '안쪽이 파져 있는 형태이고 안에는 손이 들어가는 형태, 겉 모양도 둥그런 U자 형태로 정리')
높이 지도로는 위로 열린 구멍(벽과 나란한 방향으로 파인 속)을 못 만들어서, 칸(0.25cm) 단위의 속이 찬 덩어리를 만들고 구멍을 빼낸 뒤 매끈하게 해서 겉면을 뽑는다(marching cubes).
 - 자리·크기: 4번 벽에 지금 놓인 그 홀드(손 조정 포함)의 '벽 위로 보이는 부분'에서 가로·세로·튀어나온 높이를 재서 그대로 씀. 방향은 그 자리 벽면 위에서 중력 반대쪽이 위.
 - 모양: 정면에서 본 윤곽 = 위는 넓고 곧게, 아래는 둥근 U. 위 테두리가 가장 많이 튀어나오고 아래로 갈수록 낮아짐. 위쪽에서 아래로 손이 들어가는 구멍(앞 턱 1.8cm, 양옆 1.6cm, 벽 쪽 1.2cm 남김).
만드는 것: tripo/modeled/<홀드>.npz + 화면 자료(composite/)의 'M' 후보 (손 조정 없이 지금 자리에 놓이도록 만듦)
사용: python model_bucket.py H079 [--t 10] [--depth 0.5] [--holes 2]"""
import sys, json, os, numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree
from skimage.measure import marching_cubes
from wall_state import effective, Wall, O_, T
args = sys.argv[1:]; hid = args[0]; k = int(hid[1:]); opt = lambda nm, d: type(d)(args[args.index(nm) + 1]) if nm in args else d
P = effective(); Wl = Wall(); H = Wl.H[k]; key = P["picks"][str(k)]; X, f = Wl.placed(k, key, P["xforms"].get(str(k))); fv, vis = Wl.visible(X, f); Xv = X[vis] if vis.sum() >= 20 else X
c = Xv.mean(0); wp = Wl.W[Wl.kt.query_ball_point(c[:2], 14.0)]; wc = wp.mean(0); n = np.linalg.svd(wp - wc)[2][2]; n = n if n[2] > 0 else -n
g = np.array(json.load(open("out/mesh3d/bkred_1102/final/sim_export/holds_wall_cm.json", encoding="utf-8"))["wall"]["gravity_unit_in_wall_frame"]); up = -g - (-g @ n) * n; up /= np.linalg.norm(up); e1 = np.cross(up, n); e1 /= np.linalg.norm(e1)
rel = Xv - wc; uu, vv, hh = rel @ e1, rel @ up, rel @ n; W = float(np.ptp(uu)); Hh = float(np.ptp(vv)); Tm = opt("--t", float(np.clip(np.percentile(hh - (hh.min() if hh.min() > 0 else 0), 98), 7.0, 11.0))); O = wc + (uu.min() + uu.max()) / 2 * e1 + (vv.min() + vv.max()) / 2 * up
print(f"{hid}({key}): 지금 보이는 크기 가로 {W:.1f} · 세로 {Hh:.1f}cm → 튀어나옴 {Tm:.1f}cm 로 만듦")
CS = 0.25; a = W / 2; vt, vb = Hh / 2, -Hh / 2; gu = np.arange(-a - 2, a + 2, CS); gv = np.arange(vb - 2, vt + 3, CS); gh = np.arange(-2.0, Tm + 2, CS); U, Vg, Hg = np.meshgrid(gu, gv, gh, indexing="ij")
vm = vt - 0.38 * Hh; s = np.clip((Vg - vb) / Hh, 0, 1); aw = a * (0.88 + 0.12 * s)                                      # 아래로 갈수록 조금 좁아짐
outline = np.where(Vg >= vm, (np.abs(U) <= aw) & (Vg <= vt), (U / aw) ** 2 + ((Vg - vm) / (vm - vb)) ** 2 <= 1.0)   # 위는 곧게, 아래는 둥근 U
tf = Tm * (0.5 + 0.5 * s ** 0.8) * (1 - 0.25 * np.clip(np.abs(U) / a, 0, 1) ** 4)                                  # 위 테두리가 가장 높고, 양옆 끝은 조금 낮게
solid = outline & (Hg >= -1.5) & (Hg <= tf)
D = opt("--depth", 0.5) * Hh; aw_c = aw - 1.6; hb, hf = 1.2, tf - 1.8; hc = (hb + hf) / 2; hw = np.maximum((hf - hb) / 2, 0.3); vbot = vt - D
cav = (((U / np.maximum(aw_c, 0.5)) ** 4 + ((Hg - hc) / hw) ** 4) <= 1.0) & ((Vg >= vbot + 2.0) | ((((Vg - (vbot + 2.0)) / 2.0) ** 2 + (U / np.maximum(aw_c, 0.5)) ** 4 + ((Hg - hc) / hw) ** 4) <= 1.0))     # 위로 열린 구멍, 바닥은 둥글게
occ = (solid & ~cav).astype(np.float32)
for sg in {0: [], 1: [0.0], 2: [-0.3, 0.3]}[opt("--holes", 1)]:                                                     # 앞면 볼트 구멍
    hu, hv = sg * a, vb + 0.42 * Hh; th = Tm * (0.5 + 0.5 * 0.42 ** 0.8); occ[((U - hu) ** 2 + (Vg - hv) ** 2 <= 0.45 ** 2) & (Hg >= th - 1.5)] = 0
occ = ndimage.gaussian_filter(occ, 0.55 / CS); verts, faces, _, _ = marching_cubes(occ, 0.5, spacing=(CS, CS, CS)); verts += np.array([gu[0], gv[0], gh[0]])
lab, nl = ndimage.label(occ > 0.5); print(f"  덩어리 {nl}개 (1 이어야 함), 구멍 깊이 {D:.1f}cm, 손 넣는 폭 {2 * aw_c.max():.1f} × 앞뒤 {float((hf - hb).max()):.1f}cm")
Vw = O + verts[:, :1] * e1 + verts[:, 1:2] * up + verts[:, 2:] * n; tri = Vw[faces]; fn = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]); cen = tri.mean(1)
if ((cen - Vw.mean(0)) * fn).sum() < 0: faces = faces[:, ::-1]                                                        # 면이 바깥을 보게
ho, h1, h2, hn = (np.array(H[x]) for x in ("o", "e1", "e2", "n")); ab = np.stack([(Vw - ho) @ h1, (Vw - ho) @ h2, (Vw - ho) @ hn], 1)
os.makedirs(T + "modeled", exist_ok=True); np.savez_compressed(T + f"modeled/{hid}.npz", V=Vw.astype(np.float32), F=faces.astype(np.int32), abh=ab.astype(np.float32), k=k, planes=np.zeros((0, 4)), placed=True)
nv0 = os.path.getsize(O_ + "cand_v.bin") // 12; nf0 = os.path.getsize(O_ + "cand_f.bin") // 12
with open(O_ + "cand_v.bin", "ab") as f_: f_.write(ab.astype(np.float32).tobytes())
with open(O_ + "cand_f.bin", "ab") as f_: f_.write(faces.astype(np.uint32).tobytes())
with open(O_ + "cand_c.bin", "ab") as f_: f_.write(np.zeros((len(ab), 3), np.uint8).tobytes())
CD = json.load(open(O_ + "cand.json", encoding="utf-8")); next(h for h in CD["holds"] if h["k"] == k)["cands"]["M"] = dict(v0=nv0, nv=len(ab), f0=nf0, nf=len(faces), h0=0, iou=1.0); json.dump(CD, open(O_ + "cand.json", "w", encoding="utf-8"), ensure_ascii=False)
print(f"  메시 꼭짓점 {len(ab)}, 면 {len(faces)} → 화면 자료 자리 {k} 에 'M' 후보로 넣음 (손 조정 없이 지금 자리)")
