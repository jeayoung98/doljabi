"""새 오른쪽 벽 GLB(Tripo, 부분 = 홀드)로 4번 벽의 오른쪽 벽판을 다시 구성 (11/12 사용자: 'GLB 는 홀드 모양 잡는 데 쓰고, 높이는 점 구름·라이다·사진 오버레이를 보고 최대한 비슷하게 오른쪽 벽 구성').
 - 자리: GLB 정면(x,y) → 우리 벽(x,y) 2D 닮음 변환(<이름>_align2d.json, 짝 홀드 16개로 구함). 지금 4번의 홀드와 짝이 되면 그 홀드의 '보이는 가운데'로 옮김(1번·점 구름에 맞춰 둔 자리).
 - 방향: 부분의 뒤(GLB -z)를 그 자리 벽면 쪽으로, 위(GLB y)를 벽면 위쪽으로.
 - 높이(튀어나온 정도): 그 부분 윤곽 안의 점 구름 높이(95%)에 맞춰 깊이 방향만 늘이고 줄임. 점이 모자라면 짝 홀드의 지금 높이, 그것도 없으면 폭의 35%. 뒷면은 벽 속 1cm.
 - 색: 편 사진 2(overlay/IMG_7208_right.png)의 그 윤곽 안 색 → 가장 가까운 기본 색.
 - 넣기: 짝 홀드 자리에는 'G' 후보로(손 조정 없앰), 짝이 없으면 새 자리(8300+부분 번호). 사용자가 점 구름으로 다시 만든 'M' 홀드·SKIP_K(조각 21·26, K2 와 그 위)·왼쪽 벽판 쪽(x < XMIN)·벽 밖은 건드리지 않음.
   새 부분과 많이 겹치는데 짝이 안 된 옛 자리는 뺌.
사용: python glb_right_build.py glb3 [--apply]
     후보만 더하기(벽은 그대로, 고르기 화면 탭에서 고름): python glb_right_build.py glb2 --key G2 --new0 8400 --cands-only --apply"""
import sys, json, os, shutil, numpy as np, cv2, open3d as o3d
from scipy.spatial import cKDTree
from matplotlib.path import Path
from wall_state import effective, Wall, O_, T

nm = sys.argv[1]; D = T + "new_right/"; G = np.load(D + nm + "_parts.npz"); GV, GF, GP = G["V"].astype(float), G["F"].astype(np.int64), G["P"].astype(int)
A2 = json.load(open(D + nm + "_align2d.json")); s2, R2, t2 = A2["s"], np.array(A2["R"]), np.array(A2["t"])
KEY = sys.argv[sys.argv.index("--key") + 1] if "--key" in sys.argv else "G"; CO = "--cands-only" in sys.argv; NEW0 = int(sys.argv[sys.argv.index("--new0") + 1]) if "--new0" in sys.argv else 8300
HAS = {h["k"]: set(h["cands"]) for h in json.load(open(O_ + "cand.json", encoding="utf-8"))["holds"]}; used_slots = set()
XMIN = 0.0; SKIP_K = {5121, 5126, 7212, 7213, 7214, 7262, 7263, 32, 42, 1003, 1004, 1005}; B = "out/mesh3d/bkred_1102/"; fr = json.load(open(B + "final/frame.json", encoding="utf-8")); Rf = np.array([fr["right_world"], fr["up_world"], fr["plane_normal_world"]])
pc = o3d.io.read_point_cloud(B + "merged_photo_video.ply"); Pc = (np.asarray(pc.points) - fr["plane_point_world"]) @ Rf.T * fr["cm_per_unit"] - fr["origin_offset_cm"]; Pc = Pc[Pc[:, 0] > -60]; KC = cKDTree(Pc[:, :2])
P = effective(); Wl = Wall()
SW = {"빨강": [200, 52, 48], "검정": [48, 48, 52], "파랑": [62, 104, 188], "보라": [140, 90, 190], "노랑": [236, 196, 60], "주황": [236, 140, 50], "초록": [98, 150, 80], "하늘": [120, 200, 190], "분홍": [236, 140, 170], "회색": [128, 128, 132], "흰색": [232, 232, 226]}
PJ = json.load(open(T + "overlay/IMG_7208_right.json")); PIM = cv2.cvtColor(cv2.imread(T + "overlay/IMG_7208_right.png", cv2.IMREAD_UNCHANGED), cv2.COLOR_BGRA2RGBA); PPC = PIM.shape[1] / PJ["w"]; pu0 = PJ["x"] - PJ["w"] / 2; pv1 = PJ["y"] + PIM.shape[0] / PPC / 2
GO = np.array([-60.0, -270.0]); GSH = (560, 400)                  # 겹침 판정용 1cm 칸 (x -60~340, y -270~290)


def grid_mask(xy):
    m = np.zeros(GSH, np.uint8); q = (xy - GO).astype(np.int32); cv2.fillPoly(m, [cv2.convexHull(q)], 1); return m


def wall_frame(c):                                                # 그 자리 벽면: 점, 법선(밖), 위, 오른쪽
    W_ = Wl.W[Wl.kt.query_ball_point(c, 15.0)]; wc = W_.mean(0); n = np.linalg.svd(W_ - wc)[2][2]; n = n if n[2] > 0 else -n
    up = np.array([0, 1.0, 0]) - n[1] * n; up /= np.linalg.norm(up); return wc, n, up, np.cross(up, n)


old = {}                                                          # 지금 4번에 놓인 오른쪽 벽판 홀드들의 보이는 윤곽
for ks, key in P["picks"].items():
    k = int(ks)
    if not key or k not in Wl.H or key not in Wl.H[k]["cands"]: continue
    X, f = Wl.placed(k, key, P["xforms"].get(ks)); fv, v = Wl.visible(X, f); Xv = X[v] if v.sum() >= 10 else X; c = Xv[:, :2].mean(0)
    if c[0] < XMIN - 40: continue
    m = np.zeros(GSH, np.uint8); q = (X[:, :2] - GO).astype(np.int32); cv2.fillPoly(m, [t for t in q[fv]], 1); wc, n, _, _ = wall_frame(c)
    old[k] = dict(c=c, key=key, m=m, h=float(((Xv - wc) @ n).max()))
rows, cand_add = [], []
for i in np.unique(GP):
    sel = GP == i; Vi = GV[sel]; imap = -np.ones(len(GV), np.int64); imap[np.nonzero(sel)[0]] = np.arange(sel.sum()); Fi = imap[GF[np.all(sel[GF], 1)]]
    xy = (s2 * (R2 @ Vi[:, :2].T)).T + t2; c = xy.mean(0)
    if c[0] < XMIN or not (Wl.W[:, 0].min() + 5 < c[0] < Wl.W[:, 0].max() - 5) or len(Wl.kt.query_ball_point(c, 6.0)) < 5: rows.append((i, "건너뜀 (왼쪽 벽판 쪽이거나 벽 밖)")); continue
    m = grid_mask(xy); best = None
    for k, o in old.items():                                       # 짝: 가운데가 서로의 윤곽 안이고 넓이 겹침이 가장 큰 옛 홀드
        ov = int((o["m"] & m).sum()); ci = np.clip((o["c"] - GO).astype(int), 0, [GSH[1] - 1, GSH[0] - 1]); cj = np.clip((c - GO).astype(int), 0, [GSH[1] - 1, GSH[0] - 1])
        if ov > 0 and (m[ci[1], ci[0]] or o["m"][cj[1], cj[0]]) and (best is None or ov > best[1]): best = (k, ov)
    k = best[0] if best else None
    if CO and k is not None and k in used_slots: k = None
    if CO and k is not None and KEY in HAS.get(k, ()): used_slots.add(k); rows.append((i, f"이미 있음 ({Wl.H[k]['id']})")); continue
    if not CO and k is not None and k in SKIP_K: old[k]["used"] = 1; rows.append((i, f"건너뜀 (짝 {Wl.H[k]['id']} 은 이미 맞춰 둔 것: 조각 21·26, K2 와 그 위)")); continue
    if not CO and k is not None and old[k]["key"] == "M": old[k]["used"] = 1; rows.append((i, f"건너뜀 (짝 {Wl.H[k]['id']} 은 점 구름으로 만든 모양 M 이라 그대로)")); continue
    if k is not None: old[k]["used"] = 1; xy = xy + (old[k]["c"] - c); c = old[k]["c"].copy()
    wc, n, up, e1 = wall_frame(c); wp = np.array([c[0], c[1], float(Wl.wz(c)[0])])
    z = Vi[:, 2] * s2; z = z - z.min(); L = np.c_[xy - c, z]
    near = KC.query_ball_point(c, float(np.ptp(xy, 0).max() / 2 + 2)); Q = Pc[near]
    hq = np.zeros(0)
    if len(Q): hidx = cv2.convexHull(xy.astype(np.float32), returnPoints=False).ravel(); inside = Path(xy[hidx]).contains_points(Q[:, :2]); hq = (Q[inside] - wp) @ n; hq = hq[hq > 0.8]
    if len(hq) >= 150: H_t = float(np.percentile(hq, 95)); src_h = f"점 구름 {len(hq)}점"
    elif k is not None and old[k]["h"] > 1.5: H_t = old[k]["h"]; src_h = "짝 홀드의 지금 높이"
    else: H_t = 0.35 * float(np.ptp(xy, 0).min()); src_h = "폭의 35%"
    fz = (H_t + 1.0) / max(z.max(), 1e-3); W3 = wp + L[:, :1] * e1 + L[:, 1:2] * up + (L[:, 2:] * fz - 1.0) * n
    px_ = np.c_[(xy[:, 0] - pu0) * PPC, (pv1 - xy[:, 1]) * PPC].astype(np.int32); pm = np.zeros(PIM.shape[:2], np.uint8); cv2.fillPoly(pm, [cv2.convexHull(px_)], 1); pm = cv2.erode(pm, np.ones((5, 5), np.uint8))
    pix = PIM[pm > 0]; pix = pix[pix[:, 3] > 0][:, :3].astype(int); cname = "회색"
    if len(pix) > 30:
        sat = pix.max(1) - pix.min(1); br = pix.mean(1); pk = pix[(sat > 45) | (br > 175)]
        if len(pk) > 20: colr = np.median(pk, 0); cname = min((x for x in SW if x != "회색"), key=lambda x: np.linalg.norm(np.array(SW[x]) - colr))
        elif np.median(br) < 80: cname = "검정"
    kc = (P.get("colors", {}).get(str(k)) or Wl.H[k].get("rgb")) if k is not None else None
    if kc and list(kc) != [150, 150, 150]: cname = min(SW, key=lambda x: np.linalg.norm(np.array(SW[x]) - np.array(kc)))      # 짝 홀드에 색이 정해져 있으면 그 색
    slot = k if k is not None else NEW0 + int(i)
    if CO and KEY in HAS.get(slot, ()): rows.append((i, "이미 있음 (새 자리)")); continue
    used_slots.add(slot)
    rows.append((i, f"→ {Wl.H[k]['id'] if k is not None else '새 자리 ' + str(slot)} · 높이 {H_t:.1f}cm ({src_h}) · {cname} · 크기 {np.ptp(xy, 0).round(0).tolist()}cm"))
    cand_add.append(dict(slot=slot, new=k is None, W3=W3, F=Fi, col=SW[cname], n=n, up=up, e1=e1, wp=wp, name=f"새 홀드 G{nm[-1]}-{i} ({cname})", part=int(i)))
for r in rows: print(f"[{r[0]}] {r[1]}")
newm = [grid_mask(c_["W3"][:, :2]) for c_ in cand_add]
outs = [k for k, o in old.items() if not o.get("used") and o["key"] != "M" and k not in SKIP_K and any((o["m"] & mm).sum() > 0.4 * o["m"].sum() for mm in newm)]
print("새 부분과 많이 겹쳐서 뺄 옛 자리:", [Wl.H[k]["id"] for k in outs])
print("오른쪽 벽판에 그대로 남는 옛 자리:", [Wl.H[k]["id"] for k, o in old.items() if not o.get("used") and k not in outs])
if "--apply" in sys.argv:
    CD = json.load(open(O_ + "cand.json", encoding="utf-8")); byk = {h["k"]: h for h in CD["holds"]}; picks, xf, cols = {}, {}, {}
    for c_ in cand_add:
        k = c_["slot"]
        if k not in byk:
            h = dict(k=k, id=c_["name"], virtual=True, auto=None, src=None, problems=[], rgb=c_["col"], o=np.round(c_["wp"], 3).tolist(), e1=np.round(c_["e1"], 5).tolist(), e2=np.round(c_["up"], 5).tolist(), n=np.round(c_["n"], 5).tolist(), grid=dict(a0=0.0, b0=0.0, step=0.5, w=1, h=1), cands={}, default=None, unit=None, base=0, skirt=[0, 0], keep=False)
            CD["holds"].append(h); byk[k] = h
        h = byk[k]; ho, h1, h2, hn = (np.array(h[x]) for x in ("o", "e1", "e2", "n")); W3 = c_["W3"]; ab = np.stack([(W3 - ho) @ h1, (W3 - ho) @ h2, (W3 - ho) @ hn], 1)
        nv0 = os.path.getsize(O_ + "cand_v.bin") // 12; nf0 = os.path.getsize(O_ + "cand_f.bin") // 12
        with open(O_ + "cand_v.bin", "ab") as f_: f_.write(ab.astype(np.float32).tobytes())
        with open(O_ + "cand_f.bin", "ab") as f_: f_.write(c_["F"].astype(np.uint32).tobytes())
        with open(O_ + "cand_c.bin", "ab") as f_: f_.write(np.tile(np.array(c_["col"], np.uint8), (len(ab), 1)).tobytes())
        h["cands"][KEY] = dict(v0=nv0, nv=len(ab), f0=nf0, nf=len(c_["F"]), h0=0, iou=1.0); picks[str(k)] = KEY; xf[str(k)] = dict(p=[0, 0, 0], q=[0, 0, 0, 1], s=[1, 1, 1]); cols[str(k)] = c_["col"]
    json.dump(CD, open(O_ + "cand.json", "w", encoding="utf-8"), ensure_ascii=False)
    if CO: print(f"후보 {KEY} 더함: {len(cand_add)}개 (새 자리 {sum(c_['new'] for c_ in cand_add)}개) — 벽에 넣은 것은 그대로"); sys.exit()
    shutil.copy(T + "pairs.json", T + f"pairs_backup_1112_{nm}.json"); X_ = json.load(open(T + "xf_patches.json", encoding="utf-8")); pid = f"right-{nm}-1112"; X_ = [p for p in X_ if p["id"] != pid]
    X_.append(dict(id=pid, note=f"오른쪽 벽판을 새 GLB({nm}) 부분으로 다시 구성 (glb_right_build.py)", picks=picks, xf=xf, colors=cols, out=[str(k) for k in outs])); json.dump(X_, open(T + "xf_patches.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(f"넣음: {len(picks)}개 (새 자리 {sum(c_['new'] for c_ in cand_add)}개), 뺌 {len(outs)}개 → patch {pid}")
