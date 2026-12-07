"""사진마다 홀드 마스크(Mask R-CNN) → 3D 점에 투표 → 여러 사진의 같은 홀드를 하나로 묶는다.

색만으로 3D 점을 고르면 그림자·모서리·테이프가 섞인다. 그래서
1) COLMAP 왜곡 보정 사진(dense/images)마다 holdvol_maskrcnn 으로 홀드/볼륨 인스턴스를 찾고, 마스크 색으로 빨강/검정/기타를 정한다.
2) dense 점을 각 사진에 투영 (dense 깊이맵으로 가려진 점 제외) → 인스턴스마다 '그 안에 보이는 3D 점' 집합.
3) 3D 점을 많이 공유하는 인스턴스끼리 union-find 로 묶음 = 3D 홀드. 색은 인스턴스 다수결.
결과: <out>/lift.json, lift_points.npz, lift_overview.png
"""
import argparse, json, os, sys, collections
import numpy as np
import cv2
import torch
import open3d as o3d
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import rgb_to_hsv

sys.path[:0] = [os.path.dirname(os.path.abspath(__file__)), os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")]
from holdvol_maskrcnn import build, prep_sample, to_t, imread
from hold_relief import qvec2rot

plt.rcParams["font.family"] = ["Malgun Gothic", "NanumGothic", "DejaVu Sans"]; plt.rcParams["axes.unicode_minus"] = False


def read_depth(p):
    with open(p, "rb") as f:
        hdr = b""; n = 0
        while n < 3:
            ch = f.read(1); hdr += ch; n += ch == b"&"
        w, h, c = map(int, hdr.decode().split("&")[:3]); a = np.fromfile(f, np.float32)
    return a.reshape((w, h, c), order="F").transpose(1, 0, 2).squeeze()


def mask_color(img_bgr, m, colors=("red", "black")):
    # 가늘고 긴 마스크 = 테이프·모서리 → 홀드 아님
    cs, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    (_, _), (rw, rh), _ = cv2.minAreaRect(max(cs, key=cv2.contourArea))
    if max(rw, rh) > 5 * max(min(rw, rh), 1): return "other", 0.0
    px = img_bgr[m][:, ::-1] / 255.0
    hsv = rgb_to_hsv(px); h, s, v = hsv[:, 0], hsv[:, 1], hsv[:, 2]
    if "orange" in colors:
        # 주황(산호색 포함)은 빨강과 색상이 붙어 있음 → 둘 중 많은 쪽 (02.b 벽: 빨강 < 0.018 ≤ 주황 < 0.09)
        red = (((h < 0.018) | (h > 0.965)) & (s > 0.4) & (v > 0.2)).mean()
        org = ((h >= 0.018) & (h < 0.125) & (s > 0.35) & (v > 0.35)).mean()   # 조명 따라 0.10~0.11까지 감 (노랑은 0.15~)
        if org > 0.35 and org > red: return "orange", org
    else:
        red = (((h < 0.03) | (h > 0.965)) & (s > 0.4) & (v > 0.2)).mean()    # 분홍(색상 0.88~0.96)은 빼기
    if "red" in colors and red > 0.35: return "red", red
    if "mint" in colors:
        # 민트는 채도가 낮음 (02.b 벽: 색상 0.47~0.52, 채도 0.14~0.24)
        # 초크가 두껍게 묻은 민트는 가장자리만 옅은 민트 (iPhone 영상 채도 0.07~0.1) → 채도 기준 낮추고 비율도 낮춤
        mint = ((h > 0.42) & (h < 0.56) & (s > 0.065) & (v > 0.4)).mean()
        if mint > 0.2: return "mint", mint
    if "black" not in colors: return "other", 0.0
    # 검정: 벽(어두운 회색)보다 확실히 더 어둡고 색이 없음 — 초크 묻은 검정은 절대값으로는 회색과 안 갈림
    big = cv2.dilate(m.astype(np.uint8), np.ones((31, 31), np.uint8)) > 0
    near = cv2.dilate(m.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
    ring = big & ~near
    if ring.sum() < 50: return "other", 0.0
    v_ring = np.median(rgb_to_hsv(img_bgr[ring][:, ::-1] / 255.0)[:, 2])
    v_in, s_in = np.median(v), np.median(s)
    if v_in < 0.5 and s_in < 0.35 and v_in < 0.82 * v_ring: return "black", float(1 - v_in / max(v_ring, 1e-6))
    return "other", max(red, 0.0)


ap = argparse.ArgumentParser()
ap.add_argument("--dense", required=True, help="COLMAP dense 폴더 (images/, stereo/, sparse/, fused.ply)")
ap.add_argument("--sparse-txt", required=True, help="dense/sparse 를 TXT 로 바꾼 폴더")
ap.add_argument("--model", default="weights/holdvol_maskrcnn.pt")
ap.add_argument("--score", type=float, default=0.5)
ap.add_argument("--voxel", type=float, default=0.01, help="점구름 다운샘플 (월드 단위)")
ap.add_argument("--scales", default="1", help="검출할 사진 크기 배율들, 예: 1,0.5,0.33 (가까이 찍은 영상용)")
ap.add_argument("--colors", default="red,black", help="나눌 홀드 색: red,black,mint,orange 중에서")
ap.add_argument("--out", required=True)
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
COLORS = tuple(a.colors.split(","))
PREFIX = {"red": "R", "black": "K", "mint": "M", "orange": "O", "other": "X"}
FACE = {"red": "red", "black": "black", "mint": "#3cbfa8", "orange": "#ff8c1a"}

# 카메라 (왜곡 보정된 PINHOLE)
cams = {}
for l in open(os.path.join(a.sparse_txt, "cameras.txt")):
    if l.startswith("#") or not l.strip(): continue
    t = l.split(); cams[t[0]] = (int(t[2]), int(t[3]), np.array(t[4:8], float))
views = []
L = [l for l in open(os.path.join(a.sparse_txt, "images.txt")) if not l.startswith("#")]
for l in L[::2]:
    t = l.split(); views.append(dict(name=t[9], R=qvec2rot(np.array(t[1:5], float)), t=np.array(t[5:8], float), cam=cams[t[8]]))

pc = o3d.io.read_point_cloud(os.path.join(a.dense, "fused.ply")).voxel_down_sample(a.voxel)
P, C = np.asarray(pc.points), (np.asarray(pc.colors) * 255).astype(np.uint8)
print("points", len(P), "views", len(views))

# 1) 인스턴스 마스크
ck = torch.load(a.model, map_location="cpu"); m = build(False); m.load_state_dict(ck["state_dict"]); m.to("cuda").eval()
inst = []   # (view, mask, cls, color, score)
scales = [float(s) for s in a.scales.split(",")]
for vi, v in enumerate(views):
    img0 = imread(os.path.join(a.dense, "images", v["name"])); H0, W0 = img0.shape[:2]
    got = []
    for f in scales:
        # 가까이 찍어 화면을 꽉 채운 홀드는 모델이 못 잡음 → 줄여서 회색 캔버스 가운데에 놓고 다시 검출
        sm = img0 if f == 1 else cv2.resize(img0, None, fx=f, fy=f, interpolation=cv2.INTER_AREA)
        y0, x0 = (H0 - sm.shape[0]) // 2, (W0 - sm.shape[1]) // 2
        can = img0 if f == 1 else np.full_like(img0, 128)
        if f != 1: can[y0:y0 + sm.shape[0], x0:x0 + sm.shape[1]] = sm
        img, _ = prep_sample(can, [], ck["max_side"])
        with torch.no_grad(): o = m([to_t(img, "cuda")])[0]
        for lab, sc, mk in zip(o["labels"].cpu().numpy(), o["scores"].cpu().numpy(), (o["masks"][:, 0] > 0.5).cpu().numpy()):
            if sc < a.score: continue
            mk = cv2.resize(mk.astype(np.uint8), (W0, H0), interpolation=cv2.INTER_NEAREST)
            if f != 1: mk = cv2.resize(mk[y0:y0 + sm.shape[0], x0:x0 + sm.shape[1]], (W0, H0), interpolation=cv2.INTER_NEAREST)
            mk = mk > 0
            if mk.sum() < 400: continue
            if any(np.logical_and(mk, g).sum() > 0.6 * np.logical_or(mk, g).sum() for g in got): continue   # 다른 크기에서 이미 잡은 홀드
            got.append(mk)
            col, frac = mask_color(img0, mk, COLORS)
            inst.append(dict(view=vi, mask=mk, cls=int(lab), color=col, score=float(sc)))
print("instances", len(inst), collections.Counter(i["color"] for i in inst))

# 2) 인스턴스마다 보이는 3D 점
pts_of = []
by_view = collections.defaultdict(list)
for k, it in enumerate(inst): by_view[it["view"]].append(k)
pts_of = [np.zeros(0, int)] * len(inst)
seen = np.zeros(len(P))                                  # 점이 보인 사진 수
for vi in range(len(views)):
    ks = by_view.get(vi, [])
    v = views[vi]; W, H, (fx, fy, cx, cy) = v["cam"]
    Xc = P @ v["R"].T + v["t"]; z = Xc[:, 2]
    u = fx * Xc[:, 0] / z + cx; w = fy * Xc[:, 1] / z + cy
    ok = (z > 0) & (u >= 0) & (w >= 0) & (u < W - 1) & (w < H - 1)
    D = read_depth(os.path.join(a.dense, "stereo", "depth_maps", v["name"] + ".geometric.bin"))
    sx, sy = D.shape[1] / W, D.shape[0] / H
    iu, iw = np.round(u * sx).astype(int).clip(0, D.shape[1] - 1), np.round(w * sy).astype(int).clip(0, D.shape[0] - 1)
    d = D[iw, iu]
    vis = ok & (d > 0) & (np.abs(z - d) < 0.02 * d)          # 그 사진 깊이맵과 2% 안 = 가려지지 않고 보이는 점
    seen[vis] += 1
    iu0, iw0 = np.round(u).astype(int).clip(0, W - 1), np.round(w).astype(int).clip(0, H - 1)
    for k in ks:
        mk = inst[k]["mask"]
        pts_of[k] = np.where(vis & mk[iw0, iu0])[0]

# 3) 점마다 투표 → 색 홀드 점만 3D 로 군집
#    (인스턴스끼리 공유 점으로 묶으면 큰 마스크 하나가 이웃 홀드를 줄줄이 이어 벽 전체가 한 덩어리가 됨)
votes = {c: np.zeros(len(P)) for c in COLORS + ("other",)}
vol = np.zeros(len(P))
for k, it in enumerate(inst):
    votes[it["color"]][pts_of[k]] += 1
    if it["cls"] == 2: vol[pts_of[k]] += 1
holds = []
lab = np.full(len(P), -1)
span = np.linalg.norm(np.percentile(P, 98, 0) - np.percentile(P, 2, 0))
for col in COLORS:
    v = votes[col]; tot = sum(votes.values())
    keep = np.where((v >= 2) & (v >= 0.6 * np.maximum(seen, 1)) & (v >= 0.6 * tot))[0]   # 보인 사진 대부분에서 그 색 홀드
    print(f"  {col}: 표 2개 이상 {int((v >= 2).sum())}, 보인 사진 60% 이상 {int(((v >= 2) & (v >= 0.6 * np.maximum(seen, 1))).sum())}, 최종 {len(keep)}")
    if len(keep) < 50: continue
    sub = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(P[keep]))
    cl = np.array(sub.cluster_dbscan(eps=span * 0.004, min_points=10))
    for l in range(cl.max() + 1):
        idx = keep[cl == l]
        if len(idx) < 150: continue
        ev = np.sort(np.linalg.eigvalsh(np.cov((P[idx] - P[idx].mean(0)).T)))[::-1]
        if np.sqrt(ev[1] / max(ev[0], 1e-12)) < 0.15: continue          # 카메라 방향으로 길게 늘어진 선 모양 잡음
        lab[idx] = len(holds)
        holds.append(dict(color=col, n=len(idx), idx=idx, seen_median=float(np.median(seen[idx])),
                          volume=bool(np.median(vol[idx] / np.maximum(v[idx], 1)) > 0.5),
                          center=P[idx].mean(0).tolist(), size=float(np.ptp(P[idx], 0).max())))
holds.sort(key=lambda h: (h["color"], -h["n"]))
cnt = collections.Counter()
for h in holds:
    pre = PREFIX[h["color"]]; cnt[pre] += 1; h["id"] = f"{pre}{cnt[pre]}"
print({k: v for k, v in cnt.items()})

# 개요 그림 (첫 사진들 평균 시선 방향에서 정사영)
fwd = np.mean([v["R"][2] for v in views], 0); fwd /= np.linalg.norm(fwd)
upv = np.mean([-v["R"][1] for v in views], 0); upv -= (upv @ fwd) * fwd; upv /= np.linalg.norm(upv)
rt = np.cross(fwd, upv)
fig, ax = plt.subplots(figsize=(14, 14))
ax.scatter(P @ rt, P @ upv, c=C / 255, s=0.4)
for h in holds:
    if h["color"] == "other": continue
    c = np.array(h["center"])
    ax.text(c @ rt, c @ upv, h["id"], fontsize=12, weight="bold", color="white", ha="center", va="center",
            bbox=dict(boxstyle="round,pad=0.15", fc=FACE[h["color"]], alpha=.85))
ax.set_aspect("equal"); ax.axis("off")
ax.set_title("홀드 검출 모델 + 3D 투표 결과 (" + ", ".join(f"{c} {PREFIX[c]}" for c in COLORS) + ")")
fig.savefig(os.path.join(a.out, "lift_overview.png"), dpi=70, bbox_inches="tight"); plt.close(fig)

np.savez_compressed(os.path.join(a.out, "lift_points.npz"), P=P, C=C, lab=lab, **{f"idx_{h['id']}": h["idx"] for h in holds})
json.dump([{k: v for k, v in h.items() if k != "idx"} for h in holds], open(os.path.join(a.out, "lift.json"), "w", encoding="utf-8"),
          ensure_ascii=False, indent=1)
for h in holds:
    print(h["id"], h["n"], "seen", h["seen_median"], "vol" if h["volume"] else "", "size %.2f" % h["size"])
