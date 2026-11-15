"""3D 벽 뷰어용 데이터: dense 점구름을 벽 정면 좌표(cm)로 바꾸고, 확정 홀드 라벨을 붙여 viewer.bin / viewer.json 으로 저장.
viewer.bin = float32 xyz (cm) | uint8 rgb | uint8 hold 번호(0 = 벽) ; 같은 폴더의 wall3d.html 이 읽는다.
"""
import argparse, json, os
import numpy as np
import open3d as o3d
from scipy.spatial import cKDTree
from hold_relief import qvec2rot

ap = argparse.ArgumentParser()
ap.add_argument("--ply", required=True); ap.add_argument("--sparse-txt", required=True)
ap.add_argument("--seg", required=True, help="lift_points.npz / holds_final.json / shape/shape_summary.json 이 있는 폴더")
ap.add_argument("--cm-per-unit", type=float, required=True); ap.add_argument("--voxel-cm", type=float, default=0.5)
ap.add_argument("--out", required=True)
a = ap.parse_args()
K = a.cm_per_unit

pc = o3d.io.read_point_cloud(a.ply).voxel_down_sample(a.voxel_cm / K)
pc, _ = pc.remove_statistical_outlier(20, 2.0)
P, C = np.asarray(pc.points), (np.asarray(pc.colors) * 255).astype(np.uint8)

# 벽 정면 좌표: 가장 큰 평면의 법선(카메라 쪽) = z, 사진 위쪽 = y
L = [l for l in open(os.path.join(a.sparse_txt, "images.txt")) if not l.startswith("#")][::2]
cams = [(qvec2rot(np.array(l.split()[1:5], float)), np.array(l.split()[5:8], float)) for l in L]
cam_c = np.mean([-R.T @ t for R, t in cams], 0)
pm, inl = pc.segment_plane(1.0 / K, 3, 3000)
n = np.array(pm[:3]); n /= np.linalg.norm(n); c0 = P[inl].mean(0)
if (cam_c - c0) @ n < 0: n = -n
up = np.mean([-R[1] for R, _ in cams], 0); up -= (up @ n) * n; up /= np.linalg.norm(up)
rt = np.cross(up, n)
def to_cm(X): return np.stack([(X - c0) @ rt, (X - c0) @ up, (X - c0) @ n], -1) * K
Q = to_cm(P).astype(np.float32)

# 확정 홀드 라벨 (lift 점과 1cm 안이면 그 홀드)
D = np.load(os.path.join(a.seg, "lift_points.npz"))
holds = json.load(open(os.path.join(a.seg, "holds_final.json"), encoding="utf-8"))
shape = {s["id"]: s for s in json.load(open(os.path.join(a.seg, "shape", "shape_summary.json"), encoding="utf-8"))}
lab = np.zeros(len(P), np.uint8)
meta = []
for k, h in enumerate(holds, 1):
    X = D["P"][D["idx_" + h["id"]]]
    d, _ = cKDTree(X).query(P, distance_upper_bound=1.0 / K)
    lab[np.isfinite(d)] = k
    s = shape.get(h["id"], {})
    meta.append(dict(id=h["id"], color=h["color"], center=to_cm(X.mean(0)[None])[0].round(1).tolist(),
                     width_cm=s.get("width_cm"), height_cm=s.get("height_cm"), protrusion_cm=s.get("protrusion_max_cm")))

os.makedirs(a.out, exist_ok=True)
with open(os.path.join(a.out, "viewer.bin"), "wb") as f:
    f.write(Q.tobytes()); f.write(C.tobytes()); f.write(lab.tobytes())
json.dump(dict(count=int(len(P)), holds=meta, cm_per_unit=K,
               bounds=[Q.min(0).round(1).tolist(), Q.max(0).round(1).tolist()]),
          open(os.path.join(a.out, "viewer.json"), "w", encoding="utf-8"), ensure_ascii=False)
print("points", len(P), "hold points", int((lab > 0).sum()), "size MB", round(os.path.getsize(os.path.join(a.out, "viewer.bin")) / 2**20, 1))
