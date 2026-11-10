"""3D 메시 → 모노톤 + 격자 + 돌출 등고선 뷰어 (한 파일 HTML).

- 메시를 벽 기준 좌표(cm)로 옮긴다: x = 벽 앞에서 본 오른쪽, y = 위, z = 벽 밖.
- '돌출'은 꼭짓점마다 그 주변(반경 R) 벽면에서 튀어나온 거리다. 벽이 여러 면으로 꺾여 있어도 되게 국소적으로 잰다.
  - 5cm 간격의 기준점마다 주변 점으로 평면 방향(PCA)을 잡는다.
  - 홀드는 일부라서 벽 높이 = 거리의 하위 백분위로 잡는다.
  - 꼭짓점은 가까운 기준점 4개를 거리 가중 평균한다.
결과 HTML 은 데이터가 안에 들어 있어 파일만 열면 된다 (three.js 는 CDN).
"""
import argparse, base64, json, os
import numpy as np
import open3d as o3d
from scipy.spatial import cKDTree
from hold_relief import qvec2rot

ap = argparse.ArgumentParser()
ap.add_argument("--mesh", required=True); ap.add_argument("--sparse-txt", required=True)
ap.add_argument("--cm-per-unit", type=float, required=True)
ap.add_argument("--tris", type=int, default=260000, help="줄일 삼각형 수 (파일 크기)")
ap.add_argument("--radius-cm", type=float, default=30); ap.add_argument("--base-pct", type=float, default=20)
ap.add_argument("--title", default="벽 3D 돌출 보기"); ap.add_argument("--template", required=True); ap.add_argument("--out", required=True)
a = ap.parse_args()
K = a.cm_per_unit

m = o3d.io.read_triangle_mesh(a.mesh)
if len(m.triangles) > a.tris: m = m.simplify_quadric_decimation(a.tris)
m.remove_unreferenced_vertices()
V = np.asarray(m.vertices); F = np.asarray(m.triangles)

# 벽 기준 좌표: 가장 큰 평면 법선(카메라 쪽) = z, 사진 위쪽 = y
L = [l for l in open(os.path.join(a.sparse_txt, "images.txt")) if not l.startswith("#")][::2]
cams = [(qvec2rot(np.array(l.split()[1:5], float)), np.array(l.split()[5:8], float)) for l in L]
cam_c = np.mean([-R.T @ t for R, t in cams], 0)
pc = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(V))
pm, inl = pc.segment_plane(1.0 / K, 3, 3000)
n = np.array(pm[:3]); n /= np.linalg.norm(n); c0 = V[inl].mean(0)
if (cam_c - c0) @ n < 0: n = -n
up = np.mean([-R[1] for R, _ in cams], 0); up -= (up @ n) * n; up /= np.linalg.norm(up)
rt = np.cross(up, n)
Q = np.stack([(V - c0) @ rt, (V - c0) @ up, (V - c0) @ n], -1) * K          # cm
Q -= Q.mean(0) * [1, 1, 0]                                                    # 가로·세로 가운데를 0 으로

# 국소 벽면 기준 돌출
tree = cKDTree(Q)
anc = np.asarray(o3d.geometry.PointCloud(o3d.utility.Vector3dVector(Q)).voxel_down_sample(5.0).points)
A_c, A_n, A_b = [], [], []
for c in anc:
    idx = tree.query_ball_point(c, a.radius_cm)
    if len(idx) < 30: continue
    X = Q[idx]; mu = X.mean(0)
    w, U = np.linalg.eigh(np.cov((X - mu).T)); nn = U[:, 0]
    if nn[2] < 0: nn = -nn                                                    # 벽 밖(사람 쪽)으로
    d = (X - mu) @ nn
    A_c.append(mu); A_n.append(nn); A_b.append(np.percentile(d, a.base_pct))
A_c, A_n, A_b = map(np.array, (A_c, A_n, A_b))
dd, ii = cKDTree(A_c).query(Q, k=4)
w = 1.0 / np.maximum(dd, 1e-3)
prot = (((Q[:, None, :] - A_c[ii]) * A_n[ii]).sum(-1) - A_b[ii])
prot = (prot * w).sum(1) / w.sum(1)
print("verts", len(Q), "tris", len(F), "protrusion pct", np.round(np.percentile(prot, [5, 50, 95, 99.5]), 1))

b64 = lambda arr: base64.b64encode(np.ascontiguousarray(arr).tobytes()).decode()
data = dict(title=a.title, n=int(len(Q)), m=int(len(F)),
            pos=b64(Q.astype(np.float32)), idx=b64(F.astype(np.uint32)), prot=b64(prot.astype(np.float32)),
            bounds=[Q.min(0).round(1).tolist(), Q.max(0).round(1).tolist()],
            prot_p95=round(float(np.percentile(prot, 99)), 1))
html = open(a.template, encoding="utf-8").read().replace("/*DATA*/null", json.dumps(data))
os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
open(a.out, "w", encoding="utf-8").write(html)
print("wrote", a.out, round(len(html) / 2**20, 1), "MB")
