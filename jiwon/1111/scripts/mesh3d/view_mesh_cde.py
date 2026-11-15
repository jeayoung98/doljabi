"""c·d·e벽: dense 점구름(fused.ply) → 브라우저로 볼 가벼운 메시 (<벽>/view/wall.ply + meta.json + front.jpg). GPU 는 안 쓴다.
좌표: x 오른쪽, y 위(카메라들의 위쪽 평균), z 벽 밖(카메라 쪽). 단위는 COLMAP 단위 그대로 — 아직 cm 로 안 맞춘 상태.
사용 (서버 ~/hold3d/cde):  python view_mesh_cde.py e [삼각형 수=1500000] [poisson depth=11]
"""
import json, os, sys, time
import numpy as np, open3d as o3d, cv2
from scipy.spatial import cKDTree

W = sys.argv[1]; NT = int(sys.argv[2]) if len(sys.argv) > 2 else 1500000; DEPTH = int(sys.argv[3]) if len(sys.argv) > 3 else 11
WS = W + "/colmap"; OUT = W + "/view"; os.makedirs(OUT, exist_ok=True); T0 = time.time()
def log(*a): print("[%4ds]" % (time.time() - T0), *a, flush=True)


def qrot(q):
    w, x, y, z = q
    return np.array([[1 - 2 * y * y - 2 * z * z, 2 * x * y - 2 * z * w, 2 * x * z + 2 * y * w],
                     [2 * x * y + 2 * z * w, 1 - 2 * x * x - 2 * z * z, 2 * y * z - 2 * x * w],
                     [2 * x * z - 2 * y * w, 2 * y * z + 2 * x * w, 1 - 2 * x * x - 2 * y * y]])


def write_ply(path, V, C, F):
    v = np.zeros(len(V), dtype=[("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("r", "u1"), ("g", "u1"), ("b", "u1")])
    v["x"], v["y"], v["z"] = V.T.astype(np.float32); v["r"], v["g"], v["b"] = (np.clip(C, 0, 1) * 255).astype(np.uint8).T
    f = np.zeros(len(F), dtype=[("n", "u1"), ("i", "<u4", (3,))]); f["n"] = 3; f["i"] = F
    head = ("ply\nformat binary_little_endian 1.0\nelement vertex %d\nproperty float x\nproperty float y\nproperty float z\n"
            "property uchar red\nproperty uchar green\nproperty uchar blue\nelement face %d\nproperty list uchar uint vertex_indices\nend_header\n") % (len(V), len(F))
    with open(path, "wb") as o: o.write(head.encode()); o.write(v.tobytes()); o.write(f.tobytes())


pc = o3d.io.read_point_cloud(WS + "/dense/fused.ply"); n_in = len(pc.points); log("점", n_in)
L = [l for l in open(WS + "/sparse_txt/images.txt") if not l.startswith("#")][::2]
cams = [(qrot(np.array(l.split()[1:5], float)), np.array(l.split()[5:8], float)) for l in L]
camc = np.array([-R.T @ t for R, t in cams])

# 벽 좌표: 가장 큰 평면의 법선 = z (카메라 쪽), 카메라 위쪽 평균 = y
P = np.asarray(pc.points); ext0 = float(np.linalg.norm(np.percentile(P, 95, 0) - np.percentile(P, 5, 0)))
sub = pc.random_down_sample(min(1.0, 300000 / len(P)))
pm, inl = sub.segment_plane(0.01 * ext0, 3, 3000)
n = np.array(pm[:3]); n /= np.linalg.norm(n); c0 = np.asarray(sub.points)[inl].mean(0)
if (camc.mean(0) - c0) @ n < 0: n = -n
up = np.mean([-R[1] for R, _ in cams], 0); up -= (up @ n) * n; up /= np.linalg.norm(up); rt = np.cross(up, n)
B = np.stack([rt, up, n])
Q = (P - c0) @ B.T; Nw = np.asarray(pc.normals) @ B.T; C = np.asarray(pc.colors)
lo, hi = np.percentile(Q, 0.2, 0), np.percentile(Q, 99.8, 0)
keep = np.all((Q >= lo) & (Q <= hi), 1); Q, Nw, C = Q[keep], Nw[keep], C[keep]
ext = float(max(hi[0] - lo[0], hi[1] - lo[1])); vox = ext / 3000
log("벽 범위(단위) 가로 %.2f 세로 %.2f 깊이 %.2f / 평면 안쪽 점 %.0f%%" % (hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2], 100 * len(inl) / len(sub.points)))

pc = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(Q)); pc.colors = o3d.utility.Vector3dVector(C); pc.normals = o3d.utility.Vector3dVector(Nw)
pc = pc.voxel_down_sample(vox); pc, _ = pc.remove_statistical_outlier(20, 2.0); pc.normalize_normals()
Pv, Cv = np.asarray(pc.points), np.asarray(pc.colors); log("정리한 점", len(Pv))

# 정면에서 본 그림 (확인용)
Wp = 1600; s = Wp / (hi[0] - lo[0]); Hp = int((hi[1] - lo[1]) * s) + 1
i = np.clip(((Pv[:, 0] - lo[0]) * s).astype(int), 0, Wp - 1); j = np.clip(((hi[1] - Pv[:, 1]) * s).astype(int), 0, Hp - 1)
o = np.argsort(Pv[:, 2]); img = np.full((Hp, Wp, 3), 235, np.uint8); img[j[o], i[o]] = (Cv[o][:, ::-1] * 255).astype(np.uint8)
cv2.imwrite(OUT + "/front.jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 88])

mesh, _ = o3d.geometry.TriangleMesh.create_from_point_cloud_poisson(pc, depth=DEPTH); log("poisson 삼각형", len(mesh.triangles))
kP = cKDTree(Pv)
mesh.remove_vertices_by_mask(kP.query(np.asarray(mesh.vertices), workers=-1)[0] > ext / 400)      # 실제 점에서 먼 면(지어낸 면) 제거
tri, cnt, _ = mesh.cluster_connected_triangles(); tri = np.asarray(tri); cnt = np.asarray(cnt)
mesh.remove_triangles_by_mask(cnt[tri] < 5000); mesh.remove_unreferenced_vertices(); log("다듬은 삼각형", len(mesh.triangles))
if len(mesh.triangles) > NT: mesh = mesh.simplify_quadric_decimation(NT)
mesh.remove_degenerate_triangles(); mesh.remove_unreferenced_vertices()
V = np.asarray(mesh.vertices); F = np.asarray(mesh.triangles)
Cm = Cv[kP.query(V, k=4, workers=-1)[1]].mean(1)
write_ply(OUT + "/wall.ply", V, Cm, F)
cw = (camc - c0) @ B.T
meta = dict(wall=W, unit="colmap", verts=len(V), tris=len(F), points_in=n_in, images=len(cams),
            box_min=V.min(0).round(4).tolist(), box_max=V.max(0).round(4).tolist(),
            cam_mean=cw.mean(0).round(4).tolist(), cams=cw.round(3).tolist(), origin=c0.tolist(), axes_rows=B.tolist())
json.dump(meta, open(OUT + "/meta.json", "w"))
log("완료: 정점", len(V), "삼각형", len(F), "wall.ply %.1f MB" % (os.path.getsize(OUT + "/wall.ply") / 2**20))
