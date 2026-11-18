"""relabel 뒤 holds_3d 와 안 이어진 옛 편집기 덩어리: 위치(패널 좌표)·벽에서 높이·넓이."""
import sys, os, json
import numpy as np
import open3d as o3d
MESH, AL = sys.argv[1:3]
OUT = os.path.join(MESH, "registration")
T = np.array(json.load(open(os.path.join(OUT, "transform.json"), encoding="utf-8"))["M_mesh_cm_to_frame_m"])
pan = {p["id"]: p for p in json.load(open(os.path.join(AL, "wall_frame.json"), encoding="utf-8"))["panels"]}
m = o3d.io.read_triangle_mesh(os.path.join(MESH, "7_편집기원본_10만.ply"))
V = np.asarray(m.vertices) @ T[:3, :3].T + T[:3, 3]; F = np.asarray(m.triangles)
lab = np.load(os.path.join(OUT, "facehold_holds3d.npy")).astype(int)
area = np.linalg.norm(np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]]), axis=1) / 2 * 1e4  # cm2
C = V[F].mean(1)
def uvw(i, P):
    p = pan[i]; d = P - np.array(p["origin"]); return np.stack([d @ p["x"], d @ p["y"], d @ p["normal"]], 1)
wallF = lab == 0
print(f"{'id':>4} {'faces':>6} {'cm2':>6} {'panel':>5} {'u(m)':>12} {'v(m)':>12} {'h above wall cm p50/p90':>24}")
for k in sorted(set(lab[(lab > 0) & (lab < 1000)].tolist()), key=lambda k: -area[lab == k].sum()):
    f = lab == k
    if area[f].sum() < 150: continue
    best = None
    for i in (0, 1):
        q = uvw(i, C[f]); s = np.median(np.abs(q[:, 2]))
        if best is None or s < best[0]: best = (s, i, q)
    _, i, q = best
    # 주변 벽(같은 패널 좌표 30cm 안) 높이를 기준으로
    qw = uvw(i, C[wallF]); c = np.median(q[:, :2], 0)
    nb = np.linalg.norm(qw[:, :2] - c, axis=1) < max(0.3, np.ptp(q[:, :2], 0).max() / 2 + 0.1)
    base = np.median(qw[nb, 2]) if nb.sum() > 20 else 0.0
    h = (q[:, 2] - base) * 100
    print(f"{k:4d} {f.sum():6d} {area[f].sum():6.0f} {i:5d} {q[:,0].min():5.2f}..{q[:,0].max():5.2f} {q[:,1].min():5.2f}..{q[:,1].max():5.2f} {np.percentile(h,50):10.1f} / {np.percentile(h,90):5.1f}")
