"""합친 벽 메시 → cm·벽 좌표 PLY (Blender 편집용).

- 좌표: x = 벽 앞에서 본 오른쪽, y = 위, z = 벽 밖 (단위 cm). make_relief_viewer.py 와 같은 변환.
- 기본판: 삼각형 --tris 개로 줄인 것.
- --flatten: 홀드가 아닌 벽 부분을 국소 벽면으로 '밀어서' 평평하게 만든 뒤 줄인다.
  평평한 곳은 삼각형이 거의 필요 없어서, 같은 삼각형 수에서 홀드에 디테일이 몰린다.
  홀드 = 주변(반경 R) 벽면보다 --hold-cm 이상 튀어나온 곳 (색과 무관, 모든 홀드).
"""
import argparse, os, json
import numpy as np
import open3d as o3d
from scipy.spatial import cKDTree
from hold_relief import qvec2rot

ap = argparse.ArgumentParser()
ap.add_argument("--mesh", required=True); ap.add_argument("--sparse-txt", required=True)
ap.add_argument("--cm-per-unit", type=float, required=True); ap.add_argument("--tris", type=int, default=300000)
ap.add_argument("--flatten", action="store_true"); ap.add_argument("--hold-cm", type=float, default=1.5)
ap.add_argument("--panels", action="store_true", help="--flatten 과 함께: 벽을 평평한 판 몇 장으로 (모서리 날카롭게)")
ap.add_argument("--panel-tol-cm", type=float, default=2.0); ap.add_argument("--max-panels", type=int, default=12)
ap.add_argument("--split", action="store_true", help="--flatten 과 함께: 벽과 홀드를 따로따로 PLY 로 (<out>_parts/)")
ap.add_argument("--min-hold-tris", type=int, default=150, help="이보다 작은 홀드 덩어리는 벽에 남김")
ap.add_argument("--radius-cm", type=float, default=30); ap.add_argument("--base-pct", type=float, default=20)
ap.add_argument("--out", required=True)
a = ap.parse_args()
K = a.cm_per_unit

m = o3d.io.read_triangle_mesh(a.mesh)
V = np.asarray(m.vertices)
L = [l for l in open(os.path.join(a.sparse_txt, "images.txt")) if not l.startswith("#")][::2]
cams = [(qvec2rot(np.array(l.split()[1:5], float)), np.array(l.split()[5:8], float)) for l in L]
cam_c = np.mean([-R.T @ t for R, t in cams], 0)
pm, inl = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(V)).segment_plane(1.0 / K, 3, 3000)
n = np.array(pm[:3]); n /= np.linalg.norm(n); c0 = V[inl].mean(0)
if (cam_c - c0) @ n < 0: n = -n
up = np.mean([-R[1] for R, _ in cams], 0); up -= (up @ n) * n; up /= np.linalg.norm(up)
rt = np.cross(up, n)
Q = np.stack([(V - c0) @ rt, (V - c0) @ up, (V - c0) @ n], -1) * K
off = Q.mean(0) * [1, 1, 0]; Q -= off                                      # 가로·세로 가운데 = 0
m.vertices = o3d.utility.Vector3dVector(Q)

if a.flatten:
    # 국소 벽면 (make_relief_viewer 와 같은 방식): 5cm 기준점마다 PCA 법선 + 하위 백분위 높이
    tree = cKDTree(Q)
    anc = np.asarray(o3d.geometry.PointCloud(o3d.utility.Vector3dVector(Q)).voxel_down_sample(5.0).points)
    A_c, A_n, A_b = [], [], []
    for c in anc:
        idx = tree.query_ball_point(c, a.radius_cm)
        if len(idx) < 30: continue
        X = Q[idx]; mu = X.mean(0); w, U = np.linalg.eigh(np.cov((X - mu).T)); nn = U[:, 0]
        if nn[2] < 0: nn = -nn
        A_c.append(mu); A_n.append(nn); A_b.append(np.percentile((X - mu) @ nn, a.base_pct))
    A_c, A_n, A_b = map(np.array, (A_c, A_n, A_b))
    dd, ii = cKDTree(A_c).query(Q, k=4); w = 1.0 / np.maximum(dd, 1e-3); w /= w.sum(1, keepdims=True)
    nrm = (A_n[ii] * w[..., None]).sum(1); nrm /= np.linalg.norm(nrm, axis=1, keepdims=True)
    prot = ((((Q[:, None, :] - A_c[ii]) * A_n[ii]).sum(-1) - A_b[ii]) * w).sum(1)
    # 홀드 경계 부드럽게: 돌출 hold-cm 이상은 그대로, 그 절반 이하는 완전히 밀기, 사이는 섞기
    t = np.clip((prot - 0.5 * a.hold_cm) / (0.5 * a.hold_cm), 0, 1)
    if not a.panels:
        Q2 = Q - ((1 - t) * prot)[:, None] * nrm
    else:
        # 벽 = 평평한 판 몇 장. 벽 부분 점으로 큰 평면을 차례로 찾고(RANSAC), 모든 꼭짓점에 가장 가까운 판 번호를 붙인 뒤
        # 판까지 거리 d 를 '홀드면 돌출만큼, 벽이면 0' 으로 바꾼다 → 판 사이 꺾이는 모서리는 날카롭게 남음
        W = Q[t <= 0]
        wp = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(W)).voxel_down_sample(2.0)
        rest = np.asarray(wp.points); planes, lab_s, S = [], [], []
        while len(rest) > 0.03 * len(wp.points) and len(planes) < a.max_panels:
            sub = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(rest))
            pm2, inl2 = sub.segment_plane(a.panel_tol_cm, 3, 4000)
            if len(inl2) < 0.02 * len(wp.points): break
            nn = np.array(pm2[:3]); dd0 = pm2[3]
            if nn[2] < 0: nn, dd0 = -nn, -dd0
            # 같은 평면이어도 떨어진 덩어리는 따로 (다른 판일 수 있음): 연결된 덩어리 중 큰 것만
            P_in = rest[inl2]; cl = np.array(o3d.geometry.PointCloud(o3d.utility.Vector3dVector(P_in)).cluster_dbscan(eps=5.0, min_points=5))
            for c in range(cl.max() + 1):
                ci = cl == c
                if ci.sum() < 0.01 * len(wp.points): continue
                planes.append((nn, dd0)); S.append(P_in[ci]); lab_s.append(np.full(ci.sum(), len(planes) - 1))
            rest = np.delete(rest, inl2, axis=0)
        S, lab_s = np.concatenate(S), np.concatenate(lab_s)
        _, nb = cKDTree(S).query(Q, k=9, workers=-1)                            # 주변 판 다수결
        pl = np.array([np.bincount(r, minlength=len(planes)).argmax() for r in lab_s[nb]])
        PN = np.array([p[0] for p in planes]); PD = np.array([p[1] for p in planes])
        d = (Q * PN[pl]).sum(1) + PD[pl]
        Q2 = Q + (t * prot - d)[:, None] * PN[pl]
        print("panels", len(planes), [int((pl == k).sum()) for k in range(len(planes))])
        json.dump([dict(normal=PN[k].round(4).tolist(), d_cm=round(float(PD[k]), 2),
                        tilt_from_vertical_deg=round(float(np.degrees(np.arcsin(np.clip(-PN[k] @ np.array([0, 1, 0]), -1, 1)))), 1),
                        vertices=int((pl == k).sum())) for k in range(len(planes))],
                  open(os.path.splitext(a.out)[0] + "_panels.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    m.vertices = o3d.utility.Vector3dVector(Q2)
    print("hold vertices %.1f%%  flattened %.1f%%" % (100 * (t >= 1).mean(), 100 * (t <= 0).mean()))

m = m.simplify_quadric_decimation(a.tris)
m.remove_degenerate_triangles(); m.remove_unreferenced_vertices(); m.compute_vertex_normals()
o3d.io.write_triangle_mesh(a.out, m, write_ascii=False)

if a.split and a.flatten:
    # 벽 / 홀드 나누기: 줄인 메시의 꼭짓점마다 가장 가까운 원래 꼭짓점의 '홀드 정도(t)'를 가져와,
    # 꼭짓점 셋 다 홀드 쪽인 면 = 홀드 면. 이어진 홀드 면 덩어리 하나 = 홀드 하나 (작은 덩어리는 벽에 남김)
    Vf = np.asarray(m.vertices); Ff = np.asarray(m.triangles)
    _, ni = cKDTree(np.asarray(Q2)).query(Vf, workers=-1)
    tv = t[ni]
    hold_f = (tv[Ff] > 0.5).all(1)
    sub = o3d.geometry.TriangleMesh(m.vertices, o3d.utility.Vector3iVector(Ff[hold_f]))
    tc, nt, _ = sub.cluster_connected_triangles(); tc, nt = np.asarray(tc), np.asarray(nt)
    big = np.where(nt >= a.min_hold_tris)[0]
    keep_hold = np.zeros(len(Ff), bool); hid = np.full(len(Ff), -1)
    hf_idx = np.where(hold_f)[0]
    for k, c in enumerate(big):
        sel = hf_idx[tc == c]; keep_hold[sel] = True; hid[sel] = k
    d = os.path.splitext(a.out)[0] + "_parts"; os.makedirs(d, exist_ok=True)
    for f in os.listdir(d): os.remove(os.path.join(d, f))
    def write(name, faces):
        part = o3d.geometry.TriangleMesh(m.vertices, o3d.utility.Vector3iVector(Ff[faces]))
        part.vertex_colors = m.vertex_colors; part.remove_unreferenced_vertices(); part.compute_vertex_normals()
        o3d.io.write_triangle_mesh(os.path.join(d, name + ".ply"), part)
        return np.asarray(part.vertices).mean(0)
    write("wall", ~keep_hold)
    # 번호: 위→아래, 왼→오른 (벽 정면 기준) 순서
    cen = [Vf[Ff[hid == k]].reshape(-1, 3).mean(0) for k in range(len(big))]
    order = sorted(range(len(big)), key=lambda k: (-round(cen[k][1] / 30), cen[k][0]))
    face_label = np.zeros(len(Ff), np.int16)                                  # 0 = 벽, 1.. = 홀드 번호
    for n_, k in enumerate(order, 1):
        write(f"hold_{n_:03d}", hid == k); face_label[hid == k] = n_
    np.save(os.path.splitext(a.out)[0] + "_facehold.npy", face_label)          # 면 순서는 a.out PLY 와 같음
    print("split: wall + holds", len(big), "->", d)
json.dump(dict(units="cm", axes="x=벽 앞에서 본 오른쪽, y=위, z=벽 밖", origin_offset_cm=off.round(2).tolist(),
               plane_normal_world=n.tolist(), plane_point_world=c0.tolist(), right_world=rt.tolist(), up_world=up.tolist(),
               cm_per_unit=K, source=os.path.basename(a.mesh), flattened=a.flatten),
          open(os.path.splitext(a.out)[0] + "_frame.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print("wrote", a.out, "tris", len(m.triangles), "verts", len(m.vertices), round(os.path.getsize(a.out) / 2**20, 1), "MB")
