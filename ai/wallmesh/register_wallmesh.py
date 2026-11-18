"""1102 벽 메시(cm, 메시 좌표)를 A벽 wall_frame 좌표(m, y=위)로 정합하고 홀드를 holds_3d ID와 잇는다.

python -I register_wallmesh.py <wallmesh_1102 폴더> <analysis/incoming/1102_a벽/aligned 폴더>
결과: <wallmesh_1102>/registration/ (transform.json, hold_map.json, report.txt)
"""
import sys, os, json
import numpy as np
import open3d as o3d
import trimesh
from scipy.spatial import cKDTree

MESH, AL = sys.argv[1], sys.argv[2]
OUT = os.path.join(MESH, "registration"); os.makedirs(OUT, exist_ok=True)
log = []
def say(*a):
    s = " ".join(str(x) for x in a); print(s, flush=True); log.append(s)

reg = o3d.pipelines.registration
wf = json.load(open(os.path.join(AL, "wall_frame.json"), encoding="utf-8"))
pan = {p["id"]: p for p in wf["panels"]}
h3 = json.load(open(os.path.join(AL, "holds_3d.json"), encoding="utf-8"))["holds"]

def pcd_from(V, F, n):
    m = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(V), o3d.utility.Vector3iVector(F))
    p = m.sample_points_uniformly(n); p.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=6, max_nn=30)); return p

# 대상: wall_frame 이 만들어진 벽 메시 (m → cm)
tm = trimesh.load(os.path.join(AL, "wall_7163__to__Copy_of_5.glb"), force="mesh")
tgt = pcd_from(np.asarray(tm.vertices) * 100, np.asarray(tm.faces), 600_000)
# 원본: 벽 평평하게 하기 전 cm 메시
sm = o3d.io.read_triangle_mesh(os.path.join(MESH, "5_cm_30만.ply"))
src = pcd_from(np.asarray(sm.vertices), np.asarray(sm.triangles), 600_000)
say("target box cm", np.asarray(tgt.get_min_bound()).round(0), np.asarray(tgt.get_max_bound()).round(0))
say("source box cm", np.asarray(src.get_min_bound()).round(0), np.asarray(src.get_max_bound()).round(0))

# 초기값 1: 벽면 법선 묶음(패널 0·1) 맞추기 + 중심 맞추기
def wall_clusters(p):
    n = np.asarray(p.normals).copy(); n[n[:, 2] < 0] *= -1
    C = np.array([[0, 0, 1.], [-.45, -.23, .86]])
    for _ in range(20):
        k = np.argmax(n @ C.T, 1); C = np.array([n[k == j].sum(0) for j in range(2)]); C /= np.linalg.norm(C, axis=1, keepdims=True)
    return C
def kabsch(A, B):  # rows: A_i → B_i
    U, _, Vt = np.linalg.svd(A.T @ B); d = np.sign(np.linalg.det(Vt.T @ U.T))
    return Vt.T @ np.diag([1, 1, d]) @ U.T
cs = wall_clusters(src); n0, n1 = np.array(pan[0]["normal"]), np.array(pan[1]["normal"])
R0 = kabsch(np.array([cs[0], cs[1], np.cross(cs[0], cs[1])]), np.array([n0, n1, np.cross(n0, n1)]))
inits = []
for dx in range(-150, 151, 50):          # 두 판이 만나는 선 방향은 법선으로 안 정해져서 몇 군데서 시작
    T = np.eye(4); T[:3, :3] = R0
    T[:3, 3] = np.asarray(tgt.get_center()) - R0 @ np.asarray(src.get_center()) + np.array([dx, 0, 0])
    inits.append(("normals dx%+d" % dx, T))

# 초기값 2: FPFH + RANSAC
def feat(p, v):
    d = p.voxel_down_sample(v); d.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=v * 2, max_nn=30))
    return d, reg.compute_fpfh_feature(d, o3d.geometry.KDTreeSearchParamHybrid(radius=v * 5, max_nn=100))
sd, sf = feat(src, 5); td, tf = feat(tgt, 5)
for seed in range(3):
    o3d.utility.random.seed(seed)
    r = reg.registration_ransac_based_on_feature_matching(sd, td, sf, tf, True, 10, reg.TransformationEstimationPointToPoint(False), 3,
        [reg.CorrespondenceCheckerBasedOnEdgeLength(0.9), reg.CorrespondenceCheckerBasedOnDistance(10)], reg.RANSACConvergenceCriteria(400000, 0.999))
    inits.append((f"ransac{seed}", r.transformation))

def refine(T):
    for d in (12, 6, 3):
        T = reg.registration_icp(src, tgt, d, T, reg.TransformationEstimationPointToPlane(), reg.ICPConvergenceCriteria(max_iteration=60)).transformation
    return T, reg.evaluate_registration(src, tgt, 3, T)
best = None
for name, T in inits:
    T, ev = refine(T)
    say(f"  {name:14s} fitness@3cm {ev.fitness:.3f} rmse {ev.inlier_rmse:.2f}")
    if best is None or ev.fitness > best[2].fitness: best = (name, T, ev)
name, T, ev = best
say("best init", name)
# 스케일도 풀어 보기 (메시 cm 가 정확한지)
Ts = reg.registration_icp(src, tgt, 3, T, reg.TransformationEstimationPointToPoint(True), reg.ICPConvergenceCriteria(max_iteration=100)).transformation
scale = np.cbrt(np.linalg.det(Ts[:3, :3])); evs = reg.evaluate_registration(src, tgt, 3, Ts)
say(f"rigid: fitness@3cm {ev.fitness:.3f} rmse {ev.inlier_rmse:.2f} cm | with scale {scale:.4f}: fitness {evs.fitness:.3f} rmse {evs.inlier_rmse:.2f}")
if evs.fitness > ev.fitness + 0.01: T = Ts; say("→ 스케일 포함 변환 사용")
else: say("→ 강체 변환 사용 (스케일 1)")

# 결과 거리 분포 (원본 점 → 대상 표면)
d = np.asarray(o3d.geometry.PointCloud(src).transform(T).compute_point_cloud_distance(tgt))
say("source→target dist cm: median %.1f, p90 %.1f, <3cm %.0f%%, <10cm %.0f%%" % (np.median(d), np.percentile(d, 90), np.mean(d < 3) * 100, np.mean(d < 10) * 100))

# 검증: 법선 묶음이 패널 0·1 법선과 얼마나 맞나, 위쪽 방향
R = T[:3, :3] / np.cbrt(np.linalg.det(T[:3, :3]))
for j, (c, p) in enumerate(zip(cs, (n0, n1))):
    say(f"cluster c{j} → panel {j}: {np.degrees(np.arccos(np.clip((R @ c) @ p, -1, 1))):.1f} deg off")
say("mesh +y axis in wall frame:", (R @ [0, 1, 0]).round(3), " tilt from vertical %.1f deg" % np.degrees(np.arccos((R @ [0, 1, 0])[1])))

# 홀드 대응: 편집기 메시(7) + 면 라벨 → wall frame. holds_3d 중심에서 가장 가까운 편집기 면의 라벨
em = o3d.io.read_triangle_mesh(os.path.join(MESH, "7_편집기원본_10만.ply")); em.transform(T)
EV, EF = np.asarray(em.vertices), np.asarray(em.triangles)
lab = np.load(os.path.join(MESH, "7_편집기원본_10만_facehold.npy"))
fc = EV[EF].mean(1); kd = cKDTree(fc)
G = np.array([h["centroid"] for h in h3]) * 100
dist, fi = kd.query(G)
rows = []
for h, dd, f in zip(h3, dist, fi):
    # 중심 주변 5cm 안 면들의 라벨 다수결 (중심이 홀드 가장자리에 걸칠 때 대비)
    near = kd.query_ball_point(G[len(rows)], 5); ls = lab[near] if len(near) else np.array([lab[f]])
    v, c = np.unique(ls, return_counts=True)
    rows.append({"holds_3d_id": h["id"], "panel": h["panel"], "class": h.get("class"), "colour": h.get("colour"),
                 "editor_hold": int(v[np.argmax(c)]), "label_share": round(float(c.max() / c.sum()), 2), "dist_cm": round(float(dd), 1)})
ok = [r for r in rows if r["dist_cm"] < 8]
say(f"holds_3d {len(rows)}개 중 편집기 메시 8cm 안 {len(ok)}개, 그중 벽(0)으로 라벨된 것 {sum(r['editor_hold'] == 0 for r in ok)}개")
from collections import Counter
cnt = Counter(r["editor_hold"] for r in ok if r["editor_hold"])
say("편집기 홀드 1개에 holds_3d 여러 개 들어간 것:", sorted([(k, v) for k, v in cnt.items() if v > 1], key=lambda x: -x[1]))
ed_ids = set(np.unique(lab[lab > 0]).tolist())
say("holds_3d 와 안 이어진 편집기 홀드:", sorted(ed_ids - set(cnt)))

M = T.copy(); M[:3] *= 0.01        # 메시 cm → wall frame m
json.dump({"from": "1102암장_벽메시 (5·6·7단계 공통, cm)", "to": "wall_frame.json (m, y=위)", "M_mesh_cm_to_frame_m": M.tolist(),
           "M_mesh_cm_to_frame_cm": T.tolist(), "init": name, "fitness_3cm": ev.fitness, "rmse_cm": ev.inlier_rmse},
          open(os.path.join(OUT, "transform.json"), "w", encoding="utf-8"), indent=1, ensure_ascii=False)
json.dump(rows, open(os.path.join(OUT, "hold_map.json"), "w", encoding="utf-8"), indent=1, ensure_ascii=False)
open(os.path.join(OUT, "report.txt"), "w", encoding="utf-8").write("\n".join(log) + "\n")
em.compute_vertex_normals(); o3d.io.write_triangle_mesh(os.path.join(OUT, "editor_mesh_in_frame_cm.ply"), em)
say("saved", OUT)
