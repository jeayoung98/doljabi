"""새 오른쪽 벽 GLB(Tripo, 색 없음)를 부분별 꼭짓점·면으로 풀어 저장: tripo/new_right/<이름>_parts.npz (V, F, P = 부분 번호)"""
import sys, numpy as np, trimesh
nm = sys.argv[1]; D = "out/mesh3d/bkred_1102/tripo/new_right/"; sc = trimesh.load(D + nm + ".glb"); Vs, Fs, Ps = [], [], []; off = 0
for node in sc.graph.nodes_geometry:
    tf, gname = sc.graph[node]; g = sc.geometry[gname]; i = int(gname.split("[")[1].rstrip("]")) if "[" in gname else len(Vs)
    if len(g.faces) < 20: continue
    Vs.append(trimesh.transform_points(g.vertices, tf)); Fs.append(g.faces + off); Ps.append(np.full(len(g.vertices), i)); off += len(g.vertices)
V = np.concatenate(Vs).astype(np.float32); F = np.concatenate(Fs).astype(np.int32); P = np.concatenate(Ps).astype(np.int16)
np.savez_compressed(D + nm + "_parts.npz", V=V, F=F, P=P); print(nm, "부분", len(np.unique(P)), "꼭짓점", len(V))
for i in np.unique(P): X = V[P == i]; print(f"  [{i}] 가운데 {X.mean(0).round(3).tolist()} 크기 {np.ptp(X, 0).round(3).tolist()}")
