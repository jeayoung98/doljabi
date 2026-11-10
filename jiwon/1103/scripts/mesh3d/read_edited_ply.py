"""홀드 편집기(hold_editor.html)에서 저장한 wall_cm_edited.ply 읽기.
PLY: 꼭짓점 x y z (cm) + red green blue, 면 vertex_indices + hold(short, 0 = 벽).
- 모듈로: V, C, F, H = read(path)
- 명령으로: 벽·홀드별 PLY 로 나누고 요약 JSON (홀드별 면 수, 중심, 크기, 벽에서 돌출) 저장
  python read_edited_ply.py --ply wall_cm_edited.ply --out edited_parts/
"""
import argparse, json, os
import numpy as np


def read(path):
    with open(path, "rb") as f:
        head = b""
        while not head.endswith(b"end_header\n"): head += f.readline()
        h = head.decode()
        nv = int(h.split("element vertex ")[1].split()[0]); nf = int(h.split("element face ")[1].split()[0])
        vt = np.dtype([("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("r", "u1"), ("g", "u1"), ("b", "u1")])
        v = np.frombuffer(f.read(nv * vt.itemsize), vt)
        ft = np.dtype([("n", "u1"), ("i", "<i4", 3), ("hold", "<i2")])
        fc = np.frombuffer(f.read(nf * ft.itemsize), ft)
    V = np.stack([v["x"], v["y"], v["z"]], 1).astype(np.float64); C = np.stack([v["r"], v["g"], v["b"]], 1)
    return V, C, fc["i"].astype(np.int64), fc["hold"].astype(np.int32)


if __name__ == "__main__":
    import open3d as o3d
    ap = argparse.ArgumentParser(); ap.add_argument("--ply", required=True); ap.add_argument("--out", required=True)
    a = ap.parse_args()
    V, C, F, H = read(a.ply); os.makedirs(a.out, exist_ok=True)
    wall = F[H == 0]; wV = V[np.unique(wall)]
    def save(name, faces):
        m = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(V), o3d.utility.Vector3iVector(faces))
        m.vertex_colors = o3d.utility.Vector3dVector(C / 255.0); m.remove_unreferenced_vertices(); m.compute_vertex_normals()
        o3d.io.write_triangle_mesh(os.path.join(a.out, name + ".ply"), m)
    save("wall", wall); save("all", F)
    from scipy.spatial import cKDTree
    wt = cKDTree(wV); rows = []
    for h in sorted(set(H.tolist()) - {0}):
        fs = F[H == h]; P = V[np.unique(fs)]; save(f"hold_{h:03d}", fs)
        # 돌출: 홀드 가까운 벽 점들로 평면을 맞추고 거리
        _, ii = wt.query(P.mean(0), k=min(400, len(wV))); W = wV[ii]; mu = W.mean(0)
        n = np.linalg.eigh(np.cov((W - mu).T))[1][:, 0]; n = n if n[2] >= 0 else -n
        rows.append(dict(hold=h, faces=int(len(fs)), center_cm=P.mean(0).round(1).tolist(),
                         size_cm=np.ptp(P, 0).round(1).tolist(), protrusion_cm=round(float(np.percentile((P - mu) @ n, 98)), 1)))
    json.dump(dict(source=os.path.basename(a.ply), units="cm", axes="x=right y=up z=out", holds=rows),
              open(os.path.join(a.out, "holds_summary.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("verts", len(V), "faces", len(F), "holds", len(rows), "->", a.out)
