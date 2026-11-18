"""Does the 1102 wall mesh (cm, 'wall frame') = panel 0 + panel 1 of A wall?
Compare (1) wall normal clusters vs wall_frame.json panel normals, (2) hold centers vs holds_3d.json."""
import sys, os, glob, json
import numpy as np
from scipy.spatial import cKDTree
sys.path.insert(0, os.path.dirname(__file__))
from inspect_wallmesh import read_ply, face_normals  # noqa: E402

MESH, AL = sys.argv[1], sys.argv[2]
wf = json.load(open(os.path.join(AL, "wall_frame.json"), encoding="utf-8"))
h3 = json.load(open(os.path.join(AL, "holds_3d.json"), encoding="utf-8"))["holds"]
pan = {p["id"]: p for p in wf["panels"]}

# panel normals expressed in panel-0 basis (x0, y0, n0)
B0 = np.array([pan[0]["x"], pan[0]["y"], pan[0]["normal"]])
print("panel normals in panel-0 basis:")
for i, p in pan.items():
    n = B0 @ np.array(p["normal"])
    print(f"  p{i} overhang(gravity) {p['overhang_deg']:5.1f}  in p0 frame: tilt {np.degrees(np.arcsin(-n[1])):+5.1f} yaw {np.degrees(np.arctan2(n[0], n[2])):+6.1f}  share {p['share']}")

# mesh wall normals: 3-means on area-weighted normals
P, _, _, I = read_ply(os.path.join(MESH, "6-1_벽홀드나눔/wall.ply"))
n, a = face_normals(P, I); n[n[:, 2] < 0] *= -1
C = np.array([[0, 0, 1.], [-.45, -.23, .86], [-.57, -.73, .38]])
for _ in range(20):
    k = np.argmax(n @ C.T, 1)
    C = np.array([(n[k == j] * a[k == j, None]).sum(0) for j in range(len(C))]); C /= np.linalg.norm(C, axis=1, keepdims=True)
print("mesh wall normal clusters (mesh frame):")
for j, c in enumerate(C):
    print(f"  c{j} tilt {np.degrees(np.arcsin(-c[1])):+5.1f} yaw {np.degrees(np.arctan2(c[0], c[2])):+6.1f}  area {a[k == j].sum() / a.sum() * 100:.0f}%")
print("  angle c0-c1", round(np.degrees(np.arccos(C[0] @ C[1])), 1), " p0-p1", round(np.degrees(np.arccos(np.dot(pan[0]["normal"], pan[1]["normal"]))), 1))

# holds: mesh centers (cm) vs holds_3d centroids -> panel-0 basis (cm), solve translation by ICP-ish NN
M = np.array([read_ply(h)[0].mean(0) for h in sorted(glob.glob(os.path.join(MESH, "6-1_벽홀드나눔", "hold_*.ply")))])
G = np.array([h["centroid"] for h in h3]) * 100
pid = np.array([h["panel"] for h in h3])
G0 = G @ B0.T
for name, Q in [("panel-0 basis", G0), ("gravity frame as-is", G)]:
    t = np.median(M, 0) - np.median(Q, 0)
    for _ in range(30):
        d, j = cKDTree(Q + t).query(M)
        ok = d < np.percentile(d, 60)
        t += np.median(M[ok] - (Q[j[ok]] + t), 0)
    d, j = cKDTree(Q + t).query(M)
    print(f"{name}: offset cm {t.round(1)}  NN dist median {np.median(d):.1f} cm, <10cm {np.mean(d < 10) * 100:.0f}%  matched panels {dict(zip(*np.unique(pid[j[d < 10]], return_counts=True)))}")
print("holds_3d per panel", dict(zip(*np.unique(pid, return_counts=True))), "mesh holds", len(M))
