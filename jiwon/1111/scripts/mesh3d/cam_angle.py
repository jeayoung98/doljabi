"""벽마다 카메라가 벽을 얼마나 정면에서 봤는지. view_mesh_cde.py 가 만든 view/meta.json(벽 축)과 colmap/sparse_txt/images.txt 사용.
사용: python cam_angle.py <벽 폴더> [<벽 폴더> ...]   각 = 카메라가 보는 방향과 벽 정면 방향 사이 (0 = 정면, 90 = 벽을 따라 옆으로)
"""
import json, sys, numpy as np


def qrot(q):
    w, x, y, z = q
    return np.array([[1 - 2 * y * y - 2 * z * z, 2 * x * y - 2 * z * w, 2 * x * z + 2 * y * w],
                     [2 * x * y + 2 * z * w, 1 - 2 * x * x - 2 * z * z, 2 * y * z - 2 * x * w],
                     [2 * x * z - 2 * y * w, 2 * y * z + 2 * x * w, 1 - 2 * x * x - 2 * y * y]])


for W in sys.argv[1:]:
    m = json.load(open(W + "/view/meta.json")); B = np.array(m["axes_rows"]); o = np.array(m["origin"]); n = B[2]
    size = np.array(m["box_max"]) - np.array(m["box_min"]); g = {}
    for l in [l for l in open(W + "/colmap/sparse_txt/images.txt") if not l.startswith("#")][::2]:
        t = l.split(); R = qrot(np.array(t[1:5], float)); c = -R.T @ np.array(t[5:8], float)
        ang = np.degrees(np.arccos(np.clip(-(R.T[:, 2] @ n), -1, 1))); x = (c - o) @ B.T
        g.setdefault(t[-1].split("/")[0], []).append([ang, x[0], x[1], x[2]])
    print("==", W, " 범위 가로 %.1f 세로 %.1f" % (size[0], size[1]))
    allv = np.concatenate([np.array(v) for v in g.values()])
    for k, v in list(g.items()) + [("전체", allv)]:
        v = np.array(v)
        print("  %-12s %3d장  정면에서 벗어난 각 중앙 %3.0f도 (30도 안 %3.0f%%, 60도 넘음 %3.0f%%)  벽에서 거리/벽 세로 %.2f" %
              (k, len(v), np.median(v[:, 0]), (v[:, 0] < 30).mean() * 100, (v[:, 0] > 60).mean() * 100, np.median(v[:, 3]) / size[1]))
