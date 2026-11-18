"""Where does each grip's jaw line sit on the hold's real mesh?  (offline, numpy + scipy only)
python jaw_edge.py <problem .sim.json> <parts dir> [hold ids ...] [--out jaw_edges.json]

For every grip (a_m, b_m, mid_m, dir) of a hold: start at mid_m on the mesh surface and walk away from the pull direction
(-dir, i.e. up for a jug pulled down) along the surface in 4 mm steps, snapping to the surface, until the surface ends
(no mesh vertex within 1 cm of the next step). That last point is the lip the fingertips hook over. The table gives the
distance mid_m -> lip; a large value means the data's jaw line is not at the lip (the hand ends up in the middle of the hold).
jaw_edges.json = {hold num: {grip index: [x, y, z lip point, m]}} (so a run needs no mesh)."""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

sys.stdout.reconfigure(encoding="utf-8")


def read_ply(path):
    raw = Path(path).read_bytes()
    head = raw[:raw.index(b"end_header") + 11].decode()
    nv = int(head.split("element vertex ")[1].split()[0])
    vd = np.dtype([("p", "<f8", 3), ("n", "<f8", 3), ("c", "u1", 3)])
    return np.frombuffer(raw[len(head.encode()):len(head.encode()) + nv * vd.itemsize], vd)["p"]


def to_sim(P, S):
    R = np.array(S["frame"]["R_wall_to_sim"])
    off = S["frame"]["floor_offset_cm"]
    Q = P @ R.T
    Q[:, 2] -= off
    return Q / 100


def lip(tree, V, mid, d, step=0.004, reach=0.01, max_len=0.12):
    """Walk from mid along -d over the surface; the last point that still has mesh within `reach`."""
    _, i = tree.query(mid)
    p = V[i].copy()
    m = -d / np.linalg.norm(d)
    best = p.copy()
    for _ in range(int(max_len / step)):
        q = p + step * m
        idx = tree.query_ball_point(q, reach)
        if not idx:
            break
        p = V[idx].mean(0)                       # snap to the local surface
        if (p - best) @ m < -1e-9:               # slid back: no progress
            break
        best = p
    return best


def main():
    a = [x for x in sys.argv[1:] if not x.startswith("--")]
    out = Path(sys.argv[sys.argv.index("--out") + 1]) if "--out" in sys.argv else None
    if out:
        a = [x for x in a if x != str(out)]
    S = json.loads(Path(a[0]).read_text(encoding="utf-8"))
    parts = Path(a[1])
    only = set(a[2:])
    res, rows = {}, []
    for h in S["holds"]:
        num = str(h["num"])
        if only and num not in only and h["hold_id"] not in only:
            continue
        if not h.get("grips"):
            continue
        f = parts / Path(h["mesh_file"]).name
        if not f.exists():
            continue
        V = to_sim(read_ply(f), S)
        tree = cKDTree(V)
        for g in h["grips"]:
            mid, d = np.asarray(g["mid_m"], float), np.asarray(g["dir"], float)
            e = lip(tree, V, mid, d)
            shift = float(np.linalg.norm(e - mid))
            res.setdefault(num, {})[str(g["index"])] = [round(float(v), 4) for v in e] + [round(shift, 4)]
            rows.append((h["hold_id"], g["index"], g["coef"], np.round(d, 2).tolist(), round(100 * shift, 1)))
    print("홀드 입구 coef  당기는 방향(dir)        입구 가운데 → 턱 끝 거리(cm)")
    for r in rows:
        print(f"{r[0]:5} {r[1]:3} {r[2]:5} {str(r[3]):24} {r[4]:5}")
    if out:
        out.write_text(json.dumps(res, ensure_ascii=False), encoding="utf-8")
        print("->", out)


if __name__ == "__main__":
    main()
