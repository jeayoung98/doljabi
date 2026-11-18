import sys, glob, os
import numpy as np


def read_ply(p):
    with open(p, "rb") as f:
        b = f.read()
    end = b.index(b"end_header\n") + len(b"end_header\n")
    head = b[:end].decode()
    nv = int(head.split("element vertex ")[1].split()[0])
    nf = int(head.split("element face ")[1].split()[0])
    vt = np.dtype([("p", "<f8", 3), ("n", "<f8", 3), ("c", "u1", 3)])
    V = np.frombuffer(b, vt, nv, end)
    ft = np.dtype([("k", "u1"), ("i", "<u4", 3)])
    F = np.frombuffer(b, ft, nf, end + nv * vt.itemsize)
    assert (F["k"] == 3).all()
    return V["p"], V["n"], V["c"], F["i"]

def face_normals(P, I):
    a, b, c = P[I[:, 0]], P[I[:, 1]], P[I[:, 2]]
    n = np.cross(b - a, c - a)
    area = np.linalg.norm(n, axis=1) / 2
    return n / np.maximum(area[:, None] * 2, 1e-12), area

def tilt(n):  # deg from vertical; + = overhang (normal points down-ish toward y-)
    n = n if n[2] >= 0 else -n
    return np.degrees(np.arcsin(-n[1]))

if __name__ == '__main__':
    D = sys.argv[1]
    for name in ["5_cm_30만.ply", "6_cm_30만_벽평평.ply", "7_편집기원본_10만.ply", "6-1_벽홀드나눔/wall.ply"]:
        P, N, C, I = read_ply(os.path.join(D, name))
        lo, hi = P.min(0), P.max(0)
        print(f"== {name}: v {len(P)} f {len(I)} box x {lo[0]:.0f}..{hi[0]:.0f} y {lo[1]:.0f}..{hi[1]:.0f} z {lo[2]:.0f}..{hi[2]:.0f} cm")

    # wall panels: cluster wall face normals by direction (area-weighted histogram of tilt and yaw)
    P, N, C, I = read_ply(os.path.join(D, "6-1_벽홀드나눔/wall.ply"))
    n, area = face_normals(P, I)
    n[n[:, 2] < 0] *= -1
    tl = np.degrees(np.arcsin(np.clip(-n[:, 1], -1, 1)))      # + = overhang
    yaw = np.degrees(np.arctan2(n[:, 0], n[:, 2]))
    print("wall total area m2", round(area.sum() / 1e4, 2))
    # 2D area histogram, 5 deg bins
    H, te, ye = np.histogram2d(tl, yaw, bins=[np.arange(-45, 61, 5), np.arange(-60, 61, 10)], weights=area)
    print("top (tilt, yaw) bins by area share:")
    for k in np.argsort(H, None)[::-1][:8]:
        i, j = np.unravel_index(k, H.shape)
        print(f"  tilt {te[i]:+.0f}..{te[i+1]:+.0f}  yaw {ye[j]:+.0f}..{ye[j+1]:+.0f}  {H[i,j]/area.sum()*100:.1f}%")
    # tilt by height band
    cy = P[I].mean(1)[:, 1]
    for y0 in range(int(cy.min()) // 50 * 50, int(cy.max()) + 1, 50):
        m = (cy >= y0) & (cy < y0 + 50)
        if area[m].sum() < 1000: continue
        print(f"  y {y0:4d}..{y0+50:4d}: area-median tilt {np.median(np.repeat(tl[m], np.maximum(1, (area[m] / 5).astype(int)))):+.1f} deg, {area[m].sum()/1e4:.2f} m2")

    # holds
    hs = sorted(glob.glob(os.path.join(D, "6-1_벽홀드나눔", "hold_*.ply")))
    rows = []
    for h in hs:
        Ph, _, Ch, Ih = read_ply(h)
        rows.append((os.path.basename(h), len(Ih), Ph.mean(0), np.ptp(Ph, 0), Ch.mean(0)))
    print("holds", len(rows))
    sz = np.array([r[3] for r in rows])
    print("hold size cm median xyz", np.median(sz, 0).round(1), "max", sz.max(0).round(1))
    for r in sorted(rows, key=lambda r: -r[1])[:5]:
        print("  big", r[0], "faces", r[1], "size", r[3].round(1), "rgb", r[4].round())
    for r in sorted(rows, key=lambda r: r[1])[:5]:
        print("  small", r[0], "faces", r[1], "size", r[3].round(1))

    lab = np.load(os.path.join(D, "7_편집기원본_10만_facehold.npy"))
    u, c = np.unique(lab, return_counts=True)
    print("facehold", lab.shape, lab.dtype, "labels", len(u), "wall(0) faces", c[u == 0], "max label", u.max())
