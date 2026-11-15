"""3D 문제 편집 화면(problem_viewer3d.html)의 '고친 것(ops)'을 화면과 똑같은 계산으로 다시 적용해 꼭짓점별 홀드 번호를 만든다.
(화면의 recompute()/region()/nearestLab() 를 그대로 옮긴 것 — 경계가 흔들린 저장본을 되살릴 때 씀)
사용: from replay_ops3d import replay;  L = replay(L0, ops, geom)   geom(i) → i번째 op 를 그릴 때의 꼭짓점 좌표(float32 n×3)
"""
import numpy as np


def in_poly(x, y, P2):
    c = np.zeros(len(x), bool); n = len(P2)
    for i in range(n):
        xi, yi = P2[i]; xj, yj = P2[i - 1]
        hit = ((yi > y) != (yj > y)) & (x < (xj - xi) * (y - yi) / (yj - yi + 1e-12) + xi); c ^= hit
    return c


def region(op, V):
    eye, f, r, u = (np.array(op["cam"][k], float) for k in ("eye", "f", "r", "u"))
    q = np.array(op["poly"], float) - eye; zq = q @ f; P2 = np.stack([(q @ r) / zq, (q @ u) / zq], 1)
    d = V - eye; z = d @ f; ok = (z >= zq.min() - 40) & (z <= zq.max() + 40); idx = np.where(ok)[0]
    x = (d[idx] @ r) / z[idx]; y = (d[idx] @ u) / z[idx]
    bb = (x >= P2[:, 0].min()) & (x <= P2[:, 0].max()) & (y >= P2[:, 1].min()) & (y <= P2[:, 1].max()); idx = idx[bb]
    return idx[in_poly(x[bb], y[bb], P2)]


def nearest_lab(at, V, L):
    return int(L[np.argmin(((V - np.array(at, float)) ** 2).sum(1))])


def replay(L0, ops, geom):
    L = L0.copy()
    for i, op in enumerate(ops):
        V = geom(i).astype(np.float32).astype(float)
        if op["t"] in ("hold", "add", "wall"):
            k = op["k"] if op["t"] == "hold" else nearest_lab(op["at"], V, L) if op["t"] == "add" else 0
            if op["t"] == "add" and not k: continue
            L[region(op, V)] = k
        elif op["t"] == "del":
            k = nearest_lab(op["at"], V, L)
            if k: L[L == k] = 0
        elif op["t"] == "merge":
            ks = [k for k in (nearest_lab(a, V, L) for a in op["ats"]) if k]
            if len(ks) > 1: L[np.isin(L, ks)] = ks[0]
    return L
