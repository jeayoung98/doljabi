"""홀드 메시에서 '벽 위로 올라온 부분'만 남긴다. 4번 벽은 홀드 높이를 맞추려고 받은 3D 조각을 벽 속으로 밀어 넣어 둔 것이라, 벽 속에 묻힌 부분은 실제로 없는 모양이다.
  WallSurface(벽 메시).sd(점)  벽 표면에서 떨어진 거리 (cm). + = 벽 밖(등반가 쪽), - = 벽 속. 가장 가까운 벽 삼각형의 평면까지의 거리
  clip_above(V, F, sd)         sd >= 0 인 쪽만 남김. 벽을 가로지르는 삼각형은 벽 표면에서 자른다 (통째로 남기거나 버리지 않음)
"""
import numpy as np, trimesh
from scipy.spatial import cKDTree


class WallSurface:
    def __init__(self, wall_ply):
        t = np.asarray(trimesh.load(wall_ply, process=False).triangles); self.c = t.mean(1); n = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
        n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-12; n[n[:, 2] < 0] *= -1; self.n = n; self.kt = cKDTree(self.c)      # 벽 법선은 벽 밖(z > 0) 쪽으로

    def sd(self, X):
        X = np.atleast_2d(np.asarray(X, float)); j = self.kt.query(X)[1]; return ((X - self.c[j]) * self.n[j]).sum(1)


def clip_above(V, F, s):
    """s = 꼭짓점마다 벽에서의 거리. s >= 0 인 부분만 남긴 (V2, F2). 삼각형 감기 방향은 그대로"""
    V = np.asarray(V, float); F = np.asarray(F); s = np.asarray(s, float); ins = s[F] >= 0; k = ins.sum(1)
    newV, cache, out = [V], {}, [F[k == 3]]
    def cut(a, b):      # 변 a-b 가 벽을 지나는 점 (a 는 벽 위, b 는 벽 속)
        key = (a, b) if a < b else (b, a)
        if key not in cache: t = s[a] / (s[a] - s[b]); cache[key] = len(V) + len(cache); newV.append((V[a] + t * (V[b] - V[a]))[None])
        return cache[key]
    extra = []
    for f, m in zip(F[(k == 1) | (k == 2)], ins[(k == 1) | (k == 2)]):
        f = [int(x) for x in f]
        if m.sum() == 1:        # 꼭짓점 하나만 벽 위 → 작은 삼각형 하나
            i = int(np.argmax(m)); a, b, c = f[i], f[(i + 1) % 3], f[(i + 2) % 3]; extra.append([a, cut(a, b), cut(a, c)])
        else:                   # 둘이 벽 위 → 사각형 = 삼각형 둘
            i = int(np.argmin(m)); c, a, b = f[i], f[(i + 1) % 3], f[(i + 2) % 3]; p, q = cut(a, c), cut(b, c); extra += [[a, b, q], [a, q, p]]
    if extra: out.append(np.array(extra, int))
    V2 = np.concatenate(newV); F2 = np.concatenate(out) if len(out) else np.zeros((0, 3), int)
    used = np.unique(F2); mp = -np.ones(len(V2), int); mp[used] = np.arange(len(used)); return V2[used], mp[F2]
