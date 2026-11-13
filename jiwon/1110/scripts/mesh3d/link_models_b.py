"""02.b벽: COLMAP 이 따로 나눈 두 모델(근접 영상 모델 A, 벽 전체 모델 B)을 같은 DB 의 매칭으로 잇는다.
DB 의 two_view_geometries(검증된 매칭) 중 A 사진 ↔ B 사진 쌍에서, 양쪽 다 3D 점이 있는 특징점 → 3D-3D 대응
→ 배율 포함 Umeyama + RANSAC. 결과: T (A 좌표 → B 좌표, 4x4) 를 json 으로.
사용: python link_models_b.py <database.db> <A sparse_txt> <B sparse_txt> <out.json>
"""
import sys, json, sqlite3, collections, numpy as np

db, A, B, out = sys.argv[1:5]


def load(path):
    pts = {}
    for l in open(path + "/points3D.txt"):
        if l.startswith("#"): continue
        t = l.split(); pts[int(t[0])] = np.array(t[1:4], float)
    imgs = {}; ls = [l for l in open(path + "/images.txt") if not l.startswith("#")]
    for i in range(0, len(ls) - 1, 2):
        name = ls[i].split()[-1]; p2 = ls[i + 1].split(); ids = np.array(p2[2::3], int)
        imgs[name] = ids                                     # 특징점 번호 → 3D 점 id (-1 = 없음)
    return pts, imgs


pa, ia = load(A); pb, ib = load(B)
con = sqlite3.connect(db); name = dict(con.execute("select image_id, name from images"))
M = 2147483647; XA, XB = [], []; npair = collections.Counter()
for pid, rows, data in con.execute("select pair_id, rows, data from two_view_geometries where rows > 0"):
    i2 = pid % M; i1 = (pid - i2) // M; n1, n2 = name[i1], name[i2]
    m = np.frombuffer(data, np.uint32).reshape(rows, 2)
    if n1 in ia and n2 in ib: a_, b_ = n1, n2
    elif n2 in ia and n1 in ib: a_, b_ = n2, n1; m = m[:, ::-1]
    else: continue
    ka, kb = ia[a_], ib[b_]
    for x, y in m:
        if x < len(ka) and y < len(kb) and ka[x] >= 0 and kb[y] >= 0:
            XA.append(pa[ka[x]]); XB.append(pb[kb[y]]); npair[(a_, b_)] += 1
XA, XB = np.array(XA), np.array(XB)
print("A↔B 사진 쌍", len(npair), "3D-3D 대응", len(XA))
print("대응 많은 쌍:", npair.most_common(5))
if len(XA) < 20: sys.exit("대응이 너무 적음")
# 같은 3D 점 쌍 중복 제거
u = np.unique(np.round(np.hstack([XA, XB]), 6), axis=0); XA, XB = u[:, :3], u[:, 3:]; print("중복 뺀 대응", len(XA))


def umeyama(P, Q):
    mp, mq = P.mean(0), Q.mean(0); p, q = P - mp, Q - mq
    U, S, Vt = np.linalg.svd(q.T @ p / len(P)); D = np.eye(3); D[2, 2] = np.sign(np.linalg.det(U @ Vt))
    R = U @ D @ Vt; s = (S * np.diag(D)).sum() / p.var(0).sum(); return s, R, mq - s * R @ mp


thr = 0.01 * np.ptp(XB, 0).max(); rng = np.random.default_rng(0); best = (0, None)
for _ in range(5000):
    i = rng.choice(len(XA), 4, replace=False); s, R, t = umeyama(XA[i], XB[i])
    if not np.isfinite(s) or s <= 0: continue
    inl = np.linalg.norm(XA @ (s * R).T + t - XB, axis=1) < thr
    if inl.sum() > best[0]: best = (inl.sum(), inl)
inl = best[1]
for _ in range(3):
    s, R, t = umeyama(XA[inl], XB[inl]); inl = np.linalg.norm(XA @ (s * R).T + t - XB, axis=1) < thr
e = np.linalg.norm(XA @ (s * R).T + t - XB, axis=1)
bs = []
for _ in range(200):
    j = rng.choice(np.where(inl)[0], inl.sum()); bs.append(umeyama(XA[j], XB[j])[0])
print(f"inlier {inl.sum()}/{len(XA)}, 배율 {s:.5f} (95% {np.percentile(bs, 2.5):.5f}~{np.percentile(bs, 97.5):.5f}), inlier 오차 중앙 {np.median(e[inl]):.5f} (B 단위, 크기 {np.ptp(XB, 0).max():.2f})")
T = np.eye(4); T[:3, :3] = s * R; T[:3, 3] = t
json.dump(dict(T_A_to_B=T.tolist(), scale=s, n_corr=int(len(XA)), n_inlier=int(inl.sum()), n_pairs=len(npair)), open(out, "w"), indent=1)
