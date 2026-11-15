"""02.b벽: 근접 영상 모델(A) → 벽 전체 모델(B) 잇기. COLMAP 매칭으로는 거리 차이가 커서 안 이어졌다.
근접 프레임을 여러 배율로 줄여(멀리서 찍은 것처럼) 벽 사진과 SIFT 매칭 → 기본행렬 RANSAC
→ 양쪽 특징점에서 4px 안의 COLMAP 3D 점을 찾아 3D-3D 대응 → 배율 포함 Umeyama RANSAC.
사용: python link_models_sift_b.py <images 루트> <A sparse_txt> <B sparse_txt> <out.json>
"""
import sys, json, collections, numpy as np, cv2
cv2.setNumThreads(0)                 # fork 전에 OpenCV 스레드를 꺼야 작업자가 멈추지 않음
from scipy.spatial import cKDTree

root, A, B, out = sys.argv[1:5]
STEP_A = int(__import__("os").environ.get("STEP_A", "1"))   # 근접 프레임 몇 장마다 1장
SCALES = [0.5, 0.33, 0.22]     # 근접 프레임 줄이는 배율


def load(path):
    pts = {}
    for l in open(path + "/points3D.txt"):
        if l.startswith("#"): continue
        t = l.split(); pts[int(t[0])] = np.array(t[1:4], float)
    imgs = {}; ls = [l for l in open(path + "/images.txt") if not l.startswith("#")]
    for i in range(0, len(ls) - 1, 2):
        name = ls[i].split()[-1]; p2 = ls[i + 1].split()
        xy = np.array([p2[0::3], p2[1::3]], float).T; ids = np.array(p2[2::3], int); k = ids >= 0
        imgs[name] = (xy[k], np.array([pts[j] for j in ids[k]]))
    return imgs


ia, ib = load(A), load(B)
sift = cv2.SIFT_create(nfeatures=12000)


def feats(name, s=1.0, maxside=None):
    im = cv2.imread(root + "/" + name, 0)
    if maxside: s = min(s, maxside / max(im.shape))
    if s != 1: im = cv2.resize(im, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    k, d = sift.detectAndCompute(im, None)
    return np.array([p.pt for p in k]) / s, d


nb = [n for n in ib if not n.startswith("gal_vid/")]               # 벽 사진: 갤럭시 사진 + 4K 프레임
print("벽 사진", len(nb), "근접 프레임", len(list(ia)[::STEP_A]), flush=True)
FB = {n: feats(n, maxside=3000) for n in nb}
KB = {n: (cKDTree(ib[n][0]), ib[n][1]) for n in nb}
flann = cv2.FlannBasedMatcher(dict(algorithm=1, trees=4), dict(checks=64))
def one(an):                    # 근접 프레임 하나 × 배율 × 벽 사진 전부 (프로세스마다 따로)
    cv2.setNumThreads(1)
    fl = cv2.FlannBasedMatcher(dict(algorithm=1, trees=4), dict(checks=64))
    ka_tree, ka_xyz = cKDTree(ia[an][0]), ia[an][1]; xa, xb, pr = [], [], {}
    for s in SCALES:
        pa, da = feats(an, s)
        if da is None or len(da) < 50: continue
        for bn in nb:
            pb, db = FB[bn]
            mm = fl.knnMatch(da, db, k=2)
            g = [m[0] for m in mm if len(m) == 2 and m[0].distance < 0.75 * m[1].distance]
            if len(g) < 25: continue
            x1 = pa[[m.queryIdx for m in g]]; x2 = pb[[m.trainIdx for m in g]]
            F, inl = cv2.findFundamentalMat(x1, x2, cv2.USAC_MAGSAC, 3.0, 0.999, 5000)
            if F is None or inl.sum() < 20: continue
            inl = inl.ravel() > 0; x1, x2 = x1[inl], x2[inl]
            d1, j1 = ka_tree.query(x1); d2, j2 = KB[bn][0].query(x2); ok = (d1 < 4) & (d2 < 4)
            if ok.sum() < 6: continue
            xa += list(ka_xyz[j1[ok]]); xb += list(KB[bn][1][j2[ok]]); pr[(an, bn, s)] = int(ok.sum())
    return xa, xb, pr


import multiprocessing as mp
XA, XB, pairs = [], [], collections.Counter()
with mp.get_context("fork").Pool(int(sys.argv[5]) if len(sys.argv) > 5 else 8) as pool:   # fork: 벽 사진 특징점은 복사 없이 공유
    for k, (xa, xb, pr) in enumerate(pool.imap_unordered(one, sorted(ia)[::STEP_A])):
        XA += xa; XB += xb; pairs.update(pr)
        if k % 10 == 0: print(k, "프레임 끝, 누적 대응", len(XA), flush=True)
XA, XB = np.array(XA), np.array(XB)
print("쌍", len(pairs), "3D-3D 대응", len(XA)); print(pairs.most_common(8))
np.savez(out.replace(".json", "_corr.npz"), XA=XA, XB=XB)
if len(XA) < 20: sys.exit("대응 부족")


def umeyama(P, Q):
    mp, mq = P.mean(0), Q.mean(0); p, q = P - mp, Q - mq
    U, S, Vt = np.linalg.svd(q.T @ p / len(P)); D = np.eye(3); D[2, 2] = np.sign(np.linalg.det(U @ Vt))
    R = U @ D @ Vt; s = (S * np.diag(D)).sum() / p.var(0).sum(); return s, R, mq - s * R @ mp


thr = 0.005 * np.ptp(XB, 0).max(); rng = np.random.default_rng(0); best = (0, None)
for _ in range(20000):
    i = rng.choice(len(XA), 4, replace=False); s, R, t = umeyama(XA[i], XB[i])
    if not np.isfinite(s) or s <= 0: continue
    inl = np.linalg.norm(XA @ (s * R).T + t - XB, axis=1) < thr
    if inl.sum() > best[0]: best = (inl.sum(), inl)
inl = best[1]
for _ in range(3):
    s, R, t = umeyama(XA[inl], XB[inl]); inl = np.linalg.norm(XA @ (s * R).T + t - XB, axis=1) < thr
e = np.linalg.norm(XA @ (s * R).T + t - XB, axis=1)
bs = [umeyama(XA[j], XB[j])[0] for j in (rng.choice(np.where(inl)[0], inl.sum()) for _ in range(200))]
print(f"inlier {inl.sum()}/{len(XA)}, 배율 {s:.5f} (95% {np.percentile(bs, 2.5):.5f}~{np.percentile(bs, 97.5):.5f}), "
      f"오차 중앙 {np.median(e[inl]):.5f} / 임계 {thr:.5f} (B 단위)")
T = np.eye(4); T[:3, :3] = s * R; T[:3, 3] = t
json.dump(dict(T_A_to_B=T.tolist(), scale=s, n_corr=int(len(XA)), n_inlier=int(inl.sum()), n_pairs=len(pairs)), open(out, "w"), indent=1)
