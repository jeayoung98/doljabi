"""옮긴 라벨 정확도 검사: 같은 벽을 사람이 따로 라벨한 사진끼리 한쪽 정답을 다른 쪽으로 옮겨 사람 윤곽과 비교한다.
  위치: 옮긴 윤곽 vs 사람 윤곽 IoU(헝가리안 매칭, IoU>=0.3 을 같은 홀드로 봄)
  유형: 같은 홀드로 짝지어진 것 중 두 사람(또는 같은 사람의 두 번 라벨)의 hold_type 일치율 = 옮긴 라벨이 담는 잡음 수준
"""
import json, os, sys, itertools, collections, numpy as np, cv2
from scipy.optimize import linear_sum_assignment
sys.path.insert(0, os.path.dirname(__file__)); import propagate_labels as P

def mask(a, h, w, s=0.25):
    m = np.zeros((int(h * s), int(w * s)), np.uint8); cv2.fillPoly(m, [(P.poly_of(a) * s).astype(np.int32)], 1); return m

def transfer(rep_path, rc, tgt_path):
    rep0, tgt0 = P.imread(rep_path), P.imread(tgt_path)
    H, n, ratio = P.homography(P.feats(rep0, 0.4), P.feats(tgt0, 0.4)); A = rc["annotations"]; Pp = [P.poly_of(x) for x in A]
    sh = P.refine(P.resize(rep0, 0.5), P.resize(tgt0, 0.5), H, Pp, 0.5)
    Q = [cv2.perspectiveTransform(p[None], H)[0] for p in Pp]; fin, why = P.smooth(np.array([q.mean(0) for q in Q]), sh, 0.5)
    G = [cv2.perspectiveTransform(p[None], H)[0] for p in Pp]                     # 비교용: 전역 호모그래피만
    out = []
    for k, x in enumerate(A):
        out.append((x, Q[k] + fin[k], G[k], P.conf_of(sh[k][2], why[k])))
    return out, n, tgt0.shape[:2]

def evaluate(rep, rc, tgt, tc):
    moved, n, (h, w) = transfer(rep, rc, tgt); T = tc["annotations"]
    def seg(q): return {"segmentation": [q.ravel().tolist()]}
    MT = [mask(t, h, w) for t in T]
    def ious(polys):
        M = [mask(seg(q), h, w) for q in polys]; I = np.zeros((len(M), len(MT)))
        for i, m in enumerate(M):
            for j, t in enumerate(MT):
                inter = (m & t).sum()
                if inter: I[i, j] = inter / ((m | t).sum())
        return I
    I = ious([q for _, q, _, _ in moved]); Ig = ious([g for _, _, g, _ in moved])
    r, c = linear_sum_assignment(-I); pairs = [(i, j, I[i, j]) for i, j in zip(r, c) if I[i, j] >= 0.3]
    rg, cg = linear_sum_assignment(-Ig); pg = [Ig[i, j] for i, j in zip(rg, cg) if Ig[i, j] >= 0.3]
    same = [(moved[i][0]["attributes"].get("hold_type"), T[j]["attributes"].get("hold_type"), moved[i][3]) for i, j, _ in pairs
            if moved[i][0]["attributes"].get("type_confirmed") and T[j]["attributes"].get("type_confirmed")]
    return dict(inliers=n, matched=len(pairs), n_tgt=len(T), iou=np.mean([p[2] for p in pairs]), iou_global=np.mean(pg) if pg else 0, n_global=len(pg),
                type_agree=np.mean([a == b for a, b, _ in same]), n_type=len(same),
                by_conf={k: (round(np.mean([p[2] for p in pairs if moved[p[0]][3] == k]), 3), sum(moved[p[0]][3] == k for p in pairs)) for k in ["high", "mid", "low"]},
                confusion=collections.Counter((a, b) for a, b, _ in same if a != b).most_common(6))

if __name__ == "__main__":
    out = "data/labels/field_1026"; R = "1026암장"
    L = {"20261026_201248.jpg": ("2", P.SRC["20261026_201248.jpg"]), "20261026_201338.jpg": ("3", P.SRC["20261026_201338.jpg"]), "20261026_201456.jpg": ("4", P.SRC["20261026_201456.jpg"])}
    for a, b in itertools.permutations(L, 2):
        ca = json.load(open(os.path.join(out, L[a][1]), encoding="utf-8")); cb = json.load(open(os.path.join(out, L[b][1]), encoding="utf-8"))
        r = evaluate(f"{R}/{L[a][0]}/{a}", ca, f"{R}/{L[b][0]}/{b}", cb)
        print(f"{a[9:15]} -> {b[9:15]}: inliers {r['inliers']}  matched {r['matched']}/{r['n_tgt']}  IoU refined {r['iou']:.3f} (global-only {r['iou_global']:.3f}, n={r['n_global']})  "
              f"type agree {r['type_agree']:.3f} (n={r['n_type']})  by_conf {r['by_conf']}  diffs {r['confusion']}", flush=True)
