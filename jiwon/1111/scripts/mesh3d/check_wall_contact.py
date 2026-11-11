"""4번 벽에 넣은 홀드마다 바닥이 벽(또는 그 밑의 다른 홀드)에 닿아 있는지 잰다. 손 조정(이동·회전·크기)까지 적용한 자리 기준.
 - 뜸: 홀드의 가장 낮은 부분이 벽·다른 홀드 어디에도 안 닿고 떠 있는 거리 (cm)
 - 묻힘: 홀드 겉면 중 벽 속(1.6cm 넘게 아래)으로 들어간 비율
사용: python check_wall_contact.py   (tripo/pairs.json 의 picks·xforms, composite/ 자료를 읽음)
"""
import json, numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

T_ = "out/mesh3d/bkred_1102/tripo/"; O_ = T_ + "composite/"; CD = json.load(open(O_ + "cand.json", encoding="utf-8")); P = json.load(open(T_ + "pairs.json", encoding="utf-8")); H = {str(h["k"]): h for h in CD["holds"]}
CV = np.fromfile(O_ + "cand_v.bin", np.float32).reshape(-1, 3); W = np.load(O_ + "wall_clean.npz"); WV = W["V"].astype(float); ktw = cKDTree(WV[:, :2]); SRC = dict(O="우리 3D", L="왼쪽 벽", R="오른쪽 벽", M="새로 만든 것")
def world(k, s):
    h = H[k]; c = h["cands"][s]; ab = CV[c["v0"]:c["v0"] + c["nv"]].astype(float); o, e1, e2, n = (np.array(h[x]) for x in ("o", "e1", "e2", "n")); loc = ab[:, :1] * e1 + ab[:, 1:2] * e2 + ab[:, 2:] * n
    x = P.get("xforms", {}).get(k) or {}; R = Rotation.from_quat(x.get("q", [0, 0, 0, 1])).as_matrix(); return o + np.array(x.get("p", [0, 0, 0])) + (loc * np.array(x.get("s", [1, 1, 1]))) @ R.T, ab[:, 2]
pcs = {k: world(k, s) for k, s in P.get("picks", {}).items() if k in H and s in H[k]["cands"]}; rows = []
for k, (X, hh) in pcs.items():
    body = hh > -1.0                                               # 밑동을 막느라 벽 밑으로 내려 둔 테두리(−1.5cm)는 빼고 홀드 몸통만
    Xb = X[body] if body.sum() > 50 else X; d = Xb[:, 2] - WV[ktw.query(Xb[:, :2])[1], 2]; bottom = float(np.percentile(d, 2)); on = None      # bottom: 홀드의 가장 낮은 부분이 벽에서 얼마나 떨어져 있나 (+ 떠 있음, − 벽 속)
    if bottom > 0.7:                                               # 벽에서 떠 있으면 다른 홀드 위에 얹혀 있는지 봄
        low = Xb[d <= np.percentile(d, 4)]; best = (9e9, None)
        for kk, v in pcs.items():
            if kk != k: dd = float(np.median(cKDTree(v[0][::3]).query(low)[0])); best = min(best, (dd, kk))
        if best[0] < 1.5: on = H[best[1]]["id"]
    rows.append((H[k]["id"], SRC[P["picks"][k]], bottom, on, float(np.mean(d < -1.6)), k in P.get("xforms", {})))
ok = [r for r in rows if -2.0 <= r[2] <= 0.7]; onh = [r for r in rows if r[2] > 0.7 and r[3]]; fl = [r for r in rows if r[2] > 0.7 and not r[3]]; sk = [r for r in rows if r[2] < -2.0]
print(f"넣은 홀드 {len(rows)}개: 벽에 닿음 {len(ok)}개, 다른 홀드 위에 얹힘 {len(onh)}개, 떠 있음 {len(fl)}개, 벽 속으로 들어감 {len(sk)}개   (기준: 가장 낮은 부분이 벽에서 −2.0 ~ +0.7cm 면 닿은 것)")
print("--- 떠 있는 홀드 (벽에도 다른 홀드에도 안 닿음)")
for r in sorted(fl, key=lambda r: -r[2]): print(f"  {r[0]:16s} {r[1]:7s} 벽에서 {r[2]:+5.1f}cm{' · 손 조정 있음' if r[5] else ' · 손 조정 없음'}")
print("--- 다른 홀드 위에 얹힌 홀드")
for r in sorted(onh, key=lambda r: -r[2]): print(f"  {r[0]:16s} {r[1]:7s} {r[3]} 위 (벽에서 {r[2]:+.1f}cm){' · 손 조정 있음' if r[5] else ' · 손 조정 없음'}")
print("--- 벽 속으로 들어간 홀드 (가장 낮은 부분이 벽보다 2cm 넘게 안쪽)")
for r in sorted(sk, key=lambda r: r[2]): print(f"  {r[0]:16s} {r[1]:7s} 벽 속 {-r[2]:4.1f}cm, 겉면의 {r[4]:.0%} 가 벽 속{' · 손 조정 있음' if r[5] else ' · 손 조정 없음'}")
json.dump([dict(id=r[0], src=r[1], bottom=round(r[2], 2), on=r[3], sunk=round(r[4], 3), adjusted=r[5]) for r in rows], open(O_ + "contact_report.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
