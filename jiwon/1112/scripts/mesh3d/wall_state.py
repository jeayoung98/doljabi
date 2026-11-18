"""4번 벽(내가 만드는 벽)의 '지금 상태'를 읽는 공용 함수.
 - effective(): tripo/pairs.json 에, 화면(compare3d.html)이 아직 적용하지 않은 tripo/xf_patches.json 항목을 화면과 같은 순서·같은 식으로 더한 상태.
   (사용자 화면이 열려 있는 동안은 pairs.json 이 예전 메모리 상태로 덮어써질 수 있어서, 계산은 항상 이 '적용될 상태' 기준으로 해야 함)
 - Wall: 후보 모양을 벽 좌표로 놓기(placed), 깨끗한 벽 높이(wz), 벽 위로 보이는 부분만 고르기(visible)
   (11/12 사용자: '크기와 위치 맞출 때 벽 위에 보이는 정도로만 체크해. 높이가 높아서 벽 뒤로 밀어 넣어 높이를 맞춘 홀드들이 있어')"""
import json, numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation
T = "out/mesh3d/bkred_1102/tripo/"; O_ = T + "composite/"
def effective():
    P = json.load(open(T + "pairs.json", encoding="utf-8")); H = {h["k"]: h for h in json.load(open(O_ + "cand.json", encoding="utf-8"))["holds"]}; XF = P["xforms"]; ident = lambda: dict(p=[0, 0, 0], q=[0, 0, 0, 1], s=[1, 1, 1]); pend = []
    for pt in json.load(open(T + "xf_patches.json", encoding="utf-8")):
        if "xfp:" + pt["id"] in P.get("migrated", []): continue
        pend.append(pt["id"])
        for k, x in pt.get("xf", {}).items():
            if int(k) in H: XF[k] = x
        for k, s in pt.get("picks", {}).items():
            if int(k) in H and s in H[int(k)]["cands"]: P["picks"][k] = s
        for k in pt.get("out", []): P["picks"].pop(str(k), None); XF.pop(str(k), None)      # 벽에서 뺀 자리
        for k, d in pt.get("dp", {}).items():
            if int(k) in H: x = XF.get(k) or ident(); p0 = x.get("p", [0, 0, 0]); XF[k] = dict(p=[p0[i] + d[i] for i in range(3)], q=x.get("q", [0, 0, 0, 1]), s=x.get("s", [1, 1, 1]))
        for k, m in pt.get("sim", {}).items():
            if int(k) in H: x = XF.get(k) or ident(); p0 = x.get("p", [0, 0, 0]); o = H[int(k)]["o"]; XF[k] = dict(p=[p0[i] + (1 - m["s"]) * (m["c"][i] - o[i] - p0[i]) + m["t"][i] for i in range(3)], q=x.get("q", [0, 0, 0, 1]), s=[v * m["s"] for v in x.get("s", [1, 1, 1])])
    P["pending"] = pend; return P
class Wall:
    def __init__(self):
        self.CD = json.load(open(O_ + "cand.json", encoding="utf-8")); self.H = {h["k"]: h for h in self.CD["holds"]}; self.CV = np.fromfile(O_ + "cand_v.bin", np.float32).reshape(-1, 3); self.CF = np.fromfile(O_ + "cand_f.bin", np.uint32).reshape(-1, 3); self.W = np.load(O_ + "wall_clean.npz")["V"].astype(float); self.kt = cKDTree(self.W[:, :2])
    def placed(self, k, key, xf=None):                             # 그 후보를 벽 좌표로 (손 조정 포함) → 꼭짓점, 면
        h = self.H[k]; r = h["cands"][key]; abh = self.CV[r["v0"]:r["v0"] + r["nv"]].astype(float); o, e1, e2, n = (np.array(h[x]) for x in ("o", "e1", "e2", "n")); f = self.CF[r["f0"]:r["f0"] + r["nf"]].astype(int); f = f - (f.min() if f.min() >= r["v0"] else 0); L = abh[:, :1] * e1 + abh[:, 1:2] * e2 + abh[:, 2:] * n
        if xf: L = Rotation.from_quat(xf.get("q", [0, 0, 0, 1])).apply(L * np.array(xf.get("s", [1, 1, 1]))) + np.array(xf.get("p", [0, 0, 0]))
        return o + L, f
    def wz(self, xy): return self.W[self.kt.query(np.atleast_2d(xy))[1], 2]      # 그 자리 깨끗한 벽의 높이(z)
    def visible(self, X, f, margin=0.3):                           # 벽 위로 보이는 면만 (세 꼭짓점이 모두 벽보다 margin cm 넘게 위)
        v = X[:, 2] - self.wz(X[:, :2]) > margin; fv = f[v[f].all(1)]; return (fv if len(fv) >= 20 else f), v
