"""조각 칠하기 화면(paint.html)용 자료: 받은 3D 조각 하나의 꼭짓점·면·처음 부분 번호를 tripo/paint/p<조각>.bin·json 으로 내보낸다.
(11/12 사용자: 자동으로 자른 것이 계속 틀려서 '어떻게 자르면 되는지 내가 칠하게 해라' → 사용자가 직접 칠하고, tripo_candidates.py 의 paint_split 이 그대로 자름)
사용: python scripts/mesh3d/paint_export.py 121 [처음 부분 번호 npz(lab)]     조각 번호: 왼쪽 벽 0~99, 오른쪽 벽 100~"""
import sys, os, json, numpy as np
T_ = "out/mesh3d/bkred_1102/tripo/"; pc = int(sys.argv[1]); side = "right" if pc >= 100 else "left"
G = np.load(T_ + f"wall_{side}_parts.npz"); A = np.load(T_ + f"wall_{side}_T.npz"); GX = float(A["sc"]) * G["V"].astype(float) @ A["R"].T + A["t"]; GF = G["F"].astype(np.int64); GP = G["P"].astype(np.int64) + (100 if pc >= 100 else 0); NW = A["R"] @ np.array([0.0, 0, 1.0])
sel = GP[GF[:, 0]] == pc; gvi = np.unique(GF[sel]); m = -np.ones(len(GX), int); m[gvi] = np.arange(len(gvi)); gv = GX[gvi]; gf = m[GF[sel]]
lab = np.load(sys.argv[2])["lab"].astype(np.uint8) if len(sys.argv) > 2 else np.zeros(len(gv), np.uint8); assert len(lab) == len(gv) and lab.max() <= 8
e1 = np.cross([0, 1, 0], NW); e1 /= np.linalg.norm(e1); e2 = np.cross(NW, e1); os.makedirs(T_ + "paint", exist_ok=True)
with open(T_ + f"paint/p{pc}.bin", "wb") as f: f.write(gv.astype(np.float32).tobytes()); f.write(gf.astype(np.uint32).tobytes()); f.write(lab.tobytes())
json.dump({"piece": pc, "name": f"{'오른쪽' if pc >= 100 else '왼쪽'} 벽 조각 {pc % 100}", "nv": len(gv), "nf": len(gf), "view": NW.tolist(), "up": e2.tolist()}, open(T_ + f"paint/p{pc}.json", "w", encoding="utf-8"), ensure_ascii=False)
print(pc, "꼭짓점", len(gv), "면", len(gf), "처음 부분", np.bincount(lab).tolist())
