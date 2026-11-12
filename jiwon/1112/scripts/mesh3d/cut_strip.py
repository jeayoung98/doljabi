"""홀드에 붙어 나온 가는 띠(테이프)를 떼어 낸다 (11/12 사용자: 'R5 우측 상단에 튀어나온 작대기는 테이프인데 잡을 수 있을 것 같으니 이것도' — 잡을 수 있는 모양으로 남으면 안 됨).
홀드를 바닥면에서 본 윤곽에서, 폭이 좁고(반지름 --r cm 의 원이 못 들어감) 길쭉하게 삐져나온 부분을 찾아 그 면들을 지우고, 잘린 자리는 막는다.
화면 자료(composite/)의 그 후보를 새 모양으로 바꿔 가리킨다 (자리·손 조정은 그대로). 전체 다시 만들기를 하면 사라지므로 그 뒤에 다시 돌릴 것.
사용: python cut_strip.py H018 L [--r 3.0]"""
import sys, json, os, numpy as np, cv2
from scipy import ndimage
B = "out/mesh3d/bkred_1102/"; O_ = B + "tripo/composite/"; hid, key = sys.argv[1], sys.argv[2]; RR = float(sys.argv[sys.argv.index("--r") + 1]) if "--r" in sys.argv else 3.0; CS = 0.2; PICK = int(sys.argv[sys.argv.index("--pick") + 1]) if "--pick" in sys.argv else 0
CD = json.load(open(O_ + "cand.json", encoding="utf-8")); H = next(h for h in CD["holds"] if h["id"] == hid); c = H["cands"][key]
V = np.fromfile(O_ + "cand_v.bin", np.float32, c["nv"] * 3, offset=c["v0"] * 12).reshape(-1, 3).astype(float); F = np.fromfile(O_ + "cand_f.bin", np.uint32, c["nf"] * 3, offset=c["f0"] * 12).reshape(-1, 3).astype(int); F = F - (c["v0"] if F.min() >= c["v0"] else 0); C = np.fromfile(O_ + "cand_c.bin", np.uint8, c["nv"] * 3, offset=c["v0"] * 3).reshape(-1, 3)
lo = V[:, :2].min(0) - 2; W_, H_ = [int(v) for v in np.ceil((V[:, :2].max(0) + 2 - lo) / CS)]; foot = np.zeros((H_, W_), np.uint8); q = ((V[:, :2] - lo) / CS).astype(np.int32); cv2.fillPoly(foot, [t for t in q[F]], 1)
kr = int(round(RR / CS)); disk = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * kr + 1, 2 * kr + 1)); body = cv2.morphologyEx(foot, cv2.MORPH_OPEN, disk); thin = (foot > 0) & (cv2.dilate(body, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))) == 0); lab, n = ndimage.label(thin); best = None
for i in range(1, n + 1):                                          # 좁은 부분들 가운데 길쭉한 것 = 띠
    ys, xs = np.nonzero(lab == i); area = len(xs) * CS * CS
    if area < 8: continue
    sv = np.linalg.svd(np.stack([xs - xs.mean(), ys - ys.mean()], 1), full_matrices=False)[1]; el = sv[0] / max(sv[1], 1e-6); ln = 4 * sv[0] / np.sqrt(len(xs)) * CS; print(f"  좁은 부분 {i}: 넓이 {area:.0f}cm², 길이 약 {ln:.0f}cm, 길쭉함 {el:.1f}")
    if (i == PICK if PICK else el >= 2.0) and (best is None or area > best[1]): best = (i, area)      # 가장 넓은 길쭉한 부분 (--pick 번호로 직접 고를 수도 있음)
assert best, "길쭉한 띠를 못 찾음"; strip = lab == best[0]; vs = strip[q[:, 1].clip(0, H_ - 1), q[:, 0].clip(0, W_ - 1)]; drop = vs[F].all(1); F1 = F[~drop]; print(f"{hid}({key}): 띠 넓이 {best[1]:.0f}cm² → 면 {int(drop.sum())}개 지움")
def bset(F_): e = np.concatenate([F_[:, [0, 1]], F_[:, [1, 2]], F_[:, [2, 0]]]); u, inv, cnt = np.unique(np.sort(e, 1), axis=0, return_inverse=True, return_counts=True); return e[cnt[np.ravel(inv)] == 1]
old = {tuple(sorted(x)) for x in bset(F).tolist()}; be = np.array([x for x in bset(F1).tolist() if tuple(sorted(x)) not in old]); nxt = {int(a): int(b) for a, b in be}; seen = set(); newV = [V]; newF = [F1]; nv = len(V); caps = 0
for s in list(nxt):                                                # 잘린 자리(새로 생긴 열린 가장자리)를 가운데 점으로 모아 막음
    if s in seen: continue
    lp = [s]; seen.add(s); cur = nxt.get(s)
    while cur is not None and cur not in seen: lp.append(cur); seen.add(cur); cur = nxt.get(cur)
    if len(lp) < 3: continue
    lp = np.array(lp); newV.append(V[lp].mean(0)[None]); newF.append(np.stack([np.roll(lp, -1), lp, np.full(len(lp), nv)], 1)); nv += 1; caps += 1
V2 = np.concatenate(newV); F2 = np.concatenate(newF); used = np.zeros(len(V2), bool); used[F2.ravel()] = True; mp = -np.ones(len(V2), int); mp[used] = np.arange(used.sum()); C2 = np.concatenate([C, np.zeros((len(V2) - len(C), 3), np.uint8)])[used]; V2 = V2[used]; F2 = mp[F2]
nv0 = os.path.getsize(O_ + "cand_v.bin") // 12; nf0 = os.path.getsize(O_ + "cand_f.bin") // 12
with open(O_ + "cand_v.bin", "ab") as f_: f_.write(V2.astype(np.float32).tobytes())
with open(O_ + "cand_f.bin", "ab") as f_: f_.write(F2.astype(np.uint32).tobytes())
with open(O_ + "cand_c.bin", "ab") as f_: f_.write(C2.tobytes())
H["cands"][key] = dict(c, v0=nv0, nv=len(V2), f0=nf0, nf=len(F2)); json.dump(CD, open(O_ + "cand.json", "w", encoding="utf-8"), ensure_ascii=False); print(f"  잘린 자리 {caps}곳 막음. 새 모양: 꼭짓점 {len(V2)}, 면 {len(F2)} → 화면 자료에 반영")
