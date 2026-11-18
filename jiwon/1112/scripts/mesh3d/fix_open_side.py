"""덩어리에서 잘라 낸 홀드의 '잘린 옆면'이 뚫려 있고 톱니처럼 깨져 보이는 것을 메운다 (11/12 사용자: 'K1 좌측 깨짐 다시 채워 줘').
그 후보 모양의 열린 가장자리 가운데 바닥보다 높이 떠 있는 구간(= 잘린 선)을 찾아, 톱니를 고르게 다듬고, 바깥으로 살짝 둥글게 내려가는 옆면을 바닥까지 이어 붙인다.
화면 자료(composite/)의 그 후보를 새 모양으로 바꿔 가리킨다 (자리·손 조정은 그대로). 전체 다시 만들기를 하면 사라지므로 그 뒤에 다시 돌릴 것.
사용: python fix_open_side.py H081 L"""
import sys, json, os, numpy as np
from scipy.spatial import cKDTree
from scipy.sparse import coo_matrix
B = "out/mesh3d/bkred_1102/"; O_ = B + "tripo/composite/"; hid, key = sys.argv[1], sys.argv[2]
CD = json.load(open(O_ + "cand.json", encoding="utf-8")); H = next(h for h in CD["holds"] if h["id"] == hid); c = H["cands"][key]
V = np.fromfile(O_ + "cand_v.bin", np.float32, c["nv"] * 3, offset=c["v0"] * 12).reshape(-1, 3).astype(float); F = np.fromfile(O_ + "cand_f.bin", np.uint32, c["nf"] * 3, offset=c["f0"] * 12).reshape(-1, 3).astype(int); F = F - (c["v0"] if F.min() >= c["v0"] else 0); C = np.fromfile(O_ + "cand_c.bin", np.uint8, c["nv"] * 3, offset=c["v0"] * 3).reshape(-1, 3)
e = np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]); u, inv, cnt = np.unique(np.sort(e, 1), axis=0, return_inverse=True, return_counts=True); be = e[cnt[np.ravel(inv)] == 1]; nxt = {}
for a, b in be: nxt.setdefault(int(a), []).append(int(b))
ue = np.unique(np.sort(e, 1), axis=0); ADJ = coo_matrix((np.ones(2 * len(ue)), (np.concatenate([ue[:, 0], ue[:, 1]]), np.concatenate([ue[:, 1], ue[:, 0]]))), shape=(len(V),) * 2).tocsr(); DEG = np.asarray(ADJ.sum(1)).ravel()
loops = []; seen = set()
for s in list(nxt):                                                # 열린 가장자리를 한 바퀴씩 (면이 도는 방향대로)
    if s in seen: continue
    lp = [s]; seen.add(s); cur = s
    while True:
        cand = [x for x in nxt.get(cur, []) if x not in seen]
        if not cand: break
        cur = cand[0]; lp.append(cur); seen.add(cur)
    if len(lp) >= 8: loops.append(lp)
hb = float(np.percentile(V[np.unique(be), 2], 10)); ctr = V[:, :2].mean(0); newV = [V]; newF = [F]; nv = len(V); tot = 0; print(f"{hid}({key}): 꼭짓점 {len(V)}, 열린 가장자리 {len(loops)}바퀴, 바닥 높이 {hb:.1f}cm")
for lp in loops:
    lp = np.array(lp); n = len(lp); cut = V[lp, 2] - hb > 0.8
    if cut.sum() < 5: continue
    band = np.unique(np.concatenate(cKDTree(V).query_ball_point(V[lp[cut]], 2.5))); isb = np.zeros(len(V), bool); isb[np.unique(be)] = True; inner = band[~isb[band]]; cutm = cut | np.roll(cut, 1) | np.roll(cut, -1)
    for _ in range(15):                                            # 잘린 선의 톱니·삐죽한 조각을 고르게: 가장자리는 선을 따라, 그 안쪽 2.5cm 띠는 이웃 평균으로 (잘린 구간만)
        P = V[lp].copy(); sm = sum(np.roll(P, s, 0) for s in (-2, -1, 0, 1, 2)) / 5; V[lp[cutm]] = sm[cutm]; V[inner] = 0.5 * V[inner] + 0.5 * (ADJ[inner] @ V) / DEG[inner][:, None]
    P = V[lp]; tg = np.roll(P[:, :2], -1, 0) - np.roll(P[:, :2], 1, 0); out = np.stack([tg[:, 1], -tg[:, 0]], 1); out /= np.linalg.norm(out, axis=1)[:, None] + 1e-9; out *= np.sign(((P[:, :2] - ctr) * out).sum(1))[:, None]       # 바깥 방향
    out = sum(np.roll(out, s, 0) for s in range(-3, 4)); out /= np.linalg.norm(out, axis=1)[:, None] + 1e-9; hv = np.clip(P[:, 2] - hb, 0, None); w = np.minimum(0.3 * hv, 2.0); rings = [lp]
    for t in (1 / 3, 2 / 3, 1.0):                                  # 바깥으로 살짝 나가며 바닥까지 둥글게 내려가는 옆면
        R = np.concatenate([P[:, :2] + out * (w * np.sin(t * np.pi / 2))[:, None], (hb + hv * np.cos(t * np.pi / 2))[:, None]], 1); newV.append(R); rings.append(nv + np.arange(n)); nv += n
    side = []; sout = []
    for r0, r1 in zip(rings[:-1], rings[1:]):
        for i in np.where(cut | np.roll(cut, -1))[0]: j = (i + 1) % n; side.append(np.array([[r0[i], r1[i], r0[j]], [r0[j], r1[i], r1[j]]])); sout.append(out[i]); tot += 2
    VV = np.concatenate(newV); sf = np.concatenate(side); nn = np.cross(VV[sf[:, 1]] - VV[sf[:, 0]], VV[sf[:, 2]] - VV[sf[:, 0]]); flip = (nn[:, :2] * np.repeat(np.array(sout), 2, 0)).sum() < 0; newF.append(sf[:, ::-1] if flip else sf)      # 새 옆면이 바깥을 보게
    print(f"  잘린 선: 가장자리 {n}점 중 {int(cut.sum())}점 (가장 높은 곳 바닥에서 {hv.max():.1f}cm) → 옆면을 바닥까지 메움")
V2 = np.concatenate(newV); F2 = np.concatenate(newF); C2 = np.concatenate([C, np.zeros((len(V2) - len(C), 3), np.uint8)])
nv0 = os.path.getsize(O_ + "cand_v.bin") // 12; nf0 = os.path.getsize(O_ + "cand_f.bin") // 12
with open(O_ + "cand_v.bin", "ab") as f_: f_.write(V2.astype(np.float32).tobytes())
with open(O_ + "cand_f.bin", "ab") as f_: f_.write(F2.astype(np.uint32).tobytes())
with open(O_ + "cand_c.bin", "ab") as f_: f_.write(C2.tobytes())
H["cands"][key] = dict(c, v0=nv0, nv=len(V2), f0=nf0, nf=len(F2)); json.dump(CD, open(O_ + "cand.json", "w", encoding="utf-8"), ensure_ascii=False); print(f"  새 모양: 꼭짓점 {len(V2)}, 면 {len(F2)} (옆면 {tot}개 추가) → 화면 자료에 반영")
