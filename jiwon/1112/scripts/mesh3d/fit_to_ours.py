"""4번 벽의 홀드를 1번(우리 3D)의 크기·자리(홀드 사이 간격)에 맞춘다. 우리 번호가 있는 홀드만 (번호 없는 받은 조각은 기준이 없음).
# 11/12 저녁: 1번(O)도 벽 위 보이는 부분만, 옮김 찾는 범위 ±40cm (H058 36cm 어긋남이 범위 밖이었음)
(11/12 사용자: '크기와 홀드 간의 간격도 1번과 비슷하게 맞춰 줘', '벽 위에 보이는 정도로만 체크해. 높이가 높아서 벽 뒤로 밀어 넣어 높이를 맞춘 홀드들이 있어')
 - 비교는 벽 위로 보이는 부분의 윤곽만: 벽 정면에서 본 그 윤곽이 우리 윤곽과 가장 잘 겹치는 (배율 하나 + 이동)을 구함.
 - 크기는 '보이는 윗부분 높이'가 그대로이도록 꼭대기 높이의 한 점을 중심으로 바꿈 → 사용자가 벽 뒤로 밀어 넣어 맞춘 높이는 안 바뀜. 옮길 때는 옮긴 자리의 벽 깊이만큼만 깊이를 따라감.
 - 모양이 우리 것과 많이 달라 배율을 믿을 수 없으면(겹침 0.70 미만, 넓이 비와 0.12 넘게 다름) 크기는 안 바꾸고 이동만.
 - 새로 만든 모양(M)은 우리 윤곽으로 만든 것이라 건너뜀. 그 홀드에서 떼어 낸 이름 없는 부분은 같은 변환으로 같이 움직임.
숫자만 보기: python fit_to_ours.py      적용할 값 쓰기: python fit_to_ours.py --apply <이름>   (tripo/xf_patches.json 에 sim 으로 추가 → 화면이 한 번 적용)"""
import sys, json, numpy as np, cv2
from wall_state import effective, Wall, T
if "--apply" in sys.argv:                                         # 같은 이름으로 다시 계산할 때는 먼저 그 항목을 빼고 시작 (안 그러면 예전 값이 적용된 상태를 기준으로 '남은 차이'만 구해서 덮어씀 — 11/12 에 그렇게 꼬였음)
    _f = T + "xf_patches.json"; _c = json.load(open(_f, encoding="utf-8")); _i = sys.argv[sys.argv.index("--apply") + 1]
    if any(x["id"] == _i for x in _c): json.dump([x for x in _c if x["id"] != _i], open(_f, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
SKIP_K = {32}      # 11/12 저녁: K2 볼륨은 점 구름에 맞춘 직후라 건드리지 않음
P = effective(); Wl = Wall(); H = Wl.H; SC = 2.0; sim = {}; rows = []
for ks, key in sorted(P["picks"].items(), key=lambda kv: int(kv[0])):
    k = int(ks)
    if k not in H or key not in H[k]["cands"] or "O" not in H[k]["cands"]: continue
    X, f = Wl.placed(k, key, P["xforms"].get(ks)); fv, vis = Wl.visible(X, f); Y, fy = Wl.placed(k, "O"); fy = Wl.visible(Y, fy)[0]; lo = np.minimum(X.min(0), Y.min(0))[:2] - 50; hi = np.maximum(X.max(0), Y.max(0))[:2] + 50; W_, H_ = [int(v) for v in np.ceil((hi - lo) * SC)]
    def mask(Z, ff): m = np.zeros((H_, W_), np.uint8); q = ((Z[:, :2] - lo) * SC).astype(np.int32); cv2.fillPoly(m, [t for t in q[ff]], 1); return m
    mx, my = mask(X, fv), mask(Y, fy); ys, xs = np.nonzero(mx); cx = np.array([xs.mean(), ys.mean()]); cw = cx / SC + lo
    def iou(s, tx, ty): m = cv2.warpAffine(mx, np.array([[s, 0, cx[0] * (1 - s) + tx * SC], [0, s, cx[1] * (1 - s) + ty * SC]]), (W_, H_), flags=cv2.INTER_NEAREST); return (m & my).sum() / max(1, (m | my).sum())
    def search(ss):
        best = (iou(1, 0, 0), 1.0, 0.0, 0.0)
        for s in ss:
            for tx in np.arange(-40, 40.1, 4):
                for ty in np.arange(-40, 40.1, 4):
                    v = iou(s, tx, ty)
                    if v > best[0]: best = (v, s, tx, ty)
        _, s0, tx0, ty0 = best
        for s in ([s0] if len(ss) == 1 else np.arange(s0 - 0.04, s0 + 0.041, 0.01)):
            for tx in np.arange(tx0 - 4, tx0 + 4.1, 0.5):
                for ty in np.arange(ty0 - 4, ty0 + 4.1, 0.5):
                    v = iou(s, tx, ty)
                    if v > best[0]: best = (v, s, tx, ty)
        return best
    v0 = iou(1, 0, 0); vs, s, tx, ty = search(np.arange(0.6, 1.45, 0.05)); vt, _, tx1, ty1 = search([1.0]); ar = float(np.sqrt(my.sum() / max(1, mx.sum()))); buried = float(1 - vis.mean())
    trust = key != "M" and vs >= 0.70 and 0.75 <= s <= 1.3 and abs(s - ar) <= 0.12; s_use = float(s) if trust and abs(s - 1) > 0.03 else 1.0; t_use = (float(tx), float(ty)) if s_use != 1.0 else (float(tx1), float(ty1)); skipM = (key == "M" and float(np.hypot(tx1, ty1)) < 5.0) or k in SKIP_K      # M(점 구름 모양)은 5cm 넘게 어긋난 것만 옮김(크기는 안 바꿈), SKIP_K = 막 점 구름에 맞춘 볼륨 등
    row = dict(k=k, id=H[k]["id"], name=H[k].get("src") or "", src=key, off=float(np.hypot(tx1, ty1)), size=round(1 / float(s), 2), trust=bool(trust), buried=round(buried, 2), iou0=round(float(v0), 2), iou1=round(float(vs if s_use != 1.0 else vt), 2), s=s_use, t=t_use, act="그대로"); rows.append(row)
    if skipM or (s_use == 1.0 and np.hypot(*t_use) < 2.0): continue
    ztop = float(np.percentile(X[vis, 2] if vis.sum() >= 20 else X[:, 2], 97)); dz = float(Wl.wz(cw + np.array(t_use))[0] - Wl.wz(cw)[0]); sim[ks] = dict(s=round(s_use, 3), c=[round(float(cw[0]), 2), round(float(cw[1]), 2), round(ztop, 2)], t=[round(t_use[0], 1), round(t_use[1], 1), round(dz, 1)])
    row["act"] = (f"{s_use:.2f}배 " if s_use != 1.0 else "") + f"이동 ({t_use[0]:+.1f}, {t_use[1]:+.1f})" + ("" if trust or abs(s - 1) <= 0.03 else "  ※ 모양이 달라 크기는 안 바꿈")
    for m in Wl.CD["migrate"]:
        if m["prim"] == k:
            for pk in m["parts"]:
                if pk >= 5000 and str(pk) in P["picks"]: sim[str(pk)] = sim[ks]
d = np.array([r["off"] for r in rows]); sz = np.array([r["size"] for r in rows if r["trust"]]); print(f"아직 화면에 안 들어간 맞춤: {P['pending'] or '없음'}"); print(f"비교한 홀드 {len(rows)}개 (벽 위로 보이는 부분만) | 자리: 5cm 안 {int((d <= 5).sum())}, 5~10cm {int(((d > 5) & (d <= 10)).sum())}, 10cm 넘음 {int((d > 10).sum())} | 크기(믿을 만한 {len(sz)}개): 0.95~1.05배 {int(((sz >= 0.95) & (sz <= 1.05)).sum())}, 그 밖 {int(((sz < 0.95) | (sz > 1.05)).sum())}")
print("  홀드        넣은것 어긋남cm 크기(배) 믿음 묻힌비율 겹침      할 일")
for r in sorted(rows, key=lambda r: -(abs(r["s"] - 1) * 30 + np.hypot(*r["t"]))): print(f"  {r['id']:6s} {r['name']:3s} {r['src']}   {r['off']:5.1f}    {r['size']:.2f}   {'O' if r['trust'] else '-'}   {r['buried']:.2f}   {r['iou0']:.2f}→{r['iou1']:.2f}   {r['act']}")
if "--apply" in sys.argv:
    i = sys.argv[sys.argv.index("--apply") + 1]; f = T + "xf_patches.json"; cur = json.load(open(f, encoding="utf-8")); cur = [x for x in cur if x["id"] != i] + [dict(id=i, note="크기와 홀드 사이 간격을 1번(우리 3D)에 맞춤 — 벽 위로 보이는 부분 기준, 보이는 높이는 그대로 (지금 손 조정에 더함)", sim=sim)]; json.dump(cur, open(f, "w", encoding="utf-8"), ensure_ascii=False, indent=1); print(f"→ {len(sim)}개에 적용할 값을 xf_patches.json 에 '{i}' 로 넣음")
