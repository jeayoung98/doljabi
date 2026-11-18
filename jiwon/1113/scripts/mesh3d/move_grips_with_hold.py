"""홀드를 옮기거나 돌리거나 크기를 바꾼 뒤, 그 전에 그어 둔 입구를 홀드와 같이 옮긴다 (tripo/paint/paint_990004.json 을 고침, 먼저 백업).
  되는 조건: 예전 자리(백업한 pairs.json)와 지금 자리가 '같은 모양(같은 후보, 같은 꼭짓점)'일 때. 꼭짓점끼리 1:1 로 짝이 맞으므로 이동·회전·크기 변환을 정확히 구할 수 있다.
  입구의 a, b (점)에는 변환 전체를, dir (당기는 방향)에는 선형 부분을, n (겉면 법선)에는 그 역전치를 적용한다. 깊이·뒤집기는 그대로.
사용: python scripts/mesh3d/move_grips_with_hold.py <예전 pairs 백업.json> <자리 번호=hold_id> [...]
  예: python scripts/mesh3d/move_grips_with_hold.py out/mesh3d/bkred_1102/tripo/pairs_backup_1112_8586.json 41=H041 51=H051"""
import json, os, shutil, sys, time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from wall_state import effective, Wall
T = "out/mesh3d/bkred_1102/tripo/"; SAVE = T + "paint/paint_990004.json"; OLD = json.load(open(sys.argv[1], encoding="utf-8")); P = effective(); Wl = Wall(); S = json.load(open(SAVE, encoding="utf-8")); n = 0
for arg in sys.argv[2:]:
    ks, hid = arg.split("="); k = int(ks); key = P["picks"][ks]; assert OLD["picks"].get(ks) == key, (hid, "예전과 지금 고른 모양이 다름", OLD["picks"].get(ks), key)
    A, _ = Wl.placed(k, key, OLD["xforms"].get(ks)); Bn, _ = Wl.placed(k, key, P["xforms"].get(ks)); assert len(A) == len(Bn)
    ca, cb = A.mean(0), Bn.mean(0); M = np.linalg.lstsq(A - ca, Bn - cb, rcond=None)[0].T      # B = M·(A - ca) + cb. 손 조정이 이동·회전·축마다 다른 크기라 일반 선형 변환으로 정확히 맞음
    res = float(np.abs((A - ca) @ M.T + cb - Bn).max()); sv = np.linalg.svd(M)[1]; Mn = np.linalg.inv(M).T      # 법선은 역전치로
    print("%s: 이동 %.1fcm, 크기 %.2f~%.2f배 (맞춘 뒤 남은 차 최대 %.3fcm)" % (hid, np.linalg.norm(cb - ca), sv.min(), sv.max(), res)); assert res < 0.05, "선형 변환으로 안 맞음"
    for g in S["grips"]:
        if g["hold_id"] != hid: continue
        for e in ("a", "b"): g[e] = np.round((np.array(g[e], float) - ca) @ M.T + cb, 2).tolist()
        for e, X in (("n", Mn), ("dir", M)): v = np.array(g[e], float) @ X.T; g[e] = np.round(v / (np.linalg.norm(v) + 1e-12), 4).tolist()
        n += 1
if n:
    bk = SAVE.replace(".json", ".backup_" + time.strftime("%m%d_%H%M%S") + "_옮기기전.json"); shutil.copy(SAVE, bk); S["saved_at"] = time.strftime("%Y-%m-%dT%H:%M:%S"); tmp = SAVE + ".tmp"; json.dump(S, open(tmp, "w", encoding="utf-8"), ensure_ascii=False); os.replace(tmp, SAVE)
    print("입구 %d개를 옮겨 저장 (백업 %s)" % (n, os.path.basename(bk)))
