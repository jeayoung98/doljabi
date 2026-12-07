"""13단계: 창마다 홀드 특징 만들기 (11/10) — 동작 모델(MLP F)에 뼈대와 같이 넣음

- 창 순서는 out/train10/front_trainval.npz 와 같음 (정면 학습검증 창 66,666개)
- 홀드 맵: out/hold_maps/maps.pkl (build_hold_maps.py). 후보 = 홀드(다운홀드 뺀 것) + 볼륨
- 좌표: 창과 같은 기준 (입력 끝 장 골반 원점, 입력 30장 몸통 길이 가운데 값 = 1)
- 지금 타는 문제 색 (미래를 안 봄): 그 조각 시작부터 입력 끝(e)까지, 멈춘 손·발이 닿아 있던 홀드들의 Lab 색을
  닿은 장 수로 가중한 가운데 값. 닿은 홀드가 아직 없으면 입력 끝 장의 두 손에서 가장 가까운 홀드 색
  - 멈춤: 그 점이 앞 9장 동안 그 평균에서 몸통 0.1배 안 (손 떼는 순간 기준과 같음)
  - 닿음: 멈춘 점에서 가장 가까운 홀드 가운데가 몸통 0.25배 안. 손 = 손목 + 손 3점 평균, 발 = 발끝
- 손발 4점(왼손목 5, 오른손목 6, 왼발목 11, 오른발목 12, 채점하는 점)마다 후보:
  - 같은 색 가까운 것 10개: 문제 색과 색 차이(ΔE, Lab 거리) 20 안인 홀드 중 가까운 순 (볼륨은 색과 상관없이 넣음)
  - 아무거나 가까운 것 4개 (색이 틀렸을 때 대비)
  - 몸통 3배 안만. 모자라면 0으로 채우고 valid = 0
- 후보마다 8개: dx, dy (손발 → 홀드, 몸통 단위), 거리, 크기(√넓이 ÷ 몸통), 볼륨인가, ΔE ÷ 50, 문제 색을 알았나, valid
  볼륨 위치는 외곽선에서 가장 가까운 점
- 좌우 뒤집기 학습 때는 dx 부호를 바꾸고 손발 순서를 [1,0,3,2]로 바꿈 (train_hold.py)

결과: out/hold_maps/hold_feat.npz  feat (N,4,14,8), has_map (N,), src (N,), ref_ok (N,)
      out/hold_maps/hold_feat_log.csv  영상마다 맵 출처, 멈춘 손이 홀드에 닿은 비율 (맵·좌표가 맞는지 확인용)
실행: .venv\\Scripts\\python.exe scripts\\continuous2d\\hold_features.py
"""
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from window_data import N_IN, torso_len  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "out" / "hold_maps"
LIMBS = [5, 6, 11, 12]
HAND = {0: [5, 17, 18, 19], 1: [6, 20, 21, 22]}
TOE = {2: [15], 3: [16]}
K_SAME, K_ANY, F = 10, 4, 8
STILL, TOUCH, DE_MAX, REACH = 0.1, 0.25, 20.0, 3.0


def dense(poly, step=8.0):
    out = []
    for a, b in zip(poly, np.roll(poly, -1, 0)):
        n = max(int(np.linalg.norm(b - a) // step), 1)
        out.append(a + (b - a) * np.arange(n)[:, None] / n)
    return np.concatenate(out).astype(np.float32)


def touch_points(kp):
    """(T,25,2) → (T,4,2): 손 = 손목+손 3점 평균, 발 = 발끝"""
    return np.stack([kp[:, HAND[0]].mean(1), kp[:, HAND[1]].mean(1), kp[:, TOE[2][0]], kp[:, TOE[3][0]]], 1)


def wmedian(x, w):
    o = np.argsort(x)
    c = np.cumsum(w[o])
    return x[o][np.searchsorted(c, c[-1] / 2)]


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    maps = pickle.load(open(OUT / "maps.pkl", "rb"))  # build_hold_maps.py가 이 컴퓨터에서 만든 파일만 읽음 (외부 파일 아님)
    d = np.load(ROOT / "out" / "train10" / "front_trainval.npz")
    F_ = np.load(ROOT / "out" / "windows" / "frames.npz")
    kp_all = F_["kp"]
    runs = pd.read_csv(ROOT / "out" / "windows" / "runs.csv")
    n = len(d["e"])
    vids = [Path(str(v)).stem for v in d["vids"]]
    stem_of = np.array([vids[i] for i in d["vid"]])
    feat = np.zeros((n, 4, K_SAME + K_ANY, F), np.float32)
    has_map = np.zeros(n, bool)
    ref_ok = np.zeros(n, bool)
    src = np.array([""] * n, dtype=object)
    log = []
    for run in np.unique(d["run"]):
        rows = np.flatnonzero(d["run"] == run)
        stem = stem_of[rows[0]]
        if stem not in maps:
            src[rows] = "없음"
            continue
        m = maps[stem]
        hold = np.flatnonzero(m["kind"] == 0)
        vol = np.flatnonzero(m["kind"] == 1)
        hc, hlab = m["center"][hold], m["lab"][hold]
        vpts = [dense(m["poly"][i]) for i in vol]
        vcut = np.cumsum([len(p) for p in vpts])[:-1] if vpts else []
        vall = np.concatenate(vpts) if vpts else np.zeros((0, 2), np.float32)
        r = runs.loc[runs.run == run].iloc[0]
        s0, L = int(r.start), int(r.length)
        kp = kp_all[s0:s0 + L].astype(np.float32)
        tor = float(np.nanmedian(torso_len(kp)))
        tp = touch_points(kp)                                   # (L,4,2)
        still = np.zeros((L, 4), bool)
        if L >= 9:
            win = np.lib.stride_tricks.sliding_window_view(tp, 9, axis=0)   # (L-8,4,2,9): t-8..t
            dev = np.linalg.norm(win - win.mean(-1, keepdims=True), axis=2).max(-1)
            still[8:] = dev < STILL * tor
        cnt = np.zeros((L, len(hold)), np.float32)
        if len(hold):
            dist = np.linalg.norm(tp[:, :, None] - hc[None, None], axis=-1)   # (L,4,H)
            near = np.nanargmin(np.where(np.isnan(dist), np.inf, dist), -1)
            ok = still & (np.take_along_axis(dist, near[..., None], -1)[..., 0] < TOUCH * tor)
            for limb in range(4):
                tt = np.flatnonzero(ok[:, limb])
                np.add.at(cnt, (tt, near[tt, limb]), 1)
        cum = np.cumsum(cnt, 0)
        n_still_hand = still[:, :2].sum()
        n_touch_hand = (ok[:, :2].sum() if len(hold) else 0)
        for i in rows:
            e = int(d["e"][i]) - s0
            x = kp[e - N_IN:e + 1]
            origin = kp[e, [7, 8]].mean(0)
            torso = float(np.median(torso_len(x[1:])))
            limb = kp[e, LIMBS]
            w = cum[e] if len(hold) else np.zeros(0)
            ref = None
            if len(hold) and w.sum() > 0:
                ref = np.array([wmedian(hlab[:, c], w) for c in range(3)])
            elif len(hold):
                hp = touch_points(kp[e:e + 1])[0, :2]
                dd = np.linalg.norm(hp[:, None] - hc[None], axis=-1)
                j = dd.argmin(1)
                if (dd[[0, 1], j] < 0.4 * torso).any():
                    ref = np.median(hlab[j[dd[[0, 1], j] < 0.4 * torso]], 0)
            ref_ok[i] = ref is not None
            de_h = np.linalg.norm(hlab - ref, axis=1) if ref is not None else np.zeros(len(hold))
            for li in range(4):
                p = limb[li]
                xy = [hc]
                dist = [np.linalg.norm(hc - p, axis=1)]
                if len(vol):
                    dv = np.linalg.norm(vall - p, axis=1)
                    jj = [seg[dv[seg].argmin()] for seg in np.split(np.arange(len(vall)), vcut)]
                    xy.append(vall[jj])
                    dist.append(dv[jj])
                xy = np.concatenate(xy)
                dist = np.concatenate(dist) / torso
                size = np.concatenate([m["size"][hold], m["size"][vol]]) / torso
                isv = np.r_[np.zeros(len(hold)), np.ones(len(vol))]
                de = np.r_[de_h, np.zeros(len(vol))]
                same = np.r_[(de_h < DE_MAX) if ref is not None else np.zeros(len(hold), bool), np.ones(len(vol), bool)]
                reach = dist < REACH
                order = np.argsort(dist)
                p_same = [j for j in order if reach[j] and same[j]][:K_SAME] if ref is not None else []
                p_any = [j for j in order if reach[j]][:K_ANY]
                for k, j in list(enumerate(p_same)) + [(K_SAME + q, j) for q, j in enumerate(p_any)]:
                    dx, dy = (xy[j] - p) / torso
                    feat[i, li, k] = [dx, dy, dist[j], size[j], isv[j], de[j] / 50, float(ref is not None), 1.0]
            has_map[i] = True
            src[i] = m["src"][:2]
        log.append(dict(영상=stem, run=run, 출처=m["src"], 창=len(rows), 홀드=len(hold), 볼륨=len(vol),
                        멈춘손=int(n_still_hand), 멈춘손_닿음비율=round(n_touch_hand / max(n_still_hand, 1), 3)))
        print(f"{stem} run {run}: 창 {len(rows)}, 멈춘 손 닿음 {log[-1]['멈춘손_닿음비율']}", flush=True)
    np.savez_compressed(OUT / "hold_feat.npz", feat=feat, has_map=has_map, ref_ok=ref_ok, src=src.astype(str))
    L = pd.DataFrame(log)
    L.to_csv(OUT / "hold_feat_log.csv", index=False, encoding="utf-8-sig")
    g = L.groupby(L.출처.str[:2]).apply(lambda x: pd.Series(dict(조각=len(x), 창=x.창.sum(),
                                                                닿음비율=np.average(x.멈춘손_닿음비율, weights=x.멈춘손.clip(1)))))
    print(g)
    print("맵 있는 창", has_map.sum(), "/", n, "| 문제 색을 안 창", ref_ok.sum())


if __name__ == "__main__":
    main()
