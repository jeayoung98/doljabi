"""13단계 점검: 홀드가 '벽을 외워서' 나빠졌나 (11/11)

12차시(full, 129개 영상) 예측을 그대로 씀 (새 학습 없음).
검증 영상마다 '그 조각 학습에 같은 벽 영상이 있었나'로 나눠서, 홀드를 넣은 손해(홀드 − 뼈대만)를 비교한다.
- 벽을 외운 거라면: 처음 보는 벽에서 손해가 크고, 학습에서 본 벽에서는 손해가 작거나 이득
- 비슷하면: 벽 외우기가 아니라 다른 원인 (홀드 특징 잡음, 맵 생김새 차이 등)
- 같은 벽 = out/wall_groups/벽_묶음.csv '같은벽' (느슨, 벽 사진 SIFT), '같은시점' (엄격, 거의 같은 화면)
- 학습에 같은 벽 영상이 몇 개 있었나(0 / 1~3 / 4개 이상)로도 나눔: 외우기라면 많을수록 손해가 줄어야 함
- 오차 = 시드 3개 평균. 차이 범위 = 영상 단위로 다시 뽑기(2000번) 95% 범위. 운 = 뼈대만 시드끼리 차이(s1 − s0)

결과: out/train13/seen_wall.txt
실행: .venv\\Scripts\\python.exe scripts\\continuous2d\\hold_seen_wall.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
T10, T13 = ROOT / "out" / "train10", ROOT / "out" / "train13"
SEEDS = [0, 1, 2]
RNG = np.random.default_rng(0)


def window_errors(p, tgt, mask, ev_k, ev_j, ev_part):
    """창마다 오차. 몸 0.5초·1초 (N,), 손·발 떼는 순간은 사건마다 (n,)"""
    out = {}
    for h, lab in [(2, "0.5초"), (3, "1초")]:
        e = np.linalg.norm(p[:, h, :17] - tgt[:, h, :17], axis=-1).mean(1)
        out[f"몸 {lab}"] = np.where(mask[:, h], e, np.nan)
        for part, nm in [("손", "손목"), ("발", "발목")]:
            s = ev_part == part
            k, j = ev_k[s], ev_j[s]
            e = np.linalg.norm(p[k, h, j] - tgt[k, h, j], axis=-1)
            out[f"{part} 떼는 순간 {nm} {lab}"] = np.where(mask[k, h], e, np.nan)
    return out


def boot(diff, vid):
    """영상 단위로 다시 뽑아 평균 차이 95% 범위"""
    ok = ~np.isnan(diff)
    diff, vid = diff[ok], vid[ok]
    u, inv = np.unique(vid, return_inverse=True)
    s, n = np.bincount(inv, diff, len(u)), np.bincount(inv, None, len(u))
    r = RNG.integers(0, len(u), (2000, len(u)))
    m = s[r].sum(1) / n[r].sum(1)
    return np.percentile(m, [2.5, 97.5]), len(u), int(ok.sum())


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    d = np.load(T10 / "front_trainval.npz")
    P, idx = {}, None
    for arm in ("bone", "hold"):
        for s in SEEDS:
            z = np.load(T13 / f"full_{arm}_s{s}" / "oof_pred.npz")
            idx = z["idx"] if idx is None else idx
            assert (z["idx"] == idx).all()
            P[(arm, s)] = z["pred"]
    tgt, mask, fold = d["target"][idx], d["mask"][idx], d["fold"][idx]
    P[("copy", 0)] = np.repeat(d["pos31"][idx][:, -1][:, None], 4, 1)
    stems = np.array([Path(str(v)).stem for v in d["vids"]])
    stem = stems[d["vid"][idx]]

    wg = pd.read_csv(ROOT / "out" / "wall_groups" / "벽_묶음.csv", encoding="utf-8-sig").set_index("영상")
    miss = sorted(set(stem) - set(wg.index))
    assert not miss, miss
    vids = np.unique(stem)
    vfold = {v: int(fold[stem == v][0]) for v in vids}
    # 검증 영상마다: 그 조각 학습(다른 조각 4개)에 같은 벽·같은 시점 영상이 몇 개 있었나
    info = {}
    for v in vids:
        tr = [u for u in vids if vfold[u] != vfold[v]]
        nw = sum(wg.at[u, "같은벽"] == wg.at[v, "같은벽"] for u in tr)
        nv = sum(wg.at[u, "같은시점"] == wg.at[v, "같은시점"] for u in tr)
        info[v] = (nw, nv)
    n_wall = np.array([info[v][0] for v in stem])
    n_view = np.array([info[v][1] for v in stem])

    pos = {g: k for k, g in enumerate(idx)}
    ev = pd.read_csv(T10 / "release_events.csv")
    ev = ev[ev.i.isin(pos)]
    ev_k = ev.i.map(pos).to_numpy()
    ev_j, ev_part = ev.j.to_numpy(), ev.부위.to_numpy()

    E = {key: window_errors(p, tgt, mask, ev_k, ev_j, ev_part) for key, p in P.items()}
    keys = list(E[("copy", 0)].keys())
    avg = {arm: {m: np.mean([E[(arm, s)][m] for s in SEEDS], 0) for m in keys} for arm in ("bone", "hold")}

    def per_metric(m):
        """지표 m 의 창(사건)마다 붙는 영상·벽 정보"""
        if m.startswith("몸"):
            return stem, n_wall, n_view, fold
        part = m[0]
        k = ev_k[ev_part == part]
        return stem[k], n_wall[k], n_view[k], fold[k]

    groups = [
        ("같은벽: 학습에 없음 (처음 보는 벽)", lambda w, vw: w == 0),
        ("같은벽: 학습에 있음 (본 벽)", lambda w, vw: w > 0),
        ("  └ 같은 벽 영상 1~3개", lambda w, vw: (w >= 1) & (w <= 3)),
        ("  └ 같은 벽 영상 4개 이상", lambda w, vw: w >= 4),
        ("같은시점: 학습에 있음 (거의 같은 화면)", lambda w, vw: vw > 0),
    ]
    L = []
    nv_seen = sum(info[v][0] > 0 for v in vids)
    nv_view = sum(info[v][1] > 0 for v in vids)
    L.append(f"12차시 129개 영상 검증 예측 (새 학습 없음). 검증 영상 중 그 조각 학습에 같은 벽 영상이 있던 것 {nv_seen}개, "
             f"없던 것 {len(vids) - nv_seen}개, 같은 시점(거의 같은 화면)이 있던 것 {nv_view}개")
    L.append("오차 = 위치 오차 (몸통 길이 단위, 작을수록 좋음), 시드 3개 평균. 손해 = 홀드 − 뼈대만 (+ = 홀드 넣은 쪽이 더 틀림), "
             "손해% = 손해 ÷ 뼈대만. 95% 범위 = 영상 단위로 다시 뽑기. 운 = 뼈대만 s1 − s0")
    L.append("")
    for m in keys:
        sv, w, vw, fd = per_metric(m)
        b, h, c = avg["bone"][m], avg["hold"][m], E[("copy", 0)][m]
        noise = E[("bone", 1)][m] - E[("bone", 0)][m]
        L.append(f"[{m}]")
        L.append(f"  {'묶음':30s} {'영상':>4s} {'창':>6s} {'복사':>6s} {'뼈대만':>6s} {'홀드':>6s} {'손해':>8s} {'손해%':>7s}  {'95% 범위':>19s}  {'운':>8s}")
        for nm, fn in groups:
            g = fn(w, vw)
            if g.sum() == 0:
                continue
            dd = h[g] - b[g]
            lo_hi, nvid, nwin = boot(dd, sv[g])
            mb = np.nanmean(b[g])
            L.append(f"  {nm:30s} {nvid:4d} {nwin:6d} {np.nanmean(c[g]):6.3f} {mb:6.3f} {np.nanmean(h[g]):6.3f} "
                     f"{np.nanmean(dd):+8.4f} {np.nanmean(dd) / mb:+7.1%}  ({lo_hi[0]:+.4f}~{lo_hi[1]:+.4f})  {np.nanmean(noise[g]):+8.4f}")
        # 조각 안에서 비교 (조각마다 난이도가 달라서)
        row = []
        for f in range(1, 6):
            a, z = (fd == f) & (w == 0), (fd == f) & (w > 0)
            if a.sum() and z.sum():
                row.append(f"조각{f} 처음 {np.nanmean((h - b)[a]) / np.nanmean(b[a]):+.1%} / 본 {np.nanmean((h - b)[z]) / np.nanmean(b[z]):+.1%}")
        L.append("  조각 안에서 손해% (처음 보는 벽 / 본 벽): " + (" | ".join(row) if row else "두 묶음이 같이 있는 조각 없음"))
        L.append("")
    L.append("검증 영상별 (조각, 같은벽 번호, 학습에 같은 벽 영상 수, 같은 시점 수)")
    for v in vids:
        L.append(f"  {v}: 조각{vfold[v]}, 같은벽 {wg.at[v, '같은벽']}, 학습에 같은 벽 {info[v][0]}개, 같은 시점 {info[v][1]}개")
    txt = "\n".join(L)
    (T13 / "seen_wall.txt").write_text(txt, encoding="utf-8")
    print(txt)


if __name__ == "__main__":
    main()
