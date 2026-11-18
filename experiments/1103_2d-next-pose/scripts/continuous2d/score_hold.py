"""13단계 채점: 뼈대만 vs 뼈대+홀드 (11/10) — train_hold.py 결과를 같은 창으로 맞대 봄

- 몸 17점 관절 평균 위치 오차 (0.5초·1초 뒤), 손 떼는 순간 손목 위치 오차, 발 떼는 순간 발목 위치 오차 (0.5초·1초 뒤)
  손·발 떼는 순간 = out/train10/release_events.csv (8차시 기준) 중 이 창 묶음에 든 것
- 같은 창의 '그대로 복사' 점수도 같이 (복사 대비 %)
- 시드 3개(s0~s2)를 조각마다 평균 낸 점수로 비교. 시드끼리 차이(뼈대만 s0 vs s1·s2)를 운 크기로 같이 적음
- 차이 = 조각별 (홀드 − 뼈대만), + = 홀드 넣은 쪽이 더 틀림

결과: out/train13/score_<set>.txt
실행: .venv\\Scripts\\python.exe scripts\\continuous2d\\score_hold.py --set human16
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
T10, T13 = ROOT / "out" / "train10", ROOT / "out" / "train13"
SEEDS = [0, 1, 2]


def fold_err(err, fold, keep):
    """err (N,) 창마다 오차, keep (N,) 쓸 것 → 조각 5개 평균 (5,)"""
    return np.array([err[keep & (fold == f)].mean() for f in range(1, 6)])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", choices=["human16", "full"], required=True)
    a = ap.parse_args()
    d = np.load(T10 / "front_trainval.npz")
    preds, idx = {}, None
    for arm in ("bone", "hold"):
        for s in SEEDS:
            z = np.load(T13 / f"{a.set}_{arm}_s{s}" / "oof_pred.npz")
            if idx is None:
                idx = z["idx"]
            assert (z["idx"] == idx).all()
            preds[(arm, s)] = z["pred"]
    tgt, mask, fold = d["target"][idx], d["mask"][idx], d["fold"][idx]
    last = d["pos31"][idx][:, -1]
    preds[("copy", 0)] = np.repeat(last[:, None], 4, 1)
    pos = {g: k for k, g in enumerate(idx)}
    ev = pd.read_csv(T10 / "release_events.csv")
    ev = ev[ev.i.isin(pos)].copy()
    ev["k"] = ev.i.map(pos)

    def scores(p):
        out = {}
        for h, lab in [(2, "0.5초"), (3, "1초")]:
            e = np.linalg.norm(p[:, h, :17] - tgt[:, h, :17], axis=-1).mean(1)
            out[f"몸 {lab}"] = fold_err(e, fold, mask[:, h])
            for part, nm in [("손", "손목"), ("발", "발목")]:
                g = ev[ev.부위 == part]
                k, j = g.k.to_numpy(), g.j.to_numpy()
                err = np.full(len(idx), np.nan)
                err_k = np.linalg.norm(p[k, h, j] - tgt[k, h, j], axis=-1)
                ok = np.zeros(len(idx), bool)
                for kk, ee, mm in zip(k, err_k, mask[k, h]):
                    if mm:
                        err[kk] = ee
                        ok[kk] = True
                out[f"{part} 떼는 순간 {nm} {lab}"] = fold_err(np.nan_to_num(err), fold, ok)
        return out

    S = {key: scores(p) for key, p in preds.items()}
    keys = list(S[("copy", 0)].keys())
    avg = {arm: {m: np.mean([S[(arm, s)][m] for s in SEEDS], 0) for m in keys} for arm in ("bone", "hold")}
    n_hand, n_foot = (ev.부위 == "손").sum(), (ev.부위 == "발").sum()
    lines = [f"{a.set}: 창 {len(idx)}개, 영상 {len(np.unique(d['vid'][idx]))}개, 손 떼는 순간 {n_hand}개, 발 떼는 순간 {n_foot}개",
             "위치 오차 (몸통 길이 단위, 작을수록 좋음), 검증 조각 5개 평균. 모델은 시드 3개를 조각마다 평균",
             "차이 = 조각별 (홀드 − 뼈대만) 평균 (조각 5개 범위), + = 홀드 넣은 쪽이 더 틀림. 운 = 뼈대만 시드끼리 차이(s1−s0, s2−s0) 조각별 범위", ""]
    lines.append(f"{'지표':22s} {'그대로 복사':>10s} {'뼈대만':>8s} {'뼈대+홀드':>9s}   복사 대비(뼈대만→홀드)   차이(홀드−뼈대만)          운")
    for m in keys:
        c, b, h = S[("copy", 0)][m].mean(), avg["bone"][m].mean(), avg["hold"][m].mean()
        diff = avg["hold"][m] - avg["bone"][m]
        noise = np.concatenate([S[("bone", s)][m] - S[("bone", 0)][m] for s in SEEDS[1:]])
        lines.append(f"{m:22s} {c:10.3f} {b:8.3f} {h:9.3f}   {(c - b) / c:6.1%} → {(c - h) / c:6.1%}   "
                     f"{diff.mean():+.4f} ({diff.min():+.4f}~{diff.max():+.4f})   ({noise.min():+.4f}~{noise.max():+.4f})")
    lines.append("")
    lines.append("시드별 평균 (조각 5개 평균)")
    for m in keys:
        lines.append(f"  {m:22s} 뼈대만 " + " ".join(f"{S[('bone', s)][m].mean():.3f}" for s in SEEDS)
                     + " | 홀드 " + " ".join(f"{S[('hold', s)][m].mean():.3f}" for s in SEEDS))
    txt = "\n".join(lines)
    (T13 / f"score_{a.set}.txt").write_text(txt, encoding="utf-8")
    print(txt)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
