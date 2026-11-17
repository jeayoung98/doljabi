"""13단계 채점 (11/11): 뼈대만 / 12차시 홀드 / 새 방식 진짜 맵 / 새 방식 가짜 맵 — 같은 65,769창

- 지표: 관절 평균 위치 오차(몸 17점) 0.5초·1초, 손 떼는 순간 손목, 발 떼는 순간 발목 (score_hold.py 와 같음)
- 모델마다 시드 3개의 창별 오차를 평균. 조각 5개 평균 점수와, 뼈대만 대비 차이(조각별 범위)
- 맵 출처(사람 맵 16개 영상 / 모델 맵 113개 영상)로 나눠서 뼈대만 대비 차이%와 영상 단위 다시 뽑기 95% 범위
- 진짜 맵 − 가짜 맵 차이도 같은 방식 (− = 진짜 맵이 덜 틀림 = 홀드 정보가 쓸모 있음)

결과: out/train13b/score.txt
실행: .venv\\Scripts\\python.exe scripts\\continuous2d\\score_hold2.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from hold_seen_wall import boot, window_errors  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
T10, T13, T13B = ROOT / "out" / "train10", ROOT / "out" / "train13", ROOT / "out" / "train13b"
ARMS = {"뼈대만": [T13 / f"full_bone_s{s}" for s in range(3)],
        "12차시 홀드": [T13 / f"full_hold_s{s}" for s in range(3)],
        "새 방식 진짜 맵": [T13B / f"wide_set_s{s}" for s in range(3)],
        "새 방식 가짜 맵": [T13B / f"wide_fake_set_s{s}" for s in range(3)],
        "상한 문제 색 정답": [T13B / f"wide_orcolor_set_s{s}" for s in range(3)],
        "상한 잡은 홀드 정답": [T13B / f"wide_orroute_set_s{s}" for s in range(3)]}


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    d = np.load(T10 / "front_trainval.npz")
    hf = np.load(ROOT / "out" / "hold_maps" / "hold_feat.npz")
    idx, P = None, {}
    for arm, dirs in ARMS.items():
        ps = []
        for p in dirs:
            if not (p / "oof_pred.npz").exists():
                continue
            z = np.load(p / "oof_pred.npz")
            idx = z["idx"] if idx is None else idx
            assert (z["idx"] == idx).all()
            ps.append(z["pred"])
        if ps:
            P[arm] = ps
    tgt, mask, fold = d["target"][idx], d["mask"][idx], d["fold"][idx]
    stems = np.array([Path(str(v)).stem for v in d["vids"]])
    stem, src = stems[d["vid"][idx]], hf["src"].astype(str)[idx]
    pos = {g: k for k, g in enumerate(idx)}
    ev = pd.read_csv(T10 / "release_events.csv")
    ev = ev[ev.i.isin(pos)]
    ev_k, ev_j, ev_part = ev.i.map(pos).to_numpy(), ev.j.to_numpy(), ev.부위.to_numpy()
    copy = np.repeat(d["pos31"][idx][:, -1][:, None], 4, 1)
    E = {"그대로 복사": window_errors(copy, tgt, mask, ev_k, ev_j, ev_part)}
    noise = {}
    for arm, ps in P.items():
        es = [window_errors(p, tgt, mask, ev_k, ev_j, ev_part) for p in ps]
        E[arm] = {m: np.mean([x[m] for x in es], 0) for m in es[0]}
        if arm == "뼈대만" and len(es) > 1:
            noise = {m: es[1][m] - es[0][m] for m in es[0]}
    keys = list(E["그대로 복사"].keys())

    def meta(m):
        if m.startswith("몸"):
            return stem, src, fold
        k = ev_k[ev_part == m[0]]
        return stem[k], src[k], fold[k]

    def fold_mean(err, fd):
        return np.array([np.nanmean(err[fd == f]) for f in range(1, 6)])

    L = [f"창 {len(idx)}개 (129개 영상). 위치 오차 = 몸통 길이 단위, 작을수록 좋음. 모델마다 시드 {', '.join(f'{a} {len(p)}개' for a, p in P.items())}",
         "차이 = 뼈대만 대비 (+ = 더 틀림), 조각 5개 평균 (조각별 범위). 운 = 뼈대만 시드끼리 차이(s1 − s0) 조각별 범위", ""]
    L.append(f"{'지표':22s} " + " ".join(f"{a:>12s}" for a in E))
    for m in keys:
        sv, sr, fd = meta(m)
        L.append(f"{m:22s} " + " ".join(f"{fold_mean(E[a][m], fd).mean():12.3f}" for a in E))
    L.append("")
    for m in keys:
        sv, sr, fd = meta(m)
        b = fold_mean(E["뼈대만"][m], fd)
        nz = fold_mean(noise[m], fd) if noise else np.zeros(5)
        L.append(f"[{m}] 운 ({nz.min():+.4f}~{nz.max():+.4f})")
        for a in E:
            if a in ("뼈대만", "그대로 복사"):
                continue
            df = fold_mean(E[a][m], fd) - b
            L.append(f"  {a:14s} 차이 {df.mean():+.4f} ({df.min():+.4f}~{df.max():+.4f}), {df.mean() / b.mean():+.1%}, 조각 5개 중 나아진 조각 {(df < 0).sum()}개")
        for s in ("사람", "모델"):
            g = sr == s
            bb = np.nanmean(E["뼈대만"][m][g])
            parts = []
            for a in E:
                if a in ("뼈대만", "그대로 복사"):
                    continue
                dd = E[a][m][g] - E["뼈대만"][m][g]
                (lo, hi), nv, _ = boot(dd, sv[g])
                parts.append(f"{a} {np.nanmean(dd) / bb:+.1%} ({lo / bb:+.1%}~{hi / bb:+.1%})")
            L.append(f"  {s} 맵 영상 {len(np.unique(sv[g]))}개: " + " | ".join(parts))
        if "새 방식 진짜 맵" in E and "새 방식 가짜 맵" in E:
            dd = E["새 방식 진짜 맵"][m] - E["새 방식 가짜 맵"][m]
            (lo, hi), _, _ = boot(dd, sv)
            bb = np.nanmean(E["뼈대만"][m])
            L.append(f"  진짜 맵 − 가짜 맵: {np.nanmean(dd):+.4f} ({lo:+.4f}~{hi:+.4f}), 뼈대만 대비 {np.nanmean(dd) / bb:+.1%}")
        L.append("")
    txt = "\n".join(L)
    (T13B / "score.txt").write_text(txt, encoding="utf-8")
    print(txt)


if __name__ == "__main__":
    main()
