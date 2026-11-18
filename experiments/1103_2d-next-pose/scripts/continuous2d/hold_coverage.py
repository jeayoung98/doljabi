"""13단계 점검: 홀드 특징에 '다음에 갈 자리'가 들어 있나 (11/10)

손·발 떼는 순간(8차시 기준) 중 1초 안에 도착한 것만 골라, 실제 1초 뒤 손목(발목) 자리에서 가장 가까운 후보 홀드까지 거리를 잼.
후보가 도착 자리 근처에 없으면 모델이 홀드 특징을 아무리 잘 써도 못 맞힘 (특징 설계·맵 문제).
- 같은 색 10개 / 아무거나 4개 / 14개 전체, 사람 맵 영상과 모델 맵 영상 따로
- 참고: 손목(발목)은 홀드 가운데에서 몸통 0.1~0.2배쯤 떨어져 잡히므로 0.2~0.3 안이면 '그 홀드 근처'로 봄

결과: out/train13/coverage.txt
실행: .venv\\Scripts\\python.exe scripts\\continuous2d\\hold_coverage.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
LI = {5: 0, 6: 1, 11: 2, 12: 3}


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    d = np.load(ROOT / "out" / "train10" / "front_trainval.npz")
    pos_last, target, mask = d["pos31"][:, -1], d["target"], d["mask"]
    hf = np.load(ROOT / "out" / "hold_maps" / "hold_feat.npz")
    F, src = hf["feat"], hf["src"].astype(str)
    ev = pd.read_csv(ROOT / "out" / "train10" / "release_events.csv")
    lines = []
    for part in ("손", "발"):
        for setname, keep in [("사람 맵 16개 영상", np.char.startswith(src, "사람")), ("모델 맵 영상", np.char.startswith(src, "모델"))]:
            g = ev[(ev.부위 == part) & ev.도착 & keep[ev.i]]
            g = g[mask[g.i, 3]]
            i, j = g.i.to_numpy(), g.j.to_numpy()
            li = np.array([LI[x] for x in j])
            limb, tgt = pos_last[i, j], target[i, 3, j]
            c = F[i, li]                                       # (n,14,8)
            xy = limb[:, None] + c[..., :2]
            dist = np.where(c[..., 7] > 0, np.linalg.norm(xy - tgt[:, None], axis=-1), np.inf)
            move = np.linalg.norm(tgt - limb, axis=1)
            lines.append(f"{part} 떼는 순간 (1초 안 도착) — {setname}: {len(g)}개, 실제 이동 가운데 몸통 {np.median(move):.2f}배")
            for nm, dd in [("같은 색 10개", dist[:, :10].min(1)), ("아무거나 4개", dist[:, 10:].min(1)), ("14개 전체", dist.min(1))]:
                lines.append(f"   도착 자리 ~ 가장 가까운 후보 ({nm}): 가운데 {np.median(dd):.2f}, 0.2 안 {np.mean(dd < 0.2):.0%}, 0.3 안 {np.mean(dd < 0.3):.0%}")
    txt = "\n".join(lines)
    (ROOT / "out" / "train13").mkdir(exist_ok=True)
    (ROOT / "out" / "train13" / "coverage.txt").write_text(txt, encoding="utf-8")
    print(txt)


if __name__ == "__main__":
    main()
