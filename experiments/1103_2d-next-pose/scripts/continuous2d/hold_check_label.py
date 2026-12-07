"""13단계 점검 C: 같은 영상에서 사람 라벨 맵 vs 예전 모델 맵 (11/11) — 라벨을 더 할 가치가 있나

사람 라벨이 있는 16개 영상에, 예전 공개 데이터 모델 결과(out/hold_v1/640, 나머지 113개 영상에 쓴 것)로도 맵을 만들어
같은 사건으로 맞댐 (hold_check_arrival.py 와 같은 계산)
- 도착 자리(손발이 다시 멈춘 자리) 몸통 0.25배 안에 홀드·볼륨이 있나 vs 우연(옮긴 점)
- 떼기 직전 자리도 같은 방식
- 사람 맵에서 다운홀드는 뺐고 모델 맵은 다운홀드가 섞여 있음 (모델이 구분 못 함)

결과: out/train13/check_label.txt
실행: .venv\\Scripts\\python.exe scripts\\continuous2d\\hold_check_label.py
"""
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_hold_maps import MODEL, finish  # noqa: E402
from hold_check_arrival import arrival_rows  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    maps = pickle.load(open(ROOT / "out" / "hold_maps" / "maps.pkl", "rb"))  # build_hold_maps.py가 이 컴퓨터에서 만든 파일
    human = {s: m for s, m in maps.items() if m["src"].startswith("사람")}
    model = {}
    for s in human:
        z = np.load(MODEL / f"{s}.npz")
        cut = np.cumsum(z["poly_len"])[:-1]
        polys = [p.astype(np.float32) for p in np.split(z["poly"], cut)] if len(z["poly_len"]) else []
        model[s] = finish(s, "모델", [int(c) for c in z["cls"]], polys, [])
    L = [f"사람 라벨이 있는 {len(human)}개 영상, 같은 사건에서 사람 맵 vs 예전 모델 맵. '가까움' = 몸통 0.25배 안에 홀드 가운데나 볼륨 외곽선", ""]
    L.append("맵 크기 (영상마다 가운데 값): 사람 홀드 {:.0f}·볼륨 {:.0f} / 모델 홀드 {:.0f}·볼륨 {:.0f}".format(
        np.median([(m["kind"] == 0).sum() for m in human.values()]), np.median([(m["kind"] == 1).sum() for m in human.values()]),
        np.median([(m["kind"] == 0).sum() for m in model.values()]), np.median([(m["kind"] == 1).sum() for m in model.values()])))
    R = {"사람 맵": arrival_rows(human, set(human)), "모델 맵": arrival_rows(model, set(human))}
    for part in ("손", "발"):
        for nm, x in R.items():
            x = x[x.부위 == part]
            L.append(f"[{part}, {nm}] 사건 {len(x)}개: 도착 자리 가까움 {x.도착_가까움.mean():.0%} | 우연 {x.우연_가까움.mean():.0%} "
                     f"| 떼기 전 자리 가까움 {x.출발_가까움.mean():.0%} | 도착 자리 가장 가까운 홀드까지 가운데 {x.도착_홀드.median():.2f}")
        a, b = R["사람 맵"], R["모델 맵"]
        a, b = a[a.부위 == part].reset_index(drop=True), b[b.부위 == part].reset_index(drop=True)
        assert len(a) == len(b)
        both = pd.crosstab(a.도착_가까움.rename("사람 맵 가까움"), b.도착_가까움.rename("모델 맵 가까움"))
        L.append(f"  같은 사건끼리: 사람 맵만 가까움 {int(both.loc[True, False]) if (True in both.index and False in both.columns) else 0}개, "
                 f"모델 맵만 가까움 {int(both.loc[False, True]) if (False in both.index and True in both.columns) else 0}개, "
                 f"둘 다 {int(both.loc[True, True]) if (True in both.index and True in both.columns) else 0}개, "
                 f"둘 다 아님 {int(both.loc[False, False]) if (False in both.index and False in both.columns) else 0}개")
        L.append("")
    txt = "\n".join(L)
    (ROOT / "out" / "train13" / "check_label.txt").write_text(txt, encoding="utf-8")
    print(txt)


if __name__ == "__main__":
    main()
