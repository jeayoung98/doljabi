"""10단계 준비: 정면 학습검증 창을 정규화해서 한 파일로 + 기준선 2개 5-fold 채점 (11/05)

- 창: out/windows/windows.csv 중 split=학습검증1~5, view=정면 (기본 학습). 23점 (귀 비교는 나중에)
- 정규화는 window_data.make_window 그대로 (입력 끝 골반 원점, 입력 30장 몸통 길이 가운데 값 = 1)
- 기준선 (3D 팀에 보낸 정의 그대로)
  - 그대로 복사: 입력 마지막 자세
  - 같은 속도로 계속: 마지막 자세 + 마지막 속도(마지막 두 장 차이 × 30) × n초 = 마지막 자세 + (마지막 - 그 앞) × 장 수
- 채점: 관절마다 예측-정답 거리(몸통 길이 단위)의 평균 = MPJPE. 몸 17점과 손 6점은 따로 (11단계). 못 쓰는 정답(정답ok=False)은 뺌
  검증 조각마다 점수를 내고 5조각 평균 ± 표준편차

결과: out/train10/
  front_trainval.npz  pos31 (N,31,23,2: 입력 30장 + 속도용 앞 1장), target (N,4,23,2, 못 쓰는 정답은 0), mask (N,4), fold, run, e, 영상 번호, front
  baseline.txt        기준선 2개 점수
  baseline_err.npz    창마다 기준선 오차 (N,4,23)

비교용 (11/05, 10단계 ① 귀·비스듬/측면): --points 25 (귀 포함), --views all (정면+비스듬+측면) / front_oblique (정면+비스듬)
  → trainval_p<점>_<views>.npz. 정면 창은 기본 파일과 순서가 같아서 front로 골라내면 예측을 그대로 맞대 볼 수 있음. 기준선 채점은 기본일 때만
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from window_data import N_IN, OFFSETS, make_window  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
WIN = ROOT / "out" / "windows"
OUT = ROOT / "out" / "train10"
N_PT = 23
BODY, HAND = list(range(17)), list(range(17, 23))
SEC = [k / 30 for k in OFFSETS]


def mpjpe(err, mask, joints):
    """err (N,4,J), mask (N,4) → 시점마다 평균 (4,)"""
    e = err[:, :, joints].mean(2)
    return np.array([e[mask[:, h], h].mean() for h in range(len(OFFSETS))])


def fold_table(name, err, mask, fold):
    rows = []
    for part, joints in [("몸 17점", BODY), ("손 6점", HAND)]:
        s = np.stack([mpjpe(err[fold == f], mask[fold == f], joints) for f in range(1, 6)])
        rows.append(f"{name:14s} {part}  " + "  ".join(f"{m:.3f}±{d:.3f}" for m, d in zip(s.mean(0), s.std(0))))
    return rows


VIEWS = {"front": ["정면"], "front_oblique": ["정면", "비스듬"], "all": ["정면", "비스듬", "측면"]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--points", type=int, choices=[17, 23, 25], default=N_PT)  # 17 = 손 3점 뺌 (11/05 손 3점 비교)
    ap.add_argument("--views", choices=list(VIEWS), default="front")
    args = ap.parse_args()
    default = args.points == N_PT and args.views == "front"
    OUT.mkdir(parents=True, exist_ok=True)
    F = np.load(WIN / "frames.npz")
    kp = F["kp"][:, :args.points]
    w = pd.read_csv(WIN / "windows.csv")
    w = w[w.split.str.startswith("학습검증") & w.view.isin(VIEWS[args.views])].reset_index(drop=True)
    n = len(w)
    pos31 = np.zeros((n, N_IN + 1, args.points, 2), np.float32)
    target = np.zeros((n, len(OFFSETS), args.points, 2), np.float32)
    mask = w[[f"정답ok_{k}" for k in OFFSETS]].to_numpy()
    for i, e in enumerate(w.e.to_numpy()):
        x = kp[e - N_IN:e + 1].astype(np.float32)
        _, _, t, origin, torso = make_window(kp, int(e))
        pos31[i] = (x - origin) / torso
        target[i] = np.nan_to_num(t)
    assert not np.isnan(pos31).any()
    vids = sorted(w.영상.unique())
    vid = w.영상.map({v: i for i, v in enumerate(vids)}).to_numpy()
    fold = w.fold.astype(int).to_numpy()
    name = "front_trainval.npz" if default else f"trainval_p{args.points}_{args.views}.npz"
    np.savez_compressed(OUT / name, pos31=pos31, target=target, mask=mask, fold=fold, front=(w.view == "정면").to_numpy(),
                        run=w.run.to_numpy(), e=w.e.to_numpy(), vid=vid, vids=np.array(vids), offsets=np.array(OFFSETS))
    print(f"{name}: 창 {n}개 (정면 {(w.view == '정면').sum()}), 영상 {len(vids)}개, 점 {args.points}")
    if not default:
        return
    last, prev = pos31[:, -1], pos31[:, -2]
    preds = {"그대로 복사": np.repeat(last[:, None], len(OFFSETS), 1),
             "같은 속도로 계속": np.stack([last + (last - prev) * k for k in OFFSETS], 1)}
    out = [f"정면 학습검증 창 {n}개, 영상 {len(vids)}개. 검증 조각별 창: " + ", ".join(f"{f}조각 {(fold == f).sum()}" for f in range(1, 6)),
           "점수 = MPJPE (몸통 길이 단위), 검증 조각 5개 평균±표준편차, 못 쓰는 정답 뺌",
           "시점                     " + "  ".join(f"{k:2d}장({s:.2f}초) 뒤" for k, s in zip(OFFSETS, SEC)), ""]
    errs = {}
    for name, p in preds.items():
        err = np.linalg.norm(p - target, axis=-1)
        errs[name] = err
        out += fold_table(name, err, mask, fold)
    np.savez_compressed(OUT / "baseline_err.npz", copy=errs["그대로 복사"].astype(np.float32),
                        vel=errs["같은 속도로 계속"].astype(np.float32))
    (OUT / "baseline.txt").write_text("\n".join(out), encoding="utf-8")
    print("\n".join(out))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
