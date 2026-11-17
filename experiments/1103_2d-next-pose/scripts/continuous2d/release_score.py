"""10·11단계: 손 떼는 순간·발 떼는 순간 채점 (11/05)

정의 (3D 팀에 보낸 것: "손목이 0.3초(9장) 넘게 거의 안 움직이다가 움직이기 시작한 프레임"에 숫자를 붙임, 11/05 데이터로 정함)
- 멈춤: 9장 동안 손목이 그 9장 평균 위치에서 몸통 STILL배 안에 있음
  (9장 안 최대 벗어남은 가만히+좌표 흔들림일 때 몸통 0.04~0.06배가 가장 많고, 움직일 때 0.25~0.5배 → 그 사이)
- 떼는 순간 e: 바로 앞 9장이 멈춤이고, e에서 처음으로 멈춤 위치(9장 평균)에서 STILL배 넘게 벗어남. 3장 뒤에도 벗어나 있어야 함 (한 장 튐 제외)
- 진짜 뻗기만: e부터 1초(30장) 안에 멈춤 위치에서 몸통 REACH배 넘게 멀어짐 (손 고쳐 잡기 같은 작은 움직임 제외)
- 도착: 1초 뒤 직전 9장(22~30장 뒤)이 다시 멈춤이면 '1초 안에 도착' → 그 창의 1초 뒤 위치 = 도착 위치
- 몸통 길이는 앞뒤 1초 가운데 값. 발은 발목으로 같은 방식

채점: 떼는 순간을 입력 끝으로 하는 창에서, 움직인 손목(발목)의 0.5초·1초 뒤 위치 오차 (몸통 길이 단위, 정답 쓸 수 있을 때만).
검증 조각 5개 평균±표준편차, 그대로 복사보다 덜 틀린 비율. 모델 예측은 out/train10/<모델>/oof_pred.npz (자기 조각이 검증일 때)
+ 전체 창을 '1초 동안 손목·발목이 거의 안 움직인 창'과 '움직인 창'으로 나눈 몸 17점 점수

결과: out/train10/release_score.txt, release_events.csv
실행: .venv\\Scripts\\python.exe scripts\\continuous2d\\release_score.py
      --reach 0.7 (뻗기 기준 바꿔 보기) / --models mlp_huber0.1_F,mlp_huber0.1_F_ear --tag 귀 (모델 바꿔 비교, 결과 파일 이름에 붙음)
"""
import argparse
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from window_data import N_IN, torso_len  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
T10 = ROOT / "out" / "train10"
STILL, REACH, N_STILL, HZ = 0.1, 0.5, 9, 30
JOINTS = {5: ("손", "왼손목"), 6: ("손", "오른손목"), 11: ("발", "왼발목"), 12: ("발", "오른발목")}
MODELS = {"MLP 설정 F": "mlp_huber0.1_F", "GRU G2": "gru_huber0.1_G2"}


def local_torso(x):
    tl = torso_len(x)
    pad = np.pad(tl, 15, mode="edge")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return np.nanmedian(np.lib.stride_tricks.sliding_window_view(pad, 31), axis=1)


def find_events(kp, runs):
    """(frames.npz 위치 e, 관절, 도착했나) 목록"""
    ev = []
    for r in runs.itertuples():
        x = kp[r.start:r.start + r.length]
        n = len(x)
        tl = local_torso(x)
        for j in JOINTS:
            p = x[:, j]
            for t in range(N_STILL, n - HZ):
                win = p[t - N_STILL:t]
                if np.isnan(win).any() or np.isnan(p[t]).any():
                    continue
                c = win.mean(0)
                if np.linalg.norm(win - c, axis=1).max() > STILL * tl[t]:
                    continue
                if np.linalg.norm(p[t] - c) <= STILL * tl[t] or np.isnan(p[t + 3]).any() or np.linalg.norm(p[t + 3] - c) <= STILL * tl[t]:
                    continue
                fut = p[t:t + HZ + 1]
                far = np.nanmax(np.linalg.norm(fut - c, axis=1))
                if far <= REACH * tl[t]:
                    continue
                last = p[t + HZ - N_STILL + 1:t + HZ + 1]
                arrived = (not np.isnan(last).any()) and np.linalg.norm(last - last.mean(0), axis=1).max() <= STILL * tl[t]
                ev.append((r.start + t, j, arrived, far / tl[t]))
    return ev


def table(rows, preds, fold, label):
    """rows: DataFrame(i=창 번호, j=관절, h=시점 열 2·3) → 모델마다 조각별 평균 오차"""
    out = []
    for name, (pred, tgt, mask) in preds.items():
        cells = []
        for h in (2, 3):
            s = []
            for f in range(1, 6):
                g = rows[(fold[rows.i] == f)]
                g = g[mask[g.i, h]]
                s.append(np.linalg.norm(pred[g.i, h, g.j] - tgt[g.i, h, g.j], axis=-1).mean())
            cells.append(np.array(s))
        out.append((name, cells))
    base = dict(out)["그대로 복사"]
    lines = [f"  {label}"]
    for name, cells in out:
        lines.append(f"    {name:22s} " + "   ".join(f"{c.mean():.3f}±{c.std():.3f} ({(1 - c / b).mean():+.0%})" for c, b in zip(cells, base)))
    return lines


def main():
    global REACH
    ap = argparse.ArgumentParser()
    ap.add_argument("--reach", type=float, default=REACH)
    ap.add_argument("--models", default="", help="쉼표로 out/train10 안 폴더 이름들. 비우면 MLP F, GRU G2")
    ap.add_argument("--tag", default="")
    args = ap.parse_args()
    sfx = (f"_reach{args.reach:g}" if args.reach != REACH else "") + (f"_{args.tag}" if args.tag else "")
    REACH = args.reach
    models = {m: m for m in args.models.split(",")} if args.models else MODELS
    d = np.load(T10 / "front_trainval.npz")
    tgt, mask, fold, e_all, pos31 = d["target"], d["mask"], d["fold"], d["e"], d["pos31"]
    F = np.load(ROOT / "out" / "windows" / "frames.npz")
    runs = pd.read_csv(ROOT / "out" / "windows" / "runs.csv")
    runs = runs[runs.split.str.startswith("학습검증") & (runs.view == "정면")]
    ev = find_events(F["kp"], runs)
    where = {int(e): i for i, e in enumerate(e_all)}
    rows = pd.DataFrame([(where[e], j, JOINTS[j][0], arr, far) for e, j, arr, far in ev if e in where],
                        columns=["i", "j", "부위", "도착", "최대이동"])
    last = pos31[:, -1]
    preds = {"그대로 복사": (np.repeat(last[:, None], 4, 1), tgt, mask),
             "같은 속도(1장)": (np.stack([last + (last - pos31[:, -2]) * k for k in (3, 8, 15, 30)], 1), tgt, mask),
             "같은 속도(30장)": (np.stack([last + (last - pos31[:, 0]) / 30 * k for k in (3, 8, 15, 30)], 1), tgt, mask)}
    for name, folder in models.items():
        preds[name] = (np.load(T10 / folder / "oof_pred.npz")["pred"], tgt, mask)
    out = [f"기준: 멈춤 = 9장 동안 몸통 {STILL}배 안, 뻗기 = 1초 안에 몸통 {REACH}배 넘게 이동. 정면 학습검증 창 {len(tgt)}개 (검증 조각 예측)",
           "오차 = 움직인 손목(발목) 위치 오차, 몸통 길이 단위. 칸: 0.5초 뒤 · 1초 뒤 (괄호 = 그대로 복사보다 덜 틀린 비율)", ""]
    for part in ("손", "발"):
        g = rows[rows.부위 == part]
        out.append(f"== {part} 떼는 순간 {len(g)}개 (창 {g.i.nunique()}개, 영상 {pd.Series(d['vid'][g.i]).nunique()}개), "
                   f"1초 안에 도착 {g.도착.mean():.0%}, 1초 안 최대 이동 가운데 몸통 {g.최대이동.median():.2f}배")
        out += table(g, preds, fold, "전체")
        out += table(g[g.도착], preds, fold, "1초 안에 도착한 것 (1초 뒤 = 도착 위치)")
        out.append("")
    # 가만히 vs 움직임: 1초 동안 손목·발목 4점이 입력 끝 위치에서 몸통 0.1배 안에 머문 창 = 가만히
    move = np.linalg.norm(tgt[:, 3, [5, 6, 11, 12]] - last[:, [5, 6, 11, 12]], axis=-1).max(1)
    for label, sel in [("가만히 (1초 뒤 손목·발목 모두 0.1배 안)", (move <= STILL) & mask[:, 3]),
                       ("움직임 (하나라도 0.5배 넘게)", (move > REACH) & mask[:, 3])]:
        out.append(f"== {label}: 창 {sel.sum()}개 ({sel.mean():.0%}), 몸 17점 1초 뒤")
        for name, (pred, t, m) in preds.items():
            s = [np.linalg.norm(pred[sel & (fold == f), 3, :17] - t[sel & (fold == f), 3, :17], axis=-1).mean() for f in range(1, 6)]
            out.append(f"    {name:22s} {np.mean(s):.3f}±{np.std(s):.3f}")
    rows.assign(e=e_all[rows.i], fold=fold[rows.i]).to_csv(T10 / f"release_events{sfx}.csv", index=False, encoding="utf-8-sig")
    (T10 / f"release_score{sfx}.txt").write_text("\n".join(out), encoding="utf-8")
    print("\n".join(out))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
