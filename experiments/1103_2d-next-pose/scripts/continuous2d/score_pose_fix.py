"""7단계 채점 v2: 무작위 프레임에서 사람이 찍은 관절 정답(검증용 20프레임)으로 RTMW-l 좌표 채점 (11/04)

- 입력용 20프레임은 쓰지 않는다 (규칙 기준값 맞추기용. 같은 점으로 맞추고 채점하지 않으려고)
- 거리는 프레임마다 몸통 길이(정답 어깨 가운데 ~ 엉덩이 가운데)로 나눈다
- '안 보임'은 위치 채점에서 빼고, '애매'는 따로 센다
- 손 안 댄 점은 오차 0으로 들어간다. 덜 고친 점은 RTMW를 좋게 보이게만 하므로 결과는 '최소 이만큼 틀림'(하한)
  그래서 중앙값보다 '고친 비율'과 '크게 틀린 비율(몸통 0.3배 넘게)'을 주로 본다
- 학습은 정리(7단계)에서 남긴 프레임(valid)만 쓰므로 주 표는 valid 프레임만. 지운 프레임은 따로 적는다
- 정리 전(좌우 바로잡기 전) 좌표와도 비교해서 좌우 바로잡기가 맞았는지 본다

결과: out/pose_fix_v2/채점_검증용.txt
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
FIX = ROOT / "out" / "pose_fix_v2"
ORDER = [0, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 19, 22, 17, 20, 94, 96, 108, 115, 117, 129]
EARS = [3, 4]
PART = {0: "머리", 23: "머리", 24: "머리", 1: "몸통", 2: "몸통", 7: "몸통", 8: "몸통",
        3: "팔", 4: "팔", 5: "팔", 6: "팔", 9: "다리", 10: "다리", 11: "다리", 12: "다리",
        13: "발", 14: "발", 15: "발", 16: "발", **{j: "손" for j in range(17, 23)}}
OPP = {1: 2, 3: 4, 5: 6, 7: 8, 9: 10, 11: 12, 13: 14, 15: 16, 17: 20, 18: 21, 19: 22, 23: 24}
OPP.update({b: a for a, b in list(OPP.items())})
BIG, MOVED = 0.3, 0.1  # 몸통 길이 단위: 크게 틀림, 고침으로 셈
LOW_SCORE = 0.5


def frame_points(stem, frame):
    """정리 후 좌표·점수, 정리 전 좌표 (25점 = 23 + 귀). 시트를 만들 때와 같은 프레임"""
    z = np.load(ROOT / "out" / "pose_clean" / f"{stem}.npz")
    raw = np.load(ROOT / "out" / "pose_rtmw" / f"{stem}.npz")
    seg = [p["piece"] for p in json.loads(str(z["pieces"])) if p["kind"] == "seg"]
    i = int(np.flatnonzero((z["frame"] == frame) & np.isin(z["piece"], seg))[0])
    rk, rs = raw["kps"][i].astype(float), raw["scores"][i].astype(float)
    ears, ear_s = rk[EARS], rs[EARS]
    if np.allclose(z["kp"][i][1], rk[6]) and not np.allclose(z["kp"][i][1], rk[5]):  # 몸 전체 좌우를 바꾼 프레임
        ears, ear_s = ears[::-1], ear_s[::-1]
    clean = np.vstack([z["kp"][i], ears])
    score = np.concatenate([z["score"][i].astype(float), ear_s])
    before = np.vstack([rk[ORDER], rk[EARS]])
    return clean, score, before, bool(z["valid"][i])


def boot(d, col, n=2000, seed=0):
    """프레임 단위로 다시 뽑은 비율의 90% 범위"""
    rng = np.random.default_rng(seed)
    qs = d.q.unique()
    g = d.groupby("q")[col].agg(["sum", "count"])
    vals = []
    for _ in range(n):
        s = g.loc[rng.choice(qs, len(qs))]
        vals.append(s["sum"].sum() / max(s["count"].sum(), 1))
    return np.percentile(vals, [5, 95])


def main():
    h = pd.read_csv(FIX / "관절정답_검증용.csv")
    rows = []
    for (q, name, frame), g in h.groupby(["q", "영상", "프레임"]):
        g = g.sort_values("점번호")
        clean, score, before, valid = frame_points(Path(name).stem, int(frame))
        model = g[["모델x", "모델y"]].to_numpy(float)
        assert np.abs(model - clean).max() < 0.2, (q, name)  # 시트에 넣은 점 = 정리 후 좌표
        gt = g[["정답x", "정답y"]].to_numpy(float)
        torso = np.linalg.norm(gt[[1, 2]].mean(0) - gt[[7, 8]].mean(0))
        for j, r in enumerate(g.itertuples()):
            e = np.linalg.norm(model[j] - gt[j]) / torso
            swap = j in OPP and e > BIG and np.linalg.norm(model[OPP[j]] - gt[j]) / torso < 0.15
            rows.append(dict(q=q, 영상=Path(name).stem, valid=valid, view=r.view, 점=r.점이름, part=PART[j], 상태=r.상태, 확실도=r.확실도,
                             score=round(float(score[j]), 2), torso_px=round(torso, 1), err=e, err_px=e * torso,
                             err_before=np.linalg.norm(before[j] - gt[j]) / torso, moved=e > MOVED, big=e > BIG, swap=swap))
    d = pd.DataFrame(rows)
    seen = d[d.상태 != "안 보임"]
    main_ = seen[(seen.확실도 == "확실") & seen.valid]
    out = [f"검증용 {d.q.nunique()}프레임, 점 {len(d)}개. 정리에서 지운 프레임 {d[~d.valid].q.nunique()}개 (Q{sorted(d[~d.valid].q.unique())})",
           f"몸통 길이 중앙값 {d.groupby('q').torso_px.first().median():.0f}px. 손 안 댄 점은 오차 0 → 모든 비율은 '최소 이만큼'",
           f"고침 = 정답이 RTMW에서 몸통 {MOVED}배 넘게 떨어짐, 크게 틀림 = {BIG}배 넘게", "",
           "== 주 표: 정리에서 남긴 프레임, 보이고 확실한 점 (괄호: 프레임 단위로 다시 뽑은 90% 범위)"]
    for name, g in [("전체", main_)] + [(p, main_[main_.part == p]) for p in ["몸통", "머리", "팔", "손", "다리", "발"]]:
        lo, hi = boot(g, "big")
        out.append(f"{name:3s} 점 {len(g):3d}  고침 {g.moved.mean():5.1%}  크게 틀림 {g.big.mean():5.1%} ({lo:.0%}~{hi:.0%})"
                   f"  크게 틀린 점이 있는 프레임 {g[g.big].q.nunique():2d}/{g.q.nunique()}  평균 오차 {g.err.mean():.2f}")
    big = seen[seen.big]
    out += ["", f"== 크게 틀린 점 {len(big)}개 (애매·지운 프레임 포함): 좌우가 바뀐 것 {int(big.swap.sum())}개, 나머지는 엉뚱한 자리",
            big.sort_values(["q", "part"])[["q", "영상", "valid", "점", "확실도", "score", "err", "err_before"]].round(2).to_string(index=False)]
    un = seen[seen.확실도 == "애매"]
    out += ["", f"== 애매 {len(un)}개: 평균 오차 {un.err.mean():.2f}, 크게 틀림 {int(un.big.sum())}개"]
    inv = seen[~seen.valid]
    out += [f"== 정리에서 지운 프레임의 보이는 점 {len(inv)}개: 크게 틀림 {inv.big.mean():.0%} (남긴 프레임 {seen[seen.valid].big.mean():.0%})"]
    hid = d[d.상태 == "안 보임"]
    out += ["", f"== 안 보임 {len(hid)}개 (점 {hid.점.value_counts().head(8).to_dict()})",
            f"   RTMW 점수 중앙값: 안 보임 {hid.score.median():.2f} / 보이는 점 {seen.score.median():.2f}",
            f"   코: 안 보임 {int((d[d.점 == '코'].상태 == '안 보임').sum())}/20, 안 보이는 코의 점수 중앙값 {hid[hid.점 == '코'].score.median():.2f}",
            f"   귀: 안 보임 {int((d[d.part == '머리'].점.str.contains('귀') & (d.상태 == '안 보임')).sum())}/40, "
            f"보이는 귀 크게 틀림 {int(seen[seen.점.str.contains('귀')].big.sum())}/{int(seen.점.str.contains('귀').sum())}"]
    keep = d[(d.상태 == "그대로") & (d.확실도 == "확실")]
    out += [f"== '그대로·확실'인데 RTMW 점수 {LOW_SCORE} 미만: {int((keep.score < LOW_SCORE).sum())}/{len(keep)}개 "
            f"(가려졌는데 그대로 뒀을 수 있는 점) {keep[keep.score < LOW_SCORE].점.value_counts().to_dict()}"]
    lr = seen[(seen.err_before - seen.err).abs() > 0.05]
    out += ["", f"== 좌우 바로잡기(7단계)가 바꾼 보이는 점 {len(lr)}개: 정답에 가까워짐 {int((lr.err < lr.err_before).sum())}, 멀어짐 {int((lr.err > lr.err_before).sum())}"]
    (FIX / "채점_검증용.txt").write_text("\n".join(out), encoding="utf-8")
    print("\n".join(out))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
