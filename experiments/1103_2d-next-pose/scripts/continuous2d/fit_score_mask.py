"""점수 낮은 점 가리기 기준 맞추기 (11/04): 입력용 20프레임으로 정하고, 검증용 20프레임에는 정한 기준을 한 번만 대 본다

- 나쁜 점 = 보이고 확실한데 RTMW가 몸통 0.3배 넘게 틀린 점, 좋은 점 = 보이고 확실하고 0.3배 안
  (손 안 댄 점은 맞음으로 세서 나쁜 점이 덜 잡혔을 수 있음 → '좋은 점을 버리는 비율'은 실제보다 조금 높게 나옴)
- 정리(7단계)에서 남긴 프레임만 본다 (학습에 쓰는 프레임)
- 규칙 두 가지
  A 점마다: 점수 < 기준이면 그 점을 가림
  B 묶음: 손(손목+손 3점)·발(발목+뒤꿈치+발끝)은 묶음 점수 평균 < 기준이면 묶음 전체를 가림, 나머지 점은 A와 같음
    (RTMW가 팔다리 하나를 통째로 엉뚱한 곳에 두는 실수가 많아서)
- 안 보임 점은 정답 위치를 몰라서 좋고 나쁨을 못 매기고, 얼마나 가려지는지만 센다
- 전체 데이터(학습검증 영상의 라벨 조각, 남긴 프레임)에서 몇 %가 가려지는지도 센다

결과: out/pose_fix_v2/점수기준_맞추기.txt
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from score_pose_fix import BIG, PART, frame_points  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
FIX = ROOT / "out" / "pose_fix_v2"
GROUPS = [[5, 17, 18, 19], [6, 20, 21, 22], [11, 13, 15], [12, 14, 16]]
TS = np.round(np.arange(0.30, 0.71, 0.05), 2)
# 입력용 표를 보고 고른 것 (검증용을 보기 전에 정함, 11/04): 0.6에서 나쁜 점 70%쯤 잡고 좋은 점 8% 버림.
# 그 위로는 버리는 점이 빠르게 늘어남. A와 B는 거의 같아서, 팔다리 하나를 통째로 틀리는 실수에 맞는 B
CHOSEN = ("B", 0.6)
PARTS = ["몸통", "머리", "팔", "손", "다리", "발"]


def points(csv):
    rows = []
    for (q, name, frame), g in pd.read_csv(csv).groupby(["q", "영상", "프레임"]):
        g = g.sort_values("점번호")
        clean, score, _, valid = frame_points(Path(name).stem, int(frame))
        gt = g[["정답x", "정답y"]].to_numpy(float)
        torso = np.linalg.norm(gt[[1, 2]].mean(0) - gt[[7, 8]].mean(0))
        err = np.linalg.norm(clean - gt, axis=1) / torso
        gmean = {j: score[grp].mean() for grp in GROUPS for j in grp}
        for j, r in enumerate(g.itertuples()):
            rows.append(dict(q=q, valid=valid, 점=r.점이름, part=PART[j], 보임=r.상태 != "안 보임", 확실=r.확실도 == "확실",
                             score=float(score[j]), gscore=float(gmean.get(j, score[j])), bad=err[j] > BIG))
    d = pd.DataFrame(rows)
    return d[d.valid]


def masked(d, t, rule):
    return (d.score < t) if rule == "A" else (d.gscore < t)


def table(d, t, rule):
    sure = d[d.보임 & d.확실]
    m = masked(sure, t, rule)
    bad, good = sure.bad, ~sure.bad
    hid = d[~d.보임]
    return dict(기준=t, 규칙=rule, 나쁜점=int(bad.sum()), 잡음=f"{(m & bad).sum() / max(bad.sum(), 1):.0%}",
                좋은점_버림=f"{(m & good).sum() / max(good.sum(), 1):.0%}", 안보임_가림=f"{masked(hid, t, rule).mean():.0%}",
                **{f"{p}_잡음/버림": f"{(m & bad & (sure.part == p)).sum()}/{int((bad & (sure.part == p)).sum())}"
                   f" · {(m & good & (sure.part == p)).sum() / max((good & (sure.part == p)).sum(), 1):.0%}" for p in ["팔", "손", "다리", "발"]})


def whole_data(t, rule):
    """학습검증 영상의 라벨 조각(seg)에서 남긴 프레임의 점 중 가려지는 비율"""
    sp = pd.read_csv(ROOT / "doljabi_label_result_split.csv")
    use = {Path(n).stem for n in sp[sp.split.str.startswith("학습검증")].file_name}
    tot = {p: [0, 0] for p in PARTS}
    for f in sorted((ROOT / "out" / "pose_clean").glob("*.npz")):
        if f.stem not in use:
            continue
        z = np.load(f)
        raw = np.load(ROOT / "out" / "pose_rtmw" / f.name)
        seg = [p["piece"] for p in json.loads(str(z["pieces"])) if p["kind"] == "seg"]
        keep = z["valid"] & np.isin(z["piece"], seg)
        sc = np.hstack([z["score"][keep].astype(float), raw["scores"][keep][:, [3, 4]].astype(float)])
        if rule == "B":
            for grp in GROUPS:
                sc[:, grp] = sc[:, grp].mean(1, keepdims=True)
        for j in range(25):
            p = PART[j]
            tot[p][0] += int((sc[:, j] < t).sum())
            tot[p][1] += len(sc)
    return {p: f"{a / b:.0%}" for p, (a, b) in tot.items()}


def wrist_motion(t):
    """손목이 움직일 때 점수가 떨어져서 가려지는지: 0.33초(앞뒤 5장) 이동량으로 잰 속도(몸통 길이/초)별 가려지는 비율.
    프레임마다 차이로 재면 흔들림이 섞여서 길게 잼"""
    sp = pd.read_csv(ROOT / "doljabi_label_result_split.csv")
    use = {Path(n).stem for n in sp[sp.split.str.startswith("학습검증")].file_name}
    spd, sc, h = [], [], 5
    for f in sorted((ROOT / "out" / "pose_clean").glob("*.npz")):
        if f.stem not in use:
            continue
        z = np.load(f)
        seg = [p["piece"] for p in json.loads(str(z["pieces"])) if p["kind"] == "seg"]
        kp, s, v, pc = z["kp"].astype(float), z["score"].astype(float), z["valid"], z["piece"]
        rate = float(z["fps"]) / int(z["step"])
        tl = np.linalg.norm(kp[:, [1, 2]].mean(1) - kp[:, [7, 8]].mean(1), axis=1)
        for i in range(h, len(kp) - h):
            a, b = i - h, i + h
            if not (pc[a] == pc[b] == pc[i] and pc[i] in seg and v[a] and v[b] and v[i]):
                continue
            for w in (5, 6):
                spd.append(np.linalg.norm(kp[b, w] - kp[a, w]) / np.median(tl[a:b + 1]) / (2 * h / rate))
                sc.append(s[i, w])
    spd, sc = np.array(spd), np.array(sc)
    bins = [0, 0.1, 0.3, 0.6, 1.0, 2.0, 99]
    rows = []
    for a, b in zip(bins[:-1], bins[1:]):
        m = (spd >= a) & (spd < b)
        rows.append(dict(손목속도=f"{a}~{b}", 프레임비율=f"{m.mean():.0%}", 점수중앙값=round(float(np.median(sc[m])), 2),
                         가림=f"{(sc[m] < t).mean():.0%}"))
    return pd.DataFrame(rows).to_string(index=False)


def main():
    inp = points(FIX / "관절정답_입력용.csv")
    out = [f"입력용: 남긴 프레임 {inp.q.nunique()}개, 보이고 확실한 점 {int((inp.보임 & inp.확실).sum())}개 중 나쁜 점(몸통 {BIG}배 넘게 틀림) "
           f"{int((inp.보임 & inp.확실 & inp.bad).sum())}개, 안 보임 {int((~inp.보임).sum())}개", "",
           "== 입력용: 기준별 (잡음 = 나쁜 점 중 가려지는 비율, 버림 = 좋은 점 중 가려지는 비율). 부위 칸은 '잡은 나쁜 점/나쁜 점 · 좋은 점 버림'"]
    rows = [table(inp, t, rule) for rule in ["A", "B"] for t in TS]
    out.append(pd.DataFrame(rows).to_string(index=False))
    rule, t = CHOSEN
    hold = points(FIX / "관절정답_검증용.csv")
    out += ["", f"== 고른 기준 {rule} {t}을 검증용에 한 번만 대 봄 (여기 보고 기준을 다시 바꾸지 않음)",
            pd.DataFrame([table(inp, t, rule) | {"데이터": "입력용"}, table(hold, t, rule) | {"데이터": "검증용"}]).to_string(index=False),
            "", f"== 전체 데이터에서 가려지는 점 비율 (학습검증 영상, 라벨 조각, 남긴 프레임, 기준 {rule} {t})", str(whole_data(t, rule)),
            "", f"== 손목 속도별 점수와 가려지는 비율 (점수 < {t})", wrist_motion(t),
            "→ 움직이는 손일수록 점수가 낮아 많이 가려짐. 가리면 손을 뻗는 장면이 학습에서 빠져서 '손은 잘 안 움직인다'를 배울 위험 (11/04)"]
    (FIX / "점수기준_맞추기.txt").write_text("\n".join(out), encoding="utf-8")
    print("\n".join(out))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
