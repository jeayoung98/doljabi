"""13단계 점검 A: 손발이 실제로 도착한 자리에 맵의 홀드가 있나 (11/11)

홀드 정보가 도움이 되려면 먼저 '맵이 맞아야' 한다. 손·발 떼는 순간(8차시 기준) 중 1초 안에 도착한 것에서
- 도착 자리 = 떼고 나서 처음으로 다시 멈춘 장(앞 9장 동안 몸통 0.1배 안)의 닿는 점 (손 = 손목+손 3점 평균, 발 = 발끝)
  출발 자리에서 몸통 0.3배 넘게 옮긴 뒤여야 함. hold_features.py 와 같은 정의
- 도착 자리 → 맵에서 가장 가까운 홀드 가운데 / 볼륨 외곽선까지 거리 (몸통 단위)
- 우연: 같은 도착 자리를 몸통 0.5~1배 아무 방향으로 옮긴 점 10개에서 같은 거리 → 맵이 그냥 빽빽해서 가까운 건지 가림
- 떼기 직전(멈춰 있던) 자리도 같은 방식으로 (그 손발이 잡고 있던 홀드)
- 도착 자리에 가까운 홀드가 있으면, 그 홀드 색이 '문제 색 추정'(hold_features.py 와 같은 방식, 과거만 봄)과 같은 색(ΔE 20 안)인지
사람 맵(16개 영상) / 모델 맵(113개 영상), 손 / 발 따로

결과: out/train13/check_arrival.txt
실행: .venv\\Scripts\\python.exe scripts\\continuous2d\\hold_check_arrival.py
"""
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from hold_features import DE_MAX, HAND, N_IN, STILL, TOE, TOUCH, dense, touch_points, wmedian  # noqa: E402
from window_data import torso_len  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
DROP = {"ㅇㄹㄹ3", "20250501_165005"}
LI = {5: 0, 6: 1, 11: 2, 12: 3}
RNG = np.random.default_rng(0)


def nearest(pts, hc, vall):
    """pts (n,2) → 가장 가까운 홀드 거리, 그 홀드 번호, 가장 가까운 볼륨 외곽선 거리"""
    dh = np.linalg.norm(pts[:, None] - hc[None], axis=-1) if len(hc) else np.full((len(pts), 1), np.inf)
    dv = np.linalg.norm(pts[:, None] - vall[None], axis=-1).min(1) if len(vall) else np.full(len(pts), np.inf)
    return dh.min(1), dh.argmin(1), dv


def arrival_rows(maps, only=None, oracle=False):
    """사건마다 도착 자리·떼기 전 자리와 맵 홀드 거리. only = 이 영상들만
    oracle=True: 문제 색을 그 조각 전체(미래 포함)에서 닿은 홀드로 정함 (상한 확인용, 반칙)"""
    d = np.load(ROOT / "out" / "train10" / "front_trainval.npz")
    kp_all = np.load(ROOT / "out" / "windows" / "frames.npz")["kp"]
    runs = pd.read_csv(ROOT / "out" / "windows" / "runs.csv").set_index("run")
    ev = pd.read_csv(ROOT / "out" / "train10" / "release_events.csv")
    ev = ev[ev.도착]
    vids = [Path(str(v)).stem for v in d["vids"]]
    rows = []
    for run, g in ev.groupby(d["run"][ev.i.to_numpy()]):
        stem = vids[d["vid"][g.i.iloc[0]]]
        if stem in DROP or stem not in maps or (only is not None and stem not in only):
            continue
        m = maps[stem]
        hold, vol = np.flatnonzero(m["kind"] == 0), np.flatnonzero(m["kind"] == 1)
        hc, hlab = m["center"][hold], m["lab"][hold]
        vall = np.concatenate([dense(m["poly"][k]) for k in vol]) if len(vol) else np.zeros((0, 2), np.float32)
        r = runs.loc[run]
        s0, L = int(r.start), int(r.length)
        kp = kp_all[s0:s0 + L].astype(np.float32)
        tor_run = float(np.nanmedian(torso_len(kp)))
        tp = touch_points(kp)
        still = np.zeros((L, 4), bool)
        win = np.lib.stride_tricks.sliding_window_view(tp, 9, axis=0)
        still[8:] = np.linalg.norm(win - win.mean(-1, keepdims=True), axis=2).max(-1) < STILL * tor_run
        # 문제 색 추정 (hold_features.py 와 같음): 조각 시작~e 멈춘 손발이 닿은 홀드 색, 닿은 장 수 가중 가운데 값
        dist = np.linalg.norm(tp[:, :, None] - hc[None, None], axis=-1)
        near = np.nanargmin(np.where(np.isnan(dist), np.inf, dist), -1)
        ok = still & (np.take_along_axis(dist, near[..., None], -1)[..., 0] < TOUCH * tor_run)
        cnt = np.zeros((L, len(hold)), np.float32)
        for limb in range(4):
            tt = np.flatnonzero(ok[:, limb])
            np.add.at(cnt, (tt, near[tt, limb]), 1)
        cum = np.cumsum(cnt, 0)
        for _, x in g.iterrows():
            i, li = int(x.i), LI[int(x.j)]
            e = int(d["e"][i]) - s0
            torso = float(np.median(torso_len(kp[e - N_IN + 1:e + 1])))
            p0 = tp[e, li]
            arr = None
            for t in range(e + 1, min(e + 31, L)):
                if still[t, li] and np.linalg.norm(tp[t, li] - p0) > 0.3 * torso:
                    arr = tp[t, li]
                    break
            if arr is None or np.isnan(arr).any() or np.isnan(p0).any():
                continue
            ang = RNG.uniform(0, 2 * np.pi, 10)
            rad = RNG.uniform(0.5, 1.0, 10) * torso
            rnd = arr + np.stack([np.cos(ang), np.sin(ang)], 1) * rad[:, None]
            pts = np.vstack([arr, p0, rnd])
            dh, jh, dv = nearest(pts, hc, vall)
            w = cum[-1] if oracle else cum[e]
            if w.sum() > 0:
                ref = np.array([wmedian(hlab[:, c], w) for c in range(3)])
            else:
                ref = None
            same = np.nan if ref is None else float(np.linalg.norm(hlab[jh[0]] - ref) < DE_MAX)
            rows.append(dict(영상=stem, 출처=m["src"][:2], 부위="손" if li < 2 else "발",
                             도착_홀드=dh[0] / torso, 도착_볼륨=dv[0] / torso,
                             출발_홀드=dh[1] / torso, 출발_볼륨=dv[1] / torso,
                             우연_홀드=np.median(dh[2:]) / torso, 우연_가까움=np.mean(np.minimum(dh[2:], dv[2:]) < TOUCH * torso),
                             이동=np.linalg.norm(arr - p0) / torso, 같은색=same))
    R = pd.DataFrame(rows)
    R["도착_가까움"] = np.minimum(R.도착_홀드, R.도착_볼륨) < TOUCH
    R["도착_홀드만"] = R.도착_홀드 < TOUCH
    R["출발_가까움"] = np.minimum(R.출발_홀드, R.출발_볼륨) < TOUCH
    return R


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    maps = pickle.load(open(ROOT / "out" / "hold_maps" / "maps.pkl", "rb"))  # build_hold_maps.py가 이 컴퓨터에서 만든 파일
    R = arrival_rows(maps)
    lines = ["손·발 떼고 1초 안에 다시 멈춘 사건. 거리는 몸통 길이 단위. '가까움' = 홀드 가운데나 볼륨 외곽선이 몸통 0.25배 안 (hold_features 의 '닿음' 기준)",
             "우연 = 같은 도착 자리를 몸통 0.5~1배 아무 방향으로 옮긴 점에서 잰 것 (맵이 빽빽해서 그냥 가까운 정도)", ""]
    for (src, part), x in R.groupby(["출처", "부위"]):
        sc = x.같은색.dropna()
        lines.append(f"[{src} 맵, {part}] 사건 {len(x)}개, 영상 {x.영상.nunique()}개, 이동 가운데 {x.이동.median():.2f}")
        lines.append(f"  도착 자리 가까움 {x.도착_가까움.mean():.0%} (홀드만 {x.도착_홀드만.mean():.0%}) | 우연 {x.우연_가까움.mean():.0%} | 떼기 전 자리 가까움 {x.출발_가까움.mean():.0%}")
        lines.append(f"  가장 가까운 홀드까지 가운데: 도착 {x.도착_홀드.median():.2f}, 우연 {x.우연_홀드.median():.2f}, 떼기 전 {x.출발_홀드.median():.2f}")
        lines.append(f"  도착 자리 가장 가까운 홀드가 추정 문제 색과 같은 색: {sc.mean():.0%} ({len(sc)}개 중, 문제 색 모르는 사건 {x.같은색.isna().sum()}개)")
        lines.append(f"  └ 그중 도착 자리 가까움(0.25 안)만: {x[x.도착_홀드만].같은색.dropna().mean():.0%}")
        lines.append("")
    per = R.groupby(["출처", "영상"]).도착_가까움.agg(["mean", "size"]).reset_index()
    lines.append("영상별 도착 자리 가까움 (사건 5개 이상, 낮은 순 10개)")
    for _, x in per[per["size"] >= 5].sort_values("mean").head(10).iterrows():
        lines.append(f"  {x.영상} ({x.출처}): {x['mean']:.0%} / {int(x['size'])}개")
    txt = "\n".join(lines)
    (ROOT / "out" / "train13" / "check_arrival.txt").write_text(txt, encoding="utf-8")
    R.to_csv(ROOT / "out" / "train13" / "check_arrival.csv", index=False, encoding="utf-8-sig")
    print(txt)


if __name__ == "__main__":
    main()
