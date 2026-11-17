"""8단계: 학습 데이터 만들기 — 시간 조각(run)과 창 목록 (11/04, 11/05 메우기·창 조건 바꿈)

영상마다 (split CSV에서 '안씀'이 아니고 7단계 좌표가 있는 영상)
1. 쓸 프레임: 6단계 'seg' 조각 안에서, 쓸 수 있는 라벨 행(학습검증·평가A·평가B)이 덮는 프레임
   - 라벨 사이 0.5초 안 틈(6단계에서 이어 뽑음)은 앞뒤 행이 둘 다 쓸 수 있을 때만 씀
   - '학습제외(실패구간)' 행과 'gap' 조각은 안 씀 (9단계 ③)
2. 조각 경계 = 시간이 끊기는 곳만: 쓸 프레임이 아님 + 프레임 번호가 끊김
   (11/05: 7단계 valid=False 장은 경계가 아님. 시간은 이어져 있고 그 장 좌표만 못 믿는 것)
3. 짧은 구멍 메우기 (11/05): valid=False가 1~3장이고 앞뒤가 같은 조각의 valid 장이면
   관절마다 앞뒤 좌표를 직선으로 이어 메우고 filled 표시. 메우지 못한 valid=False 장(4장 이상, 조각 끝에 붙은 구멍)은 좌표를 NaN으로
4. 창: 입력 끝 e마다 (e-30 ~ e+30이 한 조각 안)
   - 입력 31장(e-30 ~ e)이 모두 valid이거나 메운 장
   - 정답 3·8·15·30장 뒤 중 정답으로 쓸 수 있는 장(valid, 메운 장은 아님)이 하나 이상.
     못 쓰는 정답은 정답ok 열이 False → 학습·채점에서 그 정답만 뺀다 (window_data.target_ok)
   - 정답 사이 장은 안 따짐 (모델이 안 보는 장)
5. 귀 2점은 6단계 133점에서 가져오고, 7단계가 몸 전체 좌우를 바꾼 프레임은 귀도 바꿈

결과: out/windows/
  frames.npz  모든 조각을 이어 붙인 좌표 kp (N,25,2, 원본 픽셀, 못 쓰는 장은 NaN)·score·valid(정답으로 쓸 수 있나)·filled·run·frame
  runs.csv    조각마다 영상·split·카메라 방향·시작 위치·길이·메운 장·못 쓰는 장
  windows.csv 창마다 조각·입력 끝 위치(e, frames.npz 안 번호)·영상·split·fold·카메라 방향·구간 종류·입력에 든 메운 장 수·정답ok 4개·실패까지_초
  count.txt   창 수 (split·카메라 방향별), 빠지는 정답 비율
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from window_data import N_IN, OFFSETS  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "out" / "windows"
# 관절이 크게 틀려서 창을 안 만드는 영상 (split CSV는 3D 팀과 같이 쓰는 거라 안 바꾸고 여기서만 뺌)
POSE_BAD = {
    "IMG_7069": "멀리 작게 찍혀 사람 상자가 몸의 2배 → 다리를 바닥까지 늘려 찍은 프레임이 valid로 남음 (11/04 그림 확인, 카메라 방향도 애매)",
}
MAX_HOLE = 3
JOIN_SEC = 0.5
HORIZON = max(OFFSETS)
ANS = [f"정답ok_{k}" for k in OFFSETS]


def usable_rows(sp):
    return ~sp.split.str.startswith("안씀") & ~sp.split.str.startswith("학습제외")


def frame_labels(z, rows):
    """npz 프레임마다 (쓸 수 있나, split, 구간 종류). rows: 이 영상의 라벨 행 전부"""
    frame, piece = z["frame"], z["piece"]
    seg = {p["piece"] for p in json.loads(str(z["pieces"])) if p["kind"] == "seg"}
    rows = rows.sort_values("start_frame").reset_index(drop=True)
    cov = np.full(len(frame), -1)
    for i, r in rows.iterrows():
        cov[(frame >= r.start_frame) & (frame <= r.end_frame)] = i
    ok_row = usable_rows(rows).to_numpy()
    use = np.zeros(len(frame), bool)
    split = np.full(len(frame), "", object)
    kind = np.full(len(frame), "", object)
    covered = cov >= 0
    use[covered] = ok_row[cov[covered]]
    split[covered] = rows.split.to_numpy()[cov[covered]]
    kind[covered] = rows.seg_type.to_numpy()[cov[covered]]
    # 라벨 사이 0.5초 안 틈: 같은 seg 조각 안이고 앞뒤 행이 둘 다 쓸 수 있으면 앞 행을 따라감
    for i in np.flatnonzero(~covered & np.isin(piece, list(seg))):
        before = cov[:i][(cov[:i] >= 0) & (piece[:i] == piece[i])]
        after = cov[i + 1:][(cov[i + 1:] >= 0) & (piece[i + 1:] == piece[i])]
        if len(before) and len(after) and ok_row[before[-1]] and ok_row[after[0]]:
            use[i], split[i], kind[i] = True, rows.split[before[-1]], rows.seg_type[before[-1]]
    use &= np.isin(piece, list(seg))
    return use, split, kind


def ears_of(z, raw):
    rk, rs = raw["kps"], raw["scores"]
    ears, ear_s = rk[:, [3, 4]].astype(np.float32), rs[:, [3, 4]].astype(np.float32)
    swapped = np.all(np.isclose(z["kp"][:, 1], rk[:, 6]), axis=1) & ~np.all(np.isclose(z["kp"][:, 1], rk[:, 5]), axis=1)
    ears[swapped], ear_s[swapped] = ears[swapped][:, ::-1], ear_s[swapped][:, ::-1]
    return ears, ear_s


def time_runs(use, piece, frame, step):
    """쓸 프레임 중 시간이 안 끊기는 덩어리 (같은 piece, 프레임 번호 이어짐). valid는 안 봄"""
    runs, start = [], None
    for i in range(len(use) + 1):
        cont = (i < len(use) and use[i] and start is not None and piece[i] == piece[i - 1]
                and frame[i] - frame[i - 1] == step)
        if start is not None and not cont:
            runs.append((start, i))
            start = None
        if i < len(use) and use[i] and start is None:
            start = i
    return runs


def holes(valid):
    """조각 안 valid=False 덩어리 중 메울 것: 1~3장이고 앞뒤가 valid"""
    fill = np.zeros(len(valid), bool)
    i = 0
    while i < len(valid):
        if valid[i]:
            i += 1
            continue
        j = i
        while j < len(valid) and not valid[j]:
            j += 1
        if j - i <= MAX_HOLE and i > 0 and j < len(valid):
            fill[i:j] = True
        i = j
    return fill


def fill_line(kp, valid, fill):
    """메울 장을 앞뒤 valid 장 사이 직선으로, 못 쓰는 장은 NaN으로"""
    kp = kp.copy()
    for i in np.flatnonzero(fill):
        lo, hi = i - 1, i + 1
        while not valid[lo]:
            lo -= 1
        while not valid[hi]:
            hi += 1
        w = (i - lo) / (hi - lo)
        kp[i] = (1 - w) * kp[lo] + w * kp[hi]
    kp[~(valid | fill)] = np.nan
    return kp


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    sp = pd.read_csv(ROOT / "doljabi_label_result_split.csv")
    sp["stem"] = sp.file_name.map(lambda n: Path(n).stem)
    vids = sorted(set(sp[usable_rows(sp)].stem))
    kps, scs, valids, fills, run_ids, frames = [], [], [], [], [], []
    runs, wins, missing = [], [], []
    base = 0
    for v in vids:
        f = ROOT / "out" / "pose_clean" / f"{v}.npz"
        if not f.exists() or v in POSE_BAD:
            missing.append(v)
            continue
        z = np.load(f)
        raw = np.load(ROOT / "out" / "pose_rtmw" / f.name)
        rows = sp[sp.stem == v]
        use, split, kind = frame_labels(z, rows)
        step, fps = int(z["step"]), float(z["fps"])
        ears, ear_s = ears_of(z, raw)
        kp = np.concatenate([z["kp"].astype(np.float32), ears], axis=1)
        sc = np.concatenate([z["score"].astype(np.float32), ear_s], axis=1)
        fails = rows[rows.seg_type == "fail"][["start_frame", "end_frame"]].to_numpy()
        for a, b in time_runs(use, z["piece"], z["frame"], step):
            vv = z["valid"][a:b]
            fill = holes(vv)
            ok = vv | fill
            rid = len(runs)
            n = b - a
            runs.append(dict(run=rid, 영상=v, split=split[a], view=str(z["view"]), start=base, length=n,
                             frame_start=int(z["frame"][a]), frame_end=int(z["frame"][b - 1]),
                             메운장=int(fill.sum()), 못쓰는장=int((~ok).sum())))
            kps.append(fill_line(kp[a:b], vv, fill))
            scs.append(sc[a:b])
            valids.append(vv)
            fills.append(fill)
            run_ids.append(np.full(n, rid))
            frames.append(z["frame"][a:b])
            c_bad = np.concatenate([[0], np.cumsum(~ok)])
            c_fill = np.concatenate([[0], np.cumsum(fill)])
            for e in range(N_IN, n - HORIZON):
                if c_bad[e + 1] - c_bad[e - N_IN] > 0:  # 입력 31장 중 못 쓰는 장
                    continue
                ans = vv[[e + k for k in OFFSETS]]
                if not ans.any():
                    continue
                fe = int(z["frame"][a + e])
                cur = fails[(fails[:, 0] <= fe) & (fails[:, 1] >= fe)]
                nxt = fails[fails[:, 0] > fe]
                to_fail = ((cur[0, 0] if len(cur) else nxt[:, 0].min()) - fe) / fps if (len(cur) or len(nxt)) else np.nan
                n_fill = int(c_fill[e + 1] - c_fill[e - N_IN])
                wins.append((rid, base + e, v, split[a + e], str(z["view"]), kind[a + e], fe, n_fill, n_fill > 0, *ans,
                             round(float(to_fail), 3) if np.isfinite(to_fail) else np.nan))
            base += n
    w = pd.DataFrame(wins, columns=["run", "e", "영상", "split", "view", "구간", "frame_e", "입력_메운장", "메움", *ANS, "실패까지_초"])
    w["fold"] = w.split.str.extract(r"학습검증(\d)")[0].astype(float)
    np.savez_compressed(OUT / "frames.npz", kp=np.concatenate(kps), score=np.concatenate(scs).astype(np.float16),
                        valid=np.concatenate(valids), filled=np.concatenate(fills), run=np.concatenate(run_ids),
                        frame=np.concatenate(frames), offsets=np.array(OFFSETS), n_in=N_IN)
    r = pd.DataFrame(runs)
    r.to_csv(OUT / "runs.csv", index=False, encoding="utf-8-sig")
    w.to_csv(OUT / "windows.csv", index=False, encoding="utf-8-sig")
    w["묶음"] = w.split.str.replace(r"학습검증\d", "학습검증", regex=True)
    out = [f"영상 {r.영상.nunique()}개 (빠진 영상 {missing}: 좌표 없음 또는 POSE_BAD), 시간 조각 {len(r)}개, 쓸 프레임 {r.length.sum()}장 "
           f"(메운 장 {int(r.메운장.sum())}, 못 쓰는 장 {int(r.못쓰는장.sum())})", f"창 (입력 끝마다 하나, 겹침): {len(w)}", ""]
    for name, g in [("전체", w), ("정면만", w[w.view == "정면"])]:
        t = g.groupby("묶음").agg(창=("e", "size"), 입력에_메운장_든_창=("메움", "sum"), 영상=("영상", "nunique"))
        for c, k in zip(ANS, OFFSETS):
            t[f"빠지는정답_{k}장뒤"] = g.groupby("묶음")[c].apply(lambda s: f"{1 - s.mean():.1%}")
        out += [f"== {name}", t.to_string(), ""]
    fold = w[w.view == "정면"].groupby("fold").agg(창=("e", "size"), 영상=("영상", "nunique"))
    out += ["== 정면만, 검증 조각별", fold.to_string(), ""]
    short = r[r.length <= N_IN + HORIZON]
    out += [f"== 61장보다 짧아 창이 없는 조각 {len(short)}개, 프레임 {short.length.sum()}장 (쓸 프레임의 {short.length.sum() / r.length.sum():.1%})"]
    (OUT / "count.txt").write_text("\n".join(out), encoding="utf-8")
    print("\n".join(out))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
