"""8단계 검사: 학습·검증·평가 나눔에 새는 곳이 없나 (11/04)

1. 그룹 하나가 여러 자리(학습검증 조각·평가 A)에 걸치지 않나 (같은 날·같은 문제가 학습과 평가에 같이 있으면 답을 보고 푸는 셈)
2. 평가 B(실패 영상)가 학습·평가 A 그룹과 같은 그룹인지 (평가 B는 그룹과 상관없이 정해서 생길 수 있음 → 얼마나인지 센다)
3. 창 목록(windows.csv)의 split이 영상의 split CSV 값과 같나, 영상 하나가 두 자리에 들어가지 않나
4. 학습제외(실패구간) 행의 프레임이 창에 안 들어갔나 (build_windows 검사와 같은 것, 다시 확인)
5. 이름이 비슷한 영상(예: _1 붙은 사본)이 다른 자리에 가 있지 않나

결과: out/windows/split_check.txt
"""
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "out" / "windows"


def main():
    sp = pd.read_csv(ROOT / "doljabi_label_result_split.csv")
    sp["stem"] = sp.file_name.map(lambda n: Path(n).stem)
    tab = pd.read_csv(ROOT / "나눔표.csv")
    w = pd.read_csv(OUT / "windows.csv")
    F = np.load(OUT / "frames.npz")
    out, bad = [], 0
    v2g = {Path(f.strip()).stem: g for g, files in zip(tab.group, tab.files) for f in str(files).split(", ")}
    vsplit = sp[~sp.split.str.startswith("학습제외")].groupby("stem").split.agg(lambda s: sorted(set(s)))
    multi = vsplit[vsplit.map(len) > 1]
    out.append(f"1) 영상 하나에 split이 둘 이상 (학습제외 행 빼고): {len(multi)}개 {multi.to_dict()}")
    bad += len(multi)
    vs = vsplit.map(lambda s: s[0])
    use = vs[~vs.str.startswith("안씀")]
    g = pd.DataFrame({"split": use, "group": use.index.map(v2g)})
    no_g = g[g.group.isna()]
    out.append(f"   나눔표에 그룹이 없는 영상: {len(no_g)}개 {list(no_g.index)}")
    bad += len(no_g)
    ab = g[g.split != "평가B"].groupby("group").split.agg(lambda s: sorted(set(s)))
    cross = ab[ab.map(len) > 1]
    out.append(f"2) 학습검증 조각·평가 A가 섞인 그룹: {len(cross)}개 {cross.to_dict()}")
    bad += len(cross)
    b = g[g.split == "평가B"]
    shared = b[b.group.isin(ab.index)]
    out.append(f"3) 평가 B 영상 {len(b)}개 중 학습검증·평가 A 영상과 같은 그룹: {len(shared)}개 "
               f"(그룹 자리: {shared.group.map(lambda x: ab[x][0]).value_counts().to_dict()})")
    wv = w.groupby("영상").split.agg(lambda s: sorted(set(s)))
    wmulti = wv[wv.map(len) > 1]
    out.append(f"4) 창 목록에서 영상 하나가 두 자리: {len(wmulti)}개")
    bad += len(wmulti)
    mism = [v for v, s in wv.items() if s[0] != vs.get(v)]
    out.append(f"5) 창 split ≠ split CSV: {len(mism)}개 {mism}")
    bad += len(mism)
    fold_ok = w.dropna(subset=["fold"]).groupby("영상").fold.nunique().max()
    out.append(f"6) 영상 하나의 창이 검증 조각 둘 이상: {'없음' if fold_ok == 1 else '있음'}")
    bad += int(fold_ok != 1)
    runs = pd.read_csv(OUT / "runs.csv")
    n_ex = 0
    for r in runs.itertuples():
        fr = F["frame"][r.start:r.start + r.length]
        for x in sp[(sp.stem == r.영상) & sp.split.str.startswith("학습제외")].itertuples():
            n_ex += int(((fr >= x.start_frame) & (fr <= x.end_frame)).sum())
    out.append(f"7) 창 조각에 든 학습제외(실패구간) 프레임: {n_ex}")
    bad += n_ex
    # 이름 끝의 _1, (1), _talkv 등을 뗀 이름이 같은데 자리가 다른 영상
    base = use.index.map(lambda s: re.sub(r"(_\d|\s*\(\d\))$", "", s))
    gb = pd.DataFrame({"split": use.values, "base": base}, index=use.index)
    gb["자리"] = gb.split.where(gb.split == "평가B", gb.split.str.replace(r"\d$", "", regex=True))
    sim = gb.groupby("base").filter(lambda d: len(d) > 1 and d.split.nunique() > 1)
    out.append(f"8) 이름이 비슷한데 자리가 다른 영상: {len(sim)}개 {sim.split.to_dict() if len(sim) else ''}")
    cnt = w.groupby(w.split.str.replace(r"\d$", "", regex=True)).영상.nunique().to_dict()
    out += ["", f"창이 있는 영상 수: {cnt}", f"문제 {bad}건" + (" → 새는 곳 없음" if bad == 0 else " → 확인 필요")]
    (OUT / "split_check.txt").write_text("\n".join(out), encoding="utf-8")
    print("\n".join(out))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
