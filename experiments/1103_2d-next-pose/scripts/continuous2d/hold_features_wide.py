"""13단계: 넓힌 홀드 특징 + 가짜 맵 대조군 (11/11)

hold_features.py 와 다른 점
- 후보 = 손 닿는 범위(몸통 3배) 안 홀드·볼륨을 색 상관없이 가까운 순 24개 (같은 색만 고르지 않음).
  11/11 점검 A에서 도착한 홀드가 추정 문제 색과 같은 색인 경우가 절반 남짓이라, 색으로 거르면 정답 홀드가 자주 빠짐
- 후보마다 9개: dx, dy, 거리, 크기, 볼륨인가, ΔE÷50, 같은 색인가(ΔE<20), 문제 색을 알았나, valid
- 순서에 의미 없음 → train_hold2.py 의 '홀드마다 같은 작은 신경망' 으로 넣음
--fake: 이 영상 맵 대신 **다른 벽(같은벽 묶음이 다른 영상)의 진짜 맵**을 이 영상 홀드들이 차지하는 네모 칸에 맞춰 옮겨 넣음.
  홀드 수·크기·색·배치 모양은 진짜 벽 같지만 이 영상과는 상관없음. 진짜 맵이 가짜 맵보다 나아야 '홀드 정보'가 도움이 된 것
  문제 색 추정도 같은 방식으로 가짜 맵 위에서 함

--oracle color: 문제 색을 그 조각 **전체**(미래 포함)에서 멈춘 손발이 닿은 홀드로 정함 → '문제 색을 정답으로 안다'의 상한 (반칙)
--oracle route: 문제 색은 과거만으로 그대로, 후보마다 '이 조각에서 언젠가 손발이 닿은 홀드인가' 표시를 더함 (값 10개)
                → '지금 타는 문제의 홀드 목록을 안다'에 가까운 가장 센 상한 (반칙, 다음에 잡을 홀드도 표시됨)

결과: out/hold_maps/hold_feat_wide[_fake|_orcolor|_orroute].npz  feat (N,4,24,9 또는 10), has_map (N,), src (N,)
실행: .venv\\Scripts\\python.exe scripts\\continuous2d\\hold_features_wide.py [--fake] [--oracle color|route]
"""
import argparse
import pickle
import sys
import zlib
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from hold_features import DE_MAX, LIMBS, REACH, STILL, TOUCH, dense, touch_points, wmedian  # noqa: E402
from window_data import N_IN, torso_len  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "out" / "hold_maps"
K, F = 24, 9


def fake_map(stem, maps, wall):
    """다른 같은벽 묶음의 진짜 맵을 이 맵의 홀드 네모 칸에 맞춰 옮김 (영상마다 고정 시드)"""
    m = maps[stem]
    rng = np.random.default_rng(zlib.crc32(stem.encode()))
    others = [s for s in maps if s != stem and s in wall.index and stem in wall.index and wall[s] != wall[stem]]
    o = maps[others[rng.integers(len(others))]]
    lo, hi = m["center"].min(0), m["center"].max(0)
    olo, ohi = o["center"].min(0), o["center"].max(0)
    sc = (hi - lo) / np.maximum(ohi - olo, 1)
    tf = lambda p: (p - olo) * sc + lo  # noqa: E731
    return dict(kind=o["kind"], center=tf(o["center"]).astype(np.float32), lab=o["lab"],
                size=o["size"] * float(np.sqrt(sc[0] * sc[1])), poly=[tf(p).astype(np.float32) for p in o["poly"]])


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--fake", action="store_true")
    ap.add_argument("--oracle", choices=["none", "color", "route"], default="none")
    a = ap.parse_args()
    nf = F + (a.oracle == "route")
    maps = pickle.load(open(OUT / "maps.pkl", "rb"))  # build_hold_maps.py가 이 컴퓨터에서 만든 파일만 읽음
    wall = pd.read_csv(ROOT / "out" / "wall_groups" / "벽_묶음.csv", encoding="utf-8-sig").set_index("영상")["같은벽"]
    d = np.load(ROOT / "out" / "train10" / "front_trainval.npz")
    kp_all = np.load(ROOT / "out" / "windows" / "frames.npz")["kp"]
    runs = pd.read_csv(ROOT / "out" / "windows" / "runs.csv")
    n = len(d["e"])
    vids = [Path(str(v)).stem for v in d["vids"]]
    stem_of = np.array([vids[i] for i in d["vid"]])
    feat = np.zeros((n, 4, K, nf), np.float32)
    has_map = np.zeros(n, bool)
    src = np.array([""] * n, dtype=object)
    for run in np.unique(d["run"]):
        rows = np.flatnonzero(d["run"] == run)
        stem = stem_of[rows[0]]
        if stem not in maps:
            continue
        m = fake_map(stem, maps, wall) if a.fake else maps[stem]
        hold, vol = np.flatnonzero(m["kind"] == 0), np.flatnonzero(m["kind"] == 1)
        hc, hlab = m["center"][hold], m["lab"][hold]
        vpts = [dense(m["poly"][i]) for i in vol]
        vcut = np.cumsum([len(p) for p in vpts])[:-1] if vpts else []
        vall = np.concatenate(vpts) if vpts else np.zeros((0, 2), np.float32)
        r = runs.loc[runs.run == run].iloc[0]
        s0, L = int(r.start), int(r.length)
        kp = kp_all[s0:s0 + L].astype(np.float32)
        tor = float(np.nanmedian(torso_len(kp)))
        tp = touch_points(kp)
        still = np.zeros((L, 4), bool)
        if L >= 9:
            win = np.lib.stride_tricks.sliding_window_view(tp, 9, axis=0)
            still[8:] = np.linalg.norm(win - win.mean(-1, keepdims=True), axis=2).max(-1) < STILL * tor
        cnt = np.zeros((L, len(hold)), np.float32)
        if len(hold):
            dist = np.linalg.norm(tp[:, :, None] - hc[None, None], axis=-1)
            near = np.nanargmin(np.where(np.isnan(dist), np.inf, dist), -1)
            ok = still & (np.take_along_axis(dist, near[..., None], -1)[..., 0] < TOUCH * tor)
            for limb in range(4):
                tt = np.flatnonzero(ok[:, limb])
                np.add.at(cnt, (tt, near[tt, limb]), 1)
        cum = np.cumsum(cnt, 0)
        touched = np.r_[cnt.sum(0) > 0, np.zeros(len(vol), bool)]  # 이 조각에서 언젠가 닿은 홀드 (볼륨은 안 셈)
        size_all = np.concatenate([m["size"][hold], m["size"][vol]])
        isv = np.r_[np.zeros(len(hold)), np.ones(len(vol))]
        for i in rows:
            e = int(d["e"][i]) - s0
            x = kp[e - N_IN:e + 1]
            torso = float(np.median(torso_len(x[1:])))
            limb = kp[e, LIMBS]
            ref = None
            w = cum[-1] if a.oracle == "color" else cum[e]
            if len(hold) and w.sum() > 0:
                ref = np.array([wmedian(hlab[:, c], w) for c in range(3)])
            elif len(hold):
                hp = touch_points(kp[e:e + 1])[0, :2]
                dd = np.linalg.norm(hp[:, None] - hc[None], axis=-1)
                j = dd.argmin(1)
                if (dd[[0, 1], j] < 0.4 * torso).any():
                    ref = np.median(hlab[j[dd[[0, 1], j] < 0.4 * torso]], 0)
            de_h = np.linalg.norm(hlab - ref, axis=1) if ref is not None else np.zeros(len(hold))
            de = np.r_[de_h, np.zeros(len(vol))]
            same = np.r_[de_h < DE_MAX if ref is not None else np.zeros(len(hold), bool), np.zeros(len(vol), bool)]
            for li in range(4):
                p = limb[li]
                xy, dist = [hc], [np.linalg.norm(hc - p, axis=1)]
                if len(vol):
                    dv = np.linalg.norm(vall - p, axis=1)
                    jj = [seg[dv[seg].argmin()] for seg in np.split(np.arange(len(vall)), vcut)]
                    xy.append(vall[jj])
                    dist.append(dv[jj])
                xy = np.concatenate(xy)
                dist = np.concatenate(dist) / torso
                order = [j for j in np.argsort(dist) if dist[j] < REACH][:K]
                for k, j in enumerate(order):
                    dx, dy = (xy[j] - p) / torso
                    row = [dx, dy, dist[j], size_all[j] / torso, isv[j], de[j] / 50, float(same[j]), float(ref is not None)]
                    if a.oracle == "route":
                        row.append(float(touched[j]))
                    feat[i, li, k] = row + [1.0]
            has_map[i] = True
            src[i] = maps[stem]["src"][:2]
        print(f"{stem} run {run}: 창 {len(rows)}", flush=True)
    name = "hold_feat_wide" + ("_fake" if a.fake else "") + ({"color": "_orcolor", "route": "_orroute"}.get(a.oracle, "")) + ".npz"
    np.savez_compressed(OUT / name, feat=feat, has_map=has_map, src=src.astype(str))
    fm = feat[has_map]
    v = fm[..., -1].sum(-1)
    print(f"{name}: 맵 있는 창 {has_map.sum()}, 손발마다 후보 수 가운데 {np.median(v):.0f}, 24개 꽉 찬 비율 {np.mean(v == K):.0%}")
    print(f"  손발마다 후보 중 '문제 색과 같은 색' 가운데 {np.median(fm[..., 6].sum(-1)):.0f}개"
          + (f", '이 조각에서 닿은 홀드' 가운데 {np.median(fm[..., 8].sum(-1)):.0f}개" if a.oracle == "route" else ""))


if __name__ == "__main__":
    main()
