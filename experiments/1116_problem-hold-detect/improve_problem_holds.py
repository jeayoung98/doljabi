"""문제 홀드 자동 검출 개선 시도 (11/20). 483 평가(eval_problem_holds.py)와 같은 영상 53개·같은 채점으로 고르는 규칙만 바꿔 본다.

하는 것
  1. 기준 재현: 483 최종 규칙(출발 홀드 색, 색상각 20°, 무채색은 밝기 25 안, 볼륨 포함) = 78.2 / 37.1 이 나오는지
  2. 틀린 것 자동 분류: 출발 홀드가 맞았나, 잘못 고른 홀드(오답)의 색 차이·출발 홀드와 가로 거리, 놓친 홀드의 이유
  3. 바꿔 볼 규칙
     색 기준   색상각(HUE), 무채색 경계 채도(CMIN), 무채색 밝기 차(LMAX), 무채색끼리 채도 차(CDIFF)
     벽마다 색 묶기(ADAPT)  그 벽 홀드들의 색상각 차이를 정렬해 가장 크게 벌어지는 곳에서 자름(8~35° 안)
     거리(XMAX) 출발 홀드 가운데에서 가로로 화면 높이의 XMAX 배 넘게 떨어진 홀드는 뺌(옆 벽·옆 문제)
  4. 촬영 묶음 2겹: 한 겹에서 F1 이 가장 좋은 설정을 고르고 다른 겹에서 잼(양쪽 다). 같은 53개로 고르고 재는 낙관을 막는다
결과: 같은 폴더 '문제 홀드 성능 기록.md' 2~7차시. main = 2~4차시, corridor_report = 5차시, stature_report = 6차시, majority_report = 7차시
실행: 서버 climb-exp 환경. eval_problem_holds.py 를 eph 모듈로 읽은 상태에서 main(eph) (11/20 은 JupyterLab 커널에서
  ~/climb-exp/.venv/bin/python 으로 표준입력 실행, 서버에 파일을 남기지 않음). 입력 경로는 eval_problem_holds.py 기본값과 같다.
"""
import itertools
import json
import math
import sys
from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np


def lch(c):
    L, a, b = c[0] * 100 / 255, c[1] - 128, c[2] - 128
    return (L, math.hypot(a, b), math.degrees(math.atan2(b, a)))


def hue_d(x, y):
    return abs((x - y + 180) % 360 - 180)


def load(eph):
    H = eph.HOME
    args = NS(code=str(H / "dolj/climb-exp-nm"), data=str(H / "dolj/climb-exp-nm/data/processed_lab_rtmw_occ_segvol"),
              labels=str(H / "dolj/lab_labels.csv"), team=str(H / "dolj/team_cross/run"), t1_videos=str(H / "label_pose/videos"),
              raw_videos=[str(H / "dolj/videos_lab_raw"), str(H / "dolj/videos_lab")],
              auto=str(H / "dolj/team_auto_colour/run/holds_route.json"))
    for p in (args.code + "/src", args.code + "/scripts"):
        if p not in sys.path:
            sys.path.insert(0, p)
    from climbexp.config import load_config
    from nextmove_goal import hand_samples, read_labels
    from route_feet import Wall, observed, segments_of
    from route_plan import volumes_of
    team = Path(args.team)
    T = json.loads((team / "holds_route.json").read_text(encoding="utf-8"))
    TR = json.loads((team / "holds_route_regions.json").read_text(encoding="utf-8"))
    rows = [(v, a) for v, a in eph.pair_videos(args, T, TR) if T[v].get("done") is True]
    out_dir = Path(load_config(Path(args.data) / "config.yaml")["paths"]["output_dir"])
    labels = read_labels(Path(args.labels))
    _, holds, lab, _, _ = hand_samples(out_dir, labels)
    d = np.load(out_dir / "_nextmove" / "samples.npz")
    group = {}
    for v, g in zip(d["video"], d["group"]):
        group.setdefault(str(v), str(g))
    R = {}
    for v, a in rows:
        b = out_dir / a
        meta = json.loads((b / "meta.json").read_text(encoding="utf-8"))
        W, Hh = meta["width"], meta["height"]
        segs = segments_of(out_dir, a, labels)
        w = Wall(holds[a], lab.get(a, {}))
        st = observed(out_dir, a, w, segs)[0]
        start = (w.ids[st[0]], w.ids[st[1]])
        hn = eph.outlines(b)
        idx = {h["id"]: i for i, h in enumerate(hn)}
        cen = {}
        for h in hn:
            P = np.array(h["P"])
            cen[h["id"]] = (P[:, 0].mean() * W / Hh, P[:, 1].mean())  # 화면 높이 단위
        clicked, und = eph.human_holds(T[v]["holds"], hn)
        col = lab.get(a, {})
        R[a] = NS(a=a, v=v, g=group.get(a), c=(T[v].get("color") or "").strip(), hv=holds[a], start=start,
                  lc={k: lch(col[k]) for k in holds[a] if k in col}, vol=volumes_of(b), idx=idx, cen=cen,
                  clicked=clicked, und=len(und), n=len(hn))
    return R


def same(x, r, p):
    if x[1] >= p["cmin"] and r[1] >= p["cmin"]:
        return hue_d(x[2], r[2]) <= p["thr"]
    if x[1] < p["cmin"] and r[1] < p["cmin"]:
        if abs(x[0] - r[0]) > p["lmax"]:
            return False
        return p["cdiff"] is None or abs(x[1] - r[1]) <= p["cdiff"]
    return False


def adapt_thr(rec, refs, p):
    """그 벽의 유채색 홀드 색상각 차이(가까운 기준까지)를 정렬해 8~35° 안에서 다음 값과 가장 크게 벌어지는 곳."""
    cr = [r for r in refs if r[1] >= p["cmin"]]
    if not cr:
        return p["hue"]
    ds = sorted(min(hue_d(x[2], r[2]) for r in cr) for x in rec.lc.values() if x[1] >= p["cmin"])
    best, thr = -1, p["hue"]
    for i in range(len(ds) - 1):
        if 8 <= ds[i] <= 35 and ds[i + 1] - ds[i] > best:
            best, thr = ds[i + 1] - ds[i], ds[i]
    return thr


def select(rec, p):
    refs = [rec.lc[h] for h in rec.start if h in rec.lc]
    q = dict(p, thr=p["hue"])
    if p["adapt"]:
        q["thr"] = adapt_thr(rec, refs, q)
    agree = [r for i, r in enumerate(refs) if any(same(r, o, q) for j, o in enumerate(refs) if j != i)]
    refs = agree or refs
    keep = {k for k in rec.hv if k in rec.lc and refs and any(same(rec.lc[k], r, q) for r in refs)}
    if p["xmax"] is not None:
        sc = [rec.cen[str(h)] for h in rec.start if str(h) in rec.cen]
        if sc:
            sx = sum(c[0] for c in sc) / len(sc)
            keep = {k for k in keep if str(k) in rec.cen and abs(rec.cen[str(k)][0] - sx) <= p["xmax"]}
    keep |= set(rec.start)
    keep |= {v for v, on in rec.vol.items() if v in rec.hv and on & keep}
    return {rec.idx[str(k)] for k in keep if str(k) in rec.idx}


def score(R, vids, p):
    h = f = s = 0
    for a in vids:
        r = R[a]
        S = select(r, p)
        h += len(r.clicked) + r.und
        f += len(r.clicked & S)
        s += len(S)
    rr, pp = (f / h if h else 0), (f / s if s else 0)
    return rr, pp, (2 * rr * pp / (rr + pp) if rr + pp else 0), s / max(len(vids), 1)


BASE = dict(hue=20.0, cmin=12.0, lmax=25.0, cdiff=None, adapt=False, xmax=None)


def fam_grid(name):
    G = []
    hues, cmins, lmaxs, cdiffs = (12.0, 15.0, 20.0, 25.0, 30.0), (8.0, 10.0, 12.0, 15.0, 18.0), (10.0, 15.0, 20.0, 25.0), (None, 4.0, 6.0)
    xm = (None, 0.3, 0.45, 0.6, 0.8, 1.0)
    if name == "색 기준":
        for h, c, l, cd in itertools.product(hues, cmins, lmaxs, cdiffs):
            G.append(dict(BASE, hue=h, cmin=c, lmax=l, cdiff=cd))
    elif name == "벽마다 색 묶기":
        for c, l, cd in itertools.product(cmins, lmaxs, cdiffs):
            G.append(dict(BASE, adapt=True, cmin=c, lmax=l, cdiff=cd))
    elif name == "거리":
        for x in xm:
            G.append(dict(BASE, xmax=x))
    elif name == "전부":
        for h, c, l, cd, ad, x in itertools.product(hues, cmins, lmaxs, cdiffs, (False, True), xm):
            if ad and h != 20.0:
                continue
            G.append(dict(BASE, hue=h, cmin=c, lmax=l, cdiff=cd, adapt=ad, xmax=x))
    return G


def pct(x):
    return f"{x * 100:.1f}"


def main(eph):
    R = load(eph)
    vids = list(R)
    gs = sorted(set(R[a].g for a in vids), key=lambda g: "null" if g is None else g)
    fold = {g: i % 2 for i, g in enumerate(gs)}
    F = [[a for a in vids if fold[R[a].g] == f] for f in (0, 1)]
    tot_h = sum(len(R[a].clicked) + R[a].und for a in vids)
    und = sum(R[a].und for a in vids)
    r, p, f1, n = score(R, vids, BASE)
    print(f"영상 {len(vids)}개, 사람 홀드 {tot_h}개 (그중 돌잡이가 외곽선을 못 찾은 것 {und}개 → 재현율 상한 {pct(1 - und / tot_h)})")
    print(f"기준(483 최종) 재현율 {pct(r)} / 정밀도 {pct(p)} / F1 {pct(f1)}, 영상당 목록 {n:.1f}")

    # ---- 틀린 것 자동 분류 (기준 규칙) ----
    q = dict(BASE, thr=20.0)
    ok_start = {0: 0, 1: 0, 2: 0}
    st_bad = []
    fp_rows, fn_rows = [], []
    for a in vids:
        rec = R[a]
        S = select(rec, BASE)
        sidx = {rec.idx[str(h)] for h in rec.start if str(h) in rec.idx}
        k = len(sidx & rec.clicked)
        ok_start[k] += 1
        if k < 2:
            st_bad.append(a)
        refs = [rec.lc[h] for h in rec.start if h in rec.lc]
        sc = [rec.cen[str(h)] for h in rec.start if str(h) in rec.cen]
        sx = sum(c[0] for c in sc) / len(sc) if sc else None
        inv = {i: kk for kk, i in rec.idx.items()}
        for i in S - rec.clicked:
            kk = inv[i]
            key = next((h for h in rec.hv if str(h) == kk), None)
            x = rec.lc.get(key)
            isvol = key in rec.vol
            dx = abs(rec.cen[kk][0] - sx) if sx is not None else None
            if key in rec.start:
                kind = "출발 홀드 자체"
            elif isvol:
                kind = "볼륨"
            elif x is None or not refs:
                kind = "색 없음"
            elif x[1] >= 12 and any(r[1] >= 12 for r in refs):
                kind = "유채색 " + ("색상각 8° 안" if min(hue_d(x[2], r[2]) for r in refs if r[1] >= 12) < 8 else "색상각 8~20°")
            else:
                kind = "무채색"
            fp_rows.append((a, kind, dx))
        for i in rec.clicked - S:
            kk = inv[i]
            key = next((h for h in rec.hv if str(h) == kk), None)
            x = rec.lc.get(key)
            if key is None:
                why = "돌잡이 홀드 목록에 없음"
            elif x is None:
                why = "색을 못 읽음"
            elif not refs:
                why = "출발 색 없음"
            else:
                rc = [r for r in refs]
                chrom = [x[1] >= 12, any(r[1] >= 12 for r in rc)]
                if all(chrom):
                    dmin = min(hue_d(x[2], r[2]) for r in rc if r[1] >= 12)
                    why = "유채색, 색상각 " + ("20~40°" if dmin <= 40 else "40° 넘음")
                elif not any(chrom):
                    why = "무채색, 밝기 차 25 넘음"
                else:
                    why = "한쪽만 무채색"
            fn_rows.append((a, why))
    print(f"\n출발 홀드 두 개 중 사람 홀드인 수: 2개 {ok_start[2]}영상, 1개 {ok_start[1]}영상, 0개 {ok_start[0]}영상")
    good = [a for a in vids if a not in st_bad]
    if good and st_bad:
        r1, p1, _, _ = score(R, good, BASE)
        r2, p2, _, _ = score(R, st_bad, BASE)
        print(f"  출발 둘 다 맞은 영상 {len(good)}개: {pct(r1)} / {pct(p1)},  하나라도 틀린 영상 {len(st_bad)}개: {pct(r2)} / {pct(p2)}")
    from collections import Counter
    c = Counter(k for _, k, _ in fp_rows)
    print(f"\n잘못 고른 홀드 {len(fp_rows)}개 (색 기준 분류)")
    for k, n_ in c.most_common():
        print(f"  {k:14s} {n_:4d} ({pct(n_ / len(fp_rows))}%)")
    dxs = [d for _, k, d in fp_rows if d is not None and k not in ("출발 홀드 자체",)]
    for lo, hi in ((0, 0.3), (0.3, 0.6), (0.6, 1.0), (1.0, 99)):
        m = sum(1 for d in dxs if lo <= d < hi)
        print(f"  출발 홀드에서 가로 {lo}~{hi} 화면높이: {m} ({pct(m / max(len(dxs), 1))}%)")
    tp_dx = []
    for a in vids:
        rec = R[a]
        sc = [rec.cen[str(h)] for h in rec.start if str(h) in rec.cen]
        if not sc:
            continue
        sx = sum(cc[0] for cc in sc) / len(sc)
        inv = {i: kk for kk, i in rec.idx.items()}
        tp_dx += [abs(rec.cen[inv[i]][0] - sx) for i in rec.clicked]
    for lo, hi in ((0, 0.3), (0.3, 0.6), (0.6, 1.0), (1.0, 99)):
        m = sum(1 for d in tp_dx if lo <= d < hi)
        print(f"  (비교) 사람 홀드의 가로 {lo}~{hi}: {m} ({pct(m / max(len(tp_dx), 1))}%)")
    c2 = Counter(w for _, w in fn_rows)
    print(f"\n놓친 사람 홀드 {len(fn_rows) + und}개: 외곽선 못 찾음 {und}")
    for k, n_ in c2.most_common():
        print(f"  {k:20s} {n_:4d}")

    # ---- 규칙 바꾸기, 촬영 묶음 2겹 ----
    print(f"\n촬영 묶음 {len(gs)}개 2겹: 겹0 영상 {len(F[0])}, 겹1 영상 {len(F[1])}")
    b0, b1 = score(R, F[0], BASE), score(R, F[1], BASE)
    print(f"  기준  겹0 {pct(b0[0])}/{pct(b0[1])}  겹1 {pct(b1[0])}/{pct(b1[1])}")
    best_all = {}
    for name in ("색 기준", "벽마다 색 묶기", "거리", "전부"):
        G = fam_grid(name)
        out = []
        h = f = s = 0
        for tr, te in ((0, 1), (1, 0)):
            sc_ = [(score(R, F[tr], g)[2], i) for i, g in enumerate(G)]
            gi = max(sc_)[1]
            g = G[gi]
            for a in F[te]:
                rec = R[a]
                S = select(rec, g)
                h += len(rec.clicked) + rec.und
                f += len(rec.clicked & S)
                s += len(S)
            rt, pt, _, _ = score(R, F[te], g)
            out.append(f"겹{tr}에서 고름 {short(g)} → 겹{te} {pct(rt)}/{pct(pt)}")
        rr, pp = f / h, f / s
        ff = 2 * rr * pp / (rr + pp)
        allbest = max(((score(R, vids, g)[2], i) for i, g in enumerate(G)))
        ga = G[allbest[1]]
        ra = score(R, vids, ga)
        best_all[name] = ga
        print(f"\n[{name}] 설정 {len(G)}개")
        for o in out:
            print("  " + o)
        print(f"  2겹 합 (고르지 않은 겹에서 잰 값): 재현율 {pct(rr)} / 정밀도 {pct(pp)} / F1 {pct(ff)}   (기준 {pct(r)} / {pct(p)} / {pct(f1)})")
        print(f"  참고: 53개 전부로 고른 최고(낙관) {short(ga)} {pct(ra[0])}/{pct(ra[1])} F1 {pct(ra[2])}, 영상당 목록 {ra[3]:.1f}")
    print("\n거리 기준 하나씩 (53개 전부, 색 규칙은 기준)")
    for x in (0.3, 0.45, 0.6, 0.8, 1.0):
        rr_, pp_, ff_, nn_ = score(R, vids, dict(BASE, xmax=x))
        print(f"  가로 {x} 화면높이 안: {pct(rr_)} / {pct(pp_)} F1 {pct(ff_)}, 영상당 {nn_:.1f}")
    print("\n색 묶음별 (기준 → 2겹 '전부'에서 53개로 고른 설정)")
    GROUPS = eph.GROUPS
    for gname, cs in GROUPS.items():
        vs = [a for a in vids if R[a].c in cs]
        if vs:
            x0, x1 = score(R, vs, BASE), score(R, vs, best_all["전부"])
            print(f"  {gname:6s} 영상 {len(vs):2d}  {pct(x0[0])}/{pct(x0[1])} → {pct(x1[0])}/{pct(x1[1])}")


def corridor_report(eph):
    """11/20 두 번째 실행: 가로 거리 기준을 0.2~0.4 로 촘촘히, '출발 두 홀드 색이 서로 다르면 한 색만 고르기'(그 색 홀드가
    거리 안에 더 많은 쪽), 촬영 묶음 부트스트랩(3,000번, 난수 11)으로 기준과의 차이 구간."""
    import random
    R = load(eph)
    vids = list(R)
    gs = sorted(set(R[a].g for a in vids), key=lambda g: "null" if g is None else g)
    fold = {g: i % 2 for i, g in enumerate(gs)}
    F = [[a for a in vids if fold[R[a].g] == f] for f in (0, 1)]

    def select2(rec, p):
        refs = [rec.lc[h] for h in rec.start if h in rec.lc]
        q = dict(p, thr=p["hue"])
        agree = [r for i, r in enumerate(refs) if any(same(r, o, q) for j, o in enumerate(refs) if j != i)]
        sc = [rec.cen[str(h)] for h in rec.start if str(h) in rec.cen]
        sx = sum(c[0] for c in sc) / len(sc) if sc else None
        near = lambda k: p["xmax"] is None or sx is None or (str(k) in rec.cen and abs(rec.cen[str(k)][0] - sx) <= p["xmax"])
        if not agree and len(refs) == 2 and p.get("pick"):
            cnt_ = [sum(1 for k in rec.hv if k in rec.lc and near(k) and same(rec.lc[k], r, q)) for r in refs]
            refs = [refs[0] if cnt_[0] >= cnt_[1] else refs[1]]
        else:
            refs = agree or refs
        keep = {k for k in rec.hv if k in rec.lc and refs and any(same(rec.lc[k], r, q) for r in refs) and near(k)}
        keep |= set(rec.start)
        keep |= {v for v, on in rec.vol.items() if v in rec.hv and on & keep}
        return {rec.idx[str(k)] for k in keep if str(k) in rec.idx}

    def cnt(vs, p):
        h = f = s = 0
        for a in vs:
            r = R[a]
            S = select2(r, p)
            h += len(r.clicked) + r.und
            f += len(r.clicked & S)
            s += len(S)
        return h, f, s

    def rp(vs, p):
        h, f, s = cnt(vs, p)
        rr, pp = f / h, f / s
        return rr, pp, 2 * rr * pp / (rr + pp)

    G = [dict(BASE, xmax=x, pick=pk) for x in (None, 0.2, 0.25, 0.3, 0.35, 0.4) for pk in (False, True)]
    for g in G:
        r0, a, b = rp(vids, g), rp(F[0], g), rp(F[1], g)
        print(f"가로 {g['xmax']} 한 색 고르기 {g['pick']}: 53개 {pct(r0[0])}/{pct(r0[1])} F1 {pct(r0[2])} | 겹0 {pct(a[0])}/{pct(a[1])} 겹1 {pct(b[0])}/{pct(b[1])}")
    for name, g in (("가로0.3", dict(BASE, xmax=0.3, pick=False)), ("가로0.3+한 색", dict(BASE, xmax=0.3, pick=True))):
        rnd = random.Random(11)
        dR, dP = [], []
        per = {a: (cnt([a], BASE), cnt([a], g)) for a in vids}
        for _ in range(3000):
            pick = [gs[rnd.randrange(len(gs))] for _ in gs]
            vs = [a for gg in pick for a in vids if R[a].g == gg]
            hb = sum(per[a][0][0] for a in vs)
            fb = sum(per[a][0][1] for a in vs)
            sb = sum(per[a][0][2] for a in vs)
            fg = sum(per[a][1][1] for a in vs)
            sg = sum(per[a][1][2] for a in vs)
            dR.append(fg / hb - fb / hb)
            dP.append(fg / sg - fb / sb)
        dR.sort()
        dP.sort()
        print(f"{name} - 기준 95% 구간: 재현율 {pct(dR[75])}~{pct(dR[2924])}%p, 정밀도 {pct(dP[75])}~{pct(dP[2924])}%p")


def stature_report(eph):
    """11/20 세 번째 실행: 가로 거리를 화면 높이 대신 클라이머 키 단위로 (climb-exp _nextmove/holds.json 은 홀드 가운데 px ÷ 키 px).
    기준 목록에서 출발 홀드와 가로로 키의 XS 배 넘게 떨어진 것을 뺀다(출발 홀드는 남김). 2겹은 F1 로 고름."""
    R = load(eph)
    vids = list(R)
    gs = sorted(set(R[a].g for a in vids), key=lambda g: "null" if g is None else g)
    fold = {g: i % 2 for i, g in enumerate(gs)}
    F = [[a for a in vids if fold[R[a].g] == f] for f in (0, 1)]

    def sel(rec, xs):
        S = select(rec, BASE)
        st = [h for h in rec.start if h in rec.hv]
        if not st:
            return S
        sx = sum(rec.hv[h][0] for h in st) / len(st)
        inv = {i: k for k, i in rec.idx.items()}
        keyof = {str(k): k for k in rec.hv}
        return {i for i in S if keyof.get(inv[i]) is None or keyof[inv[i]] in rec.start or abs(rec.hv[keyof[inv[i]]][0] - sx) <= xs}

    def rp(vs, xs):
        h = f = s = 0
        for a in vs:
            r = R[a]
            S = sel(r, xs)
            h += len(r.clicked) + r.und
            f += len(r.clicked & S)
            s += len(S)
        rr, pp = f / h, f / s
        return rr, pp, 2 * rr * pp / (rr + pp), (h, f, s)

    XS = (0.3, 0.4, 0.5, 0.6, 0.75, 1.0, 1.5)
    for x in XS:
        r0, a, b = rp(vids, x), rp(F[0], x), rp(F[1], x)
        print(f"키 단위 가로 {x}: 53개 {pct(r0[0])}/{pct(r0[1])} F1 {pct(r0[2])} | 겹0 {pct(a[0])}/{pct(a[1])} 겹1 {pct(b[0])}/{pct(b[1])}")
    h = f = s = 0
    for tr, te in ((0, 1), (1, 0)):
        best = max(XS, key=lambda x: rp(F[tr], x)[2])
        c = rp(F[te], best)[3]
        h += c[0]
        f += c[1]
        s += c[2]
        print(f"겹{tr}에서 고름 {best} → 겹{te} {pct(c[1] / c[0])}/{pct(c[1] / c[2])}")
    print(f"2겹 합 {pct(f / h)}/{pct(f / s)}")


def majority_report(eph):
    """11/20 네 번째 실행 (7차시): 문제 색을 출발 홀드 + 처음 손 이동 K번에 잡은 홀드(자동 접촉, observed 의 이동 순서)의 색
    다수결로 정함. 서로 같은 색(기준 규칙)인 수가 가장 많은 색 하나, 같으면 앞쪽. addt = 그 K개 홀드를 목록에 넣음.
    등반을 시작하고 손을 K번 옮긴 뒤에야 쓸 수 있는 정보다(483 의 '출발할 때 바로' 조건과 다름)."""
    import random
    from climbexp.config import load_config
    from nextmove_goal import hand_samples, read_labels
    from route_feet import Wall, observed, segments_of
    R = load(eph)
    vids = list(R)
    H = eph.HOME
    out_dir = Path(load_config(H / "dolj/climb-exp-nm/data/processed_lab_rtmw_occ_segvol/config.yaml")["paths"]["output_dir"])
    labels = read_labels(H / "dolj/lab_labels.csv")
    _, holds, lab, _, _ = hand_samples(out_dir, labels)
    SEQ = {}
    for a in vids:
        w = Wall(holds[a], lab.get(a, {}))
        SEQ[a] = [h for l, h in observed(out_dir, a, w, segments_of(out_dir, a, labels))[2] if l in ("LH", "RH")]
    q = dict(BASE, thr=20.0)
    gs = sorted(set(R[a].g for a in vids), key=lambda g: "null" if g is None else g)
    fold = {g: i % 2 for i, g in enumerate(gs)}
    F = [[a for a in vids if fold[R[a].g] == f] for f in (0, 1)]

    def sel(rec, a, K, xmax, addt):
        keyof = {str(k): k for k in rec.hv}
        touched = []
        for s in SEQ[a]:
            if len(touched) >= K:
                break
            k = keyof.get(str(s))
            if k is not None and k not in touched and k not in rec.start:
                touched.append(k)
        cols = [rec.lc[k] for k in [h for h in rec.start if h in rec.lc] + touched if k in rec.lc]
        refs = []
        if cols:
            votes = [sum(1 for o in cols if same(c, o, q)) for c in cols]
            refs = [cols[max(range(len(cols)), key=lambda i: (votes[i], -i))]]
        sc = [rec.cen[str(h)] for h in rec.start if str(h) in rec.cen]
        sx = sum(c[0] for c in sc) / len(sc) if sc else None
        near = lambda k: xmax is None or sx is None or (str(k) in rec.cen and abs(rec.cen[str(k)][0] - sx) <= xmax)
        keep = {k for k in rec.hv if k in rec.lc and refs and any(same(rec.lc[k], r, q) for r in refs) and near(k)}
        keep |= set(rec.start)
        if addt:
            keep |= set(touched)
        keep |= {v for v, on in rec.vol.items() if v in rec.hv and on & keep}
        return {rec.idx[str(k)] for k in keep if str(k) in rec.idx}

    def cnt(vs, p):
        h = f = s = 0
        for a in vs:
            r = R[a]
            S = sel(r, a, *p)
            h += len(r.clicked) + r.und
            f += len(r.clicked & S)
            s += len(S)
        return h, f, s

    def rp(vs, p):
        h, f, s = cnt(vs, p)
        rr, pp = f / h, f / s
        return rr, pp, 2 * rr * pp / (rr + pp)

    G = [(K, x, t) for K in (0, 2, 4, 6, 8) for x in (None, 0.3) for t in (False, True)]
    for g in G:
        r0, a_, b_ = rp(vids, g), rp(F[0], g), rp(F[1], g)
        print(f"K {g[0]}, 가로 {g[1]}, 잡은 홀드 넣기 {g[2]}: {pct(r0[0])}/{pct(r0[1])} F1 {pct(r0[2])} | 겹0 {pct(a_[0])}/{pct(a_[1])} 겹1 {pct(b_[0])}/{pct(b_[1])}")
    for sub, GG in (("잡은 홀드 안 넣음", [g for g in G if not g[2]]), ("전부", G)):
        h = f = s = 0
        for tr, te in ((0, 1), (1, 0)):
            best = max(GG, key=lambda g: rp(F[tr], g)[2])
            c = cnt(F[te], best)
            h, f, s = h + c[0], f + c[1], s + c[2]
            print(f"  [{sub}] 겹{tr}에서 고름 {best} → 겹{te} {pct(c[1] / c[0])}/{pct(c[1] / c[2])}")
        print(f"  [{sub}] 2겹 합 {pct(f / h)}/{pct(f / s)}")
    base03 = {}
    for a in vids:
        r = R[a]
        S = select(r, dict(BASE, xmax=0.3))
        base03[a] = (len(r.clicked) + r.und, len(r.clicked & S), len(S))
    for g in ((4, 0.3, False), (4, 0.3, True)):
        rnd = random.Random(11)
        dR, dP = [], []
        per = {a: cnt([a], g) for a in vids}
        for _ in range(3000):
            pick = [gs[rnd.randrange(len(gs))] for _ in gs]
            vs = [a for gg in pick for a in vids if R[a].g == gg]
            hb = sum(base03[a][0] for a in vs)
            fb = sum(base03[a][1] for a in vs)
            sb = sum(base03[a][2] for a in vs)
            fg = sum(per[a][1] for a in vs)
            sg = sum(per[a][2] for a in vs)
            dR.append(fg / hb - fb / hb)
            dP.append(fg / sg - fb / sb)
        dR.sort()
        dP.sort()
        print(f"{g} − (출발 홀드, 가로 0.3) 95%: 재현율 {pct(dR[75])}~{pct(dR[2924])}, 정밀도 {pct(dP[75])}~{pct(dP[2924])}")


def short(g):
    s = []
    if g["adapt"]:
        s.append("묶기")
    else:
        s.append(f"색상각{g['hue']:.0f}")
    s.append(f"채도{g['cmin']:.0f}")
    s.append(f"밝기{g['lmax']:.0f}")
    if g["cdiff"] is not None:
        s.append(f"채도차{g['cdiff']:.0f}")
    if g["xmax"] is not None:
        s.append(f"가로{g['xmax']}")
    return "·".join(s)
