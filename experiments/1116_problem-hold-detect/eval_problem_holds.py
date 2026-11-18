"""문제 홀드 자동 검출 평가 (11/16, S15P31A203-483).

돌잡이가 출발 홀드(출발할 때 두 손으로 잡은 홀드)의 색만 보고 고른 문제 홀드 목록을, 팀1이 눈으로 클릭한 문제 홀드와 비교한다.
꼭대기 홀드는 등반이 끝나야 아는 정보라 쓰지 않는다. 발표 갈래 A(슬라이드 7~13) 숫자의 근거다.

영상
  팀1 클릭(holds_route.json 의 done=true)과 클릭 영역(holds_route_regions.json)이 있고, 팀1 영상 파일과 우리 영상 파일이
  크기로 1:1 짝지어지는 영상. 11/16 기준 53개.
채점
  사람 홀드: 클릭 점마다 그 점을 품은 돌잡이 홀드 외곽선 중 가장 작은 것. 품은 외곽선이 없으면 외곽선까지 0.005(정규화 좌표,
  가로 800px 에서 4px) 안의 가장 가까운 것. 어느 외곽선에도 안 걸린 점은 "돌잡이가 못 찾은 사람 홀드"로 센다(0.015 안의 점은 하나로).
  재현율 = 돌잡이 목록에 든 사람 홀드 / 사람 홀드, 정밀도 = 사람 홀드인 목록 홀드 / 목록 홀드.
돌잡이 목록 (route_so)
  출발 홀드 두 개의 색이 기준. 같은 색 규칙이 hue 이고 두 기준이 서로 다른 색이면 서로 맞는 쪽만 남긴다(둘 다 안 맞으면 둘 다 쓴다).
  lab8 = 처음 방식, 8비트 Lab 거리 < nextmove_factor.ROUTE_LAB. hue = nextmove_goal.same_colour(색상각 HUE_MAX, 무채색은 밝기).
  볼륨: 목록 홀드가 얹힌 볼륨을 더한다(route_plan.volumes_of).
변형
  A_old_lab8  첫 장면 평균 색(nextmove_colour.hold_lab) + lab8                 = 처음 방식
  B_new_lab8  여러 장면에서 다시 읽은 색(_nextmove/hold_lab.json) + lab8         = 색 읽기 개선
  C_new_hue   다시 읽은 색 + 색상각 20°, 옅은 색 규칙 끔                         = 색상각 비교
  D_final     C + 볼륨                                                          = 최종
  max10..40   D_final 에서 색상각만 바꿈
  low15..40   옅은 색 규칙 켬(채도 5~12 끼리는 색상각 HUE_LOW 안), 색상각 20°, 볼륨
그 밖
  색 묶음별, 촬영 묶음 2겹, 영상별 정밀도 오르내림(low25 → D_final), 촬영 묶음 부트스트랩 구간(5,000번, 11/16 과 같은 난수),
  여유 없는 일치, 파인튜닝 사진과 겹치는 영상 뺌, 무작위로 고를 때 맞을 확률.
  --pre      출발 전 장면 12개에서 색을 다시 읽어 최종 규칙과 비교(영상을 읽어 몇 분 걸림, 프로세스 8개)
  --holdeval 홀드 찾기 시험 사진 13장 재채점. 공개 데이터만 학습한 가중치와 파인튜닝 가중치, 학습과 같은 벽인 036 을 뺀 12장 포함(GPU)

입력 (팀 GPU 서버. 모두 인자로 바꿀 수 있다)
  --data       ~/dolj/climb-exp-nm/data/processed_lab_rtmw_occ_segvol   영상별 holds.json·meta.json, _nextmove/ (samples.npz, hold_lab.json)
  --labels     ~/dolj/lab_labels.csv                                     등반 구간 라벨
  --team       ~/dolj/team_cross/run                                     팀1 holds_route.json, holds_route_regions.json
  --t1-videos  ~/label_pose/videos                                       팀1 영상 (파일 크기로 짝 맞춤)
  --raw-videos ~/dolj/videos_lab_raw ~/dolj/videos_lab                   우리 영상
  --auto       ~/dolj/team_auto_colour/run/holds_route.json              우리 영상 이름 목록
  --ftkit      ~/dolj/holdft_kit                                         파인튜닝 사진(겹침 확인)
  --holdeval-root ~/dolj  (holdeval_root/frames, manifest.csv, hl_route/, hl_other/)
코드: --code 에 climb-exp 폴더(src/, scripts/, runs/). 기본은 서버 ~/dolj/climb-exp-nm. 이 저장소의 ai/climbexp 와 같은 코드다.
실행 (서버, climb-exp 환경, GPU 3 만):
  CUDA_VISIBLE_DEVICES=3 python eval_problem_holds.py [--pre] [--holdeval] [--out problem_holds.json]
  기본 실행은 CPU 로 1~2분. 결과는 화면에 찍고, --out 을 주면 영상별 수치를 json 으로 남긴다(커밋하지 않는다).
"""
import argparse
import json
import math
import os
import re
import sys
import time
from pathlib import Path

import numpy as np

HOME = Path(os.path.expanduser("~"))
TOL, MERGE = 0.005, 0.015
GROUPS = {"vivid": ["빨강", "핑크", "보라", "주황", "노랑"], "bg": ["파랑", "초록", "연두"], "dark": ["검정", "흰색"]}
N_FRAMES = 12


# ---------- 팀1 영상과 우리 영상 짝 맞추기 ----------

def list_files(root: Path, pattern: str) -> list:
    """Jupyter 파일 목록과 같은 순서(os.listdir, 숨김 파일 제외)로 하위 폴더까지 (이름, 크기)."""
    out = []

    def walk(d):
        for name in os.listdir(d):
            if name.startswith("."):
                continue
            p = os.path.join(d, name)
            if os.path.isdir(p):
                walk(p)
            elif re.search(pattern, name, re.I):
                out.append((name, os.path.getsize(p)))

    if root.is_dir():
        walk(str(root))
    return out


def pair_videos(args, T: dict, TR: dict) -> list:
    """(팀1 영상 id, 우리 영상 id). 파일 크기가 같은 우리 영상이 하나뿐이고, 그 이름이 우리 영상 목록에 하나로 맞을 때만."""
    t1 = list_files(Path(args.t1_videos), r"\.(mp4|mov|m4v)$")
    raw = [f for d in args.raw_videos for f in list_files(Path(d), r"\.(mp4|mov|m4v)$")]
    by_size = {}
    for name, size in raw:
        by_size.setdefault(size, []).append(name)
    names = {}
    for name, size in t1:
        c = by_size.get(size)
        if c and len(set(c)) == 1:
            names[name] = c[0]
    auto = json.loads(Path(args.auto).read_text(encoding="utf-8"))
    by_stem = {}
    for k in auto:
        by_stem.setdefault(re.sub(r"_[0-9a-f]{8}$", "", k).lower(), []).append(k)
    stem = lambda s: re.sub(r"\.[^.]+$", "", re.sub(r"^Copy of ", "", s, flags=re.I)).lower()
    pairs = []
    for tf, raw_name in names.items():
        v = re.sub(r"\.[^.]+$", "", tf)
        cand = by_stem.get(stem(raw_name))
        if T.get(v) is not None and TR.get(v) is not None and cand and len(cand) == 1:
            pairs.append((v, cand[0]))
    return pairs


# ---------- 외곽선과 클릭 점 ----------

def in_poly(x, y, P) -> bool:
    c, j = False, len(P) - 1
    for i in range(len(P)):
        (xi, yi), (xj, yj) = P[i], P[j]
        if (yi > y) != (yj > y) and x < (xj - xi) * (y - yi) / (yj - yi) + xi:
            c = not c
        j = i
    return c


def area(P) -> float:
    s, j = 0.0, len(P) - 1
    for i in range(len(P)):
        s += (P[j][0] + P[i][0]) * (P[j][1] - P[i][1])
        j = i
    return abs(s / 2)


def seg_d(px, py, ax, ay, bx, by) -> float:
    dx, dy = bx - ax, by - ay
    L = dx * dx + dy * dy
    t = ((px - ax) * dx + (py - ay) * dy) / L if L else 0
    t = max(0, min(1, t))
    return math.hypot(px - ax - t * dx, py - ay - t * dy)


def edge_d(x, y, P) -> float:
    m, j = 1e9, len(P) - 1
    for i in range(len(P)):
        m = min(m, seg_d(x, y, P[j][0], P[j][1], P[i][0], P[i][1]))
        j = i
    return m


def outlines(bundle: Path) -> list:
    """돌잡이 홀드 외곽선(정규화 좌표). 외곽선이 없으면 상자."""
    meta = json.loads((bundle / "meta.json").read_text(encoding="utf-8"))
    W, H = meta["width"], meta["height"]
    out = []
    for h in json.loads((bundle / "holds.json").read_text(encoding="utf-8")):
        P = h.get("polygon_px")
        if not P or len(P) <= 2:
            b = h["bbox_px"]
            P = [[b[0], b[1]], [b[2], b[1]], [b[2], b[3]], [b[0], b[3]]]
        P = [[p[0] / W, p[1] / H] for p in P]
        out.append({"id": str(h["hold_id"]), "P": P, "A": area(P)})
    return out


def human_holds(points, hn, tol=TOL):
    """클릭 점 -> 사람 홀드(외곽선 번호 집합), 외곽선에 안 걸린 점(0.015 안은 하나로)."""
    clicked, und = set(), []
    for p in points:
        x, y = p[0], p[1]
        cand = sorted(((h["A"], i) for i, h in enumerate(hn) if in_poly(x, y, h["P"])))
        if cand:
            clicked.add(cand[0][1])
            continue
        if tol > 0:
            near = sorted(((d, i) for i, h in enumerate(hn) for d in [edge_d(x, y, h["P"])] if d <= tol))
            if near:
                clicked.add(near[0][1])
                continue
        if not any(math.hypot(q[0] - x, q[1] - y) < MERGE for q in und):
            und.append((x, y))
    return clicked, und


# ---------- 돌잡이 목록 ----------

def route_so(NG, hv, col, start, rule="hue", volumes=None, route_lab=None):
    ref = [col[h] for h in start if h in col]
    if rule == "lab8":
        match = lambda k: min(np.linalg.norm(np.subtract(col[k], r)) for r in ref) < route_lab
    else:
        agree = [r for i, r in enumerate(ref) if any(NG.same_colour(r, o) for j, o in enumerate(ref) if j != i)]
        ref = agree or ref
        match = lambda k: any(NG.same_colour(col[k], r) for r in ref)
    keep = {k for k in hv if k in col and ref and match(k)} | set(start)
    keep |= {v for v, on in (volumes or {}).items() if v in hv and on & keep}
    return sorted(keep)


def pre_colours(job):
    """출발 전(첫 등반 구간 시작 전) 장면 N_FRAMES 개에서 홀드 색. nextmove_colour.hold_lab_robust 와 같은 읽기."""
    out_dir, v, seg_start = job
    import cv2
    import pandas as pd
    import nextmove_colour as NC
    from climbexp.camera import applied_homographies, homography_lookup, into_reference
    from climbexp.io_video import frames_at
    b = out_dir / v
    meta = json.loads((b / "meta.json").read_text(encoding="utf-8"))
    h, w = int(meta["height"]), int(meta["width"])
    holds = json.loads((b / "holds.json").read_text(encoding="utf-8"))
    sk = pd.read_parquet(b / "skeleton.parquet", columns=["frame_idx", "timestamp_ms", "x_px", "y_px", "visibility"])
    fr = sk.drop_duplicates("frame_idx")
    slope, icpt = np.polyfit(fr.frame_idx.to_numpy(float), fr.timestamp_ms.to_numpy(float), 1)
    cam_file = b / "camera.parquet"
    reg = meta["camera_motion"] == "registered" and cam_file.exists()
    Hf = homography_lookup(applied_homographies(pd.read_parquet(cam_file), meta["camera_motion"])) if reg else None
    end = max(int(seg_start), 1)
    pick = np.unique(np.linspace(0, end - 1, N_FRAMES).round().astype(int))
    px = NC.hold_pixels(holds, h, w)
    seen, every = {}, {}
    n_empty = n_person = 0
    for f in pick:
        img = frames_at(meta["source_path"], [max(0.0, float(slope * f + icpt))])
        if not img or img[0] is None or img[0].shape[:2] != (h, w):
            continue
        img, valid = img[0], None
        if reg:
            img = into_reference(img, Hf(f))
            valid = into_reference(np.full((h, w), 255, np.uint8), Hf(f)) > 0
        p = sk[(sk.frame_idx == f) & (sk.visibility > 0.3)]
        person = None
        if len(p):
            n_person += 1
            x0, y0, x1, y1 = p.x_px.min(), p.y_px.min(), p.x_px.max(), p.y_px.max()
            pad = NC.PERSON_PAD * max(x1 - x0, y1 - y0)
            person = (x0 - pad, y0 - pad, x1 + pad, y1 + pad)
        else:
            n_empty += 1
        for hid, (vis, allpx) in NC.frame_colours(cv2.cvtColor(img, cv2.COLOR_BGR2LAB), px, person, valid).items():
            every.setdefault(hid, []).append(allpx)
            if vis is not None:
                seen.setdefault(hid, []).append(vis)
    col = {hid: np.median(seen.get(hid) or every[hid], 0).round(2).tolist() for hid in every}
    return v, col, dict(seg_start=int(seg_start), n_pick=len(pick), n_empty=n_empty, n_person=n_person)


# ---------- 집계 ----------

def agg(pv, vids, k):
    h = sum(pv[v][k]["h"] for v in vids)
    f = sum(pv[v][k]["f"] for v in vids)
    s = sum(pv[v][k]["s"] for v in vids)
    return {"r": f / h if h else float("nan"), "p": f / s if s else float("nan"), "n": s / len(vids) if vids else 0, "videos": len(vids)}


def pct(x, nd=1):
    return f"{x * 100:.{nd}f}"


def js_rng(seed):
    """11/16 브라우저에서 쓴 난수 (seed*1103515245+12345)&0x7fffffff 를 같은 부동소수 계산으로."""
    state = [seed]

    def rnd():
        x = float(state[0]) * 1103515245.0 + 12345.0
        state[0] = (int(x) % 2 ** 32) & 0x7FFFFFFF
        return state[0] / 0x7FFFFFFF

    return rnd


def bootstrap(pv, vids, k, seed=11, reps=5000):
    groups = list(dict.fromkeys(pv[v]["g"] for v in vids))
    rnd = js_rng(seed)
    R, P = [], []
    for _ in range(reps):
        vs = []
        for _ in range(len(groups)):
            g = groups[math.floor(rnd() * len(groups))]
            vs += [v for v in vids if pv[v]["g"] == g]
        o = agg(pv, vs, k)
        R.append(o["r"])
        P.append(o["p"])
    q = lambda a, t: sorted(a)[math.floor(t * (len(a) - 1))]
    return len(groups), (q(R, 0.025), q(R, 0.975)), (q(P, 0.025), q(P, 0.975))


def ratio(x):
    return x["f"] / x["s"] if x["s"] else float("nan")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--code", default=str(HOME / "dolj/climb-exp-nm"))
    ap.add_argument("--data", default=str(HOME / "dolj/climb-exp-nm/data/processed_lab_rtmw_occ_segvol"))
    ap.add_argument("--labels", default=str(HOME / "dolj/lab_labels.csv"))
    ap.add_argument("--team", default=str(HOME / "dolj/team_cross/run"))
    ap.add_argument("--t1-videos", default=str(HOME / "label_pose/videos"))
    ap.add_argument("--raw-videos", nargs="+", default=[str(HOME / "dolj/videos_lab_raw"), str(HOME / "dolj/videos_lab")])
    ap.add_argument("--auto", default=str(HOME / "dolj/team_auto_colour/run/holds_route.json"))
    ap.add_argument("--ftkit", default=str(HOME / "dolj/holdft_kit"))
    ap.add_argument("--holdeval-root", default=str(HOME / "dolj"))
    ap.add_argument("--pre", action="store_true")
    ap.add_argument("--holdeval", action="store_true")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    for p in (args.code + "/src", args.code + "/scripts"):
        if p not in sys.path:
            sys.path.insert(0, p)
    from climbexp.config import load_config
    import nextmove_colour as NC
    import nextmove_goal as NG
    from nextmove_factor import ROUTE_LAB
    from nextmove_goal import hand_samples, read_labels
    from route_feet import Wall, observed, segments_of
    from route_plan import volumes_of

    t0 = time.time()
    team = Path(args.team)
    T = json.loads((team / "holds_route.json").read_text(encoding="utf-8"))
    TR = json.loads((team / "holds_route_regions.json").read_text(encoding="utf-8"))
    pairs = pair_videos(args, T, TR)
    rows = [(v, a) for v, a in pairs if T[v].get("done") is True]
    print(f"짝 맞춘 영상 {len(pairs)}개, 그중 팀1 표시 완료 {len(rows)}개")

    out_dir = Path(load_config(Path(args.data) / "config.yaml")["paths"]["output_dir"])
    labels = read_labels(Path(args.labels))
    _, holds, lab, _, _ = hand_samples(out_dir, labels)
    d = np.load(out_dir / "_nextmove" / "samples.npz")
    group = {}
    for v, g in zip(d["video"], d["group"]):
        group.setdefault(str(v), str(g))

    base = (NG.HUE_MAX, NG.CHROMA_LO, NG.HUE_LOW)
    K = ["A_old_lab8", "B_new_lab8", "C_new_hue", "D_final"] + [f"max{m}" for m in (10, 15, 25, 30, 40)] + [f"low{m}" for m in (15, 20, 25, 30, 40)]
    sel, starts, segstart = {}, {}, {}
    for _, a in rows:
        if a in sel:
            continue
        b = out_dir / a
        segs = segments_of(out_dir, a, labels)
        segstart[a] = int(segs[:, 0].min()) if len(segs) else 0
        w = Wall(holds[a], lab.get(a, {}))
        st = observed(out_dir, a, w, segs)[0]
        s = (w.ids[st[0]], w.ids[st[1]])
        vol = volumes_of(b)
        hv, new = holds[a], lab.get(a, {})
        meta = json.loads((b / "meta.json").read_text(encoding="utf-8"))
        old = NC.hold_lab(b, meta["source_path"], meta["camera_motion"] == "registered")
        r = {}
        NG.CHROMA_LO, NG.HUE_MAX = NG.CHROMA_MIN, 20.0
        r["A_old_lab8"] = route_so(NG, hv, old, s, "lab8", route_lab=ROUTE_LAB)
        r["B_new_lab8"] = route_so(NG, hv, new, s, "lab8", route_lab=ROUTE_LAB)
        r["C_new_hue"] = route_so(NG, hv, new, s)
        r["D_final"] = route_so(NG, hv, new, s, volumes=vol)
        for m in (10, 15, 25, 30, 40):
            NG.HUE_MAX = float(m)
            r[f"max{m}"] = route_so(NG, hv, new, s, volumes=vol)
        NG.HUE_MAX = 20.0
        for m in (15, 20, 25, 30, 40):
            NG.CHROMA_LO, NG.HUE_LOW = 5.0, float(m)
            r[f"low{m}"] = route_so(NG, hv, new, s, volumes=vol)
        NG.HUE_MAX, NG.CHROMA_LO, NG.HUE_LOW = base
        sel[a], starts[a] = r, list(s)
    print(f"목록 계산 {time.time() - t0:.0f}초")

    # 영상별 채점
    pv, strict, det, hum_det = {}, {"h": 0, "f": 0, "s": 0}, 0, 0
    hn_of = {}
    for v, a in rows:
        hn = hn_of.setdefault(a, outlines(out_dir / a))
        idx = {h["id"]: i for i, h in enumerate(hn)}
        clicked, und = human_holds(T[v]["holds"], hn)
        hum = len(clicked) + len(und)
        det += len(hn)
        hum_det += hum - len(und)
        pv[a] = {"v": v, "g": group.get(a), "c": (T[v].get("color") or "").strip(), "start": starts[a], "n_holds": len(hn)}
        for k in K:
            s = {idx[str(i)] for i in sel[a][k] if str(i) in idx}
            pv[a][k] = {"h": hum, "f": len(clicked & s), "s": len(s)}
        c2, u2 = human_holds(T[v]["holds"], hn, tol=0)
        s = {idx[str(i)] for i in sel[a]["D_final"] if str(i) in idx}
        strict["h"] += len(c2) + len(u2)
        strict["f"] += len(c2 & s)
        strict["s"] += len(s)
    vids = list(pv)
    tot_h = sum(pv[a]["D_final"]["h"] for a in vids)

    print(f"\n영상 {len(vids)}개, 사람 홀드 {tot_h}개, 영상당 돌잡이 홀드 {det / len(rows):.1f}개, "
          f"무작위로 고를 때 맞을 확률 {pct(hum_det / det)}%")
    print("\n변형           재현율 / 정밀도   영상당 목록 수")
    for k in K:
        o = agg(pv, vids, k)
        print(f"  {k:12s} {pct(o['r']):>6s} / {pct(o['p']):>5s}   {o['n']:.1f}")
    print("\n색 묶음 (D_final)")
    for g, cs in GROUPS.items():
        vs = [a for a in vids if pv[a]["c"] in cs]
        o = agg(pv, vs, "D_final")
        print(f"  {g:6s} 영상 {len(vs):2d}개  {pct(o['r'])} / {pct(o['p'])}")
    gs = sorted(set(pv[a]["g"] for a in vids), key=lambda g: "null" if g is None else g)
    fold = {g: i % 2 for i, g in enumerate(gs)}
    print("\n촬영 묶음 2겹 (옅은 색 규칙 켬 low25 -> 끔 D_final)")
    for f in (0, 1):
        vs = [a for a in vids if fold[pv[a]["g"]] == f]
        on, off = agg(pv, vs, "low25"), agg(pv, vs, "D_final")
        print(f"  겹 {f}: 영상 {len(vs)}개  켬 {pct(on['r'])} / {pct(on['p'])}  끔 {pct(off['r'])} / {pct(off['p'])}")
    up = sum(1 for a in vids if ratio(pv[a]["D_final"]) > ratio(pv[a]["low25"]) + 1e-9)
    down = sum(1 for a in vids if ratio(pv[a]["D_final"]) < ratio(pv[a]["low25"]) - 1e-9)
    print(f"  영상별 정밀도: 끄면 오름 {up}개, 내림 {down}개")
    ng, (r0, r1), (p0, p1) = bootstrap(pv, vids, "D_final")
    print(f"\n촬영 묶음 부트스트랩 (묶음 {ng}개, 5,000번): 재현율 {pct(r0, 0)}~{pct(r1, 0)}%, 정밀도 {pct(p0, 0)}~{pct(p1, 0)}%")
    print(f"여유 없는 일치 (외곽선 안만): {pct(strict['f'] / strict['h'])} / {pct(strict['f'] / strict['s'])}")
    ftkit = Path(args.ftkit)
    ft = {p.stem for p in ftkit.glob("*.json")} if ftkit.is_dir() else set()
    vs = [a for a in vids if a not in ft]
    o = agg(pv, vs, "D_final")
    print(f"파인튜닝 사진과 겹치는 영상 {len(vids) - len(vs)}개 뺌 (영상 {len(vs)}개): {pct(o['r'])} / {pct(o['p'])}")

    result = {"videos": len(vids), "human_holds": tot_h, "per_video": pv}

    if args.pre:
        from concurrent.futures import ProcessPoolExecutor
        t1 = time.time()
        with ProcessPoolExecutor(8) as ex:
            res = list(ex.map(pre_colours, [(out_dir, a, segstart[a]) for a in vids]))
        NG.CHROMA_LO, NG.HUE_MAX = NG.CHROMA_MIN, 20.0
        for a, col, info in res:
            hn = hn_of[a]
            idx = {h["id"]: i for i, h in enumerate(hn)}
            s = {idx[str(i)] for i in route_so(NG, holds[a], col, tuple(starts[a]), volumes=volumes_of(out_dir / a)) if str(i) in idx}
            clicked, und = human_holds(T[pv[a]["v"]]["holds"], hn)
            pv[a]["pre_final"] = {"h": len(clicked) + len(und), "f": len(clicked & s), "s": len(s)}
            pv[a]["pre_info"] = info
        NG.HUE_MAX, NG.CHROMA_LO, NG.HUE_LOW = base
        print(f"\n출발 전 장면 색 ({time.time() - t1:.0f}초)")
        cats = {"모든 장면에 사람": [a for a in vids if pv[a]["pre_info"]["n_empty"] == 0],
                "섞임": [a for a in vids if pv[a]["pre_info"]["n_empty"] > 0 and pv[a]["pre_info"]["n_person"] > 0],
                "모든 장면이 빈 벽": [a for a in vids if pv[a]["pre_info"]["n_person"] == 0]}
        for name, vs in [("전체", vids)] + list(cats.items()):
            if not vs:
                continue
            w, p = agg(pv, vs, "D_final"), agg(pv, vs, "pre_final")
            print(f"  {name}: 영상 {len(vs)}개  지금 {pct(w['r'])} / {pct(w['p'])}  출발 전 {pct(p['r'])} / {pct(p['p'])}")

    if args.holdeval:
        import pandas as pd
        import holdeval_score as HS
        from holdft_kit import mask_polygons
        from ultralytics import YOLO
        D = Path(args.holdeval_root)
        root = D / "holdeval_root"
        man = pd.read_csv(root / "manifest.csv").set_index("video")
        files = sorted((D / "hl_route").glob("*.json")) + sorted((D / "hl_other").glob("*.json"))
        route = [f.stem for f in files if f.parent.name == "hl_route"]
        other = [f.stem for f in files if f.parent.name == "hl_other"]
        subsets = {"우리 암장 6장": route, "다른 촬영지 7장": other, "13장": route + other,
                   "036 뺀 12장": [v for v in route + other if not v.startswith("036_")]}
        print("\n홀드 찾기 시험 사진 (IoU 0.5)")
        he = {}
        for name, wts in (("공개 데이터만", Path(args.code) / "runs/holdseg/climbinst_x2048/weights/best.pt"),
                          ("파인튜닝", Path(args.code) / "runs/holdseg/finetune_ours/weights/best.pt")):
            model, frames = YOLO(str(wts)), {}
            for jp in files:
                ann = json.loads(jp.read_text(encoding="utf-8"))
                h, w, excl, lbl = HS.frame_shapes(ann, man.loc[jp.stem])
                r = model.predict(str(root / "frames" / f"{jp.stem}.jpg"), conf=0.25, imgsz=2048, device="0", retina_masks=True, verbose=False)[0]
                preds = [s for s in (HS.Shape(p, h, w) for p in mask_polygons(r) if p is not None and len(p) >= 3) if s.frac_in(excl) <= 0.5]
                lbl = [(c, s) for c, s in lbl if s.frac_in(excl) <= 0.5]
                frames[jp.stem] = HS.score(lbl, preds)
            he[name] = {k: {kk: vv for kk, vv in HS.summarise({v: frames[v] for v in vs}).items() if kk in ("hold_R", "small_R", "P", "n_hold", "n_pred")}
                        for k, vs in subsets.items()}
            for k, s in he[name].items():
                print(f"  {name:8s} {k:10s} 홀드 재현율 {pct(s['hold_R'])}%, 작은 홀드 {pct(s['small_R'])}%, 정밀도 {pct(s['P'])}%")
        result["holdeval"] = he

    if args.out:
        Path(args.out).write_text(json.dumps(result, ensure_ascii=False, default=float, indent=1), encoding="utf-8")
        print(f"\n저장: {args.out}")
    print(f"\n전체 {time.time() - t0:.0f}초")


if __name__ == "__main__":
    main()
