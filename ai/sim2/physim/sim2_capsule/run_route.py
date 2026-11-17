"""재영님 루트(route_send: 스타트→탑까지 이어 붙인 자세)를 한 줄로 이어지는 시뮬 동작으로 돌려 3D 보기 데이터를 남긴다.
python run_route.py <루트 폴더> [<루트 폴더> ...] --out <새 out 폴더> [--jobs 3]

루트 폴더 = route.json (stances[0] 시작, stances[t] t번째 동작 뒤 자세, 마지막 탑, wall 1102-01-P2/P4). 루트마다 프로세스 하나
(동작이 앞 동작의 끝 자세에서 이어지므로 한 루트 안은 차례대로). 판정은 climb_chain.py 와 같다: 단계마다 request.grade_candidate,
실패하면 IK 로 이어 붙이고(bridged) 다음 단계로 간다. 판정 옵션은 평소 SIM2_* 환경변수(예: SIM2_HANDFIT=1 SIM2_WRISTFIX=1
SIM2_VIEW_HOOK=1, 새 규칙이 생기면 그 변수만 더함).
남기는 것 (단계마다 바로 써서 중간에 멈춰도 거기까지 남음): <out>/<루트>/index.html (viewall_template 3D 보기),
data/<루트>__sNN.js (단계 NN 프레임, s00 = 시작 자세), manifest.js, wall.js·skin.js, summary.json, progress.txt ("t/N" 또는 "끝"),
<out>/logs/<루트>.log. GIF 는 이 보기를 노트북 브라우저에서 tools/gif/gifcap.js 의 makeRoute 로 만든다.
out 폴더가 이미 있으면 멈춘다."""
import argparse
import json
import os
import re
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
INPUTS = HERE.parent / "shared" / "inputs"
LIMB = {"LH": "왼손", "RH": "오른손", "LF": "왼발", "RF": "오른발"}


def where(raw, name):
    """Label of a contact: the hold as route.json names it (H133, R21-5, N02; the sim's own number otherwise), or 벽(H132 옆) for a point on the bare wall (route.json type wall, near), or 허공."""
    kind = (raw or {}).get("type")
    return f"벽({raw.get('near')} 옆)" if kind == "wall" else "허공" if kind == "air" else raw.get("id", name) if kind == "hold" else name


def one(route_dir: Path, d: Path):
    import numpy as np
    import request
    import run_send
    import score
    import viewall
    R = json.loads((route_dir / "route.json").read_text(encoding="utf-8"))
    wall, name = R["wall"], route_dir.name
    run_send.scene(wall, d)                                       # wall.js + skin.js (also sets the person)
    people = json.loads((INPUTS / "people.json").read_text(encoding="utf-8"))
    score.apply_human(json.loads((INPUTS / "human.json").read_text(encoding="utf-8")))
    score.apply_human(request.body_to_human({**people["jaeyoung"], **(R.get("body") or {})}))
    score.FLAGGING = score.FOOT_ADJUST = False
    sim = score.make_sim(INPUTS / f"{wall}.sim.json", 15.0, None)
    targets = sorted(k for k, v in sim.hold_info.items() if not v["no_contact"])
    st = R["stances"]
    N = len(st) - 1
    items, summary, walls = [], [], {}

    def save(t, film, row, label):
        iid = f"{name}__s{t:02d}"
        meta = {"id": iid, "group": name, "label": label}
        viewall.write_js(d / "data" / f"{iid}.js", "PV", viewall.item_data(sim, film, meta, row, {}, targets), key=iid)
        items.append({"id": iid, "group": name, "label": label, "moved": "+".join(row.get("changed", [])), "status": "done",
                      "verdict": row.get("verdict"), "effort": row.get("effort"), "why": row.get("why", ""), "ts": t + 1})
        viewall.write_js(d / "manifest.js", "PV_MANIFEST", {"updated": t + 1, "targets": [], "items": items})
        (d / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1, default=lambda o: o.item()), encoding="utf-8")
        (d / "progress.txt").write_text(f"{t}/{N}", encoding="utf-8")

    def resolved(stance):
        req = {"current": {"stance": stance}, "candidates": []}
        request.resolve(req, sim)
        return request.stance_of(sim, req["current"]["stance"], set(), "skip", walls)

    given = resolved(st[0]["stance"])
    stance = {}
    for limb, hold in (given or {}).items():
        nm, _ = request.seat(sim, stance, limb, hold)
        stance[limb] = nm
    x, drift, pen, f0 = request.solve_start(sim, stance)
    if not request.start_ok(drift, pen, f0) and getattr(sim, "lookup", None):
        x, drift, pen, f0 = request.choose_spots(sim, stance, (x, drift, pen, f0))
    solved = request.start_ok(drift, pen, f0)
    why0 = "" if solved else f"손발 이탈 {100 * drift:.1f} cm, 관통 {100 * pen:.1f} cm, 부하 {f0['t']}"
    eff0 = f0["t"] if np.isfinite(f0["t"]) else None
    summary.append({"step": 0, "start_solved": bool(solved), "effort": eff0, "why": why0})
    save(0, [(f0, None)], {"verdict": "pass" if solved else None, "effort": eff0, "why": why0 or "시작 자세 풀림", "changed": []},
         f"시작 자세 ({'풀림' if solved else '못 풂, 그래도 이어 감'})")
    print(f"{name} 시작 자세: {'풀림' if solved else '못 풂'} {why0}", flush=True)
    last = f0
    for t in range(1, N + 1):
        tgt = resolved(st[t]["stance"])
        if tgt is None:
            summary.append({"step": t, "verdict": None, "why": "홀드를 못 읽음", "bridged": True})
            print(f"{name} 단계 {t}/{N}: 홀드를 못 읽음 (건너뜀)", flush=True)
            continue
        row, frames = request.grade_candidate(sim, x, stance, tgt)
        bridged = row["verdict"] == "fail" or not frames
        if bridged:                                               # IK only, so the climb goes on (as climb_chain.py)
            new = {}
            for limb, hold in tgt.items():
                nm, _ = request.seat(sim, new, limb, hold)
                new[limb] = nm
            xn = sim.ik(x, new, hip_d=score.HUMAN["hip_d"], prior=False)[0]
            frames = sim.shift(x, xn, new, 8, "bridge", None, hip_d=score.HUMAN["hip_d"])
            stance = new
        else:
            stance = dict(tgt)
        moved = "+".join(LIMB.get(l, l) for l in row["changed"]) or "그대로"
        hold = [where(st[t]["stance"].get(l.lower()), tgt[l]) for l in row["changed"] if tgt.get(l)]
        label = f"단계 {t}/{N} · {moved} → {hold[-1] if hold else '허공'}" + (" (실패 → 이어 붙임)" if bridged else "")
        shown = {"move": t, "limb": moved, "hold": hold[-1] if hold else "", "verdict": row["verdict"], "why": row["why"]}
        summary.append({"step": t, "moved": row["changed"], "verdict": row["verdict"], "effort": row["effort"], "why": row["why"],
                        "bridged": bridged})
        save(t, [(last, None)] + [(f, shown) for f in frames], row, label)
        last, x = frames[-1], frames[-1]["x"]
        print(f"{name} 단계 {t}/{N}: {score.LABEL.get(row['verdict'], '채점 안 함')} {row['effort']}"
              f"{' (이어 붙임)' if bridged else ''} {len(frames)}프레임", flush=True)
    (d / "progress.txt").write_text("끝", encoding="utf-8")
    t = (HERE / "viewall_template.html").read_text(encoding="utf-8")
    t = re.sub(r"const GROUPS = \{.*?\};", "const GROUPS = " + json.dumps({name: f"{name} ({wall}, {N}단계)"}, ensure_ascii=False) + ";", t, count=1)
    (d / "index.html").write_text(t.replace("채점 시뮬 자세 보기", f"루트 {name}"), encoding="utf-8")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("routes", nargs="*", type=Path)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--jobs", type=int, default=3)
    ap.add_argument("--one", nargs=2, type=Path, help=argparse.SUPPRESS)
    a = ap.parse_args()
    if a.one:
        return one(a.one[0].resolve(), a.one[1].resolve())
    out = a.out.expanduser().resolve()
    if out.exists():
        sys.exit(f"STOP: {out} 가 이미 있어요 (같은 폴더로 다시 돌리지 않아요)")
    (out / "logs").mkdir(parents=True)
    routes = [r.expanduser().resolve() for r in a.routes]
    print(f"루트 {len(routes)}개, jobs {min(a.jobs, 12)}", flush=True)

    def run(r):
        with (out / "logs" / f"{r.name}.log").open("w", encoding="utf-8") as log:
            p = subprocess.run([sys.executable, str(Path(__file__).resolve()), "--one", str(r), str(out / r.name)],
                               stdout=log, stderr=subprocess.STDOUT, cwd=HERE, env={**os.environ, "PYTHONUTF8": "1"})
        print(f"{r.name} {'끝' if p.returncode == 0 else '실패 (logs 확인)'}", flush=True)

    with ThreadPoolExecutor(min(a.jobs, 12)) as pool:
        list(pool.map(run, routes))
    print("done", flush=True)


if __name__ == "__main__":
    main()
