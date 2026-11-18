"""Runs 정재영님's new-video requests (shared/inputs/sim_send_1116) one request file per process, all candidates of a file in that
process (request.py --jobs 1, so the 3D frames are kept for the viewer), N files in parallel.
usage: python run_send.py <in dir>:<out dir> [<in dir>:<out dir> ...] [--jobs 14]
Each request file F gives <out>/<F>/response.json and <out>/<F>/data/<candidate id>.js (viewall frames); <out>/logs/<F>.log.
The wall is the file's "wall" (1102-01-P2 / P4). Also writes <out>/scene_<wall>/wall.js + skin.js once per wall (holds as hulls).
Options of the grader come from the environment (e.g. SIM2_HANDFIT=1 SIM2_WRISTFIX=1 SIM2_VIEW_HOOK=1). An out dir that already
exists stops the run (a rerun would compute everything again)."""
import argparse
import json
import os
import subprocess
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
INPUTS = HERE.parent / "shared" / "inputs"


def scene(wall, out):
    import numpy as np
    import request
    import score
    import viewall
    score.apply_human(json.loads((INPUTS / "human.json").read_text(encoding="utf-8")))
    score.apply_human(request.body_to_human(json.loads((INPUTS / "people.json").read_text(encoding="utf-8"))["jaeyoung"]))
    sim = score.make_sim(INPUTS / f"{wall}.sim.json", None)
    facing = np.mean([R[:, 2] for _, R, _ in sim.panels], 0)
    facing /= np.linalg.norm(facing)
    side = np.cross([0, 0, 1.0], facing)
    side /= np.linalg.norm(side)
    out.mkdir(parents=True, exist_ok=True)
    viewall.write_scene(sim, out, {"out": [round(float(v), 4) for v in facing], "side": [round(float(v), 4) for v in side],
                                   "target": [-0.5, 0.3, 1.8]})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("pairs", nargs="+")
    ap.add_argument("--jobs", type=int, default=14)
    a = ap.parse_args()
    os.environ["SIM2_SHAPE"] = "hulls"
    todo, walls = [], set()
    for p in a.pairs:
        src, out = (Path(x).expanduser().resolve() for x in p.split(":"))
        if out.exists():
            sys.exit(f"STOP: {out} 가 이미 있어요 (같은 폴더로 다시 돌리지 않아요)")
        (out / "logs").mkdir(parents=True)
        for f in sorted(src.glob("*.json")):
            w = json.loads(f.read_text(encoding="utf-8"))["wall"]
            todo.append((f, out, w))
            walls.add((w, out))
    for w, out in sorted(walls):
        scene(w, out / f"scene_{w}")
    n, lock = [0], threading.Lock()

    def one(t):
        f, out, w = t
        d = out / f.stem
        with (out / "logs" / f"{f.stem}.log").open("w", encoding="utf-8") as log:
            subprocess.run([sys.executable, str(HERE / "request.py"), str(INPUTS / f"{w}.sim.json"), str(f), "--person", "jaeyoung",
                            "--missing-hold", "skip", "--jobs", "1", "--holds-shape", "hulls", "--view-out", str(d), "--out", str(d)],
                           stdout=log, stderr=subprocess.STDOUT, cwd=HERE, env={**os.environ, "PYTHONUTF8": "1"})
        with lock:
            n[0] += 1
            print(f"{n[0]}/{len(todo)} {f.stem} {'ok' if (d / 'response.json').exists() else '실패 (logs 확인)'}", flush=True)

    print(f"{len(todo)} files, jobs {min(a.jobs, 16)}", flush=True)
    with ThreadPoolExecutor(min(a.jobs, 16)) as pool:
        list(pool.map(one, todo))
    print("done", flush=True)


if __name__ == "__main__":
    main()
