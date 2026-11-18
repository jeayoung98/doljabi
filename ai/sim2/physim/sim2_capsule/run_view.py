"""Runs every request of the viewer list one candidate at a time (a process each, --jobs in parallel) and keeps the
one-page viewer (index.html) up to date while it runs: after each candidate its data/<id>.js and manifest.js are written.
usage: python run_view.py <out dir> [--jobs 6] [--groups real,cand,check,synth] [--limit-synth N] [--person jaeyoung]
Sources: out/view_src/real_moves.json (the real moves), shared/inputs/jaeyoung_1113/candidates.json, out/gif_set/*/request.json
(the checks), shared/requests_synth/*.json. Hold numbers are looked up by source_id, else hold_id (shared/08)."""
import argparse
import json
import shutil
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).parent
SHARED = HERE.parent / "shared"
WALL = SHARED / "inputs" / "1102-01-P2.sim.json"
LIMBS = ("lh", "rh", "lf", "rf")


def lookup_of(wall_json):
    S = json.loads(Path(wall_json).read_text(encoding="utf-8"))
    lk = {}
    for h in S["holds"]:
        if h.get("source_id"):
            lk.setdefault(str(h["source_id"]), str(h["num"]))
    for h in S["holds"]:
        lk.setdefault(str(h["hold_id"]), str(h["num"]))
    return lk, [str(h["num"]) for h in S["holds"] if h["role"] == "target"]


def guessed_foot(*stances):
    """True when a stance has a wall contact whose place is unknown (near null) or a hold id null (shared/01)."""
    return any((c.get("type") == "wall" and c.get("point") is None and c.get("near") is None) or (c.get("type") == "hold" and c.get("id") is None)
               for st in stances for c in st.values())


def describe(cur, cand, lk):
    """(moved limbs 'lh+rf', the hold the last moved limb goes to, all hold numbers in the two stances)."""
    moved, to, holds = [], None, []
    num = lambda c: lk.get(str(c.get("id", c.get("near", {}).get("hold") if isinstance(c.get("near"), dict) else c.get("near"))))
    for l in LIMBS:
        a, b = cur.get(l, {}), cand.get(l, {})
        for c in (a, b):
            if c.get("type") == "hold" or c.get("near") is not None:
                n = num(c)
                if n and n not in holds:
                    holds.append(n)
        if a != b:
            moved.append(l)
            if b.get("type") == "hold":
                to = num(b)
    return "+".join(moved), to, holds


def collect(args, lk):
    items = []
    if "real" in args.groups:
        d = json.loads((HERE / "out" / "view_src" / "real_moves.json").read_text(encoding="utf-8"))
        for m in d["moves"]:
            cand = m["candidates"][0]
            moved, to, holds = describe(m["current"]["stance"], cand["stance"], lk)
            items.append({"id": f"real_{m['move_no']:02d}", "group": "real", "label": f"{m['move_no']}. {m['moved']} (프레임 {m['from_frame']}~{m['to_frame']})",
                          "req": {"wall": "1102-01-P2", "current": m["current"], "candidates": [{"id": f"real_{m['move_no']}", "stance": cand["stance"]}]},
                          "wall": WALL, "moved": moved, "to": to, "holds": holds, "problem": "P2", "expected": "pass(성공한 동작)",
                          "guess": guessed_foot(m["current"]["stance"], cand["stance"])})
    if "real" in args.groups and args.air_guess:
        d = json.loads((HERE / "out" / "view_src" / "real_moves.json").read_text(encoding="utf-8"))
        g = lambda st: {l: ({"type": "wall", "near": None} if c.get("type") == "air" and l in ("lf", "rf") else c) for l, c in st.items()}
        for m in d["moves"]:
            cand = m["candidates"][0]
            cur, cs = g(m["current"]["stance"]), g(cand["stance"])
            if cur == m["current"]["stance"] and cs == cand["stance"]:
                continue                                   # no air foot: same as real_NN
            moved, to, holds = describe(cur, cs, lk)
            items.append({"id": f"realg_{m['move_no']:02d}", "group": "real", "label": f"{m['move_no']}. {m['moved']} (공중 발 → 자리 추정)",
                          "req": {"wall": "1102-01-P2", "current": {"stance": cur}, "candidates": [{"id": f"realg_{m['move_no']}", "stance": cs}]},
                          "wall": WALL, "moved": moved, "to": to, "holds": holds, "problem": "P2", "expected": "pass(성공한 동작)", "guess": True})
    if "cand" in args.groups:
        d = json.loads((SHARED / "inputs" / "jaeyoung_1113" / "candidates.json").read_text(encoding="utf-8"))
        for r in d["requests"]:
            for c in r["candidates"]:
                moved, to, holds = describe(r["current"]["stance"], c["stance"], lk)
                ex = "pass(재영 거름 통과)" if c.get("coarse_pass") else f"걸러짐: {c.get('coarse_reason')}"
                items.append({"id": f"cand_s{r['step']}_{c['id']}", "group": "cand", "label": f"s{r['step']} #{c['id']} {c.get('move', '')}",
                              "req": {"wall": "1102-01-P2", "current": r["current"], "candidates": [{"id": f"s{r['step']}_{c['id']}", "stance": c["stance"]}]},
                              "wall": WALL, "moved": moved, "to": to, "holds": holds, "problem": "P2", "expected": ex})
    if "check" in args.groups:
        for f in sorted((HERE / "out" / "gif_set").glob("*/request.json")):
            r = json.loads(f.read_text(encoding="utf-8"))
            c = r["candidates"][0]
            moved, to, holds = describe(r["current"]["stance"], c["stance"], lk)
            kind = f.parent.name.split("_")[0]
            items.append({"id": "check_" + f.parent.name, "group": "check", "label": f.parent.name, "req": r, "wall": WALL,
                          "moved": moved, "to": to, "holds": holds, "problem": "P2",
                          "expected": {"pass": "pass(가정)", "dyn": "dynamic/경계", "fail": "fail"}.get(kind, "?")})
    if "sure" in args.groups:                             # 재영님's "sure to fail" moves (shared/inputs/jaeyoung_1113/sure_fail.json)
        d = json.loads((SHARED / "inputs" / "jaeyoung_1113" / "sure_fail.json").read_text(encoding="utf-8"))
        for r in d["requests"]:
            moved, to, holds = describe(r["current"]["stance"], r["candidate"]["stance"], lk)
            items.append({"id": f"sure_{r['id']}", "group": "sure", "label": f"{r['move']} ({r['why_fail']})",
                          "req": {"wall": "1102-01-P2", "current": r["current"], "candidates": [{"id": f"sure_{r['id']}", "stance": r["candidate"]["stance"]}]},
                          "wall": WALL, "moved": moved, "to": to, "holds": holds, "problem": "P2", "expected": "fail(재영님 확실한 실패)"})
    if "synth" in args.groups:
        files = sorted((SHARED / "requests_synth").glob("1102-01-P*_*.json"))
        if args.limit_synth is not None:
            files = files[:args.limit_synth]
        for f in files:
            r = json.loads(f.read_text(encoding="utf-8"))
            wall = SHARED.parent / r["wall_file"]
            lk2, _ = lookup_of(wall)
            c = r["candidates"][0]
            moved, to, holds = describe(r["current"]["stance"], c["stance"], lk2)
            s = r["synth"]
            items.append({"id": "synth_" + f.stem, "group": "synth", "label": f"{f.stem} {s['moved']}→{s['to']}", "req": r, "wall": wall,
                          "moved": moved, "to": to, "holds": holds, "problem": r["wall"].split("-")[-1],
                          "expected": {"impossible": "불가능", "possible": "가능"}.get(s["expected"], "모름"), "file": f.stem})
    return items


class Manifest:
    def __init__(self, out, items, targets):
        self.out, self.lock = out, threading.Lock()
        self.m = {"updated": 0, "targets": targets, "items": [
            {k: it.get(k) for k in ("id", "group", "label", "moved", "to", "holds", "problem", "expected", "file", "guess")} | {"status": "pending"} for it in items]}
        self.index = {x["id"]: x for x in self.m["items"]}
        try:                                          # keep what an earlier run already finished (status, verdict, ...)
            old = (out / "manifest.js").read_text(encoding="utf-8")
            for o in json.loads(old[len("window.PV_MANIFEST="):-1])["items"]:
                if o["id"] in self.index and o.get("status") in ("done", "skipped") and (out / "data" / f"{o['id']}.js").exists():
                    self.index[o["id"]].update({k: v for k, v in o.items() if k not in ("label", "holds", "moved", "to", "problem", "expected", "file", "guess", "group", "id")})
        except Exception:
            pass
        self.write()

    def write(self):
        from viewall import write_js
        self.m["updated"] = time.time()
        write_js(self.out / "manifest.js", "PV_MANIFEST", self.m)

    def set(self, id_, **kw):
        with self.lock:
            self.index[id_].update(kw)
            self.write()


def run_item(it, args, man):
    id_ = it["id"]
    d = args.out / "raw" / id_
    d.mkdir(parents=True, exist_ok=True)
    (d / "request.json").write_text(json.dumps(it["req"], ensure_ascii=False), encoding="utf-8")
    man.set(id_, status="running")
    meta = {k: it.get(k) for k in ("id", "group", "label", "moved", "to", "holds", "problem", "expected", "file")}
    t0 = time.time()
    cmd = [sys.executable, str(HERE / "request.py"), str(it["wall"]), str(d / "request.json"), "--person", args.person, "--jobs", "1",
           "--missing-hold", "skip", "--holds-shape", args.shape, "--out", str(d)]
    if not args.no_view:                              # 3D frames cost time: --no-view grades only (verdict, stage, why in the manifest)
        cmd += ["--view-out", str(args.out), "--view-meta", json.dumps(meta, ensure_ascii=False)]
    log = (d / "run.log").open("w", encoding="utf-8")
    subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, check=False, env={**__import__("os").environ, "PYTHONUTF8": "1"})
    log.close()
    row = {}
    try:
        row = json.loads((d / "response.json").read_text(encoding="utf-8"))["candidates"][0]
    except Exception:
        pass
    if (args.no_view or (args.out / "data" / f"{id_}.js").exists()) and row.get("verdict"):
        man.set(id_, status="done", verdict=row["verdict"], code=row.get("code"), effort=row.get("effort"), why=row.get("why"),
                ts=int(time.time()), seconds=round(time.time() - t0))
    else:
        man.set(id_, status="skipped", verdict=None, why=row.get("why") or "채점하지 못했어요 (run.log 확인)", ts=int(time.time()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out", type=Path)
    ap.add_argument("--jobs", type=int, default=6)
    ap.add_argument("--groups", default="real,cand,check,synth")
    ap.add_argument("--limit-synth", type=int)
    ap.add_argument("--run-groups", help="compute only these groups now (the list still shows all of --groups)")
    ap.add_argument("--person", default="jaeyoung")
    ap.add_argument("--shape", default="mesh", choices=["box", "hulls", "mesh"], help="how holds are drawn (grading is the same); hulls on the server (no meshes there)")
    ap.add_argument("--air-guess", action="store_true", help="also run each real move again with its air feet as a wall spot below the pelvis (ids realg_NN)")
    ap.add_argument("--ids", help="only these item ids, comma separated (e.g. real_01,sure_0)")
    ap.add_argument("--no-view", action="store_true", help="grade only: no 3D frames (data/<id>.js), much faster; the verdicts are the same")
    ap.add_argument("--no-scene", action="store_true", help="server run: only data/<id>.js and manifest.js, no index.html / wall.js / skin.js")
    ap.add_argument("--scene-only", action="store_true", help="only write index.html, wall.js, skin.js and an all-pending manifest")
    args = ap.parse_args()
    args.out = args.out.resolve()
    args.groups = args.groups.split(",")
    args.jobs = min(args.jobs, 32)                    # server limit raised 16 -> 32 on 11/17 (주하님)
    lk, targets = lookup_of(WALL)
    items = collect(args, lk)
    if args.ids:                                      # the manifest then lists only these (progress n/total is of them)
        items = [it for it in items if it["id"] in args.ids.split(",")]
    args.out.mkdir(parents=True, exist_ok=True)
    if not args.no_scene:
        shutil.copy(HERE / "viewall_template.html", args.out / "index.html")
    for f in ("three.min.js", "OrbitControls.js"):
        if (HERE / "lib" / f).exists():
            shutil.copy(HERE / "lib" / f, args.out / f)
    import os
    os.environ["SIM2_SHAPE"] = args.shape
    import score
    import viewall
    score.apply_human(json.loads((SHARED / "inputs" / "human.json").read_text(encoding="utf-8")))
    people = json.loads((SHARED / "inputs" / "people.json").read_text(encoding="utf-8"))
    import request
    score.apply_human(request.body_to_human(people[args.person]))
    sim = score.make_sim(WALL, None)
    import numpy as np
    facing = np.mean([R[:, 2] for _, R, _ in sim.panels], 0)
    facing /= np.linalg.norm(facing)
    side = np.cross([0, 0, 1.0], facing)
    side /= np.linalg.norm(side)
    if not args.no_scene:
        viewall.write_scene(sim, args.out, {"out": [round(float(v), 4) for v in facing], "side": [round(float(v), 4) for v in side],
                                        "target": [-0.5, 0.3, 1.8]})
    man = Manifest(args.out, items, targets)
    print(f"{len(items)} items -> {args.out}")
    if args.scene_only:
        return
    with ThreadPoolExecutor(args.jobs) as pool:
        todo = [it for it in items if not args.run_groups or it["group"] in args.run_groups.split(",")]
        list(pool.map(lambda it: run_item(it, args, man), todo))
    print("done")


if __name__ == "__main__":
    main()
