"""The whole climb as one chain of moves (for a presentation GIF), not one move at a time.
python climb_chain.py <wall .sim.json> <real_moves.json> <out.pkl> [--person jaeyoung]

real_moves.json = the moves of one real climb in order (재영님's file: move k's `current` is the stance after move k-1).
The body pose after each move is the start pose of the next one (request.grade_candidate takes the end frame's x on),
so the animation is continuous. A move that fails (or whose start cannot be solved) is bridged with IK only (the contacts
held, the pelvis led to the next stance) and marked bridged=True in the frame's row: the picture shows the route the sim could
build, the verdict of each move stays in the row. The judgement options are the usual SIM2_* environment variables.
Output: a pickle {"film": [(frame, row)], "moves": [per move: id, verdict, bridged]} for climb_render.py (any machine)."""
import argparse
import json
import pickle
import sys
from pathlib import Path

import numpy as np

import request
import score

HERE = Path(__file__).parent
INPUTS = HERE.parent / "shared" / "inputs"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("wall", type=Path)
    ap.add_argument("moves", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--person", default="jaeyoung")
    a = ap.parse_args()
    people = json.loads((INPUTS / "people.json").read_text(encoding="utf-8"))
    score.apply_human(json.loads((INPUTS / "human.json").read_text(encoding="utf-8")))
    score.apply_human(request.body_to_human(people[a.person]))
    score.FLAGGING = score.FOOT_ADJUST = False
    sim = score.make_sim(a.wall, 15.0, None)
    moves = json.loads(a.moves.read_text(encoding="utf-8"))["moves"]

    walls, film, summary = {}, [], []
    stance, x = None, None
    for k, mv in enumerate(moves):
        req = {"current": mv["current"], "candidates": [{"id": k, "stance": mv["candidates"][0]["stance"]}]}
        request.resolve(req, sim)
        cur = request.stance_of(sim, req["current"]["stance"], set(), "skip", walls)
        tgt = request.stance_of(sim, req["candidates"][0]["stance"], set(), "skip", walls)
        if cur is None or tgt is None:
            summary.append({"id": k + 1, "verdict": None, "bridged": True, "why": "홀드를 못 읽음"})
            continue
        if stance is None:                                         # the very first stance: solve it
            stance = {}
            for limb, hold in cur.items():
                name, why = request.seat(sim, stance, limb, hold)
                stance[limb] = name
            x, drift, pen, f0 = request.solve_start(sim, stance)
            if not request.start_ok(drift, pen, f0) and getattr(sim, "lookup", None):
                x, drift, pen, f0 = request.choose_spots(sim, stance, (x, drift, pen, f0))
            film.append((f0, None))
        row, frames = request.grade_candidate(sim, x, stance, tgt)
        shown = {"move": k + 1, "limb": "+".join(row["changed"]) or "-", "hold": None, "verdict": row["verdict"], "why": row["why"],
                 "bridged": False}
        ok = row["verdict"] != "fail" and frames
        if not ok:                                                 # bridge with IK only so the climb goes on
            new_stance = {}
            for limb, hold in tgt.items():
                name, _ = request.seat(sim, new_stance, limb, hold)
                new_stance[limb] = name
            xn = sim.ik(x, new_stance, hip_d=score.HUMAN["hip_d"], prior=False)[0]
            frames = sim.shift(x, xn, new_stance, 8, "bridge", None, hip_d=score.HUMAN["hip_d"])
            shown["bridged"] = True
            stance = new_stance
        else:
            stance = dict(tgt)
        for f in frames:
            film.append((f, shown))
        x = frames[-1]["x"]
        summary.append({"id": k + 1, "moved": row["changed"], "verdict": row["verdict"], "effort": row["effort"],
                        "bridged": shown["bridged"]})
        print(f"동작 {k + 1}: {row['verdict']} {row['effort']} {'(이어 붙임)' if shown['bridged'] else ''} {len(frames)}프레임", flush=True)
    clean = []
    for f, r in film:                                              # drop what a pickle does not need
        clean.append(({k: v for k, v in f.items() if k in ("x", "contacts", "phase", "drift", "pen", "hit", "t", "worst", "hint", "ham", "ham_what")},
                      r))
    a.out.write_bytes(pickle.dumps({"film": clean, "moves": summary}))
    print("프레임", len(clean), "->", a.out)


if __name__ == "__main__":
    main()
