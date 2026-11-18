"""A silly climb for fun (not a judgement): the same route, but the climber is upside down.
python climb_funny.py <wall .sim.json> <real_moves.json> <out.pkl> [--kind handstand|swap] [--person jaeyoung]
handstand: the hands stay on the hands' holds, the feet are in the air above the head (a handstand climb).
swap:      hands and feet trade holds (hands on the foot holds, feet on the hand holds), as far as the joints allow.
No judgement (the poses are made by IK alone, no statics, no human-pose prior); the GIF says so in its title.
Output: a pickle for climb_render.py."""
import argparse
import json
import pickle
from pathlib import Path

import numpy as np

import request
import score

HERE = Path(__file__).parent
INPUTS = HERE.parent / "shared" / "inputs"
STEPS = 8


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("wall", type=Path)
    ap.add_argument("moves", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--kind", default="handstand", choices=["handstand", "swap"])
    ap.add_argument("--person", default="jaeyoung")
    a = ap.parse_args()
    people = json.loads((INPUTS / "people.json").read_text(encoding="utf-8"))
    score.apply_human(json.loads((INPUTS / "human.json").read_text(encoding="utf-8")))
    score.apply_human(request.body_to_human(people[a.person]))
    score.FLAGGING = score.FOOT_ADJUST = False
    sim = score.make_sim(a.wall, 15.0, None)
    moves = json.loads(a.moves.read_text(encoding="utf-8"))["moves"]
    stances = [m["current"]["stance"] for m in moves] + [moves[-1]["candidates"][0]["stance"]]
    walls, keys = {}, []
    for k, st in enumerate(stances):
        req = {"current": {"stance": st}, "candidates": []}
        request.resolve(req, sim)
        s = request.stance_of(sim, req["current"]["stance"], set(), "skip", walls)
        if s:
            keys.append(s)
    hip_d = score.HUMAN["hip_d"]
    film, x = [], None
    for k, s in enumerate(keys):
        hands = {l: h for l, h in s.items() if l[1] == "H"} or {l: h for l, h in s.items()}
        if a.kind == "swap":
            fixed = {}
            for l, h in s.items():
                fixed[{"LH": "LF", "RH": "RF", "LF": "LH", "RF": "RH"}[l]] = h
            free = None
        else:
            fixed = hands
            c = np.mean([sim.target(h, l) for l, h in hands.items()], 0)
            n, up = sim.wall_axes(hands.values())
            side = np.cross(up, n)
            free = {"LF": c + 1.0 * up - 0.18 * side + 0.15 * n, "RF": c + 1.15 * up + 0.18 * side + 0.15 * n}
        if x is None:
            x0 = sim.ik(sim.initial_x(fixed), fixed, free, w=10, hip_d=hip_d, prior=False, style=False, w_free=300.0)[0]
        else:
            x0 = x
        xn = sim.ik(x0, fixed, free, hip_d=hip_d, prior=False, style=False, w_free=300.0)[0]
        shown = {"move": k + 1, "limb": "거꾸로" if a.kind == "swap" else "물구나무", "hold": "빨강 루트", "verdict": "borderline",
                 "why": "웃긴 영상: 물리 판정이 아니에요", "bridged": False}
        if x is None:
            film.append(({"x": xn, "contacts": dict(fixed), "phase": "funny", "t": 0.0, "worst": "-", "drift": 0.0}, shown))
        else:
            for i in range(1, STEPS + 1):
                xi = x + (xn - x) * i / STEPS
                film.append(({"x": xi, "contacts": dict(fixed), "phase": "funny", "t": 0.0, "worst": "-", "drift": 0.0}, shown))
        x = xn
        print("자세", k + 1, "/", len(keys), flush=True)
    a.out.write_bytes(pickle.dumps({"film": film, "moves": [{"funny": a.kind}]}))
    print("프레임", len(film), "->", a.out)


if __name__ == "__main__":
    main()
