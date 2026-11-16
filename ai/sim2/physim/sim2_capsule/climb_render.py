"""Draw a climb pickle (climb_chain.py or climb_funny.py) as a GIF.
python climb_render.py <wall .sim.json> <climb.pkl> <out dir> [--person jaeyoung]
Writes <out dir>/moves.gif (two views: from behind and from the side) and moves.png. Runs on any machine with OpenGL
(the laptop); the server run only has to make the pickle."""
import argparse
import json
import pickle
from pathlib import Path

import request
import score

HERE = Path(__file__).parent
INPUTS = HERE.parent / "shared" / "inputs"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("wall", type=Path)
    ap.add_argument("pkl", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--person", default="jaeyoung")
    a = ap.parse_args()
    people = json.loads((INPUTS / "people.json").read_text(encoding="utf-8"))
    score.apply_human(json.loads((INPUTS / "human.json").read_text(encoding="utf-8")))
    score.apply_human(request.body_to_human(people[a.person]))
    score.FLAGGING = score.FOOT_ADJUST = False
    sim = score.make_sim(a.wall, 15.0, None)
    film = pickle.loads(a.pkl.read_bytes())["film"]
    a.out.mkdir(parents=True, exist_ok=True)
    score.render(sim, film, a.out)
    print(len(film), "프레임 ->", a.out / "moves.gif")


if __name__ == "__main__":
    main()
