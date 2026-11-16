"""The whole climb as one chain of moves (for a presentation GIF), not one move at a time.
python climb_chain.py <wall .sim.json> <real_moves.json> <out.pkl> [--person jaeyoung] [--silly 2,6,9] [--max-moves N]
--silly: after these moves (1-based) a silly move of the kind the synthetic candidates had (see SILLY) is tried from the stance
there; the first one the grader calls possible (pass / borderline / dynamic) is drawn, then the climber goes back to the real stance
and the route goes on. Silly frames are marked silly=True in the row (the title says so). --max-moves: only the first N moves (a test).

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
PICK = ("pass", "borderline", "dynamic")


def silly_candidates(sim, stance):
    """Silly moves from this stance, in the kinds the synthetic candidates had: (title, target stance as sim names).
    A  a foot onto the hold a hand is on (P2-028: the knee goes to the chest)
    B  a hand down onto the hold a foot is on (P2-019)
    C  a foot to a hold higher than the hands (P2-027)
    D  the other foot onto the hold the other hand is on"""
    tg = [h for h, i in sim.hold_info.items() if not i["no_contact"]]
    used = {sim.base(h) for h in stance.values()}
    out = []
    if "LH" in stance and "LF" in stance and sim.base(stance["LH"]) != sim.base(stance["LF"]):
        out.append(("발을 손이 잡은 홀드에", {**stance, "LF": sim.base(stance["LH"])}))
    if "RH" in stance and "RF" in stance and sim.base(stance["RH"]) != sim.base(stance["RF"]):
        out.append(("손을 발 홀드까지 내림", {**stance, "RH": sim.base(stance["RF"])}))
    hz = [sim.target(h, l)[2] for l, h in stance.items() if l[1] == "H"]
    if hz:
        hold_z = {h: sim.target(h, "LF")[2] for h in tg if h not in used}
        above = sorted((h for h, z in hold_z.items() if z > max(hz) + 0.15), key=lambda h: hold_z[h])
        if above and "RF" in stance:
            out.append(("발을 손보다 높이", {**stance, "RF": above[0]}))
    if "RH" in stance and "RF" in stance and sim.base(stance["RH"]) != sim.base(stance["RF"]):
        out.append(("오른발을 오른손 홀드에", {**stance, "RF": sim.base(stance["RH"])}))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("wall", type=Path)
    ap.add_argument("moves", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--person", default="jaeyoung")
    ap.add_argument("--silly", default="", help="after which moves (1-based, comma separated) to try a silly move")
    ap.add_argument("--max-moves", type=int)
    a = ap.parse_args()
    silly_after = {int(v) for v in a.silly.split(",") if v}
    people = json.loads((INPUTS / "people.json").read_text(encoding="utf-8"))
    score.apply_human(json.loads((INPUTS / "human.json").read_text(encoding="utf-8")))
    score.apply_human(request.body_to_human(people[a.person]))
    score.FLAGGING = score.FOOT_ADJUST = False
    sim = score.make_sim(a.wall, 15.0, None)
    moves = json.loads(a.moves.read_text(encoding="utf-8"))["moves"]
    if a.max_moves:
        moves = moves[:a.max_moves]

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
        shown = {"move": k + 1, "limb": "+".join(row["changed"]) or "-", "hold": "", "verdict": row["verdict"], "why": row["why"],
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
        if k + 1 in silly_after:                                   # a silly move and back
            real_stance, real_x = dict(stance), x
            for title, target in silly_candidates(sim, stance):
                r2, f2 = request.grade_candidate(sim, real_x, real_stance, {l: sim.base(h) for l, h in target.items()})
                print(f"  웃긴 동작 '{title}': {r2['verdict']} {r2['effort']}", flush=True)
                if r2["verdict"] not in PICK or not f2:
                    continue
                sh = {"move": f"웃김{k + 1}", "limb": "+".join(r2["changed"]) or "-", "hold": title, "verdict": r2["verdict"],
                      "why": "웃긴 동작(합성 후보 방식), 판정은 가능", "silly": True}
                film.extend((f, sh) for f in f2)
                back_x, back_f = f2[-1]["x"], None
                r3, f3 = request.grade_candidate(sim, back_x, {l: sim.base(h) for l, h in target.items()}, real_stance)
                if r3["verdict"] == "fail" or not f3:                # could not go back by the grader: bridge
                    xn = sim.ik(back_x, real_stance, hip_d=score.HUMAN["hip_d"], prior=False)[0]
                    f3 = sim.shift(back_x, xn, real_stance, 8, "bridge", None, hip_d=score.HUMAN["hip_d"])
                film.extend((f, {**sh, "why": "웃긴 동작 뒤 원래 자세로 돌아옴"}) for f in f3)
                x = f3[-1]["x"]
                summary.append({"id": f"웃김{k + 1}", "moved": r2["changed"], "verdict": r2["verdict"], "effort": r2["effort"],
                                "title": title, "silly": True})
                break
    clean = []
    for f, r in film:                                              # drop what a pickle does not need
        clean.append(({k: v for k, v in f.items() if k in ("x", "contacts", "phase", "drift", "pen", "hit", "t", "worst", "hint", "ham", "ham_what")},
                      r))
    a.out.write_bytes(pickle.dumps({"film": clean, "moves": summary}))
    print("프레임", len(clean), "->", a.out)


if __name__ == "__main__":
    main()
