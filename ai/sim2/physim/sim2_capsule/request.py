"""Grade a request in the next-pose team's format (Notion "다음 자세 후보 → 물리 시뮬 전달 형식", 11/11 proposal):
one current stance and several candidate next stances, contacts given by hold id.

python request.py wall.xml request.json [--person jaeyoung] [--people people.json] [--human human.json]
                  [--holds holds.json] [--missing-hold ask|air|skip|stop] [--jobs N] [--gif] [--out DIR]
people.json and human.json default to the copies the three sims share (../shared/inputs/); the result goes to
out/<request file name>/response.json next to this file unless --out is given.

Each candidate is graded on its own, starting from the solved current pose. Contacts are hard: the sim does not
swap in a smear, a flag or an extra foot move here (score.FLAGGING / FOOT_ADJUST off); a foot on the bare wall or
in the air has to come in the stance as {"type": "wall"} / {"type": "air"}.
Person: human.json, then the profile --person names in people.json, then the request's "body"; anything not
given stays at the sim's default. "extra_holds": {"n3": [x, y, z]} adds holds known only by coordinates (m).
Scene coordinates are taken to be the sim's world (m, z up, floor z = 0).

ponytail: joints2d / camera are ignored and joints3d is not filled in yet (on hold); feasible / reason follow
FEASIBLE below until the team decides. Several limbs changing in one candidate: every order is tried, one limb at
a time, and the best result counts (two limbs: both orders always; three or more: stop at the first pass; four
limbs changing: only the first MAX_ORDERS of the 24 orders).
"""
import os
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(v, "1")                     # one core per candidate; the pool gives the parallelism
import argparse
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from itertools import permutations
from pathlib import Path

import numpy as np

import score

LIMB = {"lh": "LH", "rh": "RH", "lf": "LF", "rf": "RF"}
STEP_ORDER = ("LF", "RF", "LH", "RH")                 # when several limbs change: the first order tried (feet first)
MAX_ORDERS = 6                                        # orders tried when several limbs change (2 limbs: 2, 3 limbs: 6)
# Our verdict -> the format's feasible. Provisional: the format wants only certain rejections to say false.
FEASIBLE = {"pass": True, "borderline": True, "dynamic": True, "fail": False}
INPUTS = Path(__file__).resolve().parent.parent / "shared" / "inputs"   # files the three sims share
WALL_OFF = 0.05                                       # a "wall" point further than this from the wall is noted, m
SKIP = object()                                       # a contact on a missing hold, policy "skip"


def body_to_human(body: dict) -> dict:
    """The format's body (height_m, wingspan_m, mass_kg, optional strength_upper / strength_lower and any
    human.json key) as human.json values. Wingspan becomes the ratio the body model takes."""
    out = {k: v for k, v in body.items() if k in score.HUMAN}
    if "height_m" in body:
        out["height"] = body["height_m"]
    if "mass_kg" in body:
        out["mass"] = body["mass_kg"]
    if "wingspan_m" in body:
        out["ape"] = body["wingspan_m"] / out.get("height", score.HUMAN["height"])
    return out


def resolve(req: dict, sim) -> None:
    """Request holds as the sim names them (real wall, shared/08, 01).
    - a hold number is looked up by source_id first, else hold_id (shared/tools/wall_geom.find_hold); one that is neither
      stays '?<id>' and is treated as a hold that is not in the map (bad_input);
    - {"type":"wall","near":N,"dx_cm","dy_cm"}: the spot dx to the right, dy up of hold N's centre, along the wall
      (right = up x outward normal, as seen facing the wall; up = against gravity, projected on the wall);
    - {"type":"wall","near":null} (a foot on the wall, place unknown) and {"type":"hold","id":null} (outside the format, same
      meaning): a spot on the wall below the pelvis, picked here (below the lowest hand hold, beside the others, 1.0 m
      under it, left foot 15 cm left / right foot 15 cm right) and noted in req["_notes"] (-> response "notes").
    The dummy wall names its holds itself: only the first two kinds of wall contact are handled there."""
    lk = getattr(sim, "lookup", None)
    stances = [req["current"]["stance"]] + [c["stance"] for c in req["candidates"]]
    notes = req.setdefault("_notes", [])
    for st in stances:
        for c in st.values():
            if c.get("type") == "hold" and c.get("id") is None:
                c.update(type="wall", near=None, guess="형식 밖 입력")
            if c.get("type") == "wall" and c.get("point") is None:
                if isinstance(c.get("near"), (int, str)):
                    c["near"] = {"hold": c["near"], "right_m": c.get("dx_cm", 0) / 100, "up_m": c.get("dy_cm", 0) / 100}
                elif c.get("near") is None:
                    c.setdefault("guess", "발 자리 추정")
    if lk:
        for st in stances:
            for c in st.values():
                if c.get("type") == "hold":
                    c["id"] = lk.get(str(c["id"]), "?" + str(c["id"]))
                if c.get("near"):
                    c["near"]["hold"] = lk.get(str(c["near"]["hold"]), "?" + str(c["near"]["hold"]))
    spots = {}

    def spot(limb):
        if limb not in spots:
            cur = req["current"]["stance"]
            ref = [str(c["id"]) for c in cur.values() if c.get("type") == "hold" and str(c["id"]) in sim.holds]
            hands = [str(cur[l]["id"]) for l in ("lh", "rh") if cur.get(l, {}).get("type") == "hold" and str(cur[l]["id"]) in sim.holds]
            if ref:
                pts = [sim.hold_frame(h)[0] for h in ref]
                c0 = np.mean(pts, 0)
                z = min(sim.hold_frame(h)[0][2] for h in (hands or ref)) - 1.0
                right, _ = sim.along(ref[0])
                p = c0 + (0.15 if limb.endswith("f") and limb[0] == "r" else -0.15) * right
                p[2] = max(z, 0.45)
            else:
                p = sim.panels[0][0].copy()
            spots[limb] = [round(float(v), 3) for v in p]
            notes.append(f"{limb}: 발 자리 모름 → 골반 아래 벽면 ({spots[limb][0]}, {spots[limb][1]}, {spots[limb][2]}) m에 놓음")
        return spots[limb]

    for st in stances:
        for limb, c in st.items():
            if c.get("guess") and c.get("point") is None:
                c["point"] = spot(limb)
                if c["guess"] == "형식 밖 입력" and "형식 밖 입력" not in " ".join(notes):
                    notes.append("형식 밖 입력: {\"type\":\"hold\",\"id\":null} 을 벽 위 자리 모름으로 처리함")


def solve_start(sim, stance0):
    """The start pose of a stance: (x, drift, pen, frame)."""
    x = sim.ik(sim.initial_x(stance0), stance0, w=10, hip_d=score.HUMAN["hip_d"])[0]
    x, drift, _, pen = sim.ik(x, stance0, hip_d=score.HUMAN["hip_d"])
    return x, drift, pen, sim.frame(x, stance0, "start", drift, pen)


START_TRUST = bool(os.environ.get("SIM2_START_TRUST"))


def start_misses(sim, stance0, x):
    """How far each limb end is off its contact in a start pose that did not come out, cm: tells a start pose that cannot be
    (a limb many cm short) from one that is just heavy."""
    sim.set_x(x)
    return {l: round(100 * float(np.linalg.norm(sim.site(l) - sim.target(h, l))), 1) for l, h in stance0.items()}


def start_ok(drift, pen, f):
    # SIM2_START_TRUST=1 (option): the start pose is one the climber really held, so a load over the limit does not make it unsolved
    # (the limbs must still reach their holds); request.py then says so in current.why
    return drift < score.DRIFT_MAX and pen < score.PEN_MAX and (START_TRUST or f["t"] <= score.LOAD_BAND)


def choose_spots(sim, stance0, best):
    """A start pose that does not come out (hands / feet slide, body overlaps, too heavy) is tried again with the other
    grips / faces of the holds it stands on (shared/03: the sim uses the one that works): one limb at a time, the
    option with the smallest slide / overlap (then load) stays first. Real wall only; only for a start pose that failed."""
    key = lambda r: (max(r[1] / score.DRIFT_MAX, r[2] / score.PEN_MAX, 1.0), r[3]["t"] if np.isfinite(r[3]["t"]) else 1e9)
    for limb in ("LF", "RF", "LH", "RH"):
        o = sim.opts(limb, stance0.get(limb, "")) if limb in stance0 else None
        if not o or len(o) < 2:
            continue
        orig = list(o)
        for c in orig[1:]:
            if score.JAW_RULE and limb[1] == "H" and c["kind"] != "grip":
                continue                              # a hand is placed on a jaw, never a face (faces only add force)
            o[:] = [c] + [k for k in orig if k is not c]
            r = solve_start(sim, stance0)
            if key(r) < key(best):
                best, orig = r, list(o)
            o[:] = orig
        if start_ok(*best[1:]):
            break
    return best


def missing_holds(req: dict, known) -> list:
    stances = [req["current"]["stance"]] + [c["stance"] for c in req["candidates"]]
    ids = {str(c["id"]) for st in stances for c in st.values() if c["type"] == "hold"}
    return sorted(ids - set(known))


def unusable(sim, st: dict, missing) -> list:
    """Hold ids of a stance that cannot be graded: not in the map, or in the map only as an obstacle."""
    ids = {str(c["id"]) for c in st.values() if c["type"] == "hold"}
    ids_hand_on_foot_only = {str(c["id"]) for l, c in st.items() if c["type"] == "hold" and l[1].lower() == "h"
                             and sim.hold_info.get(str(c["id"]), {}).get("foot_only")}      # SIM2_VOLUME_FOOT: not for a hand
    return sorted(k for k in ids if k in missing or sim.hold_info.get(k, {}).get("no_contact") or k in ids_hand_on_foot_only) + [
        f"{l} 벽 위치 없음" for l, c in st.items() if c["type"] == "wall" and c.get("point") is None
        and not (c.get("near") and str(c["near"]["hold"]) in sim.holds)]


def ask_missing(missing: list) -> str:
    """A hold id that is not in the map: ask what to do (only when a person is at the keyboard)."""
    if not sys.stdin.isatty():
        raise SystemExit(f"맵에 없는 홀드 번호: {', '.join(missing)}. --missing-hold air|skip|stop 중 하나를 주거나, "
                         f"요청의 extra_holds에 좌표를 넣어 주세요.")
    print(f"맵에 없는 홀드 번호: {', '.join(missing)}")
    print("  1) 그 홀드 없이 진행 (그 손발은 허공으로 봄)\n  2) 임시 홀드를 만들어 진행 (좌표 입력)\n"
          "  3) 그 홀드를 쓰는 후보는 건너뛰기\n  4) 중단")
    return {"1": "air", "2": "temp", "3": "skip", "4": "stop"}.get(input("번호: ").strip(), "stop")


def contact(sim, limb: str, c: dict, missing, policy: str, walls: dict):
    """One contact of the format as the sim's contact name: a hold name, a wall spot name, None (air) or SKIP."""
    if c["type"] == "air":
        return None
    if c["type"] == "wall":
        near = c.get("near")                          # {"hold", "right_m", "up_m"}: beside a hold, along the wall (no 3D point)
        if c.get("point") is None and not (near and str(near["hold"]) in sim.holds):
            return SKIP                               # a spot known only by a rough description: nothing to place it on
        if c.get("point") is None:
            h0, n0 = sim.hold_frame(str(near["hold"]))
            right, up = sim.along(str(near["hold"]))
            c = {**c, "point": [round(float(v), 4) for v in h0 + near.get("right_m", 0.0) * right + near.get("up_m", 0.0) * up]}
        key = (limb, tuple(c["point"]))
        if key not in walls:                          # the spot sits on the wall surface, sole / palm thick off it
            p = np.asarray(c["point"], float)
            n, off = sim.panel(p)
            name = f"wall{len(walls)}_{limb}"
            sim.smears[name] = p + (score.FOOT_R - off) * n
            walls[key] = (name, off)
        return walls[key][0]
    name = str(c["id"])
    if name in missing:
        return None if policy == "air" else SKIP
    if sim.hold_info.get(name, {}).get("no_contact") or (limb[1].upper() == "H" and sim.hold_info.get(name, {}).get("foot_only")):
        return SKIP                                   # an obstacle, not a hold of this problem: nothing to grab is known
    return name


def stance_of(sim, st: dict, missing, policy, walls) -> dict:
    """limb -> contact name (hold ids as given, before any side-by-side spot), air limbs left out."""
    out = {LIMB[k]: contact(sim, LIMB[k], c, missing, policy, walls) for k, c in st.items()}
    if any(v is SKIP for v in out.values()):
        return None
    return {l: v for l, v in out.items() if v is not None}


def seat(sim, stance: dict, limb: str, hold: str):
    """The contact name for this limb on this hold given who is already there: the hold itself, or a spot beside
    its occupant (score.Sim.share). Returns (name, None) or (None, why)."""
    others = [l for l, s in stance.items() if l != limb and sim.base(s) == hold]
    if not others or hold in sim.smears:
        return hold, None
    name, short = sim.share(hold, limb)
    if name is None:
        return None, (f"홀드 {hold}에 {'·'.join(others)}이(가) 있어 자리가 없음 "
                      f"(홀드 폭 {100 * short[0]:.0f} cm, 필요 {100 * short[1]:.0f} cm)")
    return name, None


def run_order(sim, x0, stance0: dict, target: dict, order):
    """The changed limbs moved one at a time in this order, to a hold / wall spot (score.move) or off into the air
    (score.release), stopping at the first failure. Returns the result row and the frames."""
    x, stance, frames_all, steps = x0, dict(stance0), [], []
    worst_step = {"verdict": "pass", "code": None, "why": "현재 자세와 같음" if not order else ""}
    for limb in order:
        to = target.get(limb)
        if to is None:
            frames, info = score.release(sim, x, stance, limb)
        else:
            name, why = seat(sim, stance, limb, to)
            if name is None:
                frames, info = [], {"verdict": "fail", "code": "no_room", "why": why}
            else:
                frames, info = score.move(sim, x, stance, limb, name)
                if limb[1] == "F" and sim.hold_info.get(sim.base(name), {}).get("foot_only"):
                    info["why"] = ("문제 밖 볼륨 딛기 · " + (info.get("why") or "")).rstrip(" ·")    # SIM2_VOLUME_FOOT
        steps.append({"limb": limb, "to": to or "air", "verdict": info["verdict"], "code": info["code"],
                      "why": info["why"], "t_reach": info.get("t_reach"), "t_settle": info.get("t_settle"), "stage": info.get("stage")})
        frames_all += frames
        if score.RANK[info["verdict"]] < score.RANK[worst_step["verdict"]]:
            worst_step = info
        if info["verdict"] == "fail":
            break
        x = frames[-1]["x"]
        stance = {l: h for l, h in stance.items() if l != limb} | ({limb: name} if to is not None else {})
    ts = [f["t"] for f in frames_all]
    v = worst_step["verdict"]
    row = {"feasible": FEASIBLE[v], "reason": None if FEASIBLE[v] else worst_step["code"],
           "effort": round(max(ts), 2) if ts and np.isfinite(max(ts)) and v != "fail" else None, "joints3d": None,
           "verdict": v, "code": worst_step["code"], "why": worst_step["why"], "changed": list(order), "steps": steps}
    st = [x["stage"] for x in steps if x.get("stage")]
    if st:                                            # JAW_RULE: the hardest step any hand move needed
        row["stage"] = next((t for t in st if t.startswith("실패")), max(st, key=lambda t: score.STAGES.index(t) if t in score.STAGES else -1))
    return row, frames_all


def order_key(row):
    """Bigger is better: pass > borderline > dynamic > fail, then the lower effort (no effort counts as worst)."""
    return score.RANK[row["verdict"]], -(row["effort"] if row["effort"] is not None else np.inf)


def grade_candidate(sim, x0, stance0: dict, target: dict):
    """One candidate from the current pose. The limbs whose contact differs move one at a time; when two or more
    differ the order is not given, so every order is tried (feet-first first, at most MAX_ORDERS) and the best
    result counts (order_key: the best verdict, then the lowest effort). With two limbs both orders are always
    run, so the easier one sets the effort; with three or more the search ends at the first plain pass.
    Returns the result row (with the order that was kept and how many were tried) and that order's frames."""
    changed = [l for l in STEP_ORDER if sim.base(stance0.get(l)) != target.get(l)]
    sim.set_level(getattr(sim, "level0", 0))          # JAW_RULE: every candidate starts in the step the start pose was solved in
    orders = [tuple(changed)] + [o for o in permutations(changed) if o != tuple(changed)]
    best, tried = None, []
    for order in orders[:MAX_ORDERS]:
        row, frames = run_order(sim, x0, stance0, target, order)
        tried.append({"order": list(order), "verdict": row["verdict"], "effort": row["effort"]})
        key = order_key(row)
        if best is None or key > best[0]:
            best = (key, row, frames)
        if row["verdict"] == "pass" and len(changed) > 2:
            break
    _, row, frames = best
    if len(changed) > 1:
        row["orders_tried"] = tried
        if len(tried) > 1 and row["why"]:
            row["why"] += f" · 순서 {len(tried)}가지를 시도한 것 중 가장 나은 결과"
    return row, frames


def work(job):
    """One candidate in its own process: the same sim rebuilt, then graded from the solved current pose."""
    wall, overhang, floor_y, holds, human, state, cid, target = job
    score.apply_human(human)
    score.FLAGGING = score.FOOT_ADJUST = False
    sim = score.make_sim(Path(wall), overhang, floor_y, holds and Path(holds))
    sim.extra = {k: np.array(v) for k, v in state["extra"].items()}
    sim.smears = {k: np.array(v) for k, v in state["smears"].items()}
    sim.spots = {k: (h, np.array(off)) for k, (h, off) in state["spots"].items()}
    sim.level0 = state.get("level", 0)
    sim.jaw_free = set(state.get("jaw_free", ()))
    sim._opts.clear()
    t = time.time()
    row, _ = grade_candidate(sim, np.array(state["x0"]), state["stance0"], target)
    return {"id": cid, **row, "seconds": round(time.time() - t, 1)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("wall", type=Path)
    ap.add_argument("request", type=Path)
    ap.add_argument("--view-out", type=Path, help="write this request's frames for the one-page viewer (viewall.py) to DIR/data")
    ap.add_argument("--view-meta", help="json {id, group, label, ...} stored with the item (with --view-out)")
    ap.add_argument("--boxes", action="store_true", help="real wall: old rule, holds as boxes and only the hand / foot skips a box")
    ap.add_argument("--holds-shape", choices=["box", "hulls", "mesh"], default="hulls",
                    help="real wall, drawing only: boxes, convex pieces, or the problem holds' original meshes")
    ap.add_argument("--limits", type=Path, help="joint limits json of sim 1 (replaces the fixed torque table)")
    ap.add_argument("--person", help="id in people.json (the request's body overrides it)")
    ap.add_argument("--people", type=Path, default=INPUTS / "people.json")
    ap.add_argument("--human", type=Path, default=INPUTS / "human.json", help="base person coefficients")
    ap.add_argument("--holds", type=Path)
    ap.add_argument("--missing-hold", default="ask", choices=["ask", "air", "skip", "stop"],
                    help="a hold id that is not in the map: ask (default), treat the limb as in the air, "
                         "skip candidates that use it, or stop")
    ap.add_argument("--jobs", type=int, default=max(1, min(16, (os.cpu_count() or 2) // 2)),
                    help="candidate processes in parallel (the server is shared: at most 16)")
    ap.add_argument("--overhang", type=float, default=15.0)
    ap.add_argument("--floor-y", type=float)
    ap.add_argument("--gif", action="store_true", help="also draw moves.gif (runs the candidates one by one)")
    ap.add_argument("--out", type=Path, help="default: out/<request file name>/ next to this file")
    a = ap.parse_args()
    if a.limits:
        os.environ["SIM2_LIMITS"] = str(a.limits.resolve())     # also read by the worker processes
        score.LIMITS_FILE = os.environ["SIM2_LIMITS"]
    if a.boxes:
        os.environ["SIM2_BOXES"] = "1"
    os.environ["SIM2_SHAPE"] = a.holds_shape
    a.out = a.out or Path(__file__).resolve().parent / "out" / a.request.stem
    req = json.loads(a.request.read_text(encoding="utf-8"))
    person = a.person or req.get("person")
    people = json.loads(a.people.read_text(encoding="utf-8")) if a.people.exists() else {}
    if person and person not in people:
        raise SystemExit(f"people.json에 없는 사람 ID: {person} (있는 ID: {', '.join(people) or '없음'})")
    score.apply_human(json.loads(a.human.read_text(encoding="utf-8")))
    score.apply_human(body_to_human({**(people.get(person, {}) if person else {}), **(req.get("body") or {})}))
    score.FLAGGING = score.FOOT_ADJUST = False        # contacts are given: the sim does not change them
    sim = score.make_sim(a.wall, a.overhang, a.floor_y, a.holds)
    sim.extra = {str(k): np.asarray(p, float) for k, p in (req.get("extra_holds") or {}).items()}

    resolve(req, sim)
    missing, policy = missing_holds(req, set(sim.holds) | set(sim.extra)), a.missing_hold
    if missing and policy == "ask":
        policy = ask_missing(missing)
    if missing and policy == "temp":
        for k in missing:
            sim.extra[k] = np.array([float(v) for v in input(f"홀드 {k} 좌표 x y z (m): ").split()])
        missing = []
    if missing and policy == "stop":
        raise SystemExit(f"맵에 없는 홀드 번호: {', '.join(missing)}")

    walls = {}
    given = stance_of(sim, req["current"]["stance"], missing, policy, walls)
    if given is None:
        bad = unusable(sim, req["current"]["stance"], missing)
        raise SystemExit(f"현재 자세가 쓸 수 없는 홀드({', '.join(bad)})를 써서 풀 수 없어요 "
                         f"(맵에 없거나, 이 문제의 홀드가 아니라 잡을 정보가 없음).")
    stance0, why0 = {}, None
    for limb, hold in given.items():                  # two limbs already on one hold sit side by side
        name, why0 = seat(sim, stance0, limb, hold)
        if name is None:
            break
        stance0[limb] = name
    t0 = time.time()
    if why0 is None:
        x, drift, pen, f0 = solve_start(sim, stance0)
        if not start_ok(drift, pen, f0) and getattr(sim, "lookup", None):       # real wall: try the other grips / faces
            x, drift, pen, f0 = choose_spots(sim, stance0, (x, drift, pen, f0))
        solved = start_ok(drift, pen, f0)
        stage0, miss0 = score.STAGES[0], None
        if not solved and score.JAW_RULE:             # the same steps as a move: 까치발, then 홀드 윗면 (sim.level0 keeps the one that worked)
            best = (x, drift, pen, f0)
            miss0 = start_misses(sim, stance0, x)
            for lvl in (1, 2):
                sim.set_level(lvl)
                r = solve_start(sim, stance0)
                if not start_ok(*r[1:]) and getattr(sim, "lookup", None):
                    r = choose_spots(sim, stance0, r)
                if start_ok(*r[1:]):
                    (x, drift, pen, f0), solved, stage0 = r, True, score.STAGES[lvl]
                    sim.level0 = lvl
                    break
            if not solved:
                sim.set_level(0)
                # the hand stays on the jaw, but a start hand may also press its hold's face: the real climber did (the jaws alone
                # carried 1.2x the limit in real move 08). Only the holds the start hands are on; the moving hand is jaw-only.
                sim.jaw_free = {sim.base(h) for l, h in stance0.items() if l[1] == "H"}
                sim._opts.clear()
                r = solve_start(sim, stance0)
                if not start_ok(*r[1:]) and getattr(sim, "lookup", None):
                    r = choose_spots(sim, stance0, r)
                if start_ok(*r[1:]):
                    (x, drift, pen, f0), solved, stage0 = r, True, "시작 자세: 손이 면도 누름"
                else:
                    sim.jaw_free = set()
                    sim._opts.clear()
        why0 = "" if solved else f"손발 이탈 {100 * drift:.1f} cm, 관통 {100 * pen:.1f} cm, 부하 {f0['t']}"
        if not solved and miss0:
            short = ", ".join(f"{l} {v} cm" for l, v in miss0.items() if v >= 1)
            why0 += (f" · 모자람: {short}" if short else " · 손발은 닿지만 몸이 못 버팀") + " (까치발·홀드 윗면까지 시도)"
        elif solved and stage0 != score.STAGES[0]:
            why0 = f"{stage0}로 풀림" if stage0 in score.STAGES else f"{stage0} (턱만으로는 몸이 못 버팀)"
        if solved and START_TRUST and not f0["t"] <= score.LOAD_BAND:
            why0 = f"시작 자세 부하 {f0['t']} (한계 {score.LOAD_BAND} 초과): 버티고 있던 자세로 보고 그대로 출발 (SIM2_START_TRUST)"
    else:
        solved, f0 = False, None
    if f0 and any(sim.hold_info.get(sim.base(h), {}).get("foot_only") for l, h in stance0.items() if l[1] == "F"):
        why0 = ("문제 밖 볼륨 딛기 · " + (why0 or "")).rstrip(" ·")               # SIM2_VOLUME_FOOT: a foot of the start pose stands on one
    current = {"solved": bool(solved), "effort": f0["t"] if f0 and np.isfinite(f0["t"]) else None, "why": why0,
               "stage": ("시작 자세: 손이 면도 누름" if sim.jaw_free else score.STAGES[getattr(sim, "level0", 0)]) if solved else "실패(윗면까지)" if score.JAW_RULE else None,
               "joints3d": None, "seconds": round(time.time() - t0, 1)}
    print(f"현재 자세: {'풀림' if solved else '못 풂'} (부하 {current['effort']}) {why0}")

    targets, rows = [], {}
    for c in req["candidates"]:
        tgt = stance_of(sim, c["stance"], missing, policy, walls)
        if tgt is None:
            rows[c["id"]] = {"id": c["id"], "feasible": None, "reason": "bad_input", "effort": None,
                             "joints3d": None, "verdict": None, "code": "bad_input",
                             "why": f"쓸 수 없는 홀드({', '.join(unusable(sim, c['stance'], missing))})를 써서 건너뜀 "
                                    f"(맵에 없거나, 이 문제의 홀드가 아니라 잡을 정보가 없음)",
                             "changed": [], "steps": []}
        elif not solved:
            rows[c["id"]] = {"id": c["id"], "feasible": None, "reason": None, "effort": None, "joints3d": None,
                             "verdict": None, "code": None, "why": "현재 자세를 풀지 못해 채점하지 않음",
                             "changed": [], "steps": []}
        else:
            targets.append((c["id"], tgt))
    far = {name: round(100 * abs(off), 1) for name, off in walls.values() if abs(off) > WALL_OFF}
    film = [(f0, None)] if f0 else []
    view_rows = []                                    # one row per drawn candidate, for viewer.html
    t0 = time.time()
    a.jobs = min(a.jobs, 16)
    if a.gif or a.jobs <= 1 or len(targets) <= 1:
        for cid, tgt in targets:
            t = time.time()
            row, frames = grade_candidate(sim, x, stance0, tgt)
            rows[cid] = {"id": cid, **row, "seconds": round(time.time() - t, 1)}
            shown = {"move": cid, "limb": "+".join(row["changed"]) or "-", "hold": None, "verdict": row["verdict"],
                     "why": row["why"]}
            hold = ["벽" if tgt[l] in sim.smears else tgt[l] for l in row["changed"] if tgt.get(l)]
            shown["hold"] = hold[-1] if hold else ("허공" if row["changed"] else "그대로")
            marks = {"lines": [], "pts": []}                   # what the picture adds for a failure (score.render)
            if row["verdict"] == "fail" and row.get("code") == "reach" and frames and row["changed"]:
                lim = row["changed"][-1]
                if tgt.get(lim):
                    sim.set_x(frames[-1]["x"])
                    marks["lines"].append((sim.site(lim).copy(), sim.target(tgt[lim], lim)))   # closest approach -> hold
            for (wl, wp), (wname, _) in walls.items():            # a wall point is moved onto the wall surface
                if tgt.get(wl) == wname and wname in sim.smears:
                    marks["pts"].append(np.asarray(wp, float))
                    marks["lines"].append((np.asarray(wp, float), sim.smears[wname]))
            shown["marks"] = marks
            film += [(f, shown) for f in frames] or [(sim.frame(x, stance0, "air", 0.0, 0.0), shown)]
            view_rows.append(shown)
    else:
        state = {"extra": {k: v.tolist() for k, v in sim.extra.items()},
                 "smears": {k: v.tolist() for k, v in sim.smears.items()},
                 "spots": {k: (h, off.tolist()) for k, (h, off) in sim.spots.items()},
                 "x0": x.tolist(), "stance0": stance0, "level": getattr(sim, "level0", 0), "jaw_free": sorted(sim.jaw_free)}
        jobs = [(str(a.wall.resolve()), a.overhang, a.floor_y, a.holds and str(a.holds.resolve()), dict(score.HUMAN),
                 state, cid, tgt) for cid, tgt in targets]
        with ProcessPoolExecutor(min(a.jobs, len(jobs))) as pool:
            for row in pool.map(work, jobs):
                rows[row["id"]] = row
    took = time.time() - t0

    a.out.mkdir(parents=True, exist_ok=True)
    out = {"wall": req.get("wall"), "person": person, "human": score.HUMAN, "current": current,
           "candidates": [rows[c["id"]] for c in req["candidates"]], "wall_points_off_cm": far,
           "notes": req.get("_notes", []),
           "seconds": round(took, 1)}
    for r in out["candidates"]:
        if r["verdict"] and not r["changed"]:         # same as the current stance: its load is the current pose's
            r["effort"] = current["effort"]
    (a.out / "response.json").write_text(json.dumps(out, indent=1, ensure_ascii=False, default=lambda o: o.item()),
                                         encoding="utf-8")
    for r in out["candidates"]:
        print(f"후보 {r['id']}: {score.LABEL.get(r['verdict'], '채점 안 함')} feasible={r['feasible']} reason={r['reason']} "
              f"effort={r['effort']} ({'+'.join(r['changed']) or '변화 없음'}, {r.get('seconds', 0)}s) {r['why']}")
    print(f"후보 {len(targets)}개 {took:.0f}s")
    if a.view_out and film:                           # one-page viewer item (run_view.py); serial runs only
        import viewall
        meta = {**json.loads(a.view_meta or "{}"), "notes": req.get("_notes", []), "start_why": current.get("why"),
                "start_solved": current.get("solved"), "start_effort": current.get("effort")}
        for cid, _ in targets:
            fr = [(f, r) for f, r in film if r is None or r["move"] == cid]
            row = out["candidates"][[c["id"] for c in out["candidates"]].index(cid)]
            marks = next((r["marks"] for _, r in fr if r and r.get("marks")), {})
            viewall.write_js(a.view_out / "data" / f"{meta.get('id', cid)}.js", "PV",
                             viewall.item_data(sim, fr, {**meta, "cid": str(cid)}, row, marks,
                                               sorted(k for k, v in sim.hold_info.items() if not v["no_contact"])),
                             key=str(meta.get("id", cid)))
        for c in req["candidates"]:                   # not graded (start pose not solved, bad input): still show the start pose
            if c["id"] not in {cid for cid, _ in targets} and f0:
                viewall.write_js(a.view_out / "data" / f"{meta.get('id', c['id'])}.js", "PV",
                                 viewall.item_data(sim, [(f0, None)], {**meta, "cid": str(c["id"])}, rows[c["id"]], {},
                                                   sorted(k for k, v in sim.hold_info.items() if not v["no_contact"])),
                                 key=str(meta.get("id", c["id"])))
    if a.gif and film:
        score.render(sim, film, a.out)
        import viewer
        viewer.export(sim, film, view_rows, a.out)    # viewer.html: open it in a browser


if __name__ == "__main__":
    main()
