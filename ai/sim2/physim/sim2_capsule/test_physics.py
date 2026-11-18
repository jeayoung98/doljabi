"""python test_physics.py [--slow] — physics sanity set on the real wall (P2, 재영 body, start pose of real move 12).

The start pose is solved once; then one thing at a time is changed on that SAME pose (statics only, fast) and the
load t must move the way physics says. These check that the grader is built right (verification); they do not show
it matches people (validation). Each line prints ok / FAIL with the numbers; the exit code is the number of FAILs.
--slow adds two full moves (IK, minutes): a reachable real move must not fail, a hold 1 m+ away must fail on reach.
Writes test_physics_out.json (start pose and loads) so two machines can be compared."""
import json
import sys
from pathlib import Path

import numpy as np

import request
import score

HERE = Path(__file__).parent
INPUTS = HERE.parent / "shared" / "inputs"
WALL = INPUTS / "1102-01-P2.sim.json"
EPS = 1e-6
fails = []


def check(name, ok, detail):
    print(f"{'ok  ' if ok else 'FAIL'} {name}: {detail}")
    if not ok:
        fails.append(name)


def t_of(r):
    return float(r["t"]) if np.isfinite(r["t"]) else float("inf")


# ---- the climber and the start pose (as request.py builds them)
score.apply_human(json.loads((INPUTS / "human.json").read_text(encoding="utf-8")))
people = json.loads((INPUTS / "people.json").read_text(encoding="utf-8"))
score.apply_human(request.body_to_human(people["jaeyoung"]))
score.FLAGGING = score.FOOT_ADJUST = False
sim = score.make_sim(WALL, 0)
moves = json.loads((HERE / "out" / "view_src" / "real_moves.json").read_text(encoding="utf-8"))["moves"]
m12 = next(m for m in moves if m["move_no"] == 12)
req = {"current": {"stance": m12["current"]["stance"]}, "candidates": m12["candidates"]}
request.resolve(req, sim)
given = request.stance_of(sim, req["current"]["stance"], [], "stop", {})
stance = {}
for limb, hold in given.items():
    stance[limb] = request.seat(sim, stance, limb, hold)[0]
x, drift, pen, f0 = request.solve_start(sim, stance)
if not request.start_ok(drift, pen, f0):
    x, drift, pen, f0 = request.choose_spots(sim, stance, (x, drift, pen, f0))
print(f"start pose of real move 12 {stance}: load {f0['t']}, drift {100 * drift:.1f} cm, overlap {100 * pen:.1f} cm")
if not request.start_ok(drift, pen, f0):
    sys.exit("start pose not solved - the checks below need it")


def statics(contacts=None):
    sim._opts.clear()                                 # grip / face caps are built from the current settings
    return sim.statics(x, contacts or stance)


base = statics()
t0 = t_of(base)
out = {"stance": stance, "x": [round(float(v), 6) for v in x], "base": {"t": t0, "force_bw": base["force_bw"]}}

# 1. same input, same answer (reproducibility on this machine)
again = statics()
check("same pose twice gives the same load", abs(t_of(again) - t0) < EPS, f"{t0} vs {t_of(again)}")
x2 = request.solve_start(sim, stance)[0]
check("same start solved twice gives the same pose", np.allclose(x2, x, atol=1e-9), f"max diff {np.max(np.abs(x2 - x)):.2e}")

# 2. the contacts carry the body: every held limb >= MIN_FORCE_BW, together at least the body weight
fb = base["force_bw"]
check("every contact carries >= 5% body weight", all(v >= score.MIN_FORCE_BW - 0.01 for v in fb.values()), fb)
check("contact forces add up to >= 1 body weight", sum(fb.values()) >= 0.99, f"sum |F| = {sum(fb.values()):.2f} BW")

# 3. weaker grip -> not easier; stronger grip -> not harder
g0 = sim.grip
res = {}
for k in (0.5, 2.0):
    sim.grip = g0 * k
    res[k] = t_of(statics())
sim.grip = g0
check("grip x0.5 -> load not lower", res[0.5] >= t0 - EPS, f"{res[0.5]} vs base {t0}")
check("grip x2 -> load not higher", res[2.0] <= t0 + EPS, f"{res[2.0]} vs base {t0}")
out["grip_x0.5"], out["grip_x2"] = res[0.5], res[2.0]

# 4. shallower grips (smaller coef) -> not easier
mode0 = score.COEF_MODE
score.COEF_MODE = "file"
saved = {k: [g["coef"] for g in (info.get("grips") or [])] for k, info in sim.hold_info.items()}
tb = t_of(statics())
res = {}
for c in (0.3, 1.0):
    for info in sim.hold_info.values():
        for g in info.get("grips") or []:
            g["coef"] = c
    res[c] = t_of(statics())
for k, info in sim.hold_info.items():
    for g, c in zip(info.get("grips") or [], saved[k]):
        g["coef"] = c
score.COEF_MODE = mode0
check("all grips coef 0.3 -> load not lower than the wall file", res[0.3] >= tb - EPS, f"{res[0.3]} vs {tb}")
check("all grips coef 1.0 -> load not higher than the wall file", res[1.0] <= tb + EPS, f"{res[1.0]} vs {tb}")
out["coef_0.3"], out["coef_1.0"], out["coef_file"] = res[0.3], res[1.0], tb

# 5. the direction rule: none <= sqrt <= cos (cos takes the most off a pull that is off `dir`)
gm0 = score.GRIP_MODE
res = {}
for gm in ("none", "sqrt", "cos"):
    score.GRIP_MODE = gm
    res[gm] = t_of(statics())
score.GRIP_MODE = gm0
check("direction rule none <= sqrt <= cos", res["none"] <= res["sqrt"] + EPS <= res["cos"] + 2 * EPS, res)
out["grip_mode"] = res

# 6. less friction -> not easier
mu0 = dict(sim.wall_mu)
sim.wall_mu = {k: v * 0.5 for k, v in mu0.items()}
tm = t_of(statics())
sim.wall_mu = mu0
check("friction x0.5 -> load not lower", tm >= t0 - EPS, f"{tm} vs base {t0}")
out["mu_x0.5"] = tm

# 7. stronger joints -> not harder
lim0 = sim.dof_lim.copy()
sim.dof_lim = lim0 * 2
tj = t_of(statics())
sim.dof_lim = lim0
check("joint limits x2 -> load not higher", tj <= t0 + EPS, f"{tj} vs base {t0}")
out["joints_x2"] = tj

# 8. taking a support away never makes holding still easier. Physics only holds without the shared rule that every
#    held limb carries >= 5% body weight (that rule can make more contacts harder), so it is off for this check.
mf0 = score.MIN_FORCE_BW
score.MIN_FORCE_BW = 0.0
t4 = t_of(statics())
for limb in stance:
    rest = {l: h for l, h in stance.items() if l != limb}
    tr = t_of(statics(rest))
    check(f"without {limb} -> load not lower", tr >= t4 - EPS, f"{tr} vs all four {t4}")
    out[f"without_{limb}"] = tr
score.MIN_FORCE_BW = mf0

# 9. the even split (SIM2_SPLIT=even) moves force between contacts but keeps the verdict and the balance
sim.split = "even"
ev = statics()
sim.split = score.SPLIT
fe = ev["force_bw"]
check("even split keeps the same load", abs(t_of(ev) - t0) < 1e-6, f"{t_of(ev)} vs {t0}")
check("even split LP solved (not the min-max split kept)", str(ev.get("split", "")).startswith("even ok"), ev.get("split"))
check("even split: every contact >= 5% BW, sum >= 1 BW", all(v >= score.MIN_FORCE_BW - 0.01 for v in fe.values())
      and sum(fe.values()) >= 0.99, f"{fe} (minmax {fb})")
out["even_split"] = {"t": t_of(ev), "force_bw": fe}

# 10 (--slow). whole moves: the real move from this pose must not fail; a hold far above must fail on reach
if "--slow" in sys.argv:
    tgt = request.stance_of(sim, req["candidates"][0]["stance"], [], "stop", {})
    row, _ = request.grade_candidate(sim, x, stance, tgt)
    check("real move 12 (done in the video) is not graded fail", row["verdict"] != "fail", f"{row['verdict']} {row['effort']} {row['why']}")
    far = sim.lookup.get("H018", "H018")           # the top hold of P2 (by hold_id)
    row2, _ = request.grade_candidate(sim, x, stance, {**stance, "RH": far})
    check("right hand to the top hold H018 fails on reach", row2["verdict"] == "fail" and row2.get("code") == "reach",
          f"{row2['verdict']} {row2.get('code')} {row2['why']}")
    out["slow"] = {"real12": [row["verdict"], row["effort"]], "to_H018": [row2["verdict"], row2.get("code")]}

(HERE / "test_physics_out.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
print(f"\n{len(fails)} FAIL" if fails else "\nall ok")
sys.exit(len(fails))
