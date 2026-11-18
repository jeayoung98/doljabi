"""python repro_bonelli.py — rebuild the measured instrumented-wall experiment of Bonelli et al. 2026 and compare the
grader's force per hold with the measured one.

Bonelli, Rampichini, Esposito, Rossi, Colombo, Limonta (2026) Climber's muscle excitation and force distribution at
different wall angles and body positions. Eur J Appl Physiol 126:2779-2793, open access (PMC13236747).
- 14 climbers, 1.71 m, 64 kg (means). Three-limb stance, 10 s static: two footholds 0.46 m apart; the right-hand hold in
  the right foot's column, 1.44 m above it (subjects < 1.75 m). Holds: 0.06 x 0.06 x 0.10 m wooden blocks; left arm hangs.
- Walls: slab +5 deg (leaning away), vertical, overhang -5 deg (in the paper's sign).
- Postures: UP = legs straight, right arm flexed; DOWN = legs bent, right arm straight.
- Measured: |F| / body weight at each hold (3D magnitude). Exact paired differences (Tables S.4 / S.5) are the main
  check; the medians (MED) were read off Fig. 4 box plots, so they are approximate.
The grader's |F| per limb (force_bw) is the same quantity. Note: the grader picks the LEAST-effort force split; people
need not, so a gap can come from either side. So each pose is split two ways: minmax (the grader's own LP) and
even (score.SPLIT=even: the same worst load, then the least sum of squared loads - effort spread like people do). Writes repro_bonelli_out.json. No real-wall data is used."""
import json
from pathlib import Path

import numpy as np

import score

HERE = Path(__file__).parent
OUT = HERE / "out" / "repro_bonelli"
YF, FEET, HAND_UP = -1.5, 0.46, 1.44          # foothold height on the panel, foot spacing, hand above the right foot (m)
WALLS = {"slab": -5.0, "vertical": 0.0, "overhang": 5.0}   # our overhang = lean toward the climber, deg
PELVIS = {"UP": 0.85, "DOWN": 0.45}            # pelvis height above the footholds asked of the IK (soft), m
OUT_OF_WALL = {"UP": 0.30, "DOWN": 0.40}       # pelvis distance out from the wall asked of the IK, m
SPLITS = ("minmax", "even")                    # score.SPLIT: least worst load / then least sum of squared loads
SHOULDER_OUT = 0.30                            # DOWN: the straight right arm hangs this far out from the hand hold, m
# Fig. 4 medians (approx., read off the plots): wall -> posture -> (hand, left foot, right foot)
MED = {"overhang": {"UP": (0.21, 0.51, 0.36), "DOWN": (0.44, 0.33, 0.30)},
       "vertical": {"UP": (0.11, 0.55, 0.40), "DOWN": (0.40, 0.34, 0.33)},
       "slab": {"UP": (0.03, 0.55, 0.46), "DOWN": (0.37, 0.34, 0.35)}}
# Tables S.4 / S.5, exact: (hand, left foot, right foot, both feet)
D_UPDOWN = {"slab": (-0.321, 0.204, 0.093, 0.297), "vertical": (-0.287, 0.211, 0.065, 0.276),
            "overhang": (-0.230, 0.178, 0.060, 0.238)}
D_SLABOVER = {"UP": (-0.175, 0.043, 0.082, 0.125), "DOWN": (-0.085, 0.017, 0.049, 0.066)}


def wall_xml():
    holds = {"lf": (-FEET / 2, YF), "rf": (FEET / 2, YF), "rh": (FEET / 2, YF + HAND_UP)}
    g = "\n".join(f'      <geom name="hold_{k}" type="box" pos="{x} {y} 0.03" size="0.05 0.03 0.03" contype="0" '
                  f'conaffinity="0" rgba=".95 .6 .1 1"/>' for k, (x, y) in holds.items())
    return f"""<mujoco model="bonelli_wall">
  <worldbody>
    <body name="wall">
      <geom name="wall_face" type="box" pos="0 0 -0.05" size="1.5 2.5 0.05" rgba=".8 .75 .65 1"/>
{g}
    </body>
  </worldbody>
</mujoco>"""


def angles(sim, x):
    """Hinge angles by full joint name (sim.hnames drops the L_ / R_ side, so it cannot tell the two knees apart)."""
    adr = {int(sim.m.jnt_qposadr[j]): sim.m.joint(j).name for j in range(sim.m.njnt)}
    full = [adr[int(a)] for a in sim.hq]
    v = {n: q for n, q in zip(full, x[6:])}
    deg = lambda end: round(float(np.degrees(next((q for n, q in v.items() if n.endswith(end)), np.nan))), 0)
    return {"R_elbow": deg("R_elbow"), "L_knee": deg("L_knee"), "R_knee": deg("R_knee")}


def row(name, sim_v, paper_v):
    err = [None if s is None else round(s - p, 2) for s, p in zip(sim_v, paper_v)]
    print(f"{name:<22} sim {tuple(sim_v)}  paper {tuple(paper_v)}  sim-paper {tuple(err)}")
    return err


def compare(res, split):
    print(f"\n===== force split: {split} =====\n|F| / body weight per hold: (hand, left foot, right foot)\n")
    report = {"by_condition": res, "medians": {}, "up_minus_down": {}, "slab_minus_overhang": {}}
    for wall in WALLS:
        for post in PELVIS:
            r = res[wall][post]
            print(f"{wall:>8} {post:<4} pelvis {r['pelvis_above_feet_m']} m above feet, angles {r['angles_deg']}, "
                  f"load {r['load']} ({r['worst']}), drift {r['drift_cm']} cm, overlap {r['pen_cm']} cm")
            print(f"{'':>14}centre of mass (right / out / up from mid-feet) {r['com_m']} m"
                  + (f"  [{r['split_info']}]" if r.get("split_info") else ""))
            report["medians"][f"{wall}_{post}"] = row(f"  medians {wall} {post}", (r["hand"], r["lf"], r["rf"]), MED[wall][post])
    print("\nUP - DOWN (exact in the paper): (hand, left foot, right foot, both feet)")
    for wall in WALLS:
        u, d = res[wall]["UP"], res[wall]["DOWN"]
        s = (u["hand"] - d["hand"], u["lf"] - d["lf"], u["rf"] - d["rf"], u["lf"] + u["rf"] - d["lf"] - d["rf"])
        report["up_minus_down"][wall] = row(f"  {wall}", tuple(round(v, 2) for v in s), D_UPDOWN[wall])
    print("\nslab - overhang (exact in the paper)")
    for post in PELVIS:
        a, b = res["slab"][post], res["overhang"][post]
        s = (a["hand"] - b["hand"], a["lf"] - b["lf"], a["rf"] - b["rf"], a["lf"] + a["rf"] - b["lf"] - b["rf"])
        report["slab_minus_overhang"][post] = row(f"  {post}", tuple(round(v, 2) for v in s), D_SLABOVER[post])
    signs = [np.sign(a) == np.sign(b) for w in WALLS for a, b in zip(
        [res[w]["UP"][k] - res[w]["DOWN"][k] for k in ("hand", "lf", "rf")], D_UPDOWN[w][:3])]
    print(f"\nUP-DOWN direction matches the paper in {sum(signs)}/{len(signs)} (hand / left foot / right foot x 3 walls)")
    errs = [abs(e) for v in report["medians"].values() for e in v if e is not None]
    report["direction_matches"] = f"{sum(signs)}/{len(signs)}"
    report["mean_abs_err_medians"] = round(float(np.mean(errs)), 3)
    return report


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / "wall.xml"
    path.write_text(wall_xml(), encoding="utf-8")
    score.apply_human({"height": 1.71, "mass": 64.0, "ape": 1.0})
    stance = {"LF": "lf", "RF": "rf", "RH": "rh"}
    res = {split: {} for split in SPLITS}
    for wall, ov in WALLS.items():
        sim = score.make_sim(path, ov)
        feet = (sim.target("lf") + sim.target("rf")) / 2
        n, up = sim.wall_axes(stance.values())
        for post, hgt in PELVIS.items():
            want = feet + hgt * up + OUT_OF_WALL[post] * n
            # The paper fixes the posture (UP / DOWN), so the IK's own wishes are off: no pull toward typical
            # climbing poses (prior) and no hip-to-wall / centre-of-mass placement (style). The hard rules stay.
            kw = dict(pelvis_at=want, prior=False, style=False)
            if post == "DOWN":                        # right arm straight: the shoulder one arm length from the hand
                sim.set_x(np.zeros_like(sim.initial_x(stance)))
                arm = float(np.linalg.norm(sim.keypoint("right_shoulder") - sim.site("RH")))
                hand = sim.target("rh")
                shoulder = hand - np.sqrt(max(arm ** 2 - SHOULDER_OUT ** 2, 0.0)) * up + SHOULDER_OUT * n
                kw.update(hint={"right_shoulder": shoulder}, w_hint=30.0)
            x = sim.ik(sim.initial_x(stance), stance, w=10, **kw)[0]
            x, drift, _, pen = sim.ik(x, stance, **kw)
            for split in SPLITS:                      # same pose, two ways of splitting the force (score.SPLIT)
                sim.split = split
                f = sim.statics(x, stance)
                fb = f.get("force_bw", {})
                sim.set_x(x)
                pel = sim.d.xpos[sim.bid["pelvis"]]
                com = sim.d.subtree_com[sim.m.body_rootid[sim.bid["pelvis"]]] - feet   # whole body
                side = sim.target("rf") - sim.target("lf")
                side /= np.linalg.norm(side)
                res[split].setdefault(wall, {})[post] = {
                    "split_info": f.get("split"),
                    # centre of mass from the mid-foot point: + toward the right foot / out from the wall / up, m
                    "com_m": [round(float(com @ side), 2), round(float(com @ n), 2), round(float(com @ up), 2)],
                    "hand": fb.get("RH"), "lf": fb.get("LF"), "rf": fb.get("RF"), "load": f["t"], "worst": f.get("worst"),
                    "drift_cm": round(100 * float(drift), 1), "pen_cm": round(100 * float(pen), 1),
                    "pelvis_above_feet_m": round(float((pel - feet) @ up), 2), "angles_deg": angles(sim, x)}
            sim.split = score.SPLIT

    report = {split: compare(res[split], split) for split in SPLITS}
    print("\nsummary: UP-DOWN direction matches", {k: v["direction_matches"] for k, v in report.items()},
          "| mean |sim - paper| of the medians", {k: v["mean_abs_err_medians"] for k, v in report.items()})
    (HERE / "repro_bonelli_out.json").write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
