"""How much pose error flips a physics diagnosis (judge_v2 statics + joint torques at an observed pose).

Ground truth: synthetic stances posed by synth.judge_v2. Diagnosis: the equilibrium LP run once at
the observed pose, as an inverse analysis of a video frame would (no pose search). Observation =
true pose + keypoint noise (shoulders, hips, elbows, knees, head; hand/foot ends stay exactly on
their holds, i.e. a perfect 3D hold map). Labels compared with the noise-free diagnosis:
  feasible  t <= 1 (holds / does not hold);
  coarse    what limits: grip, foot, shoulder, elbow, hip, knee, or balance (LP infeasible);
  fine      which one: e.g. LH_shoulder, RF (side + joint).
Noise variants (sigma per noisy axis, metres): iso (u, v, n), plane (u, v), depth (n), and
depth_shift (one common n offset for the whole body = pelvis-wall distance error).
Levels are the mean 3D error of iso noise (DDGo: static ~0.09 m, dynamic 0.335 m).

Example: python scripts/noise_sensitivity.py --seeds 400 --workers 16 --out data/synth/noise_sens
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import pandas as pd

from climbexp import body_model, synth
from climbexp.statics import TYPES, Climber, Contact, equilibrium

LEVELS = (0.0, 0.02, 0.05, 0.09, 0.15, 0.335)
VARIANTS = ("iso", "plane", "depth", "depth_shift")
T_BINS = [-np.inf, 0.8, 1.0, 1.25, np.inf]
T_NAMES = ["<0.8", "0.8-1.0", "1.0-1.25", ">1.25"]


def cases(seed: int, n_after: int = 4) -> list[dict]:
    """Posed stances for one wall: start, the four 3-limb reaching stances, a few after-move stances."""
    rng = np.random.default_rng(seed)
    for _ in range(6):
        wall = synth.random_wall(rng)
        start = synth.random_start(rng, wall)
        if start is not None and synth.judge(synth.BODY_TYPES["standard"], wall, start, rng)["ok"]:
            break
    else:
        return []
    body = synth.random_body(rng, f"{seed}")
    moves = synth.candidate_moves(rng, wall, start, 2)
    stances = [("start", start)] + [(f"during_{l}", {**start, l: None}) for l in synth.LIMBS]
    stances += [(f"after_{l}", {**start, l: h}) for l, h in moves[:: max(1, len(moves) // n_after)][:n_after]]
    out = []
    for name, st in stances:
        res = synth.judge_v2(body, wall, st)
        if "q" in res:
            out.append({"seed": seed, "stance": name, "body": body, "wall": wall, "st": st, "q": res["q"], "t_judge": res["t"]})
    return out


def observe(p: dict, sigma: float, variant: str, rng: np.random.Generator) -> dict:
    """Pose dict (body_model.pose layout) rebuilt from noisy keypoints; ends stay on the holds.

    ponytail: trunk axes R stay true (they only orient the shoulder/hip torque axes); recompute
    them from the noisy shoulders and hips if axis error turns out to matter.
    """
    def noise():
        e = rng.normal(0, sigma, 3)
        return {"iso": e, "plane": e * [1, 1, 0], "depth": e * [0, 0, 1], "depth_shift": shift}[variant]
    shift = np.array([0, 0, rng.normal(0, sigma)])
    roots = {l: v + noise() for l, v in p["roots"].items()}
    mids = {l: v + noise() for l, v in p["mids"].items()}
    ends = p["ends"]
    sh, pelvis = (roots["LH"] + roots["RH"]) / 2, (roots["LF"] + roots["RF"]) / 2
    head = p["segments"][1][1] + noise()
    segs = [(body_model.MASS["trunk"], sh + 0.4486 * (pelvis - sh)), (body_model.MASS["head"], head)]
    for l in body_model.LIMBS:
        prox, dist = ("upper", "lower_arm") if l[1] == "H" else ("thigh", "lower_leg")
        segs += [(body_model.MASS[prox], roots[l] + body_model.CM_FRAC[prox] * (mids[l] - roots[l]), l, "root"),
                 (body_model.MASS[dist], mids[l] + body_model.CM_FRAC[dist] * (ends[l] - mids[l]), l, "mid")]
    com = sum(m * c for m, c, *_ in segs) / sum(m for m, *_ in segs)
    return {"roots": roots, "mids": mids, "ends": ends, "segments": segs, "R": p["R"], "com": com}


def diagnose(case: dict, p: dict) -> dict:
    """Equilibrium + joint torques at a fixed pose (same contacts and caps as synth.judge_v2)."""
    body, wall, st, q = case["body"], case["wall"], case["st"], case["q"]
    overhang = wall["overhang"]
    fixed = [l for l in body_model.LIMBS if st.get(l) is not None]
    free = [l for l in ("LF", "RF") if st.get(l) is None]  # smearing feet, placed by the optimiser
    order = fixed + free
    cs = [Contact(l, synth.to_world(p["ends"][l], overhang)[0],
                  *(synth._contact_hold(l, wall["kind"][st[l]], wall["rot"][st[l]]) if l in fixed else (TYPES["smear"], 0.0)))
          for l in order]
    climber = Climber(mass_kg=body.mass, finger_strength=body.finger_kg / (TYPES["crimp"].cap * body.mass), hand_cap_bw=10.0)
    res = equilibrium(cs, synth.to_world(p["com"], overhang)[0], climber, overhang,
                      synth._joint_torques(body, p, p["ends"], overhang, order))
    if res["status"] != "ok":
        return {"t": np.inf, "feasible": False, "coarse": "balance", "fine": "balance", "active": "balance", "com": p["com"]}
    def fine_of(name):
        return name.rstrip("0123456789")
    def coarse_of(fine):
        return ("grip" if fine[1] == "H" else "foot") if fine in body_model.LIMBS else fine.split("_")[1]
    fine = fine_of(res["limiting"])
    # Min-max LP: several loads usually sit at t together, so the argmax alone is an arbitrary pick.
    active = sorted({fine_of(n) for n, v in res["loads"].items() if v >= 0.98 * res["t"]})
    return {"t": res["t"], "feasible": res["feasible"], "coarse": coarse_of(fine), "fine": fine, "active": "|".join(active),
            "com": p["com"]}


def hip_flex(p: dict, limb: str) -> float:
    thigh = p["mids"][limb] - p["roots"][limb]
    return float(np.degrees(np.arccos(np.clip(thigh @ -p["R"][:, 1] / np.linalg.norm(thigh), -1, 1))))


def run_seed(seed: int, reps: int) -> list[dict]:
    rows = []
    for k, case in enumerate(cases(seed)):
        st, wall = case["st"], case["wall"]
        a = np.radians(wall["overhang"])
        ends = {l: (np.array([*wall["uv"][st[l]], 0.0]) if st.get(l) is not None else None) for l in body_model.LIMBS}
        for j, l in enumerate(l for l in ("LF", "RF") if st.get(l) is None):  # smear positions from q (judge_v2 layout)
            ends[l] = np.array([case["q"][10 + 2 * j], case["q"][11 + 2 * j], 0.0])
        p = body_model.pose(case["body"], case["q"], ends, np.array([0.0, -np.cos(a), np.sin(a)]))
        true = diagnose(case, p)
        flex_true = {l: hip_flex(p, l) for l in ("LF", "RF") if st.get(l) is not None}
        base = {"seed": seed, "case": k, "stance": case["stance"], "overhang": wall["overhang"], "t_true": true["t"],
                "t_judge": case["t_judge"], "coarse_true": true["coarse"], "fine_true": true["fine"], "active_true": true["active"],
                "feasible_true": true["feasible"]}
        rng = np.random.default_rng([seed, k])
        for variant in VARIANTS:
            for level in LEVELS:
                sigma = level / np.sqrt(8 / np.pi)  # mean norm of 3D isotropic noise = sigma * 1.596
                for r in range(reps if level > 0 else 1):
                    obs = observe(p, sigma, variant, rng)
                    d = diagnose(case, obs)
                    flex_err = [abs(hip_flex(obs, l) - v) for l, v in flex_true.items()]
                    rows.append({**base, "variant": variant, "level": level, "rep": r, "t": d["t"], "feasible": d["feasible"],
                                 "coarse": d["coarse"], "fine": d["fine"], "active": d["active"], "com_err": float(np.linalg.norm(d["com"] - true["com"])),
                                 "hip_flex_err": float(np.mean(flex_err)) if flex_err else np.nan})
    return rows


def summarise(df: pd.DataFrame) -> pd.DataFrame:
    df = df.assign(uid=df.seed * 100 + df.case, t_bin=pd.cut(df.t_true, T_BINS, labels=T_NAMES).astype(str).where(np.isfinite(df.t_true), "balance"),
                   flip_feasible=df.feasible != df.feasible_true, flip_coarse=df.coarse != df.coarse_true,
                   flip_fine=df.fine != df.fine_true,
                   # tie-aware: wrong only when the observed bottleneck is none of the truly saturated ones
                   flip_active=[not set(a.split("|")) & set(b.split("|")) for a, b in zip(df.active, df.active_true)],
                   n_active_true=df.active_true.str.count(r"\|") + 1,
                   t_rel_err=(df.t - df.t_true).abs() / df.t_true.where(np.isfinite(df.t_true)))
    agg = dict(n_cases=("uid", "nunique"),
               flip_feasible=("flip_feasible", "mean"), flip_coarse=("flip_coarse", "mean"), flip_fine=("flip_fine", "mean"),
               flip_active=("flip_active", "mean"), n_active_true=("n_active_true", "mean"), t_rel_err_med=("t_rel_err", "median"), com_err_mean=("com_err", "mean"), hip_flex_err_mean=("hip_flex_err", "mean"))
    by_bin = df.groupby(["variant", "level", "t_bin"]).agg(**agg).reset_index()
    overall = df.groupby(["variant", "level"]).agg(**agg).reset_index().assign(t_bin="all")
    return pd.concat([overall, by_bin], ignore_index=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seeds", type=int, default=400)
    ap.add_argument("--start-seed", type=int, default=0)
    ap.add_argument("--reps", type=int, default=20, help="noise draws per case, variant and level")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", type=Path, default=Path("data/synth/noise_sens"))
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    t0, rows = time.time(), []
    seeds = range(a.start_seed, a.start_seed + a.seeds)
    with ProcessPoolExecutor(a.workers) as pool:
        for k, r in enumerate(pool.map(partial(run_seed, reps=a.reps), seeds, chunksize=4)):
            rows += r
            if (k + 1) % 20 == 0:
                print(f"{k + 1}/{a.seeds} seeds, rows={len(rows)}, {time.time() - t0:.0f}s", flush=True)
    df = pd.DataFrame(rows)
    df.to_parquet(a.out / "draws.parquet", index=False)
    # Sanity: noise-free diagnosis equals judge_v2's own t wherever judge_v2 solved its LP.
    zero = df[(df.level == 0) & np.isfinite(df.t_judge)]
    assert np.allclose(zero.t, zero.t_judge, rtol=1e-4), "noise-free diagnosis disagrees with judge_v2"
    s = summarise(df)
    s.to_csv(a.out / "summary.csv", index=False)
    pd.set_option("display.width", 200)
    print(s[s.t_bin == "all"].to_string(index=False))
    print(df.drop_duplicates(["seed", "case"]).groupby("coarse_true").size().rename("cases by true limit").to_string())
    print(f"done {time.time() - t0:.0f}s -> {a.out}")


if __name__ == "__main__":
    main()
