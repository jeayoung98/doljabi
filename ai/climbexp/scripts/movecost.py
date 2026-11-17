"""Physical cost of one limb move (quasi-static), on the move as filmed and on interpolated paths.

Question: can the cost of a candidate move be estimated without its future frames? On real moves, where the filmed
path is the reference, the same costs are computed three ways:
  obs    : body fitted to the 2D skeleton on every sampled frame from release to contact
  interp : fitted start pose and fitted end pose, pose variables linearly interpolated in between
  pred   : fitted start pose, end pose from IK alone (moving limb on the target hold centre, no end-frame data),
           interpolated; this is what a candidate hold gets at prediction time
Assumptions: body = synth.BODY_TYPES["standard"] (1.70 m), image px -> metres by 1.70 / stature_px, vertical wall,
every hand hold a jug and every foot hold a foot chip (types unknown). The other limbs stay where they were at
release. Per frame the equilibrium LP (statics.equilibrium, minimum worst load) spreads the weight over the limbs on
holds with the joint torque rows of synth._joint_torques; the moving limb's own gravity torque is added.
Costs per move:
  joint_work: sum over frames and the 8 shoulder/elbow/hip/knee joints of mean |torque| x segment rotation (J)
  cm_work   : body weight x upward CM travel (J)
  peak_nm   : largest joint torque on the path
--noise refits obs with keypoints jittered by that many statures (rank stability of the costs themselves).
Writes _nextmove/movecost.csv; prints Spearman rank agreement of interp / pred / noisy with obs.
"""
import argparse
from functools import partial
import json
from multiprocessing import Pool
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import pandas as pd
from scipy.optimize import least_squares, linprog
from scipy.stats import spearmanr

from climbexp import body_model
from climbexp.config import ROOT, load_config
from climbexp.contacts import NONE, UNKNOWN
from climbexp.statics import G, TYPES, Climber, Contact, _cone_generators
from climbexp.synth import BODY_TYPES, _joint_torques, to_world

BODY = BODY_TYPES["standard"]
LIMBS = body_model.LIMBS
DOWN = np.array([0.0, -1.0, 0.0])  # vertical wall: gravity along -v
STEPS, AIR_N, MIN_TRAVEL = 16, 0.10, 0.1
# MediaPipe landmark ids of the limb roots (shoulder / hip) and middles (elbow / knee).
ROOT_ID = {"LH": 11, "RH": 12, "LF": 23, "RF": 24}
MID_ID = {"LH": 13, "RH": 14, "LF": 25, "RF": 26}
LO = np.array([-np.inf, -np.inf, BODY.hip_wall_min, -0.6, -0.9, -0.9, *[-1.6] * 4])
HI = np.array([np.inf, np.inf, BODY.hip_wall_min + 0.8, 0.6, 0.6, 0.9, *[1.6] * 4])


def fit_pose(obs: dict | None, ends: dict, q0: np.ndarray) -> tuple[np.ndarray, float]:
    """Pose q (body_model) with the limb ends fixed, closest to the observed roots/middles (wall-local u, v);
    obs None = IK only. Returns q and the RMS 2D joint error (m, NaN without obs)."""
    def fun(q):
        hard, soft, info = body_model.residuals(BODY, q, ends, DOWN)
        r = [10 * hard, 0.3 * soft]
        if obs:
            p = info["pose"]
            r += [p[key][l][:2] - obs[(key, l)] for key in ("roots", "mids") for l in LIMBS if (key, l) in obs]
        return np.concatenate([np.ravel(x) for x in r])
    lo = np.r_[q0[:2] - 1.0, LO[2:]]
    hi = np.r_[q0[:2] + 1.0, HI[2:]]
    q = least_squares(fun, np.clip(q0, lo + 1e-6, hi - 1e-6), bounds=(lo, hi), max_nfev=80, ftol=1e-6, xtol=1e-6).x
    if not obs:
        return q, np.nan
    p = body_model.pose(BODY, q, ends, DOWN)
    err = [np.linalg.norm(p[key][l][:2] - obs[(key, l)]) for key in ("roots", "mids") for l in LIMBS if (key, l) in obs]
    return q, float(np.sqrt(np.mean(np.square(err))))


def joint_state(p: dict) -> dict:
    """Per joint: the direction of its segment (shoulder/hip: upper limb in the trunk frame) or its bend angle."""
    out = {}
    for l in LIMBS:
        root, mid, end = p["roots"][l], p["mids"][l], p["ends"][l]
        up = p["R"].T @ (mid - root)
        out[(l, "root")] = up / np.linalg.norm(up)
        a, b = root - mid, end - mid
        out[(l, "mid")] = float(np.arccos(np.clip(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12), -1, 1)))
    return out


def frame_torques(q: np.ndarray, ends: dict, moving: str, held: dict) -> tuple[dict, dict, np.ndarray] | None:
    """Joint torque magnitudes (Nm) for one pose, the joint state and the CM; None if no equilibrium."""
    p = body_model.pose(BODY, q, ends, DOWN)
    order = [l for l in LIMBS if l != moving and held.get(l)]
    kind = lambda l: TYPES["jug" if l[1] == "H" else ("foot_chip" if held[l] == "hold" else "smear")]
    cs = [Contact(l, to_world(ends[l], 0.0)[0], kind(l)) for l in order]
    climber = Climber(mass_kg=BODY.mass, finger_strength=BODY.finger_kg / (TYPES["crimp"].cap * BODY.mass), hand_cap_bw=10.0)
    rows = _joint_torques(BODY, p, ends, 0.0, order)
    res = relaxed_equilibrium(cs, to_world(p["com"], 0.0)[0], climber, rows)
    if res is None:
        return None
    tq = {}
    for r in rows:  # loads = |a.f + b| / limit; shoulder/hip have 3 axis rows -> vector norm
        limb, joint = r["name"].split("_")
        key = (limb, "root" if joint.rstrip("012") in ("shoulder", "hip") else "mid")
        tq[key] = tq.get(key, 0.0) + (res["loads"][r["name"]] * r["limit"]) ** 2
    tq = {k: np.sqrt(v) for k, v in tq.items()}
    tq[("body", "imbalance")] = res["imbalance"]  # unbalanced moment (Nm), kept apart from joint work below
    g = np.array([0.0, -G, 0.0]) * BODY.mass  # the moving limb holds itself up
    root, mid = p["roots"][moving], p["mids"][moving]
    segs = [(m * g, c, rest[1]) for m, c, *rest in p["segments"] if rest and rest[0] == moving]
    tq[(moving, "root")] = float(np.linalg.norm(sum(np.cross(c - root, f) for f, c, _ in segs)))
    tq[(moving, "mid")] = float(np.linalg.norm(sum(np.cross(c - mid, f) for f, c, tag in segs if tag == "mid")))
    return tq, joint_state(p), p["com"]


def relaxed_equilibrium(contacts: list[Contact], com: np.ndarray, climber: Climber, torques: list) -> dict | None:
    """statics.equilibrium on a vertical wall with the moment balance relaxed: minimise the worst load fraction t
    plus a large weight on the unbalanced moment. With two contacts the body can only balance when the CM sits
    under their line, so a filmed two-point move (a barn door held by momentum) would otherwise have no solution;
    the leftover moment is returned as `imbalance` (Nm). None if the LP fails."""
    weight = climber.mass_kg * G
    blocks, caps, axes = [], [], []
    for c in contacts:
        g, axis = _cone_generators(c, 0.0)
        blocks.append(g); axes.append(axis)
        limb_cap = (climber.hand_cap_bw if c.limb in ("LH", "RH") else climber.foot_cap_bw) * weight
        hold_cap = np.inf if c.hold.cap is None else c.hold.cap * weight * (climber.finger_strength if c.hold.finger else 1.0)
        caps.append(min(limb_cap, hold_cap) * c.cap_scale)
    n_gen = [len(b) for b in blocks]
    m = sum(n_gen)
    n = m + 1 + 6  # cone weights, t, moment slack + and - (3 each)
    A_eq, b_eq = np.zeros((6, n)), np.zeros(6)
    b_eq[2] = weight
    col = 0
    for c, g in zip(contacts, blocks):
        r = np.asarray(c.position, float) - np.asarray(com, float)
        for e in g:
            A_eq[:3, col], A_eq[3:, col] = e, np.cross(r, e)
            col += 1
    A_eq[3:, m + 1:m + 4], A_eq[3:, m + 4:] = np.eye(3), -np.eye(3)
    A_ub, b_ub, col = [], [], 0
    for g, axis, cap in zip(blocks, axes, caps):
        row = np.zeros(n); row[col:col + len(g)] = g @ axis; row[m] = -cap
        A_ub.append(row); b_ub.append(0.0); col += len(g)
    starts = np.cumsum([0] + n_gen[:-1])
    coefs = []
    for tq in torques:
        coef = np.zeros(n)
        s = starts[tq["contact"]]
        coef[s:s + n_gen[tq["contact"]]] = blocks[tq["contact"]] @ np.asarray(tq["a"], float)
        coefs.append(coef)
        for sign in (1, -1):
            row = sign * coef; row[m] = -tq["limit"]
            A_ub.append(row); b_ub.append(-sign * tq["b"])
    cost = np.zeros(n); cost[m] = 1.0; cost[m + 1:] = 10.0  # 1 Nm of imbalance costs as much as 10 full loads
    res = linprog(cost, A_ub=np.array(A_ub), b_ub=b_ub, A_eq=A_eq, b_eq=b_eq, bounds=[(0, None)] * n, method="highs")
    if res.status != 0:
        return None
    loads = {tq["name"]: float(abs(coef @ res.x + tq["b"]) / tq["limit"]) for tq, coef in zip(torques, coefs)}
    return {"t": float(res.x[m]), "loads": loads, "imbalance": float(np.linalg.norm(res.x[m + 1:m + 4] - res.x[m + 4:]))}


def path_cost(path: list[tuple[np.ndarray, dict]], moving: str, held: dict) -> dict:
    """Work, peak torque and mean unbalanced moment along a sequence of (q, ends)."""
    frames = [frame_torques(q, e, moving, held) for q, e in path]
    ok = [f for f in frames if f is not None]
    if len(ok) < max(2, len(frames) // 2):
        return dict(joint_work=np.nan, cm_work=np.nan, peak_nm=np.nan, peak_joint="", imbalance_nm=np.nan,
                    failed=1 - len(ok) / len(frames))
    work = 0.0
    for (t0, s0, _), (t1, s1, _) in zip(ok[:-1], ok[1:]):
        for k in s0:
            turn = np.arccos(np.clip(s0[k] @ s1[k], -1, 1)) if k[1] == "root" else abs(s1[k] - s0[k])
            work += 0.5 * (t0.get(k, 0.0) + t1.get(k, 0.0)) * turn
    lift = np.diff([c[1] for _, _, c in ok])
    peak = max(((v, k) for t, _, _ in ok for k, v in t.items() if k[0] != "body"), key=lambda x: x[0])
    return dict(joint_work=work, cm_work=BODY.mass * G * float(lift[lift > 0].sum()), peak_nm=peak[0],
                peak_joint="_".join(peak[1]), imbalance_nm=float(np.mean([t[("body", "imbalance")] for t, _, _ in ok])),
                failed=1 - len(ok) / len(frames))


def interpolate(q0, q1, e0: dict, e1: dict, moving: str, n: int) -> list[tuple[np.ndarray, dict]]:
    out = []
    for s in np.linspace(0, 1, n):
        e = dict(e0)
        e[moving] = (1 - s) * e0[moving] + s * e1[moving] + np.array([0, 0, AIR_N * np.sin(np.pi * s)])
        out.append(((1 - s) * q0 + s * q1, e))
    return out


def video_moves(bundle: Path, stature: float, rng: np.random.Generator, max_per_video: int) -> list[dict]:
    """Move contexts: per sampled frame the observed roots/middles and limb ends (wall-local metres)."""
    s = BODY.height / stature
    try:
        moves = pd.read_csv(bundle / "experiments/contacts/moves.csv")
    except pd.errors.EmptyDataError:
        return []
    moves = moves[~moves.same_hold.astype(bool) & ~moves.hidden_during.astype(bool)]
    if moves.empty:
        return []
    sk = pd.read_parquet(bundle / "skeleton.parquet")
    sk = sk[sk.visibility >= 0.5].set_index(["frame_idx", "landmark_id"])[["x_px", "y_px"]]
    limbs = pd.read_parquet(bundle / "limbs.parquet").set_index(["frame_idx", "limb"])[["x_px", "y_px"]]
    con = pd.read_parquet(bundle / "experiments/contacts/contacts.parquet")
    con["label"] = con.hold_id.where(con.inferred_hold.isna(), con.inferred_hold)
    con = con.set_index(["frame_idx", "limb"]).label
    holds = {h["hold_id"]: np.array(h["center_px"], float) for h in json.loads((bundle / "holds.json").read_text(encoding="utf-8"))}
    uv = lambda xy: np.array([xy[0] * s, -xy[1] * s])
    out = []
    for m in moves.sample(frac=1, random_state=int(rng.integers(1 << 30))).itertuples():
        f0, f1 = int(m.release_frame), int(m.contact_frame)
        frames = np.unique(np.linspace(f0, f1, STEPS).round().astype(int))
        if len(frames) < 3 or m.to_hold not in holds:
            continue
        try:
            e_start = {l: uv(limbs.loc[(f0, l)].to_numpy()) for l in LIMBS}
            path_ends = [uv(limbs.loc[(f, m.limb)].to_numpy()) for f in frames]
        except KeyError:
            continue
        # Other limbs: on a hold, or (feet only) smearing the bare wall where they are; free hands hang.
        held = {}
        for l in LIMBS:
            if l == m.limb:
                continue
            on = con.get((f0, l), NONE) not in (NONE, UNKNOWN)
            if on or (l[1] == "F" and np.isfinite(e_start[l]).all()):
                held[l] = "hold" if on else "smear"
        hands = [l for l in held if l[1] == "H"]
        if not hands or len(held) < 2 or not np.isfinite([e_start[l] for l in list(held) + [m.limb]]).all():
            continue
        if not np.isfinite(path_ends).all() or np.linalg.norm(path_ends[-1] - path_ends[0]) < MIN_TRAVEL * BODY.height:
            continue
        obs = []
        for f in frames:
            o = {}
            for key, ids in (("roots", ROOT_ID), ("mids", MID_ID)):
                for l, i in ids.items():
                    if (f, i) in sk.index:
                        o[(key, l)] = uv(sk.loc[(f, i)].to_numpy())
            obs.append(o)
        if len(obs[0]) < 4:  # need a start body to fit
            continue
        out.append(dict(video=bundle.name, limb=m.limb, from_hold=m.from_hold, to_hold=m.to_hold, release=f0,
                        contact=f1, held=held, e_start=e_start, path_ends=path_ends, obs=obs,
                        target=uv(holds[m.to_hold]), stature=stature))
        if len(out) >= max_per_video:
            break
    return out


def wall_ends(e2d: dict, moving: str, moving_end: np.ndarray, n: float) -> dict:
    e = {l: np.r_[e2d[l], 0.0] for l in LIMBS if l != moving}
    e[moving] = np.r_[moving_end, n]
    return e


def score_move(mv: dict, seed: int, noise: float = 0.0) -> dict:
    l, ends_seq = mv["limb"], []
    for k, pe in enumerate(mv["path_ends"]):
        last = k in (0, len(mv["path_ends"]) - 1)
        ends_seq.append(wall_ends(mv["e_start"], l, pe, 0.0 if last else AIR_N))
    held = mv["held"]
    for x in LIMBS:  # limbs not on a hold hang free in the pose (body_model: end None)
        if x != l and x not in held:
            for e in ends_seq:
                e[x] = None
    pelvis = np.mean([v for v in mv["obs"][0].values()], axis=0)
    q0 = np.array([pelvis[0], pelvis[1] - 0.25, BODY.hip_wall_min + 0.15, 0, 0, 0, 0, 0, 0, 0])

    def fit_path(obs_seq):
        qs, errs, q = [], [], q0
        for o, e in zip(obs_seq, ends_seq):
            q, err = fit_pose(o, e, q)
            qs.append(q); errs.append(err)
        return qs, float(np.nanmean(errs))
    qs, fit_err = fit_path(mv["obs"])
    n = len(qs)
    e_pred_end = dict(ends_seq[-1]); e_pred_end[l] = np.r_[mv["target"], 0.0]
    q_pred_end, _ = fit_pose(None, e_pred_end, qs[0])
    row = dict(video=mv["video"], limb=l, from_hold=mv["from_hold"], to_hold=mv["to_hold"], release=mv["release"],
               contact=mv["contact"], n_frames=n, n_held=sum(h == "hold" for h in held.values()),
               n_smear=sum(h == "smear" for h in held.values()), fit_rms_m=fit_err,
               travel_m=float(np.linalg.norm(mv["path_ends"][-1] - mv["path_ends"][0])),
               end_pose_err_m=float(np.mean([np.linalg.norm(body_model.pose(BODY, q_pred_end, e_pred_end, DOWN)[k][x]
                                                            - body_model.pose(BODY, qs[-1], ends_seq[-1], DOWN)[k][x])
                                             for k in ("roots", "mids") for x in LIMBS])))
    variants = {"obs": list(zip(qs, ends_seq)),
                "interp": interpolate(qs[0], qs[-1], ends_seq[0], ends_seq[-1], l, n),
                "pred": interpolate(qs[0], q_pred_end, ends_seq[0], e_pred_end, l, n)}
    if noise > 0:
        rng = np.random.default_rng(seed)
        sd = noise * BODY.height
        noisy = [{k: v + rng.normal(0, sd, 2) for k, v in o.items()} for o in mv["obs"]]
        variants["noisy"] = list(zip(fit_path(noisy)[0], ends_seq))
    for name, path in variants.items():
        row.update({f"{name}_{k}": v for k, v in path_cost(path, l, held).items()})
    return row


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", type=Path, default=ROOT / "configs/default.yaml")
    ap.add_argument("--max-moves", type=int, default=400)
    ap.add_argument("--per-video", type=int, default=4)
    ap.add_argument("--noise", type=float, default=0.01, help="keypoint jitter for the stability check, statures")
    ap.add_argument("--workers", type=int, default=16)
    a = ap.parse_args()
    root = Path(load_config(a.config)["paths"]["output_dir"])
    summary = pd.read_csv(root / "_corpus/corpus_summary.csv", encoding="utf-8-sig").query("status == 'ok'")
    rng = np.random.default_rng(0)
    moves = []
    for v, st in zip(summary.video_id, summary.stature_px):
        moves += video_moves(root / v, st, rng, a.per_video)
    moves = [moves[i] for i in rng.permutation(len(moves))[:a.max_moves]]
    print(f"{len(moves)} moves from {len({m['video'] for m in moves})} videos", flush=True)
    with Pool(a.workers) as pool:
        rows = pool.starmap(partial(score_move, noise=a.noise), [(m, i) for i, m in enumerate(moves)])
    df = pd.DataFrame(rows)
    out = root / "_nextmove/movecost.csv"
    out.parent.mkdir(exist_ok=True)
    df.to_csv(out, index=False)
    print(f"fit RMS median {df.fit_rms_m.median() * 100:.1f} cm, predicted end pose error median {df.end_pose_err_m.median() * 100:.1f} cm")
    for cost in ("joint_work", "cm_work", "peak_nm"):
        for other in ("interp", "pred", "noisy"):
            c = f"{other}_{cost}"
            if c not in df:
                continue
            ok = df[[f"obs_{cost}", c]].dropna()
            rho = spearmanr(ok.iloc[:, 0], ok.iloc[:, 1]).statistic
            ratio = (ok.iloc[:, 1] / ok.iloc[:, 0].replace(0, np.nan)).median()
            print(f"{cost:10s} obs vs {other:6s}: n {len(ok)}, Spearman {rho:.2f}, median ratio {ratio:.2f}")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
