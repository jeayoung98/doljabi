"""Pose fitting: for a stance the climber really held, find the model pose (pelvis x/y, torso lean, and the swivel angle
of each elbow/knee around its limb axis) that is closest to the real MediaPipe joints, with hands and feet kept on their
holds. Gives (1) how well the body model can reproduce real elbows/knees at all, (2) the error of the default bend guess
vs the fitted bend, (3) data-driven default swivel angles per limb.
usage: fit_pose.py <analysis_dir> [--verified] [--limit N]
reads stance/corpus_moves.csv, poseFrames, contacts (M), holdmaps, inventory/climbers.csv
writes stance/fit_pose.csv (one row per move: fitted params + joint errors), stance/fit_pose_summary.txt
Model joints compared with MediaPipe: shoulders, hips, elbows, knees, hand point (wrist + 0.35 forearm), toes. Wall plane cm.
ponytail: pelvis-wall distance fixed, Nelder-Mead on 7 parameters, no joint torque — judge v2 adds those
"""
import sys, os, csv, json, argparse
import numpy as np
from scipy.optimize import minimize
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import stance_search as S
from stance_corpus import to_cm, VIS

# poseFrames 16 points: 0 LS 1 RS 2 LE 3 RE 4 LW 5 RW 6 LH 7 RH 8 LK 9 RK 10 LA 11 RA 12 LHe 13 RHe 14 LT 15 RT
WEIGHT = dict(sh=1.0, hip=1.0, mid=1.0, end=0.5)


def limb_pose(body, J, limb, hold, phi):
    """3-D limb for one pelvis sample with the middle joint at swivel angle phi (rad) around the root→end axis.
    phi = 0 points away from the wall (+z); returns root, mid, end (3,) each and the joint angle"""
    L = body["arm"] if limb[1] == "H" else body["leg"]; s1, s2 = S.ARM_SPLIT if limb[1] == "H" else S.LEG_SPLIT; L1, L2 = s1 * L, s2 * L
    R = np.r_[J[limb][0], body["z_hip"]]; end2, _ = S.nearest(hold, J[limb]); E = np.r_[end2[0], 0.0]
    v = E - R; d = float(np.linalg.norm(v)); dc = float(np.clip(d, abs(L1 - L2) + 1e-6, L1 + L2 - 1e-6)); u = v / max(d, 1e-6)
    a = (L1 * L1 - L2 * L2 + dc * dc) / (2 * dc); h = np.sqrt(max(L1 * L1 - a * a, 0.0))
    e1 = np.array([0, 0, 1.0]) - u[2] * u; n1 = np.linalg.norm(e1); e1 = e1 / n1 if n1 > 1e-6 else np.array([1.0, 0, 0]); e2 = np.cross(u, e1)
    mid = R + a * u + h * (np.cos(phi) * e1 + np.sin(phi) * e2)
    return R, mid, E, float(np.degrees(np.arccos(np.clip((L1 * L1 + L2 * L2 - dc * dc) / (2 * L1 * L2), -1, 1))))


def model_joints(body, holds, stance, params):
    """params = [px, py, lean, phi_LH, phi_RH, phi_LF, phi_RF] → dict of wall-plane (x, y) joints + angles"""
    px, py, lean, *phis = params
    Jn = S.joints(body, dict(x=np.array([px]), y=np.array([py]), lean=np.array([lean]))); J = {k: v for k, v in Jn.items() if k != "lean"}
    out = {"LS": J["LH"][0], "RS": J["RH"][0], "LHip": J["LF"][0], "RHip": J["RF"][0], "hip": J["hip"][0], "sh": J["shoulder"][0], "angles": {}}
    for l, phi in zip(S.LIMBS, phis):
        if stance.get(l):
            R, mid, E, ang = limb_pose(body, J, l, holds[stance[l]], phi); out[l + "_mid"], out[l + "_end"] = mid[:2], E[:2]; out["angles"][l] = ang
        else:
            L = body["arm"] if l[1] == "H" else body["leg"]; s1 = (S.ARM_SPLIT if l[1] == "H" else S.LEG_SPLIT)[0]
            out[l + "_mid"], out[l + "_end"] = J[l][0] + (0, -0.5 * L * s1), J[l][0] + (0, -0.5 * L)
    return out


def real_joints(A, stem, t, hm):
    """MediaPipe joints at time t in wall cm: {name: (x, y) or None}"""
    pf = json.load(open(os.path.join(A, "poseFrames", stem + ".json"), encoding="utf-8")); ct = json.load(open(os.path.join(A, "contacts", stem + ".json"), encoding="utf-8"))
    tt = np.array([f["t"] for f in pf["frames"]]); i = int(np.argmin(np.abs(tt - t))); fr = pf["frames"][i]["points"]
    if not fr: return {}
    raw = np.array([p if p is not None else [np.nan] * 3 for p in fr], float); P = raw[:, :2] * [hm["frameW"], hm["frameH"]]; P[raw[:, 2] < VIS] = np.nan
    if ct.get("M"): M = np.array(ct["M"]); P = P @ M[:, :2].T + M[:, 2]
    cm = lambda k: None if not np.isfinite(P[k]).all() else np.array(to_cm(P[k], hm))
    hand = lambda w, e: None if cm(w) is None or cm(e) is None else cm(w) + 0.35 * (cm(w) - cm(e))
    return {"LS": cm(0), "RS": cm(1), "LHip": cm(6), "RHip": cm(7), "LH_mid": cm(2), "RH_mid": cm(3), "LF_mid": cm(8), "RF_mid": cm(9),
            "LH_end": hand(4, 2), "RH_end": hand(5, 3), "LF_end": cm(14), "RF_end": cm(15)}


def residuals(mj, rj):
    out = {}
    for k, r in rj.items():
        if r is not None and k in mj: out[k] = float(np.hypot(*(mj[k] - r)))
    return out


def cost(params, body, holds, stance, rj):
    mj = model_joints(body, holds, stance, params); res = residuals(mj, rj); c = 0.0
    for k, v in res.items(): c += (WEIGHT["sh"] if k in ("LS", "RS") else WEIGHT["hip"] if k in ("LHip", "RHip") else WEIGHT["mid"] if k.endswith("_mid") else WEIGHT["end"]) * v * v
    for l, ang in mj["angles"].items():   # joint-limit penalty
        lim = S.LIMIT["elbow_min"] if l[1] == "H" else S.LIMIT["knee_min"]
        if ang < lim: c += 50 * (lim - ang) ** 2
    return c


def default_phis(body, holds, stance, px, py, lean):
    """swivel angles the engine's fixed BEND preference would pick (so default vs fitted can be compared)"""
    Jn = S.joints(body, dict(x=np.array([px]), y=np.array([py]), lean=np.array([lean]))); out = []
    for l in S.LIMBS:
        if not stance.get(l): out.append(0.0); continue
        g = S.limb_geom(body, Jn, l, holds[stance[l]]); R, mid, E = g["root"][0], g["mid"][0], g["end"][0]
        u = (E - R) / max(np.linalg.norm(E - R), 1e-6); e1 = np.array([0, 0, 1.0]) - u[2] * u; n1 = np.linalg.norm(e1); e1 = e1 / n1 if n1 > 1e-6 else np.array([1.0, 0, 0]); e2 = np.cross(u, e1)
        w = mid - R - ((mid - R) @ u) * u; out.append(float(np.arctan2(w @ e2, w @ e1)))
    return out


def fit(body, holds, stance, rj, p0):
    best = None
    for seed in (p0, [*p0[:3], *np.radians([-60, 60, -60, 60])], [*p0[:3], *np.radians([60, -60, 60, -60])]):
        r = minimize(cost, seed, args=(body, holds, stance, rj), method="Nelder-Mead", options=dict(maxiter=4000, xatol=0.2, fatol=0.5))
        if best is None or r.fun < best.fun: best = r
    return best


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("analysis_dir"); ap.add_argument("--verified", action="store_true"); ap.add_argument("--limit", type=int); a = ap.parse_args(); A = a.analysis_dir
    moves = [m for m in csv.DictReader(open(os.path.join(A, "stance", "corpus_moves.csv"), encoding="utf-8-sig")) if m["full"] == "1" and (not a.verified or m.get("verified") == "1")][: a.limit]
    climbers = {list(r.values())[0]: r for r in csv.DictReader(open(os.path.join(A, "inventory", "climbers.csv"), encoding="utf-8-sig"))}
    rows = []
    for k, m in enumerate(moves, 1):
        g, p, stem = m["problem"], m["person"], m["video"]; c = climbers[p]; body = S.body_row(c)
        hm = json.load(open(os.path.join(A, "holdmaps", g + ".json"), encoding="utf-8")); H = S.load_holds(hm)
        nxt = {l: m[l + "_from"] for l in S.LIMBS}; nxt[m["limb"]] = m["hold_to"]; t = float(m.get("t_to_mid") or m["t_to"])
        rj = real_joints(A, stem, t, hm)
        if rj.get("LHip") is None or rj.get("RHip") is None: continue
        hip0 = (rj["LHip"] + rj["RHip"]) / 2; lean0 = float(m["lean_to"])
        d0 = default_phis(body, H, nxt, hip0[0], hip0[1], lean0); p0 = [hip0[0], hip0[1], lean0, *d0]
        res_def = residuals(model_joints(body, H, nxt, p0), rj)
        r = fit(body, H, nxt, rj, p0); res_fit = residuals(model_joints(body, H, nxt, r.x), rj)
        mids = ["LH_mid", "RH_mid", "LF_mid", "RF_mid"]
        row = dict(video=stem, problem=g, person=p, t=t, limb=m["limb"], hold_to=m["hold_to"], height=body["height"],
                   fit_px=round(r.x[0], 1), fit_py=round(r.x[1], 1), fit_lean=round(r.x[2], 1), real_px=round(hip0[0], 1), real_py=round(hip0[1], 1), real_lean=lean0,
                   **{f"phi_{l}": round(float(np.degrees(v)), 0) for l, v in zip(S.LIMBS, r.x[3:])}, **{f"phi0_{l}": round(float(np.degrees(v)), 0) for l, v in zip(S.LIMBS, d0)},
                   elbow_knee_err_default=round(float(np.mean([res_def[k] for k in mids if k in res_def])), 1) if any(k in res_def for k in mids) else None,
                   elbow_knee_err_fit=round(float(np.mean([res_fit[k] for k in mids if k in res_fit])), 1) if any(k in res_fit for k in mids) else None,
                   shoulder_err_fit=round(float(np.mean([res_fit[k] for k in ("LS", "RS") if k in res_fit])), 1) if any(k in res_fit for k in ("LS", "RS")) else None,
                   end_err_fit=round(float(np.mean([res_fit[k] for k in res_fit if k.endswith("_end")])), 1) if any(k.endswith("_end") for k in res_fit) else None,
                   n_joints=len(res_fit), cost=round(float(r.fun), 1))
        rows.append(row); print(k, stem, m["limb"], "elbow/knee err default", row["elbow_knee_err_default"], "→ fit", row["elbow_knee_err_fit"], "| phi", {l: row[f"phi_{l}"] for l in S.LIMBS})
    with open(os.path.join(A, "stance", "fit_pose.csv"), "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    med = lambda k: np.nanmedian([r[k] for r in rows if r[k] is not None]) if any(r[k] is not None for r in rows) else float("nan")
    L = [f"moves fitted: {len(rows)}",
         f"elbow/knee error (cm, mean of the 4 middle joints): default bend {med('elbow_knee_err_default'):.1f} → fitted {med('elbow_knee_err_fit'):.1f} | % height {100 * med('elbow_knee_err_fit') / med('height'):.1f}",
         f"after fitting: shoulder error {med('shoulder_err_fit'):.1f} cm | hand/foot point error {med('end_err_fit'):.1f} cm (ends are pinned to the hold outline, so this is contact-point + pose-model error)",
         f"fitted pelvis vs real hip mid: median {np.median([np.hypot(r['fit_px'] - r['real_px'], r['fit_py'] - r['real_py']) for r in rows]):.1f} cm | lean fitted-real median {np.median([abs(r['fit_lean'] - r['real_lean']) for r in rows]):.1f} deg",
         "fitted swivel angle per limb (deg, 0 = away from the wall, +/-90 = sideways): " + ", ".join(f"{l} median {np.median([r[f'phi_{l}'] for r in rows]):.0f} (default {np.median([r[f'phi0_{l}'] for r in rows]):.0f})" for l in S.LIMBS)]
    open(os.path.join(A, "stance", "fit_pose_summary.txt"), "w", encoding="utf-8").write("\n".join(L) + "\n"); print("\n" + "\n".join(L))


if __name__ == "__main__": main()
