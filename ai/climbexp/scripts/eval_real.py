"""Test a synthetic-only move model on real videos (sim-to-real check).

Trains geometry-only MLPs (no hold type or rotation: both are unknown on real walls) on synthetic
data, then scores real single-limb moves from the stance corpus (scripts/stance_corpus.py):
  1. feasibility: share of moves people actually made that the model calls possible (p >= 0.5);
  2. next hold: is the hold actually taken in the top 1/3 of the candidates, by the model, by the
     'nearest upward hold' rule, and by the rule restricted to model-feasible holds.
Real videos only show successes and no body data, so failures and personalisation are not tested.

Example: python scripts/eval_real.py --synth data/synth/v1_3 --out data/synth/v1_3_real
"""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from train_synth import BODY_COLS, BODY_MU, LIMBS, features, load, train_mlp  # noqa: E402

UNSET = ("unknown", "none")


def real_rows(corpus: Path, processed: Path, height: float) -> pd.DataFrame:
    """One row per (real single-limb move, candidate target hold), in synth's wall-local metres."""
    moves = pd.read_csv(corpus / "moves.csv")
    stances = pd.read_csv(corpus / "stances.csv").set_index(["video_id", "stance_id"])
    stature = pd.read_csv(corpus / "corpus_summary.csv").set_index("video_id").stature_px
    body = dict(zip(BODY_COLS, BODY_MU))
    body["body_height"] = height
    rows = []
    for k, mv in enumerate(moves[moves.n_changed == 1].itertuples()):
        a = stances.loc[(mv.video_id, mv.from_stance)]
        holds = json.loads((processed / mv.video_id / "holds.json").read_text(encoding="utf-8"))
        centre = {h["hold_id"]: h["center_px"] for h in holds}
        m_per_px = height / stature[mv.video_id]
        to_m = lambda x, y: (x * m_per_px, -y * m_per_px)  # image y points down, wall v points up
        pos = {}
        for l in LIMBS:  # a limb without a decided hold keeps its own position (geometry-only model)
            h = a[f"{l}_hold"]
            pos[l] = to_m(*centre[h]) if h not in UNSET else to_m(a[f"{l}_x_px"], a[f"{l}_y_px"])
        if not all(np.isfinite(pos[l]).all() for l in LIMBS):
            continue
        limb = mv.changed_limbs
        target = getattr(mv, f"{limb}_to")
        used = {a[f"{l}_hold"] for l in LIMBS}
        route = set(stances.loc[mv.video_id][[f"{l}_hold" for l in LIMBS]].stack()) - set(UNSET)
        for hid, c in centre.items():
            u, v = to_m(*c)
            dist = np.hypot(u - pos[limb][0], v - pos[limb][1])
            if hid in used or (dist > (1.6 if limb[1] == "H" else 1.2) and hid != target):
                continue
            row = {"move": k, "video_id": mv.video_id, "limb": limb, "hold": hid, "is_target": hid == target,
                   "in_route": hid in route, "dist": dist, "dv": v - pos[limb][1], "T_u": u, "T_v": v, "overhang": 0.0, **body}
            for l in LIMBS:
                row.update({f"{l}_u": pos[l][0], f"{l}_v": pos[l][1]})
            rows.append(row)
    return pd.DataFrame(rows)


def ranks(c: pd.DataFrame) -> dict:
    """Rank of the actual target (1 = first) under each scorer, within one move's candidates."""
    up = c.dv > 0
    order = {"model": c.p_body.rank(ascending=False, method="average"),
             "model_blind": c.p_blind.rank(ascending=False, method="average"),
             # nearest upward hold first, then the other upward holds, then the rest, each by distance
             "rule_nearest_up": (~up * 1e3 + c.dist).rank(method="average"),
             "rule_if_feasible": ((~(up & (c.p_body >= 0.5))) * 1e3 + (~up) * 1e3 + c.dist).rank(method="average")}
    t = c.is_target.to_numpy()
    out = {name: float(r[t].iloc[0]) for name, r in order.items()}
    out["n_candidates"] = len(c)
    return out


def summary(rows: pd.DataFrame) -> dict:
    per = pd.DataFrame([{**ranks(c), "p_target": float(c.p_body[c.is_target].iloc[0])}
                        for _, c in rows.groupby("move") if c.is_target.any()])
    out = {"moves": len(per), "candidates_median": float(per.n_candidates.median()),
           "target_feasible_rate": float((per.p_target >= 0.5).mean()),
           "candidate_feasible_rate": float((rows.p_body >= 0.5).mean())}
    for name in ("model", "model_blind", "rule_nearest_up", "rule_if_feasible"):
        out[name] = {f"top{k}": float((per[name] <= k).mean()) for k in (1, 3)}
    out["random"] = {f"top{k}": float(np.minimum(k / per.n_candidates, 1).mean()) for k in (1, 3)}
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--synth", type=Path, default=Path("data/synth/v1_3"))
    ap.add_argument("--corpus", type=Path, default=Path("data/processed/_corpus"))
    ap.add_argument("--out", type=Path, default=Path("data/synth/v1_3_real"))
    ap.add_argument("--height", type=float, default=1.72, help="assumed climber height (m) for px -> m")
    ap.add_argument("--epochs", type=int, default=25)
    a = ap.parse_args()
    syn = load(a.synth)
    syn = syn[syn.start_ok].reset_index(drop=True)
    y = syn.ok.to_numpy(float)
    f_body = train_mlp(features(syn, True, hold_info=False), y, a.epochs)
    f_blind = train_mlp(features(syn, False, hold_info=False), y, a.epochs)
    rows = real_rows(a.corpus, a.corpus.parent, a.height)
    rows["p_body"] = f_body(features(rows, True, hold_info=False))
    rows["p_blind"] = f_blind(features(rows, False, hold_info=False))
    res = {"height_assumed_m": a.height, "all_detected_holds": summary(rows),
           "route_holds_only": summary(rows[rows.in_route | rows.is_target])}
    a.out.mkdir(parents=True, exist_ok=True)
    rows.to_csv(a.out / "real_candidates.csv", index=False)
    (a.out / "results.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
