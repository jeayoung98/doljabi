"""Train and evaluate move-feasibility models on synthetic data (climbexp.synth).

Compares: (1) MLP with body features, (2) the same MLP without body features (body-blind),
(3) body-blind x a body-only skill score, (4) a 'reach only' rule. Splits by scenario so no
wall/stance appears in both sets. With random bodies (default data) every test body is unseen;
with the 6 archetypes (gen_synth --archetypes) a leave-one-body-type-out test runs instead.

Example: python scripts/train_synth.py --data data/synth/v1_3 --replicate data/synth/v1_3_rep1 --out data/synth/v1_3_results
"""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.stats import rankdata
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from climbexp.synth import LIMBS, WALL_KINDS  # noqa: E402

KINDS = list(WALL_KINDS)
BODY_COLS = ["body_height", "body_ape", "body_mass", "body_finger_kg", "body_arm_kg",
             "body_hip_flex_deg", "body_hip_abd_deg", "body_hip_wall_min"]
BODY_MU = np.array([1.72, 1.02, 65, 40, 80, 120, 55, 0.18])  # centre and spread of synth.random_body
BODY_SD = np.array([0.08, 0.03, 10, 10, 15, 12, 10, 0.04])
FEW_BODIES = 20  # at most this many distinct bodies = archetype data: per-body tables and leave-one-out
SLOTS = list(LIMBS) + ["T"]


def body_z(df: pd.DataFrame) -> np.ndarray:
    return (df[BODY_COLS].to_numpy(float) - BODY_MU) / BODY_SD


def quad(z: np.ndarray) -> np.ndarray:
    i, j = np.triu_indices(z.shape[1])
    return np.column_stack([np.ones(len(z)), z, z[:, i] * z[:, j]])


def per_body(df: pd.DataFrame) -> pd.DataFrame:
    return df.groupby("body").agg(ok=("ok", "mean"), **{c: (c, "first") for c in BODY_COLS})


def features(df: pd.DataFrame, use_body: bool = True, hold_info: bool = True) -> np.ndarray:
    """hold_info=False drops hold type and rotation (geometry only), for real walls where both are unknown."""
    cu = df[[f"{l}_u" for l in LIMBS]].mean(axis=1).to_numpy()
    cv = df[[f"{l}_v" for l in LIMBS]].mean(axis=1).to_numpy()
    cols = []
    for s in SLOTS:
        cols += [df[f"{s}_u"].to_numpy() - cu, df[f"{s}_v"].to_numpy() - cv]
        if not hold_info:
            continue
        rot = np.radians(df[f"{s}_rot"].to_numpy())
        cols += [np.sin(rot), np.cos(rot)]
        cols += [(df[f"{s}_kind"] == k).to_numpy(float) for k in KINDS]
    moving_u = np.choose(df.limb.map({l: i for i, l in enumerate(LIMBS)}).to_numpy(),
                         [df[f"{l}_u"].to_numpy() for l in LIMBS])
    moving_v = np.choose(df.limb.map({l: i for i, l in enumerate(LIMBS)}).to_numpy(),
                         [df[f"{l}_v"].to_numpy() for l in LIMBS])
    du, dv = df.T_u.to_numpy() - moving_u, df.T_v.to_numpy() - moving_v
    cols += [du, dv]
    cols += [(df.limb == l).to_numpy(float) for l in LIMBS]
    a = np.radians(df.overhang.to_numpy())
    cols += [np.sin(a), np.cos(a)]
    if use_body:
        cols += list(body_z(df).T)
        # Explicit reach ratio helps but the model must still learn the rest.
        reach = np.where(df.limb.str[1] == "H", (df.body_ape * df.body_height - 0.245 * df.body_height) / 2, 0.5 * df.body_height)
        cols.append(np.hypot(du, dv) / reach)
    return np.column_stack(cols).astype(np.float32)


def train_mlp(x, y, epochs=25, seed=0):
    torch.manual_seed(seed)
    mu, sd = x.mean(0), x.std(0) + 1e-6
    model = nn.Sequential(nn.Linear(x.shape[1], 256), nn.ReLU(), nn.Linear(256, 256), nn.ReLU(),
                          nn.Linear(256, 128), nn.ReLU(), nn.Linear(128, 1))
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
    X, Y = torch.tensor((x - mu) / sd), torch.tensor(y, dtype=torch.float32)
    pos = Y.mean().item()
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=torch.tensor((1 - pos) / max(pos, 1e-3)))
    for _ in range(epochs):
        perm = torch.randperm(len(X))
        for i in range(0, len(X), 512):
            idx = perm[i:i + 512]
            opt.zero_grad()
            loss_fn(model(X[idx]).squeeze(1), Y[idx]).backward()
            opt.step()
    return lambda z: torch.sigmoid(model(torch.tensor((z - mu) / sd))).squeeze(1).detach().numpy()


def auc(y, p):
    ranks = rankdata(p)  # ties share the average rank (confident predictions underflow to exactly 0 or 1)
    pos = y.astype(bool)
    n1, n0 = pos.sum(), (~pos).sum()
    return float((ranks[pos].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)) if n1 and n0 else float("nan")


def report(df, p, name):
    y = df.ok.to_numpy().astype(int)
    pred = (p >= 0.5).astype(int)
    out = {"model": name, "auc": auc(y, p), "accuracy": float((pred == y).mean()),
           "balanced_acc": float(0.5 * ((pred[y == 1] == 1).mean() + (pred[y == 0] == 0).mean()))}
    # Personalisation: moves whose outcome differs between body types.
    g = df.assign(p=p).groupby(["scenario_id", "move_id"])
    mixed = g.ok.transform(lambda s: 0 < s.mean() < 1).to_numpy(bool)
    out["acc_on_body_dependent_moves"] = float((pred[mixed] == y[mixed]).mean()) if mixed.any() else float("nan")
    # Within a move, does the model rank the body types that can do it above those that cannot?
    pairs = good = 0
    for _, grp in df.assign(p=np.round(p, 6))[mixed].groupby(["scenario_id", "move_id"]):  # equal inputs can differ in the last bits
        ok_p, bad_p = grp.p[grp.ok].to_numpy(), grp.p[~grp.ok].to_numpy()
        good += (ok_p[:, None] > bad_p[None, :]).sum() + 0.5 * (ok_p[:, None] == bad_p[None, :]).sum()  # ties = chance
        pairs += ok_p.size * bad_p.size
    out["body_ranking_within_move"] = float(good / pairs) if pairs else float("nan")
    if df.body.nunique() <= FEW_BODIES:
        out["per_body_acc"] = {b: float((pred[(df.body == b).to_numpy()] == y[(df.body == b).to_numpy()]).mean()) for b in sorted(df.body.unique())}
    return out


def label_noise(df: pd.DataFrame, rep: pd.DataFrame) -> dict:
    """Same scenarios judged with fresh pose samples (gen_synth --rep 1): the label noise ceiling.

    pair_diff_reproduced: of the (move, body pair) cases where two bodies disagree, the share that
    disagree the same way again. Body dependence that does not reproduce is judge noise.
    """
    key = ["scenario_id", "move_id", "body"]
    m = df.merge(rep.loc[rep.start_ok, key + ["ok"]], on=key, suffixes=("", "_rep"))[key + ["ok", "ok_rep"]]
    p = m.merge(m, on=key[:2])
    p = p[p.body_x < p.body_y]  # each body pair of a move once
    d = p.ok_x != p.ok_y
    same = d & (p.ok_rep_x == p.ok_x) & (p.ok_rep_y == p.ok_y)
    return {"rows": len(m), "label_flip": float((m.ok != m.ok_rep).mean()),
            "pair_diff_reproduced": float(same.sum() / d.sum()) if d.any() else float("nan")}


def load(d: Path) -> pd.DataFrame:
    return pd.concat([pd.read_parquet(f) for f in sorted(d.glob("part_*.parquet"))], ignore_index=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", type=Path, default=Path("data/synth/v1_3"))
    ap.add_argument("--out", type=Path, default=Path("data/synth/v1_3_results"))
    ap.add_argument("--epochs", type=int, default=25)
    ap.add_argument("--replicate", type=Path, help="gen_synth --rep 1 output for (a subset of) the same seeds")
    a = ap.parse_args()
    df = load(a.data)
    df = df[df.start_ok].reset_index(drop=True)  # moves only make sense from a stance the body can hold
    a.out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    scen = df.scenario_id.unique()
    test_s = set(rng.choice(scen, len(scen) // 5, replace=False))
    te = df.scenario_id.isin(test_s).to_numpy()
    tr_df, te_df = df[~te].reset_index(drop=True), df[te].reset_index(drop=True)
    few = df.body.nunique() <= FEW_BODIES
    results = {"n_rows": len(df), "n_scenarios": int(len(scen)), "n_bodies": int(df.body.nunique()), "ok_rate": float(df.ok.mean()),
               "body_dependent_move_share": float(df.groupby(["scenario_id", "move_id"]).ok.mean().between(0, 1, inclusive="neither").mean())}
    if few:
        results["ok_rate_by_body"] = df.groupby("body").ok.mean().round(3).to_dict()
    else:
        # Change in a body's ok rate per 1 SD of each trait with the others held fixed (linear fit), e.g. mass at equal height.
        pb = per_body(df)
        coef = np.linalg.lstsq(np.column_stack([np.ones(len(pb)), body_z(pb)]), pb.ok.to_numpy(float), rcond=None)[0][1:]
        results["ok_rate_effect_per_sd"] = dict(zip(BODY_COLS, coef.round(4).tolist()))
    if a.replicate:
        results["label_noise"] = label_noise(df, load(a.replicate))
    print(json.dumps(results, indent=1))
    models = []
    f_body = train_mlp(features(tr_df, True), tr_df.ok.to_numpy(float), a.epochs)
    models.append(report(te_df, f_body(features(te_df, True)), "mlp_with_body"))
    f_blind = train_mlp(features(tr_df, False), tr_df.ok.to_numpy(float), a.epochs)
    p_blind = f_blind(features(te_df, False))
    models.append(report(te_df, p_blind, "mlp_body_blind"))
    # Body as one 'skill' scalar: body-blind probability times a quadratic fit of each train body's ok rate
    # on its traits (exactly the per-body rate for the 6 archetypes). Beating this needs body x move
    # interactions (e.g. reach matters on long moves only), i.e. real personalisation.
    pb = per_body(tr_df)
    w = np.linalg.lstsq(quad(body_z(pb)), pb.ok.to_numpy(float), rcond=None)[0]
    skill = np.clip(quad(body_z(te_df)) @ w, 1e-3, None) / tr_df.ok.mean()
    models.append(report(te_df, np.clip(p_blind * skill, 0, 1), "blind_x_body_skill"))
    # Rule baseline: feasible if the target is within the limb's reach from the moving limb's hold.
    x_te = features(te_df, True)
    ratio = x_te[:, -1]
    models.append(report(te_df, 1 - np.clip(ratio, 0, 2) / 2, "rule_reach_ratio"))
    # Leave one body type out: train on the other types, test on the held-out type (test scenarios only).
    # The body-blind model trained on the same rows is the reference: body features only help if auc > auc_blind.
    loo = {}
    for b in sorted(df.body.unique()) if few else []:
        tr_b = tr_df[tr_df.body != b]
        te_b = te_df[te_df.body == b]
        y_b = te_b.ok.to_numpy()
        p = train_mlp(features(tr_b, True), tr_b.ok.to_numpy(float), a.epochs)(features(te_b, True))
        p0 = train_mlp(features(tr_b, False), tr_b.ok.to_numpy(float), a.epochs)(features(te_b, False))
        loo[b] = {"auc": auc(y_b.astype(int), p), "auc_blind": auc(y_b.astype(int), p0),
                  "accuracy": float(((p >= .5) == y_b).mean()), "accuracy_blind": float(((p0 >= .5) == y_b).mean())}
    results.update(models=models, leave_one_body_out=loo)
    (a.out / "results.json").write_text(json.dumps(results, indent=1, ensure_ascii=False), encoding="utf-8")
    for m in models:
        print(m["model"], {k: round(v, 3) for k, v in m.items() if isinstance(v, float)})
    if loo:
        print("leave-one-body-out auc (with body / blind)", {k: (round(v["auc"], 3), round(v["auc_blind"], 3)) for k, v in loo.items()})


if __name__ == "__main__":
    main()
