"""Precision / recall with abstention, ROC curves and given-limb hold ranks for the step model (11/13, user).

Inputs (route_feet.py --step-only, one per seed): step_scores_<split>_s<seed>.csv (per scene: true rank, top-1 / top-5
probability mass, hold rank given the true limb for the model, nearest and nearest-above-first) and
step_pairs_<split>_s<seed>.npz (pooled pair scores p, true-pair flag y, scene index i).
  hit@k        the true (limb, hold) pair is in the top k
  abstention   show the k candidates only when conf (top-k probability mass) >= t: precision = hits among shown scenes,
               recall = hits among all scenes, coverage = shown / all; t sweeps the scenes' own confidences
  ROC (hit)    conf as a score for "this scene is a hit@k"
  ROC (pairs)  every scene's pairs pooled: the true pair against the others (the AUC reported as 0.96 is per scene)
Writes PNGs (dark slide style) to --out and prints the tables, mean over seeds.
Usage: python scripts/step_curves.py --dir <_nextmove copy> --out <dir> [--k 5]
"""
import argparse
from glob import glob
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

BG, INK, MUTED, GRID, OURS = "#0a0c0e", "#f2f5f8", "#828d9e", "#2e353f", "#3a9bc8"


def roc(score: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    """FPR, TPR (thresholds at every distinct score) and AUC (rank-sum, ties half)."""
    o = np.argsort(-score, kind="mergesort")
    s, t = score[o], y[o].astype(float)
    last = np.r_[np.diff(s) != 0, True]
    tp, fp = np.cumsum(t)[last], np.cumsum(1 - t)[last]
    tpr, fpr = np.r_[0, tp / t.sum()], np.r_[0, fp / (len(t) - t.sum())]
    return fpr, tpr, float(np.trapz(tpr, fpr))


def abstain(conf: np.ndarray, hit: np.ndarray) -> pd.DataFrame:
    """Per threshold (each scene's conf, descending): coverage, precision, recall."""
    o = np.argsort(-conf, kind="mergesort")
    h = hit[o].astype(float)
    n = np.arange(1, len(h) + 1)
    return pd.DataFrame({"t": conf[o], "coverage": n / len(h), "precision": np.cumsum(h) / n, "recall": np.cumsum(h) / len(h)})


def style(ax, xlabel, ylabel):
    ax.set_facecolor(BG)
    for s in ax.spines.values():
        s.set_color(GRID)
    ax.tick_params(colors=MUTED, labelsize=13)
    ax.grid(color=GRID, linewidth=0.8)
    ax.set_xlabel(xlabel, color=INK, fontsize=15)
    ax.set_ylabel(ylabel, color=INK, fontsize=15)
    ax.set_xlim(0, 1); ax.set_ylim(0, 1)


def demo() -> None:
    fpr, tpr, a = roc(np.array([3, 2, 1, 0.]), np.array([1, 1, 0, 0]))
    assert a == 1.0
    _, _, a = roc(np.array([1, 1, 1, 1.]), np.array([1, 0, 1, 0]))
    assert abs(a - 0.5) < 1e-9
    t = abstain(np.array([0.9, 0.5, 0.1]), np.array([1, 0, 1]))
    assert np.allclose(t.precision, [1, 0.5, 2 / 3]) and np.allclose(t.recall, [1 / 3, 1 / 3, 2 / 3])
    print("demo ok")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dir", type=Path)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--split", default="dev")
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--demo", action="store_true")
    a = ap.parse_args()
    if a.demo:
        return demo()
    plt.rcParams["font.family"] = ["Malgun Gothic", "DejaVu Sans"]
    a.out.mkdir(parents=True, exist_ok=True)
    seeds = sorted(glob(str(a.dir / f"step_scores_{a.split}_s?.csv")))
    assert seeds, "no step_scores files"
    covs = (1.0, 0.8, 0.6, 0.4, 0.2)
    tab, aucs, pair_aucs, given = [], [], [], []
    curves, rocs, procs = [], [], []
    for f in seeds:
        t = pd.read_csv(f)
        hit = (t["rank"] <= a.k).to_numpy()
        ab = abstain(t["conf5" if a.k == 5 else "conf1"].to_numpy(), hit)
        curves.append(ab)
        tab.append({c: ab.iloc[max(0, int(round(c * len(ab))) - 1)][["precision", "recall"]].to_numpy() for c in covs})
        fpr, tpr, au = roc(t["conf5" if a.k == 5 else "conf1"].to_numpy(), hit)
        rocs.append((fpr, tpr)); aucs.append(au)
        z = np.load(f.replace("step_scores", "step_pairs").replace(".csv", ".npz"))
        pf, pt, pa = roc(z["p"].astype(float), z["y"])
        procs.append((pf, pt)); pair_aucs.append(pa)
        g = {}
        for name, m in (("hand", t.limb < 2), ("foot", t.limb >= 2)):
            for col, lab in (("g_rank", "model"), ("g_drank", "nearest"), ("g_urank", "nearest above")):
                for k in (1, 3, 5, 10):
                    g[(name, lab, k)] = (t.loc[m, col] <= k).mean()
            g[(name, "n", 0)] = t.loc[m, "g_n"].median()
        given.append(g)
    print(f"{len(seeds)} seeds, {len(t)} scenes; hit@{a.k} {np.mean([c.recall.iloc[-1] for c in curves]):.1%}")
    print(f"ABSTENTION (show the {a.k} only when confident): coverage -> precision / recall")
    for c in covs:
        pr = np.mean([x[c] for x in tab], 0)
        print(f"  shown in {c:.0%} of scenes: precision {pr[0]:.1%}, recall {pr[1]:.1%}")
    print(f"ROC AUC of the confidence for hit@{a.k}: {np.mean(aucs):.3f} ± {np.std(aucs):.3f}")
    print(f"ROC AUC pooled pairs (true vs the others): {np.mean(pair_aucs):.3f} ± {np.std(pair_aucs):.3f}")
    gm = pd.Series({k: np.mean([g[k] for g in given]) for k in given[0]})
    print("GIVEN THE TRUE LIMB, hold top-1/3/5/10 (median candidates):")
    for name in ("hand", "foot"):
        print(f"  {name} (median {gm[(name, 'n', 0)]:.0f} holds): " + " | ".join(
            f"{lab} " + "/".join(f"{gm[(name, lab, k)] * 100:.1f}" for k in (1, 3, 5, 10)) for lab in ("model", "nearest", "nearest above")))

    # plots: seed 0 curves (others overlap), AUCs as means over seeds
    fig, ax = plt.subplots(figsize=(8, 6.4), facecolor=BG)
    style(ax, "재현율 (전체 장면 중 맞힌 비율)", "정밀도 (보여 준 장면 중 맞힌 비율)")
    c0 = curves[0]
    ax.set_xlim(0, 0.5)  # recall cannot pass hit@k
    ax.plot(c0.recall, c0.precision, color=OURS, linewidth=2.5, label=f"우리 모델 (상위 {a.k}개)")
    ax.axhline(c0.recall.iloc[-1], color=MUTED, linestyle="--", linewidth=1.5, label="항상 보여 줄 때")
    for c in (0.8, 0.4, 0.2):
        r = c0.iloc[max(0, int(round(c * len(c0))) - 1)]
        ax.plot(r.recall, r.precision, "o", color=OURS, markersize=9, markeredgecolor=BG, markeredgewidth=2)
        ax.annotate(f"{c:.0%} 장면에서 보여 줌", (r.recall, r.precision), textcoords="offset points", xytext=(10, 6), color=INK, fontsize=13)
    ax.legend(facecolor=BG, edgecolor=GRID, labelcolor=INK, fontsize=13, loc="upper right")
    fig.tight_layout(); fig.savefig(a.out / "step_pr.png", dpi=150, facecolor=BG); plt.close(fig)

    fig, axs = plt.subplots(1, 2, figsize=(14, 6.4), facecolor=BG)
    for ax, (fpr, tpr), au, title in ((axs[0], procs[0], np.mean(pair_aucs), "후보 쌍: 정답 쌍 vs 나머지"),
                                      (axs[1], rocs[0], np.mean(aucs), f"장면: 확신도로 상위 {a.k}개 적중 가려내기")):
        style(ax, "거짓 양성 비율", "참 양성 비율")
        ax.plot([0, 1], [0, 1], color=MUTED, linestyle="--", linewidth=1.5, label="찍기 (AUC 0.5)")
        ax.plot(fpr, tpr, color=OURS, linewidth=2.5, label=f"우리 모델 (AUC {au:.2f})")
        ax.set_title(title, color=INK, fontsize=16, pad=12)
        ax.legend(facecolor=BG, edgecolor=GRID, labelcolor=INK, fontsize=13, loc="lower right")
    fig.tight_layout(); fig.savefig(a.out / "step_roc.png", dpi=150, facecolor=BG); plt.close(fig)
    print(f"wrote {a.out / 'step_pr.png'}, {a.out / 'step_roc.png'}")


if __name__ == "__main__":
    main()
