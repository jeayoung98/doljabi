"""ROC of our step model on the teammate's human labels next to our automatic table (11/13), from team_cross.py --save.

Left: pair level (every candidate pair of every single-limb test row, true pair(s) vs the rest). Right: row level, the
top-5 probability mass as a score for "the true pair is in the top 5". AUCs are means over the seeds; curves are seed 0.
Usage: python scripts/cross_roc.py --dir <npz dir> --out <png>
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from step_curves import BG, GRID, INK, MUTED, OURS, roc, style

SETS = (("human_touched", "사람 표시 자료, 만진 홀드 후보", OURS, "-"),
        ("human_route", "사람 표시 자료, 문제 홀드 전부", OURS, "--"),
        ("auto_touched", "자동 추출 자료, 만진 홀드 후보", MUTED, "-"))


K_COLOURS = {3: "#3a9bc8", 5: "#c97b2a", 10: "#8a6fd1"}  # the deck's k-curve colours (same as the main confidence ROC slide)


def k_curves(npz: Path, out: Path) -> None:
    """Row-level confidence ROC for k = 3, 5, 10 on one data set (seed 0 curves, AUC = mean over seeds)."""
    z = np.load(npz)
    fig, ax = plt.subplots(figsize=(8, 7), facecolor=BG)
    style(ax, "거짓 양성 비율 (틀린 동작 중 확신도가 기준 이상)", "참 양성 비율 (맞힌 동작 중 확신도가 기준 이상)")
    ax.plot([0, 1], [0, 1], color=MUTED, linestyle="--", linewidth=1.5, label="찍기 (AUC 0.50)")
    for k, c in K_COLOURS.items():
        au = np.mean([roc(z[f"conf{k}_s{s}"].astype(float), z[f"rank_s{s}"] <= k)[2] for s in range(3)])
        f, t, _ = roc(z[f"conf{k}_s0"].astype(float), z["rank_s0"] <= k)
        ax.plot(f, t, color=c, linewidth=2.5, label=f"상위 {k}개 (AUC {au:.2f})")
    ax.legend(facecolor=BG, edgecolor=GRID, labelcolor=INK, fontsize=15, loc="lower right")
    fig.tight_layout(); fig.savefig(out, dpi=150, facecolor=BG); plt.close(fig)
    print(f"wrote {out}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dir", type=Path)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--k-curves", help="data set name: draw its k = 3 / 5 / 10 confidence ROC instead")
    a = ap.parse_args()
    plt.rcParams["font.family"] = ["Malgun Gothic", "DejaVu Sans"]
    if a.k_curves:
        return k_curves(a.dir / f"{a.k_curves}.npz", a.out)
    fig, axs = plt.subplots(1, 2, figsize=(14, 6.4), facecolor=BG)
    for ax, title in zip(axs, ("후보 쌍: 정답 쌍 vs 나머지", "동작: 확신도로 상위 5개 적중 가려내기")):
        style(ax, "거짓 양성 비율", "참 양성 비율")
        ax.plot([0, 1], [0, 1], color=GRID, linestyle=":", linewidth=1.5, label="찍기 (AUC 0.5)")
        ax.set_title(title, color=INK, fontsize=16, pad=12)
    for name, label, colour, ls in SETS:
        z = np.load(a.dir / f"{name}.npz")
        pair = [roc(z[f"p_s{s}"].astype(float), z[f"y_s{s}"]) for s in range(3)]
        conf = [roc(z[f"conf5_s{s}"].astype(float), z[f"rank_s{s}"] <= 5) for s in range(3)]
        for ax, curves in zip(axs, (pair, conf)):
            ax.plot(curves[0][0], curves[0][1], color=colour, linestyle=ls, linewidth=2.5,
                    label=f"{label} (AUC {np.mean([c[2] for c in curves]):.2f})")
        print(f"{name}: pair AUC {np.mean([c[2] for c in pair]):.3f}, confidence AUC {np.mean([c[2] for c in conf]):.3f}")
    for ax in axs:
        ax.legend(facecolor=BG, edgecolor=GRID, labelcolor=INK, fontsize=12, loc="lower right")
    fig.tight_layout(); fig.savefig(a.out, dpi=150, facecolor=BG); plt.close(fig)
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
