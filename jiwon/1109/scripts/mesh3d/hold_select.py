"""hold_lift 결과에서 사람이 맞다고 한 홀드만 남긴다 → holds_final.json + 번호 개요 그림.
사용: python hold_select.py --seg results/lift_photo2 --keep K1,K3,K4,K5,R1,R2,R3,R4,R5,R6 --sparse-txt colmap_photo/sparse_txt
"""
import argparse, json, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from hold_relief import qvec2rot

ap = argparse.ArgumentParser()
ap.add_argument("--seg", required=True); ap.add_argument("--keep", required=True); ap.add_argument("--sparse-txt", required=True)
a = ap.parse_args()

keep = a.keep.split(",")
holds = {h["id"]: h for h in json.load(open(os.path.join(a.seg, "lift.json"), encoding="utf-8"))}
final = [holds[k] for k in keep]
json.dump(final, open(os.path.join(a.seg, "holds_final.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)

D = np.load(os.path.join(a.seg, "lift_points.npz")); P, C = D["P"], D["C"]
L = [l for l in open(os.path.join(a.sparse_txt, "images.txt")) if not l.startswith("#")][::2]
Rs = [qvec2rot(np.array(l.split()[1:5], float)) for l in L]
fwd = np.mean([R[2] for R in Rs], 0); fwd /= np.linalg.norm(fwd)
up = np.mean([-R[1] for R in Rs], 0); up -= (up @ fwd) * fwd; up /= np.linalg.norm(up)
rt = np.cross(fwd, up)
fig, ax = plt.subplots(figsize=(14, 14))
ax.scatter(P @ rt, P @ up, c=C / 255, s=0.4, alpha=0.35)
FACE = {"red": "red", "black": "black", "mint": "#3cbfa8", "orange": "#ff8c1a"}
for h in final:
    X = P[D["idx_" + h["id"]]]
    ax.scatter(X @ rt, X @ up, s=0.8, c=FACE.get(h["color"], "gray"))
    c = X.mean(0)
    ax.text(c @ rt, c @ up, h["id"], fontsize=16, weight="bold", color="white", ha="center", va="center",
            bbox=dict(boxstyle="round,pad=0.2", fc=FACE.get(h["color"], "gray"), alpha=.9))
ax.set_aspect("equal"); ax.axis("off"); ax.set_title(f"final holds: {', '.join(keep)}")
fig.savefig(os.path.join(a.seg, "holds_final.png"), dpi=70, bbox_inches="tight")
print("saved", len(final))
