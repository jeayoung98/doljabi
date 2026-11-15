"""build_bkred_final.py 결과 확인 그림: 왼쪽 사진 색, 오른쪽 target(빨강)/notTarget(홀드마다 다른 색)/벽(회색)."""
import json, numpy as np, trimesh, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
D = "out/mesh3d/bkred_1102/final/"
H = json.load(open(D + "sim_export/holds_wall_cm.json", encoding="utf-8"))["holds"]
M = trimesh.load(D + "wall_cm_full.ply", process=False); lab = np.load(D + "face_hold_label.npy"); assert len(lab) == len(M.faces)
fc = M.triangles_center; C = M.visual.vertex_colors[:, :3][M.faces].mean(1) / 255
fig, ax = plt.subplots(1, 2, figsize=(26, 13))
ax[0].scatter(fc[::2, 0], fc[::2, 1], c=C[::2], s=0.2); ax[0].set_title("photo color")
pal = np.random.default_rng(1).uniform(0.2, 0.9, (lab.max() + 1, 3)); pal[:, 0] *= 0.3
col = np.tile([0.88, 0.88, 0.88], (len(lab), 1)); col[lab > 0] = pal[lab[lab > 0]]
tg = [int(h["hold_id"][1:]) for h in H if h["problem_ids"]]; col[np.isin(lab, tg)] = [1, 0.15, 0.1]
ax[1].scatter(fc[::2, 0], fc[::2, 1], c=col[::2], s=0.2); ax[1].set_title("red=문제 홀드(검정·빨강 문제 target), 그 외 색=다른 홀드(각각), 회색=벽")
for h in H:
    c = h["center_cm"]; ax[1].text(c[0], c[1], h["hold_id"][1:] + ("\n" + h["source_id"] if h["source_id"] else ""), fontsize=7, ha="center")
for a in ax: a.set_aspect("equal")
plt.tight_layout(); plt.savefig(D + "check_roles.png", dpi=60)
nt = [h for h in H if not h["problem_ids"]]
print("notTarget", len(nt), "크기 pct", np.percentile([max(h["width_cm"], h["height_cm"]) for h in nt], [5, 50, 95]).round(1))
