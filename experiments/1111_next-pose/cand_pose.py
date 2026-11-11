"""Body pose for every candidate of the list: the MLP of next_pose.py on the candidates the pipeline already makes (11/11).

Pipeline on test v2: transformer top 10 (run/tf_misses/cands.pkl) -> coarse veto + efficiency (run/eff_rank.pkl) ->
here: the 25 joints of the arrival stance of each candidate (weights run/next_pose_mlp.pt, saved by next_pose.py).
The transformer still makes the candidates; the MLP only answers "what does the body look like after this move".
Rows: test v2 rows whose pose at A is trusted (D["body"]); the MLP never saw their videos.

Measured (a candidate that is not the real move has no true pose, so only the first line is an error):
  1. candidates that are the real move (strict: same limbs, every target within knn.HIT): pose error against the real
     B, beside the MLP given the real move and copy A on the same rows. (tf_pose.py's merged model: 0.205 on its own
     hits, about 185 rows per seed.)
  2. limb ends: distance between the pose's limb-end joint and the target the candidate sends that limb to.
  3. stretch: the longest arm / leg segment of the pose over the same segment in A (2D). Real stances are the yardstick.
  4. how far the hips go.

Input (in run/): moves.npz / moves.csv and the split files (knn.load), tf_misses/cands.pkl (tf_misses.py), eff_rank.pkl
  (eff_rank.py), next_pose_mlp.pt (next_pose.py in this folder).
Usage (from run/, R = <repo>, needs torch): PYTHONPATH=$R/src python $R/experiments/1111_next-pose/cand_pose.py
  -> run/cand_pose.txt, run/cand_pose.pkl (per row: poses of its candidates in A's frame, efficiency order, which
     candidates are the real move, arm_px / com_px to go back to image pixels); draw with cand_pose_draw.py
"""
import os, pickle, pathlib, numpy as np, knn, tf_curve as T, eff_rank as E
from next_pose import predict, SEEN, GROUPS

END = [23, 24, 17, 20]                                  # limb-end joints lh rh lf rf (build_table.END)
SEG = [(5, 7), (7, 9), (6, 8), (8, 10), (11, 13), (13, 15), (12, 14), (14, 16)]     # upper arm, forearm, thigh, shin
out = []
def P(*a):
    s = " ".join(str(x) for x in a); print(s, flush=True); out.append(s)


def stretch(p, a):
    """Longest segment of pose p (25, 2) relative to the same segment of stance a (25, 3); segments seen in a only."""
    r = [np.linalg.norm(p[i] - p[j]) / np.linalg.norm(a[i, :2] - a[j, :2]) for i, j in SEG
         if a[i, 2] > SEEN and a[j, 2] > SEEN and np.linalg.norm(a[i, :2] - a[j, :2]) > 0.15]
    return max(r) if r else np.nan


if __name__ == "__main__":
    D = E.D; d = np.load(os.environ.get("MOVES", "moves") + ".npz"); ok = knn.ok_rows(d)
    A, B = np.nan_to_num(d["A"][ok]), np.nan_to_num(d["B"][ok]); arm, com = d["arm_px"][ok], d["com_a_px"][ok]
    CA = pickle.load(open("tf_misses/cands.pkl", "rb")); R = pickle.load(open("eff_rank.pkl", "rb")); phys = {i: c for i, _, c in R["res"]}
    rows = [i for i in R["rows"] if D["body"][i] and len(CA[i])]
    idx = np.array([i for i in rows for _ in CA[i]]); cand = [c for i in rows for c in CA[i]]
    mv = np.array([c[0] for c in cand]); eb = np.array([np.where(c[0][:, None], c[1], D["ea"][i]) for i, c in zip(idx, cand)])
    cb = np.array([np.where(c[0], c[2], D["ca"][i]) for i, c in zip(idx, cand)])
    pose = predict(A[idx], D["ea"][idx], D["ca"][idx], eb, cb, mv)                      # every candidate
    real = predict(A[rows], D["ea"][rows], D["ca"][rows], D["eb"][rows], D["cb"][rows], D["mv"][rows])   # the real move, as next_pose.py
    cut = np.cumsum([len(CA[i]) for i in rows])[:-1]; poses = dict(zip(rows, np.split(pose, cut))); real = dict(zip(rows, real))
    P(f"test v2 rows with a trusted pose and a candidate list: {len(rows)} (of {len(R['rows'])}), candidates {len(cand)} ({len(cand) / len(rows):.1f} per row)")

    body = GROUPS["body"]
    def err(p, i):
        both = (A[i, :, 2] > SEEN) & (B[i, :, 2] > SEEN)
        return np.nanmean(np.where(both, np.linalg.norm(p - B[i, :, :2], axis=1), np.nan)[body])
    hit = {i: int(n) for i in rows if (n := T.rank(D, i, CA[i])) < np.inf}
    P(f"\n1. pose error (arm, body joints, row means) on the {len(hit)} rows whose list holds the real move (strict):")
    P(f"   MLP on the candidate {np.nanmean([err(poses[i][n], i) for i, n in hit.items()]):.3f}, MLP on the real move {np.nanmean([err(real[i], i) for i in hit]):.3f}, "
      f"copy A {np.nanmean([err(A[i, :, :2], i) for i in hit]):.3f}")
    P(f"   all {len(rows)} rows, MLP on the real move {np.nanmean([err(real[i], i) for i in rows]):.3f} (next_pose.py: 0.211 pooled over joints)")

    land = lambda m, c: [l for l in np.where(m)[0] if c[l] < 2]
    g_c = [np.linalg.norm(p[END[l]] - c[1][l]) for p, c in zip(pose, cand) for l in land(c[0], c[2])]
    g_r = [np.linalg.norm(real[i][END[l]] - D["eb"][i][l]) for i in rows for l in land(D["mv"][i], D["cb"][i])]
    g_b = [np.linalg.norm(B[i, END[l], :2] - D["eb"][i][l]) for i in rows for l in land(D["mv"][i], D["cb"][i]) if B[i, END[l], 2] > SEEN]
    P(f"\n2. limb end of the pose vs where the limb is sent (arm, moved limbs that land): candidates mean {np.mean(g_c):.3f} / p90 {np.percentile(g_c, 90):.3f}; "
      f"MLP on the real move {np.mean(g_r):.3f} / {np.percentile(g_r, 90):.3f}; the real pose itself {np.mean(g_b):.3f} / {np.percentile(g_b, 90):.3f}")

    is_real = {i: [T.rank_split(D, i, [c]) == 0 for c in CA[i]] for i in rows}       # split scoring: counts as the real move
    order = {i: [g["rep"] for g in E.entries(CA[i], phys[i])] for i in rows}          # efficiency order, vetoed ones dropped
    st = lambda v: f"median {np.nanmedian(v):.2f}, over 1.3: {np.nanmean(np.array(v) > 1.3):.2f}, over 1.6: {np.nanmean(np.array(v) > 1.6):.2f} ({len(v)})"
    sc = np.array([stretch(p, A[i]) for p, i in zip(pose, idx)]); rl = np.array([r for i in rows for r in is_real[i]])
    first = [stretch(poses[i][order[i][0]], A[i]) for i in rows if order[i]]
    P("\n3. longest arm / leg segment of the arrival pose over the same segment in A (2D; over 1 = looks longer than in A)")
    P(f"   real stance B            {st([stretch(B[i, :, :2], np.c_[A[i, :, :2], np.minimum(A[i, :, 2], B[i, :, 2])]) for i in rows])}")
    P(f"   MLP on the real move     {st([stretch(real[i], A[i]) for i in rows])}")
    P(f"   candidates = real move   {st(sc[rl])}")
    P(f"   other candidates         {st(sc[~rl])}")
    P(f"   first pick, efficiency   {st(first)}")

    hip = lambda p: p[[11, 12]].mean(0); hs = lambda p, i: np.linalg.norm(hip(p) - hip(A[i, :, :2]))
    seen = [i for i in rows if (A[i, [11, 12], 2] > SEEN).all()]; sb = [i for i in seen if (B[i, [11, 12], 2] > SEEN).all()]
    P(f"\n4. how far the hips go (arm, median): real {np.median([hs(B[i, :, :2], i) for i in sb]):.2f}, MLP on the real move {np.median([hs(real[i], i) for i in sb]):.2f}, "
      f"candidates {np.median([hs(p, i) for p, i in zip(pose, idx) if i in set(seen)]):.2f}, first pick by efficiency {np.median([hs(poses[i][order[i][0]], i) for i in seen if order[i]]):.2f}")
    pickle.dump(dict(rows=rows, pose=poses, real=real, order=order, is_real=is_real, hit=hit, arm_px={i: arm[i] for i in rows}, com_px={i: com[i] for i in rows}),
                open("cand_pose.pkl", "wb"))
    pathlib.Path("cand_pose.txt").write_text("\n".join(out) + "\n", encoding="utf-8")
