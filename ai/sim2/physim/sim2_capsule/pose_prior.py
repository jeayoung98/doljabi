"""Pose prior from real climbing: MediaPipe 3D skeletons retargeted onto the body model, kept as a kernel density.

python pose_prior.py <climb-exp data dir> [--per-video 60]   -> pose_prior.npz

Retarget: per frame, least squares over root pose, a scale and the hinge angles (inside the joint ranges) so the
model's shoulders, elbows, wrists, hand centres, hips, knees, ankles, toes and head match the landmarks. Only
frames where all twelve limb landmarks are clearly visible (>= VIS) are used.
Prior: joint angles of the joints the landmarks can see (wrist and ankle tilt are not observable and left out),
whitened per joint; -log of a Gaussian kernel density over all retargeted poses. IK adds sqrt of it as a residual,
which grows like the distance to the nearest real pose once the pose leaves the data.
"""
import argparse
import glob
from multiprocessing import Pool
from pathlib import Path

import mujoco
import numpy as np
import pandas as pd
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from body import build_xml

HERE = Path(__file__).parent
VIS = 0.5
KEY = [11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28]
# model point -> MediaPipe landmark ids (averaged). body:<name> = joint centre, site:<name>, head = head sphere.
PAIRS = [("body:L_uarm", [11]), ("body:R_uarm", [12]), ("body:L_farm", [13]), ("body:R_farm", [14]),
         ("body:L_hand", [15]), ("body:R_hand", [16]), ("site:LH", [17, 19]), ("site:RH", [18, 20]),
         ("body:L_thigh", [23]), ("body:R_thigh", [24]), ("body:L_shank", [25]), ("body:R_shank", [26]),
         ("body:L_foot", [27]), ("body:R_foot", [28]), ("site:LF", [31]), ("site:RF", [32]), ("head", [7, 8])]
UNSEEN = ("wrist", "ankle_inv")   # not observable from these landmarks -> not in the prior
A = np.array([[1, 0, 0], [0, 0, 1], [0, -1, 0.0]])  # MediaPipe world (x right, y down, z away) -> model (z up)
BANDWIDTH = 0.5                    # kernel width in per-joint standard deviations
MAX_POINTS = 2000                  # kernel centres kept (random subset): the IK calls the density thousands of times


class Retargeter:
    def __init__(self, height=1.70):
        self.m = mujoco.MjModel.from_xml_string(build_xml(height))
        self.d = mujoco.MjData(self.m)
        hinge = [j for j in range(self.m.njnt) if self.m.jnt_type[j] == mujoco.mjtJoint.mjJNT_HINGE]
        self.names = [self.m.joint(j).name for j in hinge]
        self.hq = np.array([self.m.jnt_qposadr[j] for j in hinge])
        self.lo = np.r_[[-np.inf] * 6, self.m.jnt_range[hinge, 0], np.log(0.7)]
        self.hi = np.r_[[np.inf] * 6, self.m.jnt_range[hinge, 1], np.log(1.4)]
        self.head = [g for g in range(self.m.ngeom) if self.m.geom_type[g] == mujoco.mjtGeom.mjGEOM_SPHERE
                     and self.m.body(self.m.geom_bodyid[g]).name == "torso"][0]

    def points(self, x):
        d = self.d
        d.qpos[:3] = x[:3]
        d.qpos[3:7] = np.roll(Rotation.from_rotvec(x[3:6]).as_quat(), 1)
        d.qpos[self.hq] = x[6:-1]
        mujoco.mj_kinematics(self.m, d)
        out = []
        for name, _ in PAIRS:
            kind, _, n = name.partition(":")
            out.append(d.xpos[self.m.body(n).id] if kind == "body" else d.site(n).xpos if kind == "site"
                       else d.geom_xpos[self.head])
        return np.array(out)

    def fit(self, lm, w, x0):
        """lm (K, 3) MediaPipe world points for PAIRS, w (K,) weights. Returns x and RMS error (m)."""
        target = lm @ A.T

        def res(x):
            s = np.exp(x[-1])
            return np.concatenate([(w[:, None] * (self.points(x) - s * target)).ravel(), 0.01 * x[6:-1]])

        x0 = np.clip(x0, self.lo + 1e-6, self.hi - 1e-6)
        sol = least_squares(res, x0, bounds=(self.lo, self.hi), max_nfev=200)
        err = np.sqrt(np.mean(np.sum((self.points(sol.x) - np.exp(sol.x[-1]) * target) ** 2, 1)[w > 0]))
        return sol.x, err


def frames_of(path, per_video):
    """Up to per_video evenly spread frames with every limb landmark visible: (frames, PAIRS points, weights)."""
    d = pd.read_parquet(path, columns=["frame_idx", "landmark_id", "visibility", "wx", "wy", "wz"])
    vis = d.pivot_table(index="frame_idx", columns="landmark_id", values="visibility")
    if not set(KEY) <= set(vis.columns):              # empty / partial skeleton file
        return []
    ok = vis.index[(vis[KEY] >= VIS).all(axis=1)]
    if len(ok) < 10:
        return []
    pick = ok[np.linspace(0, len(ok) - 1, min(per_video, len(ok))).astype(int)]
    out = []
    for f in pick:
        g = d[d.frame_idx == f].set_index("landmark_id")
        P = np.array([g.loc[ids, ["wx", "wy", "wz"]].to_numpy().mean(0) for _, ids in PAIRS])
        w = np.array([float(g.loc[ids, "visibility"].min() >= VIS) for _, ids in PAIRS])
        out.append((P, w))
    return out


def work(args):
    path, per_video = args
    rt = Retargeter()
    x = np.zeros(6 + len(rt.names) + 1)
    x[3:6] = [0, 0, np.pi]                            # back to the camera: face away from it
    rows = []
    for P, w in frames_of(path, per_video):
        x, err = rt.fit(P, w, x)
        rows.append((x[6:-1].copy(), err))
    return path, rows, rt.names


class PosePrior:
    """Kernel density over real climbing poses, on the joints the data can see."""

    def __init__(self, path=HERE / "pose_prior.npz", names=None):
        z = np.load(path, allow_pickle=True)
        all_names = list(z["names"])
        self.joints = [n for n in all_names if not any(u in n for u in UNSEEN)]
        q = z["q"][:, [all_names.index(n) for n in self.joints]]
        self.mu, self.sd = q.mean(0), q.std(0) + 1e-3
        self.data = (q - self.mu) / self.sd
        if len(self.data) > MAX_POINTS:
            self.data = self.data[np.random.default_rng(0).choice(len(self.data), MAX_POINTS, replace=False)]
        self.cols = None if names is None else [names.index(n) for n in self.joints]
        self.sq = np.sum(self.data ** 2, 1)           # |centre|^2, so a distance is one matrix-vector product

    def nll(self, hinges):
        """-log density (up to a constant, >= 0) of a hinge vector given in the caller's `names` order."""
        z = (hinges[self.cols] - self.mu) / self.sd
        d2 = np.maximum(self.sq - 2 * (self.data @ z) + z @ z, 0.0) / (2 * BANDWIDTH ** 2)
        m = d2.min()
        return m - np.log(np.mean(np.exp(-(d2 - m))))  # stable log-mean-exp; ~ nearest distance far away


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("data", type=Path, help="climb-exp data dir (processed/*, twu_bundles/*)")
    ap.add_argument("--per-video", type=int, default=60)
    ap.add_argument("--workers", type=int, default=16)
    a = ap.parse_args()
    paths = sorted(glob.glob(str(a.data / "processed" / "*" / "skeleton.parquet")) +
                   glob.glob(str(a.data / "twu_bundles" / "*" / "skeleton.parquet")))
    with Pool(a.workers) as pool:
        results = pool.map(work, [(p, a.per_video) for p in paths])
    names = results[0][2]
    q = np.array([r[0] for _, rows, _ in results for r in rows])
    err = np.array([r[1] for _, rows, _ in results for r in rows])
    vid = np.array([i for i, (_, rows, _) in enumerate(results) for _ in rows])
    keep = err < np.percentile(err, 90)               # drop the worst-fitting 10% (bad 3D landmarks)
    np.savez(HERE / "pose_prior.npz", q=q[keep], names=np.array(names), err=err[keep], video=vid[keep])
    print(f"{len(q)} poses from {len(set(vid))} videos, fit RMS median {np.median(err) * 100:.1f} cm, "
          f"kept {keep.sum()} (RMS < {np.percentile(err, 90) * 100:.1f} cm)")
