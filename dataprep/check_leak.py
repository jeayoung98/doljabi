"""Do newly labeled videos (no problem-hold clicks yet) climb a test v2 problem? Those must be dropped from training.

New video: its clean wall image (holdclick_prep, or one viz frame when the camera moved) and its touched holds
(hint points = label clicks with contact H). Test video: clean wall image + clicked route holds.
Same wall = ORB + RANSAC homography with >= MIN_INLIERS inliers (group_problems.match). Same problem = at least SAME_FRAC
of the new video's touched holds land on the test video's route holds after mapping (touched holds are a subset of the
route, so only this direction is checked).

Usage (folder that holds run/ and the holdclick dirs, cv2 venv, R = <repo>): python $R/dataprep/check_leak.py <new dir> <video list>
  -> run/leak_<new dir>.txt; videos to drop are appended to run/test_v2_excluded.txt only with --apply
"""
import sys, json, pathlib, numpy as np, cv2
from group_problems import DIRS, MIN_INLIERS, HOLD_D, SAME_FRAC, features, match, hold_overlap

NEW, LIST = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2])
R = json.loads(pathlib.Path("run/holds_route.json").read_text(encoding="utf-8"))
P = json.loads(pathlib.Path("run/problems.json").read_text(encoding="utf-8"))["videos"]
EXC = pathlib.Path("run/test_v2_excluded.txt"); excluded = EXC.read_text().split()
meta = json.loads((NEW / "videos.json").read_text(encoding="utf-8"))
orb, bf = cv2.ORB_create(3000), cv2.BFMatcher(cv2.NORM_HAMMING)


def test_img(v):
    for d in DIRS:
        f = pathlib.Path(d) / f"{v}.jpg"
        if f.exists(): return f


def new_img(v):
    if (NEW / f"{v}.jpg").exists(): return NEW / f"{v}.jpg"
    fr = sorted(pathlib.Path("run/out/viz").glob(f"{v}_*.jpg"))            # camera moved: one frame, climber included
    return fr[len(fr) // 2] if fr else None


tests = {v: features(test_img(v), orb) for v in excluded if test_img(v) and v in R}
out, drop = [], []
for v in LIST.read_text().split():
    img = new_img(v); hints = meta.get(v, {}).get("hints")
    if img is None: out.append(f"{v} no image"); continue
    if hints is None:                                                     # camera moved: no hints in videos.json
        out.append(f"{v} camera moved, wall match only"); hints = []
    F = features(img, orb); best = (0, 0, None)
    for t, Ft in tests.items():
        n, H = match(F, Ft, bf)
        if n < MIN_INLIERS: continue
        ov = hold_overlap(hints, [h[:2] for h in R[t]["holds"]], H) if hints else float("nan")
        out.append(f"{v} same wall as test {t} ({P[t]['problem']}): inliers {n}, touched holds on its route {ov:.2f}")
        if not hints or ov >= SAME_FRAC: drop.append(v)
        best = max(best, (n, ov, t), key=lambda x: x[0])
    if best[2] is None: out.append(f"{v} no test wall match")
drop = sorted(set(drop))
out += ["", f"{len(drop)} new videos to drop from training: {' '.join(drop)}"]
pathlib.Path(f"run/leak_{NEW.name}.txt").write_text("\n".join(out) + "\n", encoding="utf-8"); print("\n".join(out))
if "--apply" in sys.argv and drop:
    EXC.write_text("\n".join(sorted(set(excluded) | set(drop))) + "\n")
