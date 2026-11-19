"""Next-stance candidates for new videos of the 3D-modelled wall (A1102 red / blue), in the hand-off format of the
physics simulation (11/15, S15P31A203-470). Nothing is trained: the nets of final_eval.py (holds = all) are read.

Stages (run from a folder of its own, here Desktop/label-pose-20261106/run/new1115; R = <repo>, AL = the aligned
folder of the wall: holds_3d.json, ortho_p0/1.jpg + .npz):
  0. skeletons and table, as for any labeled video (SHEET_EXTRA = csv export address of the new sheet's tab 전체):
       python $R/dataprep/label_pose_local.py out videos <video_id ...>
       PYTHONPATH=$R/dataprep python $R/dataprep/build_table.py                 -> moves.npz, moves.csv
  0b. jiwon (cv2):        python new_cands.py jiwon <AL> <sim_inputs/1102-01-P4.sim.json>      -> holds_jiwon.json
       The simulation reads Jiwon's wall (1102-01 "wall 4" v3, 114 holds, hold_id H###; sim json of the capsule-sim
       branch: ai/sim2/physim/shared/inputs/). Its holds are moved into the holds_3d frame by a similarity fitted on the
       holds both have (red: source_id = holds_3d number; PAIRS below), then onto the panel ortho planes.
  1. reg   (needs cv2):   python new_cands.py reg <AL> [holds_jiwon.json]
       SIFT homography panel ortho -> the first labeled frame of each video; every holds_3d hold (centre, outline) in
       video pixels -> holds_px.json, frames/<video>.jpg, reg_<video>.jpg (to check by eye). The same is done on the
       last labeled frame and the shift printed: the camera must not move.
  2. cands (needs torch): PYTHONPATH=$R/src:$R/experiments/1113_final-train python new_cands.py cands <dir of net_all_s*.pt>
       holds of a row = the target holds of its problem in sim_inputs/1102-01-P2 (red) / P4 (blue) .sim.json, plus the
       holds the labels touch. List = lookahead.build "contact,mass,7,g7" (the fixed one of 11/14), net seed 0.
       -> handoff/candidates.json  (one request a labeled move: current stance, 10 candidates, the move really made)
       Prints recall against the next move / next 3 moves of these rows as a check that the pipeline is wired right.
  3. draw  (needs cv2):   python new_cands.py draw      -> handoff/<row_id>.jpg
  4. page:                python new_cands.py page      -> handoff/index.html (pictures embedded)
  6. heights:             HEIGHT=150 (and 190) on cands -> handoff_h150/, then python new_cands.py skel (stick figures, handoff_height/) and compare -> handoff_height.html
  7. paths:               PATHM=1 [HEIGHT=150|190] on cands -> handoff_path[_h150]/, then PATHM=1 on skel and compare -> handoff_path.html
  5. pack:                python new_cands.py pack      -> sim_send/ + sim_send.zip (one request file a row, for the simulation)
LAST=1 on reg, cands and draw: only the last labeled move of each attempt (the stance just before the move that ends
the attempt: end_type top = topped, cut = the video ends there, fall = fell). The holds are registered on that very
frame (key = attempt_id), so a moving camera is fine. Files: holds_px_last.json, handoff_last/.
AFTER=1 on cands, draw and page (after reg with LAST=1): for the attempts whose video is cut, the stance the last labeled
move ARRIVES in (what next, where the video stops; no real move to compare), plus the middle row of each video of
handoff/candidates.json. Files: handoff_after/.
"""
import os, sys, csv, json, pathlib, numpy as np

L = ["lh", "rh", "lf", "rf"]
PROBLEM = {"빨강": "1102-01-P2", "파랑": "1102-01-P4"}                          # colour in the file name -> Jiwon's problem id
PAIRS = {7: "H1003", 16: "N02", 30: "R21-5", 9: "H124", 5: "H062"}              # holds_3d number -> hold_id, small holds of the right panel that the
                                                                                # red-only fit already put within 6 cm (the red holds are all on the left)
BODY = {"height_m": 1.72, "wingspan_m": 1.73, "mass_kg": 61.0}                  # the body the simulation was given so far (01_입출력형식.md)
VARIANT = ("contact", "mass", "7", "g7")
AFTER = os.environ.get("AFTER") == "1"; LAST = AFTER or os.environ.get("LAST") == "1"
HPX, OUTD = ("holds_px_last.json", "handoff_after" if AFTER else "handoff_last") if LAST else ("holds_px.json", "handoff")
PATHM = os.environ.get("PATHM") == "1"            # cands, skel, compare: a path from the first stance of each SHOW video, the first passing candidate each step. Files: handoff_path*/
POOL = os.environ.get("POOL", "../moves.npz")     # route: the real skeletons drawn on the path pictures (training rows, test rows left out)
PATHD = os.environ.get("PATHD", "handoff_path")   # path only: the output folder (routes of 11/17: PATHD=route)
if PATHM: OUTD = PATHD
STEPS = int(os.environ.get("STEPS", 20))
PATH_RULES = os.environ.get("PATH_RULES") == "1"   # path only, OFF by default: no return to a hold a limb left, no foot below the lowest foot, never both feet off.
# They were added one by one while looking at ONE video (1102 blue) and real climbs break all three, so they are a demo switch, not a result.
PATH_CALLS = int(os.environ.get("PATH_CALLS", 150))   # path only: at most this many stances get a candidate list (search budget)
FOOT_DOWN = float(os.environ.get("FOOT_DOWN", 0.02))   # path only: a foot may land this far (x image height) below the lowest foot contact. Real moves of the 9 videos: 1 of 40 foot moves goes below, by 0.006
HEIGHT = float(os.environ.get("HEIGHT", 0))     # cm: the same stances as seen by a man of this height (arm length x HEIGHT/172; the person in the video is taken as 172 cm). Files: <OUTD>_h<HEIGHT>/
if HEIGHT:                                      # average man of that height: wingspan = height, BMI 24.5 (Size Korea adult men 172.5 cm 72.9 kg, from memory, not looked up)
    OUTD += f"_h{HEIGHT:.0f}"; BODY = {"height_m": HEIGHT / 100, "wingspan_m": HEIGHT / 100, "mass_kg": round(24.5 * (HEIGHT / 100) ** 2)}
SHOW = os.environ.get("SHOW", "v05c10d71d82 v5652c811049").split()   # compare: the videos whose rows get a card (1102 파랑, 1031 빨강)
BASE = PATHD if PATHM else "handoff"; IMGD = PATHD + "_img" if PATHM else "handoff_height"
HS = tuple(os.environ.get("HS", "150 172 190").split())   # skel, compare: the heights shown (172 must be one of them)
PROB_FIRST = float(os.environ.get("PROB_FIRST", 0.15))   # calibration knob: a labeled contact this near (arm lengths) a problem hold is on that hold, even when the outline of a hold of no problem is nearer (registration is a few cm off). 0 = off
ONLY_PROBLEM = os.environ.get("ONLY_PROBLEM", "1") == "1"   # candidates land on problem holds, wall or air only (11/16). 0 = the holds the labels touch are candidates too (R21, H133)
MOVING = os.environ.get("MOVING", "").split()   # videos whose camera moves (reg prints it): no request is written for them
colour = lambda name: __import__("unicodedata").normalize("NFC", name).split("_")[1]   # the sheet's file names are NFD


def sheet():
    return {r["row_id"]: r for r in csv.DictReader(open("moves_sheet.csv", encoding="utf-8"))}


def jiwon(AL, sim_json):
    import cv2
    AL = pathlib.Path(AL); A = {h["id"]: h for h in json.load(open(AL / "holds_3d.json", encoding="utf-8"))["holds"]}
    J = json.load(open(sim_json, encoding="utf-8"))["holds"]; by = {h["hold_id"]: h for h in J}
    pairs = [(int(h["source_id"]), h) for h in J if str(h["source_id"]).isdigit() and int(h["source_id"]) in A] + [(a, by[b]) for a, b in PAIRS.items()]
    X = np.array([h["center_m"] for _, h in pairs]); Y = np.array([A[i]["centroid"] for i, _ in pairs])       # sim frame -> holds_3d frame (Umeyama)
    mx, my = X.mean(0), Y.mean(0); U, S, Vt = np.linalg.svd((Y - my).T @ (X - mx)); D = np.diag([1, 1, np.sign(np.linalg.det(U @ Vt))])
    R = U @ D @ Vt; sc = (S * np.diag(D)).sum() / ((X - mx) ** 2).sum(); f = lambda p: sc * (np.asarray(p) - mx) @ R.T + my
    print(len(pairs), "pairs, scale", round(float(sc), 4), "residual cm:", {i: round(float(np.linalg.norm(f(h["center_m"]) - A[i]["centroid"]) * 100), 1) for i, h in pairs})
    M = {p: json.loads(str(np.load(AL / f"ortho_p{p}.npz")["meta"])) for p in (0, 1)}; out = []
    for h in J:
        P = f(np.array([v for hu in h["hulls"] for v in hu["verts_m"]])); w = f(h["wall_point_m"]); c = f(h["center_m"])
        fit = {}                                                                                              # panels whose ortho photo shows the hold, by distance to the panel plane
        for p, m in M.items():
            o = np.array(m["origin"]); cu, cv_ = (c - o) @ np.array(m["x"]), (c - o) @ np.array(m["y"]); dist = abs((w - o) @ np.array(m["n"]))
            if dist <= 0.3 and 0 <= (cu - m["x0"]) / m["px"] < m["W"] and 0 <= (m["y1"] - cv_) / m["px"] < m["H"]: fit[p] = dist
        if not fit: continue
        p = min(fit, key=fit.get); m = M[p]; o = np.array(m["origin"])
        uv = lambda q: np.c_[(q - o) @ np.array(m["x"]), (q - o) @ np.array(m["y"])]; cu, cv_ = uv(c[None])[0]
        q = cv2.convexHull(np.float32(uv(P)))[:, 0]                                                           # outline = convex hull of the hold's points on the panel
        out.append(dict(id=h["hold_id"], panel=p, wall_xy_m=[float(cu), float(cv_)], outline_panel_m=q.tolist(), step=1, colour=h["color"]))
    json.dump({"holds": out}, open("holds_jiwon.json", "w"), ensure_ascii=False); print(len(out), "of", len(J), "holds on panels 0 / 1")


def reg(AL, holds_file=None):
    import cv2
    AL = pathlib.Path(AL); holds = json.load(open(holds_file or AL / "holds_3d.json", encoding="utf-8"))["holds"]
    imread = lambda f: cv2.imdecode(np.fromfile(str(f), np.uint8), cv2.IMREAD_GRAYSCALE)      # Korean path
    sift = cv2.SIFT_create(20000, contrastThreshold=0.02)

    def feats(g, s=1.0):
        if s != 1: g = cv2.resize(g, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
        k, d = sift.detectAndCompute(g, None)
        return np.float32([p.pt for p in k]) / s, d

    def homog(A, B, ratio, keep=None):
        """Homography A -> B from SIFT matches (points of A may be limited by keep) and its inlier count."""
        (ka, da), (kb, db) = A, B
        if keep is not None: ka, da = ka[keep], da[keep]
        if len(ka) < 30: return None, 0
        g = [x for x, y in cv2.BFMatcher().knnMatch(da, db, k=2) if x.distance < ratio * y.distance]
        if len(g) < 30: return None, 0
        H, inl = cv2.findHomography(ka[[x.queryIdx for x in g]], kb[[x.trainIdx for x in g]], cv2.USAC_MAGSAC, 5.0, maxIters=20000)
        return (H, int(inl.sum())) if H is not None else (None, 0)

    orth = {p: (feats(imread(AL / f"ortho_p{p}.jpg")), json.loads(str(np.load(AL / f"ortho_p{p}.npz")["meta"]))) for p in (0, 1)}
    opx = lambda m, uv: np.float32([[((u - m["x0"]) / m["px"], (m["y1"] - v) / m["px"]) for u, v in uv]])
    M = list(csv.DictReader(open("moves.csv", encoding="utf-8"))); pathlib.Path("frames").mkdir(exist_ok=True)
    unit = {}                                                             # key -> (video, frame the holds are registered on)
    for r in M:
        k = r["attempt_id"] if LAST else r["video_id"]; f = int(r["from_frame"])
        if k not in unit or (f > unit[k][1] if LAST else f < unit[k][1]): unit[k] = (r["video_id"], f)
    vids = sorted(unit); img, F, Hd, last = {}, {}, {}, {}
    for v in vids:                                                        # direct: ortho -> frame, the better of two frame scales
        fr = sorted(int(r["from_frame"]) for r in M if r["video_id"] == unit[v][0]); cap = cv2.VideoCapture(f"videos/{unit[v][0]}.mp4")
        for f, d in ((unit[v][1], img), (fr[-1], last)):
            cap.set(cv2.CAP_PROP_POS_FRAMES, f); ok, d[v] = cap.read(); assert ok
        g = cv2.cvtColor(img[v], cv2.COLOR_BGR2GRAY); F[v] = feats(g); half = feats(g, 0.5); cv2.imwrite(f"frames/{v}.jpg", img[v])
        for p in (0, 1): Hd[v, p] = max(homog(orth[p][0], F[v], 0.75), homog(orth[p][0], half, 0.8), key=lambda x: x[1])
    out = {}
    for p in (0, 1):                                                      # chained: ortho -> a registered video -> this video, when that has more inliers
        m = orth[p][1]; ref = max(vids, key=lambda v: Hd[v, p][1]); done = {ref: (*Hd[ref, p], "direct")}
        def inside(u):                                                    # key points of video u on this panel
            hull = cv2.convexHull(np.concatenate([cv2.perspectiveTransform(opx(m, h["outline_panel_m"][::h.get("step", 4)]), done[u][0])[0] for h in holds if h["panel"] == p]))
            return np.array([cv2.pointPolygonTest(hull, (float(x), float(y)), False) >= 0 for x, y in F[u][0]])
        for v in [v for v in vids if v != ref] * 2:                       # second round: through any video registered by then
            best = done.get(v, (*Hd[v, p], "direct"))
            for u in [u for u in done if u != v and done[u][1] >= 30 and not done[u][2].endswith(v)]:
                Hc, nc = homog(F[u], F[v], 0.75, inside(u))
                if Hc is not None and nc > best[1]: best = (Hc @ done[u][0], nc, f"through {u}")
            if best[0] is not None and best[1] >= 30: done[v] = best
        for v in vids:
            H, n, how = done.get(v, (*Hd[v, p], "direct")); print(v, "panel", p, how, n, "inliers", flush=True)
            if v not in done: continue
            o = out.setdefault(v, dict(holds={}, H={}, hw=img[v].shape[:2])); o["H"][str(p)] = (H.tolist(), n)
            for h in holds:
                if h["panel"] == p:
                    o["holds"][str(h["id"])] = dict(c=cv2.perspectiveTransform(opx(m, [h["wall_xy_m"]]), H)[0, 0].tolist(),
                                                    poly=cv2.perspectiveTransform(opx(m, h["outline_panel_m"][::h.get("step", 4)]), H)[0].tolist(), panel=p, colour=h["colour"])
    for v in vids:                                                        # camera still? the same registration on the last labeled frame
        im = img[v].copy(); Fl = feats(cv2.cvtColor(last[v], cv2.COLOR_BGR2GRAY)); Hm, n = homog(F[v], Fl, 0.75)
        c = np.float32([[h["c"] for h in out.get(v, {"holds": {}})["holds"].values()]])
        if Hm is not None and c.size: print(v, "first -> last labeled frame: holds move", round(float(np.median(np.linalg.norm(cv2.perspectiveTransform(c, Hm) - c, axis=2))), 1), "px (median),", n, "inliers")
        for k, h in out.get(v, {"holds": {}})["holds"].items():
            cv2.polylines(im, [np.int32(h["poly"])], True, (0, 0, 255) if h["panel"] == 0 else (255, 0, 0), 2)
            cv2.putText(im, k, tuple(int(x) for x in h["c"]), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        cv2.imwrite(f"reg_{v}.jpg", im)
    json.dump(out, open(HPX, "w"))


def cands(nets_dir, sim_dir="sim_inputs"):
    import torch, knn, tf_curve as T, lookahead as LA, coarse_check as CC
    AL = json.load(open("aligned.json", encoding="utf-8"))                       # ortho metas, written below by main for reg
    HP = json.load(open(HPX)); S = sheet()
    os.environ["HOLDS_ALL"] = "1"; D = knn.load()
    d = np.load("moves.npz"); ok = knn.ok_rows(d); M = [r for r, o in zip(csv.DictReader(open("moves.csv", encoding="utf-8")), ok) if o]
    arm, com = d["arm_px"][ok], d["com_a_px"][ok]; n = len(M)
    px = lambda i, xy: np.asarray(xy) * arm[i] + com[i]; row = lambda i, p: (np.asarray(p) - com[i]) / arm[i]
    cb_ = d["com_b"][ok]
    if HEIGHT:                                                                    # everything the net sees is in arm lengths: a longer arm = a smaller wall
        hs = HEIGHT / 172; arm = arm * hs; cb_ = cb_ / hs; D["ea"], D["eb"] = D["ea"] / hs, D["eb"] / hs
        D["back"] = [{l: np.asarray(p) / hs for l, p in b.items()} for b in D["back"]]
    K = np.array([m["attempt_id"] if LAST else m["video_id"] for m in M])       # key of the registration of each row
    q = np.where(D["mv"].any(1) & ~np.isin(D["vid"], MOVING) & np.isin(K, list(HP)))[0]
    if LAST: q = np.array([max((i for i in q if K[i] == k), key=lambda i: int(M[i]["from_frame"])) for k in sorted(set(K[q]))])
    if AFTER:                                                                     # the row becomes the stance its move arrives in (origin = COM of that stance)
        q = np.array([i for i in q if S[M[i]["row_id"]]["end_type"] == "cut"])
        for i in q:
            mvi = D["mv"][i]; e = np.where(mvi[:, None], D["eb"][i], D["ea"][i])
            D["back"][i] = {int(l): D["ea"][i][l] - cb_[i] for l in np.where(mvi)[0]}                 # the spot each moved limb just left
            D["ea"][i], D["ca"][i], com[i] = e - cb_[i], np.where(mvi, D["cb"][i], D["ca"][i]), com[i] + cb_[i] * arm[i]
    ids, prob = {}, {}                                                            # key -> hold ids of its problem + touched
    for v in sorted(set(K[q])):
        prob[v] = PROBLEM[colour(S[next(m["row_id"] for m, k in zip(M, K) if k == v)]["file_name"])]
        tg = json.load(open(pathlib.Path(sim_dir) / f"{prob[v]}.sim.json", encoding="utf-8"))["problem"]["target_hold_ids"]
        ids[v] = [k for k in tg if k in HP[v]["holds"]]
        if len(ids[v]) < len(tg): print(v, "problem holds not in the frame:", sorted(set(tg) - set(ids[v])))

    def hold_at(v, p, only=None):
        """holds_3d id of the hold at pixel p: inside / nearest outline, else None when further than 0.15 arm... the caller decides."""
        H = HP[v]["holds"]; area = lambda k: abs(float(np.cross(np.array(H[k]["poly"]), np.roll(H[k]["poly"], -1, 0)).sum())) / 2
        ks = sorted(only or list(H), key=area)                                    # a hold on a volume lies inside the volume's outline too: the smaller one wins
        dist = [knn.poly_dist(np.asarray(p, float), np.array(H[k]["poly"])) for k in ks]; j = int(np.argmin(dist))
        return ks[j], float(dist[j])

    PRB = {v: list(ks) for v, ks in ids.items()}                                 # the problem holds proper, before the touched ones are added
    def snap(v, p, a, only=None):
        """hold_at, but a problem hold within PROB_FIRST arm of the click wins over a nearer hold of no problem (11/16: a click on blue
        H1003 / H098 fell inside the outline of mint H1004 / black H099 next to it). -> hold, distance, the hold it replaced or None."""
        k, dist = hold_at(v, p, only)
        if k not in PRB[v] and PRB[v]:
            k2, d2 = hold_at(v, p, PRB[v])
            if d2 <= PROB_FIRST * a: return k2, d2, k
        return k, dist, None

    touched = {v: set() for v in ids}; far = []; OFF = {v: [] for v in ids}
    for i in (q if LAST else np.where(np.isin(K, list(ids)))[0]):
        v = K[i]
        for e, c in ((D["ea"][i], D["ca"][i]),) + (() if AFTER else ((D["eb"][i], D["cb"][i]),)):
            for l in np.where(c == 0)[0]:
                k, dist, was = snap(v, px(i, e[l]), arm[i])
                if was or k not in PRB[v]: print("  off the problem list:", M[i]["row_id"], L[l], was or k, "->" if was else "kept, nearest problem hold", hold_at(v, px(i, e[l]), PRB[v])[0] if PRB[v] else None,
                                                 round(hold_at(v, px(i, e[l]), PRB[v])[1] / arm[i], 2) if PRB[v] else None, "arm")
                if dist > knn.SNAP * arm[i]: far.append((M[i]["row_id"], L[l], round(dist / arm[i], 2)))
                else: touched[v].add(k)
    for v in ids:
        extra = sorted(touched[v] - set(ids[v]))
        print(v, "problem holds", len(ids[v]), "| touched by the labels but not in the problem list:", extra, flush=True)
        if ONLY_PROBLEM: OFF[v] = extra          # no candidate goes there; a limb that stands on one is written as a wall contact
        else: ids[v] += extra
    print("hold contacts with no holds_3d hold within", knn.SNAP, "arm:", far)
    for i in np.where(np.isin(K, list(ids)))[0]:
        H = HP[K[i]]["holds"]; ks = ids[K[i]]
        D["holds"][i] = np.array([row(i, H[k]["c"]) for k in ks]); D["regions"][i] = [row(i, H[k]["poly"]) for k in ks]

    net = T.Net().to(T.dev); net.load_state_dict(torch.load(pathlib.Path(nets_dir) / "net_all_s0.pt", map_location=T.dev)); net.eval()
    def lists(q):
      b = T.tensors(D, q)
      with torch.no_grad(): mvl, off, ctl, conf = net(b)                         # as lookahead.raw
      return lists2(q, mvl, off, ctl, conf)

    def lists2(q, mvl, off, ctl, conf):
      order = conf.argsort(1, descending=True).cpu().numpy(); pr = torch.softmax(conf, 1).cpu().numpy()
      mvp, offn, ctn, mvarg = (mvl > 0).cpu().numpy(), off.cpu().numpy(), ctl.argmax(-1).cpu().numpy(), mvl.argmax(-1).cpu().numpy(); C = {}
      for r, i in enumerate(q):
          h = []
          for k in order[r]:
              mv = mvp[r, k].copy()
              if not mv.any(): mv[mvarg[r, k]] = True
              h.append((mv, D["ea"][i] + offn[r, k], ctn[r, k], float(pr[r, k])))
          C[int(i)] = LA.build(h, D["holds"][i], D["regions"][i], D["back"][i], D["ca"][i], D["ea"][i], VARIANT, knn)
      return C
    C = lists(q)

    # check: recall against the move made next / the next 3 moves (lookahead's rule)
    att = np.array([m["attempt_id"] for m in M]); ff = np.array([int(m["from_frame"]) for m in M]); nxt = {}
    for a in np.unique(att):
        r = np.where(att == a)[0]; r = r[np.argsort(ff[r], kind="stable")]
        for k, i in enumerate(r): nxt[int(i)] = [int(j) for j in r[k:k + 3]]
    into = lambda j, i: (D["eb"][j] * arm[j] + com[j] - com[i]) / arm[i]
    def rank(i, ahead):
        fut = [(D["mv"][j], into(j, i), D["cb"][j]) for j in nxt[i][:ahead] if D["mv"][j].any()]
        return next((k for k, c in enumerate(C[i]) if any(LA.right(c, *f, D["regions"][i], knn.same_spot, knn.WALL_TOL) for f in fut)), np.inf)
    for ah in (1, 3):
        R = np.array([rank(int(i), ah) for i in q])
        print(f"check, {len(q)} rows, next {ah}: " + " ".join(f"@{k} {np.mean(R < k):.3f}" for k in (3, 5, 10)), "| by video @10:",
              {v: round(float(np.mean(R[K[q] == v] < 10)), 2) for v in sorted(ids)})

    def wall_pt(v, p):
        """Pixel -> panel coordinates (m) through the inverse homography of the panel of the nearest hold."""
        k, _ = hold_at(v, p); h = HP[v]["holds"][k]; pn = str(h["panel"]); m = AL[pn]
        x, y, w = np.linalg.inv(np.array(HP[v]["H"][pn][0])) @ [p[0], p[1], 1]; u, w_ = m["x0"] + x / w * m["px"], m["y1"] - y / w * m["px"]
        hu, hv = AL["xy"][k]
        return {"type": "wall", "panel": int(pn), "wall_xy_m": [round(float(u), 3), round(float(w_), 3)], "near": k,
                "dx_cm": round(float(u - hu) * 100), "dy_cm": round(float(w_ - hv) * 100)}

    def stance(i, e, c):
        v = K[i]; hw = HP[v]["hw"]; s = {}
        for l in range(4):
            p = px(i, e[l]); pt = [round(float(p[0] / hw[1]), 4), round(float(p[1] / hw[0]), 4)]
            if c[l] == 2: s[L[l]] = {"type": "air"}
            elif c[l] == 1: s[L[l]] = {**wall_pt(v, p), "image_pt": pt}
            else:
                k, dist, _ = snap(v, p, arm[i], ids[v] + OFF[v])
                if k in OFF[v]: s[L[l]] = {**wall_pt(v, p), "image_pt": pt, "off_list_hold": k}; continue      # ONLY_PROBLEM: the labeled limb is on a hold of no problem
                s[L[l]] = {"type": "hold", "id": k, "image_pt": pt}
                if dist > knn.SNAP * arm[i]: s[L[l]]["far_arm"] = round(dist / arm[i], 2)      # the click is not on a known hold
        return s

    hs = HEIGHT / 172 if HEIGHT else 1.0; Bf = {}
    def body(i):                                                                  # limb lengths of this row's person at this height, pixels
        b = Bf.setdefault(D["vid"][i], fig_lengths(d, D["vid"][i]))
        return {k: tuple(x * hs for x in v) if isinstance(v, tuple) else v * hs for k, v in b.items()}
    def judge(i, e2, c2, mv):
        """Coarse physics veto in this person's arm units (reach, balance), then the limb lengths of the flat figure."""
        okc, why, _ = CC.check(D["ea"][i], D["ca"][i], e2, c2, mv)
        if okc:
            x = limb_ratio({L[l]: px(i, e2[l]) for l in range(4) if c2[l] < 2}, body(i))
            if x > LIMB_X: okc, why = False, f"팔다리 길이·발 높이·다리 접힘으로 안 됨 (x{x:.2f})"
        return bool(okc), why
    if not PATHM and not HEIGHT:                                                  # the knob: the stance each real move arrives in should pass
        x = np.array([limb_ratio({L[l]: px(int(i), np.where(D["mv"][i][:, None], D["eb"][i], D["ea"][i])[l]) for l in range(4) if np.where(D["mv"][i], D["cb"][i], D["ca"][i])[l] < 2}, body(int(i))) for i in q])
        print("limb ratio of the real arrival stances,", len(x), "rows: pct 50/90/95/99/max", np.round(np.percentile(x, [50, 90, 95, 99, 100]), 3), "| pass at", LIMB_X, f"{np.mean(x <= LIMB_X):.3f}", "| at 1.05", f"{np.mean(x <= 1.05):.3f}", "| at 1.1", f"{np.mean(x <= 1.1):.3f}")
    reqs = []
    if PATHM:                                                                     # from the first labeled stance of the video, take the first passing candidate, again and again
        hk = lambda st: tuple((x["type"], x.get("id")) for x in st.values())
        for v in [v for v in SHOW if v in ids]:
            i = int(min((i for i in q if K[i] == v), key=lambda i: int(M[i]["from_frame"]))); m = M[i]; seen = set(); stop = None; left = {l: set() for l in L}   # holds each limb has let go of
            top = set(json.load(open(pathlib.Path(sim_dir) / f"{prob[v]}.sim.json", encoding="utf-8"))["problem"]["top_hold_ids"])
            # depth-first: each frame = one stance of the path. [state, its candidate list, next candidate to try, candidates tried, limbs' left holds]
            # A stance with no passing candidate is a dead end: step back one stance and take its next candidate. Stances once visited stay forbidden.
            fr = []; calls = 0
            while True:
                cur = stance(i, D["ea"][i], D["ca"][i]); seen.add(hk(cur))
                if {cur["lh"].get("id"), cur["rh"].get("id")} <= top: stop = "top"; break
                if len(fr) < STEPS - 1 and calls < PATH_CALLS: calls += 1; fr.append([(D["ea"][i].copy(), D["ca"][i].copy(), dict(D["back"][i])), lists(np.array([i]))[i], 0, [], left])
                elif fr: fr[-1][3][-1].update(coarse_ok=False, coarse_why="이 뒤로 너무 길어짐 (물러남)")
                while fr:
                    (ea, ca, bk), cl, k, cs, left = fr[-1]; D["ea"][i], D["ca"][i], D["back"][i] = ea.copy(), ca.copy(), dict(bk); cur = stance(i, ea, ca); okc = False
                    while k < len(cl) and not okc:
                        mv, tgt, ct = cl[k]; k += 1; e2, c2 = np.where(mv[:, None], tgt, ea), np.where(mv, ct, ca); st = stance(i, e2, c2)
                        okc, why = judge(i, e2, c2, mv)
                        if hk(st) in seen: okc, why = False, "이미 지난 자세"
                        elif PATH_RULES and any(st[L[l]].get("id") in left[L[l]] - {None} for l in np.where(mv)[0]): okc, why = False, "놓은 홀드로 되돌아감"   # ponytail: a limb never returns to a hold it left; real climbs do sometimes
                        if PATH_RULES and okc and all(st[l]["type"] == "air" for l in ("lf", "rf")): okc, why = False, "두 발이 모두 허공"   # no real stance of the 9 videos (0 of 87) has both feet off
                        low = max((cur[l]["image_pt"][1] for l in ("lf", "rf") if "image_pt" in cur[l]), default=None)   # the lowest foot contact now (image y, 0..1, grows downward)
                        if PATH_RULES and okc and low is not None and any(st[L[l]].get("image_pt", (0, 0))[1] > low + FOOT_DOWN for l in np.where(mv)[0] if l >= 2): okc, why = False, "발이 지금 발보다 아래로 내려감"
                        cs.append({"id": len(cs), "moved": [L[l] for l in np.where(mv)[0]], "stance": st, "coarse_ok": bool(okc), "coarse_why": why})
                    fr[-1][2] = k
                    if okc:
                        left = {l: set(x) | ({cur[l].get("id")} if l in cs[-1]["moved"] else set()) for l, x in left.items()}
                        D["back"][i] = {int(l): ea[l].copy() for l in np.where(mv)[0]}; D["ea"][i], D["ca"][i] = e2, c2; break
                    fr.pop()                                                       # dead end
                    if fr: fr[-1][3][-1].update(coarse_ok=False, coarse_why="이 뒤로 막힘 (물러남)")
                if not fr: stop = "stuck"; break
            rq = lambda t, cur, cs, stop: {"video_id": v, "file_name": S[m["row_id"]]["file_name"], "row_id": f"{v}_p{t:02d}", "base_row": m["row_id"], "move_no": t + 1, "from_frame": int(m["from_frame"]),
                                           "holds_key": K[i], "wall": prob[v], "body": BODY, "current": {"stance": cur}, "candidates": cs, "stop": stop}
            reqs += [rq(t, stance(i, x[0][0], x[0][1]), x[3], None) for t, x in enumerate(fr)]
            reqs += [rq(t, stance(i, D["ea"][i], D["ca"][i]), [], stop) for t in range(len(fr), STEPS)]   # the end stance, repeated so every height has the same rows
            print(OUTD, v, "candidate lists made:", calls)
        pathlib.Path(OUTD).mkdir(exist_ok=True); json.dump({"problem_holds": ids, "requests": reqs}, open(OUTD + "/candidates.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
        for v in SHOW: print(OUTD, v, [(r["move_no"], r["stop"]) for r in reqs if r["video_id"] == v and r["stop"]][:1] or "no stop in " + str(STEPS))
        return
    for i in q:
        i = int(i); m = M[i]; r = S[m["row_id"]]; cur = stance(i, D["ea"][i], D["ca"][i])
        cs = [{"id": k, "moved": [L[l] for l in np.where(mv)[0]], "stance": stance(i, np.where(mv[:, None], tgt, D["ea"][i]), np.where(mv, ct, D["ca"][i]))} for k, (mv, tgt, ct) in enumerate(C[i])]   # a hypothesis has numbers for all four limbs; only the moving ones count
        for c, (mv, tgt, ct) in zip(cs, C[i]):                                    # coarse physics veto in this person's arm units (src/coarse_check.py): reach and balance
            c["coarse_ok"], c["coarse_why"] = judge(i, np.where(mv[:, None], tgt, D["ea"][i]), np.where(mv, ct, D["ca"][i]), mv)
        key = lambda st: [(x["type"], x.get("id")) for x in st.values()]
        for c in cs:                                                             # another point of the hold the limb is on already: no move for a hold-level simulation
            if all(x[0] == "hold" for x in key(c["stance"])) and key(c["stance"]) == key(cur): c["same_holds_as_current"] = True
        real = {"moved": [L[l] for l in np.where(D["mv"][i])[0]], "stance": stance(i, np.where(D["mv"][i][:, None], D["eb"][i], D["ea"][i]), np.where(D["mv"][i], D["cb"][i], D["ca"][i])),
                "rank_in_candidates": None if rank(i, 1) == np.inf else int(rank(i, 1))} if not AFTER else {"moved": [], "stance": cur, "rank_in_candidates": None}
        reqs.append({"after": AFTER, "video_id": m["video_id"], "file_name": r["file_name"], "row_id": m["row_id"], "move_no": int(r["move_no"]),
                     "from_frame": int(m["to_frame" if AFTER else "from_frame"]), "to_frame": int(m["to_frame"]), "move_type": m["move_type"], "end_type": r["end_type"],
                     "holds_key": K[i], "wall": prob[K[i]], "wall_file": "shared/inputs/" + prob[K[i]] + ".sim.json", "body": BODY, "current": {"stance": cur}, "candidates": cs,
                     "real": real})
    if AFTER:                                                                     # and the middle row of each video of the all-rows file
        A = json.load(open("handoff/candidates.json", encoding="utf-8")); ids = {**A["problem_holds"], **ids}
        for v in sorted({r["video_id"] for r in A["requests"]}):
            rs = [r for r in A["requests"] if r["video_id"] == v]; reqs.append(rs[len(rs) // 2])
    pathlib.Path(OUTD).mkdir(exist_ok=True)
    json.dump({"wall": "1102-01", "hold_ids": "지원 4번 벽 3판 hold_id (sim json 의 hold_id)", "n_requests": len(reqs),
               "problem_holds": ids,
               "note": "후보는 순위 순(id 0 이 1위). 망: final_eval.py net_all_s0, 목록: lookahead.build contact,mass,7,g7 (7번째 자리부터 발 허공·격자 발 벽 지점은 "
                       "망의 예측이 아니라 규칙으로 넣은 후보). image_pt 는 영상 프레임 정규화 좌표(x/너비, y/높이). wall 의 wall_xy_m 은 그 패널의 ortho 좌표(m), "
                       "near/dx_cm/dy_cm 은 가장 가까운 홀드 중심 기준. same_holds_as_current 는 이미 잡은 홀드의 다른 지점으로 가는 후보(홀드 단위로는 움직임 없음). real 은 라벨의 실제 다음 동작. 물리 판정은 걸지 않았다.",
               "requests": reqs}, open(OUTD + "/candidates.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("wrote", OUTD + "/candidates.json:", len(reqs), "requests,", sum(len(r["candidates"]) for r in reqs), "candidates")


def draw():
    import cv2
    J = json.load(open(OUTD + "/candidates.json", encoding="utf-8")); HP = json.load(open(HPX)); caps = {}
    COL = {"lh": (0, 0, 255), "rh": (255, 0, 0), "lf": (0, 200, 0), "rf": (0, 180, 255)}
    for r in J["requests"]:
        if AFTER and not r.get("after"): continue                                # the middle rows keep their picture of handoff/
        v = r["holds_key"]; cap = caps.setdefault(r["video_id"], cv2.VideoCapture(f"videos/{r['video_id']}.mp4")); cap.set(cv2.CAP_PROP_POS_FRAMES, r["from_frame"]); ok, img = cap.read()
        if not ok: continue
        h, w = img.shape[:2]; P = lambda s: (int(s["image_pt"][0] * w), int(s["image_pt"][1] * h))
        for k in J["problem_holds"][v]:
            cv2.polylines(img, [np.int32(HP[v]["holds"][str(k)]["poly"])], True, (255, 255, 255), 2)
            cv2.putText(img, str(k), tuple(int(x) for x in HP[v]["holds"][str(k)]["c"]), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        for l, s in r["current"]["stance"].items():
            if "image_pt" in s: cv2.circle(img, P(s), 14, COL[l], 3)
        for c in r["candidates"]:
            for l in c["moved"]:
                s = c["stance"][l]; a = r["current"]["stance"][l]
                q = P(s) if "image_pt" in s else (P(a)[0] + 30, P(a)[1] - 30 - 22 * c["id"]) if "image_pt" in a else None
                if q is None: continue
                if "image_pt" in a and "image_pt" in s: cv2.line(img, P(a), q, COL[l], 1)
                cv2.putText(img, f"{c['id'] + 1}{'' if s['type'] == 'hold' else 'W' if s['type'] == 'wall' else 'A'}", q, cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 0), 5)
                cv2.putText(img, f"{c['id'] + 1}{'' if s['type'] == 'hold' else 'W' if s['type'] == 'wall' else 'A'}", q, cv2.FONT_HERSHEY_SIMPLEX, 0.9, COL[l], 2)
        for l in r["real"]["moved"]:
            s = r["real"]["stance"][l]
            if "image_pt" in s: cv2.drawMarker(img, P(s), (255, 0, 255), cv2.MARKER_TILTED_CROSS, 26, 3)
        cv2.putText(img, f"{r['row_id']} [{r['end_type']}] real: {'+'.join(r['real']['moved'])} rank {None if r['real']['rank_in_candidates'] is None else r['real']['rank_in_candidates'] + 1}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 255), 2)
        cv2.imwrite(f"{OUTD}/{r['row_id']}.jpg", img)
    print("drew", len(J["requests"]))


def page():
    """<OUTD>/index.html: one card a request (picture of draw, current stance, the real move, the candidates). Self-contained."""
    import base64, html, unicodedata
    J = json.load(open(OUTD + "/candidates.json", encoding="utf-8")); KO = {"lh": "왼손", "rh": "오른손", "lf": "왼발", "rf": "오른발"}
    END = {"top": "완등", "cut": "영상 끊김", "fall": "추락"}
    spot = lambda x: x["id"] if x["type"] == "hold" else "허공" if x["type"] == "air" else f"벽({x['near']} {x['dx_cm']:+d},{x['dy_cm']:+d}cm)"
    def move(c, cur): return " + ".join(f"{KO[l]} {spot(cur[l])} → {spot(c['stance'][l])}" for l in c["moved"])
    h = ["<!doctype html><meta charset=utf-8><meta name=viewport content='width=device-width,initial-scale=1'><title>다음 자세 추천</title><style>"
         "body{font:15px/1.5 system-ui,sans-serif;background:#14161a;color:#e6e6e6;margin:0;padding:16px}h1{font-size:20px}"
         ".c{display:flex;flex-wrap:wrap;gap:16px;background:#1e2127;border-radius:10px;padding:14px;margin:14px 0}.c img{width:min(100%,520px);border-radius:6px}"
         ".t{flex:1;min-width:280px}h2{font-size:17px;margin:0 0 6px}.b{display:inline-block;padding:1px 8px;border-radius:9px;font-size:13px;margin-left:6px}"
         ".top{background:#1f6f3d}.cut{background:#7a5a12}.fall{background:#8a2a2a}ol{padding-left:22px;margin:6px 0}li.r{color:#ff7ad9;font-weight:600}li.s{color:#888}"
         "small,.m{color:#9aa}table{border-collapse:collapse}td{padding:1px 10px 1px 0}</style>",
         "<h1>영상이 끊긴 자세에서의 추천, 그리고 영상마다 중간 한 줄</h1>" if AFTER else f"<h1>시도의 마지막 동작 직전 자세에서 뽑은 추천 ({len(J['requests'])}개)</h1>" if LAST else f"<h1>다음 자세 추천 ({len(J['requests'])}줄)</h1>",
         "<p class=m>그림: 흰 외곽선 = 문제 홀드, 동그라미 = 현재 손발(빨강 왼손, 파랑 오른손, 초록 왼발, 주황 오른발), 숫자 = 후보 순위(W 벽, A 허공), 분홍 X = 실제 동작. "
         "목록의 분홍 줄 = 실제 동작과 맞은 후보, 회색 줄 = 이미 잡은 홀드 안의 다른 지점. 7번째 자리부터의 발 허공·벽 지점은 규칙으로 넣은 후보.</p>"]
    for r in J["requests"]:
        cur = r["current"]["stance"]; rk = r["real"]["rank_in_candidates"]; p = pathlib.Path(OUTD if r.get("after") or not AFTER else "handoff") / f"{r['row_id']}.jpg"
        img = "data:image/jpeg;base64," + base64.b64encode(p.read_bytes()).decode() if p.exists() else ""
        li = "".join(f"<li class='{'r' if k == rk else 's' if c.get('same_holds_as_current') else ''}'>{html.escape(move(c, cur))}</li>" for k, c in enumerate(r["candidates"]))
        h.append(f"<div class=c><img src='{img}'><div class=t><h2>{html.escape(unicodedata.normalize('NFC', r['file_name']))}<span class='b {r['end_type']}'>{END.get(r['end_type'], r['end_type'])}</span></h2>"
                 f"<small>{r['row_id']} · 프레임 {r['from_frame']} → {r['to_frame']} · {r['wall']}</small>"
                 "<table>" + "".join(f"<tr><td class=m>{KO[l]}</td><td>{html.escape(spot(x))}</td></tr>" for l, x in cur.items()) + "</table>" +
                 ("<p><b>영상이 이 자세에서 끊김.</b> 견줄 실제 동작 없음</p>" if r.get("after") else f"<p><b>실제 동작</b>: {html.escape(move(r['real'], cur))} · " + ("<b>목록에 없음</b>" if rk is None else f"추천 <b>{rk + 1}위</b>") + "</p>") + f"<ol>{li}</ol></div></div>")
    pathlib.Path(OUTD, "index.html").write_text("\n".join(h), encoding="utf-8"); print("wrote", OUTD + "/index.html")


README = """# 다음 자세 후보 → 물리 시뮬 요청 (새 영상, 벽 1102-01 빨강·파랑)

한 파일 = 한 요청. `01_입출력형식.md` 의 요청 형식 그대로다 (`python request.py wall.xml <파일> --person jaeyoung`).

| 폴더 | 내용 | 요청 수 |
| --- | --- | --- |
| `all/` | 라벨된 모든 동작의 출발 자세 (카메라가 움직이는 영상 2개 제외) | {all} |
| `last/` | 시도마다 마지막 라벨 동작의 출발 자세 (영상 9개 전부) | {last} |
| `cut/` | 영상이 끊긴 자세에서의 다음 동작. 견줄 실제 동작이 없다 | {cut} |

- `wall`: `1102-01-P2`(빨강) 또는 `1102-01-P4`(파랑). `wall_file` 은 그 변환 파일.
- 홀드 번호는 변환 파일의 `hold_id` 다. 전부 변환 파일에 있는 번호임을 확인했다.
- `body`: 172 cm / 173 cm / 61 kg 고정값. 영상 속 사람의 실제 값이 아니다.
- 후보 순서(id 0 이 1위)는 "사람들이 이 자세에서 이 동작을 얼마나 자주 했는가"(망의 확신도) 순이다. 힘 순서가 아니다. 물리 판정은 걸지 않았다.
- `stance` 에는 시뮬이 읽는 값만 있다. 나머지는 `meta` 에 있다.
  - `meta.candidates[].moved`: 그 후보에서 움직인 손발.
  - `meta.candidates[].same_holds_as_current`: 이미 잡은 홀드 안의 다른 지점으로 가는 후보. 홀드 단위로는 현재 자세와 같다.
  - `meta.real`: 라벨의 실제 다음 동작과 그 동작의 후보 안 순위(0 이 1위, null 은 목록에 없음). `cut/` 에는 없다.
  - `meta.unreliable`: true 면 영상과 벽의 정합이 실패한 것이다(`v1bca68c2be5` 전체: 옆에서 찍음. `last/vbbcad00e64c_m009`: 카메라가 움직이는 영상이고
    손발 접촉 3개가 문제 홀드에서 0.3~0.5 팔 길이 어긋나 H065·H099·H127 로 잡혔다). 이 요청은 믿지 않는다.
  - `hold` 접촉은 전부 그 문제의 `target_hold_ids` 안의 홀드다(묶을 때 확인). 후보는 문제 홀드·벽·허공으로만 간다.
  - 영상 속 사람이 문제 목록에 없는 홀드를 실제로 딛고 있는 손발(파랑의 노랑 볼륨 `R21` 왼발, 빨강의 `H133` 등)은 `wall` 접촉으로 적었다
    (`near` = 그 홀드 또는 가장 가까운 홀드, `dx_cm`·`dy_cm` = 그 중심에서의 차이). 어느 줄인지는 `meta.off_list` 에 있다.

주의
- `wall` 접촉의 `dx_cm`, `dy_cm` 은 벽 정사 사진의 오른쪽(+)·위(+) 기준으로 계산했다. 시뮬 코드의 부호와 대조하지는 못했다.
- 7번째 자리부터의 발 `air`·발 `wall` 후보는 망의 예측이 아니라 규칙으로 넣은 것이다.
- 홀드 위치는 영상에 벽 사진을 맞춰서 얻었고 눈으로만 확인했다. 가까이 붙은 홀드(R21 과 R21-5 등)는 서로 바뀌었을 수 있다.
- `last.html`, `cut.html` 은 같은 요청을 그림으로 본 것이다.
"""


def pack():
    """sim_send/ and sim_send.zip: one request file a row, in the request format of the simulation (stance entries carry only the
    keys the simulation reads, the rest goes under meta). Needs handoff/, handoff_last/, handoff_after/ and sim_inputs/."""
    import shutil
    KEYS = {"hold": ("type", "id"), "wall": ("type", "near", "dx_cm", "dy_cm"), "air": ("type",)}
    st = lambda s: {l: {k: x[k] for k in KEYS[x["type"]]} for l, x in s.items()}
    known = {w: {h["hold_id"] for h in json.load(open(f"sim_inputs/{w}.sim.json", encoding="utf-8"))["holds"]} for w in ("1102-01-P2", "1102-01-P4")}
    target = {w: set(json.load(open(f"sim_inputs/{w}.sim.json", encoding="utf-8"))["problem"]["target_hold_ids"]) for w in known}
    out = pathlib.Path("sim_send"); shutil.rmtree(out, ignore_errors=True); n = {}
    for name, d in (("all", "handoff"), ("last", "handoff_last"), ("cut", "handoff_after"), ("h150", "handoff_h150"), ("h190", "handoff_h190")):
        if not pathlib.Path(d).exists(): continue
        (out / name).mkdir(parents=True); rs = json.load(open(d + "/candidates.json", encoding="utf-8"))["requests"]
        rs = [r for r in rs if name != "cut" or r.get("after")]; n[name] = len(rs)
        for r in rs:
            q = {"wall": r["wall"], "wall_file": r["wall_file"], "body": r["body"], "current": {"stance": st(r["current"]["stance"])},
                 "candidates": [{"id": c["id"], "stance": st(c["stance"])} for c in r["candidates"]],
                 "meta": {**{k: r[k] for k in ("video_id", "file_name", "row_id", "move_no", "from_frame", "to_frame", "end_type")},
                          "unreliable": r["video_id"] == "v1bca68c2be5" or r["row_id"] == "vbbcad00e64c_m009",   # m009: all three hold contacts 0.3-0.5 arm off the problem holds (moving camera)
                          "off_list": {l: x["off_list_hold"] for l, x in r["current"]["stance"].items() if "off_list_hold" in x},   # limbs that stand on a hold of no problem, written as wall
                          "candidates": [{"id": c["id"], "moved": c["moved"], "same_holds_as_current": bool(c.get("same_holds_as_current"))} for c in r["candidates"]],
                          "real": None if r.get("after") else {"moved": r["real"]["moved"], "stance": st(r["real"]["stance"]), "rank_in_candidates": r["real"]["rank_in_candidates"]}}}
            for s in [q["current"]["stance"]] + [c["stance"] for c in q["candidates"]]:      # every hold number must be one the simulation knows
                for x in s.values():
                    assert x["type"] == "air" or x.get("id", x.get("near")) in known[r["wall"]], (r["row_id"], x)
                    assert not ONLY_PROBLEM or x["type"] != "hold" or x["id"] in target[r["wall"]], (r["row_id"], x)      # hold contacts: problem holds only
            json.dump(q, open(out / name / f"{r['row_id']}.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    shutil.copy("handoff_last/index.html", out / "last.html"); shutil.copy("handoff_after/index.html", out / "cut.html")
    if pathlib.Path("handoff_height.html").exists(): shutil.copy("handoff_height.html", out / "height.html")
    (out / "README.md").write_text(README.format(**n) + "".join(
        f"\n`{k}/` ({n[k]}개): `all/` 과 같은 자세를 키 {k[1:]} cm 남자로 본 후보. `body` 는 그 키의 평균 남자(윙스팬 = 키, BMI 24.5)다. "
        "영상 속 사람을 172 cm 로 가정했다. 그 키의 사람이 이 출발 자세를 잡을 수 있는지는 보지 않았다.\n" for k in n if k[0] == "h"), encoding="utf-8"); shutil.make_archive("sim_send", "zip", out)
    print("wrote sim_send/ and sim_send.zip:", n)


def route():
    """<PATHD>_send/ + .zip and <PATHD>.html: the start-to-top paths of the SHOW videos (after PATHM=1 PATHD=<PATHD> cands and skel, HS=172),
    for the physics part. A path a folder: route.json (the stances in order) and steps/<n>.json (one request a move, the request format of
    pack: current stance + the candidates tried at that stance, the taken one in meta.chosen_id)."""
    import base64, html, shutil, unicodedata, cv2
    HP = json.load(open("holds_px.json")); PH = json.load(open(PATHD + "/candidates.json", encoding="utf-8"))["problem_holds"]; COL = {"lh": (0, 0, 255), "rh": (255, 0, 0), "lf": (0, 200, 0), "rf": (0, 180, 255)}
    KO = {"lh": "왼손", "rh": "오른손", "lf": "왼발", "rf": "오른발"}; KEYS ={"hold": ("type", "id"), "wall": ("type", "near", "dx_cm", "dy_cm"), "air": ("type",)}
    st = lambda s: {l: {k: x[k] for k in KEYS[x["type"]]} for l, x in s.items()}
    spot = lambda x: x["id"] if x["type"] == "hold" else "허공" if x["type"] == "air" else f"벽({x['near']} {x['dx_cm']:+d},{x['dy_cm']:+d}cm)"
    J = json.load(open(PATHD + "/candidates.json", encoding="utf-8"))["requests"]; S = list(csv.DictReader(open("moves_sheet.csv", encoding="utf-8")))
    out = pathlib.Path(PATHD + "_send"); shutil.rmtree(out, ignore_errors=True); out.mkdir(); H = []; rows = []; misses = []
    dm = np.load("moves.npz"); dp = np.load(POOL); okp = dp["ok_body"] & (dp["split"] != "test"); pool = np.concatenate([dp[k][okp][:, :, :2] for k in "AB"])     # real skeletons, arm units
    mir = pool[:, [0, 2, 1, 4, 3, 6, 5, 8, 7, 10, 9, 12, 11, 14, 13, 16, 15, 20, 21, 22, 17, 18, 19, 24, 23]] * [-1, 1]; pool = np.concatenate([pool, mir])   # + left-right mirrored
    for no, v in enumerate(SHOW, 1):
        rs = [r for r in J if r["video_id"] == v]; n = next(k for k, r in enumerate(rs) if r["stop"]); assert rs[n]["stop"] == "top", (v, rs[n]["stop"])
        P = json.load(open(f"sim_inputs/{rs[0]['wall']}.sim.json", encoding="utf-8"))["problem"]; name = unicodedata.normalize("NFC", rs[0]["file_name"])
        real = [len([s for s in S if s["attempt_id"] == a]) for a in dict.fromkeys(s["attempt_id"] for s in S if s["video_id"] == v and s["status"] == "done")]
        took = [next(c for c in reversed(r["candidates"]) if c["coarse_ok"]) for r in rs[:n]]; d = out / f"{no}_{rs[0]['wall']}_{v}"; (d / "steps").mkdir(parents=True)
        for s in [r["current"]["stance"] for r in rs[:n + 1]]:                   # a hold contact is a problem hold, always
            for x in s.values(): assert x["type"] != "hold" or x["id"] in P["target_hold_ids"], (v, x)
        meta = {"video_id": v, "file_name": name, "start_frame": rs[0]["from_frame"], "n_moves": n, "real_moves_of_the_person": real, "start_hold_ids": P["start_hold_ids"], "top_hold_ids": P["top_hold_ids"],
                "how": "영상의 첫 라벨 자세에서 출발. 동작마다 후보 목록(net_all_s0, contact,mass,7,g7)에서 거친 판정(닿음·균형·팔다리 길이)을 통과한 첫 후보로 옮기고 다시 뽑음. 양손이 탑 홀드면 끝."}
        json.dump({"wall": rs[0]["wall"], "wall_file": "shared/inputs/" + rs[0]["wall"] + ".sim.json", "body": rs[0]["body"], "meta": meta,
                   "stances": [{"step": t, "moved": took[t - 1]["moved"] if t else [], "stance": st(r["current"]["stance"])} for t, r in enumerate(rs[:n + 1])]},
                  open(d / "route.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
        for t, r in enumerate(rs[:n]):
            json.dump({"wall": r["wall"], "wall_file": "shared/inputs/" + r["wall"] + ".sim.json", "body": r["body"], "current": {"stance": st(r["current"]["stance"])},
                       "candidates": [{"id": c["id"], "stance": st(c["stance"])} for c in r["candidates"]],
                       "meta": {"video_id": v, "file_name": name, "step": t + 1, "chosen_id": took[t]["id"],
                                "candidates": [{"id": c["id"], "moved": c["moved"], "coarse_ok": c["coarse_ok"], "coarse_why": c["coarse_why"]} for c in r["candidates"]]}},
                      open(d / "steps" / f"{t + 1:02d}.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
        cap_ = cv2.VideoCapture(f"videos/{v}.mp4"); cap_.set(cv2.CAP_PROP_POS_FRAMES, rs[0]["from_frame"]); ok, f0 = cap_.read(); assert ok; hh, ww = f0.shape[:2]; f0 = (f0 * 0.6).astype(np.uint8)
        for k in PH[v]: cv2.polylines(f0, [np.int32(HP[v]["holds"][k]["poly"])], True, (170, 170, 170), 1, cv2.LINE_AA)
        Q =np.concatenate([np.array(HP[v]["holds"][k]["poly"]) for k in PH[v]]); x0, y0 = np.maximum(Q.min(0) - 170, 0).astype(int); x1, y1 = np.minimum(Q.max(0) + 170, [ww, hh]).astype(int)
        px_ = lambda x: (int(x["image_pt"][0] * ww), int(x["image_pt"][1] * hh))
        arm = float(np.median(dm["arm_px"][[str(r).split("_m")[0] == v for r in dm["row_id"]]]))
        def body(img, b):
            """The real skeleton (training videos, POOL) whose hands and feet lie nearest these contacts, moved onto them (shift only), each limb
            with a contact then bent from the real shoulder/hip to the contact. -> mean miss of the real hands/feet before bending, arm lengths.
            ponytail: one stance at a time, flat, no scale fit: the trunk is a real one, the limbs are not; consecutive pictures may jump."""
            ls = [l for l in CH if "image_pt" in b[l]]; T = np.array([px_(b[l]) for l in ls], float); E = pool[:, [CH[l][2] for l in ls]] * arm
            off = (T - E).mean(1); miss = _n(E + off[:, None] - T).mean(1); k = int(miss.argmin()); K = pool[k] * arm + off[k]; P = lambda p: tuple(int(round(x)) for x in p)
            for l, (r, m, e) in CH.items():
                R, M, E_ = K[r], K[m], K[e]
                if l in ls:                                                      # two-bone bend to the contact, on the side the real limb bends
                    a_, b_ = _n(M - R), _n(E_ - M); E_ = T[ls.index(l)]; u = E_ - R; c = max(float(_n(u)), 1e-6); u = u / c; c2 = min(c, a_ + b_)
                    al = np.clip((a_ * a_ - b_ * b_ + c2 * c2) / (2 * c2), -a_, a_); side = 1.0 if (K[e] - R)[0] * (M - R)[1] - (K[e] - R)[1] * (M - R)[0] >= 0 else -1.0
                    M = R + (u * al + side * np.array([-u[1], u[0]]) * np.sqrt(max(a_ * a_ - al * al, 0))) * (c / c2)
                cv2.line(img, P(R), P(M), COL[l], 5, cv2.LINE_AA); cv2.line(img, P(M), P(E_), COL[l], 5, cv2.LINE_AA)
            cv2.polylines(img, [np.int32([K[5], K[6], K[12], K[11]])], True, (255, 255, 255), 4, cv2.LINE_AA); cv2.circle(img, P(K[0]), int(_n(K[5] - K[6]) * 0.33) + 4, (255, 255, 255), 4, cv2.LINE_AA)
            return float(miss[k]) / arm
        def im(t):                                                               # where each limb is after the move + the nearest real skeleton. The net gives contacts, not joint angles
            img = f0.copy(); a, b = rs[t]["current"]["stance"], took[t]["stance"]; misses.append(body(img, b))
            for l in took[t]["moved"]:
                if "image_pt" in a[l] and "image_pt" in b[l]: cv2.arrowedLine(img, px_(a[l]), px_(b[l]), (0, 255, 255), 4, cv2.LINE_AA, tipLength=0.12)
            for l, x in b.items():
                if "image_pt" not in x: continue
                cv2.circle(img, px_(x), 17, COL[l], -1 if l in took[t]["moved"] else 4, cv2.LINE_AA); q = (px_(x)[0] + 20, px_(x)[1] + 8)
                cv2.putText(img, l.upper(), q, cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 5); cv2.putText(img, l.upper(), q, cv2.FONT_HERSHEY_SIMPLEX, 0.8, COL[l], 2, cv2.LINE_AA)
            c = img[y0:y1, x0:x1]; c = cv2.resize(c, None, fx=560 / c.shape[0], fy=560 / c.shape[0], interpolation=cv2.INTER_AREA)
            return "data:image/jpeg;base64," + base64.b64encode(cv2.imencode(".jpg", c, [cv2.IMWRITE_JPEG_QUALITY, 80])[1].tobytes()).decode()
        cap = lambda t: " + ".join(f"{KO[l]} {spot(rs[t]['current']['stance'][l])} → {spot(took[t]['stance'][l])}" for l in took[t]["moved"])
        H.append(f"<h2>{no}. {html.escape(name)} · {rs[0]['wall']}</h2><p class=m>동작 {n}개 (영상 속 사람 {' + '.join(map(str, real))}개) · 첫 후보를 그대로 쓴 동작 {sum(c['id'] == 0 for c in took)}개 · "
                 f"시작 홀드 {', '.join(P['start_hold_ids'])} · 탑 {', '.join(P['top_hold_ids'])}</p><div class=g>"
                 + "".join(f"<figure><img src='{im(t)}'><figcaption>{t + 1}. {html.escape(cap(t))}</figcaption></figure>" for t in range(n)) + "</div>")
        rows.append(f"| `{d.name}/` | {name} | {rs[0]['wall']} | {n} | {' + '.join(map(str, real))} |")
    page = ("<!doctype html><meta charset=utf-8><meta name=viewport content='width=device-width,initial-scale=1'><title>스타트부터 탑까지</title><style>"
            "body{font:15px/1.5 system-ui,sans-serif;background:#14161a;color:#e6e6e6;margin:0;padding:16px}h1{font-size:20px}h2{font-size:17px;margin:26px 0 4px}.m{color:#9aa}"
            ".g{display:grid;grid-template-columns:repeat(auto-fill,minmax(170px,1fr));gap:10px}figure{margin:0;background:#1e2127;border-radius:8px;padding:6px}img{width:100%;border-radius:5px}figcaption{font-size:13px}</style>"
            "<h1>스타트부터 탑까지 이어 만든 자세 (172 cm)</h1><p class=m>그림: 동작 뒤에 손발이 닿아 있는 자리. 빨강 = 왼손(LH), 파랑 = 오른손(RH), 초록 = 왼발(LF), 주황 = 오른발(RF). "
            "채운 원과 노란 화살표 = 이번에 옮긴 손발, 회색 외곽선 = 문제 홀드. 원이 없는 손발은 허공이다. "
            "몸(흰 몸통·머리, 색 팔다리)은 참고 그림이다: 학습 영상의 실제 스켈레톤 중 손발 자리가 이 접촉과 가장 가까운 것을 옮겨 놓고, 팔다리만 접촉까지 굽혀 그렸다. "
            "망이 내는 것은 손발의 접촉 자리뿐이고 관절 각도는 물리 모델이 푼다. "
            "뒤에 비치는 사람은 출발 프레임의 영상 속 사람이다.</p>" + "\n".join(H))
    pathlib.Path(PATHD + ".html").write_text(page, encoding="utf-8"); shutil.copy(PATHD + ".html", out / "route.html")
    (out / "README.md").write_text("# 스타트부터 탑까지 이어 만든 자세 (벽 1102-01, 172 cm)\n\n| 폴더 | 영상 | 문제 | 동작 수 | 영상 속 사람의 동작 수 |\n| --- | --- | --- | --- | --- |\n" + "\n".join(rows) + """

- `route.json`: `stances[0]` 이 시작 자세, `stances[t]` 가 t번째 동작 뒤의 자세, 마지막이 양손 탑. `moved` 는 그 자세로 오면서 옮긴 손발.
- `steps/<t>.json`: t번째 동작을 요청 하나로 적은 것(지금까지의 요청 형식 그대로). `current` = 동작 전 자세, `candidates` = 그 자세에서 살펴본 후보(순위 순),
  `meta.chosen_id` = 경로가 고른 후보. 그 앞의 후보는 거친 판정에서 떨어졌거나 이미 지난 자세다(`meta.candidates[].coarse_why`).
- `hold` 접촉은 전부 그 문제의 `target_hold_ids` 안의 홀드다. `wall` 은 `near` 홀드 중심에서 `dx_cm`·`dy_cm` 떨어진 벽 지점, `air` 는 허공.
- `body` 는 172 cm / 173 cm / 61 kg 고정값이다. 영상 속 사람의 실제 값이 아니다.
- 물리 판정은 걸지 않았다. 통과시킨 것은 거친 판정(닿음·균형)과 평면 막대 사람의 팔다리 길이뿐이다.
- 한 걸음씩 첫 통과 후보를 고른 경로라 사람이 실제로 간 순서와 다르다. `route.html` 에 동작마다의 그림이 있다.
- 그림의 몸은 참고용이다: 학습 영상의 실제 스켈레톤 중 손발 자리가 접촉과 가장 가까운 것을 평행 이동해 놓고 팔다리만 접촉까지 굽혔다. 풀이 결과가 아니다.
- 관절 각도·몸통 위치는 넘기지 않는다. 넘기는 것은 손발 네 개의 접촉뿐이다. 그 접촉으로 몸이 실제로 설 수 있는지는 물리 모델이 판정해야 한다.
""", encoding="utf-8")
    shutil.make_archive(PATHD + "_send", "zip", out); print("wrote", out, "and", PATHD + "_send.zip,", PATHD + ".html")
    print("real skeleton, mean miss of its hands/feet before bending, arm lengths: median %.2f max %.2f over %d pictures, pool %d" % (np.median(misses), max(misses), len(misses), len(pool)))


CH = {"lh": (5, 7, 23), "rh": (6, 8, 24), "lf": (11, 13, 17), "rf": (12, 14, 20)}           # joints of a limb: root, middle, end (hand centre, big toe)
LIMB_X = float(os.environ.get("LIMB_X", 1.0))   # calibration knob: a stance is cut when a limb would have to be longer than LIMB_X x its length
FOOT_UP = float(os.environ.get("FOOT_UP", 0.5))   # calibration knob: a foot contact may be this many trunk lengths above its hip, along the trunk. 124 training videos (run/moves.npz, no test video), 4,152 legs: 99.5th percentile 0.46, max 1.06
LEG_FOLD = float(os.environ.get("LEG_FOLD", 0.18))  # calibration knob: hip to foot contact is at least this x the leg length. Same 4,152 legs (flat, so shortened by depth): 0.5th percentile 0.18
_n = lambda v: np.linalg.norm(v, axis=-1)


def fig_lengths(d, v):
    """Segment lengths (pixels) of the person of video v: 90th percentile over the video's trustworthy skeletons (flat lengths are shortened by depth)."""
    mine = np.array([str(r).split("_m")[0] for r in d["row_id"]]) == v
    rows = np.where(mine & d["ok_body"])[0] if (mine & d["ok_body"]).any() else np.where(mine)[0]      # no trustworthy skeleton in the video: all its rows
    X = np.concatenate([np.stack([d[k][i][:, :2] * d["arm_px"][i] + d["com_a_px"][i] for i in rows]) for k in "AB"]); p90 = lambda a: float(np.percentile(a, 90))
    seg = lambda a, b: tuple(p90(np.concatenate([_n(X[:, CH[l][a]] - X[:, CH[l][b]]) for l in ls])) for ls in (("lh", "rh"), ("lf", "rf")))
    (ua, th), (fa, sh) = seg(0, 1), seg(1, 2)
    return {"lh": (ua, fa), "rh": (ua, fa), "lf": (th, sh), "rf": (th, sh), "sw": p90(_n(X[:, 5] - X[:, 6])), "hw": p90(_n(X[:, 11] - X[:, 12])),
            "T": p90(_n(X[:, 5] + X[:, 6] - X[:, 11] - X[:, 12]) / 2)}


def fig_roots(c, th, B, flip):
    """Trunk centre c (..., 2) and lean th -> shoulders and hips. th = 0 is upright (image y points down)."""
    t = np.stack([np.sin(th), -np.cos(th)], -1); u = flip * np.stack([np.cos(th), np.sin(th)], -1); sm, hm = c + t * B["T"] / 2, c - t * B["T"] / 2
    return {"lh": sm - u * B["sw"] / 2, "rh": sm + u * B["sw"] / 2, "lf": hm - u * B["hw"] / 2, "rf": hm + u * B["hw"] / 2}, sm, t


def fig_solve(tg, B, ref, flip, w=100.0):
    """The trunk nearest ref = (cx, cy, th) from which every limb with a target is within its length (grid search).
    -> (cx, cy, th), the largest distance / limb length left over (<= 1: every limb reaches).
    It answers "can a body reach these contacts", not "how does the body stand": the trunk it returns sits at the middle of the contacts
    with the legs folded to the limit (11/17: a trunk chosen by real limb stretch, upright, over the feet looked no better). No joint angles here."""
    g = np.linspace(-1.5, 1.5, 61) * B["T"]; a = np.linspace(-0.7, 0.7, 15); dx, dy, da = np.meshgrid(g, g, a, indexing="ij")
    R, _, t = fig_roots(np.stack([ref[0] + dx, ref[1] + dy], -1), ref[2] + da, B, flip)
    up = {l: np.maximum(0, ((tg[l] - R[l]) * t).sum(-1) / B["T"] - FOOT_UP) for l in tg if l[1] == "f"}     # a foot this far above its hip, trunk lengths past the limit
    fo = {l: np.maximum(0, LEG_FOLD - _n(R[l] - tg[l]) / sum(B[l])) for l in up}                              # a leg folded this much shorter than the limit, leg lengths
    over = sum(np.maximum(0, _n(R[l] - tg[l]) - sum(B[l])) ** 2 for l in tg) + sum((u * B["T"]) ** 2 for u in up.values()) + sum((x * sum(B[l])) ** 2 for l, x in fo.items())
    near = dx ** 2 + dy ** 2 + (B["T"] * da) ** 2
    k = np.unravel_index(np.argmin(w * over + near), dx.shape)
    return (ref[0] + dx[k], ref[1] + dy[k], ref[2] + da[k]), max([float(_n(R[l][k] - tg[l])) / sum(B[l]) for l in tg] + [1 + float(u[k]) for u in up.values()] + [1 + float(x[k]) for x in fo.values()], default=0.0)


def limb_ratio(tg, B):
    """Contacts tg {limb: pixel} of one stance -> how far the worst limb has to stretch, x its length, at the best trunk (either facing).
    ponytail: flat figure in the image plane, rigid trunk of one length, no joint angles; a 3D body with joint limits is the simulation's job."""
    if len(tg) < 2: return 0.0
    ref = (*np.mean(list(tg.values()), 0), 0.0)
    return min(fig_solve(tg, B, ref, fl, 1e6)[1] for fl in (1.0, -1.0))


def skel():
    """handoff_height/<row_id>.jpg: three panels (150 / 172 / 190 cm), each a stick figure in the current stance (grey) and after the
    first candidate of that height (white, the moved limb yellow). A PICTURE, NOT PHYSICS: a flat figure
    in the image plane. Segment lengths = 90th percentile of the video's own skeletons (flat lengths are shortened by depth) x height/172;
    the trunk is put as near the real trunk as the limb lengths allow (grid search), elbows and knees bend to the side they bend in the video."""
    import cv2
    d = np.load("moves.npz"); ri = {str(r): i for i, r in enumerate(d["row_id"])}; HP = json.load(open("holds_px.json"))
    J = {h: {r["row_id"]: r for r in json.load(open((BASE + ("" if h == "172" else "_h" + h)) + "/candidates.json", encoding="utf-8"))["requests"]} for h in HS}
    PH = json.load(open("handoff/candidates.json", encoding="utf-8"))["problem_holds"]
    px = lambda i, X: X[:, :2] * d["arm_px"][i] + d["com_a_px"][i]; n = _n
    pathlib.Path(IMGD).mkdir(exist_ok=True); done = 0

    lengths = lambda v: fig_lengths(d, v); roots = fig_roots; solve = lambda *a: fig_solve(*a)[0]

    def figure(tg, B, pose, flip, bend):
        """Joint positions: {limb: (root, middle, end, reaches)}, head centre."""
        R, sm, t = roots(np.array(pose[:2]), pose[2], B, flip); out = {}
        for l in CH:
            a, b = B[l]; r = R[l]; e = np.asarray(tg[l], float) if l in tg else r + np.array([0, a + b]) * 0.95       # no contact: the limb hangs
            v = e - r; c = max(float(n(v)), 1e-6); ok = c <= (a + b) * 1.03; c2 = min(c, a + b); v = v / c
            al = np.clip((a * a - b * b + c2 * c2) / (2 * c2), -a, a); p = np.array([-v[1], v[0]]) * np.sqrt(max(a * a - al * al, 0)); m = r + v * al + (bend[l] if not PATHM else 1.0 if (r + v * al - np.array(pose[:2])) @ p >= 0 else -1.0) * p
            out[l] = (r, m, e, True)        # too short in this flat figure: drawn straight to the contact anyway. Reach is judged by coarse_check, not here
        return out, sm + t * B["sw"] * 0.75

    def paint(img, F, head, col, th, moved=()):
        P = lambda p: tuple(int(round(x)) for x in p)
        cv2.polylines(img, [np.int32([F["lh"][0], F["rh"][0], F["rf"][0], F["lf"][0]])], True, col, th, cv2.LINE_AA); cv2.circle(img, P(head), int(n(F["lh"][0] - F["rh"][0]) * 0.33), col, th, cv2.LINE_AA)
        for l, (r, m, e, ok) in F.items():
            c = (0, 0, 255) if not ok else (0, 220, 255) if l in moved else col
            cv2.line(img, P(r), P(m), c, th + (l in moved), cv2.LINE_AA); cv2.line(img, P(m), P(e), c, th + (l in moved), cv2.LINE_AA); cv2.circle(img, P(e), th + 3, c, -1, cv2.LINE_AA)

    Bv, caps = {}, {}
    for rid, r in J["172"].items():
        v = r["video_id"]
        if v not in SHOW: continue
        i = ri[r.get("base_row", rid)]; A = px(i, d["A"][i]); B0 = Bv.setdefault(v, lengths(v)); cap = caps.setdefault(v, cv2.VideoCapture(f"videos/{v}.mp4"))
        cap.set(cv2.CAP_PROP_POS_FRAMES, r["from_frame"]); ok, img0 = cap.read()
        if not ok: continue
        H, W = img0.shape[:2]; pt = lambda s: np.array([s["image_pt"][0] * W, s["image_pt"][1] * H]); img0 = (img0 * 0.55).astype(np.uint8)
        sm, hm = (A[5] + A[6]) / 2, (A[11] + A[12]) / 2; t = sm - hm; th0 = float(np.arctan2(t[0], -t[1])); flip = 1.0 if (A[6] - A[5]) @ [np.cos(th0), np.sin(th0)] >= 0 else -1.0
        cr = lambda a, b: a[0] * b[1] - a[1] * b[0]
        bend = {l: 1.0 if cr(A[e] - A[ro], A[m] - A[ro]) >= 0 else -1.0 for l, (ro, m, e) in CH.items()}; ref = (*((sm + hm) / 2), th0); panels = []; allp = [np.array(HP[v]["holds"][k]["poly"]) for k in PH[v]]
        for h in HS:
            B = {k: tuple(x * int(h) / 172 for x in b) if isinstance(b, tuple) else b * int(h) / 172 for k, b in B0.items()}; img = img0.copy(); rh = J[h][rid]
            for k in PH[v]: cv2.polylines(img, [np.int32(HP[v]["holds"][k]["poly"])], True, (255, 255, 255), 1, cv2.LINE_AA)
            cur = {l: pt(x) for l, x in rh["current"]["stance"].items() if "image_pt" in x}; pc = solve(cur, B, (*np.mean(list(cur.values()), 0), 0.0) if PATHM else ref, flip); F, hd = figure(cur, B, pc, flip, bend)   # on a path the body is nowhere near the video's
            paint(img, F, hd, (150, 150, 150), 2); cd = next((c for c in rh["candidates"] if not c.get("same_holds_as_current") and c["coarse_ok"]), None); cap_ = f"{h} cm" + {"top": "  TOP", "stuck": "  STUCK"}.get(rh.get("stop"), "")
            if cd:
                tg = {l: pt(x) for l, x in cd["stance"].items() if "image_pt" in x}; F2, hd2 = figure(tg, B, solve(tg, B, pc, flip), flip, bend); paint(img, F2, hd2, (255, 255, 255), 3, cd["moved"])
                for l in cd["moved"]:
                    x = cd["stance"][l]
                    if x["type"] == "hold": cv2.polylines(img, [np.int32(HP[v]["holds"][x["id"]]["poly"])], True, (0, 220, 255), 3, cv2.LINE_AA)
                cap_ += "  " + " + ".join(f"{l.upper()} > {x.get('id', 'WALL' if x['type'] == 'wall' else 'AIR')}" for l, x in ((l, cd["stance"][l]) for l in cd["moved"]))
                cap_ += "".join(f"  {l.upper()} NO REACH" for l, x in {**F, **F2}.items() if not x[3]); allp += [np.array([x[k] for x in F2.values() for k in range(3)])]
            allp += [np.array([x[k] for x in F.values() for k in range(3)])]; panels.append((img, cap_))
        P = np.concatenate(allp); x0, y0 = np.maximum(P.min(0) - 60, 0).astype(int); x1, y1 = np.minimum(P.max(0) + 60, [W, H]).astype(int); out = []
        for img, cap_ in panels:
            c = cv2.resize(img[y0:y1, x0:x1], None, fx=640 / (y1 - y0), fy=640 / (y1 - y0), interpolation=cv2.INTER_AREA)
            cv2.putText(c, cap_, (8, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 4); cv2.putText(c, cap_, (8, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA); out.append(c)
        cv2.imwrite(f"{IMGD}/{rid}.jpg", np.concatenate(out, 1)); done += 1
    print("drew", done, "->", IMGD)


def compare():
    """handoff_height.html: the candidates of handoff_h150 / handoff / handoff_h190 side by side, a row a card (picture of handoff/).
    A candidate = its moved limbs and where they land (hold id, wall near a hold, air). Prints how much the lists differ."""
    import base64, html, unicodedata
    KO = {"lh": "왼손", "rh": "오른손", "lf": "왼발", "rf": "오른발"}; HS = ("150", "172", "190")
    J = {h: {r["row_id"]: r for r in json.load(open((BASE + ("" if h == "172" else "_h" + h)) + "/candidates.json", encoding="utf-8"))["requests"]} for h in HS}
    spot = lambda x: x["id"] if x["type"] == "hold" else "허공" if x["type"] == "air" else f"벽({x['near']})"
    key = lambda c: tuple((l, spot(c["stance"][l])) for l in c["moved"])
    txt = lambda k: " + ".join(f"{KO[l]} → {s}" for l, s in k)
    rows = list(J["172"]); top1 = {h: 0 for h in HS}; ov = {h: [] for h in HS}; cards = []
    ptop, cut, tot, none = ({h: 0 for h in HS} for _ in range(4))
    for rid in rows:
        cs = {h: [c for c in J[h][rid]["candidates"] if not c.get("same_holds_as_current")] for h in HS}; r = J["172"][rid]
        ks = {h: [key(c) for c in cs[h]] for h in HS}; ps = {h: [key(c) for c in cs[h] if c["coarse_ok"]] for h in HS}
        for h in HS:
            top1[h] += ks[h][:1] == ks["172"][:1]; ov[h].append(len(set(ks[h][:5]) & set(ks["172"][:5])) / 5)
            ptop[h] += ps[h][:1] == ps["172"][:1]; cut[h] += len(ks[h]) - len(ps[h]); tot[h] += len(ks[h]); none[h] += not ps[h]
        if r["video_id"] not in SHOW: continue
        if PATHM and all(J[h][rid]["stop"] and not J[h][rid]["candidates"] and rid[-2:] != "00" and J[h][rid[:-2] + f"{int(rid[-2:]) - 1:02d}"]["stop"] for h in HS): continue   # every height stopped before
        p = pathlib.Path(IMGD) / f"{rid}.jpg"; p = p if p.exists() else pathlib.Path("handoff") / f"{rid}.jpg"; img = "data:image/jpeg;base64," + base64.b64encode(p.read_bytes()).decode() if p.exists() else ""
        END = {"top": " · <span style='color:#6fdc8c'>완등</span>", "stuck": " · <span style='color:#ff6b6b'>막힘 (통과 후보 없음)</span>"}
        col = lambda h: f"<td><b>{h} cm</b>" + (END.get(J[h][rid]["stop"], "") + "<br><small>" + ", ".join(f"{KO[l]} {html.escape(spot(x))}" for l, x in J[h][rid]["current"]["stance"].items()) + "</small>" if PATHM else "") + "<ol>" + "".join(f"<li class='{'x' if not c['coarse_ok'] else '' if key(c) in ks['172'] else 'n'}'>{html.escape(txt(key(c)))}" + ("" if c["coarse_ok"] else f" <small>({html.escape(c['coarse_why'])})</small>") + "</li>" for c in cs[h]) + "</ol></td>"
        same = len({tuple(ps[h][:1]) for h in HS}) == 1                          # the first passing candidate is the same at every height
        cards.append(("b" if same or PATHM else "a") + f"<div class=c><img src='{img}'><div class=t><h2>{html.escape(unicodedata.normalize('NFC', r['file_name']))} · {r['move_no']}번째 동작"
                     + ("" if same or PATHM else " <span style='color:#ffb454'>· 키에 따라 첫 후보가 다름</span>") + "</h2>"
                     + ("" if PATHM else "<small>현재: " + ", ".join(f"{KO[l]} {html.escape(spot(x))}" for l, x in r["current"]["stance"].items()) + "</small>") + f"<table><tr>{''.join(col(h) for h in HS)}</tr></table></div></div>")
    stat = " · ".join(f"{h} cm: 1위가 172 와 같은 줄 {top1[h]}/{len(rows)}, 5위 안 겹침 평균 {np.mean(ov[h]):.2f}" for h in ("150", "190"))
    stat += "<br>거친 물리 판정 뒤: " + " · ".join(f"{h} cm: 탈락 {cut[h]}/{tot[h]}, 통과 후보가 없는 줄 {none[h]}" + ("" if h == "172" else f", 통과한 1위가 172 와 같은 줄 {ptop[h]}/{len(rows)}") for h in HS)
    if PATHM:
        end = lambda h, v: next((f"{r['move_no'] - 1}동작 뒤 " + {"top": "완등", "stuck": "막힘"}[r["stop"]] for r in J[h].values() if r["video_id"] == v and r["stop"]), f"{STEPS}동작 안에 못 끝냄")
        stat = "<br>".join(html.escape(unicodedata.normalize("NFC", next(r["file_name"] for r in J["172"].values() if r["video_id"] == v))) + ": " + " · ".join(f"{h} cm {end(h, v)}" for h in HS) for v in dict.fromkeys(r["video_id"] for r in J["172"].values()))
    print(stat)
    pathlib.Path(BASE + ".html" if PATHM else "handoff_height.html").write_text(
        "<!doctype html><meta charset=utf-8><meta name=viewport content='width=device-width,initial-scale=1'><title>키에 따른 추천 차이</title><style>"
        "body{font:15px/1.5 system-ui,sans-serif;background:#14161a;color:#e6e6e6;margin:0;padding:16px}h1{font-size:20px}h2{font-size:17px;margin:0 0 6px}"
        ".c{display:flex;flex-wrap:wrap;gap:16px;background:#1e2127;border-radius:10px;padding:14px;margin:14px 0}.c img{width:100%;max-width:1500px;border-radius:6px;align-self:flex-start}"
        ".t{flex:1;min-width:300px}td{vertical-align:top;padding-right:18px}ol{padding-left:22px;margin:4px 0}li.n{color:#ffb454;font-weight:600}li.x{color:#777;text-decoration:line-through}li.x small{text-decoration:none;display:inline-block}small,.m{color:#9aa}</style>"
        + ("<h1>시작 자세부터 키별로 이어 간 경로 (150 / 172 / 190 cm 남자)</h1><p class=m>영상의 첫 라벨 자세에서 출발해, 동작마다 그 키에서 거친 물리 판정을 통과한 첫 후보로 옮기고 그 자세에서 다시 뽑았다. "
           "이미 지난 자세로 돌아가는 후보는 건너뛴다. 양손이 탑 홀드에 닿으면 완등, 통과 후보가 없으면 막힘. 앞을 내다보지 않는 한 걸음씩의 선택이라 실제 등반 경로와 다를 수 있다. " if PATHM else
           "<h1>같은 자세, 키 150 / 172 / 190 cm 남자의 추천</h1><p class=m>") + "영상 속 사람을 172 cm 로 보고 팔 길이만 150/172, 190/172 배로 바꿔 넣었다. 주황 = 172 cm 목록에 없는 후보. 줄 그은 회색 = 그 키로는 거친 물리 판정(닿음·균형, src/coarse_check.py)에서 탈락. "
        "그림: 회색 = 현재 자세, 흰색 = 그 키에서 거친 판정을 통과한 첫 후보로 옮긴 뒤, 노랑 = 옮긴 손발과 도착 홀드. 그림의 팔다리가 모자라면 곧게 늘여 그렸다(닿는지는 그림이 아니라 거친 판정이 본다). "
        "스켈레톤은 영상 평면에 그린 그림이지 물리 풀이가 아니다(팔다리 길이 = 영상 속 사람 x 키/172, 몸통은 실제 자세에 가장 가깝게 둠). 이미 잡은 홀드 안의 다른 지점으로 가는 후보는 뺐다. 물리 판정은 걸지 않았다. 그 키의 사람이 이 출발 자세를 잡을 수 있는지도 보지 않았다.<br>"
        + (f"{stat}</p>" if PATHM else f"전체 {len(rows)}줄: {stat}</p>") + "\n".join(c[1:] for c in sorted(cards, key=lambda c: c[0])), encoding="utf-8")   # the rows that differ first
    print("wrote", BASE + ".html" if PATHM else "handoff_height.html", len(cards), "cards")


if __name__ == "__main__":
    if sys.argv[1] == "reg":
        AL = pathlib.Path(sys.argv[2]); reg(AL, sys.argv[3] if len(sys.argv) > 3 else None)
        meta = {str(p): json.loads(str(np.load(AL / f"ortho_p{p}.npz")["meta"])) for p in (0, 1)}
        meta["xy"] = {str(h["id"]): h["wall_xy_m"] for h in json.load(open(sys.argv[3] if len(sys.argv) > 3 else AL / "holds_3d.json", encoding="utf-8"))["holds"]}
        json.dump(meta, open("aligned.json", "w", encoding="utf-8"))
    elif sys.argv[1] == "jiwon": jiwon(sys.argv[2], sys.argv[3])
    elif sys.argv[1] == "cands": cands(sys.argv[2], *sys.argv[3:4])
    elif sys.argv[1] == "page": page()
    elif sys.argv[1] == "pack": pack()
    elif sys.argv[1] == "compare": compare()
    elif sys.argv[1] == "skel": skel()
    elif sys.argv[1] == "route": route()
    else: draw()
