from pathlib import Path
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from nextmove_baselines import folds_by_group, knn, rank_of  # noqa: E402
from nextmove_dataset import group_of, img_groups, limb_travel, next_moves, on_floor  # noqa: E402


def test_group_of():
    assert group_of("031_FJ1V_fbb96c7f") == group_of("Copy_of_034_SD1_a431ad9f") == "route03"
    assert group_of("20260610_151159_5cdb1adc") == group_of("VID_20260610_023401_178_x") == "20260610"
    assert group_of("2026_04_04_11_55_6bf8de92") == "20260404"
    assert group_of("IMG_0486_d5311e2d") == "IMG"
    assert group_of("ㅈㅎ3_1a2b3c4d") == "ㅈㅎ"
    assert group_of("Untitled_1a2b3c4d") == "Untitled_1a2b3c4d"
    imgs = img_groups(["IMG_7062_a", "IMG_7092_b", "IMG_7075_c", "IMG_7104_d", "IMG_7202_e", "IMG_0486_f", "20250501_x"])
    assert imgs == {"IMG_7062_a": "IMG7062", "IMG_7075_c": "IMG7062", "IMG_7092_b": "IMG7062",
                    "IMG_7104_d": "IMG7062", "IMG_7202_e": "IMG7202", "IMG_0486_f": "IMG486"}
    assert group_of("IMG_7104_d", imgs) == "IMG7062"


def test_next_moves_picks_first_unlanded():
    moves = pd.DataFrame({"contact_ms": [100.0, 500.0]})
    assert next_moves(moves, np.array([0.0, 100.0, 300.0, 600.0])).tolist() == [0, 1, 1, -1]


def test_limb_travel():
    xy = np.zeros((3, 5, 2)); xy[2, 1] = [0.3, 0.4]  # RH moves 0.5 between frames 10 and 12
    moves = pd.DataFrame({"limb": ["RH", "LH"], "release_frame": [10, 10], "contact_frame": [12, 12]})
    assert np.allclose(limb_travel(moves, xy, np.array([10, 11, 12])), [0.5, 0.0])


def test_on_floor():
    times = np.arange(5) * 500.0
    xy = np.zeros((5, 5, 2)); xy[:, 2:4, 1] = [[1, 1], [1, 1], [1, 1], [0.5, 1], [1, 1]]  # LF lifted at frame 3
    state = np.zeros((5, 4)); state[4, 3] = 1  # RF on a hold at frame 4
    assert on_floor(xy, state, times).tolist() == [True, True, True, False, False]


def test_folds_keep_groups_whole():
    groups = np.array(list("aaaabbbccd"))
    fold = folds_by_group(groups, 3)
    assert all(len(set(fold[groups == g])) == 1 for g in set(groups))
    assert len(set(fold)) == 3


def test_candidate_features():
    from nextmove_holdmodel import candidate_features
    pos = np.zeros((5, 2)); pos[1] = [1.0, 1.0]  # RH at (1, 1) image px
    holds = {"A": [1.0, 0.5, 0.1, 0.2, 0.9], "B": [2.0, 2.0, 0.1, 0.1, 0.5], "C": [0, 0, 1, 1, 1]}
    ids, f = candidate_features(pos, pos, 1, np.ones(4), np.array(["C", "none", "B", "unknown"]), holds, "C")
    assert ids == ["A", "B"] and f.shape == (2, 25)
    assert np.allclose(f[0, 2:4], [0.0, 0.5])  # A seen from RH: straight up 0.5
    assert np.isclose(f[0, 10], 0.5) and f[1, 14] == 1 and f[0, 14] == 0  # distance; B is taken by LF


def test_high_point_ignores_spike():
    from nextmove_failure import LABEL, high_point_ms
    y = np.r_[np.linspace(100, 10, 50), np.linspace(10, 100, 50)]
    y[80] = -500  # one-frame tracking spike
    com = pd.DataFrame({"timestamp_ms": np.arange(100) * 10.0, "com_y_px": y})
    assert abs(high_point_ms(com) - 495) <= 75  # apex, not the spike at 800 (median blurs by half a window)
    assert LABEL.match("036_FJ1V_353d7151").groups() == ("03", "F", "V") and not LABEL.match("IMG_0486_d5311e2d")


def test_reach_target_and_drop():
    from nextmove_reach import FALL_DROP, drop_frame, estimate_target
    path = np.array([[0, 0], [0.1, -0.1], [0.3, -0.3], [0.25, -0.25], [np.nan, np.nan]])  # reach up-right, sag back
    centres = {"from": [0, 0], "A": [0.32, -0.3], "B": [0.1, -0.4]}
    assert estimate_target(path, 0, 4, centres, "from") == ("A", 2)
    times = np.arange(40) * 100.0
    cm = np.r_[np.full(20, 1.0), np.full(20, 1.0 + 2 * FALL_DROP)]  # drops at frame 20
    assert drop_frame(times, cm, high_ms=500, window=1) == 20


def test_manual_reach_reads_label():
    from nextmove_reach import manual_reaches
    k = {"times": np.arange(10) * 100.0,
         "held": pd.DataFrame({"LH": ["H1"] * 10, "RH": ["H2"] * 5 + ["none"] * 5, "LF": ["H3"] * 10, "RF": ["H4"] * 10})}
    labels = pd.DataFrame({"video": ["v", "w"], "fail_time_s": ["0.51", "0.1"], "limb": [" rh", "LH"], "target_hold": ["H9 ", "H1"]})
    (r,) = manual_reaches("v", k, labels)
    assert (r["release"], r["limb"], r["from_hold"], r["target_hold"]) == (5, 1, "H2", "H9")


def test_colour_features():
    from nextmove_holdmodel import colour_features
    lab = {"A": [100, 0, 0], "B": [100, 3, 4], "L": [100, 0, 0]}
    f = colour_features(lab, ["A", "B", "X"], ["L"], ["missing"])
    assert f.shape == (3, 8) and f[:, 3].tolist() == [1, 1, 0]
    assert np.allclose(f[:, 4], [0, -5, 0]) and (f[:, 5] == 1).all()  # distance to the left hold; X unknown -> 0
    assert (f[:, 6:] == 0).all()  # no other held hold has a colour


def test_joint_training_set():
    from nextmove_holdmodel import training_set
    pos = np.zeros((1, 8, 5, 2)); pos[0, :, :4] = [[0, 0], [1, 0], [0, 1], [1, 1]]
    d = {"n_past": 2, "pos": pos, "video": np.array(["v"]), "move_limb": np.array([1]), "contact": np.ones((1, 4)),
         "hold_now": np.array([["A", "B", "C", "none"]]), "move_from": np.array(["B"]), "move_to": np.array(["A"])}
    holds = {"v": {h: [0, 0, 0.1, 0.1, 1] for h in "ABC"}}
    cand, feats, target = training_set(d, holds, [0], joint=True)
    assert cand[0] == [(l, h) for l in range(4) for h in "ABC"]  # no exclusion: it would mark the true limb
    assert cand[0][target[0]] == (1, "A") and feats[0].shape == (12, 25)
    lab = {"v": {"A": [50, 0, 0], "B": [50, 0, 0], "C": [50, 0, 0]}}
    f = training_set(d, holds, [0], lab, joint=True)[1][0]
    assert (f[[0, 3, 6], 30] == [1, 1, 1]).all() and f[9, 30] == 0  # left-hold flag from hold_now, not move_from
    cand, _, target = training_set(d, holds, [0], joint=True, exclude_own=True)  # LH on A, RH on B, LF on C
    assert cand[0] == [(0, "B"), (0, "C"), (1, "A"), (1, "C"), (2, "A"), (2, "B"), (3, "A"), (3, "B"), (3, "C")]
    assert target == [2]
    d["move_to"] = np.array(["B"])  # RH "moves" to the hold it is on: not a candidate
    assert training_set(d, holds, [0], joint=True, exclude_own=True)[2] == [-1]


def test_factor_parts():
    from nextmove_factor import joint_rank, limb_features
    d = {"n_past": 2, "pos": np.zeros((2, 8, 5, 2)), "contact": np.ones((2, 4)),
         "hold_now": np.array([["A", "none", "unknown", "B"]] * 2)}
    d["pos"][:, 2, 1] = [0.0, -1.0]  # RH one stature above the CM at t (image y down)
    x, body = limb_features(d, [0, 1])
    assert x.shape == (2, 4, 16 + body.shape[1]) and np.allclose(x[0, 1, 4:10], [0, 0, 0, 0, 0, 1])
    assert x[0, :, 13:16].tolist() == [[1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 0, 0]]  # hold status
    lp_limb = np.log([[0.5, 0.5, 1e-9, 1e-9]])
    lp_hold = [np.log([[0.9, 0.1]]), np.log([[0.6, 0.4]]), np.log([[0.5, 0.5]]), np.log([[0.5, 0.5]])]
    assert joint_rank(lp_limb, lp_hold, np.array([1]), np.array([1])).tolist() == [3]  # 0.45, 0.30 beat 0.20
    assert joint_rank(lp_limb, lp_hold, np.array([1]), np.array([-1])).tolist() == [9]  # target excluded: a miss


def test_motion_anchor_ignores_camera_drift():
    from nextmove_motion import motion_at
    times = np.arange(101) * 10.0
    xy = np.zeros((101, 5, 2)); xy[:, 4, 0] = times / 1000  # CM moves right 1 stature/s, LH stays on hold A
    xy += (times / 1000 * 0.5)[:, None, None]  # registration drift moves every point 0.5 stature/s along x and y
    state = np.zeros((101, 4)); state[:, 0] = 1
    held = np.full((101, 4), "none"); held[:, 0] = "A"
    m = motion_at(times, xy, state, held, np.array([100]))
    assert np.allclose(m["cm_vel"][0], [[1.5, -0.5]] * 3) and np.allclose(m["limb_vel"][0, 0], [[0.5, -0.5]] * 3)
    assert np.allclose(m["anchor_vel"][0], [[1.0, 0.0]] * 2) and m["anchor_ok"][0].tolist() == [1, 1]
    assert np.allclose(m["cm_acc"][0], 0, atol=1e-6) and m["limb_ok"][0].tolist() == [1, 1, 1, 1]


def test_holdeval_picks_least_covering_frame():
    from holdeval_kit import climber_boxes, pick_frame
    sk = pd.DataFrame({"frame_idx": [0, 0, 1, 1, 2], "timestamp_ms": [0, 0, 500, 500, 1000],
                       "x_px": [0, 10, 50, 60, np.nan], "y_px": [0, 10, 50, 60, np.nan]})
    boxes = climber_boxes(sk, 1.0)
    assert boxes.index.tolist() == [0, 1] and boxes.loc[0, ["x0", "x1"]].tolist() == [-1, 11]  # frame 2: no pose
    centres = np.array([[5.0, 5.0], [6.0, 6.0], [55.0, 55.0]])
    assert pick_frame(boxes, centres) == (1, 1)  # frame 0 covers two holds


def test_body_parts():
    from nextmove_body import pose_parts
    p = np.zeros((1, 33, 2)); w = np.zeros((1, 33, 3))
    p[0, 0] = [1.0, 0.0]; p[0, [7, 8]] = [[0.0, 0.1], [0.0, -0.1]]  # nose right of the ears: looking right
    p[0, [11, 13, 15]] = [[0, 0], [0.3, 0], [0.6, 0]]  # left arm straight out, reach 0.6
    p[0, [12, 14, 16]] = [[0, 0], [0.3, 0], [0.3, 0.3]]  # right elbow at 90 degrees
    head_dir, head_len, _, _, _, _, cos, reach = pose_parts(p, w)
    assert np.allclose(head_dir, [[1, 0]]) and np.isclose(head_len[0], 1)
    assert np.allclose(cos[0, :2], [-1, 0]) and np.isclose(reach[0, 0], 0.6)


def test_depth_lift():
    from nextmove_depth import lift
    r = np.ones((10, 10)); px = np.array([[40.0, 40.0], [60.0, 40.0]])  # fronto-parallel wall, image centre (40, 40)
    X = lift(px, r, 100.0, 40.0, 40.0, 20.0, 8)
    assert np.allclose(X[1] - X[0], [1, 0, 0])  # 20 px at the median depth = 1 stature, no depth offset
    r[5, 7] = 2.0  # the second point twice as far: x doubles, z gains f / stature
    X = lift(px, r, 100.0, 40.0, 40.0, 20.0, 8)
    assert np.allclose(X[1], [2, 0, 10])


def test_knn_and_rank():
    train = np.array([[0.0], [1.0], [5.0]])
    assert sorted(knn(train, np.array([[0.9]]), 2)[0]) == [0, 1]
    assert rank_of(np.zeros(2), {"a": [3, 0], "b": [1, 0], "c": [2, 0]}, "c") == 2


def test_mirror_limb_rows():
    from nextmove_factor import limb_features, mirror_limb_rows
    rng = np.random.default_rng(0)
    pos = rng.normal(size=(2, 3, 5, 2))
    d = {"n_past": 2, "pos": pos, "contact": rng.random((2, 4)), "hold_now": np.array([["a", "none", "b", "unknown"]] * 2)}
    flip = pos[:, :, [1, 0, 3, 2, 4]] * [-1, 1]  # the same scene seen in a mirror, limbs renamed
    md = d | {"pos": flip, "contact": d["contact"][:, [1, 0, 3, 2]], "hold_now": d["hold_now"][:, [1, 0, 3, 2]]}
    x = limb_features(d, [0, 1])[0]
    assert np.allclose(mirror_limb_rows(x), limb_features(md, [0, 1])[0])
    assert np.allclose(mirror_limb_rows(mirror_limb_rows(x)), x)


def test_nexttraj_swap():
    from nexttraj import SWAP, mirror
    from nextpose import JOINTS
    pair = {11: 12, 13: 14, 15: 16, 23: 24, 25: 26, 27: 28, 31: 32}
    pair |= {b: a for a, b in pair.items()} | {0: 0}
    assert [JOINTS[i] for i in SWAP] == [pair[j] for j in JOINTS]
    P = np.random.default_rng(0).normal(size=(3, len(JOINTS), 2))
    assert np.allclose(mirror(mirror(P)), P)


def test_nexttraj_active_window():
    from nexttraj import active_window, resample
    from nextpose import END, JOINTS
    J = len(JOINTS)
    cur, nxt = np.zeros((J, 2)), np.zeros((J, 2))
    e = END[0]
    nxt[e] = [0, 0.5]
    G = np.zeros((20, J, 2))
    G[8:, e, 1] = np.linspace(0, 0.5, 6).tolist() + [0.5] * 6  # waits 8 frames, moves over 6, rests 6
    s, t = active_window(G, cur, nxt, e)
    assert 8 <= s <= 9 and 12 <= t <= 13
    assert np.allclose(resample(np.arange(9.0)[:, None, None], np.array([0.1, 0.5, 0.9]))[:, 0, 0], [0, 4, 8])


def test_same_colour():
    import cv2
    from route_plan import same_colour
    lab = lambda bgr: cv2.cvtColor(np.uint8([[bgr]]), cv2.COLOR_BGR2LAB)[0, 0].astype(float)
    assert same_colour(lab([180, 60, 230]), lab([90, 30, 115]))  # pink, lit and in shade
    assert not same_colour(lab([40, 40, 220]), lab([40, 200, 40]))  # red vs green
    assert not same_colour(lab([20, 20, 20]), lab([235, 235, 235]))  # black vs white
    assert same_colour(lab([30, 30, 30]), lab([60, 60, 60]))  # black, chalked
    assert not same_colour(lab([40, 40, 220]), lab([128, 128, 128]))  # red vs grey


def test_layered_dp():
    from route_plan import layered
    # chain a-b-c-top on one hand: the 3-move plan exists, a 1-move jump only via a dear edge
    edges = {("a", "x"): [(1.0, ("b", "x")), (10.0, ("T", "x"))], ("b", "x"): [(1.0, ("c", "x"))], ("c", "x"): [(1.0, ("T", "x"))]}
    best = layered(("a", "x"), "T", lambda s: edges.get(s, []), 5)
    assert set(best) == {1, 3} and [s[0] for s in best[3][1]] == ["a", "b", "c", "T"] and best[3][0] == 3.0
    assert len(best[1][1]) == 2 and best[1][0] == 10.0
    # cheap a<->b shuffle pads n: allowed by default, banned with no_return (only the dear 3-move plan a-b-c-T is left)
    edges[("b", "x")] = [(0.1, ("a", "x")), (5.0, ("c", "x"))]
    best = layered(("a", "x"), "T", lambda s: edges.get(s, []), 5)
    assert [s[0] for s in best[5][1]] == ["a", "b", "a", "b", "c", "T"]
    best = layered(("a", "x"), "T", lambda s: edges.get(s, []), 5, no_return=True)
    assert set(best) == {1, 3} and best[3][0] == 7.0


def test_route_feet_helpers():
    from route_feet import FREE, Wall, edit, feet_between
    assert edit(["a", "b", "c"], ["a", "c"]) == 1 / 3 and edit([], []) == 0.0
    assert feet_between([("LH", 1), ("LF", 2), ("RF", 3), ("RH", 4), ("RH", 5)]) == [2, 0]
    hv = {"A": [0.0, -1.0, 0.1, 0.1, 0.9], "B": [0.3, -1.0, 0.1, 0.1, 0.9], "C": [0.1, 0.0, 0.1, 0.1, 0.9], "D": [0.2, -1.5, 0.1, 0.1, 0.9]}
    w = Wall(hv, {})
    s = (0, 1, 2, FREE)
    r = w.b_rows(s)
    assert r.shape == (4, 4, 25) and r[3, 0, 7] == 1.0  # RF is FREE
    assert np.allclose(w.pos(s)[3], w.xy[[0, 1]].mean(0) - (0, 1.1))
    assert w.foot_rows((0, 1), 3, (2, FREE)).shape == (2, 5, 19)


def test_b_score():
    from route_feet import b_score
    p = np.log(np.array([0.3, 0.1, 0.1, 0.05, 0.05, 0.4]))  # limb 0: 2 holds, limb 2: 4 holds
    limb = np.array([0, 0, 2, 2, 2, 2])
    s = b_score(p, limb, "limbnorm", 0.0)
    assert np.isclose(s[0], np.log(0.4)) and np.isclose(s[5], np.log(0.6))  # best hold of a limb scores log p(limb)
    assert np.allclose(b_score(p, limb, "joint", 1.0), p + np.array([0, 0, 1, 1, 1, 1]))


def test_route_holds_drops_odd_reference():
    import cv2
    from route_plan import route_holds
    lab = lambda bgr: cv2.cvtColor(np.uint8([[bgr]]), cv2.COLOR_BGR2LAB)[0, 0].astype(float).tolist()
    col = {"s1": lab([60, 60, 200]), "s2": lab([150, 150, 150]), "top": lab([50, 50, 210]),  # red, grey (washed out), red
           "red": lab([45, 45, 190]), "black": lab([40, 40, 40]), "white": lab([170, 170, 170])}
    hv = {h: [0.0, 0.0, 0.1, 0.1, 0.9] for h in col}
    assert set(route_holds(hv, col, ("s1", "s2"), "top")) == {"s1", "s2", "top", "red"}


def test_auc():
    from route_feet import auc
    assert auc(np.array([3.0, 2.0, 1.0]), np.array([True, False, False])) == 1.0
    assert auc(np.array([1.0, 1.0]), np.array([True, False])) == 0.5
    assert np.isnan(auc(np.array([1.0, 2.0]), np.array([False, False])))


def test_route_takes_volumes_carrying_route_holds():
    from route_plan import route_holds
    red, grey, green = [120, 190, 170], [128, 128, 128], [150, 90, 150]
    hv = {k: None for k in ("r1", "r2", "v1", "v2", "g")}
    col = {"r1": red, "r2": red, "v1": grey, "v2": grey, "g": green}
    vols = {"v1": {"r2"}, "v2": {"g"}}  # v1 carries a route hold, v2 another colour's
    assert set(route_holds(hv, col, ("r1", "r1"), "r2", volumes=vols)) == {"r1", "r2", "v1"}
    assert set(route_holds(hv, col, ("r1", "r1"), "r2")) == {"r1", "r2"}


def test_volumes_are_outlines_carrying_holds():
    from route_plan import carried
    box = lambda x0, y0, x1, y1: [[x0, y0], [x1, y0], [x1, y1], [x0, y1]]
    shift = lambda p, dx: [[x + dx, y] for x, y in p]
    vol = [[0, 0], [40, 0], [40, 20], [60, 20], [60, 0], [100, 0], [100, 100], [0, 100]]  # bitten by the edge hold
    crescent = shift([[0, 0], [100, 0], [100, 30], [30, 30], [30, 70], [100, 70], [100, 100], [0, 100]], 300)
    hs = [{"hold_id": k, "polygon_px": p} for k, p in {
        "V": vol, "edge": box(40, -5, 60, 20), "in": box(70, 70, 80, 80), "piece": box(10, 60, 25, 75),
        "beside": box(100, 40, 115, 60), "C": crescent, "hollow": shift(box(30, 40, 42, 60), 300),
        "small": box(500, 0, 520, 20), "tiny": box(505, 5, 510, 10)}.items()]
    # the edge hold fills the notch it cuts; a hold in a big hold's hollow or beside a volume is not on it
    assert carried(hs) == {"V": {"edge", "in", "piece"}}  # 'small' carries 'tiny' but is under VOL_MIN x median
    import route_plan
    floor, route_plan.VOL_MIN = route_plan.VOL_MIN, 0.0
    assert carried(hs)["small"] == {"tiny"}
    route_plan.VOL_MIN = floor


def test_scorer_default_is_first_version():
    """--hp leaves the default MLP exactly as the first version (64-64, dropout after the first layer)."""
    from torch import nn
    from nextmove_holdmodel import scorer
    old = nn.Sequential(nn.Linear(25, 64), nn.ReLU(), nn.Dropout(0.1), nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, 1))
    assert str(scorer(25, False)) == str(old)
