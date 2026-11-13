"""Rule-based contact labels on synthetic limb tracks."""
import numpy as np
import pandas as pd

from climbexp.contacts import (contact_states, evaluate, extract_moves, hold_shapes, label_contacts,
                               label_template)
from climbexp.schema import LANDMARK_NAMES, LIMB_IDS, SKELETON_COLUMNS

S = 400.0  # stature px
HOLDS = [{"hold_id": "H1", "bbox_px": [100, 100, 140, 140], "polygon_px": [[115, 105], [135, 120], [115, 135], [105, 120]]},
         {"hold_id": "H2", "bbox_px": [300, 100, 340, 140], "polygon_px": None}]


def skeleton(track):
    """track: list of (x, y, visible) for LH per frame at 30 fps; other limbs hidden."""
    rows = []
    for f, (x, y, seen) in enumerate(track):
        for i, name in enumerate(LANDMARK_NAMES):
            on_lh = i in LIMB_IDS["LH"]
            vis = (0.9 if seen else 0.1) if on_lh else 0.0
            rows.append([f, f * 1000 / 30, i, name, x if on_lh else 600.0, y if on_lh else 600.0,
                         0, 0, 0, vis, 1, 0, 0, 0, True])
    return pd.DataFrame(rows, columns=SKELETON_COLUMNS)


def labels(table, limb="LH"):
    return table[table.limb == limb].sort_values("frame_idx").hold_id.tolist()


def test_hold_shapes_fall_back_to_box():
    ids, contours, boxes, sources = hold_shapes(HOLDS)
    assert ids == ["H1", "H2"] and sources == ["polygon", "bbox"] and len(contours[1]) == 4


def test_box_corner_is_not_contact_but_outline_is():
    # (101, 101) is inside H1's box but ~14 px outside its diamond outline (> enter = 0.02 * 400 = 8 px).
    corner = label_contacts(skeleton([(101, 101, True)] * 30), HOLDS, S)
    inside = label_contacts(skeleton([(120, 120, True)] * 30), HOLDS, S)
    assert set(labels(corner)) == {"none"}
    assert set(labels(inside)) == {"H1"}
    assert set(labels(inside, "RH")) == {"unknown"}  # hidden limb: no decision


def test_move_hidden_inference_and_min_duration():
    stay = [(120, 120, True)] * 30
    hidden = [(120, 120, False)] * 15
    travel = [(120 + 9 * k, 120, True) for k in range(1, 21)]  # 270 px/s, far above the still speed
    blip = [(320, 120, True)] * 5                            # 5 frames (< 300 ms) on H2: dropped
    away = [(320, 300, True)] * 10
    land = [(320, 120, True)] * 30
    table = label_contacts(skeleton(stay + hidden + stay + travel + blip + away + land), HOLDS, S)
    lab = labels(table)
    assert lab[:30] == ["H1"] * 30 and lab[30:45] == ["unknown"] * 15
    inferred = table[table.limb == "LH"].sort_values("frame_idx").inferred_hold.tolist()
    assert inferred[30:45] == ["H1"] * 15  # bounded by H1 on both sides
    assert "H2" not in lab[75:100] and lab[-1] == "H2"
    moves = extract_moves(table)
    lh = moves[moves.limb == "LH"]
    assert list(zip(lh.from_hold, lh.to_hold)) == [("H1", "H2")] and not lh.same_hold.any()
    states = contact_states(table)
    assert states.iloc[0].LH == "H1" and states.iloc[0].RH == "unknown"


def test_template_and_evaluation():
    table = label_contacts(skeleton([(120, 120, True)] * 30 + [(320, 300, True)] * 30), HOLDS, S)
    template = label_template(table, every_ms=500)
    assert {"frame_idx", "time_s", "LH", "RH", "LF", "RF", "note"} <= set(template.columns)
    filled = template.copy()
    filled["LH"] = np.select([filled.frame_idx < 25, filled.frame_idx > 35], ["H1", "none"], "")  # boundary left unlabelled
    filled["RH"] = "unknown"
    report = evaluate(table, filled).set_index("limb")
    assert report.loc["LH", "agreement"] == 1.0 and report.loc["LH", "contact_precision"] == 1.0
    assert np.isnan(report.loc["RH", "agreement"]) and report.loc["LF", "n_labelled"] == 0


def test_inside_a_volume_and_a_hold_picks_the_hold():
    from climbexp.contacts import gap_to_holds
    vol = {"hold_id": "V", "bbox_px": [0, 0, 400, 400], "polygon_px": [[0, 0], [400, 0], [400, 400], [0, 400]]}
    hold = {"hold_id": "H", "bbox_px": [190, 190, 210, 210], "polygon_px": [[190, 190], [210, 190], [210, 210], [190, 210]]}
    for order in ([vol, hold], [hold, vol]):
        ids, contours, boxes, _ = hold_shapes(order)
        i, gap = gap_to_holds(200, 200, contours, boxes, 50)
        assert ids[i] == "H" and gap == 0
        i, gap = gap_to_holds(100, 100, contours, boxes, 50)  # on the volume away from the hold
        assert ids[i] == "V" and gap == 0
