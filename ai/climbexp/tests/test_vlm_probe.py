"""Unknown-run context table of scripts/vlm_probe.py."""
from pathlib import Path
import sys

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from vlm_probe import category, held_rows, sample_contacts, unknown_rows  # noqa: E402


def test_category():
    assert category(None, "H1") == "edge"
    assert category("H1", "H1") == "same_hold"
    assert category("H1", "H2") == "diff_hold"
    assert category("H1", "none") == "hold_none"
    assert category("none", "none") == "none_both"


def test_unknown_rows():
    lab = ["unknown", "H1", "unknown", "unknown", "H2", "none", "unknown", "none"]
    g = pd.DataFrame({"frame_idx": range(len(lab)), "timestamp_ms": [100.0 * i for i in range(len(lab))], "hold_id": lab,
                      "nearest_hold": ["H9" if x != "unknown" else None for x in lab], "gap_stature": 0.01, "speed_stature_s": 0.1})
    rows = unknown_rows(g.sample(frac=1, random_state=0), "v", "LH")  # input order must not matter
    assert [(r["start_frame"], r["end_frame"], r["category"]) for r in rows] == [(0, 0, "edge"), (2, 3, "diff_hold"), (6, 6, "none_both")]
    assert rows[1]["dur_ms"] == 100.0 and rows[1]["prev_nearest"] == "H9" and rows[0]["prev_nearest"] is None
    assert (rows[1]["before_frame"], rows[1]["mid_frame"], rows[1]["after_frame"]) == (1, 2, 4)
    assert (rows[0]["before_frame"], rows[0]["after_frame"]) == (0, 1)  # video start: no frame before


def test_controls_and_sampling():
    lab = ["H1"] * 4 + ["none", "H2", "unknown"]  # H1 lasts 300 ms, H2 only one frame
    g = pd.DataFrame({"frame_idx": range(len(lab)), "timestamp_ms": [100.0 * i for i in range(len(lab))], "hold_id": lab})
    ctrl = held_rows(g, "v", "RH")
    assert [(r["start_frame"], r["end_frame"], r["prev"], r["category"]) for r in ctrl] == [(0, 3, "H1", "control")]
    assert (ctrl[0]["before_frame"], ctrl[0]["mid_frame"], ctrl[0]["after_frame"]) == (0, 1, 4)
    runs = pd.DataFrame({"category": ["hold_none"] * 3 + ["none_both"] * 5 + ["edge"] * 2 + ["same_hold"]})
    s = sample_contacts(runs, pd.DataFrame({"category": ["control"] * 9}), n_none_both=2, n_edge=5, n_controls=4, seed=0)
    assert s.category.value_counts().to_dict() == {"hold_none": 3, "none_both": 2, "edge": 2, "control": 4}
