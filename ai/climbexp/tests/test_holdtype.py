import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from types import SimpleNamespace

import torch

from holdft_kit import mask_polygons, overlaps_eval, recording_date


def test_mask_polygons_keeps_largest_piece_and_scales():
    m = torch.zeros(1, 50, 100)
    m[0, 5:10, 5:10] = 1  # small piece
    m[0, 20:40, 50:90] = 1  # large piece
    r = SimpleNamespace(masks=SimpleNamespace(data=m), orig_shape=(100, 200))
    (p,) = mask_polygons(r)
    np.testing.assert_allclose([p.min(0), p.max(0)], [[100, 40], [178, 78]])
from holdtype_preview import box_iou
from holdtype_train import GREY, crop_hold, label_polygons


def test_box_iou():
    a = np.array([[0, 0, 10, 10], [20, 20, 30, 30]], float)
    b = np.array([[5, 0, 15, 10]], float)
    np.testing.assert_allclose(box_iou(a, b), [[50 / 150], [0]])


def test_holdft_skips_eval_walls():
    groups = {"20260531", "IMG", "route03"}
    assert recording_date("VID_20260531_032504_045_659ad9fa") == "20260531"
    assert recording_date("2026_04_04_11_56__5__b0eccfbf") == "20260404"
    assert overlaps_eval("20260531_160627_abcd1234", groups)
    assert overlaps_eval("011_FJ0_6f04ecc8", groups)
    assert overlaps_eval("Copy_of_054_FJ0_35496a37", groups)
    assert not overlaps_eval("KakaoTalk_20261101_155135288_98944029", groups)
    assert overlaps_eval("IMG_0486_d5311e2d", groups)
    assert not overlaps_eval("IMG_7410_eabbd365", groups)
    assert not overlaps_eval("20261014_200202_61c5a0fa", groups)


def test_crop_hold_pads_and_greys_outside():
    img = np.full((100, 200, 3), 50, np.uint8)
    poly = np.array([[40, 20], [80, 20], [80, 60], [40, 60]], float)  # 40 px square
    out = crop_hold(img, poly, pad=0.25)  # 10 px context each side
    assert out.shape[:2] == (61, 61)
    assert (out[30, 30] == 50).all() and (out[2, 2] == GREY).all()


def test_crop_hold_clips_at_border():
    img = np.zeros((50, 50, 3), np.uint8)
    out = crop_hold(img, np.array([[0, 0], [20, 0], [20, 20]], float), pad=0.5)
    assert out.shape[:2] == (31, 31)


def test_label_polygons_box_line_and_polygon():
    polys = label_polygons("5 0.5 0.5 0.2 0.4\n1 0 0 0.5 0 0.5 0.5\n", 100, 50)
    assert [c for c, _ in polys] == [5, 1]
    np.testing.assert_allclose(polys[0][1], [[40, 15], [60, 15], [60, 35], [40, 35]])
    np.testing.assert_allclose(polys[1][1], [[0, 0], [50, 0], [50, 25]])
