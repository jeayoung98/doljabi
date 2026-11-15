import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from holdseg_train import labelme_to_yolo


def test_labelme_to_yolo_normalises_and_skips_non_polygons():
    ann = {"imageWidth": 200, "imageHeight": 100, "shapes": [
        {"label": "climbing holds", "points": [[0, 0], [100, 0], [100, 50]], "shape_type": "polygon"},
        {"label": "climbing holds", "points": [[0, 0], [10, 10]], "shape_type": "rectangle"},
        {"label": "climbing holds", "points": [[0, 0], [10, 10]]},  # two points: not a polygon
        {"label": "climbing holds", "points": [[-5, 0], [250, 0], [100, 120]]},  # outside: clipped
    ]}
    lines = labelme_to_yolo(ann)
    assert lines[0] == "0 0.000000 0.000000 0.500000 0.000000 0.500000 0.500000"
    assert lines[1] == "0 0.000000 0.000000 1.000000 0.000000 0.500000 1.000000"
    assert len(lines) == 2
