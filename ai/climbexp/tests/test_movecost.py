from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from movecost import BODY, relaxed_equilibrium  # noqa: E402

from climbexp.statics import TYPES, Climber, Contact  # noqa: E402


def test_relaxed_equilibrium_balances_three_points_and_reports_two_point_imbalance():
    climber = Climber(mass_kg=BODY.mass, hand_cap_bw=10.0)
    hands = [Contact("LH", np.array([-0.3, 0.0, 2.0]), TYPES["jug"]), Contact("RH", np.array([0.3, 0.0, 2.0]), TYPES["jug"])]
    foot = Contact("LF", np.array([0.0, 0.0, 0.8]), TYPES["foot_chip"])
    three = relaxed_equilibrium(hands + [foot], np.array([0.0, 0.25, 1.2]), climber, [])
    assert three["imbalance"] < 1e-6
    # Hanging from two hands with the CM out in front of the wall: no static balance, the leftover moment is reported.
    two = relaxed_equilibrium(hands, np.array([0.0, 0.25, 1.2]), climber, [])
    assert two["imbalance"] > 1.0
