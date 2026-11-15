"""v2 judge: articulated body (IK, segment CM) and joint torque limits in the equilibrium LP."""
import numpy as np

from climbexp import body_model
from climbexp.statics import TYPES, Climber, Contact, equilibrium
from climbexp.synth import BODY_TYPES, judge, judge_v2

B = BODY_TYPES["standard"]
DOWN = np.array([0.0, -1.0, 0.0])
ENDS = {"LH": np.array([1.8, 2.4, 0]), "RH": np.array([2.2, 2.4, 0]), "LF": np.array([1.85, 1.3, 0]), "RF": np.array([2.15, 1.3, 0])}


def wall(pts):
    return {"overhang": 0.0, "uv": np.array(pts, float), "kind": np.array(["jug"] * len(pts)), "rot": np.zeros(len(pts))}


def test_ik_keeps_link_lengths_and_cm_is_mass_weighted():
    p = body_model.pose(B, np.array([2.0, 1.8, 0.25, 0, 0, 0, 0.3, -0.3, 0.5, -0.5]), ENDS, DOWN)
    for limb in body_model.LIMBS:
        l1, l2 = body_model.limb_lengths(B, limb)
        assert np.isclose(np.linalg.norm(p["mids"][limb] - p["roots"][limb]), l1)
        assert np.isclose(np.linalg.norm(p["ends"][limb] - p["mids"][limb]), l2)
    assert np.isclose(sum(s[0] for s in p["segments"]), 1.0, atol=1e-3)


def test_crouched_stance_passes_v2_but_not_v1():
    # Hands only 0.5 m above the feet: v1's stick figure cannot place the pelvis.
    w, s = wall([[1.8, 1.9], [2.2, 1.9], [1.85, 1.4], [2.15, 1.4]]), {"LH": 0, "RH": 1, "LF": 2, "RF": 3}
    assert judge_v2(B, w, s)["ok"] and not judge(B, w, s, np.random.default_rng(0))["ok"]


def test_out_of_reach_fails():
    w = wall([[1.8, 3.6], [2.2, 3.6], [1.85, 1.3], [2.15, 1.3]])
    assert judge_v2(B, w, {"LH": 0, "RH": 1, "LF": 2, "RF": 3})["fail"] == "reach"


def test_torque_limits_add_effort_and_huge_limits_change_nothing():
    contacts = [Contact("LH", np.array([-0.2, 0, 2.0]), TYPES["jug"]), Contact("RH", np.array([0.2, 0, 2.0]), TYPES["jug"])]
    com, c = np.array([0.0, 0.0, 1.2]), Climber(mass_kg=70)
    free = equilibrium(contacts, com, c)["t"]
    # A joint 0.3 m beside each hand that must hold the hanging force about the wall normal.
    rows = lambda limit: [{"name": f"j{k}", "contact": k, "a": np.cross([0, 1.0, 0], [0.3 * (1 - 2 * k), 0, 0]), "b": 0.0, "limit": limit}
                          for k in range(2)]
    assert np.isclose(equilibrium(contacts, com, c, torques=rows(1e9))["t"], free)
    tight = equilibrium(contacts, com, c, torques=rows(50.0))
    assert tight["t"] > free and tight["limiting"].startswith("j")
