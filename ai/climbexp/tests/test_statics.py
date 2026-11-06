"""Common-sense cases for the typed-hold quasi-static equilibrium."""
import numpy as np
import pytest

from climbexp.statics import TYPES, Climber, Contact, equilibrium

C = Climber(mass_kg=70)


def hands(kind, rot=0.0, y=0.0):
    return [Contact("LH", np.array([-0.2, y, 2.0]), TYPES[kind], rot), Contact("RH", np.array([0.2, y, 2.0]), TYPES[kind], rot)]


def feet(kind="foot_chip", z=0.6, y=0.0):
    return [Contact("LF", np.array([-0.2, y, z]), TYPES[kind]), Contact("RF", np.array([0.2, y, z]), TYPES[kind])]


HANG = np.array([0.0, 0.0, 1.2])      # hanging only: a rigid body swings until the CM is right below the hands
STAND = np.array([0.0, 0.25, 1.3])    # CM between hands and feet


def test_two_jugs_hanging_is_fine():
    r = equilibrium(hands("jug"), HANG, C)
    assert r["feasible"] and r["t"] < 1


def test_slopers_need_hips_in_jugs_do_not():
    close = np.array([0.0, 0.05, 1.3])  # hips close to the wall
    far = np.array([0.0, 0.35, 1.3])    # hips far from the wall: slopers cannot pull the body in
    assert equilibrium(hands("sloper") + feet(), close, C)["feasible"]
    assert not equilibrium(hands("sloper") + feet(), far, C)["feasible"]
    assert equilibrium(hands("jug") + feet(), far, C)["feasible"]  # jugs can


def test_sidepull_crimps_without_feet_fail():
    # Crimps turned 90 degrees in the wall plane give sideways force only.
    assert not equilibrium(hands("crimp", rot=90), HANG, C)["feasible"]
    assert not equilibrium(hands("crimp", rot=-90), HANG, C)["feasible"]


def test_opposing_sidepulls_with_feet_work():
    contacts = [Contact("LH", np.array([-0.3, 0, 1.9]), TYPES["jug"], 90),
                Contact("RH", np.array([0.3, 0, 1.9]), TYPES["jug"], -90)] + feet()
    assert equilibrium(contacts, STAND, C)["feasible"]


def test_crimp_cap_scales_with_finger_strength():
    weak, strong = Climber(finger_strength=0.6), Climber(finger_strength=1.5)
    assert not equilibrium(hands("crimp"), HANG, weak)["feasible"]   # 2 x 0.36 BW < 1 BW
    r = equilibrium(hands("crimp"), HANG, strong)
    assert r["feasible"] and r["limiting"] in ("LH", "RH")


def test_pocket_holds_less_than_crimp():
    strong = Climber(finger_strength=1.5)
    assert equilibrium(hands("pocket"), HANG, strong)["t"] > equilibrium(hands("crimp"), HANG, strong)["t"]


def test_more_support_means_less_effort():
    hang = equilibrium(hands("jug"), HANG, C)["t"]
    with_feet = equilibrium(hands("jug") + feet(), STAND, C)["t"]
    assert with_feet < hang


def test_smear_needs_hands_and_overhang_is_harder():
    smear_only = [Contact("LF", np.array([-0.2, 0, 0.6]), TYPES["smear"]), Contact("RF", np.array([0.2, 0, 0.6]), TYPES["smear"])]
    assert not equilibrium(smear_only, STAND, C)["feasible"]
    vertical = equilibrium(hands("jug") + feet(), STAND, C, overhang_deg=0)["t"]
    steep = equilibrium(hands("jug") + feet(), STAND, C, overhang_deg=40)["t"]
    assert steep > vertical


def test_foot_only_hold_rejects_hands():
    with pytest.raises(ValueError):
        equilibrium(hands("smear"), HANG, C)
