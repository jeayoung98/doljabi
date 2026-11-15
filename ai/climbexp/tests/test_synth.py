"""Synthetic data: reproducible across processes, paired across bodies, columns train_synth needs."""
from dataclasses import replace
import json
import os
import subprocess
import sys

import numpy as np
import pytest

from climbexp.schema import HoldType
from climbexp.statics import TYPES
from climbexp.synth import BODY_TYPES, LIMBS, WALL_KINDS, judge, random_body, random_start, random_wall, scenario_rows

TWO = {n: BODY_TYPES[n] for n in ("standard", "short")}
SNIPPET = ("import json; from climbexp.synth import BODY_TYPES, scenario_rows; "
           "b = {n: BODY_TYPES[n] for n in ('standard', 'short')}; "
           "print(json.dumps([(r['body'], r['move_id'], bool(r['ok'])) for r in scenario_rows(0, b)]))")


@pytest.fixture(scope="module")
def rows():
    r = scenario_rows(0, TWO)
    assert r, "seed 0 should give a holdable start"
    return r


def test_same_rows_in_other_processes(rows):
    # Seeds once came from hash(name), which Python salts per process: data changed run to run.
    want = [[r["body"], r["move_id"], bool(r["ok"])] for r in rows]
    for salt in ("1", "2"):
        env = {**os.environ, "PYTHONHASHSEED": salt, "PYTHONPATH": os.path.join(os.path.dirname(__file__), "..", "src")}
        out = subprocess.run([sys.executable, "-c", SNIPPET], env=env, capture_output=True, text=True, check=True)
        assert json.loads(out.stdout) == want


def test_paired_rows_differ_only_in_body(rows):
    by_move = {}
    for r in rows:
        by_move.setdefault(r["move_id"], []).append(r)
    shared = ["limb", "overhang", "T_u", "T_v", "T_kind", "T_rot"] + [f"{l}_{c}" for l in LIMBS for c in ("u", "v", "kind", "rot")]
    for group in by_move.values():
        assert sorted(r["body"] for r in group) == sorted(TWO)
        for c in shared:
            assert len({str(r[c]) for r in group}) == 1, c


def test_columns_and_effort(rows):
    for r in rows:
        assert {"scenario_id", "move_id", "ok", "start_ok", "fail", "effort"} <= r.keys()
        assert all(f"body_{k}" in r for k in ("height", "ape", "mass", "finger_kg", "arm_kg", "hip_flex_deg", "hip_abd_deg", "hip_wall_min"))
        assert r["ok"] == (r["start_ok"] and r["during_ok"] and r["after_ok"])
        assert np.isfinite(r["effort"]) == bool(r["ok"])


def test_rep_keeps_wall_and_moves(rows):
    again = scenario_rows(0, TWO, rep=1)
    key = lambda rs: [(r["body"], r["move_id"], r["limb"], r["T_u"], r["T_v"]) for r in rs]
    assert key(again) == key(rows)


def test_mass_costs_at_equal_strength():
    # v1 caps were in body weights, so mass cancelled out and 65 kg vs 120 kg judged identically.
    light = BODY_TYPES["standard"]
    rs = scenario_rows(0, {"standard": light, "heavy": replace(light, name="heavy", mass=120.0)})
    a = [r for r in rs if r["body"] == "standard"]
    b = [r for r in rs if r["body"] == "heavy"]
    # Same poses (shared samples) with a weaker grip relative to weight: never easier, sometimes harder.
    assert all(rb["ok"] <= ra["ok"] and rb["effort_after"] >= ra["effort_after"] for ra, rb in zip(a, b))
    assert any(np.isfinite(ra["effort_after"]) and rb["effort_after"] > ra["effort_after"] for ra, rb in zip(a, b))


def test_random_bodies_per_scenario():
    rs = scenario_rows(0, n_bodies=2)
    names = sorted({r["body"] for r in rs})
    assert names == ["0_0", "0_1"]
    params = lambda rs: sorted({(r["body"], r["body_height"], r["body_finger_kg"]) for r in rs})
    assert params(scenario_rows(0, n_bodies=2, rep=1)) == params(rs)  # rep redraws poses, not bodies


def test_wall_kinds_match_the_hold_classifier_schema():
    assert set(WALL_KINDS) == set(HoldType) - {"foot_chip", "unknown"}
    assert set(WALL_KINDS) <= set(TYPES) and abs(sum(WALL_KINDS.values()) - 1) < 1e-9


def test_feet_on_volumes_follow_the_face():
    # Jugs for hands, two footholds below. Feet treat a rotated crimp as a foot chip, but a volume
    # face turned upside down (180 deg) cannot be stood on.
    uv = np.array([[1.8, 2.4], [2.2, 2.4], [1.85, 1.3], [2.15, 1.3]])
    stance = {"LH": 0, "RH": 1, "LF": 2, "RF": 3}

    def run(foot_kind, foot_rot):
        wall = {"overhang": 0.0, "uv": uv, "kind": np.array(["jug", "jug", foot_kind, foot_kind]),
                "rot": np.array([0.0, 0.0, foot_rot, foot_rot])}
        return judge(BODY_TYPES["standard"], wall, stance, np.random.default_rng(0))

    up, down = run("volume", 0.0), run("volume", 180.0)
    assert up["ok"] and run("crimp", 180.0)["t"] == run("crimp", 0.0)["t"]
    assert down["t"] > up["t"]


def test_starts_cover_compact_and_matched_stances():
    # v1.2 starts had hands 0.8-1.6 m above feet; real video stances are mostly 0.3-1.0 m, sometimes matched.
    rng = np.random.default_rng(0)
    gaps, matched = [], 0
    for _ in range(300):
        wall = random_wall(rng)
        s = random_start(rng, wall)
        if s is None:
            continue
        uv = wall["uv"]
        gaps.append(uv[[s["LH"], s["RH"]], 1].mean() - uv[[s["LF"], s["RF"]], 1].mean())
        matched += s["LH"] == s["RH"] or s["LF"] == s["RF"]
    assert min(gaps) < 0.5 and np.median(gaps) < 1.0 and max(gaps) <= 1.5
    assert matched > 0


def test_random_body_traits_independent():
    rng = np.random.default_rng(0)
    bs = [random_body(rng, str(k)) for k in range(3000)]
    t = np.array([[b.height, b.ape, b.mass / b.height ** 2, b.finger_kg, b.arm_kg, b.hip_flex_deg, b.hip_abd_deg, b.hip_wall_min]
                  for b in bs])
    c = np.corrcoef(t.T)
    assert np.abs(c[np.triu_indices(8, 1)]).max() < 0.1
    archetypes = np.array([[b.height, b.ape, b.mass / b.height ** 2, b.finger_kg, b.arm_kg, b.hip_flex_deg, b.hip_abd_deg, b.hip_wall_min]
                           for b in BODY_TYPES.values()])
    assert (archetypes >= t.min(0)).all() and (archetypes <= t.max(0)).all()  # random range covers the archetypes
