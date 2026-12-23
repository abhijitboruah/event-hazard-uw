"""Unit tests for the relations, rules, tiers and event conversion. Run with:  python -m pytest tests"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from event_hazard import events as EV, metrics as M, relations as REL, rules as R, tiers as T  # noqa: E402
from event_hazard.roles import SEACLEAR_ROLES as ROLES  # noqa: E402

LEG = {"class": "rov_vehicle_leg", "box": [100, 100, 200, 200], "conf": 0.95}   # diagonal 141.4


def det(cls, box, conf):
    return {"class": cls, "box": box, "conf": conf}


def test_near_is_measured_in_vehicle_diagonals():
    assert REL.near([300, 120, 340, 160], LEG["box"])        # gap 100 < 141
    assert not REL.near([400, 120, 440, 160], LEG["box"])    # gap 200 > 141
    assert REL.near([150, 150, 250, 250], LEG["box"])        # overlapping boxes count


def test_above_needs_a_higher_centre_and_horizontal_overlap():
    assert REL.above([120, 0, 180, 50], LEG["box"])
    assert not REL.above([300, 0, 350, 50], LEG["box"])      # no horizontal overlap
    assert not REL.above([120, 250, 180, 300], LEG["box"])   # below the vehicle


def test_rules_fire_only_on_the_right_roles():
    rope = det("rope_fiber", [300, 120, 340, 160], 0.8)
    tyre = det("tire_rubber", [120, 0, 180, 50], 0.8)
    bottle = det("bottle_plastic", [210, 120, 240, 160], 0.9)   # no role
    fired = {(f[0], f[1]["class"]) for f in R.fire([LEG, rope, tyre, bottle], ROLES)}
    assert fired == {("R2", "rope_fiber"), ("R1", "tire_rubber")}


def test_tiers_alert_warning_none():
    assert T.frame_tier([LEG, det("bag_plastic", [210, 120, 240, 160], 0.80)], ROLES)[0] == "alert"
    assert T.frame_tier([LEG, det("bag_plastic", [210, 120, 240, 160], 0.10)], ROLES)[0] == "warning"
    assert T.frame_tier([LEG, det("bag_plastic", [900, 900, 950, 950], 0.10)], ROLES)[0] == "none"
    weak_leg = {**LEG, "conf": 0.10}
    assert T.frame_tier([weak_leg, det("bag_plastic", [210, 120, 240, 160], 0.10)], ROLES)[0] == "none"


def test_a_weak_duplicate_of_a_confident_box_is_not_a_warning():
    strong = det("bag_plastic", [900, 900, 950, 950], 0.80)     # far from the vehicle: no alert
    dup = det("bag_plastic", [902, 902, 950, 950], 0.10)        # same object, weaker
    assert T.frame_tier([LEG, strong, dup], ROLES)[0] == "none"


def test_wilson_interval_matches_the_paper():
    lo, hi = M.wilson(7, 11)
    assert round(lo, 2) == 0.35 and round(hi, 2) == 0.85
    assert round(M.wilson(0, 1711)[1], 4) == 0.0022


def test_shake_keeps_a_uniform_image_free_of_events():
    img = np.full((120, 160, 3), 128, np.uint8)
    on, off = EV.convert(img, seed=1)
    assert on.sum() == 0 and off.sum() == 0


def test_an_edge_produces_events_of_both_polarities_at_the_edge_only():
    img = np.zeros((120, 160, 3), np.uint8)
    img[:, 80:] = 200
    on, off = EV.convert(img, seed=1)
    cols = np.where((on + off).sum(axis=0) > 0)[0]
    assert on.sum() > 0 and off.sum() > 0
    assert cols.min() >= 70 and cols.max() <= 90


def test_conversion_is_reproducible_for_the_same_image():
    rng = np.random.default_rng(0)
    img = rng.integers(0, 255, (60, 80, 3), dtype=np.uint8)
    seed = EV.seed_from_name("3897")
    assert np.array_equal(EV.event_frame(img, seed=seed), EV.event_frame(img, seed=seed))
    assert EV.seed_from_name("3897") == 3897
    assert EV.seed_from_name("frame_a") == EV.seed_from_name("frame_a")


def test_detection_only_baseline_flags_far_objects_that_the_layer_ignores():
    far_bag = det("bag_plastic", [900, 900, 950, 950], 0.80)
    near_bag = det("bag_plastic", [210, 120, 240, 160], 0.80)
    gt = {"a": [LEG, near_bag], "b": [far_bag], "c": [LEG, far_bag]}
    assert M.detection_only(gt, gt, ROLES) == (1, 2)
    assert M.detection_only(gt, gt, ROLES, need_vehicle=True) == (1, 1)
    alerts = {s for s in gt if R.image_hazards(R.fire(gt[s], ROLES, 0.25))}
    assert alerts == {"a"}
