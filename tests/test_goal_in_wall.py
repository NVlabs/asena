"""A goal the map calls a WALL is routed to the nearest standable
cell, not refused.

Pinned to the real thing: a 25 m square cut from the SLAM map that the facade
held at 687.9 s of a recorded bag, the moment navigate_to(0,0) —
"return to the person" — was answered "RESELECT: the goal lands ON a wall".
The wall was the person, standing where the robot had started.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from capra.nav.map.walls import blocking
from capra.nav.planner.global_route import GOAL_SNAP_M, plan_route

FIX = Path(__file__).parent / "fixtures" / "bag3_slam_map_688_crop.npz"


@pytest.fixture(scope="module")
def bag3():
    d = np.load(FIX)
    off = (float(d["x_off"]), float(d["y_off"]))
    shift = lambda x, y: (x - off[0], y - off[1])            # raw -> crop frame  # noqa: E731
    return {
        "hits": d["hits"], "seen": d["seen"], "h": d["height_dm"], "b": d["base_dm"],
        "res": float(d["res"]), "half": float(d["half"]),
        "start": shift(*map(float, d["robot_xy"])),
        "goal": shift(0.0, 0.0),
        "crumbs": [shift(float(x), float(y)) for x, y in d["crumbs"]],
    }


def test_the_start_cell_really_reads_as_a_wall(bag3):
    gi = int((bag3["goal"][0] + bag3["half"]) / bag3["res"] + 1e-6)
    gj = int((bag3["goal"][1] + bag3["half"]) / bag3["res"] + 1e-6)
    assert bag3["h"][gi, gj] >= 14 and bag3["hits"][gi, gj] == 255
    assert blocking(bag3["h"], bag3["b"])[gi, gj], "the fixture holds the failure"


def test_return_to_the_person_is_routed_to_the_nearest_standable_cell(bag3):
    gr = plan_route(bag3["hits"], bag3["seen"], bag3["res"], bag3["half"],
                    bag3["start"], bag3["goal"], height_dm=bag3["h"],
                    base_dm=bag3["b"], walked_xy=bag3["crumbs"])
    assert gr["status"] == "ok", gr
    assert gr["goal_in_wall"] is True
    assert 0 < gr["snapped_m"] <= GOAL_SNAP_M, "ends beside the person, not in them"
    assert 15 < gr["length_m"] < 30, gr["length_m"]          # replayed live: 21.5 m
    end = gr["waypoints"][-1]
    assert np.hypot(end[0] - bag3["goal"][0], end[1] - bag3["goal"][1]) <= GOAL_SNAP_M + 0.3


def test_a_wall_goal_far_from_any_floor_stays_refused():
    """Deep inside a wall, nothing standable within GOAL_SNAP_M: the old
    RESELECT is still the right answer (a ranging error on a sighting)."""
    n = 120
    hits = np.zeros((n, n), np.uint8)
    seen = np.full((n, n), 255, np.uint8)
    h = np.zeros((n, n), np.uint8)
    b = np.zeros((n, n), np.uint8)
    h[60:100, :] = 20                                        # a 4 m thick wall slab
    hits[60:100, :] = 255
    gr = plan_route(hits, seen, 0.1, 6.0, (-4.0, 0.0), (2.0, 0.0),
                    height_dm=h, base_dm=b)
    assert gr["status"] == "goal_blocked" and gr.get("goal_in_wall") is True


def test_a_goal_just_inside_a_wall_snaps_to_its_face():
    n = 120
    hits = np.zeros((n, n), np.uint8)
    seen = np.full((n, n), 255, np.uint8)
    h = np.zeros((n, n), np.uint8)
    b = np.zeros((n, n), np.uint8)
    h[80:, :] = 20                                           # a wall from x = 2.0 on
    hits[80:, :] = 255
    gr = plan_route(hits, seen, 0.1, 6.0, (-4.0, 0.0), (2.3, 0.0),
                    height_dm=h, base_dm=b)
    assert gr["status"] == "ok" and gr["goal_in_wall"] is True
    assert gr["waypoints"][-1][0] < 2.0 and gr["snapped_m"] <= 1.0


def test_furniture_goals_are_unchanged():
    n = 120
    hits = np.zeros((n, n), np.uint8)
    seen = np.full((n, n), 255, np.uint8)
    h = np.zeros((n, n), np.uint8)
    b = np.zeros((n, n), np.uint8)
    h[80:90, 50:70] = 8                                      # a desk, 0.8 m
    hits[80:90, 50:70] = 255
    gr = plan_route(hits, seen, 0.1, 6.0, (-4.0, 0.0), (2.5, 0.0),
                    height_dm=h, base_dm=b)
    assert gr["status"] == "ok" and gr.get("snapped_m") and "goal_in_wall" not in gr
