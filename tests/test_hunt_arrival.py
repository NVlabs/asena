"""Arriving beside a target: "beside it" IS arrival.

A goal coordinate taken from a sighting is the OBJECT — ranged to ~±1 m — so the point itself
is often inside the thing (or the wall a sign hangs on), and no route can end there. The rule:
within NEAR_ENOUGH_M (1.2 m), a goal whose spot the map calls a wall IS the destination — the
reply's reason is the teaching (confirm with your EYES). Farther out the same dead end is a
reselect that sends the agent to approach visually, never to invent a closer coordinate.
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backends/g1_mujoco"))
from nav_facade import NEAR_ENOUGH_M, NavFacade  # noqa: E402


def _facade(grid=None, pose=(0.0, 0.0, 0.79, 0.0)):
    f = NavFacade.__new__(NavFacade)
    # the stubbed pose is the MAP's own (the campaign takes the SLAM grid only with a SLAM pose)
    f._pose_src = "slam"
    f._pixel_proposal = {}
    f._base_pose = lambda: pose
    f._slam_grid = lambda: grid
    f._announce = lambda *a, **k: None
    f.lidar = None
    return f


def test_goal_on_a_wall_within_the_ring_is_arrival(monkeypatch):
    import asena.nav.planner.global_route as g
    monkeypatch.setattr(g, "plan_route", lambda *a, **k:
                        {"status": "goal_blocked"})
    z = np.zeros((4, 4), np.int32)
    f = _facade(grid=(z, z, z, z, 0.1, 2.0))
    out = f.nav_campaign({"x": 1.0, "y": 0.0})
    assert out["result"] == "arrived_nearby"
    assert f._pixel_proposal == {}, "an arrival proposes no walk"
    # and far away it must NOT invite coordinate-inventing
    out = f.nav_campaign({"x": 5.0, "y": 0.0})
    assert out["result"] == "reselect"
    assert "beside it" not in out["reason"]
    assert "VISUALLY" in out["reason"]


def test_the_ring_is_sane():
    assert 0.35 < NEAR_ENOUGH_M <= 2.0
    assert math.isclose(NEAR_ENOUGH_M, 1.2)
