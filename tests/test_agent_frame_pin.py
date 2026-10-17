"""The wire's pose is FLU, the agent's frame is raw SLAM, and
`asena/nav/slam_frame.py` (raw_xy / flu_xy) is the one boundary between them.

The pin ties the arithmetic on both sides together: what the facade
publishes as map_pose for a synthetic raw SLAM pose, and the FLU pose the
facade holds for it (and plans an agent goal in). The two differ in the sign
of y whenever y != 0 — a goal that crossed without the conversion is walked
to its mirror."""
from __future__ import annotations

import math
from pathlib import Path

import pytest

from asena.nav.slam_frame import flu_pose, flu_xy, raw_xy, yaw_from_quat

REPO = Path(__file__).resolve().parents[1]


def test_the_map_pose_and_the_flu_pose_agree_only_through_the_boundary():
    # a synthetic raw SLAM pose (the slam_pose wire), yaw 0.3 rad about raw z
    raw_pos = [3.0, 2.0, 0.0]
    q = [0.0, 0.0, math.sin(0.15), math.cos(0.15)]
    fx, fy, _, fyaw = flu_pose(raw_pos, q)
    # the facade's map_pose (nav_facade.get_state): raw = FLU with y negated
    map_pose = [round(fx, 3), round(-fy, 3)]
    # the FLU pose the facade holds (its _on_slam) for the same robot origin
    flu_wire = [round(fx, 2), round(fy, 2)]
    assert map_pose == [3.0, 2.0]
    assert flu_wire == [3.0, -2.0], "the facade holds FLU"
    assert list(raw_xy(*flu_wire)) == map_pose
    assert list(flu_xy(*map_pose)) == flu_wire  # an agent goal, as the facade plans it
    # and the heading: map_pose.heading_deg is -yaw_flu, the raw yaw; the physical heading
    # comes back by negating it
    heading_deg = round(math.degrees(-fyaw), 1)
    assert heading_deg == pytest.approx(math.degrees(yaw_from_quat(*q)), abs=0.05)
    assert math.radians(-heading_deg) == pytest.approx(fyaw, abs=1e-3)


def test_the_source_lines_on_both_sides_still_say_what_the_pin_assumes():
    facade = (REPO / "backends/g1_mujoco/nav_facade.py").read_text()
    assert 'map_pose = {"position": [round(slam[0], 3), round(-slam[1], 3)],' in facade
    assert "wx, wy = flu_xy(wx, wy)                 # agent/map frame -> FLU" in facade, (
        "the facade converts the agent's map goal to FLU before it plans"
    )


def test_bearings_are_physical_not_mirrored():
    # robot at raw (0,0) facing +x (yaw 0); an object at raw (1, +1) is at FLU (1, -1) = RIGHT
    dx, dy = flu_xy(1.0, 1.0)
    assert math.degrees(math.atan2(dy, dx)) == pytest.approx(-45.0)
    dx, dy = flu_xy(1.0, -1.0)
    assert math.degrees(math.atan2(dy, dx)) == pytest.approx(45.0), "raw -y is the robot's LEFT"
