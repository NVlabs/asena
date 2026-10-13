"""A campaign shows its corridor, and a leg that ends beside the object it was
aimed at says so and faces it."""

from __future__ import annotations

import math
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
FACADE = (REPO / "backends/g1_mujoco/nav_facade.py").read_text()


# ---- 1. the campaign corridor preview ---------------------------------------
def test_campaign_proposals_publish_their_corridor():
    assert 'self._publish_corridor(gr["waypoints"], corridor_m)' in FACADE
    assert '"kind": "corridor", "decision": "corridor"' in FACADE


def test_corridor_body_frame_math():
    sys.path.insert(0, str(REPO / "backends" / "g1_mujoco"))
    from nav_facade import NavFacade  # noqa: PLC0415

    # robot at FLU (2, 1) facing +90° (north); a raw-frame corridor point 1 m
    # ahead of it: raw (2, -2) == FLU (2, 2) -> body (1, 0)
    body = NavFacade.corridor_body([[2.0, -2.0], [3.0, -2.0]], 2.0, 1.0, math.pi / 2)
    assert body[0] == [1.0, 0.0]
    # raw (3,-2) == FLU (3, 2): 1 m ahead and 1 m to the robot's RIGHT -> body y = -1
    assert body[1] == [1.0, -1.0]


# ---- 2. beside the object, facing it --------------------------------------
def test_beside_text_is_the_permissive_teaching():
    sys.path.insert(0, str(REPO / "backends" / "g1_mujoco"))
    from nav_facade import NavFacade  # noqa: PLC0415

    t = NavFacade._beside_text("moved 2.5 m", 1.3)
    assert "beside it and facing it" in t and "as close as the object allows" in t
    assert "NOT at the target" not in t
    assert "nudge toward THAT thing" in t, "a closer look is allowed, not banned"
    assert "(pano or observe)" in t, "the eyes are named by the tools the agent has"
    assert "keep going" in t, "the target may be something else"
    assert NavFacade.BESIDE_M == 1.7 and NavFacade.FACE_MIN_DEG == 15.0
    t2 = NavFacade._beside_text("moved 1.0 m", 0.9, facing=False)
    assert "not facing it" in t2 and "and facing it" not in t2, "facing is never claimed unearned"


def test_beside_needs_an_uncapped_leg_onto_the_goal_cell_itself():
    assert "if on_obj and not leg_capped:" in FACADE, "a capped leg keeps the route text"
    assert "next leg to stop short of it." in FACADE
    assert "leg_capped = bool(leg.capped)" in FACADE
    assert "return bool(obstacle(hits, ght, gbase)[gi, gj])" in FACADE, "the goal's OWN cell"
    # goal_w is computed from the pose the leg was PLANNED in, before submit
    i_goal = FACADE.index("goal_w = (_p0x + math.cos(_p0yaw) * gx")
    i_submit = FACADE.index("ex = self._submit_leg(leg.waypoints, seq0)")
    assert i_goal < i_submit


def test_goal_is_object_indexes_the_slam_grid_in_the_raw_frame():
    """FLU goal (x, y) -> raw cell (x, -y): an obstacle placed at raw (0.5, -0.3)
    must be found for the FLU goal (0.5, +0.3) and not for (0.5, -0.3)."""
    import types

    import numpy as np

    sys.path.insert(0, str(REPO / "backends" / "g1_mujoco"))
    from nav_facade import NavFacade  # noqa: PLC0415

    n, res, half = 40, 0.1, 2.0
    hits = np.zeros((n, n), np.uint8)
    h = np.zeros((n, n), np.uint8)
    b = np.zeros((n, n), np.uint8)
    gi, gj = int((0.5 + half) / res), int((-0.3 + half) / res)  # raw (0.5, -0.3)
    hits[gi, gj], h[gi, gj] = 30, 12  # a 1.2 m thing
    seen = np.ones((n, n), np.uint8)
    stub = types.SimpleNamespace(
        _pose_src="slam",
        BESIDE_M=NavFacade.BESIDE_M,
        CAMPAIGN_BESIDE_M=NavFacade.CAMPAIGN_BESIDE_M,
        _slam_grid=lambda: (hits, seen, h, b, res, half),
    )
    assert NavFacade._goal_is_object(stub, (0.5, 0.3), 1.0) is True
    assert NavFacade._goal_is_object(stub, (0.5, -0.3), 1.0) is False, "y is negated raw->FLU"
    assert NavFacade._goal_is_object(stub, (0.5, 0.3), 2.5) is False, "beyond both radii"
    stub.BESIDE_M = NavFacade.BESIDE_M
    stub._pose_src = "odom"
    assert NavFacade._goal_is_object(stub, (0.5, 0.3), 1.0) is False, "no SLAM: generic text"


def test_the_leg_watcher_uses_the_object_test_and_faces_the_goal():
    assert "self._goal_is_object(" in FACADE and "self._face_goal(goal_w, seq0)" in FACADE
    assert '"beside": beside' in FACADE, "the outcome record says it ended beside"
    # the generic short-leg text is still there for legs that stopped short on free floor
    assert "NOT at the target. Re-observe" in FACADE
