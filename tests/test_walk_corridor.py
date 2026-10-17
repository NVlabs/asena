"""`walk` — the agent draws the corridor, the platform checks it, slices it into legs and
walks it through the same campaign, cards and guards as goto."""

from __future__ import annotations

import sys
import threading
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "backends/g1_mujoco"))
sys.path.insert(0, str(REPO / "tests"))
from nav_facade import NavFacade  # noqa: E402
from test_campaign import _lane_loop_facade  # noqa: E402

from asena.nav.planner.global_route import (  # noqa: E402
    ROBOT_R_M,
    corridor_clearance,
    densify_polyline,
)


def _facade(pose=(0.0, 0.0, 0.79, 0.0), grid=None):
    f = NavFacade.__new__(NavFacade)
    f._pixel_proposal = {}
    f._base_pose = lambda st=None: pose
    f._slam_grid = lambda: grid
    f._pose_src = "slam" if grid is not None else "leg"
    f._announce = lambda *a, **k: None
    f._arm_auto_watch = lambda: None
    f._publish_corridor = lambda wps, m: None
    f._lane_st = {"name": "coding_agent", "t": __import__("time").time()}
    f.lidar = None
    f.last_guard = None
    f.drive = type("_D", (), {"state": lambda self: {"status": "ok"}})()
    return f


# ---- the planner helpers ---------------------------------------------------------------------


def test_densify_keeps_the_endpoints_and_the_spacing():
    d = densify_polyline([(0, 0), (2.0, 0), (2.0, 1.5)], 0.6)
    assert d[0] == [0.0, 0.0] and d[-1] == [2.0, 1.5]
    steps = [np.hypot(b[0] - a[0], b[1] - a[1]) for a, b in zip(d, d[1:])]
    assert max(steps) <= 0.6 + 1e-6 and min(steps) > 0.2


def test_corridor_clearance_reads_the_same_mask_as_the_planner():
    n, res, half = 40, 0.1, 2.0  # a 4 m x 4 m grid centred on the origin
    hits = np.zeros((n, n), dtype=np.uint8)
    hits[:, 30:] = 5  # a wall from y = +1.0 m on (raw frame: y right)
    seen = np.ones_like(hits)
    clr = corridor_clearance(hits, seen, res, half, [(0.0, 0.0), (0.0, 0.5), (0.0, 0.95)])
    assert clr[0] == pytest.approx(1.0, abs=0.15)
    assert clr[1] == pytest.approx(0.5, abs=0.15)
    assert clr[2] < ROBOT_R_M


# ---- the proposal ------------------------------------------------------------------------------


def test_walk_proposes_the_agents_line_as_one_campaign():
    f = _facade()
    r = f.nav_campaign(
        {"waypoints": [[0.5, 0.0], [3.0, -0.5], [5.0, -0.5]], "summary": "along the aisle"}
    )
    assert r["result"] == "proposed" and r["campaign"] is True, r
    p = f._pixel_proposal
    assert p["goal_world"] == [5.0, -0.5]  # the last waypoint is the goal
    assert p["route"]["agent_line"] == 3 and "agent's own 3 waypoints" in p["route"]["reason"]
    assert p["route"]["waypoints"][0] == [0.0, 0.0]  # the robot's own spot leads the preview line
    assert p["route"]["waypoints"][-1] == [5.0, -0.5]
    dense = p["agent_corridor"]["waypoints"]
    assert dense[0] == [0.0, 0.0] and dense[-1] == [5.0, -0.5] and len(dense) >= 9
    assert p["range_m"] == pytest.approx(5.05, abs=0.05)


def test_walk_refuses_a_bad_line_with_the_reason():
    f = _facade()
    r = f.nav_campaign({"waypoints": [[1.0, 0.0]]})
    assert r["result"] == "reselect" and "2..12" in r["reason"]
    r = f.nav_campaign({"waypoints": [[3.0, 0.0], [4.0, 0.0]]})
    assert r["result"] == "reselect" and "first waypoint" in r["reason"]
    r = f.nav_campaign({"waypoints": [[0.5, 0.0], [7.5, 0.0]]})
    assert r["result"] == "reselect" and "apart" in r["reason"]
    r = f.nav_campaign({"waypoints": [[0.5, 0.0], [5.5, 0.0], [10.5, 0.0], [13.0, 0.0]]})
    assert r["result"] == "reselect" and "at most 12 m" in r["reason"]
    r = f.nav_campaign({"waypoints": "nonsense"})
    assert r["result"] == "reselect"


def test_the_stored_map_only_warns_the_live_lidar_decides():
    """The stored map kept a phantom at the aisle mouth (someone had stood there) and
    refused fable's first walk over floor two fresh scans showed clear. Now the map's objection
    rides the card as a warning naming the segment; refusal comes from the LIVE check."""
    n, res, half = 80, 0.1, 4.0
    hits = np.zeros((n, n), dtype=np.uint8)
    hits[55:60, :] = 5  # a stored wall across the corridor at x = 1.5..2.0 m (raw frame)
    grid = (hits, np.ones_like(hits), None, None, res, half)
    f = _facade(grid=grid)
    r = f.nav_campaign({"waypoints": [[0.5, 0.0], [1.7, 0.0], [3.0, 0.0]]})
    assert r["result"] == "proposed", r
    reason = f._pixel_proposal["route"]["reason"]
    assert "stored map: an obstacle" in reason and "segment 1" in reason
    # a clean stored map: no warning
    hits[:, :] = 0
    f._pixel_proposal = {}  # the previous card is still pending otherwise
    r = f.nav_campaign({"waypoints": [[0.5, -1.0], [1.7, -1.0], [3.0, -1.0]]})
    assert r["result"] == "proposed" and "stored map" not in f._pixel_proposal["route"]["reason"]


def test_the_live_lidar_check_refuses_a_blocked_line_and_notes_a_repair():
    f = _facade()
    seen = []

    def fake_plan(body, radius, anchor=None, anchor_dated=False):
        seen.append((list(body), radius))
        return [], {"decision": "blocked", "safe_prefix_len": 2, "clearance_m": [1.0, 0.9, 0.1]}

    f._plan_chunk = fake_plan
    r = f.nav_campaign({"waypoints": [[0.5, 0.0], [3.0, 0.0], [5.0, 0.0]]})
    assert r["result"] == "reselect" and "blocked in the LIVE lidar" in r["reason"], r
    assert "0.10 m" in r["reason"] and "0.35" in r["reason"]
    body, radius = seen[0]
    assert radius == ROBOT_R_M
    # the body-frame line: straight ahead (+x), only the first ~3.5 m of it
    assert all(abs(b[1]) < 1e-6 for b in body) and 3.0 <= body[-1][0] <= 4.2
    # a repair is accepted with a note on the card
    f._pixel_proposal = {}
    f._plan_chunk = lambda body, radius, anchor=None, anchor_dated=False: (
        body,
        {"decision": "repaired", "clearance_m": [0.4] * len(body)},
    )
    r = f.nav_campaign({"waypoints": [[0.5, 0.0], [3.0, 0.0]]})
    assert (
        r["result"] == "proposed"
        and "live check: the local planner will bend" in (f._pixel_proposal["route"]["reason"])
    )


def test_the_live_check_sees_the_line_in_the_robots_body_frame():
    """Robot at map (1, 0.5) facing +90° (clockwise = its right): a line going map-right is
    straight AHEAD in the body frame; a line going map +x is to its LEFT."""
    import math as _m

    f = _facade(pose=(1.0, -0.5, 0.79, -_m.pi / 2))  # FLU pose: y = -map_y, yaw = -heading
    seen = []
    f._plan_chunk = lambda body, radius, anchor=None, anchor_dated=False: (
        seen.append(list(body)) or (body, {"decision": "clear"})
    )
    f.nav_campaign({"waypoints": [[1.0, 1.5], [1.0, 3.5]]})  # map +y = the robot's right
    ahead = seen[-1]
    assert ahead[-1][0] > 2.5 and abs(ahead[-1][1]) < 0.05, ahead[-1]
    f._pixel_proposal = {}
    f.nav_campaign({"waypoints": [[2.0, 0.5], [4.0, 0.5]]})  # map +x = the robot's left
    left = seen[-1]
    assert left[-1][1] > 2.5 and abs(left[-1][0]) < 0.05, left[-1]


# ---- the walk ----------------------------------------------------------------------------------


def test_the_loop_slices_the_agents_line_into_legs_and_arrives_at_its_end():
    """No SLAM grid: the corridor is still the agent's line, legs of 6 m along it, every leg after
    the first its own card, arrival at the last waypoint."""
    f, call, calls = _lane_loop_facade(
        poses=[
            (0.0, 0.0, 0.79, 0.0),
            (6.0, 0.0, 0.79, 0.0),
            (6.0, 0.0, 0.79, 0.0),
            (8.0, -1.0, 0.79, 0.0),
        ],
        fsm_frames=[
            {"state": "exec", "goal": [6, 0]},
            {
                "state": "wait_target",
                "goal": None,
                "last": "exec->wait_target (abandoned (arrived))",
            },
            {"state": "exec", "goal": [8, 1]},
            {"state": "arrived", "goal": [8, 1], "last": "exec->arrived (goal reached)"},
        ],
        verdicts=["go"],
    )
    corridor = {
        "waypoints": densify_polyline([(0, 0), (4.0, 0.0), (8.0, 1.0)], 0.6),
        "clearance_m": [],
    }
    f.CAMPAIGN_LEG_M_AGENT = 6.0  # this test is about slicing a line, not the lane's leg length
    # goal (8, 1) raw == FLU (8, -1)
    end, why = f._campaign_loop(8.0, -1.0, call, threading.Event(), corridor=corridor)
    assert end == "done_arrived", (end, why)
    goals = [p for a, p in calls if a == "nav_set_goal"]
    assert len(goals) == 2
    # leg 1 ends ~6 m along the agent's line (raw (6, 0.5) -> FLU (6, -0.5)), leg 2 at its end
    assert goals[0]["x"] == pytest.approx(6.0, abs=0.7) and goals[0]["y"] == pytest.approx(
        -0.5, abs=0.4
    )
    assert goals[1]["x"] == pytest.approx(8.0, abs=0.01) and goals[1]["y"] == pytest.approx(
        -1.0, abs=0.01
    )
    p = f._pixel_proposal
    assert p["leg"] == 2 and p["approved_by"] == "test_human"
    # the leg card's preview carries the REST of the agent's line, from the robot
    assert p["route"]["waypoints"][0] == [6.0, 0.0] and p["route"]["waypoints"][-1] == [8.0, 1.0]


def test_the_corridor_never_runs_backwards():
    f = _facade()
    corridor = {"waypoints": [[0, 0], [1, 0], [2, 0], [3, 0], [4, 0]], "clearance_m": []}
    gr, k = f._corridor_ahead(corridor, (2.1, 0.0), 0)
    assert k == 2 and gr["waypoints"] == [[2.1, 0.0], [3, 0], [4, 0]]
    gr, k = f._corridor_ahead(corridor, (0.5, 0.0), k)  # the robot drifted back: no re-walk
    assert k == 2 and gr["waypoints"][1:] == [[3, 0], [4, 0]]
    gr, k = f._corridor_ahead(corridor, (4.2, 0.0), k)  # past the end: the end stays the goal
    assert gr["waypoints"] == [[4.2, 0.0], [4, 0]]


def test_a_silent_lane_beacon_does_not_change_the_walk():
    """One mode: the beacon gates only the arm and jaw cards. Without it a walk still slices
    2 m legs and puts every leg after the first on its own card."""
    f, call, calls = _lane_loop_facade(
        poses=[
            (0.0, 0.0, 0.79, 0.0),
            (2.0, 0.0, 0.79, 0.0),
            (2.0, 0.0, 0.79, 0.0),
            (4.0, 0.0, 0.79, 0.0),
        ],
        fsm_frames=[
            {"state": "exec", "goal": [2, 0]},
            {"state": "arrived", "goal": [2, 0], "last": "exec->arrived (goal reached)"},
            {"state": "exec", "goal": [4, 0]},
            {"state": "arrived", "goal": [4, 0], "last": "exec->arrived (goal reached)"},
        ],
        verdicts=["go"],
    )
    f._lane_st = None
    corridor = {"waypoints": densify_polyline([(0, 0), (4.0, 0.0)], 0.6), "clearance_m": []}
    end, why = f._campaign_loop(4.0, 0.0, call, threading.Event(), corridor=corridor)
    assert end == "done_arrived" and "EYES" in why, (end, why)
    goals = [p for a, p in calls if a == "nav_set_goal"]
    assert len(goals) == 2 and goals[0]["x"] == pytest.approx(2.0, abs=0.35)
    p = f._pixel_proposal
    assert p["leg"] == 2 and p["approved_by"] == "test_human"
