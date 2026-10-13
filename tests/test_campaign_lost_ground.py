"""A campaign that loses ground stops with a reason.

The global corridor can be right while every LOCAL leg begins by backing out of
a blocked spot, so the robot walks away from its goal. Two legs of lost ground
end the campaign with a reason; one bad leg does not, and a converging walk is
left alone. Every leg after the first is its own card, so the person's GO on
each card is part of the walk.
"""

from __future__ import annotations

import sys
import threading
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "backends" / "g1_mujoco"))


def _campaign_facade(poses):
    """A facade whose pose advances one entry per walked leg (the robot moves while the
    leg's tick runs), whose nav ticks end each leg at once (no drive, no grid), and whose
    person GOes every leg card as soon as it is raised."""
    import nav_facade as nf

    f = nf.NavFacade.__new__(nf.NavFacade)
    it = iter(poses)
    state = {"pose": next(it)}

    def base_pose():
        x, y = state["pose"]
        return x, y, 0.79, 0.0

    f._base_pose = base_pose
    f._ext_deadman_tripped = lambda: False
    f._pose_src = "leg"  # no SLAM grid -> the leg is the goal itself
    f.lidar = None
    f.last_guard = None
    # the campaign GO approved the first leg; a card nobody answers ends the walk, fast
    f._pixel_proposal = {"campaign": True, "state": "approved", "route": {}}
    f.LEG_GO_WAIT_S = 1.0

    def announce(kind, text, *a, **k):
        if kind == "prop":  # a leg card went up: the person GOes it
            f.nav_campaign_go({"approved_by": "test_human"})

    f._announce = announce
    calls = []

    def call(action, params):
        calls.append(action)
        if action == "nav_tick":
            state["pose"] = next(it, state["pose"])
            return {"fsm": {"goal": None, "history": ["leg done"]}}
        return {"status": "ok"}

    return f, call, calls


def test_a_campaign_that_loses_ground_twice_stops_with_a_reason():
    # 33 m out, each leg ends farther away
    poses = [(-17.0, -28.3), (-17.2, -27.5), (-19.0, -27.7), (-20.7, -26.5), (-22.0, -25.0)]
    f, call, calls = _campaign_facade(poses)
    end, why = f._campaign_loop(0.1, 0.0, call, threading.Event())
    assert end == "done_stopped", (end, why)
    assert "walking AWAY from the goal" in why, why
    assert calls.count("nav_set_goal") <= 4, "stopped within a few legs, not on the time limit"


def test_a_campaign_that_converges_is_left_alone():
    poses = [(-17.0, -28.3), (-13.0, -28.0), (-8.0, -20.0), (-3.0, -8.0), (0.2, 0.1)]
    f, call, calls = _campaign_facade(poses)
    end, why = f._campaign_loop(0.1, 0.0, call, threading.Event())
    assert end == "done_arrived", (end, why)


def test_a_single_bad_leg_does_not_trip_the_guard():
    poses = [
        (-17.0, -28.3),
        (-18.5, -28.3),
        (-14.0, -28.0),
        (-9.0, -20.0),
        (-3.0, -8.0),
        (0.2, 0.1),
    ]
    f, call, calls = _campaign_facade(poses)
    end, why = f._campaign_loop(0.1, 0.0, call, threading.Event())
    assert end == "done_arrived", (end, why)
