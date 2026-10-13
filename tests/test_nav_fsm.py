"""Goal persistence across interruptions (capra/nav/nav_fsm.py).

Modelled on SCAN-Planner's scan_replan_fsm — one of the parts they wrote for a
GROUND robot rather than inherited from the aerial planner underneath. Their
conservative choice is kept exactly: after an emergency stop the machine
requires a NEW target and will not resume on its own.
"""

from __future__ import annotations

from capra.nav.planner.nav_fsm import (
    C_ARRIVED,
    C_NONE,
    C_PLAN,
    C_STOP,
    S_ARRIVED,
    S_EMERGENCY,
    S_EXEC,
    S_WAIT_TARGET,
    NavFSM,
    Situation,
)


def _at(x, y=0.0, **kw):
    return Situation(pose_xy=(x, y), **kw)


# --------------------------------------------------------------------------- #
# the thing it exists for
# --------------------------------------------------------------------------- #
def test_the_goal_survives_a_finished_chunk():
    """The receding horizon: a chunk ending is not the journey ending."""
    f = NavFSM()
    f.set_goal((5.0, 0.0))
    assert f.step(_at(0.0, plan_ok=True)).action == C_NONE
    assert f.state == S_EXEC
    c = f.step(_at(1.0, job_active=False))
    assert c.action == C_PLAN and c.goal_xy == (5.0, 0.0)


def test_the_goal_survives_a_guard_reroute():
    f = NavFSM()
    f.set_goal((5.0, 0.0))
    f.step(_at(0.0, plan_ok=True))
    c = f.step(_at(1.0, job_active=True, guard_action="replan"))
    assert c.action == C_PLAN and c.goal_xy == (5.0, 0.0)


def test_arrival_ends_it():
    f = NavFSM()
    f.set_goal((1.0, 0.0))
    f.step(_at(0.0, plan_ok=True))
    c = f.step(_at(0.9, job_active=True))
    assert c.action == C_ARRIVED and f.state == S_ARRIVED


# --------------------------------------------------------------------------- #
# the conservative choice, copied exactly
# --------------------------------------------------------------------------- #
def test_an_imminent_obstacle_goes_to_EMERGENCY_and_stays_there():
    """SCAN-Planner exits EMERGENCY_STOP to WAIT_TARGET and requires a new
    target. The alternative is a robot that stopped hard for a human and then
    decided by itself to carry on toward them."""
    f = NavFSM()
    f.set_goal((5.0, 0.0))
    f.step(_at(0.0, plan_ok=True))
    c = f.step(_at(1.0, job_active=True, guard_action="stop"))
    assert c.action == C_STOP and f.state == S_EMERGENCY
    for _ in range(10):
        assert f.step(_at(1.0, job_active=False)).action == C_NONE
    assert f.state == S_EMERGENCY, "resumed on its own"


def test_only_a_NEW_goal_leaves_emergency():
    f = NavFSM()
    f.set_goal((5.0, 0.0))
    f.step(_at(0.0, plan_ok=True))
    f.step(_at(1.0, job_active=True, guard_action="stop"))
    f.set_goal((5.0, 0.0))                 # a human re-commits, explicitly
    assert f.state != S_EMERGENCY
    assert f.step(_at(1.0)).action == C_PLAN


def test_a_distant_obstacle_does_NOT_go_to_emergency():
    """Urgency decides: a far blockage is a routing problem."""
    f = NavFSM()
    f.set_goal((5.0, 0.0))
    f.step(_at(0.0, plan_ok=True))
    assert f.step(_at(1.0, job_active=True, guard_action="replan")).action == C_PLAN
    assert f.state != S_EMERGENCY


# --------------------------------------------------------------------------- #
# not thrashing
# --------------------------------------------------------------------------- #
def test_it_stops_replanning_near_the_goal():
    """SCAN-Planner's no_replan_thresh_. Without it the machine re-plans
    continuously on arrival — the remaining path is short enough that noise
    looks like a deviation worth correcting, and the robot shuffles at the goal
    instead of stopping at it."""
    f = NavFSM(arrive_m=0.1, no_replan_m=0.5)
    f.set_goal((1.0, 0.0))
    f.step(_at(0.0, plan_ok=True))
    c = f.step(_at(0.7, job_active=False))     # 0.3 m out: inside no-replan
    assert c.action == C_ARRIVED


def test_an_unplannable_goal_is_handed_back_not_strained_at():
    """A goal unplannable now may be fine in a second — a person is walking
    past. One that has failed repeatedly belongs back with the caller."""
    f = NavFSM(max_fails=3)
    f.set_goal((5.0, 0.0))
    for _ in range(2):
        assert f.step(_at(0.0, plan_ok=False)).action == C_PLAN
    c = f.step(_at(0.0, plan_ok=False))
    assert c.action == C_NONE and f.state == S_WAIT_TARGET
    assert f.goal is None


def test_a_successful_plan_resets_the_failure_count():
    f = NavFSM(max_fails=3)
    f.set_goal((5.0, 0.0))
    f.step(_at(0.0, plan_ok=False))
    f.step(_at(0.0, plan_ok=True))
    assert f.s.plan_fails == 0


# --------------------------------------------------------------------------- #
# housekeeping
# --------------------------------------------------------------------------- #
def test_no_goal_means_no_commands():
    assert NavFSM().step(_at(0.0)).action == C_NONE


def test_a_goal_can_be_abandoned():
    f = NavFSM()
    f.set_goal((5.0, 0.0))
    f.abandon("operator cancelled")
    assert f.goal is None and f.state == S_WAIT_TARGET


def test_transitions_are_recorded_for_the_cockpit():
    f = NavFSM()
    f.set_goal((5.0, 0.0))
    f.step(_at(0.0, plan_ok=True))
    assert "->exec" in f.to_dict()["last"]
    assert f.to_dict()["goal"] == (5.0, 0.0)


def test_the_module_is_pure():
    """Same rule as capra.nav.planner.inflight: the policy that decides whether a robot
    resumes toward a human must be testable without a robot."""
    import inspect

    from capra.nav.planner import nav_fsm
    src = inspect.getsource(nav_fsm)
    for forbidden in ("import zmq", "import socket", "import threading",
                      "import time", "import requests"):
        assert forbidden not in src
