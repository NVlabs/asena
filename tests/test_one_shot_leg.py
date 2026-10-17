"""One plan, one leg, at most two metres.

The receding-horizon pipeline (nav_fsm + route_keeper + nav_tick) is four
places a leg can be redirected between the operator approving it and the robot
walking it: the FSM re-planning at a chunk boundary, the keeper switching to a
fresher route, nav_plan_goal pulling the aim inward when a goal will not plan,
and the guard's bounded reroute. This module is the alternative that cannot do
any of those, because it only ever makes one plan.
"""
from __future__ import annotations

import math

import pytest

from asena.nav.planner.one_shot import (
    ARRIVE_M,
    LEG_MAX_M,
    clip_polyline,
    plan_leg,
)

STRAIGHT = [[0.5, 0.0], [1.0, 0.0], [1.5, 0.0], [2.0, 0.0], [2.5, 0.0], [3.0, 0.0]]


def test_the_cap_is_two_metres() -> None:
    assert LEG_MAX_M == 2.0


def test_a_long_route_is_cut_at_the_cap() -> None:
    pts, length = clip_polyline(STRAIGHT, 2.0)
    assert length == pytest.approx(2.0)
    assert pts[-1] == pytest.approx([2.0, 0.0])


def test_the_cut_INTERPOLATES_rather_than_dropping_a_waypoint() -> None:
    """Dropping whole waypoints would make the cap mean "the last waypoint
    under 2 m" — at 0.25 m spacing that is anything from 1.75 to 2.0 m, and at
    coarser spacing anything at all. A cap that varies with waypoint spacing is
    not a cap."""
    coarse = [[1.4, 0.0], [2.8, 0.0]]          # 1.4 m apart
    pts, length = clip_polyline(coarse, 2.0)
    assert length == pytest.approx(2.0)
    assert pts[-1][0] == pytest.approx(2.0)    # a point that was NOT in the input


def test_a_short_route_is_left_alone() -> None:
    pts, length = clip_polyline([[0.4, 0.0], [0.8, 0.0]], 2.0)
    assert pts == [[0.4, 0.0], [0.8, 0.0]]
    assert length == pytest.approx(0.8)


def test_length_follows_the_polyline_not_the_straight_line() -> None:
    """A dog-leg around an obstacle is longer than its endpoints suggest, and
    capping on the straight-line distance would walk further than asked."""
    ell = [[0.0, 1.5], [1.5, 1.5]]             # 1.5 up then 1.5 across = 3.0 m
    _pts, length = clip_polyline(ell, 10.0)
    assert length == pytest.approx(3.0)
    assert math.hypot(1.5, 1.5) < 2.2          # the straight line is only ~2.1


def test_duplicate_points_do_not_consume_the_budget() -> None:
    pts, length = clip_polyline([[1.0, 0.0], [1.0, 0.0], [2.0, 0.0]], 2.0)
    assert length == pytest.approx(2.0)
    assert len(pts) == 2


def test_a_capped_leg_reports_what_is_left() -> None:
    leg = plan_leg(STRAIGHT, (3.0, 0.0))
    assert leg.capped and leg.ok
    assert leg.length_m == pytest.approx(2.0)
    assert leg.remaining_m == pytest.approx(1.0)


def test_a_leg_that_reaches_the_goal_is_not_capped() -> None:
    leg = plan_leg([[0.5, 0.0], [1.0, 0.0]], (1.0, 0.0))
    assert not leg.capped and leg.ok
    assert leg.remaining_m == pytest.approx(0.0, abs=1e-6)


def test_standing_on_the_goal_walks_nothing() -> None:
    leg = plan_leg(STRAIGHT, (0.1, 0.0))
    assert leg.arrived and not leg.ok and leg.waypoints == []


def test_no_route_is_reported_with_the_PLANNER_S_reason() -> None:
    """"I capped it" and "the planner clamped to its window" look identical in
    the output otherwise, and only one of them means the goal is still where
    the caller thinks it is."""
    leg = plan_leg([], (5.0, 0.0), plan_status="goal_unreachable")
    assert not leg.ok and "goal_unreachable" in leg.reason


def test_a_plan_that_stops_short_says_so_rather_than_claiming_the_cap() -> None:
    leg = plan_leg([[0.4, 0.0]], (5.0, 0.0), plan_status="clamped")
    assert not leg.capped
    assert "short" in leg.reason and "clamped" in leg.reason


def test_a_route_of_only_the_robots_own_position_is_refused() -> None:
    leg = plan_leg([[0.0, 0.0]], (3.0, 0.0))
    assert not leg.ok and "degenerate" in leg.reason


def test_the_arrive_threshold_matches_the_other_pipeline() -> None:
    """Two planners that disagree about "arrived" would hand the robot back and
    forth at the goal."""
    from asena.nav.planner.nav_fsm import ARRIVE_THRESH_M
    assert ARRIVE_M == ARRIVE_THRESH_M


def test_a_curved_route_keeps_its_shape_up_to_the_cap() -> None:
    """Obstacle avoidance is whatever A* found; the cap must not straighten it."""
    curve = [[0.5, 0.1], [1.0, 0.4], [1.5, 0.9], [2.0, 1.6]]
    pts, _ = clip_polyline(curve, 2.0)
    assert [p[1] for p in pts] == sorted(p[1] for p in pts)
    assert len(pts) >= 3, "the cap flattened the detour into a straight line"


# --- the facade side: the old pipeline must be untouched -------------------


def _facade_src() -> str:
    from pathlib import Path
    return (Path(__file__).resolve().parents[1]
            / "backends/g1_mujoco/nav_facade.py").read_text()


def test_the_receding_horizon_pipeline_is_still_there() -> None:
    """"Keep the old one, maybe someday revisit." Both must remain importable
    and wired — this is the test that fails if a later cleanup deletes them."""
    from asena.nav.planner import nav_fsm, route_keeper
    assert hasattr(nav_fsm, "NavFSM") and hasattr(route_keeper, "RouteKeeper")
    src = _facade_src()
    for action in ('"nav_set_goal"', '"nav_tick"', '"nav_leg"'):
        assert action in src, f"{action} disappeared from the facade"


def test_nav_leg_never_arms_the_fsm_but_does_retire_it() -> None:
    """The separation, sharpened by a recorded bag:
    read-only isolation was NOT enough — a RESUME-armed FSM campaign ran in
    parallel with the agent's legs and superseded 13 of them ~4 s in. The
    two pipelines share the DRIVE, so one must retire the other: nav_leg may
    ABANDON a live campaign (one commander at a time — which also stops the
    deck's tick loop), but must never CREATE one; nothing may be left for
    the next nav_tick to resume."""
    src = _facade_src()
    start = src.index('if action == "nav_leg":')
    body = src[start:src.index('if action in ("nav_set_goal"')]
    # CODE ONLY — the block's own comment names nav_set_goal to explain the
    # frame convention it copies, and scanning the prose failed on the
    # sentence describing the separation it is checking.
    code = "\n".join(ln for ln in body.splitlines()
                     if not ln.strip().startswith("#"))
    assert "set_goal" not in code, "nav_leg must never ARM the FSM"
    assert ".abandon(" in code, "the one-commander retirement is gone"
    assert "_route_keeper.clear()" in code


def test_the_nav_state_narration_is_off_but_the_alerts_are_not() -> None:
    """"Arrived", "Awaiting approval" and "Starting to move" are all visible
    from beside the robot; narrating every leg turns the voice into background
    noise, which is the fastest way to stop hearing the lines that matter.
    Battery-low and Halting are not intermediate steps and stay."""
    from pathlib import Path
    assert "ANNOUNCE_NAV_STATE = False" in _facade_src()
    drive = (Path(__file__).resolve().parents[1]
             / "backends/g1_real/sonic/drive_server.py").read_text()
    assert 'self.announce("batt"' in drive
    assert 'self.announce("halt"' in drive


def test_reset_map_clears_the_guard_as_well() -> None:
    """CLEAR left two pieces of guard state behind.

    `last_guard` is the record of the last trip and nothing cleared it, so the
    deck showed a red "stopped: imminent" from a previous run under a freshly
    cleared session — cosmetic, but it is what an operator reads to decide
    whether pressing GO is safe.

    `_guard_events` is not cosmetic: it is the queue nav_tick drains, and a
    "stop" left in it from the old session is delivered to the FIRST tick of
    the NEXT goal, sending an unrelated goal to EMERGENCY before the robot has
    moved. Same shape as the stale _pose_frame_changed flag.
    """
    src = _facade_src()
    start = src.index('if action == "reset_map":')
    # Bounded by the NEXT handler, not by a character count: a fixed window
    # means "the first N characters of this branch AND whatever follows it",
    # and two added comment lines pushed the code being asserted on out of
    # view. Same brittleness that broke test_plan_panel earlier.
    body = src[start:src.index("if action ==", start + 20)]
    code = "\n".join(ln for ln in body.splitlines()
                     if not ln.strip().startswith("#"))
    assert "_guard_events.clear()" in code
    assert "last_guard = None" in code
    assert '"guard"' in code, "the reply must say the guard was cleared"
