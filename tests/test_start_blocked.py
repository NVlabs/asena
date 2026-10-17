"""A robot parked close to a desk could not plan anywhere, and was told why
in a way that was both wrong and unactionable.

`_traversable` bans every cell within agent_radius of an obstacle. That
includes the cell the ROBOT IS STANDING IN, so A* returned [] with zero nodes
expanded, the caller reported "blocked", and the narrator rendered it as
"remembered obstacles wall off every route — pick a target in a different
direction, or closer". Every part of that sentence is misleading: it is not the
route, it is not the remembered map, and no target can help. The model
therefore retried different targets indefinitely.
"""
from __future__ import annotations

import math

import numpy as np

from asena.nav.map.occupancy import FREE, OCCUPIED, OccupancyGrid
from asena.nav.planner.astar import astar_grid, narrate, plan_to_goal

RES, HALF = 0.05, 3.5
N = int(2 * HALF / RES)
MID = N // 2


def _grid(obstacles=()) -> OccupancyGrid:
    st = np.full((N, N), FREE, np.uint8)
    for i0, i1, j0, j1 in obstacles:
        st[i0:i1, j0:j1] = OCCUPIED
    return OccupancyGrid(state=st, res=RES, half=HALF)


def _wall_beside_robot(gap_cells: int) -> OccupancyGrid:
    """A wall parallel to +x, `gap_cells` from the robot's row."""
    j = MID + gap_cells
    return _grid([(0, N, j, j + 2)])


def test_a_robot_inside_the_margin_can_still_ESCAPE() -> None:
    """0.20 m from a wall — well inside the 0.35 m margin, exactly how the
    robot sits when parked beside a desk. It must be able to walk AWAY, to a
    goal in open space."""
    g = _wall_beside_robot(gap_cells=4)          # 0.20 m
    assert g.dist[MID, MID] < 0.35, "fixture is not actually inside the margin"
    path, expanded = astar_grid(g, (MID, MID), (MID + 30, MID - 20),
                                agent_radius=0.35)
    assert path, "a robot standing next to a wall could not plan an escape"
    assert expanded > 0


def test_the_anneal_refuses_to_HUG_the_wall() -> None:
    """The first relaxation allowed the start's clearance EVERYWHERE, which
    authorised wall-hugging routes end to end — and the chunk checker and the
    20 Hz guard, still demanding the full margin, vetoed every one: four
    consecutive planned->blocked pairs in one recorded session, ten of twelve
    legs guard-killed, robot stuck with a frozen yellow trajectory. A goal
    that KEEPS the robot inside the margin a metre away is now refused by the
    planner itself, so nothing is promised that the executors will not honour.
    (Wall-adjacent goals still work through plan_to_goal's snap.)"""
    g = _wall_beside_robot(gap_cells=4)
    path, expanded = astar_grid(g, (MID, MID), (MID + 30, MID),
                                agent_radius=0.35)
    assert path == [] and expanded > 0


def test_the_escape_never_admits_a_gap_tighter_than_the_start() -> None:
    """The anneal tolerates the clearance the robot ALREADY HAS, never less —
    otherwise it becomes a way to squeeze through a doorway the robot does not
    fit in, which is the whole reason the margin exists."""
    g = _wall_beside_robot(gap_cells=4)          # start clearance ~0.20 m
    start_clear = float(g.dist[MID, MID])
    path, _ = astar_grid(g, (MID, MID), (MID + 30, MID - 20), agent_radius=0.35)
    worst = min(float(g.dist[i, j]) for i, j in path)
    assert worst >= start_clear - 1e-6, (
        f"routed through {worst:.3f} m, tighter than the start's {start_clear:.3f} m")


def test_the_escape_regains_full_margin_within_a_metre() -> None:
    """The anneal's whole point: tight cells are usable only NEAR the spot the
    robot already occupies. By a metre out the path must be at the full
    margin, or the planner is still writing cheques the guard will bounce."""
    g = _wall_beside_robot(gap_cells=4)
    path, _ = astar_grid(g, (MID, MID), (MID + 30, MID - 20), agent_radius=0.35)
    far = [(i, j) for i, j in path
           if math.hypot(i - MID, j - MID) * RES > 1.0]
    assert far, "the path never got a metre from the start"
    assert min(float(g.dist[i, j]) for i, j in far) >= 0.35 - 1e-6


def test_a_clear_start_is_unaffected() -> None:
    """The relaxation must fire ONLY when the start is refused; an ordinary
    plan keeps the full margin."""
    g = _grid()
    path, _ = astar_grid(g, (MID, MID), (MID + 30, MID), agent_radius=0.35)
    assert path
    assert min(float(g.dist[i, j]) for i, j in path) >= 0.35


def test_standing_ON_an_obstacle_is_still_refused() -> None:
    g = _grid([(MID - 2, MID + 2, MID - 2, MID + 2)])
    path, expanded = astar_grid(g, (MID, MID), (MID + 30, MID), agent_radius=0.35)
    assert path == [] and expanded == 0


def test_that_refusal_reports_start_blocked_not_blocked() -> None:
    """"Blocked" sends the model looking for another target. This one cannot be
    fixed by any target, and saying so is the difference between advice that
    can work and advice that cannot."""
    g = _grid([(MID - 2, MID + 2, MID - 2, MID + 2)])
    r = plan_to_goal(g, (1.5, 0.0), agent_radius=0.35)
    assert r.status == "start_blocked"
    assert not r.ok


def test_the_narration_stops_blaming_the_target() -> None:
    msg = narrate("start_blocked")
    assert "ROBOT is standing" in msg
    assert "every target fails identically" in msg
    # the advice that could never work must be gone from THIS verdict
    assert "different direction" not in msg


def test_a_genuinely_walled_off_route_still_says_blocked() -> None:
    """The old message is still right when it is right: the start is fine and
    a wall really does close every route."""
    g = _grid([(MID + 8, MID + 10, 0, N)])       # full-width wall ahead
    r = plan_to_goal(g, (2.5, 0.0), agent_radius=0.35)
    assert r.status in ("blocked", "goal_unreachable")
    if r.status == "blocked":
        assert "remembered obstacles" in narrate("blocked")


def test_expanded_zero_is_what_distinguishes_them() -> None:
    """The two cases are told apart by nodes_expanded, because a search that
    never started and a search that exhausted the map both return []."""
    g = _grid([(MID - 2, MID + 2, MID - 2, MID + 2)])
    assert plan_to_goal(g, (1.5, 0.0)).nodes_expanded == 0


# --- the three layers speak ONE rule ----------------------------------------


def test_the_checker_accepts_what_the_annealed_planner_produced() -> None:
    """The stuck signature from the bag: A* 'planned', check_path 'blocked',
    four times in a row, robot frozen. Whatever the planner emits from a tight
    start, the checker — given the same here-clearance — must accept."""
    from asena.nav.map.occupancy import check_path
    g = _wall_beside_robot(gap_cells=4)                  # 0.20 m from a wall
    here = float(g.dist[MID, MID])
    path, _ = astar_grid(g, (MID, MID), (MID + 30, MID - 20), agent_radius=0.35)
    assert path
    wps = [((i - MID) * RES, (j - MID) * RES) for i, j in path]
    v = check_path(g, wps, agent_radius=0.35, here_clearance_m=here)
    assert v.all_clear, (
        f"the verifier vetoed the planner's own escape: {v.clearance_m}")
    flat = check_path(g, wps, agent_radius=0.35)
    assert not flat.all_clear, (
        "if the flat check passes too, this test is proving nothing")


def test_the_guard_does_not_kill_an_escape_it_is_standing_in() -> None:
    """Ten of twelve legs ended 'stopped' on the bag, several with 'imminent
    (0.03 m, 0.10-0.28 m clear)' — the guard demanding the full margin in the
    first centimetres of a leg that was approved at the start's own clearance."""
    from asena.nav.planner.inflight import GuardState, guard_step
    g = _wall_beside_robot(gap_cells=4)
    wps = [(0.25 * k, -0.12 * k) for k in range(1, 9)]   # walking out at an angle
    drive = {"job_active": True, "job": {"tag": "t", "progress_m": 0.0}}
    v = guard_step(GuardState(), drive, g, wps, tag="t", agent_radius=0.35)
    assert not v.trip, f"guard killed the escape: {v.reason}"


def test_the_guard_still_trips_on_a_person_at_range() -> None:
    """The anneal must not blunt the brake: full margin applies beyond the
    escape neighbourhood, so something appearing on the path ahead trips
    exactly as before."""

    from asena.nav.map.occupancy import OCCUPIED
    from asena.nav.planner.inflight import GuardState, guard_step
    g = _wall_beside_robot(gap_cells=4)
    st = g.state.copy()
    # a person 1.5 m ahead, straddling the path
    pi = MID + int(1.5 / RES)
    st[pi - 3:pi + 3, MID - 14:MID - 6] = OCCUPIED
    g2 = type(g)(state=st, res=RES, half=HALF)
    wps = [(0.25 * k, -0.12 * k) for k in range(1, 9)]
    drive = {"job_active": True, "job": {"tag": "t", "progress_m": 0.0}}
    state = GuardState()
    tripped = False
    for _ in range(6):                                   # hysteresis needs ticks
        v = guard_step(state, drive, g2, wps, tag="t", agent_radius=0.35)
        tripped = tripped or v.trip
    assert tripped, "the anneal blunted the in-flight brake"


def test_a_one_cell_dip_at_the_nose_does_not_trip_the_guard() -> None:
    """The hair-trigger, reproduced: robot walking with ~0.16 m of clearance,
    the sweep claims 3 cm ahead has 0.15 — a one-cell wobble on a 5 cm grid
    built while moving. 'guard: imminent (0.03 m, 0.15 m clear)' stopped a leg
    the planner had passed as CLEAR (seen live). The anneal now spots
    `here` one resolution cell of tolerance; a REAL obstacle still collapses
    clearance far below that and trips exactly as before."""
    import numpy as np

    from asena.nav.map.occupancy import FREE, OCCUPIED, OccupancyGrid
    from asena.nav.planner.inflight import GuardState, guard_step
    st = np.full((N, N), FREE, np.uint8)
    j = MID + 4                                  # wall 0.20 m to the left
    st[0:N, j:j + 2] = OCCUPIED
    # one noisy cell pinching the path just ahead of the robot
    st[MID + 1, j - 1] = OCCUPIED
    g = OccupancyGrid(state=st, res=RES, half=HALF)
    wps = [(0.25 * k, 0.0) for k in range(1, 9)]
    drive = {"job_active": True, "job": {"tag": "t", "progress_m": 0.0}}
    v = guard_step(GuardState(), drive, g, wps, tag="t", agent_radius=0.35)
    assert not v.trip, f"one cell of noise stopped the leg: {v.reason}"


def test_a_real_obstacle_at_the_nose_still_stops() -> None:
    """The tolerance is one cell, not a licence: something actually IN the
    path collapses clearance toward zero and trips immediately."""
    import numpy as np

    from asena.nav.map.occupancy import FREE, OCCUPIED, OccupancyGrid
    from asena.nav.planner.inflight import GuardState, guard_step
    st = np.full((N, N), FREE, np.uint8)
    st[MID + 4:MID + 10, MID - 3:MID + 3] = OCCUPIED   # block dead ahead
    g = OccupancyGrid(state=st, res=RES, half=HALF)
    wps = [(0.25 * k, 0.0) for k in range(1, 9)]
    drive = {"job_active": True, "job": {"tag": "t", "progress_m": 0.0}}
    state = GuardState()
    tripped = False
    for _ in range(6):
        v = guard_step(state, drive, g, wps, tag="t", agent_radius=0.35)
        tripped = tripped or v.trip
    assert tripped, "the tolerance blunted the brake"
