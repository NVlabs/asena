"""Global router: the pure half of goto and walk, on synthetic grids. RAW map
frame throughout.
"""

from __future__ import annotations

import math

import numpy as np

from asena.nav.planner.global_route import leg_target, plan_route


def _grid(n=200):
    """20 m canvas at 0.1 m: two rooms joined by a 1.6 m door in a wall at
    x=0; everything seen except a margin."""
    hits = np.zeros((n, n), np.int32)
    seen = np.ones((n, n), np.int32)
    hits[98:102, :] = 5              # dividing wall (x = -0.2..0.2)
    hits[98:102, 92:108] = 0         # 1.6 m doorway at y ~ 0
    return hits, seen


def test_route_goes_through_the_door():
    hits, seen = _grid()
    r = plan_route(hits, seen, 0.1, 10.0, (-4.0, -6.0), (4.0, -6.0))
    assert r["status"] == "ok"
    # straight-line is 8 m through the wall; the door at y~0 forces a detour
    assert r["length_m"] > 12.0
    # the corridor must pass near the doorway
    assert any(abs(x) < 0.8 and abs(y) < 1.5 for x, y in r["waypoints"])


def test_goal_inside_wall_ends_beside_it():
    """A goal in a wall is routed to the nearest standable cell and
    flagged, instead of refused — the 'wall' can be the person the
    robot is sent back to. Refusal is kept for a goal deep inside a wall."""
    hits, seen = _grid()
    r = plan_route(hits, seen, 0.1, 10.0, (-4.0, 0.0), (0.0, -5.0))
    assert r["status"] == "ok" and r["goal_in_wall"] is True
    assert 0 < r["snapped_m"] <= 1.0
    ex, ey = r["waypoints"][-1]
    assert not (-0.2 <= ex <= 0.2), "the route ends outside the wall slab"
    hits[60:140, :] = 5                                       # an 8 m thick block
    deep = plan_route(hits, seen, 0.1, 10.0, (-6.0, 0.0), (0.0, -5.0))
    assert deep["status"] == "goal_blocked" and deep["goal_in_wall"] is True


def test_walled_off_goal_has_no_route():
    hits, seen = _grid()
    hits[98:102, :] = 5              # seal the door
    r = plan_route(hits, seen, 0.1, 10.0, (-4.0, 0.0), (4.0, 0.0))
    assert r["status"] == "no_route"


def test_unknown_space_is_reachable_but_dispreferred():
    """A frontier goal (unseen cells) must be plannable; but when a known
    corridor exists, the route prefers it over a shortcut through fog."""
    n = 200
    hits = np.zeros((n, n), np.int32)
    seen = np.ones((n, n), np.int32)
    seen[:, 120:] = 0                # everything beyond y=2 is unexplored
    r = plan_route(hits, seen, 0.1, 10.0, (0.0, 0.0), (0.0, 5.0))
    assert r["status"] == "ok"       # into the fog is allowed
    assert r["length_m"] >= 4.9


def test_leg_target_walks_the_corridor():
    wps = [[0.0, 0.0], [3.0, 0.0], [3.0, 3.0]]
    x, y = leg_target(wps, leg_m=4.0)
    assert math.isclose(x, 3.0, abs_tol=1e-6)
    assert math.isclose(y, 1.0, abs_tol=1e-6)
    # shorter than the corridor start-to-first-bend
    x, y = leg_target(wps, leg_m=1.5)
    assert math.isclose(x, 1.5, abs_tol=1e-6) and abs(y) < 1e-6
    # beyond the end clamps to the goal
    x, y = leg_target(wps, leg_m=99.0)
    assert (x, y) == (3.0, 3.0)


def test_height_plane_walls_beat_noise_hits():
    """Building-level routing: with a height plane, band-noise hits must not
    block goals or corridors — only walls do (the live 'room centroid sits
    inside mapped obstacle' failure)."""
    n = 200
    hits = np.zeros((n, n), np.int32)
    seen = np.ones((n, n), np.int32)
    hits[:, :] = 3                      # noise EVERYWHERE (worst case)
    height = np.zeros((n, n), np.int32)
    height[98:102, 0:96] = 20           # a real wall with a wide opening
    height[98:102, 104:200] = 20
    r = plan_route(hits, seen, 0.1, 10.0, (-4.0, 0.0), (4.0, 0.0),
                   height_dm=height)
    assert r["status"] == "ok", r["status"]
    assert any(abs(x) < 0.8 for x, y in r["waypoints"])  # went through the gap


# ---- breadcrumbs: the robot's own track outranks the inflation --------------

def _narrow_door_grid(n=200):
    """Two rooms joined by a door the router's inflation CLOSES.

    In the field this happens to ~0.9 m doors through downsample alignment
    (0.2 m planning cells sample the 0.1 m grid, and frame cells land either
    side) plus dilation — which is how the elevator return could
    not route back through the doorway the robot had just walked out of, and
    A* gambled a 42.7 m unseen hook instead. Synthetic grids can't control
    alignment, so this door is narrow enough (0.4 m) that closure is
    deterministic; the principle under test is the same — the local planner
    (5 cm grid, annealed clearance) threaded it, so the robot's track
    through it is PROOF it fits."""
    hits = np.zeros((n, n), np.int32)
    seen = np.ones((n, n), np.int32)
    hits[98:102, :] = 5              # dividing wall (x = -0.2..0.2)
    hits[98:102, 99:103] = 0         # 0.4 m doorway at y ~ 0
    return hits, seen


def test_a_real_door_closes_without_breadcrumbs():
    hits, seen = _narrow_door_grid()
    r = plan_route(hits, seen, 0.1, 10.0, (-4.0, 0.0), (4.0, 0.0))
    assert r["status"] == "no_route", (
        "if this ever routes, the inflation changed — rethink the carve")


def test_the_robots_own_track_reopens_its_door():
    hits, seen = _narrow_door_grid()
    walked = [(x, 0.0) for x in np.arange(-4.0, 4.01, 0.15)]
    r = plan_route(hits, seen, 0.1, 10.0, (-4.0, 0.0), (4.0, 0.0),
                   walked_xy=walked)
    assert r["status"] == "ok", r
    assert r["length_m"] < 10.0, f"took a detour despite the proven door: {r}"
    assert any(abs(x) < 0.5 and abs(y) < 0.6 for x, y in r["waypoints"]), (
        "route did not pass through the doorway the robot walked")


def test_breadcrumbs_do_not_carve_walls_never_walked():
    """A track elsewhere must not open the door — only cells the CENTRE
    actually occupied become passable."""
    hits, seen = _narrow_door_grid()
    walked = [(-4.0 + 0.15 * k, -6.0) for k in range(20)]   # far from the door
    r = plan_route(hits, seen, 0.1, 10.0, (-4.0, 0.0), (4.0, 0.0),
                   walked_xy=walked)
    assert r["status"] == "no_route"


def test_breadcrumbs_also_count_as_seen():
    """Walked ground in fog costs like known floor, not UNKNOWN_COST — the
    robot has SEEN it with its own feet."""
    hits = np.zeros((200, 200), np.int32)
    seen = np.zeros((200, 200), np.int32)         # everything fog
    seen[80:120, 80:120] = 1                       # a small seen island
    walked = [(x, 0.0) for x in np.arange(-4.0, 4.01, 0.15)]
    r = plan_route(hits, seen, 0.1, 10.0, (-4.0, 0.0), (4.0, 0.0),
                   walked_xy=walked)
    assert r["status"] == "ok"
    # the walked line is ~8 m; an unknown-cost route would read ~4x that in
    # planner cost but length_m reports metres — assert the route follows
    # the walked line rather than detouring
    assert r["length_m"] < 10.0
