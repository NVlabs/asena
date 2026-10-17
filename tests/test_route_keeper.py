"""RouteKeeper — route commitment with hysteresis.

The property: a committed route survives map twitches. It is displaced only
by being blocked, consumed, or beaten SUBSTANTIALLY (ratio AND margin) — a
near-tied alternative flipping sides must not swerve the robot.
"""

from __future__ import annotations

from asena.nav.planner.route_keeper import RouteKeeper


def _straight(n=10, step=0.25, y=0.0):
    return [(i * step, y) for i in range(1, n + 1)]


def test_first_plan_is_committed():
    k = RouteKeeper()
    route, switched, why = k.decide((0, 0), _straight(), None)
    assert switched and route == _straight()
    assert "new route" in why


def test_near_tied_fresh_route_does_not_displace():
    """The swerve bug: a detour of almost-equal length flips sides on a map
    twitch. Hysteresis must keep the committed route."""
    k = RouteKeeper()
    k.decide((0, 0), _straight(), None)
    wiggle = [(x, 0.1) for x, _ in _straight()]        # same length-ish
    route, switched, why = k.decide((0, 0), wiggle, True)
    assert not switched, why
    assert route[0][1] == 0.0                           # still the old route
    assert "kept" in why


def test_blocked_committed_route_is_replanned():
    k = RouteKeeper()
    k.decide((0, 0), _straight(), None)
    detour = [(x, 1.0) for x, _ in _straight()]
    route, switched, why = k.decide((0, 0), detour, False)
    assert switched and route == detour
    assert "blocked" in why


def test_substantially_shorter_fresh_route_wins():
    k = RouteKeeper()
    long_way = [(0, i * 0.25) for i in range(1, 21)] + \
               [(i * 0.25, 5.0) for i in range(1, 21)]  # ~10 m dogleg
    k.decide((0, 0), long_way, None)
    direct = _straight(10)                              # 2.5 m
    route, switched, why = k.decide((0, 0), direct, True)
    assert switched and route == direct
    assert "switched" in why


def test_progress_trims_the_committed_route():
    """Walked waypoints fall off the front; the keeper never re-issues them
    (a re-issued passed waypoint is a robot walking backwards)."""
    k = RouteKeeper()
    k.decide((0, 0), _straight(10), None)               # 0.25 .. 2.5
    rem = k.remaining((1.0, 0.0))                       # standing at wp 4
    assert rem[0][0] > 1.0                              # only forward remains
    route, switched, _ = k.decide((1.0, 0.0), _straight(10), True)
    assert not switched
    assert all(x > 1.0 for x, _ in route)


def test_consumed_route_replans():
    k = RouteKeeper()
    k.decide((0, 0), _straight(2), None)                # 0.5 m stub
    route, switched, why = k.decide((0.5, 0.0), _straight(10), True)
    assert switched and "new route" in why


def test_clear_forgets_everything():
    k = RouteKeeper()
    k.decide((0, 0), _straight(), None)
    k.clear()
    assert k.remaining((0, 0)) == []
