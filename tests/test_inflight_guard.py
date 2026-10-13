"""In-flight guard (capra/nav/inflight.py).

Closes a real gap: the safety check ran ONCE before a chunk was submitted, and
the chunk then executed open-loop. The drive server has no lidar awareness —
it aborts only for "client heartbeat lost" and "odometry stale" — so a person
stepping in front was seen by the map, drawn on the deck, and acted on by
nothing.
"""

from __future__ import annotations

import numpy as np
import pytest

from capra.nav.map.occupancy import build_occupancy
from capra.nav.planner.inflight import (
    ACT_STOP,
    BLIND_TICKS,
    EMERGENCY_TIME_S,
    NOMINAL_SPEED_MS,
    TRIP_TICKS,
    GuardState,
    chunk_progress,
    guard_step,
    point_at,
    remaining_after,
    travelled_fraction,
)


def _grid(obstacles=None):
    pts = (np.asarray(obstacles, np.float32) if obstacles is not None
           else np.zeros((0, 2), np.float32))
    return build_occupancy(pts, res=0.05, half=3.5)


def _wall(x, n=400):
    return np.stack([np.full(n, x), np.linspace(-1.5, 1.5, n)], axis=-1)


_CHUNK = [(0.25, 0.0), (0.5, 0.0), (0.75, 0.0), (1.0, 0.0)]


def _active(progress=0.0, tag="t1"):
    """Raw job state. `progress` is the drive server's own reading — arclength
    from pts[0], entry leg excluded (drive_server.py FollowPathJob.__init__)."""
    return {"job_active": True,
            "job": {"tag": tag, "progress_m": progress, "type": "follow_path"}}


def _travelled(m, tag="t1", wps=None):
    """Drive state for a robot `m` metres along a STRAIGHT chunk from the anchor.

    Built the way FollowPathJob would, so the test is pinned to the real
    contract rather than to a number chosen to match the consumer:
      * `pts` are the waypoints in the odom frame (anchor at the odom origin,
        yaw 0, so the two frames coincide and the arithmetic stays readable);
      * `progress_m` is measured from `pts[0]`, because `cum[0] == 0` sits
        there — the robot -> pts[0] entry leg is reported once as `entry_m` and
        never added to `s`;
      * `odom.position` is where the robot actually is, which is what lets the
        guard place itself during the entry leg.
    """
    wps = wps or _CHUNK
    entry = np.hypot(*wps[0])
    return {"job_active": True,
            "odom": {"position": [float(m), 0.0, 0.0], "yaw": 0.0},
            "job": {"tag": tag, "type": "follow_path",
                    "pts": [[float(x), float(y)] for x, y in wps],
                    "progress_m": round(max(0.0, m - entry), 3)}}


# --------------------------------------------------------------------------- #
# remaining path
# --------------------------------------------------------------------------- #
def test_only_the_path_AHEAD_is_checked():
    """Checking the whole chunk is not merely wasteful: a waypoint already
    passed can be blocked the instant somebody steps in BEHIND it, and
    cancelling for an obstacle in the robot's wake is a false positive that
    looks exactly like a real one."""
    assert remaining_after(_CHUNK, 0.0) == _CHUNK
    assert remaining_after(_CHUNK, 0.6) == [(0.75, 0.0), (1.0, 0.0)]
    assert remaining_after(_CHUNK, 0.99) == [(1.0, 0.0)]
    assert remaining_after(_CHUNK, 5.0) == []


def test_travelled_fraction_is_reported_for_the_cockpit():
    assert travelled_fraction(_CHUNK, 0.0) == pytest.approx(0.0)
    assert travelled_fraction(_CHUNK, 0.5) == pytest.approx(0.5)
    assert travelled_fraction(_CHUNK, 99.0) == pytest.approx(1.0)
    assert travelled_fraction([], 0.0) == pytest.approx(1.0)


# --------------------------------------------------------------------------- #
# the thing it exists for
# --------------------------------------------------------------------------- #
def test_a_person_stepping_in_front_trips_the_guard():
    st = GuardState()
    blocked = _grid(_wall(0.7))
    for k in range(TRIP_TICKS):
        v = guard_step(st, _active(), blocked, _CHUNK)
    assert v.trip and "blocked" in v.reason


def test_one_bad_frame_does_not_stop_the_robot():
    """A guard that stutters gets switched off, and then protects nothing."""
    st = GuardState()
    assert not guard_step(st, _active(), _grid(_wall(0.7)), _CHUNK).trip
    assert not guard_step(st, _active(), _grid(), _CHUNK).trip
    assert st.blocked_ticks == 0, "a clear frame must reset the counter"


def test_the_guard_stops_for_a_person_it_is_about_to_walk_into():
    """The blockage distance must be measured from where the robot IS.

    `progress_m` is arclength from `pts[0]`; `remaining_after`/`point_at`
    measure it from the origin. Reading it raw put the robot |wps[0]| = 0.25 m
    behind itself, and ACT_STOP needs `dist < EMERGENCY_TIME_S *
    NOMINAL_SPEED_MS` = 0.28 m — so the inflation swallowed almost the entire
    emergency band. Here the robot is 0.75 m along with a person at 1.30 m:
    blocked ground starts 0.20 m ahead (0.57 s), which is a braking problem.
    Reading progress raw called it 0.45 m (1.29 s) — a routing problem — and
    ACT_REPLAN makes the facade splice a fresh follow_path and walk on.
    """
    st = GuardState()
    grid = _grid(_wall(1.30))
    for _ in range(TRIP_TICKS):
        v = guard_step(st, _travelled(0.75), grid, _CHUNK, tag="t1")
    assert v.trip
    assert v.block_dist_m == pytest.approx(0.20, abs=0.06), (
        f"measured from 0.25 m behind the robot: {v.block_dist_m:.2f} m")
    assert v.action == ACT_STOP, (
        f"{v.block_dist_m:.2f} m is {v.time_to_impact_s:.2f} s away at "
        f"{NOMINAL_SPEED_MS} m/s, inside the {EMERGENCY_TIME_S} s window")


def test_progress_is_read_in_the_drive_servers_units():
    """cum[0] == 0 at pts[0], so origin arclength is |wps[0]| + progress_m."""
    assert chunk_progress(_travelled(0.75), _CHUNK) == pytest.approx(0.75)
    assert chunk_progress(_travelled(1.00), _CHUNK) == pytest.approx(1.00)


def test_the_entry_leg_is_located_from_odom_not_from_progress():
    """`progress_m` is pinned to 0 for the whole approach to pts[0] — every
    segment projects to t=0 and `_project` returns max(self.s, best_s) — so the
    reading alone cannot say where on that leg the robot is. Distance still to
    run recovers it; without that the robot reads as sitting on the anchor and
    the guard sweeps ground it has already covered."""
    assert chunk_progress(_travelled(0.10), _CHUNK) == pytest.approx(0.10)
    assert chunk_progress(_travelled(0.00), _CHUNK) == pytest.approx(0.00)


def test_progress_falls_back_to_the_origin_without_odom():
    """Over-check rather than under-check when the state is missing fields."""
    assert chunk_progress(_active(0.0), _CHUNK) == pytest.approx(0.0)
    assert chunk_progress({}, _CHUNK) == pytest.approx(0.0)
    assert chunk_progress(_active(0.5), []) == pytest.approx(0.0)


def test_point_at_locates_the_robot_on_the_chunk():
    assert point_at(_CHUNK, 0.0) == pytest.approx((0.0, 0.0))
    assert point_at(_CHUNK, 0.5) == pytest.approx((0.5, 0.0))
    assert point_at(_CHUNK, 0.875) == pytest.approx((0.875, 0.0))
    assert point_at(_CHUNK, 99.0) == pytest.approx((1.0, 0.0))


def test_an_obstacle_already_passed_does_not_trip():
    """Robot is 0.8 m along a 1 m chunk; the wall is behind it.

    Must be posed in the drive server's units. Written as a raw
    `progress_m=0.8` this read as 1.05 m of origin arclength — past the end of
    the chunk — so it passed on "path complete" and never exercised the wall
    behind the robot at all.
    """
    st = GuardState()
    behind = _grid(_wall(0.3))
    for _ in range(TRIP_TICKS + 2):
        v = guard_step(st, _travelled(0.8), behind, _CHUNK, tag="t1")
    assert not v.trip and not v.done, v.reason


def test_a_flapping_map_cannot_disable_the_brake():
    """A blind tick used to reset blocked_ticks, and a sighted tick resets
    blind_ticks, so an ALTERNATING blind/blocked sequence reached neither
    threshold and the guard never tripped — indefinitely.

    That is the degraded-sensor condition BLIND_TICKS exists to cover: a person
    standing on the path while the map flaps either side of MAP_MAX_AGE_S. It
    failed silently, with last_guard reporting tripped: False throughout.
    """
    st = GuardState()
    blocked = _grid(_wall(0.7))
    for k in range(30):
        if k % 2 == 0:
            v = guard_step(st, _travelled(0.0), None, _CHUNK, tag="t1",
                           map_ok=False)
        else:
            v = guard_step(st, _travelled(0.0), blocked, _CHUNK, tag="t1")
        if v.trip:
            break
    assert v.trip, (
        f"30 alternating blind/blocked ticks and no brake "
        f"(blocked={st.blocked_ticks}, blind={st.blind_ticks})")
    assert k < 2 * TRIP_TICKS + 2, f"took {k} ticks to trip"


def test_a_blind_tick_does_not_count_as_clearance():
    """The counter must survive a dropped frame, not be reset by one."""
    st = GuardState()
    guard_step(st, _travelled(0.0), _grid(_wall(0.7)), _CHUNK, tag="t1")
    assert st.blocked_ticks == 1
    guard_step(st, _travelled(0.0), None, _CHUNK, tag="t1", map_ok=False)
    assert st.blocked_ticks == 1, "a blind tick erased the blocked evidence"


def test_a_clear_path_never_trips():
    st = GuardState()
    for _ in range(20):
        v = guard_step(st, _active(), _grid(), _CHUNK)
    assert not v.trip and v.reason == "clear"


# --------------------------------------------------------------------------- #
# blindness
# --------------------------------------------------------------------------- #
def test_losing_the_map_while_moving_eventually_stops_the_robot():
    """Moving without a map is not a safe default."""
    st = GuardState()
    for k in range(BLIND_TICKS):
        v = guard_step(st, _active(), None, _CHUNK)
    assert v.trip and "map unusable" in v.reason


def test_a_stale_map_counts_as_blind_even_if_a_grid_is_supplied():
    st = GuardState()
    for _ in range(BLIND_TICKS):
        v = guard_step(st, _active(), _grid(), _CHUNK, map_ok=False)
    assert v.trip


def test_blindness_tolerates_more_dropped_frames_than_obstacles():
    """A dropped frame is common and harmless; losing the sensor mid-stride is
    not, and for the first few hundred ms they look identical."""
    assert BLIND_TICKS > TRIP_TICKS


def test_a_recovered_map_clears_the_blind_counter():
    st = GuardState()
    for _ in range(BLIND_TICKS - 1):
        guard_step(st, _active(), None, _CHUNK)
    guard_step(st, _active(), _grid(), _CHUNK)
    assert st.blind_ticks == 0


# --------------------------------------------------------------------------- #
# not ours to cancel
# --------------------------------------------------------------------------- #
def test_it_stops_watching_when_the_job_ends():
    v = guard_step(GuardState(), {"job_active": False}, _grid(), _CHUNK)
    assert v.done and not v.trip


def test_it_does_not_cancel_somebody_elses_job():
    """A splice, or a human command. Stopping another controller's motion is
    worse than not guarding it — the operator would have no idea what did it."""
    st = GuardState()
    v = guard_step(st, _active(tag="other"), _grid(_wall(0.7)), _CHUNK, tag="t1")
    assert v.done and not v.trip


def test_a_completed_path_stops_the_watch_rather_than_tripping():
    v = guard_step(GuardState(), _active(progress=99.0), _grid(_wall(0.7)),
                   _CHUNK, tag="t1")
    assert v.done and not v.trip


def test_an_empty_chunk_is_done_not_blocked():
    v = guard_step(GuardState(), _active(), _grid(_wall(0.7)), [])
    assert v.done and not v.trip


def test_the_step_is_pure():
    """No sockets, no clock, no thread — so it tests without a robot, which is
    the only reason it could be written today."""
    import inspect

    from capra.nav.planner import inflight
    src = inspect.getsource(inflight)
    # IMPORTS, not substrings: the module docstring says "no sockets", which a
    # naive substring check flags as a socket.
    for forbidden in ("import zmq", "import socket", "import threading",
                      "import time", "import requests"):
        assert forbidden not in src


# --------------------------------------------------------------------------- #
# the interaction that nearly made the guard cancel everything
# --------------------------------------------------------------------------- #
def test_the_guard_budget_is_shorter_than_the_map_staleness_limit():
    """Arithmetic that has to hold, or the guard eats itself.

    The live loop must keep feeding the map while a chunk executes. For one
    commit the DECISION_HOLD_S pause skipped the whole tick — tmap.update()
    included — so the map went stale past MAP_MAX_AGE_S, the guard went blind,
    and BLIND_TICKS tripped it ~1.5 s into EVERY chunk. A display preference
    was silently cancelling all motion.

    This pins the numeric relationship: going blind must take longer than the
    map's own refresh, or ordinary jitter trips the guard.
    """
    from capra.nav.planner.inflight import BLIND_TICKS
    guard_hz, map_hz, map_max_age_s = 10.0, 10.0, 1.0
    blind_after_s = BLIND_TICKS / guard_hz
    assert blind_after_s > 1.0 / map_hz * 2, "one slow map tick would blind it"
    assert blind_after_s < map_max_age_s + 1.0, "too slow to matter"


def test_trip_is_fast_relative_to_a_chunk():
    """A 1 m chunk at 0.35 m/s runs ~3 s; a trip must be a small fraction."""
    assert TRIP_TICKS / 10.0 <= 0.3


# --------------------------------------------------------------------------- #
# urgency decides the response — SCAN-Planner's rule
# --------------------------------------------------------------------------- #
from capra.nav.planner.inflight import ACT_REPLAN  # noqa: E402

_LONG = [(0.5, 0.0), (1.0, 0.0), (1.5, 0.0), (2.0, 0.0), (2.5, 0.0)]


def _trip(grid, wps, progress=0.0):
    st = GuardState()
    for _ in range(TRIP_TICKS):
        v = guard_step(st, _active(progress=progress), grid, wps)
    return v


def test_a_distant_blockage_asks_for_a_REPLAN_not_a_stop():
    """Halting for every blockage makes the robot unusable near people, and a
    far one is a routing problem rather than a braking problem."""
    v = _trip(_grid(_wall(2.0)), _LONG)
    assert v.trip and v.action == ACT_REPLAN
    assert v.time_to_impact_s > EMERGENCY_TIME_S


def test_an_imminent_blockage_stops_without_trying_to_be_clever():
    """Below emergency time there is no time to think, and trying is how you
    arrive cleverly at the obstacle."""
    v = _trip(_grid(_wall(0.45)), _LONG)
    assert v.trip and v.action == ACT_STOP
    assert v.time_to_impact_s < EMERGENCY_TIME_S


def test_the_boundary_sits_where_scan_planner_puts_it():
    assert EMERGENCY_TIME_S == 0.8
    reach = EMERGENCY_TIME_S * NOMINAL_SPEED_MS
    assert 0.2 < reach < 0.4, f"emergency reach {reach:.2f} m"


def test_speed_is_assumed_HIGH_so_the_error_biases_to_stopping():
    """Over-estimating speed shortens time-to-impact and biases toward STOP,
    which is the safe direction to be wrong in."""
    assert NOMINAL_SPEED_MS >= 0.35


def test_blindness_still_stops_rather_than_replans():
    """There is nothing to replan AGAINST without a map."""
    st = GuardState()
    for _ in range(BLIND_TICKS):
        v = guard_step(st, _active(), None, _LONG)
    assert v.trip and v.action == ACT_STOP


def test_a_clear_path_asks_for_nothing():
    from capra.nav.planner.inflight import ACT_CONTINUE
    v = guard_step(GuardState(), _active(), _grid(), _LONG)
    assert v.action == ACT_CONTINUE and not v.trip


def test_the_block_distance_is_measured_from_the_ROBOT_not_the_origin():
    """Robot 1.5 m along; the wall at 2.0 m is 0.5 m away, not 2.0 m — get
    this wrong and a wall about to be hit reads as far and gets a replan."""
    v = _trip(_grid(_wall(2.0)), _LONG, progress=1.5)
    assert v.block_dist_m < 0.8, f"measured {v.block_dist_m:.2f} m"
    assert v.action == ACT_STOP
