"""The corrected trajectory is what REACHES THE DRIVE SERVER.

Every truncate/repair check so far went through `vln_traj_plan`, which is
read-only and never touches the drive server. So the thing actually proven was
"the planner computes a correction" — not "the correction is what executes".
Those are different claims, and only the second one keeps the robot off the
table. The gap is invisible on hardware too: when the lane is clear the planner
returns the chunk unchanged, so a facade that ignored the plan entirely would
look identical in every log until the one run where it mattered.

These drive the real `vln_traj_execute` against a fake drive server and a fake
lidar, and assert on the waypoints the drive server was HANDED.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backends/g1_mujoco"))
from nav_facade import NavFacade  # noqa: E402


import pytest as _pytest


@_pytest.fixture(autouse=True)
def _enabled_guard():
    """These tests exercise the guard's ACTING machinery — stop retries,
    reroutes, verdict recording. Observe-only is the runtime DEFAULT, so the
    scenario opts in here, once, instead of six call sites each remembering
    to."""
    from nav_facade import NavFacade
    NavFacade.guard_enabled = True
    yield
    NavFacade.guard_enabled = False


class _FakeDrive:
    def __init__(self):
        self.calls = []

    def guard(self, st=None):
        return None                      # armed and ready

    def state(self):
        return {"odom": {"position": [0.0, 0.0, 0.79], "rpy": [0.0, 0.0, 0.0]}}

    def call(self, action, params=None):
        self.calls.append((action, params or {}))
        return {"status": "ok", "accepted": {"path_len_m": 1.0}}

    def wait_result(self, timeout_s=90.0):
        return {"status": "done", "traveled_m": 1.0}


class _FakeLidar:
    """Returns a wall of points at `wall_x` metres ahead."""

    def __init__(self, wall_x: float = 1.2, n: int = 1400):
        # Lidar frame: body z = lidar z + tz(1.265), so -0.5 lands at 0.765 m —
        # inside the 0.30-1.70 m obstacle band.
        ys = np.linspace(-1.0, 1.0, n)
        pts = np.stack([np.full(n, wall_x), ys, np.full(n, -0.5),
                        np.zeros(n)], axis=1)
        self._pts = pts.astype(np.float32)

    def latest(self):
        return ({"frame": "flu", "rpy": None}, self._pts, 0.05)


def _facade(lidar=None):
    import collections
    f = NavFacade.__new__(NavFacade)
    f.drive = _FakeDrive()
    f._path_total = 0.0
    f.lidar = lidar
    # __new__ skips __init__, so without this every facade in the suite shares
    # the class-level deque and one test's guard event leaks into the next.
    f._guard_events = collections.deque(maxlen=16)
    return f


def _straight(dist: float, n: int = 4):
    return [[dist * k / n, 0.0, 0.0] for k in range(1, n + 1)]


def _sent(f):
    action, params = f.drive.calls[-1]
    assert action == "follow_path"
    return params["waypoints"]


def test_blocked_chunk_reaches_the_drive_server_shortened():
    """A chunk aimed through a wall must arrive at the drive server SHORTER."""
    f = _facade(_FakeLidar(wall_x=1.2))
    out = f.vln_traj_execute({"waypoints": _straight(2.4), "wait": False})
    assert out["status"] == "ok"
    sent = _sent(f)
    assert len(sent) < 4, f"full chunk was forwarded unmodified: {sent}"
    # Nothing sent may sit past the wall.
    assert max(w[0] for w in sent) < 1.2


def test_a_clear_chunk_is_forwarded_untouched():
    """The correction must not cost anything when there is nothing to correct —
    otherwise every clear chunk pays for the safety layer."""
    f = _facade(_FakeLidar(wall_x=3.2))
    f.vln_traj_execute({"waypoints": _straight(1.0), "wait": False,
                        "final": True})
    sent = _sent(f)
    assert len(sent) == 4
    assert sent[-1] == [1.0, 0.0, 0.0]


def test_fully_blocked_chunk_commands_nothing_at_all():
    """Refusal must reach the drive server as SILENCE, not as a short walk."""
    f = _facade(_FakeLidar(wall_x=0.55))
    out = f.vln_traj_execute({"waypoints": _straight(2.0), "wait": False})
    assert out["status"] == "blocked"
    assert not any(a == "follow_path" for a, _ in f.drive.calls), \
        "a refused chunk still commanded motion"


def test_stale_cloud_refuses_rather_than_trusting_it():
    """Fail CLOSED: an old cloud is not evidence the lane is clear."""
    class _Stale(_FakeLidar):
        def latest(self):
            return ({"frame": "flu", "rpy": None}, self._pts, 5.0)

    f = _facade(_Stale(wall_x=3.2))
    out = f.vln_traj_execute({"waypoints": _straight(1.0), "wait": False})
    assert out["status"] == "blocked"
    assert not any(a == "follow_path" for a, _ in f.drive.calls)


def test_enforcement_is_on_by_default():
    """The caller does not have to opt in. _submit_leg never passes
    `enforce`, so a default of False would silently disable the whole layer."""
    f = _facade(_FakeLidar(wall_x=1.2))
    f.vln_traj_execute({"waypoints": _straight(2.4), "wait": False})
    assert f._last_plan.get("decision") in ("truncated", "repaired", "blocked")


def test_no_lidar_passes_through_rather_than_refusing():
    """Without a cloud the facade has no authority to veto — it must not
    silently become a stop-everything gate on rigs with no lidar."""
    f = _facade(None)
    out = f.vln_traj_execute({"waypoints": _straight(2.4), "wait": False})
    assert out["status"] == "ok"
    assert len(_sent(f)) == 4


def _fwd_path(n=6, step=0.3):
    """NB not `_straight` — that name is already taken above with a different
    signature, and redefining it silently rebound it for every test in the
    file (module-level defs are last-one-wins, wherever they sit)."""
    return [[round(step * (i + 1), 3), 0.0, 0.0] for i in range(n)]


def test_a_chunk_that_only_SHORTENS_still_executes() -> None:
    """A straight leg into a wall is cut short in place, never moved sideways."""
    f = _facade(_FakeLidar(wall_x=1.2))
    r = f.vln_traj_execute({"waypoints": _fwd_path(), "wait": False})
    assert r["status"] == "ok", r
    sent = f.drive.calls[-1][1]["waypoints"]
    assert len(sent) < len(_fwd_path())          # truncated at the wall
    assert all(abs(w[1]) < 1e-6 for w in sent)   # ...and not moved sideways


# --------------------------------------------------------------------------- #
# the remembered map in the DECISION path (not just the display)
# --------------------------------------------------------------------------- #
def _tmap_with_wall(wall_x: float, *, pose=(0.0, 0.0, 0.0), n: int = 900):
    """A terrain map holding a wall at `wall_x` in WORLD coordinates."""
    import threading

    from capra.nav.map.terrain_map import LocalTerrainMap

    m = LocalTerrainMap(half_extent_m=4.0, res_m=0.05, min_hits=1,
                        decay_after_s=1e9, self_radius_m=0.0,
                        assume_ground_z=0.0, sensor_height_m=1.24)
    ys = np.linspace(-1.0, 1.0, n)
    pts = np.stack([np.full(n, wall_x - pose[0]), ys - pose[1],
                    np.full(n, 0.6)], axis=1)
    m.update(pts.astype(np.float64), pose, t=0.0)
    return m, threading.Lock()


def test_the_checker_uses_the_remembered_map_when_it_has_one():
    """The point of the whole exercise: until this, LocalTerrainMap fed only
    the panel, and the grid that GATES MOTION was built from the latest sweep —
    inheriting exactly the blindness the map exists to remove."""
    f = _facade(_FakeLidar(wall_x=3.2))          # sweep says the lane is clear
    f._tmap, f._tmap_lock = _tmap_with_wall(1.2)  # memory says there is a wall
    f._tmap_t = time.time()
    wps, info = f._plan_chunk(_straight(2.0), agent_radius=0.35)
    assert info["grid_source"] == "memory"
    assert info["decision"] != "clear", "walked into a remembered obstacle"


def test_it_falls_back_to_the_sweep_rather_than_to_an_empty_grid():
    """An empty grid reads as all-clear. Failing to the previous behaviour is
    the only safe fallback when the map is absent or still filling."""
    f = _facade(_FakeLidar(wall_x=1.2))
    f._tmap = f._tmap_lock = None
    _, info = f._plan_chunk(_straight(2.0), agent_radius=0.35)
    assert info["grid_source"] == "sweep"
    assert info["decision"] != "clear"


def test_a_stale_map_is_not_trusted():
    """A dead live-plan thread leaves a perfectly plausible grid that has
    stopped tracking the world — the checker would clear paths against a
    remembered room the robot has since left."""
    f = _facade(_FakeLidar(wall_x=1.2))
    f._tmap, f._tmap_lock = _tmap_with_wall(3.2)
    f._tmap_t = time.time() - 30.0
    _, info = f._plan_chunk(_straight(2.0), agent_radius=0.35)
    assert info["grid_source"] == "sweep"
    assert info["map_age_s"] > 10
    assert info["decision"] != "clear", "sweep still sees the near wall"


def test_an_empty_room_still_uses_the_map():
    """Cell count was the wrong gate: an empty room legitimately has almost no
    obstacle cells, and falling back there abandons memory precisely where it
    is free."""
    import threading

    from capra.nav.map.terrain_map import LocalTerrainMap
    f = _facade(_FakeLidar(wall_x=3.2))
    f._tmap = LocalTerrainMap(half_extent_m=4.0, res_m=0.05, min_hits=1,
                              assume_ground_z=0.0)
    f._tmap_lock = threading.Lock()
    f._tmap_t = time.time()
    _, info = f._plan_chunk(_straight(2.0), agent_radius=0.35)
    assert info["grid_source"] == "memory"


def test_the_map_grid_is_rendered_into_the_ANCHOR_frame():
    """The frame seam, on the memory path. Cells are world-anchored, so the
    grid must be rendered at the ANCHOR pose — render at the wrong pose and the
    obstacles sit metres from where the waypoints think they are, silently."""
    # Robot has walked 1.0 m past the anchor; wall is 2.2 m from the ANCHOR.
    anchor = {"x": 0.0, "y": 0.0, "yaw": 0.0}
    f = _facade(_FakeLidar(wall_x=3.2))
    f._tmap, f._tmap_lock = _tmap_with_wall(2.2)
    f._tmap_t = time.time()
    f._base_xy_yaw = lambda: (1.0, 0.0, 0.0)

    wps, info = f._plan_chunk(_straight(3.0), agent_radius=0.35,
                              anchor=anchor, anchor_dated=True)
    assert info["grid_source"] == "memory"
    assert info["frame"] == "anchor"
    g = info["grid"]
    assert g.state_at(np.array([[2.2, 0.0]]))[0] == 1, "wall not at anchor-frame 2.2 m"
    assert g.state_at(np.array([[1.0, 0.0]]))[0] != 1, "phantom wall at the robot"


# --------------------------------------------------------------------------- #
# the in-flight guard must not break the thing it guards
# --------------------------------------------------------------------------- #
def test_a_chunk_still_executes_when_the_guard_cannot_start():
    """No map, no pose, no drive state: the chunk has ALREADY passed its
    pre-submit check, so refusing all motion whenever the watcher hiccups
    trades a real capability for a hypothetical one. Report loudly instead."""
    f = _facade(_FakeLidar(wall_x=3.2))
    f._tmap = f._tmap_lock = None
    out = f.vln_traj_execute({"waypoints": _straight(1.0)})
    assert out["status"] == "ok"
    assert "UNWATCHED" in out.get("guard", ""), out.get("guard")


def test_an_unwatched_chunk_says_so_in_the_reply():
    """Silence would look identical to a healthy guard — which is how a safety
    feature quietly stops existing."""
    f = _facade(_FakeLidar(wall_x=3.2))
    f._tmap = f._tmap_lock = None
    out = f.vln_traj_execute({"waypoints": _straight(1.0)})
    assert out["guard"] and out["guard"] != "started"


# --------------------------------------------------------------------------- #
# the FSM on the facade
# --------------------------------------------------------------------------- #
def test_the_goal_is_held_across_calls():
    f = _facade(_FakeLidar(wall_x=3.2))
    assert f.dispatch("nav_set_goal", {"x": 2.0, "y": 0.5})["status"] == "ok"
    assert f.dispatch("nav_state", {})["fsm"]["goal"] == (2.0, 0.5)


def test_a_bad_goal_is_refused_rather_than_coerced():
    f = _facade(_FakeLidar(wall_x=3.2))
    out = f.dispatch("nav_set_goal", {"x": "over there"})
    assert out["status"] == "error"


def test_nav_tick_without_execute_commands_nothing():
    """Ticking reports what it WOULD do; only execute=true acts. The caller
    ticking is the caller consenting, each time."""
    f = _facade(_FakeLidar(wall_x=3.2))
    f.dispatch("nav_set_goal", {"x": 2.0, "y": 0.0})
    out = f.dispatch("nav_tick", {})
    assert out["command"] == "plan"
    assert not f.drive.calls, "ticking moved the robot"


def test_a_guard_stop_is_consumed_once():
    """One trip must be acted on once, not re-litigated on every later tick —
    otherwise the FSM re-enters EMERGENCY forever."""
    f = _facade(_FakeLidar(wall_x=3.2))
    f.dispatch("nav_set_goal", {"x": 2.0, "y": 0.0})
    f._guard_events.append("stop")
    assert f.dispatch("nav_tick", {})["command"] == "stop"
    assert not f._guard_events
    out = f.dispatch("nav_tick", {})
    assert out["fsm"]["state"] == "emergency"
    assert out["command"] == "none", "emergency must not re-issue a stop"


def test_emergency_needs_a_new_goal_even_through_the_facade():
    f = _facade(_FakeLidar(wall_x=3.2))
    f.dispatch("nav_set_goal", {"x": 2.0, "y": 0.0})
    f._guard_events.append("stop")
    f.dispatch("nav_tick", {})
    for _ in range(5):
        assert f.dispatch("nav_tick", {})["command"] == "none"
    f.dispatch("nav_set_goal", {"x": 2.0, "y": 0.0})
    assert f.dispatch("nav_tick", {})["command"] == "plan"


def test_abandon_clears_the_goal():
    f = _facade(_FakeLidar(wall_x=3.2))
    f.dispatch("nav_set_goal", {"x": 2.0, "y": 0.0})
    f.dispatch("nav_abandon", {"reason": "operator"})
    assert f.dispatch("nav_state", {})["fsm"]["goal"] is None


def test_the_reroute_bound_is_wide_enough_to_pass_a_person():
    """A bound tighter than the geometry rejects every detour, and the guard
    then stops instead of going around — observed live as "would REROUTE" with
    zero reroute waypoints.

    Passing an obstacle needs AGENT_RADIUS of lateral offset from it PLUS the
    obstacle's own half-width. A person is 0.25-0.30 m, so the requirement is
    0.60-0.65 m; the original 0.6 m cap sat exactly on it.
    """
    from capra.nav.map.footprint import AGENT_RADIUS_M
    person_radius = 0.30
    needed = AGENT_RADIUS_M + person_radius
    assert NavFacade.REROUTE_MAX_DEV_M > needed, (
        f"cap {NavFacade.REROUTE_MAX_DEV_M} m cannot clear a person "
        f"needing {needed:.2f} m")


def test_the_reroute_bound_is_still_a_nudge_not_a_new_route():
    """The other side of it: the gate approved an endpoint, and a detour large
    enough to be a different journey is motion authority nobody granted."""
    assert NavFacade.REROUTE_MAX_DEV_M <= 1.2
    assert NavFacade.REROUTE_ENDPOINT_TOL_M <= 0.3, "must still ARRIVE"


def _person(cx, cy, r=0.28, n=1200, seed=0):
    rng = np.random.default_rng(seed)
    a = rng.uniform(0, 2 * np.pi, n)
    rad = r * np.sqrt(rng.uniform(0, 1, n))
    return np.stack([cx + rad * np.cos(a), cy + rad * np.sin(a)],
                    -1).astype(np.float32)


def test_a_blocked_endpoint_is_reported_as_such_not_as_a_narrow_bound():
    """Two failures that look identical on a panel and mean opposite things.

    Someone standing ON the chunk's last waypoint makes a detour IMPOSSIBLE —
    the contract is to arrive there. Reporting that as "no detour within
    REROUTE_MAX_DEV_M" sends whoever is debugging to widen a bound that is not
    the cause, which is exactly what happened live at reach 1.0 m.
    """
    from capra.nav.map.footprint import AGENT_RADIUS_M
    from capra.nav.map.occupancy import build_occupancy

    grid = build_occupancy(_person(1.0, 0.0), res=0.05, half=3.5)
    chunk = [[0.25, 0.0], [0.5, 0.0], [0.75, 0.0], [1.0, 0.0]]   # ends ON them
    out, why = _facade()._reroute_why(grid, chunk, AGENT_RADIUS_M, None)
    assert out is None
    assert "endpoint" in why, f"reason blames the wrong thing: {why!r}"
    assert str(NavFacade.REROUTE_MAX_DEV_M) not in why, (
        f"named the deviation bound for a blocked endpoint: {why!r}")


def test_a_detour_appears_once_the_chunk_ends_past_the_obstacle():
    """The same person, the same bound — only the endpoint moved."""
    from capra.nav.map.footprint import AGENT_RADIUS_M
    from capra.nav.map.occupancy import build_occupancy

    grid = build_occupancy(_person(1.0, 0.0), res=0.05, half=3.5)
    chunk = [[0.25 * k, 0.0] for k in range(1, 9)]               # ends at 2.0 m
    out, why = _facade()._reroute_why(grid, chunk, AGENT_RADIUS_M, None)
    assert out, f"no detour around a person at 1.0 m with a 2.0 m chunk: {why}"
    assert max(abs(p[1]) for p in out) > 0.3, "detour never left the line"


def test_a_reroute_may_exceed_the_eight_waypoint_horizon():
    """The one exception to the trajectory contract, and it has to be.

    Plans are cut at MAX_WP * STEP_M = 2.0 m, but a reroute's whole contract is
    to END where the already-approved chunk was going, and a chunk can be
    longer than that. A truncated detour fails the endpoint test every time, so
    the guard would stop instead of going around — the exact failure the
    REROUTE_MAX_DEV_M bug produced, arriving by a different route.
    """
    import inspect
    import math

    from capra.nav.map.footprint import AGENT_RADIUS_M
    from capra.nav.map.occupancy import build_occupancy
    from capra.nav.planner.astar import HORIZON_M

    src = inspect.getsource(NavFacade._reroute_why)
    assert "max_wp" in src, "reroute inherits the 2 m horizon and cannot arrive"

    # A clear field: the detour is not the point here, arriving is.
    grid = build_occupancy(np.zeros((0, 2), np.float32), res=0.05, half=3.5)
    chunk = [[1.0, 0.0], [2.0, 0.0], [3.0, 0.0]]      # 3.0 m > HORIZON_M
    assert math.hypot(*chunk[-1]) > HORIZON_M
    out = _facade()._reroute(grid, chunk, AGENT_RADIUS_M, None)
    assert out, "no detour produced for a clear 3 m chunk"
    assert math.hypot(out[-1][0] - 3.0, out[-1][1]) <= NavFacade.REROUTE_ENDPOINT_TOL_M, (
        f"reroute ended at {out[-1]}, short of the approved endpoint")


def test_the_live_guard_only_speaks_about_a_current_chunk():
    """Measured live: "WOULD STOP (imminent), clear 0.05 m" sat frozen on the
    panel while the map churned 75 cells a tick, because it described a chunk
    from six minutes earlier. The verdict was being recomputed every tick — it
    was a live reading of a dead question, which reads as a guard that hung.

    A chunk is at most HORIZON_M (2 m), about 6 s of travel, so the bound has
    to comfortably cover an executing chunk and nothing like six minutes.
    """
    import inspect

    from capra.nav.planner.astar import HORIZON_M
    from capra.nav.planner.inflight import NOMINAL_SPEED_MS

    bound = NavFacade.GUARD_PREVIEW_MAX_AGE_S
    travel_s = HORIZON_M / NOMINAL_SPEED_MS
    assert bound > travel_s, (
        f"{bound} s would blank the verdict on a chunk still under the robot "
        f"({travel_s:.1f} s of travel)")
    # The window has to cover the OPERATOR, not just the robot: press a probe,
    # stand up, walk into the path, look at the screen. At 20 s the verdict —
    # and with it the block ring and the detour — had always expired by the
    # time there was anything to see, which read as a rendering bug.
    assert bound >= 60.0, (
        f"{bound} s expires before an operator can walk into the path")
    assert bound <= 180.0, f"{bound} s is long enough to describe a dead chunk"

    src = inspect.getsource(NavFacade._start_live_plan)
    assert "chunk_age <= self.GUARD_PREVIEW_MAX_AGE_S" in src, \
        "the live guard publishes verdicts about chunks of any age"
    assert '"chunk_age_s"' in src, "a verdict with no subject is unreadable"


def test_every_published_decision_carries_a_timestamp():
    """The age gate needs one, and only the goal path set it.

    A chunk from vln_traj_plan reached the live guard with no `t`, so the gate
    computed `now - 0` — 56 years — and published no verdict for the one path
    an operator actually probes. The gate looked like it worked (stale verdicts
    did vanish) while having silently deleted the feature.
    """
    f = _facade(_FakeLidar(wall_x=3.2))
    f._plan_pub = None
    f._decision_t = 0.0
    out = f._publish_plan({"kind": "traj", "decision": "clear"},
                          [[0.25, 0.0], [0.5, 0.0]])
    assert out.get("t"), "a published decision has no timestamp"
    assert abs(out["t"] - time.time()) < 5.0

    # An explicit t is not overwritten — the goal path sets its own.
    keep = time.time() - 42.0
    out2 = f._publish_plan({"kind": "goal", "t": keep}, [[0.25, 0.0]])
    assert out2["t"] == keep


def test_a_distant_block_is_not_reported_as_imminent():
    """Standing at the far end of a 2 m chunk gives a time-to-impact of 4 s and
    was reported as "WOULD STOP (imminent)".

    Two stops with opposite meanings shared one label:
      imminent  — no TIME to route around it (TTI < EMERGENCY_TIME_S)
      no_detour — plenty of time, nowhere to go (the endpoint is occupied)

    Calling the second one imminent sends the operator looking for a braking
    bug instead of moving their feet.
    """
    import numpy as np

    from capra.nav.map.footprint import AGENT_RADIUS_M
    from capra.nav.map.occupancy import build_occupancy
    from capra.nav.planner import inflight

    rng = np.random.default_rng(0)
    a, rad = rng.uniform(0, 2 * np.pi, 1200), 0.28 * np.sqrt(rng.uniform(0, 1, 1200))
    at_end = np.stack([2.0 + rad * np.cos(a), rad * np.sin(a)], -1).astype(np.float32)
    grid = build_occupancy(at_end, res=0.05, half=3.5)
    wps = [[0.25 * k, 0.0] for k in range(1, 9)]          # 2.0 m, 8 wp

    job = {"job_active": True, "job": {"tag": "preview", "progress_m": 0.0}}
    st = inflight.GuardState()
    for _ in range(inflight.TRIP_TICKS):
        v = inflight.guard_step(st, job, grid, wps, tag="preview",
                                agent_radius=AGENT_RADIUS_M)

    assert v.action == inflight.ACT_REPLAN, \
        f"a block {v.block_dist_m:.2f} m away is not an emergency"
    assert v.time_to_impact_s > inflight.EMERGENCY_TIME_S * 3

    # ...and the reroute fails, because the obstacle IS the destination. That
    # is still a stop — but a different one, and it must say so.
    out, why = _facade()._reroute_why(grid, wps, AGENT_RADIUS_M, v)
    assert out is None and "endpoint" in why


def _person_pts(cx, cy, r=0.28, n=1400, seed=0):
    rng = np.random.default_rng(seed)
    a = rng.uniform(0, 2 * np.pi, n)
    rad = r * np.sqrt(rng.uniform(0, 1, n))
    z = rng.uniform(-0.6, -0.4, n)          # inside the 0.30-1.70 m band
    return np.stack([cx + rad * np.cos(a), cy + rad * np.sin(a), z,
                     np.zeros(n)], -1).astype(np.float32)


class _PointLidar:
    def __init__(self, pts):
        self._pts = pts

    def latest(self):
        return ({"frame": "flu", "rpy": None}, self._pts, 0.05)


def test_a_one_and_a_half_metre_reach_demonstrates_both_repair_and_detour():
    """Repair and detour pull in opposite directions, and a 1.5 m reach
    satisfies both. 1.0 and 2.0 were each picked for one and broke the other:

        reach   repair (0.3 m off-centre)   detour (centred)
        1.00    repaired                    none
        1.50    repaired                    11 wp      <- both
        2.00    truncated                   11 wp

    Below 1.5 no detour can exist — it must arrive where the chunk was going,
    and the operator is standing there. Above 1.5 repair refuses, correctly: a
    person at 1 m occludes the space behind them, so going around means
    repairing into cells the lidar has no evidence about.
    """
    import logging

    from capra.nav.map.footprint import AGENT_RADIUS_M
    from capra.nav.map.occupancy import build_occupancy
    from capra.nav.planner import inflight

    reach = 1.5
    n = max(1, round(reach / 0.25))
    wps = [[0.25 * k, 0.0, 0.0] for k in range(1, n + 1)]

    # 1. repair must apply for a partial block.
    f = _facade(_PointLidar(_person_pts(1.0, 0.3)))
    logging.disable(logging.CRITICAL)
    try:
        f.vln_traj_execute({"waypoints": wps, "wait": False})
    finally:
        logging.disable(logging.NOTSET)
    assert (f._last_plan or {}).get("decision") == "repaired", (
        f"reach {reach} m never shows a repair "
        f"(got {(f._last_plan or {}).get('decision')})")

    # 2. a detour must exist for a full block.
    grid = build_occupancy(_person_pts(1.0, 0.0)[:, :2], res=0.05, half=3.5)
    flat = [[w[0], w[1]] for w in wps]
    job = {"job_active": True, "job": {"tag": "preview", "progress_m": 0.0}}
    st = inflight.GuardState()
    for _ in range(inflight.TRIP_TICKS):
        v = inflight.guard_step(st, job, grid, flat, tag="preview",
                                agent_radius=AGENT_RADIUS_M)
    assert v.action == inflight.ACT_REPLAN, f"guard said {v.action}, not replan"
    out, why = _facade()._reroute_why(grid, flat, AGENT_RADIUS_M, v)
    assert out, f"reach {reach} m never shows a detour: {why}"


def test_the_detour_the_panel_receives_is_the_smoothed_one():
    """The panel draws whatever `reroute` holds in the published frame, so the
    smoothing has to happen upstream of that — not as a display flourish, and
    not after the bounds that keep a detour inside the operator's approval.
    """
    import math

    import numpy as np

    from capra.nav.map.footprint import AGENT_RADIUS_M
    from capra.nav.map.occupancy import build_occupancy
    from capra.nav.planner import inflight
    from capra.nav.planner.astar import plan_to_goal
    from capra.nav.planner.bspline import max_turn_deg

    grid = build_occupancy(_person_pts(1.0, 0.4)[:, :2], res=0.05, half=3.5)
    wps = [[0.25 * k, 0.0] for k in range(1, 7)]
    job = {"job_active": True, "job": {"tag": "preview", "progress_m": 0.0}}
    st = inflight.GuardState()
    for _ in range(inflight.TRIP_TICKS):
        v = inflight.guard_step(st, job, grid, wps, tag="preview",
                                agent_radius=AGENT_RADIUS_M)
    assert v.action == inflight.ACT_REPLAN

    out, why = _facade()._reroute_why(grid, wps, AGENT_RADIUS_M, v)
    assert out, why

    # The raw search result, for comparison: same call the facade makes.
    raw = plan_to_goal(grid, (wps[-1][0], wps[-1][1]),
                       agent_radius=AGENT_RADIUS_M, max_wp=64).waypoints
    assert max_turn_deg(out) < max_turn_deg(raw) - 5.0, (
        f"detour is not smoothed: raw {max_turn_deg(raw):.1f}deg vs "
        f"returned {max_turn_deg(out):.1f}deg")

    # ...and smoothing must not have cost clearance or the endpoint.
    clr = float(grid.clearance(np.vstack([[0.0, 0.0], np.array(out)])).min())
    assert clr >= AGENT_RADIUS_M - 1e-6, f"smoothed detour clearance {clr:.3f}"
    assert math.hypot(out[-1][0] - wps[-1][0], out[-1][1] - wps[-1][1]) \
        <= NavFacade.REROUTE_ENDPOINT_TOL_M


def test_the_live_loop_paces_to_a_deadline_not_a_fixed_sleep():
    """`time.sleep(period)` at the top of a loop makes the period
    `period + work`, not `period`.

    Measured: a 10 Hz loop doing 72 ms of work published at 5.8 Hz, and at
    16 ms of work 8.7 Hz — both exactly 100 + work. The rate was never limited
    by compute; it was limited by arithmetic. Deadline pacing gives 10.1 Hz.

    This matters beyond throughput: TRIP_TICKS is a count, so the guard's real
    reaction time is ticks x the achieved period. At 5.8 Hz it was 344 ms while
    documented as 200.
    """
    import inspect

    src = inspect.getsource(NavFacade._start_live_plan)
    body = src.split("while True:", 1)[1][:900]
    # Strip comments: the fix is DESCRIBED in one, and matching prose instead
    # of code is how a source-grep test passes while the bug is still there.
    code = "\n".join(ln.split("#", 1)[0] for ln in body.splitlines())
    assert "time.sleep(period)" not in code, \
        "the live loop sleeps a fixed period on top of its work"
    assert "monotonic" in body and "next_t" in body, \
        "the live loop does not pace to a deadline"


def test_a_stop_is_never_lost_to_a_concurrent_read():
    """The guard hands its verdict to nav_tick. That handoff used to be

        ev, self._guard_event = self._guard_event, None

    which is LOAD_ATTR then STORE_ATTR with nothing pinning the GIL between
    them. A trip landing in that window was discarded permanently, and the
    guard writes its event ONCE then breaks — there is no retry.

    The consequence is not a missing log line. The guard has already cancelled
    the job, so the next tick sees job_active=False from S_EXEC, NavFSM returns
    C_PLAN, and with execute=True the robot replans and walks back at the
    obstacle it just stopped for.
    """
    f = _facade(_FakeLidar(wall_x=3.2))
    f.dispatch("nav_set_goal", {"x": 2.0, "y": 0.0})

    # A guard trip arriving while a tick is draining must still be seen.
    f._guard_events.append("stop")
    assert f.dispatch("nav_tick", {})["command"] == "stop"
    assert not f._guard_events, "event must be consumed exactly once"


def test_a_stop_outranks_a_replan_queued_after_it():
    """Both can be queued between two ticks — the guard may reroute, fail, and
    then stop. Draining must not let the later verdict talk the robot out of
    the stop."""
    f = _facade(_FakeLidar(wall_x=3.2))
    f.dispatch("nav_set_goal", {"x": 2.0, "y": 0.0})
    f._guard_events.append("stop")
    f._guard_events.append("replan")
    out = f.dispatch("nav_tick", {})
    assert out["command"] == "stop", (
        f"a queued stop was overridden by a later replan: {out['command']}")
    assert out["fsm"]["state"] == "emergency"


def test_each_chunk_gets_a_unique_tag():
    """inflight.guard_step stands an old guard down when the drive server
    reports a different tag ("job replaced") — that is what stops a retired
    guard cancelling its successor's motion.

    Every chunk used to be tagged "vla", so the check could never fire: an old
    guard saw its own tag on someone else's job and kept full stop authority.
    """
    f = _facade(_FakeLidar(wall_x=3.2))
    tags = []
    for _ in range(3):
        f.vln_traj_execute({"waypoints": _fwd_path(n=3), "wait": False})
        tags.append(f.drive.calls[-1][1]["tag"])
    assert len(set(tags)) == 3, f"tags repeat across chunks: {tags}"

    # And the stand-down actually fires with these tags.
    from capra.nav.planner.inflight import GuardState, guard_step
    job = {"job_active": True, "job": {"tag": tags[-1], "progress_m": 0.0}}
    v = guard_step(GuardState(), job, None, [[0.5, 0.0]], tag=tags[0])
    assert v.done and "replaced" in v.reason, (
        "an old guard was not stood down by a newer chunk's tag")


def test_the_guard_loop_actually_runs():
    """The guard thread must survive its own first tick.

    `loop()` assigns `wps, tag = new, ...` on the reroute branch, which makes
    Python treat BOTH as local to `loop` for its whole body — so the read at the
    top of the very first tick raised UnboundLocalError before `guard_step` was
    ever called. `_watched` caught it, logged "chunk is UNWATCHED", and let the
    motion continue: every chunk executed open-loop with a log line as its only
    trace. `nonlocal` is what makes the reroute branch rebind the closure.

    The sibling guard tests all stub Thread.start() to capture the thread
    WITHOUT running it, which is exactly why this went unnoticed — so this one
    runs the loop for real.
    """
    import threading

    f = _facade(_FakeLidar(wall_x=3.2))
    f.GUARD_ENABLED = True
    f.GUARD_HZ = 200.0                        # tick fast; this is a unit test
    f.MAP_MAX_AGE_S = 10.0
    f._tmap_lock = threading.Lock()
    f._tmap_lock_timeout = 0.5
    f._tmap_t = time.time()
    f._guard_stop = None
    f.last_guard = None
    f.drive._c = type("_C", (), {"close_thread_socket": lambda self: None})()

    ticks = []

    class _Map:
        def to_occupancy(self, pose, half=3.5, res=0.05):
            from capra.nav.map.occupancy import build_occupancy
            ticks.append(1)
            return build_occupancy(np.zeros((0, 2), np.float32),
                                   res=0.05, half=3.5)

    f._tmap = _Map()
    f.drive.state = lambda: {
        "job_active": True,
        "odom": {"position": [0.0, 0.0, 0.79], "yaw": 0.0},
        "job": {"tag": "g1", "type": "follow_path", "progress_m": 0.0,
                "pts": [[0.25, 0.0], [0.5, 0.0]]}}

    f._start_guard([[0.25, 0.0], [0.5, 0.0]], (0.0, 0.0, 0.0), 0.35, tag="g1")
    deadline = time.time() + 3.0
    while not ticks and time.time() < deadline:
        time.sleep(0.01)
    f._guard_stop.set()
    f._guard_thread.join(timeout=2.0)

    assert ticks, "the guard never rendered a map — it died before its first tick"
    assert not (f.last_guard or {}).get("unwatched"), (
        f"guard crashed instead of watching: {f.last_guard}")


def test_a_reroute_is_submitted_in_the_frame_it_was_planned_in():
    """The guard plans its detour against a grid rendered at `render_pose` —
    the chunk's anchor — so the waypoints are anchor-relative. The drive server
    defaults a MISSING anchor to the current odom pose and rotates by the
    current yaw, so submitting them bare executed the detour translated by the
    distance already walked and rotated by any heading change since the chunk
    began. A path whose entire purpose is to miss one specific obstacle cannot
    be re-based like that.
    """
    import threading

    f = _facade(_FakeLidar(wall_x=3.2))
    f.GUARD_ENABLED = True
    f.GUARD_HZ = 200.0
    f.MAP_MAX_AGE_S = 10.0
    f._tmap_lock = threading.Lock()
    f._tmap_lock_timeout = 0.5
    f._tmap_t = time.time()
    f._guard_stop = None
    f.last_guard = None
    f._tmap = object()
    f.drive._c = type("_C", (), {"close_thread_socket": lambda self: None})()
    f.drive.state = lambda: {
        "job_active": True,
        "odom": {"position": [0.0, 0.0, 0.79], "yaw": 0.0},
        "job": {"tag": "g1", "type": "follow_path", "progress_m": 0.0,
                "pts": [[0.5, 0.0]]}}

    render_pose = (1.25, -0.40, 0.30)        # robot has moved since the anchor
    detour = [[0.3, 0.2], [0.6, 0.3]]
    f._reroute = lambda grid, wps, r, v, start=(0.0, 0.0): detour

    import capra.nav.planner.inflight as _inf
    from capra.nav.planner.inflight import ACT_REPLAN, GuardVerdict
    real_step = _inf.guard_step
    calls = []

    def _blocked(state, ds, grid, wps, **kw):
        calls.append(1)
        return GuardVerdict(True, "blocked", 0.1, len(wps), action=ACT_REPLAN,
                            block_xy=(0.6, 0.0), block_dist_m=0.6)

    _inf.guard_step = _blocked
    try:
        f._start_guard([[0.5, 0.0]], render_pose, 0.35, tag="g1")
        deadline = time.time() + 3.0
        while not any(a == "follow_path" for a, _ in f.drive.calls) \
                and time.time() < deadline:
            time.sleep(0.01)
        f._guard_stop.set()
        f._guard_thread.join(timeout=2.0)
    finally:
        _inf.guard_step = real_step

    sent = [p for a, p in f.drive.calls if a == "follow_path"]
    assert sent, "the guard never submitted a reroute"
    anchor = sent[0].get("anchor")
    assert anchor is not None, (
        "reroute submitted with no anchor — the drive server will re-base it "
        "to the current odom pose")
    assert (anchor["x"], anchor["y"], anchor["yaw"]) == pytest.approx(render_pose)


def test_only_one_guard_holds_stop_authority():
    """A guard thread is spawned per chunk. Nothing retired the old one, so a
    splice left two threads watching different waypoint lists — and the retired
    one still held authority to stop() or reroute the NEW chunk."""
    import threading
    f = _facade(_FakeLidar(wall_x=3.2))
    f._tmap = object()                       # satisfy the guard's precondition
    f.GUARD_ENABLED = True

    started = []
    real = threading.Thread

    class _Recording(real):                  # capture without running the loop
        def start(self):
            started.append(self)

    threading.Thread = _Recording
    try:
        f._start_guard([[0.5, 0.0]], (0.0, 0.0, 0.0), 0.35, tag="a")
        first = f._guard_stop
        assert not first.is_set(), "a fresh guard starts retired"
        f._start_guard([[0.5, 0.0]], (0.0, 0.0, 0.0), 0.35, tag="b")
        second = f._guard_stop
    finally:
        threading.Thread = real

    assert first.is_set(), "the previous guard was not retired"
    assert second is not first and not second.is_set(), \
        "the new guard must have its own live token"


def test_no_call_site_hardcodes_an_agent_radius():
    """AGENT_RADIUS_M must be the only default anywhere.

    The methods all signed `agent_radius: float = AGENT_RADIUS_M` correctly, and
    the DISPATCH layer then overrode them with literals — including 0.18 for
    propose_trajectory and move_to. footprint.py documents 0.18 as precisely
    what AGENT_RADIUS_M replaced: the Habitat rig's radius, "a 0.36 m disk for a
    robot 0.42 m across the shoulders, i.e. the checker was clearing paths for
    something roughly half the width of the actual robot".

    A literal that happens to equal 0.35 today is the same bug waiting: the
    constant carries the URDF measurement and the doorway budget, and a copy of
    its value does not move when it does.
    """
    import re
    from pathlib import Path as _P

    root = _P(__file__).resolve().parents[1]
    files = [root / "backends/g1_mujoco/nav_facade.py"]
    files += sorted((root / "capra/nav").rglob("*.py"))
    pat = re.compile(r"agent_radius[\"']?\s*[,=:]\s*[\"']?\s*(\d+\.\d+)")
    offenders = []
    for f in files:
        for n, line in enumerate(f.read_text().splitlines(), 1):
            if "AGENT_RADIUS_M" in line or line.lstrip().startswith("#"):
                continue
            m = pat.search(line)
            if m:
                offenders.append(f"{f.relative_to(root)}:{n}: {line.strip()}")
    assert not offenders, (
        "hardcoded agent radius — use AGENT_RADIUS_M:\n" + "\n".join(offenders))


def test_a_reroute_is_planned_from_the_robot_not_from_the_anchor():
    """The grid is rendered at the chunk's ANCHOR, and by the time the guard
    trips the robot can be most of a chunk past it. Planning the detour from
    (0, 0) therefore produced a path whose first leg walks BACKWARDS to where
    the chunk started.

    It was hidden while the reroute went out with no anchor: the drive server
    re-based the whole path onto the current pose, so the two frame errors
    partly cancelled. Anchoring the submit correctly is what exposes this one.
    """
    import threading

    f = _facade(_FakeLidar(wall_x=3.2))
    f.GUARD_ENABLED = True
    f.GUARD_HZ = 200.0
    f.MAP_MAX_AGE_S = 10.0
    f._tmap_lock = threading.Lock()
    f._tmap_lock_timeout = 0.5
    f._tmap_t = time.time()
    f._guard_stop = None
    f.last_guard = None
    f._tmap = object()
    f.drive._c = type("_C", (), {"close_thread_socket": lambda self: None})()

    # 8-waypoint chunk; robot is 1.00 m along it, so the server publishes
    # 1.00 - STEP_M = 0.75 (cum[0] sits on pts[0]).
    wps = [[0.25 * k, 0.0] for k in range(1, 9)]
    f.drive.state = lambda: {
        "job_active": True,
        "odom": {"position": [1.0, 0.0, 0.79], "yaw": 0.0},
        "job": {"tag": "g1", "type": "follow_path", "progress_m": 0.75,
                "pts": [[x, y] for x, y in wps]}}

    seen = []

    def _capture(grid, w, r, v, start=(0.0, 0.0)):
        # FIRST call only: the stub below always replans, so the loop reroutes
        # repeatedly and later ticks measure progress along the detour instead.
        seen.append(start)
        return [[1.2, 0.2], [1.5, 0.0]]

    f._reroute = _capture

    import capra.nav.planner.inflight as _inf
    from capra.nav.planner.inflight import ACT_REPLAN, GuardVerdict
    real = _inf.guard_step
    _inf.guard_step = lambda st, ds, g, w, **kw: GuardVerdict(
        True, "blocked", 0.1, len(w), action=ACT_REPLAN,
        block_xy=(1.6, 0.0), block_dist_m=0.6)
    try:
        f._start_guard(wps, (0.0, 0.0, 0.0), 0.35, tag="g1")
        deadline = time.time() + 3.0
        while not seen and time.time() < deadline:
            time.sleep(0.01)
        f._guard_stop.set()
        f._guard_thread.join(timeout=2.0)
    finally:
        _inf.guard_step = real

    assert seen, "the guard never attempted a reroute"
    assert seen[0] == pytest.approx((1.0, 0.0), abs=0.02), (
        f"detour planned from {seen[0]}, but the robot is at (1.00, 0.00) "
        f"— it would walk backwards to the anchor first")


def _guard_rig(f, wps, drive_state):
    """Minimal wiring to run one real guard loop against fakes."""
    import threading
    f.GUARD_ENABLED = True
    f.GUARD_HZ = 200.0
    f.MAP_MAX_AGE_S = 10.0
    f._tmap_lock = threading.Lock()
    f._tmap_lock_timeout = 0.5
    f._tmap_t = time.time()
    f._guard_stop = None
    f.last_guard = None
    f._tmap = object()
    f.drive._c = type("_C", (), {"close_thread_socket": lambda self: None})()
    f.drive.state = lambda: drive_state


def test_a_dropped_stop_reply_is_retried_and_reported():
    """One dropped ZMQ reply used to turn a detected imminent collision into no
    action at all: the guard logged, broke out, and left the chunk running with
    no watcher — while last_guard still said action "stopped", because that was
    written BEFORE the call.

    The drive server's deadman is not the backstop it was assumed to be:
    `handle` refreshes last_request_t on any request from any client, and the
    deck polls get_state continuously, so it never fires while a UI is open.
    """
    f = _facade(_FakeLidar(wall_x=3.2))
    _guard_rig(f, [[0.5, 0.0]], {
        "job_active": True,
        "odom": {"position": [0.0, 0.0, 0.79], "yaw": 0.0},
        "job": {"tag": "g1", "type": "follow_path", "progress_m": 0.0,
                "pts": [[0.5, 0.0]]}})

    calls = []
    real_call = f.drive.call

    def _flaky(action, params=None):
        calls.append(action)
        if action == "stop" and calls.count("stop") < 3:
            raise RuntimeError("Resource temporarily unavailable")
        return real_call(action, params)

    f.drive.call = _flaky
    # job_active goes False once the stop lands, so the confirm can succeed.
    def _state():
        return {"job_active": calls.count("stop") < 3,
                "odom": {"position": [0.0, 0.0, 0.79], "yaw": 0.0},
                "job": {"tag": "g1", "type": "follow_path", "progress_m": 0.0,
                        "pts": [[0.5, 0.0]]}}
    f.drive.state = _state

    import capra.nav.planner.inflight as _inf
    from capra.nav.planner.inflight import ACT_STOP, GuardVerdict
    real = _inf.guard_step
    _inf.guard_step = lambda st, ds, g, w, **kw: GuardVerdict(
        True, "imminent", 0.1, len(w), action=ACT_STOP,
        block_xy=(0.4, 0.0), block_dist_m=0.2)
    try:
        f._start_guard([[0.5, 0.0]], (0.0, 0.0, 0.0), 0.35, tag="g1")
        f._guard_thread.join(timeout=4.0)
    finally:
        _inf.guard_step = real

    assert calls.count("stop") == 3, f"stop was not retried: {calls}"
    assert f.last_guard["action"] == "stopped", f.last_guard


def test_a_stop_that_never_lands_is_not_reported_as_a_stop():
    """A guard that could not stop must say so — the record is what an operator
    reads to decide whether the robot is safe."""
    f = _facade(_FakeLidar(wall_x=3.2))
    _guard_rig(f, [[0.5, 0.0]], {})
    f.STOP_ATTEMPTS = 2

    def _always_fails(action, params=None):
        if action == "stop":
            raise RuntimeError("link down")
        return {"status": "ok"}

    f.drive.call = _always_fails
    f.drive.state = lambda: {
        "job_active": True,
        "odom": {"position": [0.0, 0.0, 0.79], "yaw": 0.0},
        "job": {"tag": "g1", "type": "follow_path", "progress_m": 0.0,
                "pts": [[0.5, 0.0]]}}

    import capra.nav.planner.inflight as _inf
    from capra.nav.planner.inflight import ACT_STOP, GuardVerdict
    real = _inf.guard_step
    _inf.guard_step = lambda st, ds, g, w, **kw: GuardVerdict(
        True, "imminent", 0.1, len(w), action=ACT_STOP,
        block_xy=(0.4, 0.0), block_dist_m=0.2)
    try:
        f._start_guard([[0.5, 0.0]], (0.0, 0.0, 0.0), 0.35, tag="g1")
        f._guard_thread.join(timeout=4.0)
    finally:
        _inf.guard_step = real

    assert f.last_guard["action"] == "STOP FAILED", f.last_guard
    assert "link down" in f.last_guard.get("stop_error", ""), f.last_guard


def test_go_means_from_where_the_button_was_pressed():
    """The carrot-on-a-stick bug, pinned end to end.

    nav_set_goal stored the GO button's body-relative offset raw, and every
    C_PLAN tick fed it back into nav_plan_goal — whose input is body-frame of
    the CURRENT pose. Each replan therefore re-aimed 2.5 m ahead of wherever
    the robot had walked to, the goal receded exactly as fast as the robot
    advanced, and it walked forever. Meanwhile the FSM's arrive check compared
    the raw body offset against odom positions, so ARRIVED could only fire by
    coincidence. Observed on the real G1, first armed run.
    """
    import math

    f = _facade(_FakeLidar(wall_x=3.2))

    pose = [1.0, 2.0, math.pi / 2]        # odom is NOT at the origin

    def _state():
        return {"job_active": False,
                "odom": {"position": [pose[0], pose[1], 0.79],
                         "yaw": pose[2]}}
    f.drive.state = _state

    planned = []
    real_dispatch = f.dispatch

    def _spy(action, params=None):
        if action == "nav_plan_goal":
            planned.append((params["x"], params["y"]))
            return {"status": "ok", "result": {"status": "planned",
                                               "waypoints": [[0.25, 0.0]]}}
        return real_dispatch(action, params)

    f.dispatch = _spy
    f.vln_traj_execute = lambda params: {"status": "ok", "guard": "started"}

    # GO 2.5 m pressed while at (1, 2) facing +y: the world goal is (1, 4.5).
    assert real_dispatch("nav_set_goal", {"x": 2.5, "y": 0.0})["status"] == "ok"
    goal = real_dispatch("nav_state", {})["fsm"]["goal"]
    assert goal[0] == pytest.approx(1.0, abs=1e-6)
    assert goal[1] == pytest.approx(4.5, abs=1e-6)

    # First tick from the anchor: planner asked for 2.5 m dead ahead.
    real_dispatch("nav_tick", {"execute": True})
    assert planned[-1][0] == pytest.approx(2.5, abs=1e-6)
    assert planned[-1][1] == pytest.approx(0.0, abs=1e-6)

    # The robot walks 1.5 m toward the goal; the chunk ends. The next plan
    # must ask for the REMAINING 1.0 m — not 2.5 m again. This assertion is
    # the bug: the old code planned 2.5 m from every pose, forever.
    pose[1] += 1.5
    real_dispatch("nav_tick", {"execute": True})
    assert planned[-1][0] == pytest.approx(1.0, abs=1e-6), (
        f"replanned {planned[-1][0]:.2f} m ahead — the goal is receding")

    # Arriving within the threshold ends the pursuit.
    pose[1] = 4.4
    out = real_dispatch("nav_tick", {"execute": True})
    assert out["command"] == "arrived", out
    assert len(planned) == 2, "kept planning after arrival"


def test_a_world_frame_caller_can_say_so():
    """A caller that hands over odom-frame goals says frame='odom', and the
    facade stores them unrotated."""
    import math

    f = _facade(_FakeLidar(wall_x=3.2))
    f.drive.state = lambda: {"job_active": False,
                             "odom": {"position": [5.0, 5.0, 0.79],
                                      "yaw": math.pi}}
    f.dispatch("nav_set_goal", {"x": 7.0, "y": 3.0, "frame": "odom"})
    assert f.dispatch("nav_state", {})["fsm"]["goal"] == (7.0, 3.0)


def test_reset_map_works_before_any_goal_has_been_set():
    """CLEAR is what you press to START fresh, so the common case is a reset
    with no navigation ever begun. _fsm is built lazily by nav_set_goal and is
    None until then, so an unguarded self._fsm.abandon() raised AttributeError
    and the deck reported "map reset incomplete — facade: error" while the map
    stayed exactly where it was (live)."""
    f = _facade()
    f._route_keeper = None
    assert f._fsm is None, "fixture must reproduce the fresh-instance case"
    r = f.dispatch("reset_map", {})
    assert r["status"] == "ok", r
    assert set(r["cleared"]) >= {"terrain_map", "trajectory"}
    assert f._tmap_clear_pending is True


def test_reset_map_also_abandons_an_active_goal():
    """A reset with a goal in flight must drop it: the goal is a point in the
    map we just threw away."""
    class _FSM:
        def __init__(self): self.abandoned = None
        def abandon(self, why): self.abandoned = why

    class _Crumbs:
        cleared = False
        def clear_crumbs(self): self.cleared = True

    f = _facade(_Crumbs())
    f._route_keeper = None
    f._fsm = _FSM()
    r = f.dispatch("reset_map", {})
    assert r["status"] == "ok"
    assert f._fsm.abandoned, "an active goal survived a map reset"
    assert f.lidar.cleared, "the breadcrumb track of the old frame survived"
    assert {"goal", "trajectory"} <= set(r["cleared"])



def _live_guard_facade():
    """The run-the-loop-for-real arrangement, shared by the authority tests."""
    import threading
    f = _facade(_FakeLidar(wall_x=3.2))
    f.GUARD_ENABLED = True
    f.GUARD_HZ = 200.0
    f.MAP_MAX_AGE_S = 10.0
    f._tmap_lock = threading.Lock()
    f._tmap_lock_timeout = 0.5
    f._tmap_t = time.time()
    f._guard_stop = None
    f.last_guard = None
    f._tmap = object()
    f.drive._c = type("_C", (), {"close_thread_socket": lambda self: None})()
    f.drive.state = lambda: {
        "job_active": True,
        "odom": {"position": [0.0, 0.0, 0.79], "yaw": 0.0},
        "job": {"tag": "g1", "type": "follow_path", "progress_m": 0.0,
                "pts": [[0.5, 0.0]]}}
    f._reroute = lambda grid, wps, r, v, start=(0.0, 0.0): [[0.3, 0.2], [0.6, 0.3]]
    return f


def _always_replan(state, ds, grid, wps, **kw):
    from capra.nav.planner.inflight import ACT_REPLAN, GuardVerdict
    return GuardVerdict(True, "blocked", 0.1, len(wps), action=ACT_REPLAN,
                        block_xy=(0.6, 0.0), block_dist_m=0.6)


def test_an_observe_only_guard_never_steers():
    """Observe-only must mean ZERO motion authority. The gate used to sit
    BELOW the reroute branch, so a 'disabled' guard could not stop the robot
    but could still STEER it: in a recorded bag it spliced seven
    detours in three seconds (vla#5-rr-rr-rr-rr-rr-rr-rr), each superseding
    the drive job and resetting its chase controller — the robot writhed off
    every previewed trajectory while the deck said 'guard observe-only'."""
    import capra.nav.planner.inflight as _inf
    f = _live_guard_facade()
    NavFacade.guard_enabled = False          # the operator's default posture
    ticks = []
    real_step = _inf.guard_step

    def counting(*a, **kw):
        ticks.append(1)
        return _always_replan(*a, **kw)

    _inf.guard_step = counting
    try:
        f._start_guard([[0.5, 0.0]], (0.0, 0.0, 0.0), 0.35, tag="g1")
        deadline = time.time() + 3.0
        while len(ticks) < 5 and time.time() < deadline:
            time.sleep(0.01)
        f._guard_stop.set()
        f._guard_thread.join(timeout=2.0)
    finally:
        _inf.guard_step = real_step
        NavFacade.guard_enabled = True       # the module fixture's expectation
    assert len(ticks) >= 5, "the observe-only guard stopped watching"
    steered = [(a, p) for a, p in f.drive.calls if a in ("follow_path", "stop")]
    assert not steered, f"an observe-only guard commanded the drive: {steered}"
    assert f.last_guard["action"] == "observed"
    assert f.last_guard["would"] == "replan"


def test_reroute_thrash_is_bounded():
    """A reroute that immediately re-trips is not avoidance — every splice
    supersedes the drive job and resets its chase controller, so an unbounded
    chain is the robot writhing (seven splices in 3 s in one recorded session).
    At most REROUTE_MAX_PER_CHUNK splices, then the honest stop."""
    import capra.nav.planner.inflight as _inf
    f = _live_guard_facade()
    f.REROUTE_MIN_GAP_S = 0.0                # unit test: no wall-clock pacing
    real_step = _inf.guard_step
    _inf.guard_step = _always_replan
    try:
        f._start_guard([[0.5, 0.0]], (0.0, 0.0, 0.0), 0.35, tag="g1")
        deadline = time.time() + 3.0
        while not any(a == "stop" for a, _ in f.drive.calls) \
                and time.time() < deadline:
            time.sleep(0.01)
        f._guard_stop.set()
        f._guard_thread.join(timeout=2.0)
    finally:
        _inf.guard_step = real_step
    splices = [p["tag"] for a, p in f.drive.calls
               if a == "follow_path" and "-rr" in (p.get("tag") or "")]
    assert len(splices) == f.REROUTE_MAX_PER_CHUNK, (
        f"reroute chain not bounded: {splices}")
    assert any(a == "stop" for a, _ in f.drive.calls), (
        "past the reroute budget the guard must stop, not keep splicing")
