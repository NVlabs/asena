"""Goal -> path search (asena/nav/astar.py, Phase 3).

The headline test is the U-trap: it is the concrete reason this is A* and not a
motion-primitive library (docs/G1_PLANNER.md §6c).
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from asena.nav.map.occupancy import build_occupancy
from asena.nav.planner.astar import HORIZON_M, MAX_WP, STEP_M, astar_grid, plan_to_goal, shortcut


def _grid(obstacles_xy, res=0.05, half=3.5):
    pts = (np.vstack(obstacles_xy).astype(np.float32) if obstacles_xy
           else np.zeros((0, 2), np.float32))
    return build_occupancy(pts, res=res, half=half)


def _seg(a, b, n=400):
    t = np.linspace(0, 1, n)
    return np.stack([a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1])], axis=-1)


def _box(cx, cy, hx, hy, n=900, seed=0):
    rng = np.random.default_rng(seed)
    return np.stack([rng.uniform(cx - hx, cx + hx, n),
                     rng.uniform(cy - hy, cy + hy, n)], axis=-1)


# --------------------------------------------------------------------------- #
# the reason this is A* and not a primitive library
# --------------------------------------------------------------------------- #
def test_it_escapes_a_U_shaped_trap():
    """A primitive library fails here BY CONSTRUCTION: every 2.5 m candidate
    that reduces goal distance is blocked, and the ones that help go backwards
    first, so a greedy endpoint choice walks into the mouth of the U and stops.
    A* searches the whole map and goes around."""
    u = [_seg((0.8, -1.2), (0.8, 1.2)),        # back of the U, ahead of us
         _seg((0.8, 1.2), (2.6, 1.2)),         # left arm
         _seg((0.8, -1.2), (2.6, -1.2))]       # right arm
    g = _grid(u)
    r = plan_to_goal(g, (3.0, 0.0))
    assert r.ok, f"failed to escape: {r.status}"
    path = np.array([(0.0, 0.0), *r.waypoints])
    assert path[:, 0].min() <= 0.05, "never backed out of the trap"
    assert abs(path[:, 1]).max() > 1.2, "never went around an arm"


def test_it_threads_a_gap_rather_than_refusing():
    wall = [_seg((1.5, -3.0), (1.5, -0.6)), _seg((1.5, 0.6), (1.5, 3.0))]
    g = _grid(wall)
    r = plan_to_goal(g, (3.0, 0.0))
    assert r.ok and r.min_clearance_m >= 0.35


def test_a_truly_sealed_room_reports_blocked_not_a_bad_path():
    wall = [_seg((1.2, -3.4), (1.2, 3.4))]
    g = _grid(wall)
    r = plan_to_goal(g, (3.0, 0.0))
    assert r.status == "blocked"
    assert r.waypoints == []


# --------------------------------------------------------------------------- #
# pinned semantics (§6c)
# --------------------------------------------------------------------------- #
def test_a_goal_beyond_the_horizon_is_clamped_not_refused():
    """The receding-horizon loop belongs to the CALLER; a planner that cannot
    see 10 m away should head that way, not decline."""
    g = _grid([])
    r = plan_to_goal(g, (40.0, 0.0))
    assert r.status == "clamped"
    assert r.ok and r.waypoints
    assert math.hypot(*r.goal_xy) < g.half


def test_a_goal_inside_an_obstacle_snaps_rather_than_failing():
    """A goal a few centimetres inside a wall is a rounding error, not a
    request to refuse."""
    g = _grid([_box(2.0, 0.0, 0.2, 0.2)])
    r = plan_to_goal(g, (2.0, 0.0))
    assert r.status == "snapped"
    assert r.ok


def test_a_goal_deep_inside_a_large_obstacle_is_unreachable():
    g = _grid([_box(2.0, 0.0, 1.0, 1.0, n=6000)])
    r = plan_to_goal(g, (2.0, 0.0), snap_within_m=0.3)
    assert r.status == "goal_unreachable"
    assert r.waypoints == []


def test_unknown_is_traversable_at_cost_not_blocked():
    """check_path treats UNKNOWN as blocked, which is right for verifying a
    proposed path and fatal for generating one — in fog-of-war the search would
    fail before the robot left its own footprint."""
    from asena.nav.map.occupancy import UNKNOWN
    g = _grid([])
    assert (g.state == UNKNOWN).sum() > 0, "scene has no unknown region"
    r = plan_to_goal(g, (0.0, 3.0))
    assert r.ok


def test_it_prefers_clearance_over_the_shortest_line():
    """Without the comfort term A* shaves every corner at exactly the radius
    and hands repair a path with no slack to work in."""
    g = _grid([_box(1.5, 0.55, 0.25, 0.25), _box(1.5, -0.55, 0.25, 0.25)])
    r = plan_to_goal(g, (3.0, 0.0))
    assert r.ok
    assert r.min_clearance_m > 0.35, f"hugged an obstacle at {r.min_clearance_m:.2f} m"


def test_planning_commands_nothing():
    """It PLANS ONLY: the caller still runs check_path and the gate applies."""
    import inspect
    src = inspect.getsource(plan_to_goal)
    for forbidden in ("drive", "follow_path", "move_", "execute"):
        assert forbidden not in src


# --------------------------------------------------------------------------- #
# output shape
# --------------------------------------------------------------------------- #
def test_waypoints_drop_the_start_and_are_cumulative_body_frame():
    g = _grid([])
    r = plan_to_goal(g, (1.2, 0.6))          # 1.34 m — inside the horizon
    assert r.waypoints
    assert math.hypot(*r.waypoints[0]) > 1e-6, "start point kept"
    assert not r.truncated
    np.testing.assert_allclose(r.waypoints[-1], r.goal_xy, atol=0.12)


def test_waypoint_count_is_capped():
    g = _grid([_box(1.0, 0.4, 0.15, 0.9), _box(2.0, -0.4, 0.15, 0.9)])
    r = plan_to_goal(g, (3.0, 0.0), max_wp=6)
    assert len(r.waypoints) <= 6


# --------------------------------------------------------------------------- #
# the trajectory contract: 8 waypoints, 0.25 m apart
# --------------------------------------------------------------------------- #
def test_output_matches_the_trajectory_contract():
    """Every producer of a chunk feeds the same guard, splice trigger and drive
    server. If a "waypoint" means 3 m from one and 0.25 m from another, every
    consumer measuring progress in waypoints is measuring two different things."""
    g = _grid([])
    r = plan_to_goal(g, (5.0, 0.0))
    assert len(r.waypoints) == MAX_WP
    pts = np.vstack([[0.0, 0.0], np.array(r.waypoints)])
    seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    assert seg.max() <= STEP_M + 1e-6, f"a {seg.max():.3f} m hop exceeds the quantum"


def test_a_straight_open_run_is_eight_hops_not_one():
    """The regression this exists to prevent: the shortcutter collapses an open
    run to a single long segment, which is the correct ROUTE and the wrong
    TRAJECTORY."""
    g = _grid([])
    r = plan_to_goal(g, (4.0, 0.0))
    assert len(r.waypoints) == MAX_WP
    np.testing.assert_allclose([w[0] for w in r.waypoints],
                               [STEP_M * (i + 1) for i in range(MAX_WP)], atol=0.05)


def test_a_far_goal_is_truncated_at_the_horizon_not_refused():
    g = _grid([])
    r = plan_to_goal(g, (4.0, 0.0))
    assert r.ok and r.truncated
    assert r.length_m <= HORIZON_M + 1e-6
    assert r.full_length_m > HORIZON_M
    # Planned all the way, committed only as far as it can see.
    assert math.hypot(*r.goal_xy) > HORIZON_M


def test_a_near_goal_arrives_exactly_rather_than_stopping_short():
    """The last segment is allowed to be shorter than the quantum. Quantising it
    away would leave the robot up to 24 cm short of every goal it is given."""
    g = _grid([])
    r = plan_to_goal(g, (1.1, 0.0))          # not a multiple of 0.25
    assert not r.truncated
    np.testing.assert_allclose(r.waypoints[-1], r.goal_xy, atol=0.08)


def test_resample_keeps_the_path_it_was_given():
    """Only vertices are added; none is moved. A collision-free polyline must
    survive re-spacing collision-free."""
    from asena.nav.planner.astar import resample
    pts, trunc = resample([(0.0, 0.0), (1.0, 0.0), (1.0, 1.0)], max_wp=64)
    assert not trunc
    for x, y in pts:
        on_leg_a = abs(y) < 1e-9 and -1e-9 <= x <= 1.0 + 1e-9
        on_leg_b = abs(x - 1.0) < 1e-9 and -1e-9 <= y <= 1.0 + 1e-9
        assert on_leg_a or on_leg_b, f"({x:.3f}, {y:.3f}) is off the polyline"


def test_resample_survives_a_degenerate_polyline():
    """Repeated vertices are what a shortcut through one cell leaves, and
    np.interp needs a strictly increasing arclength."""
    from asena.nav.planner.astar import resample
    pts, _ = resample([(0.0, 0.0), (0.0, 0.0), (0.5, 0.0), (0.5, 0.0)])
    assert pts and abs(pts[-1][0] - 0.5) < 1e-6
    assert resample([(0.3, 0.3), (0.3, 0.3)]) == ([], False)


def test_shortcut_removes_the_staircase():
    """A* on a grid produces staircases; handing those to repair asks a smoother
    to undo discretisation rather than to avoid obstacles."""
    g = _grid([])
    stair = [(0.0, 0.0)]
    for k in range(1, 25):
        stair.append((0.1 * k, stair[-1][1]))
        stair.append((0.1 * k, 0.1 * k))
    out = shortcut(g, stair)
    assert len(out) < len(stair) / 3


def test_astar_returns_empty_when_the_start_itself_is_blocked():
    g = _grid([_box(0.0, 0.0, 0.3, 0.3, n=4000)])
    path, _ = astar_grid(g, (70, 70), (100, 70))
    assert path == []


def test_latency_is_within_the_budget():
    """Measured 0.4-2.4 ms on a cluttered 140x140 at 0.05 m. The spec called
    for measuring this first because 40k cells of pure-Python A* could have
    been 50-200 ms, against the 4 ms the terrain map costs."""
    import time
    g = _grid([_box(1.5, 0.8, 0.25, 0.25), _box(2.2, -1.0, 0.25, 0.25),
               _seg((3.2, -3.0), (3.2, 3.0))])
    ts = []
    for _ in range(5):
        t0 = time.perf_counter()
        plan_to_goal(g, (-2.5, -2.0))
        ts.append((time.perf_counter() - t0) * 1e3)
    assert float(np.median(ts)) < 40.0, f"median {np.median(ts):.1f} ms"


# --------------------------------------------------------------------------- #
# the repair hop that §6c proposed and measurement removed
# --------------------------------------------------------------------------- #
def test_a_generated_path_needs_no_repair_because_it_is_clear_by_construction():
    """A* rejects any cell where the disk does not fit, so its output cannot
    collide. That is what makes the repair hop redundant here, as opposed to on
    the refine path where the input may genuinely be blocked."""
    g = _grid([_box(1.0, 0.45, 0.15, 0.9, seed=1), _box(2.0, -0.45, 0.15, 0.9, seed=2)])
    r = plan_to_goal(g, (3.0, 0.0))
    assert r.ok
    assert r.min_clearance_m >= 0.35
    assert r.smoothed is False and r.repair is None


def test_the_comfort_term_beats_what_repair_would_have_added():
    """Measured: 0.70 m through clutter, against the 0.35 m a shortest-path A*
    gives. The clearance repair was meant to buy is bought during the search."""
    g = _grid([_box(1.5, 0.8, 0.25, 0.25, seed=3), _box(2.2, -1.0, 0.25, 0.25, seed=4)])
    r = plan_to_goal(g, (2.5, 0.0))
    assert r.min_clearance_m > 0.5, f"only {r.min_clearance_m:.2f} m"


def test_a_terminal_heading_is_reported():
    """Yaw survives from the discarded primitive design: which way to face is
    about how waypoints are EXECUTED, not how they are chosen."""
    g = _grid([])
    r = plan_to_goal(g, (0.0, 2.0))
    assert r.goal_yaw is not None
    assert r.goal_yaw == pytest.approx(math.pi / 2, abs=0.3)


# --------------------------------------------------------------------------- #
# sampling: the checks must not skip cells they cross
# --------------------------------------------------------------------------- #
def _true_min_clearance(grid, start, wps, pitch=0.002):
    """Clearance minimum along the polyline, sampled far finer than the grid."""
    P = np.vstack([np.asarray([start], float), np.asarray(wps, float)])
    out = [P[:1]]
    for a, b in zip(P[:-1], P[1:]):
        d = float(np.hypot(*(b - a)))
        k = max(1, int(np.ceil(d / pitch)))
        t = np.linspace(0.0, 1.0, k + 1)[1:]
        out.append(a + t[:, None] * (b - a))
    return float(grid.clearance(np.vstack(out)).min())


def _pillars(rng, n):
    return [np.stack([rng.uniform(cx - 0.12, cx + 0.12, 400),
                      rng.uniform(cy - 0.12, cy + 0.12, 400)], axis=-1)
            for cx, cy in zip(rng.uniform(0.6, 2.6, n), rng.uniform(-1.3, 1.3, n))]


def test_reported_clearance_is_measured_along_the_path_not_at_its_corners():
    """`min_clearance_m` was a bare grid.clearance() over the 9 emitted
    vertices, spaced STEP_M (0.25 m) on a 0.05 m grid — so four of every five
    cells the robot crosses were never sampled.

    Reproduced over random pillar scenes: the reported figure overstated the
    true minimum by up to 0.0707 m = res*sqrt(2), the signature of vertex
    sampling on a cell-quantised field. footprint.py budgets 3-5 cm a side at a
    doorway, so the error exceeded the entire budget — and this number is what
    the deck and the agent read.
    """
    rng = np.random.default_rng(5)
    worst = 0.0
    for _ in range(60):
        g = _grid(_pillars(rng, int(rng.integers(2, 5))))
        r = plan_to_goal(g, (3.0, 0.0))
        if not r.ok or not r.waypoints:
            continue
        true_min = _true_min_clearance(g, (0.0, 0.0), r.waypoints)
        worst = max(worst, r.min_clearance_m - true_min)
    assert worst <= 0.01, (
        f"reported clearance overstates the true minimum by {worst:.4f} m")


def test_the_emitted_path_really_does_keep_the_disk_clear():
    """What the repair-hop test asserts, measured properly.

    A* holds the invariant; `shortcut` was breaking it. Its `clear()` sampled a
    chord every 0.05 m — the grid resolution — and a diagonal crosses up to
    sqrt(2) cells per cell-width, so it skipped cells. Measured on the two-box
    scene: A*'s raw path holds 0.600 m and one 2.554 m chord took it to 0.335 m
    against a 0.35 m radius, with the offending cell absent from the 52 sampled.
    """
    rng = np.random.default_rng(6)
    bad = []
    for k in range(60):
        g = _grid(_pillars(rng, int(rng.integers(2, 5))))
        r = plan_to_goal(g, (3.0, 0.0))
        if not r.ok or not r.waypoints:
            continue
        m = _true_min_clearance(g, (0.0, 0.0), r.waypoints)
        if m < 0.35 - 1e-4:
            bad.append((k, m))
    assert not bad, f"emitted paths with a sub-radius cell: {bad[:5]}"


def test_shortcut_samples_against_the_grid_it_is_checking():
    """The step must be a fraction of the resolution, not a constant equal to
    it. Pinned so a future grid at another resolution cannot silently inherit
    the 0.05 that was correct only by coincidence."""
    from asena.nav.map.occupancy import SAMPLES_PER_CELL

    for res in (0.05, 0.10):
        g = _grid([_box(1.0, 0.45, 0.15, 0.9, seed=1),
                   _box(2.0, -0.45, 0.15, 0.9, seed=2)], res=res)
        stair = [(0.05 * k, 0.05 * (k % 2)) for k in range(20)]
        out = shortcut(g, stair)
        assert out[0] == stair[0] and out[-1] == stair[-1]
    assert SAMPLES_PER_CELL >= 2
