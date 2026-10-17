"""B-spline smoothing (asena/nav/bspline.py).

The headline test is the refusal: smoothing a collision-free path can produce a
colliding one, because a B-spline is pulled INSIDE its corners — toward
whatever the corner was avoiding. Every other property here is comfort; that
one is safety.
"""
from __future__ import annotations

import math

import numpy as np
import pytest

from asena.nav.map.footprint import AGENT_RADIUS_M
from asena.nav.map.occupancy import build_occupancy
from asena.nav.planner.bspline import bspline, max_turn_deg, smooth_path


def _grid(pts=None, res=0.05, half=3.5):
    p = (np.asarray(pts, float).reshape(-1, 2) if pts is not None
         else np.zeros((0, 2)))
    return build_occupancy(p.astype(np.float32), res=res, half=half)


def _disc(cx, cy, r=0.28, n=1400, seed=0):
    rng = np.random.default_rng(seed)
    a = rng.uniform(0, 2 * np.pi, n)
    rad = r * np.sqrt(rng.uniform(0, 1, n))
    return np.stack([cx + rad * np.cos(a), cy + rad * np.sin(a)], -1)


# --------------------------------------------------------------------------- #
# the curve itself
# --------------------------------------------------------------------------- #
def test_the_spline_is_clamped_to_its_endpoints():
    """`_reroute`'s whole contract is to end where the chunk was going. An
    unclamped spline falls short of the last control point and would be
    rejected by the endpoint test every time."""
    ctrl = [(0.0, 0.0), (1.0, 0.5), (2.0, -0.3), (3.0, 0.0)]
    c = bspline(ctrl, 3, n_out=64)
    np.testing.assert_allclose(c[0], ctrl[0], atol=1e-9)
    np.testing.assert_allclose(c[-1], ctrl[-1], atol=1e-9)


def test_a_straight_line_stays_straight():
    c = bspline([(0.0, 0.0), (1.0, 0.0), (2.0, 0.0), (3.0, 0.0)], 3, n_out=40)
    assert np.abs(c[:, 1]).max() < 1e-9


def test_the_curve_stays_inside_the_control_hull():
    """The convex-hull property, which is WHY corner-cutting is the hazard:
    the curve never bulges outward, so it can only move toward the inside of a
    turn — where the obstacle is."""
    ctrl = np.array([(0.0, 0.0), (1.0, 1.0), (2.0, 0.0), (3.0, 1.0)])
    c = bspline(ctrl, 3, n_out=200)
    assert c[:, 0].min() >= ctrl[:, 0].min() - 1e-9
    assert c[:, 0].max() <= ctrl[:, 0].max() + 1e-9
    assert c[:, 1].min() >= ctrl[:, 1].min() - 1e-9
    assert c[:, 1].max() <= ctrl[:, 1].max() + 1e-9


def test_degree_falls_back_for_short_paths():
    """Three control points cannot support a cubic; it must degrade, not raise."""
    c = bspline([(0.0, 0.0), (1.0, 1.0), (2.0, 0.0)], 3, n_out=16)
    assert len(c) == 16 and np.isfinite(c).all()


# --------------------------------------------------------------------------- #
# the safety refusal — the reason this module is not just bspline()
# --------------------------------------------------------------------------- #
def test_it_refuses_when_smoothing_would_cut_into_an_obstacle():
    """A right-angle path around a corner obstacle, with the turn hugging it.
    The spline cuts the corner; the cut must be caught and the original kept.
    """
    # An obstacle exactly inside the elbow of the path.
    grid = _grid(_disc(1.0, 1.0, r=0.55))
    path = [(1.0, 0.0), (1.4, 0.0), (1.4, 0.4), (1.4, 1.0), (1.4, 1.6)]
    before = float(grid.clearance(np.vstack([[0.0, 0.0], path])).min())
    res = smooth_path(grid, path, agent_radius=AGENT_RADIUS_M)
    after = float(grid.clearance(np.vstack([[0.0, 0.0], res.waypoints])).min())
    assert after >= min(before, AGENT_RADIUS_M) - 1e-6, (
        f"smoothing cut clearance {before:.3f} -> {after:.3f}")
    if not res.applied:
        assert "clearance" in res.reason or "endpoint" in res.reason


def test_smoothing_never_returns_a_path_under_the_agent_radius():
    """The invariant, over many random obstacle placements: whatever comes back
    fits the robot, whether or not smoothing applied."""
    rng = np.random.default_rng(7)
    checked = 0
    for _ in range(160):
        cx, cy = rng.uniform(0.6, 2.0), rng.uniform(-0.9, 0.9)
        grid = _grid(_disc(cx, cy, r=float(rng.uniform(0.2, 0.5))))
        path = [(0.25 * k, 0.0) for k in range(1, 7)]
        base = float(grid.clearance(np.vstack([[0.0, 0.0], path])).min())
        if base < AGENT_RADIUS_M:
            continue                       # input already colliding; not our claim
        checked += 1
        res = smooth_path(grid, path, agent_radius=AGENT_RADIUS_M)
        got = float(grid.clearance(np.vstack([[0.0, 0.0], res.waypoints])).min())
        assert got >= AGENT_RADIUS_M - 1e-6, (
            f"obstacle at ({cx:.2f},{cy:.2f}): {base:.3f} -> {got:.3f}, "
            f"applied={res.applied}")
    assert checked >= 10, f"only {checked} usable cases"


def test_a_refusal_returns_the_input_unchanged():
    grid = _grid(_disc(1.0, 0.35, r=0.5))
    path = [(0.25 * k, 0.0) for k in range(1, 7)]
    res = smooth_path(grid, path, agent_radius=AGENT_RADIUS_M)
    if not res.applied:
        assert [tuple(p) for p in res.waypoints] == path


# --------------------------------------------------------------------------- #
# it has to actually help, or it is cost without benefit
# --------------------------------------------------------------------------- #
def test_it_softens_a_sharp_corner_in_open_space():
    """With room to work in, the whole point: measured 79 deg -> 46 deg on a
    real detour around a person."""
    grid = _grid()                          # nothing in the way
    path = [(0.5, 0.0), (1.0, 0.0), (1.0, 0.5), (1.0, 1.0), (1.5, 1.0)]
    res = smooth_path(grid, path, agent_radius=AGENT_RADIUS_M, max_wp=32)
    assert res.applied, res.reason
    assert max_turn_deg(res.waypoints) < max_turn_deg(path) - 10.0, (
        f"{max_turn_deg(path):.1f} -> {max_turn_deg(res.waypoints):.1f}")


def test_the_output_keeps_the_waypoint_contract():
    """A smoothed chunk must be substitutable for an unsmoothed one: same
    spacing bound, same count bound."""
    from asena.nav.planner.astar import STEP_M
    grid = _grid()
    path = [(0.5, 0.0), (1.0, 0.0), (1.0, 0.5), (1.0, 1.0), (1.5, 1.0)]
    res = smooth_path(grid, path, agent_radius=AGENT_RADIUS_M, max_wp=32)
    assert res.applied, res.reason
    assert len(res.waypoints) <= 32
    pts = np.vstack([[0.0, 0.0], np.array(res.waypoints)])
    seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    assert seg.max() <= STEP_M + 1e-6, f"a {seg.max():.3f} m hop"


def test_a_cap_too_tight_to_reach_the_end_refuses_rather_than_stopping_short():
    """Truncating to fit a cap drops the LAST point — the endpoint the detour
    contract rests on. Refusing is right; quietly returning a path that stops
    short is not."""
    grid = _grid()
    path = [(0.5, 0.0), (1.0, 0.0), (1.0, 0.5), (1.0, 1.0), (1.5, 1.0)]
    res = smooth_path(grid, path, agent_radius=AGENT_RADIUS_M, max_wp=3)
    assert not res.applied and "endpoint" in res.reason
    assert [tuple(p) for p in res.waypoints] == path


def test_the_default_cap_does_not_truncate_the_curve():
    """Defaulting the cap to the INPUT count truncated any path that filled its
    horizon, so smoothing silently never applied there."""
    grid = _grid()
    path = [(0.5, 0.0), (1.0, 0.0), (1.0, 0.5), (1.0, 1.0), (1.5, 1.0)]
    res = smooth_path(grid, path, agent_radius=AGENT_RADIUS_M)
    assert res.applied, res.reason


def test_the_endpoint_survives_smoothing():
    """Non-negotiable: a detour that does not arrive is rejected by the caller."""
    grid = _grid()
    path = [(0.5, 0.0), (1.0, 0.3), (1.4, 0.9), (1.8, 1.4)]
    res = smooth_path(grid, path, agent_radius=AGENT_RADIUS_M, max_wp=32)
    assert math.hypot(res.waypoints[-1][0] - 1.8,
                      res.waypoints[-1][1] - 1.4) < 0.1


@pytest.mark.parametrize("n", [0, 1, 2])
def test_too_short_to_smooth_is_returned_not_raised(n):
    grid = _grid()
    path = [(0.25 * k, 0.0) for k in range(1, n + 1)]
    res = smooth_path(grid, path, agent_radius=AGENT_RADIUS_M)
    assert not res.applied
    assert len(res.waypoints) == n


def test_clearance_is_measured_along_the_path_not_only_at_waypoints():
    """Sampling clearance AT the waypoints is not a collision check.

    Clearance is 1-Lipschitz, so two waypoints STEP_M (0.25 m) apart that each
    sit at exactly agent_radius (0.35 m) permit a midpoint at 0.225 m — well
    inside the robot's disk. check_path densifies at 0.05 m for precisely this
    reason; smooth_path did not, and the guard's reroute hands its smoothed
    path straight to follow_path with no check_path behind it.

    This pins the property directly: whatever clearance smooth_path reports,
    the returned path must actually hold it EVERYWHERE, not just at its
    vertices.
    """
    from asena.nav.planner.bspline import _densify

    rng = np.random.default_rng(3)
    worst_gap = 0.0
    for _ in range(120):
        cx = float(rng.uniform(0.6, 2.2))
        cy = float(rng.uniform(-0.7, 0.7))
        grid = _grid(_disc(cx, cy, r=float(rng.uniform(0.15, 0.45))))
        path = [(0.25 * k, 0.0) for k in range(1, 9)]
        res = smooth_path(grid, path, agent_radius=AGENT_RADIUS_M)

        poly = np.vstack([[0.0, 0.0], np.array(res.waypoints)])
        at_vertices = float(grid.clearance(poly).min())
        along_path = float(grid.clearance(_densify(poly)).min())
        worst_gap = max(worst_gap, at_vertices - along_path)

        # The real invariant: if smoothing was applied, the whole path fits.
        if res.applied:
            assert along_path >= AGENT_RADIUS_M - 1e-6, (
                f"obstacle at ({cx:.2f},{cy:.2f}): vertices say "
                f"{at_vertices:.3f} m but the path dips to {along_path:.3f} m")

    # And prove the two measurements really can disagree, so this test is not
    # vacuously passing on a densification that never mattered.
    assert worst_gap > 0.01, (
        "vertex-only and along-path clearance never diverged in 120 scenes — "
        "the scenario generator is not exercising the hazard")
