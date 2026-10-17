"""asena.nav.planner.repair — minimal-deviation trajectory repair.

The tests that matter are the refusals. An optimiser that silently returns a
still-colliding path is worse than none, because it looks authoritative; so
`ok` is the contract, not the poses.
"""
from __future__ import annotations

import math

import numpy as np
import pytest

from asena.nav.map.occupancy import build_occupancy, check_path
from asena.nav.planner.repair import RepairWeights, integrate_deltas, repair_trajectory


def _blob(cx, cy, r=0.35, n=300):
    t = np.linspace(0, 2 * np.pi, n)
    return np.stack([cx + r * np.cos(t), cy + r * np.sin(t)], axis=1)


def _straight(n=6, dx=0.35):
    return np.stack([np.arange(1, n + 1) * dx, np.zeros(n), np.zeros(n)], axis=1)


def test_clear_path_is_left_essentially_alone():
    """No obstacle, no reason to move — w_ref should dominate."""
    g = build_occupancy(_blob(0.0, 3.0))
    p = _straight()
    r = repair_trajectory(p, g, agent_radius=0.30)
    assert r.ok
    assert r.max_shift_m < 0.05


def test_a_graze_is_routed_around_and_verified():
    """The case repair is FOR: a near-miss the budget can absorb."""
    g = build_occupancy(_blob(1.4, 0.18, r=0.12))
    p = _straight()
    assert not check_path(g, p[:, :2], agent_radius=0.15).all_clear
    r = repair_trajectory(p, g, agent_radius=0.15)
    assert r.ok, r.reason
    assert check_path(g, r.poses[:, :2], agent_radius=0.15).all_clear
    assert r.max_shift_m > 0.03          # it actually moved
    assert r.min_clearance_m >= 0.15


def test_a_real_blockage_is_refused_rather_than_half_dodged():
    """Repair handles grazes; truncation handles blockage.

    A 0.30 m obstacle with a 0.25 m footprint needs 0.55 m of lateral room,
    against a 0.35 m deviation budget. The optimiser routes as far as it is
    allowed, verifies, and REFUSES — it does not ship the best-effort path,
    because a path that is merely less colliding is still colliding.
    """
    g = build_occupancy(_blob(1.4, 0.0, r=0.30))
    r = repair_trajectory(_straight(), g, agent_radius=0.25)
    assert not r.ok
    assert "blocked" in r.reason
    assert r.max_shift_m == pytest.approx(0.35, abs=1e-6)   # tried its hardest


def test_heading_is_never_touched():
    """The executor enforces the TERMINAL yaw, so a repair that rotated it
    would leave the robot facing somewhere the model never chose."""
    g = build_occupancy(_blob(1.4, 0.0, r=0.30))
    p = _straight()
    p[:, 2] = np.linspace(0.1, 0.9, len(p))
    r = repair_trajectory(p, g, agent_radius=0.25)
    assert np.allclose(r.poses[:, 2], p[:, 2])


def test_refuses_when_the_gap_is_too_narrow_to_reach():
    """Boxed in: no nearby feasible path exists, so `ok` must be False rather
    than a confident-looking colliding one."""
    walls = np.vstack([_blob(1.2, 0.0, r=0.9, n=600)])
    g = build_occupancy(walls)
    r = repair_trajectory(_straight(), g, agent_radius=0.35,
                          weights=RepairWeights(max_shift=0.15))
    assert not r.ok
    assert r.reason


def test_deviation_budget_is_enforced():
    """Past the budget the result is a different plan, not the model's nudged."""
    g = build_occupancy(_blob(1.4, 0.18, r=0.12))
    w = RepairWeights(max_shift=0.10)
    r = repair_trajectory(_straight(), g, agent_radius=0.25, weights=w)
    assert r.max_shift_m <= 0.10 + 1e-6


def _max_accel(xy: np.ndarray) -> float:
    a = xy[2:] - 2 * xy[1:-1] + xy[:-2]
    return float(np.linalg.norm(a, axis=1).max())


def test_preconditioning_produces_a_smoother_repair_than_raw_descent():
    """The design claim, measured rather than asserted.

    Raw euclidean descent lets an obstacle shove ONE waypoint sideways — locally
    optimal, and badly tracked by a 0.40 m-lookahead pure-pursuit follower. The
    covariant M^-1 update spreads that push along the trajectory. Both are run
    on the same scene so the comparison is like-for-like.
    """
    g = build_occupancy(_blob(1.4, 0.18, r=0.12))
    p = _straight()
    pre = repair_trajectory(p, g, agent_radius=0.15,
                            weights=RepairWeights(precondition=True))
    raw = repair_trajectory(p, g, agent_radius=0.15,
                            weights=RepairWeights(precondition=False))
    assert _max_accel(pre.poses[:, :2]) < _max_accel(raw.poses[:, :2])


def test_repair_curvature_stays_trackable():
    """Some curvature is inherent — the path dodges and then returns to the
    endpoint the model chose, which is wanted. What must not happen is a
    per-waypoint spike, so this bounds it against the step spacing."""
    g = build_occupancy(_blob(1.4, 0.18, r=0.12))
    r = repair_trajectory(_straight(), g, agent_radius=0.15)
    assert _max_accel(r.poses[:, :2]) < 0.35        # one step of spacing


def test_unknown_space_is_not_a_valid_repair_target():
    """Routing into shadow is not a fix — it is the fail-open in disguise."""
    wall = np.stack([np.full(400, 1.5), np.linspace(-2.0, 2.0, 400)], axis=1)
    g = build_occupancy(wall)
    r = repair_trajectory(_straight(n=8), g, agent_radius=0.25)
    assert not r.ok


def test_integrate_deltas_rotates_by_running_heading():
    """SE(2), not componentwise — the bug that shipped in vln_inner.

    [(0,0,90deg), (1,0,0)] must end up at (0,1), not (1,0): the second step is
    taken in the frame the first one left behind.
    """
    out = integrate_deltas([(0.0, 0.0, math.pi / 2), (1.0, 0.0, 0.0)])
    assert out[-1][0] == pytest.approx(0.0, abs=1e-9)
    assert out[-1][1] == pytest.approx(1.0, abs=1e-9)


def _along_track(xy: np.ndarray, ref: np.ndarray) -> np.ndarray:
    """Progress of each repaired point along the ORIGINAL path's direction."""
    d = ref[-1] - np.array([0.0, 0.0])
    u = d / (np.linalg.norm(d) or 1.0)
    return xy @ u


def test_repair_never_folds_back_on_itself():
    """The defect the real robot produced, pinned.

    A 1.2 m straight chunk into a table came back as
    0.383, 0.625, 0.553, 0.853 — waypoint 3 BEHIND waypoint 2. Free 2-D descent
    has no notion of progress, so with the obstacle dead ahead the cheapest
    direction was backwards. A pure-pursuit follower reads that reversal as a
    spin, and the chunk also lost a third of its reach: a silent, worse-behaved
    truncation with none of truncation's guarantee.
    """
    g = build_occupancy(_blob(1.25, 0.0, r=0.30))
    p = np.stack([np.arange(1, 5) * 0.3, np.zeros(4), np.zeros(4)], axis=1)
    r = repair_trajectory(p, g, agent_radius=0.30)
    s = _along_track(r.poses[:, :2], p[:, :2])
    assert np.all(np.diff(s) > -1e-9), f"path folds: along-track {s}"


def test_repair_never_shortens_the_chunk():
    """Retraction is truncation's job, and truncation does it with a proof.

    An optimiser allowed to pull the endpoint in produces a shorter path whose
    tip is 'clear' only because it stops earlier — indistinguishable from a
    repair in the result, but with no safe-prefix guarantee behind it.
    """
    g = build_occupancy(_blob(1.4, 0.0, r=0.30))
    p = np.stack([np.arange(1, 6) * 0.32, np.zeros(5), np.zeros(5)], axis=1)
    r = repair_trajectory(p, g, agent_radius=0.25)
    reach0 = float(np.linalg.norm(p[-1, :2]))
    reach1 = float(np.linalg.norm(r.poses[-1, :2]))
    assert reach1 >= reach0 - 1e-6, f"reach shrank {reach0:.3f} -> {reach1:.3f}"


def test_deviation_is_purely_lateral():
    """Every waypoint moves perpendicular to its own local tangent.

    This is the constraint the two properties above fall out of, so it is
    worth asserting directly rather than only through its consequences.
    """
    g = build_occupancy(_blob(1.0, 0.25, r=0.25))
    p = _straight(n=5, dx=0.3)
    r = repair_trajectory(p, g, agent_radius=0.25)
    # Original heads along +x, so every displacement must be pure +/-y.
    dxy = r.poses[:, :2] - p[:, :2]
    assert np.abs(dxy[:, 0]).max() < 1e-6, f"along-track drift {dxy[:, 0]}"
    assert np.abs(dxy[:, 1]).max() > 1e-3, "nothing moved — test is vacuous"
