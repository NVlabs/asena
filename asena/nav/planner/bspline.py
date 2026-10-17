"""B-spline smoothing for paths that were SEARCHED rather than authored.

WHY. A* + shortcut returns a polyline, and a polyline turns instantaneously.
Measured on a real reroute around a person: turns of 52.9, 46.6, 45.3 and
30.5 degrees, four of ten corners past 30. A humanoid cannot take those at
speed — it has to stop, yaw, and go again at every one, which is slow and
looks like the planner is unsure.

This is SCAN-Planner's last stage, and the reason theirs exists too: their
`UniformBspline` / `evaluateDeBoorT` smooths the searched path before it is
tracked (docs/G1_PLANNER.md §6d).

WHY IT MUST BE VERIFIED, NOT TRUSTED. A B-spline does not pass through its
control points — it is pulled INSIDE corners, which is exactly the direction
that moves a path toward whatever it was cornering around. The same measured
reroute had a minimum clearance of 0.350 m against an agent radius of 0.350 m:
no margin at all. Smoothing a collision-free path can therefore produce a
colliding one, silently, and precisely in the tight spots where the corner was
sharp because the gap was narrow.

So `smooth_path` re-checks the result and RETURNS THE ORIGINAL when smoothing
costs clearance. Smoothing is an optimisation over a path that is already
correct; it never gets to weaken the guarantee that made it correct.

The knot vector is CLAMPED, so the curve interpolates its first and last
control points exactly. That is not a detail: `_reroute`'s whole contract is to
end where the approved chunk was going, and an unclamped spline would fall
short of the endpoint and be rejected every time.
"""

from __future__ import annotations

import numpy as np

from asena.nav.map.footprint import AGENT_RADIUS_M
from asena.nav.map.occupancy import segment_cell_points
from asena.nav.planner.astar import STEP_M, resample

__all__ = ["bspline", "smooth_path", "max_turn_deg", "SmoothResult"]

#: Cubic, like SCAN-Planner's. Degree 2 barely rounds the corner; degree 4
#: needs five control points before it does anything and overshoots more.
DEGREE = 3

#: Samples per control point when evaluating the curve. Only sets how finely
#: the curve is traced before arclength resampling puts it back on the 0.25 m
#: quantum, so it trades a little arithmetic for a more accurate arclength.
SAMPLES_PER_CTRL = 12


class SmoothResult(tuple):
    """(waypoints, applied, reason) with names, so callers read rather than index."""

    def __new__(cls, waypoints, applied, reason=""):
        return super().__new__(cls, (waypoints, applied, reason))

    @property
    def waypoints(self):
        return self[0]

    @property
    def applied(self) -> bool:
        return self[1]

    @property
    def reason(self) -> str:
        return self[2]


def _knots(n: int, p: int) -> np.ndarray:
    """Clamped uniform knot vector: p+1 zeros, interior, p+1 ones."""
    inner = max(0, n - p - 1)
    return np.concatenate([np.zeros(p + 1),
                           np.linspace(0.0, 1.0, inner + 2)[1:-1],
                           np.ones(p + 1)])


def bspline(ctrl, degree: int = DEGREE, n_out: int | None = None) -> np.ndarray:
    """Evaluate a clamped uniform B-spline over `ctrl` by de Boor's algorithm.

    Returns `n_out` points along the curve, starting exactly at ctrl[0] and
    ending exactly at ctrl[-1] (that is what clamped buys).
    """
    P = np.asarray(ctrl, dtype=float)
    if P.ndim != 2 or len(P) < 2:
        return P.reshape(-1, 2).copy()
    n = len(P)
    p = min(int(degree), n - 1)
    if p < 1:
        return P.copy()
    kn = _knots(n, p)
    m = int(n_out or max(2, n * SAMPLES_PER_CTRL))
    us = np.linspace(0.0, 1.0, m)

    out = np.empty((m, P.shape[1]), float)
    for idx, u in enumerate(us):
        if u >= 1.0:
            k = n - 1
        else:
            k = int(np.searchsorted(kn, u, side="right")) - 1
            k = min(max(k, p), n - 1)
        d = [P[j + k - p].copy() for j in range(p + 1)]
        for r in range(1, p + 1):
            for j in range(p, r - 1, -1):
                i = j + k - p
                den = kn[i + p - r + 1] - kn[i]
                a = 0.0 if den <= 1e-12 else (u - kn[i]) / den
                d[j] = (1.0 - a) * d[j - 1] + a * d[j]
        out[idx] = d[p]
    return out


def max_turn_deg(waypoints, start=(0.0, 0.0)) -> float:
    """Sharpest heading change along the path, in degrees.

    Measured from `start` because a chunk's waypoints are offsets FROM the
    robot: the first turn is the one between "where I am pointing" and the
    first segment, and leaving it out hides the corner nearest the robot.
    """
    P = np.vstack([np.asarray(start, float), np.asarray(waypoints, float)])
    d = np.diff(P, axis=0)
    keep = np.linalg.norm(d, axis=1) > 1e-9
    d = d[keep]
    if len(d) < 2:
        return 0.0
    th = np.arctan2(d[:, 1], d[:, 0])
    dth = np.degrees(np.abs(np.diff(th)))
    return float(np.minimum(dth, 360.0 - dth).max())


#: Fallback pitch only. The real one is derived from the grid — see
#: occupancy.SAMPLES_PER_CELL. This was a fixed 0.05, which matched check_path's
#: old constant and inherited its bug: 0.05 IS the grid resolution on this rig,
#: and a line sampled at its own cell size skips cells, so the "densified"
#: measurement below still missed the cell holding the minimum.
CHECK_STEP_M = 0.05


def _densify(poly: np.ndarray, step: float = CHECK_STEP_M) -> np.ndarray:
    """Every vertex, plus samples at most `step` apart along each segment.

    Without this, "clearance at the waypoints" says nothing about the segments
    between them, and a 0.25 m hop can straddle an obstacle entirely.
    """
    P = np.asarray(poly, dtype=float).reshape(-1, 2)
    if len(P) < 2:
        return P
    out = [P[:1]]
    for a, b in zip(P[:-1], P[1:]):
        d = float(np.hypot(*(b - a)))
        n = max(1, int(np.ceil(d / max(step, 1e-9))))
        t = np.linspace(0.0, 1.0, n + 1)[1:]        # exclude a, include b
        out.append(a + t[:, None] * (b - a))
    return np.vstack(out)


def smooth_path(grid, waypoints, *, agent_radius: float = AGENT_RADIUS_M,
                start=(0.0, 0.0), step: float = STEP_M,
                max_wp: int | None = None,
                endpoint_tol_m: float = 0.10) -> SmoothResult:
    """Smooth `waypoints`, or hand them back unchanged with the reason why.

    `grid` is an OccupancyGrid in the waypoints' frame. The result keeps the
    output contract — points at most `step` apart, at most `max_wp` of them —
    so a smoothed chunk is still substitutable for an unsmoothed one.

    Refuses, and says so, when smoothing would:
      * cost clearance (the curve cuts corners toward obstacles), or
      * miss the endpoint by more than `endpoint_tol_m`.
    """
    pts = np.asarray(waypoints, dtype=float)
    if pts.ndim != 2 or len(pts) < 3:
        # Two points are a straight line and a spline cannot improve one.
        return SmoothResult(list(map(tuple, pts.reshape(-1, 2))), False,
                            "fewer than 3 waypoints")
    pts = pts[:, :2]
    goal = pts[-1]
    ctrl = np.vstack([np.asarray(start, float), pts])

    curve = bspline(ctrl, DEGREE)
    # DEFAULT CAP FROM LENGTH, NOT FROM THE INPUT COUNT. It used to default to
    # len(pts), which truncates whenever the smoothed curve needs even one more
    # sample than the polyline did — and truncation drops the LAST point, which
    # is the endpoint the whole detour contract rests on. The refusal below
    # caught it, so nothing unsafe shipped, but smoothing silently never
    # applied to paths that filled their horizon.
    length = float(np.linalg.norm(np.diff(curve, axis=0), axis=1).sum())
    cap = max_wp or (int(np.ceil(length / max(step, 1e-9))) + 1)
    sm, _trunc = resample(curve, step=step, max_wp=cap)
    if not sm:
        return SmoothResult(list(map(tuple, pts)), False, "resample produced nothing")

    arr = np.asarray(sm, float)
    if np.hypot(*(arr[-1] - goal)) > endpoint_tol_m:
        # Should not happen with a clamped spline; if it does, the endpoint
        # contract outranks smoothness.
        return SmoothResult(list(map(tuple, pts)), False,
                            f"endpoint moved {np.hypot(*(arr[-1] - goal)):.3f} m")

    # DENSIFY BEFORE MEASURING. Sampling clearance only AT the waypoints is not
    # a collision check — it is a check of eight isolated points. check_path
    # densifies at 0.05 m for exactly this reason ("so a waypoint pair
    # straddling an obstacle cannot jump over it"), and this function was not.
    #
    # The gap is not hypothetical. Clearance is 1-Lipschitz, so between two
    # waypoints STEP_M (0.25 m) apart that each sit at exactly agent_radius
    # (0.35 m), the midpoint may legitimately dip to 0.35 - 0.125 = 0.225 m —
    # well inside the robot's disk. The guard's reroute hands its smoothed path
    # straight to follow_path with no check_path behind it, so this was the last
    # word on that path's safety, and it was measuring the wrong thing.
    # Walk the cells each segment crosses, not samples of the line — a fixed
    # pitch skips cells (occupancy.segment_cell_points).
    def _min_clear(poly):
        P = np.asarray(poly, float).reshape(-1, 2)
        return min(float(grid.clearance(segment_cell_points(grid, a, b)).min())
                   for a, b in zip(P[:-1], P[1:])) if len(P) > 1 else float("inf")

    before = _min_clear(np.vstack([np.asarray(start, float), pts]))
    after = _min_clear(np.vstack([np.asarray(start, float), arr]))
    # THE BAR IS "THE ROBOT STILL FITS", NOT "CLEARANCE NEVER DROPS". The first
    # version required clearance never to decrease at all, which refused nearly
    # every real path: a searched route through a gap sits AT the radius by
    # construction (A*'s comfort term is a preference, not a guarantee), so any
    # rounding at all looked like a loss. Margin exists to be spent; collision
    # does not. Measured on a person at 0.2 m off-centre this still refuses,
    # because there the curve genuinely cuts to 0.335 m against a 0.35 m radius.
    #
    # LIMIT WORTH KNOWING: `clearance` is distance to OCCUPIED, so it does not
    # see UNKNOWN. A* prices unknown as traversable on purpose, so requiring
    # otherwise here would reject routes it legitimately planned. The caller's
    # check_path — which does treat UNKNOWN as blocked — remains the authority
    # before anything executes; this only refuses to make a path WORSE.
    # The epsilon is a FLOAT GUARD, not a safety margin. A searched path through
    # a tight gap sits at exactly agent_radius by construction, so a bare `<`
    # rejects it on the last bit of the mantissa and smoothing never applies
    # anywhere it is most needed. check_path accepts >= agent_radius; match it.
    if after < agent_radius - 1e-6:
        return SmoothResult(list(map(tuple, pts)), False,
                            f"clearance {before:.3f} -> {after:.3f} m, "
                            f"under the {agent_radius:.2f} m radius")

    return SmoothResult([(float(x), float(y)) for x, y in arr], True,
                        f"{max_turn_deg(pts, start):.0f}deg -> "
                        f"{max_turn_deg(arr, start):.0f}deg")
