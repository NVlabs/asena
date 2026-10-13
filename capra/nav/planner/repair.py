"""Minimal-deviation trajectory repair over the occupancy distance field.

Given a proposed chunk and a grid that says it collides, find the
NEAREST collision-free version of it. The objective is the CHOMP one:

    J = w_ref    * sum_t || p_t - p_t^orig ||^2
      + w_smooth * sum_t || p_{t+1} - 2 p_t + p_{t-1} ||^2
      + w_obs    * sum_t C(p_t),      C(p) = max(0, d_safe - d(p))^2

`d` is the euclidean distance to the nearest obstacle, straight out of
`capra.nav.map.occupancy`. The hinge matters: a cost that is zero until you are
already inside an obstacle gives the optimiser nothing to descend, so the
penalty starts biting at `d_safe` and grows quadratically inward.

WHY MINIMAL DEVIATION IS THE POINT, not a nicety. The chunk came from a proposer
that had reasons for its shape: a person approved it, or a policy conditioned it
on its own past motion. A large geometric correction hands that proposer a motion
it never asked for, and for a policy the error compounds across chunks. `w_ref`
keeps the repair close to the proposal, and it is why "closest feasible" beats
"best feasible".

THREE THINGS THAT MAKE IT ROBUST RATHER THAN CLEVER

1. HEADING IS NOT OPTIMISED AT ALL. Only positions move; every theta is carried
   through untouched. That is stronger than penalising heading deviation,
   because the executor enforces the TERMINAL yaw (drive_server takes
   yaw_target from the last waypoint and runs an explicit rotate-and-settle) —
   so a repair that shifted it would leave the robot facing somewhere the model
   never chose. Zero deviation by construction beats a soft penalty.

2. THE GRADIENT IS PRECONDITIONED by the smoothness metric (CHOMP's covariant
   update, ``M = D^T D``). Descending the raw euclidean gradient lets an
   obstacle push a single waypoint sideways — locally optimal, visibly kinked,
   and badly tracked by a pure-pursuit follower. Preconditioning spreads each
   push across the whole trajectory. It is the difference between a smooth
   repair and a jittery one that merely scores well.

3. OPTIMISE, THEN VERIFY, THEN FALL BACK. Gradient descent can terminate still
   in collision. The result is re-checked against the grid, and if it is not
   clean the caller gets the truncated original instead. The optimiser is only
   ever allowed to IMPROVE on truncation, never to replace its guarantee.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from capra.nav.map.footprint import AGENT_RADIUS_M
from capra.nav.map.occupancy import OccupancyGrid, check_path

__all__ = ["RepairWeights", "RepairResult", "repair_trajectory"]


@dataclass(frozen=True)
class RepairWeights:
    """Objective weights and the deviation budget.

    Defaults lean hard on staying close: this repairs a learned trajectory, and
    a big correction costs more (off-distribution next inference) than the
    collision it avoids costs to simply stop for.
    """

    w_ref: float = 1.0
    w_smooth: float = 0.4
    w_obs: float = 12.0
    #: Where the obstacle penalty starts. Should exceed the footprint radius so
    #: the gradient exists BEFORE the trajectory is in collision.
    d_safe: float = 0.55
    #: Hard cap on how far any waypoint may move. Past this the repair is no
    #: longer "the model's plan, nudged" — it is a different plan the model did
    #: not author, and truncation is the more honest answer.
    max_shift: float = 0.35
    iters: int = 40
    step: float = 0.35
    #: Covariant (M^-1) update. Off = raw euclidean gradient, which is
    #: what produces per-waypoint dents; exposed so the difference is
    #: measurable in a test rather than asserted in a comment.
    precondition: bool = True
    ridge: float = 1e-3          # keeps M invertible for short chunks


@dataclass(frozen=True)
class RepairResult:
    poses: np.ndarray            # (N,3) repaired, theta untouched
    ok: bool                     # verified collision-free AND inside max_shift
    max_shift_m: float
    min_clearance_m: float
    iters_run: int
    reason: str = ""

    def to_dict(self) -> dict:
        return {"ok": self.ok, "max_shift_m": round(self.max_shift_m, 3),
                "min_clearance_m": round(self.min_clearance_m, 3),
                "iters": self.iters_run, "reason": self.reason}


def _second_difference(n: int) -> np.ndarray:
    """(n-1, n) second-difference operator, start pinned at the origin.

    Row t is ``p_{t+1} - 2 p_t + p_{t-1}`` for t = 0 .. n-2, with p_{-1} the
    robot itself (at the origin, so it contributes nothing to the matrix). The
    ENDPOINT GETS NO ROW: the chunk's end is free to be where the model put it.

    An earlier version emitted a square matrix by giving the last waypoint a
    truncated row (``p_{n-2} - 2 p_{n-1}``). That is not a second difference —
    it is a spring pulling the endpoint toward the origin — so a perfectly
    straight path had a nonzero smoothness gradient and the "repair" moved a
    trajectory with no obstacle anywhere near it.
    """
    if n < 2:
        return np.zeros((0, n))
    d = np.zeros((n - 1, n))
    for t in range(n - 1):
        d[t, t] = -2.0
        d[t, t + 1] = 1.0
        if t - 1 >= 0:
            d[t, t - 1] = 1.0
    return d


def _normals(xy0: np.ndarray) -> np.ndarray:
    """Unit left-normals to the original path at each waypoint.

    The path starts at the robot, so q_0 is the origin and the tangent at
    waypoint t uses its neighbours through that.
    """
    q = np.vstack([[0.0, 0.0], xy0])                 # (n+1, 2)
    tang = np.empty_like(xy0)
    for t in range(len(xy0)):
        nxt = q[t + 2] if t + 2 < len(q) else q[t + 1]
        tang[t] = nxt - q[t]
    mag = np.linalg.norm(tang, axis=1)
    # A repeated waypoint has no tangent of its own; inherit the last real one
    # rather than emitting a zero normal, which would silently pin that
    # waypoint and make the repair quietly weaker than it reports.
    last = np.array([1.0, 0.0])
    for t in range(len(tang)):
        if mag[t] < 1e-9:
            tang[t] = last
        else:
            tang[t] = last = tang[t] / mag[t]
    return np.stack([-tang[:, 1], tang[:, 0]], axis=1)   # rot +90 deg


def _grid_gradient(grid: OccupancyGrid, xy: np.ndarray) -> np.ndarray:
    """d(distance)/d(x,y) by central differences on the distance field.

    Sampled from the grid rather than differentiated analytically: the EDT is
    piecewise-smooth and one cell of finite difference is exactly the scale the
    optimiser should see.
    """
    h = grid.res
    xy = np.asarray(xy, dtype=np.float64).reshape(-1, 2)
    dx = (grid.clearance(xy + [h, 0]) - grid.clearance(xy - [h, 0])) / (2 * h)
    dy = (grid.clearance(xy + [0, h]) - grid.clearance(xy - [0, h])) / (2 * h)
    return np.stack([dx, dy], axis=1)


def repair_trajectory(poses, grid: OccupancyGrid, *,
                      agent_radius: float = AGENT_RADIUS_M,
                      weights: RepairWeights | None = None) -> RepairResult:
    """Nudge a colliding chunk to the nearest collision-free one.

    ``poses`` is (N,3) of cumulative body-frame (x, y, theta), the trajectory
    contract. Returns the repaired poses and whether they are TRUSTWORTHY; a caller
    that gets ``ok=False`` must fall back to truncation rather than execute
    the result.
    """
    w = weights or RepairWeights()
    p0 = np.asarray(poses, dtype=np.float64).reshape(-1, 3)
    n = len(p0)
    if n == 0:
        return RepairResult(p0, False, 0.0, 0.0, 0, "empty")

    xy0 = p0[:, :2].copy()
    xy = xy0.copy()

    # LATERAL-ONLY. Each waypoint may slide along its own normal and nowhere
    # else, so the optimiser has ONE scalar per waypoint instead of two.
    #
    # This is a constraint, not an approximation, and it is what makes the
    # result safe to hand a path follower. Free 2-D descent has no notion of
    # progress: with an obstacle dead ahead, the cheapest way down J is to pull
    # waypoints BACKWARD, and on the real robot it did exactly that — a 1.2 m
    # straight chunk came back as 0.383, 0.625, 0.553, 0.853, which reverses
    # between the second and third waypoint and loses a third of its reach. A
    # pure-pursuit follower reads that fold as a spin, and "shorten the path" is
    # truncation's job, done properly, with a guarantee attached.
    #
    # Freezing the along-track coordinate makes both impossible by
    # construction: order cannot invert, reach cannot shrink, and the deviation
    # budget now means one legible thing — how far sideways the chunk may be
    # nudged. When sideways is not enough, the repair fails and truncation
    # takes over, which is the honest answer rather than a shorter collision.
    nrm = _normals(xy0)
    a = np.zeros(n)

    # The metric is the Hessian of the QUADRATIC part of J (smoothness + ref),
    # not the smoothness term alone. Second differences annihilate linear ramps,
    # so D^T D has a null space; preconditioning by its pseudo-inverse amplified
    # exactly the directions w_ref exists to restrain, and a 1e-3 ridge turned
    # that into a x1000 gain. Including w_ref * I makes the update a Newton step
    # on the part of J that is genuinely quadratic, with the obstacle hinge
    # riding along as a gradient.
    d2 = _second_difference(n)
    m = w.w_smooth * (d2.T @ d2) + (w.w_ref + w.ridge) * np.eye(n)
    m_inv = np.linalg.inv(m)

    ran = 0
    for ran in range(1, w.iters + 1):
        d = grid.clearance(xy)
        grad_d = _grid_gradient(grid, xy)

        # Hinge: only cells nearer than d_safe contribute, and the gradient
        # points AWAY from the obstacle (d increases away from it).
        viol = np.maximum(0.0, w.d_safe - d)
        g_obs = (-2.0 * viol)[:, None] * grad_d

        g_ref = 2.0 * (xy - xy0)
        g_smooth = 2.0 * (d2.T @ (d2 @ xy))
        grad = w.w_ref * g_ref + w.w_smooth * g_smooth + w.w_obs * g_obs

        # Project the 2-D gradient onto each waypoint's normal: dJ/da_t is
        # exactly grad_t. n_t, so the descent is in the scalar offsets.
        g_a = np.einsum("ij,ij->i", grad, nrm)

        # Covariant update: M^-1 spreads each obstacle push over the whole
        # trajectory instead of denting one waypoint.
        upd = (m_inv @ g_a) if w.precondition else g_a
        a = a - w.step * upd

        # Clip inside the deviation budget every iteration rather than at the
        # end — an unconstrained descent can wander far and then be clipped into
        # something neither smooth nor close. In one dimension this is just a
        # clamp, with no direction to distort.
        np.clip(a, -w.max_shift, w.max_shift, out=a)
        xy = xy0 + a[:, None] * nrm

        if np.max(np.abs(upd)) < 1e-4:
            break

    out = p0.copy()
    out[:, :2] = xy                       # theta deliberately untouched

    # VERIFY. Descent can stop in collision, and an unverified repair is worse
    # than no repair — it looks authoritative.
    v = check_path(grid, [(float(a), float(b)) for a, b in xy],
                   agent_radius=agent_radius)
    max_shift = float(np.linalg.norm(xy - xy0, axis=1).max()) if n else 0.0
    reason = ""
    ok = v.all_clear
    if not ok:
        reason = ("still blocked after descent"
                  if not v.blocked_by_unknown else "repaired into unknown space")
    elif max_shift > w.max_shift + 1e-6:
        ok, reason = False, "exceeded the deviation budget"
    return RepairResult(poses=out, ok=ok, max_shift_m=max_shift,
                        min_clearance_m=v.min_clearance_m, iters_run=ran,
                        reason=reason)


def integrate_deltas(deltas) -> np.ndarray:
    """(N,3) body-frame deltas -> cumulative poses. SE(2), not componentwise.

    Kept here so the repair path never re-derives it: adding dx/dy in the
    reference frame instead of rotating by the running heading is a real bug
    that shipped once in this repo (the old inner loop's _to_deltas) and is invisible
    whenever theta happens to be zero.
    """
    out = []
    x = y = th = 0.0
    for dx, dy, dth in np.asarray(deltas, dtype=np.float64).reshape(-1, 3):
        x += dx * math.cos(th) - dy * math.sin(th)
        y += dx * math.sin(th) + dy * math.cos(th)
        th += dth
        out.append((x, y, th))
    return np.asarray(out, dtype=np.float64)
