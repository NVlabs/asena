"""Goal -> path over the terrain map. Phase 3, see docs/G1_PLANNER.md §6c.

Seed with a search, refine with a gradient — SCAN-Planner's shape, assembled
from parts that already exist:

    goal -> A* -> shortcut -> repair_trajectory -> waypoints

A* rather than a motion-primitive library because primitives are GREEDY for
goal-seeking: one reaches 2.5 m, so planning to a goal means picking the
endpoint best aligned with it, and a U-shaped obstacle traps that immediately —
every candidate reducing goal distance is blocked and the ones that help go
backwards first. CMU pairs their library with a visibility-graph route planner
above it for exactly this reason. §6c has the full argument.

This module PLANS ONLY. No drive calls, no guard. The caller still runs
check_path and the human gate still applies.
"""

from __future__ import annotations

import heapq
import math
from dataclasses import dataclass

import numpy as np

from asena.nav.map.footprint import AGENT_RADIUS_M
from asena.nav.map.occupancy import (
    OCCUPIED,
    UNKNOWN,
    OccupancyGrid,
    check_path,
    segment_cell_points,
)

__all__ = ["PlanResult", "astar_grid", "plan_to_goal", "shortcut", "resample",
           "STEP_M", "MAX_WP", "HORIZON_M"]

#: THE TRAJECTORY CONTRACT: 8 cumulative body-frame waypoints at a 0.25 m
#: quantum. Everything downstream — the guard, the splice trigger, the drive
#: server's progress accounting, the deck — is built against that shape.
#:
#: Waypoints spaced wherever the shortcutter happened to place them would be,
#: for an open run, ONE hop of 3 m. Same consumers, two contracts: `travelled_fraction` and the splice threshold both mean something
#: different when a "waypoint" can be 3 m or 0.2 m, and a guard that re-checks
#: the REMAINING waypoints has a much coarser handle on a path made of three
#: long segments than on one made of eight short ones.
#:
#: So every producer emits this shape. This is a substitution property:
#: whichever produced the chunk, the rest of the stack cannot tell.
STEP_M = 0.25
MAX_WP = 8
#: 2.0 m — the open-loop commitment per chunk, about 5.7 s at NOMINAL_SPEED_MS.
#: A goal further than this is not refused, it is APPROACHED: the plan is
#: truncated to the horizon and the caller re-plans, which is the receding
#: horizon this planner has always assumed (§6c) and now actually enforces.
HORIZON_M = STEP_M * MAX_WP

#: Cost multiplier for crossing UNKNOWN. Traversable, never blocked: check_path
#: treats UNKNOWN as blocked, which is right for VERIFYING a proposed path and
#: fatal for GENERATING one — in fog-of-war the search would fail before the
#: robot left its own footprint.
UNKNOWN_COST = 3.0

#: How far beyond the robot's radius the search tries to stay. Without it A*
#: returns the shortest path, which shaves every corner at exactly
#: AGENT_RADIUS_M and leaves repair nothing to work with.
COMFORT_M = 0.25

_NEIGHBOURS = [(-1, 0, 1.0), (1, 0, 1.0), (0, -1, 1.0), (0, 1, 1.0),
               (-1, -1, math.sqrt(2)), (-1, 1, math.sqrt(2)),
               (1, -1, math.sqrt(2)), (1, 1, math.sqrt(2))]


@dataclass(frozen=True)
class PlanResult:
    """Cumulative body-frame waypoints, in the trajectory contract (STEP_M, MAX_WP)."""

    waypoints: list[tuple[float, float]]
    status: str          # planned | clamped | snapped | blocked | goal_unreachable
    length_m: float = 0.0
    min_clearance_m: float = 0.0
    nodes_expanded: int = 0
    goal_xy: tuple[float, float] = (0.0, 0.0)
    #: Terminal heading, from the direction of travel into the last waypoint.
    #: Only the final one — intermediate headings are the executor's business.
    goal_yaw: float | None = None
    smoothed: bool = False
    repair: dict | None = None
    #: The route reached the goal but was CUT at the horizon, so the last
    #: waypoint is a staging post rather than the destination. The caller
    #: re-plans from there; the FSM keeps the goal (nav_fsm.py).
    truncated: bool = False
    #: Length of the full route to the goal, which exceeds `length_m` exactly
    #: when `truncated`. Kept so a caller can report distance-to-go without
    #: re-planning, and so the deck can say "2.0 of 4.3 m".
    full_length_m: float = 0.0

    @property
    def ok(self) -> bool:
        return self.status in ("planned", "clamped", "snapped")


def narrate(status: str, *, length_m: float = 0.0, full_length_m: float = 0.0,
            min_clearance_m: float = 0.0, truncated: bool = False,
            pulled_m: float = 0.0, snap_within_m: float = 0.5) -> str:
    """The planner's verdict as a sentence — for HEALTHY points too.

    The agent picks its next goal from whatever this says, so the sentence must
    carry what to DO with the verdict, not just name it. A bare
    "goal_unreachable" teaches nothing; "that point is on an obstacle, pick
    visibly open floor" changes the next goal. Pure function
    of the plan-result fields so it is unit-testable without a robot.
    """
    base = status.split(" (aim", 1)[0]   # nav_plan_goal suffixes the pull-in
    if base == "goal_unreachable":
        return (f"REJECTED: the target and everything within {snap_within_m} m "
                "of it is occupied or inside an obstacle's safety margin — "
                "that point is ON an obstacle. Pick visibly open floor.")
    if base == "start_blocked":
        # A TRUE STATEMENT INSTEAD OF A USEFUL-SOUNDING ONE. This used to
        # narrate as "blocked" below, telling the model to pick a different
        # target — advice that cannot work, because no target can, and which
        # it therefore repeated indefinitely.
        return ("REJECTED: the ROBOT is standing on an obstacle cell, so no "
                "route can start from here. This is not about the target — "
                "every target fails identically. Back the robot out first "
                "(a short reverse or a turn), or clear the map if the "
                "obstacle under it is a ghost.")
    if base == "blocked":
        return ("REJECTED: no traversable path from here to the target on the "
                "current map — remembered obstacles wall off every route. "
                "Pick a target in a different direction, or closer.")
    if not base or base == "error":
        return "REJECTED: planning failed — no verdict from the local planner."

    bits = []
    if base == "planned":
        bits.append(f"route CLEAR, {length_m:.1f} m")
    elif base == "snapped":
        bits.append("target was inside an obstacle's safety margin — planning "
                    f"to the nearest free spot ({length_m:.1f} m route)")
    elif base == "clamped":
        bits.append("target beyond the local map — walking its bearing "
                    f"({length_m:.1f} m committed), replanning en route")
    else:
        bits.append(f"route {base}, {length_m:.1f} m")
    if pulled_m:
        bits.append(f"aim pulled {pulled_m:.1f} m short of the target (its "
                    "cell is blocked; the executor keeps the true goal and "
                    "re-aims every tick)")
    if truncated and full_length_m > length_m:
        bits.append(f"committed to the first {length_m:.1f} of "
                    f"{full_length_m:.1f} m (planning horizon)")
    if 0 < min_clearance_m < 0.15:
        bits.append(f"TIGHT: only {min_clearance_m:.2f} m clearance at the "
                    "narrowest point")
    return "; ".join(bits) + "."


def _traversable(grid: OccupancyGrid, agent_radius: float) -> np.ndarray:
    """Cells where the robot's disk fits. UNKNOWN is allowed — priced, not banned."""
    return (grid.state != OCCUPIED) & (grid.dist >= agent_radius)


def astar_grid(grid: OccupancyGrid, start_ij: tuple[int, int],
               goal_ij: tuple[int, int], *,
               agent_radius: float = AGENT_RADIUS_M,
               comfort_m: float = COMFORT_M,
               unknown_cost: float = UNKNOWN_COST) -> tuple[list, int]:
    """8-connected A* over the grid. Returns (path_ij, nodes_expanded).

    Step cost is distance, plus a clearance term that makes the search prefer
    room over the shortest line, plus a penalty for UNKNOWN. The clearance term
    is what stops A* shaving every corner at exactly the radius and handing
    repair a path with no slack to work in.
    """
    n = grid.n
    free = _traversable(grid, agent_radius)
    if not free[start_ij]:
        # THE ROBOT IS ALREADY STANDING HERE, so "here is impassable" cannot be
        # true — it is the margin talking, not the map. Parked 0.30 m from a
        # desk, every cell within agent_radius of an obstacle is banned, the
        # START is one of them, and this returned [] with ZERO nodes expanded.
        # The caller reported "blocked", which narrates as "remembered
        # obstacles wall off every route" — blaming the map and the route for
        # a fact about where the robot is standing, and advising a different
        # target, which cannot possibly help. Observed repeating live.
        #
        # The FIRST version of this relaxed the WHOLE GRID to the start's
        # clearance, which authorised wall-hugging routes end to end — and the
        # chunk checker and the 20 Hz guard, still demanding the full margin,
        # vetoed every one: four consecutive planned->blocked pairs and ten of
        # twelve legs guard-killed in one recorded session. An escape hatch that
        # exists in one layer and is refused by the next two is a stuck robot
        # with extra steps.
        #
        # So the relaxation ANNEALS, with exactly check_path's rule: a cell at
        # straight-line distance d from the start is passable if its clearance
        # is at least min(radius, max(here, FLOOR) + RAMP * d). Tight cells
        # are usable only near the spot the robot already occupies; a metre
        # out, the full margin applies. The planner can no longer promise
        # anything the executors will not honour. OCCUPIED stays banned
        # outright at any distance.
        from asena.nav.map.occupancy import (  # noqa: PLC0415
            CLEARANCE_RAMP,
            HERE_CLEAR_FLOOR,
        )
        here = float(grid.dist[start_ij])
        if here <= 0.0:
            return [], 0        # standing ON an obstacle: genuinely stuck
        ii, jj = np.ogrid[:n, :n]
        d_cells = np.hypot(ii - start_ij[0], jj - start_ij[1]) * grid.res
        # max(here - res,...) mirrors check_path's noise tolerance — the two
        # sides of the contract must stay identical or the planner promises
        # what the checker refuses (the original stuck bug, in miniature).
        req = np.minimum(agent_radius,
                         max(here - grid.res, HERE_CLEAR_FLOOR)
                         + CLEARANCE_RAMP * d_cells)
        free = (grid.state != OCCUPIED) & (grid.dist >= req)
        if not free[start_ij]:
            return [], 0        # start refused even at its own clearance

    res = grid.res
    # Penalty grows as clearance falls below (radius + comfort); zero beyond.
    slack = np.maximum(0.0, (agent_radius + comfort_m) - grid.dist) / max(comfort_m, 1e-6)
    unk = (grid.state == UNKNOWN)

    g = np.full((n, n), np.inf)
    g[start_ij] = 0.0
    came: dict[tuple[int, int], tuple[int, int]] = {}
    closed = np.zeros((n, n), bool)

    def h(i: int, j: int) -> float:
        return math.hypot(i - goal_ij[0], j - goal_ij[1]) * res

    heap = [(h(*start_ij), start_ij)]
    expanded = 0
    while heap:
        _, cur = heapq.heappop(heap)
        if closed[cur]:
            continue
        closed[cur] = True
        expanded += 1
        if cur == goal_ij:
            break
        ci, cj = cur
        for di, dj, w in _NEIGHBOURS:
            ni, nj = ci + di, cj + dj
            if not (0 <= ni < n and 0 <= nj < n) or closed[ni, nj] or not free[ni, nj]:
                continue
            step = w * res * (1.0 + slack[ni, nj]) * (unknown_cost if unk[ni, nj] else 1.0)
            ng = g[ci, cj] + step
            if ng < g[ni, nj]:
                g[ni, nj] = ng
                came[(ni, nj)] = cur
                heapq.heappush(heap, (ng + h(ni, nj), (ni, nj)))

    if not closed[goal_ij]:
        return [], expanded
    path = [goal_ij]
    while path[-1] != start_ij:
        path.append(came[path[-1]])
    return path[::-1], expanded


def shortcut(grid: OccupancyGrid, path_xy: list[tuple[float, float]], *,
             agent_radius: float = AGENT_RADIUS_M,
             step: float | None = None) -> list[tuple[float, float]]:
    """Line-of-sight simplification of a grid path.

    A* on a grid produces staircases. Handing those to repair asks a smoother to
    undo DISCRETISATION rather than to avoid obstacles, and the two are hard to
    tell apart once mixed. Greedy furthest-reachable: from each kept point, take
    the last point still connectable by a clear straight segment.

    THIS IS THE STAGE THAT LOSES CLEARANCE, so its check has to be exact about
    which cells a chord crosses. `step` was a fixed 0.05 — the grid resolution —
    and a line sampled at its own cell size skips cells. Measured on the two-box
    scene: A*'s raw path holds 0.600 m, and one 2.554 m chord took it to 0.335 m
    against a 0.35 m radius; `clear()` sampled 52 points covering 46 of the 73
    cells crossed, and the one holding 0.335 was not among them. The default now
    walks the exact cell set (occupancy.segment_cell_points).
    """
    if len(path_xy) <= 2:
        return list(path_xy)

    def clear(a, b) -> bool:
        if step is None:
            pts = segment_cell_points(grid, a, b)
        else:
            d = math.hypot(b[0] - a[0], b[1] - a[1])
            k = max(2, int(d / float(step)) + 1)
            t = np.linspace(0.0, 1.0, k)
            pts = np.stack([a[0] + t * (b[0] - a[0]),
                            a[1] + t * (b[1] - a[1])], axis=1)
        return bool((grid.clearance(pts) >= agent_radius).all())

    out = [path_xy[0]]
    i = 0
    while i < len(path_xy) - 1:
        j = len(path_xy) - 1
        while j > i + 1 and not clear(path_xy[i], path_xy[j]):
            j -= 1
        out.append(path_xy[j])
        i = j
    return out


def resample(path_xy: list, step: float = STEP_M,
             max_wp: int = MAX_WP) -> tuple[list[tuple[float, float]], bool]:
    """Re-space a polyline onto the `step` quantum. Returns (points, truncated).

    The start point is NOT emitted — waypoints are cumulative offsets FROM the
    robot, so the first one is already `step` ahead.

    RETURNED POINTS LIE ON THE INPUT POLYLINE; THE CHORDS BETWEEN THEM DO NOT.
    This used to claim "this only adds vertices, it never moves one", which is
    wrong: interpolation is by arclength, so an input corner survives only if it
    happens to land on a multiple of `step`, and otherwise the two legs meeting
    at it are replaced by one chord that cuts inside. The emitted polyline is
    therefore NOT a superset of what `shortcut()` verified.

    Measured, it does not matter, and it is worth recording why rather than
    rediscovering it: consecutive points are at most `step` (0.25 m) of
    arclength apart, so every point on a chord is within 0.125 m of a verified
    one, and clearance is 1-Lipschitz — the floor is AGENT_RADIUS_M - 0.125 =
    0.225 m, still outside the ~0.21 m true half-width in footprint.py. Over
    2674 planner runs the worst clearance loss was 0.030 m and no emitted path
    entered an OCCUPIED cell. Every route from here to motion re-checks with
    `check_path`, which densifies at 0.05 m for exactly this reason.

    Two details that are easy to get wrong and both change behaviour:

      * the true endpoint is appended when the length is not a whole multiple
        of `step`, so the robot arrives AT the goal rather than up to 24 cm
        short of it. That last segment is shorter than `step`, which honours
        "at most 0.25 m apart" — the bound is a maximum, not a quantisation.
      * beyond `max_wp` the path is CUT, not compressed. Subsampling to fit
        would keep the endpoint and silently restore the coarse spacing this
        exists to remove, which is exactly the bug being fixed.
    """
    pts = np.asarray(path_xy, dtype=float)
    if pts.ndim != 2 or len(pts) < 2:
        return [], False
    # Drop repeated vertices: np.interp needs a strictly increasing xp, and a
    # zero-length segment is what a shortcut through a single cell leaves.
    seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    keep = np.concatenate([[True], seg > 1e-9])
    pts, seg = pts[keep], seg[seg > 1e-9]
    if len(pts) < 2:
        return [], False

    cum = np.concatenate([[0.0], np.cumsum(seg)])
    total = float(cum[-1])
    k = int(math.floor(total / step + 1e-9))
    d = [step * i for i in range(1, k + 1)]
    if total - (d[-1] if d else 0.0) > 1e-6:
        d.append(total)
    truncated = len(d) > max_wp
    d = d[:max_wp]
    if not d:
        return [], False
    xs = np.interp(d, cum, pts[:, 0])
    ys = np.interp(d, cum, pts[:, 1])
    return [(float(x), float(y)) for x, y in zip(xs, ys)], truncated


def _headings(xy: np.ndarray) -> np.ndarray:
    """Direction of travel INTO each point — the `along` yaw policy.

    Survives from the discarded primitive design (§6c): which way to face is
    about how waypoints are EXECUTED, not how they are chosen, so it belongs
    here just as much. repair_trajectory needs a theta column and leaves it
    untouched; the executor uses only the terminal one.
    """
    if len(xy) < 2:
        return np.zeros(len(xy))
    d = np.diff(xy, axis=0)
    th = np.arctan2(d[:, 1], d[:, 0])
    return np.concatenate([th[:1], th])


def _snap(grid: OccupancyGrid, ij: tuple[int, int], agent_radius: float,
          within_m: float) -> tuple[int, int] | None:
    """Nearest cell the robot fits in, within `within_m` of `ij`."""
    free = _traversable(grid, agent_radius)
    if free[ij]:
        return ij
    r = int(math.ceil(within_m / grid.res))
    n = grid.n
    best, best_d = None, np.inf
    for di in range(-r, r + 1):
        for dj in range(-r, r + 1):
            i, j = ij[0] + di, ij[1] + dj
            if not (0 <= i < n and 0 <= j < n) or not free[i, j]:
                continue
            d = math.hypot(di, dj)
            if d < best_d:
                best, best_d = (i, j), d
    return best


def plan_to_goal(grid: OccupancyGrid, goal_xy: tuple[float, float], *,
                 agent_radius: float = AGENT_RADIUS_M,
                 start_xy: tuple[float, float] = (0.0, 0.0),
                 max_wp: int = MAX_WP, step_m: float = STEP_M,
                 snap_within_m: float = 0.5,
                 smooth: bool = True) -> PlanResult:
    """Plan from `start_xy` to `goal_xy` in the grid's frame.

    `goal_xy` is LOCAL and relative — metres in the grid's own frame, +x
    forward, +y left — not a world pose. Semantics pinned in §6c:

      * beyond the horizon -> CLAMP to the boundary along its bearing and plan
        there; the caller re-plans next tick, because the receding-horizon loop
        belongs to the caller and not to a planner that cannot see further.
      * inside an obstacle -> SNAP to the nearest free cell within
        `snap_within_m`, else `goal_unreachable`. A goal the operator or a model
        placed a few centimetres inside a wall is a rounding error, not a
        request to refuse.

    Output is the trajectory contract: at most `max_wp` cumulative waypoints spaced
    `step_m` apart (see STEP_M/MAX_WP). A route longer than `max_wp * step_m`
    comes back cut at the horizon with `truncated` set — planned to the goal,
    committed only as far as it can see.
    """
    gx, gy = float(goal_xy[0]), float(goal_xy[1])
    status = "planned"

    # Clamp to just inside the window; the boundary itself is UNKNOWN by
    # construction in build_occupancy (grng > half), so aiming AT it never works.
    lim = grid.half - 2 * grid.res
    d = math.hypot(gx, gy)
    if d > lim:
        gx, gy = gx * lim / d, gy * lim / d
        status = "clamped"

    sij = grid._ij(np.array([[start_xy[0], start_xy[1]]]))
    gij = grid._ij(np.array([[gx, gy]]))
    start_ij = (int(sij[0][0]), int(sij[1][0]))
    goal_ij = (int(gij[0][0]), int(gij[1][0]))

    snapped = _snap(grid, goal_ij, agent_radius, snap_within_m)
    if snapped is None:
        return PlanResult([], "goal_unreachable", goal_xy=(gx, gy))
    if snapped != goal_ij:
        goal_ij, status = snapped, ("snapped" if status == "planned" else status)

    path_ij, expanded = astar_grid(grid, start_ij, goal_ij,
                                   agent_radius=agent_radius)
    if not path_ij:
        # ZERO EXPANSIONS MEANS THE SEARCH NEVER STARTED — the start cell was
        # refused even after the clearance relaxation, i.e. the robot is on an
        # OCCUPIED cell. Distinguishing that from a genuinely walled-off route
        # is the difference between advice that can work and advice that cannot.
        if expanded == 0:
            return PlanResult([], "start_blocked", nodes_expanded=0,
                              goal_xy=(gx, gy))
        return PlanResult([], "blocked", nodes_expanded=expanded,
                          goal_xy=(gx, gy))

    ax = (np.array([p[0] for p in path_ij]) + 0.5) * grid.res - grid.half
    ay = (np.array([p[1] for p in path_ij]) + 0.5) * grid.res - grid.half
    xy = shortcut(grid, list(zip(ax.tolist(), ay.tolist())),
                  agent_radius=agent_radius)

    # Measure arclength from where the ROBOT is, not from the centre of the
    # cell it occupies. Waypoints are cumulative offsets from the robot, and
    # the two differ by up to half a cell diagonal — 3.5 cm at res 0.05, which
    # is 14% of the 0.25 m quantum and lands entirely in the FIRST hop. The
    # prepended segment is inside the robot's own footprint, so it adds no
    # collision risk; it just stops that error being charged to step one.
    if math.hypot(xy[0][0] - start_xy[0], xy[0][1] - start_xy[1]) > 1e-9:
        xy = [(float(start_xy[0]), float(start_xy[1]))] + xy

    full = np.array(xy)
    full_len = (float(np.linalg.norm(np.diff(full, axis=0), axis=1).sum())
                if len(full) > 1 else 0.0)

    # Re-space onto the model's quantum. The shortcut above removed the
    # staircase; this puts back a REGULAR one, which is a different thing —
    # evenly spaced samples of a straight line, not discretisation artefacts.
    wp_xy, truncated = resample(xy, step=step_m, max_wp=max_wp)
    if not wp_xy:
        # Start and goal are within one cell of each other: no motion to plan.
        return PlanResult([], status, goal_xy=(gx, gy), nodes_expanded=expanded,
                          full_length_m=full_len)
    arr = np.vstack([full[:1], np.array(wp_xy)])

    # NO REPAIR HOP HERE, and `smooth` is retained only so callers do not have
    # to change. §6c proposed goal -> A* -> shortcut -> repair; measured across
    # five scenes (gap, slalom, U-trap, clutter, open) the repair NEVER applied:
    #
    #   slalom, U-trap   ok=False  "repaired into unknown space"
    #   clutter          ok=False  "still blocked after descent"
    #   gap, open        skipped, fewer than 3 waypoints
    #
    # A* and repair_trajectory DISAGREE ABOUT UNKNOWN, and irreconcilably for
    # this use: A* must treat it as traversable-at-cost or the search fails
    # before the robot leaves its own footprint, while repair treats it as
    # blocked — correct for its own job, which is rescuing a proposed path that
    # is already colliding. In a partly-explored map most generated paths cross
    # unknown space, so repair rejects them all.
    #
    # Nothing is lost. The A* path is collision-free by construction, prefers
    # clearance via the comfort term (measured 0.70 m through clutter where the
    # shortest line gives 0.35), and the shortcut already removes the staircase
    # repair would otherwise have been smoothing. Repair keeps its real job on
    # the refine_trajectory path, where the input can actually be blocked.
    rep_d = None
    smoothed = False

    wps = [(float(x), float(y)) for x, y in arr[1:]]
    length = (float(np.linalg.norm(np.diff(arr, axis=0), axis=1).sum())
              if len(arr) > 1 else 0.0)
    # MEASURE THE PATH, NOT ITS CORNERS. This was `grid.clearance(arr).min()` —
    # a bare lookup at the emitted vertices, spaced STEP_M (0.25 m) apart on a
    # 0.05 m grid, so four of every five cells the robot crosses were never
    # looked at. Reproduced over 4000 random pillar scenes: the reported figure
    # overstated the true minimum by up to 0.0707 m, which is res*sqrt(2), the
    # signature of vertex sampling on a cell-quantised field. footprint.py
    # budgets 3-5 cm a side at a doorway, so the error exceeded the whole
    # budget — and this number is what the deck and the agent read.
    #
    # UNKNOWN stays permissive, matching the asymmetry this module already
    # documents: A* prices unknown as traversable on purpose, so measuring what
    # it planned must not treat unknown as an obstacle. The caller's own
    # check_path, which does block on unknown, remains the gate.
    v = check_path(grid, [(float(x), float(y)) for x, y in arr[1:]],
                   agent_radius=agent_radius,
                   start=(float(arr[0][0]), float(arr[0][1])),
                   unknown_is_blocked=False)
    yaw = float(_headings(arr)[-1]) if len(arr) >= 2 else None
    return PlanResult(waypoints=wps, status=status, length_m=length,
                      min_clearance_m=float(v.min_clearance_m),
                      nodes_expanded=expanded, goal_xy=(gx, gy), goal_yaw=yaw,
                      smoothed=smoothed, repair=rep_d,
                      truncated=truncated, full_length_m=full_len)
