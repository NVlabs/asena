"""Global routing over the SLAM grid — the router behind goto and walk.

The local planner sees the terrain map's ~8 m; a remembered goal
("the red bag at (7, -4)", a room centroid) can be across the floor and out
of sight. This plans the CORRIDOR over the bridge's accumulated global grid:
A* on a downsampled, obstacle-inflated costmap where unknown space is
walkable at a premium (frontier goals must be reachable — that's how
exploration works) and free seen floor is cheap.

The corridor is advice, not a command: the facade slices it into local legs
that each go through the shadow-proposal pipeline (plan -> narrate -> the
person's GO on the leg card). Pure numpy + heapq; RAW map frame in and out.
"""

from __future__ import annotations

import heapq
import math

import numpy as np

#: planning resolution — the wire grid's 0.1 m downsampled 2x. An 80 m
#: canvas becomes 400x400: A* in pure Python stays well under a second.
PLAN_RES_M = 0.2
ROBOT_R_M = 0.35
UNKNOWN_COST = 4.0     #: per-metre multiplier for unseen cells
#: A goal INSIDE furniture (the cup on the desk) is routed to the nearest
#: reachable cell within this distance instead of failing: the robot goes
#: to the desk, not through it. Beyond this the goal is simply unreachable.
GOAL_SNAP_M = 1.5
#: The corridor prefers ROOM: a step through a cell whose clearance
#: is below ROBOT_R_M + COMFORT_M costs up to (1 + CLEAR_W) times its length.
#: Without it the search shaved every corner and door jamb at exactly the
#: robot's radius (a 0.72 m door threaded at 0.35 m clearance),
#: leaving the drive's ~16 cm cross-track error nowhere to go.
COMFORT_M = 0.35
CLEAR_W = 3.0
#: a leg must not END inside a gap tighter than this (ROBOT_R_M + margin)
LEG_END_CLEAR_M = ROBOT_R_M + 0.25


def plan_route(hits: np.ndarray, seen: np.ndarray, res: float, half: float,
               start_xy: tuple[float, float], goal_xy: tuple[float, float],
               height_dm: np.ndarray | None = None,
               base_dm: np.ndarray | None = None,
               walked_xy: list | None = None,
               ) -> dict:
    """RAW-frame corridor from start to goal.

    With ``height_dm``, the ROUTE mask is `walls.obstacle`: walls
    (>= 1.4 m) plus persistent in-band structure >= 0.5 m tall — the one
    traversability mask (walls alone route across floor that mask calls
    unreachable). The
    GOAL test stays walls-only: a remembered object usually sits ON
    furniture (a cup on a desk), and refusing it as 'inside an obstacle'
    would break goto for exactly the things the agent looks for; the
    disc carved around the goal lets A* reach it and the local planner stops
    at the furniture. Band noise at the band's 0.25 m edge (grazing floor)
    is below the 0.5 m bar, so a goal on open floor never reads as 'inside
    a mapped obstacle'. Without a height
    plane (tests, older wires) hits >= 2 is the mask for both.

    ``walked_xy`` is the robot's OWN track this SLAM session (raw metres) —
    proof of walkability that outranks the inflation: at PLAN_RES_M cells
    dilated by ROBOT_R_M, every ~0.9 m doorway closes, so a return could not
    route back through the very door the robot had walked out of, and A*
    gambled a 42.7 m hook through unseen space instead. Cells the centre has occupied stay passable (and
    count as seen); everything else is untouched — this widens nothing the
    robot has not personally proven.

    Returns {status, waypoints: [[x,y]...], length_m} — status one of
    "ok", "goal_blocked" (goal in a wall with no standable floor within
    GOAL_SNAP_M), "no_route", "off_grid". An "ok" route to a goal inside
    furniture OR a wall ends at the nearest reachable cell and carries
    ``snapped_m``, how far short of the goal that is; ``goal_in_wall`` marks
    the wall case (a person standing on the goal reads as a wall).
    """
    from scipy import ndimage

    from asena.nav.map.walls import SELF_CARVE_M, blocking, carve, obstacle

    ds = max(1, int(round(PLAN_RES_M / res)))
    n_full = hits.shape[0]
    # `base_dm` subtracts what merely HANGS: with no hit-count gate on the
    # wall mask, a ceiling truss made the open floor beneath it unroutable.
    if height_dm is not None:
        tall = blocking(height_dm, base_dm)          # the GOAL test: in a wall
        occ = obstacle(hits, height_dm, base_dm)     # the ROUTE mask
    else:
        tall = np.asarray(hits) >= 2
        occ = tall
    # INFLATE AT FULL RESOLUTION, EUCLIDEAN, BY THE SAME RADIUS THE FRONTIER
    # DETECTOR USES — then downsample so a plan cell is passable if ANY of
    # its cells is. The first cut inflated a 2x-strided sample by one plan
    # cell (0.2 m, an L1 diamond): 5-10x more floor than the detector called
    # reachable, and a 0.8 m doorway's fate depended on grid alignment. Now
    # both tools agree on what the robot can walk.
    edt_full = (ndimage.distance_transform_edt(~occ) * res if occ.any()
                else np.full(occ.shape, 99.0))                 # metres of clearance
    blocked_full = edt_full <= ROBOT_R_M
    si_ = int((start_xy[0] + half) / res)
    sj_ = int((start_xy[1] + half) / res)
    ii, jj = np.ogrid[:n_full, :n_full]
    dist_s = np.hypot((ii - si_) * res, (jj - sj_) * res)
    # the robot stands where it stands: undo the inflation around it and,
    # within SELF_CARVE_M, its own self-ring on pre-filter maps — walls never
    # (the first cut carved a square with no exemption and routed 'ok'
    # through a wall 0.5 m from the robot)
    blocked_full &= ~carve(dist_s, occ, tall, SELF_CARVE_M + ROBOT_R_M)
    # ... and the goal's spot, when the target object's bulk inflates over it
    # (a cup on a desk): free the disc except walls
    gi_, gj_ = int((goal_xy[0] + half) / res + 1e-6), int((goal_xy[1] + half) / res + 1e-6)
    dist_g = np.hypot((ii - gi_) * res, (jj - gj_) * res)
    blocked_full &= ~((dist_g <= 0.45) & ~tall)
    n = n_full // ds
    blk = blocked_full[:n * ds, :n * ds].reshape(n, ds, n, ds)
    blocked = blk.all(axis=(1, 3))                   # passable if ANY cell is
    h = occ[:n * ds, :n * ds].reshape(n, ds, n, ds).all(axis=(1, 3))
    s = seen[::ds, ::ds][:n, :n]
    pres = res * ds
    unknown = (s == 0) & ~blocked

    def to_ij(x: float, y: float):
        i = int((x + half) / pres)
        j = int((y + half) / pres)
        return (i, j) if 0 <= i < n and 0 <= j < n else None

    sij = to_ij(*start_xy)
    gij = to_ij(*goal_xy)
    if sij is None or gij is None:
        return {"status": "off_grid", "waypoints": [], "length_m": 0.0}
    # Proven ground: carve the robot's own track out of the inflated mask.
    # One-cell radius — enough for 8-connected A* to thread the line the
    # robot's CENTRE traversed; the local planner re-checks every leg against
    # live lidar at execute time, so a door that has closed since still
    # refuses there, where the truth is fresher.
    if walked_xy:
        r = 1
        for wx, wy in walked_xy:
            cij = to_ij(float(wx), float(wy))
            if cij is None:
                continue
            i0, j0 = cij
            blocked[max(0, i0 - r):i0 + r + 1,
                    max(0, j0 - r):j0 + r + 1] = False
            unknown[max(0, i0 - r):i0 + r + 1,
                    max(0, j0 - r):j0 + r + 1] = False
    # The goal test reads the FULL-resolution cell, not the strided sample:
    # h[::2,::2] keeps only even cells, so a frontier cell beside a wall was
    # refused as 'ON a wall' whenever its even-indexed neighbour was the
    # wall (3.4% of frontier goals on one recorded grid). +1e-6: int()
    # truncation put grid-aligned coordinates in the neighbouring cell.
    gi, gj = gi_, gj_
    # A goal INSIDE A WALL is not refused outright: the "wall" can be a
    # person standing where the robot had started — the very person it is
    # sent back to — and a refusal leaves the robot far away with nothing
    # to do. The search runs to the goal's
    # neighbourhood and snaps to the nearest standable cell like a goal in
    # furniture does; the result says `goal_in_wall` so the caller's arrival
    # message can name it. Only a wall goal with NO standable floor within
    # GOAL_SNAP_M stays "goal_blocked".
    goal_in_wall = bool(0 <= gi < tall.shape[0] and 0 <= gj < tall.shape[1]
                        and tall[gi, gj])
    if goal_in_wall and gij is not None:
        # the crumb carve above may have freed the goal's own plan cell (the
        # robot once stood exactly there — the start of the mission); the
        # route must still END BESIDE whoever stands there now, not on them
        blocked[gij] = True
    passable = ~blocked

    # A* (8-connected); unknown cells cost UNKNOWN_COST x distance, and tight
    # cells cost more the tighter they are: the plan cell's clearance
    # is the MIN over its full-res cells — conservative, like `blocked`
    clr_plan = edt_full[:n * ds, :n * ds].reshape(n, ds, n, ds).min(axis=(1, 3))
    slack = np.clip((ROBOT_R_M + COMFORT_M - clr_plan) / COMFORT_M, 0.0, 1.0)
    step_cost = np.where(unknown, UNKNOWN_COST, 1.0) * (1.0 + CLEAR_W * slack)
    gx, gy = gij
    dist = {sij: 0.0}
    prev: dict = {}
    pq: list = [(0.0, sij)]
    found = False
    nbrs = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]
    while pq:
        f, cur = heapq.heappop(pq)
        if cur == gij:
            found = True
            break
        d0 = dist[cur]
        ci, cj = cur
        for di, dj in nbrs:
            ni, nj = ci + di, cj + dj
            if not (0 <= ni < n and 0 <= nj < n) or not passable[ni, nj]:
                continue
            w = math.hypot(di, dj) * float(step_cost[ni, nj])
            nd = d0 + w
            nxt = (ni, nj)
            if nd < dist.get(nxt, float("inf")):
                dist[nxt] = nd
                prev[nxt] = cur
                heapq.heappush(pq, (nd + math.hypot(ni - gx, nj - gy), nxt))
    snapped_m = 0.0
    if not found:
        # A goal inside FURNITURE (not a wall) — the object the agent wants
        # sits on a desk — is not unreachable, it is "go to the desk": end
        # the route at the reachable cell nearest the goal. `dist` holds the
        # whole reachable set once the search has drained.
        in_furniture = (0 <= gi < occ.shape[0] and 0 <= gj < occ.shape[1]
                        and height_dm is not None and bool(occ[gi, gj]))
        if (in_furniture or goal_in_wall) and dist:
            # candidates: reached plan cells that hold some non-obstacle
            # floor — the furniture's EDGE, not a carved cell inside it (else
            # the snapped end sat inside the start's own carve and the
            # facade's arrival test could never fire)
            cells = [c for c in dist if not h[c]]
            if cells:
                arr = np.array(cells)
                d = np.hypot(arr[:, 0] - gx, arr[:, 1] - gy) * pres
                # nearest to the goal — but among edges within one plan cell
                # of the nearest (the near and far side of a desk differ by
                # where the goal sits in its cell), the SHORTER ROUTE: the
                # robot approaches the desk, it does not walk round it
                near = [q for q in range(len(cells)) if d[q] <= d.min() + pres]
                k = min(near, key=lambda q: dist[cells[q]])
                if d[k] <= GOAL_SNAP_M:
                    gij = cells[k]
                    snapped_m = float(d[k])
                    found = True
    if not found:
        if goal_in_wall:
            return {"status": "goal_blocked", "waypoints": [], "length_m": 0.0,
                    "goal_in_wall": True}
        return {"status": "no_route", "waypoints": [], "length_m": 0.0}

    path = [gij]
    while path[-1] != sij:
        path.append(prev[path[-1]])
    path.reverse()
    pts = [((i + 0.5) * pres - half, (j + 0.5) * pres - half) for i, j in path]
    # decimate to ~0.6 m spacing (keep endpoints) — the corridor guides leg
    # selection; the local planner re-plans the actual footsteps anyway
    keep = [pts[0]]
    for p in pts[1:-1]:
        if math.hypot(p[0] - keep[-1][0], p[1] - keep[-1][1]) >= 0.6:
            keep.append(p)
    keep.append(pts[-1])
    length = sum(math.hypot(b[0] - a[0], b[1] - a[1])
                 for a, b in zip(keep, keep[1:]))
    def _clr(x: float, y: float) -> float:
        i = min(max(int((x + half) / res + 1e-6), 0), edt_full.shape[0] - 1)
        j = min(max(int((y + half) / res + 1e-6), 0), edt_full.shape[1] - 1)
        return round(float(edt_full[i, j]), 2)

    clearance = [_clr(x, y) for x, y in keep]
    out = {"status": "ok",
           "waypoints": [[round(x, 2), round(y, 2)] for x, y in keep],
           "length_m": round(length, 2),
           # obstacle clearance at each waypoint: the campaign reads
           # doors off it and never ends a leg inside one
           "clearance_m": clearance,
           "min_clearance_m": (round(min(clearance), 2) if clearance else None)}
    if snapped_m:
        out["snapped_m"] = round(snapped_m, 2)
    if goal_in_wall:
        out["goal_in_wall"] = True
    return out


def densify_polyline(pts: list, step_m: float = 0.6) -> list:
    """The polyline with points at most `step_m` apart (endpoints kept) — an agent-authored corridor checked and sliced at the same ~0.6 m spacing plan_route's own corridors have."""
    out = []
    for a, b in zip(pts, pts[1:]):
        ax, ay, bx, by = float(a[0]), float(a[1]), float(b[0]), float(b[1])
        n = max(1, int(math.ceil(math.hypot(bx - ax, by - ay) / step_m - 1e-9)))
        for k in range(n):
            out.append([round(ax + (bx - ax) * k / n, 3), round(ay + (by - ay) * k / n, 3)])
    if pts:
        out.append([round(float(pts[-1][0]), 3), round(float(pts[-1][1]), 3)])
    return out


def corridor_clearance(hits: np.ndarray, seen: np.ndarray, res: float, half: float, pts: list,
                       height_dm: np.ndarray | None = None,
                       base_dm: np.ndarray | None = None) -> list:
    """Obstacle clearance (m) at each RAW-frame point of an agent-authored corridor — the
    same route mask and distance transform plan_route uses for its own waypoints, so 'door',
    'passage' and 'collision' mean the same thing whoever drew the line."""
    from scipy import ndimage  # noqa: PLC0415

    from asena.nav.map.walls import obstacle  # noqa: PLC0415

    if height_dm is not None:
        occ = obstacle(hits, height_dm, base_dm)
    else:
        occ = np.asarray(hits) >= 2
    edt = (ndimage.distance_transform_edt(~occ) * res if occ.any()
           else np.full(occ.shape, 99.0))
    out = []
    for x, y in pts:
        i = min(max(int((float(x) + half) / res + 1e-6), 0), edt.shape[0] - 1)
        j = min(max(int((float(y) + half) / res + 1e-6), 0), edt.shape[1] - 1)
        out.append(round(float(edt[i, j]), 2))
    return out


def leg_target_clear(waypoints: list, clearance: list | None, leg_m: float,
                     min_clear_m: float = LEG_END_CLEAR_M,
                     max_run_m: float = 0.0) -> tuple[float, float]:
    """`leg_target`, but never INSIDE a gap: if the point `leg_m`
    along the corridor has less than `min_clear_m` clearance, end the leg at
    the first roomy waypoint beyond the tight run (at most 2 m past the nominal
    end), else at the last roomy waypoint before it. Falls back to
    `leg_target` without a clearance list. A tight run longer than `max_run_m`
    (0 = no limit) is a narrow passage, not a doorway: a leg may end inside it
    (pulling the target back to the mouth of a 5 m aisle would end
    every leg there and stall the walk)."""
    tx, ty = leg_target(waypoints, leg_m)
    if not clearance or len(clearance) != len(waypoints):
        return tx, ty
    s_acc = [0.0]
    for a, b in zip(waypoints, waypoints[1:]):
        s_acc.append(s_acc[-1] + math.hypot(b[0] - a[0], b[1] - a[1]))
    if s_acc[-1] <= leg_m + 1e-6:
        # THE GOAL IS THE GOAL. When the leg reaches the corridor's end, the target is where the
        # agent asked to stop, tight or not — pulling it back to "the last roomy waypoint" made
        # every final approach beside a wall a chain of 0.1 m stubs that ended "0.65 m short
        # after two legs of <0.15 m". A tight goal is the person's call on the card, not the
        # planner's.
        return tx, ty
    # the waypoint nearest the nominal target along the corridor
    k = min(range(len(waypoints)), key=lambda i: abs(s_acc[i] - min(leg_m, s_acc[-1])))
    if clearance[k] is None or clearance[k] >= min_clear_m:
        return tx, ty
    # beyond the gap: skip the tight run itself, then the first roomy waypoint
    # within 1.5 m of where the run ends
    end = k
    while end + 1 < len(waypoints) and (clearance[end + 1] is None
                                         or clearance[end + 1] < min_clear_m):
        end += 1
    start = k
    while start - 1 >= 0 and (clearance[start - 1] is None
                              or clearance[start - 1] < min_clear_m):
        start -= 1
    if max_run_m > 0 and s_acc[end] - s_acc[start] > max_run_m:
        return tx, ty                                       # a passage: end the leg in it
    s_target = min(leg_m, s_acc[-1])
    for i in range(end + 1, len(waypoints)):
        if s_acc[i] - s_target > 2.0:                       # at most 2 m past the nominal end
            break
        if clearance[i] is not None and clearance[i] >= min_clear_m:
            return float(waypoints[i][0]), float(waypoints[i][1])
    for i in range(k - 1, -1, -1):                          # before the gap
        if clearance[i] is not None and clearance[i] >= min_clear_m:
            return float(waypoints[i][0]), float(waypoints[i][1])
    return tx, ty


def leg_target(waypoints: list, leg_m: float = 4.0) -> tuple[float, float]:
    """The point ~leg_m along the corridor — the next shadow-proposal goal."""
    if not waypoints:
        raise ValueError("empty corridor")
    acc = 0.0
    for a, b in zip(waypoints, waypoints[1:]):
        d = math.hypot(b[0] - a[0], b[1] - a[1])
        if acc + d >= leg_m:
            t = (leg_m - acc) / d
            return (a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1]))
        acc += d
    return (waypoints[-1][0], waypoints[-1][1])
