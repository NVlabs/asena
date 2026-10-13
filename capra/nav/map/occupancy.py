"""2D occupancy grid + distance field for the Mid-360 obstacle cloud.

The substrate the checker wants and the corridor test cannot give it. A KD-tree
corridor query answers "does any point fall within R of this segment" — a
boolean, evaluated per segment, with no notion of how close the miss was. This
gives three things instead:

  * O(1) lookup of distance-to-nearest-obstacle at any point (a Euclidean
    distance transform, computed once per cloud);
  * a CLEARANCE MARGIN rather than a verdict, which is what any repair step has
    to descend and what lets an operator see "cleared by 4 cm" vs "by 40 cm";
  * an explicit UNKNOWN state, which the point cloud simply cannot represent.

UNKNOWN IS THE POINT. Collapsing the coverage test for a 360 deg sensor made the
checker fail OPEN: an empty obstacle set reads identically as "clear lane" and
"sensor returned nothing". Here a cell is unknown when it is SHADOWED — beyond
the nearest return along its own bearing — or past max_range. That is real
occlusion, computed from the data, and it is why this can distinguish "I looked
and it is clear" from "I could not see".

The shadow map is a polar reduction rather than ray marching: bin every obstacle
point by bearing, keep the nearest range per bin, and a cell is free iff it is
nearer than its bin's first return. O(cells + points), no per-ray loop, and it
captures exactly the occlusion semantics wanted.

INFLATION IS NOT BAKED IN. The grid stores raw obstacles and their distance
field; a footprint check is `dist >= radius`. Dilating the grid by the robot
radius would throw away precisely the margin the repair step needs, and would
have to be redone whenever the radius changes.

Frame: reference FLU ground plane, +x fwd, +y left — same as
capra.nav.trajectory and capra.nav.lidar_obstacles.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from capra.nav.map.footprint import AGENT_RADIUS_M

__all__ = ["OccupancyGrid", "GridVerdict", "build_occupancy", "check_path",
           "segment_cell_points"]

FREE, OCCUPIED, UNKNOWN = 0, 1, 2

#: Fallback pitch for the uniform-sampling path, kept only for callers that ask
#: for one explicitly. The default is exact — see `segment_cell_points`.
SAMPLES_PER_CELL = 4


@dataclass(frozen=True)
class OccupancyGrid:
    """Occupancy + distance field over a square window centred on the robot."""

    state: np.ndarray          # uint8 (N,N) of FREE / OCCUPIED / UNKNOWN
    res: float                 # metres per cell
    half: float                # half-extent in metres; window is 2*half square
    #: Backing store for `dist`. Never read directly — see the property.
    _dist: np.ndarray | None = None

    @property
    def dist(self) -> np.ndarray:
        """float32 (N,N) metres to the nearest OCCUPIED cell, computed on first
        use.

        LAZY BECAUSE MOST GRIDS NEVER NEED IT. Measured on the Thor, the
        distance transform is the whole cost of building a grid — 16.9 ms of
        19.2 at 3.5 m, 55 ms at 6 m — and the live publish path, which builds
        one every tick, reads only `state`. It was computing a 43 ms distance
        field and throwing it away, which is most of why the 10 Hz loop was
        running at 5.8.

        A property rather than a `with_edt=False` flag on purpose: a grid
        carrying a placeholder distance field is a loaded gun, because
        check_path would cheerfully report everything clear. This way the only
        way to observe `dist` is to get the real one.
        """
        if self._dist is None:
            # The grid is frozen, which is worth keeping — callers pass it
            # around and a mutable map would be a fine way to desynchronise a
            # verdict from the field it was made on. Caching through
            # object.__setattr__ keeps the value semantics and pays the
            # transform once.
            object.__setattr__(self, "_dist",
                               _edt(self.state == OCCUPIED, self.res))
        return self._dist

    @property
    def n(self) -> int:
        return int(self.state.shape[0])

    def _ij(self, xy: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        xy = np.asarray(xy, dtype=np.float64).reshape(-1, 2)
        i = ((xy[:, 0] + self.half) / self.res).astype(np.int64)
        j = ((xy[:, 1] + self.half) / self.res).astype(np.int64)
        return np.clip(i, 0, self.n - 1), np.clip(j, 0, self.n - 1)

    def inside(self, xy: np.ndarray) -> np.ndarray:
        xy = np.asarray(xy, dtype=np.float64).reshape(-1, 2)
        return (np.abs(xy[:, 0]) < self.half) & (np.abs(xy[:, 1]) < self.half)

    def clearance(self, xy: np.ndarray) -> np.ndarray:
        """Metres to the nearest obstacle. Outside the window -> 0.0.

        Zero rather than infinity on purpose: leaving the mapped window is not
        evidence of free space, and a caller comparing `clearance >= radius`
        must not read "off the edge" as "safe".
        """
        i, j = self._ij(xy)
        out = self.dist[i, j].astype(np.float64)
        out[~self.inside(xy)] = 0.0
        return out

    def state_at(self, xy: np.ndarray) -> np.ndarray:
        i, j = self._ij(xy)
        out = self.state[i, j].copy()
        out[~self.inside(xy)] = UNKNOWN
        return out


@dataclass(frozen=True)
class GridVerdict:
    """Per-waypoint clearance plus the usual safe-prefix contract."""

    clearance_m: list[float]
    states: list[int]
    safe_prefix_len: int = 0
    first_block_index: int | None = None
    first_block_xy: tuple[float, float] | None = None
    min_clearance_m: float = 0.0
    blocked_by_unknown: bool = False

    @property
    def all_clear(self) -> bool:
        return self.first_block_index is None

    def to_dict(self) -> dict:
        return {"safe_prefix_len": self.safe_prefix_len,
                "all_clear": self.all_clear,
                "first_block_index": self.first_block_index,
                "first_block_xy": (list(self.first_block_xy)
                                   if self.first_block_xy else None),
                "min_clearance_m": round(self.min_clearance_m, 3),
                "blocked_by_unknown": self.blocked_by_unknown,
                "clearance_m": [round(c, 3) for c in self.clearance_m]}


def build_occupancy(obstacle_xy: np.ndarray, *, res: float = 0.05,
                    half: float = 3.5, bearing_bins: int = 720,
                    shadow_slack: float = 0.10) -> OccupancyGrid:
    """Obstacle points -> occupancy + EDT over a (2*half)^2 window.

    ``shadow_slack`` is the depth beyond a return still counted as OCCUPIED
    rather than UNKNOWN: a surface has thickness and returns have range noise, so
    the cells just behind a hit belong to the object, not to its shadow.
    """
    n = max(2, int(round(2 * half / res)))
    state = np.full((n, n), UNKNOWN, dtype=np.uint8)


    pts = (np.asarray(obstacle_xy, dtype=np.float64).reshape(-1, 2)
           if obstacle_xy is not None and len(obstacle_xy) else np.empty((0, 2)))

    # Cell centres, once.
    ax = (np.arange(n) + 0.5) * res - half
    gx, gy = np.meshgrid(ax, ax, indexing="ij")
    grng = np.hypot(gx, gy)
    gbear = np.arctan2(gy, gx)

    if len(pts):
        prng = np.hypot(pts[:, 0], pts[:, 1])
        pbear = np.arctan2(pts[:, 1], pts[:, 0])
        # Nearest return per bearing bin: the polar shadow map.
        bi = np.clip(((pbear + math.pi) / (2 * math.pi) * bearing_bins
                      ).astype(np.int64), 0, bearing_bins - 1)
        first = np.full(bearing_bins, np.inf)
        np.minimum.at(first, bi, prng)
    else:
        first = np.full(bearing_bins, np.inf)

    gbi = np.clip(((gbear + math.pi) / (2 * math.pi) * bearing_bins
                   ).astype(np.int64), 0, bearing_bins - 1)
    # KNOWN HAZARD, measured — see docs/G1_PLANNER.md §6a.
    #
    # An EMPTY bearing bin has horizon inf, so `grng < inf` declares every cell
    # on it clear to the window edge. That is sound while a bin holds ~13
    # returns (9700 points / 720 bins, the 10 Hz sweep) and an empty one really
    # means the beam came back with nothing. It is false when the bin is empty
    # only because nothing SAMPLED that bearing.
    #
    # Raising the sensor to 50 Hz gives 1976 points per sweep, 2.7 per bin, and
    # the map empties: mean 470 obstacles at 10 Hz became 46, min 0, because
    # the terrain map clears remembered obstacles it believes contradicted.
    # Subsampling a 360-degree scene 5x carves MORE free space than the dense
    # sweep (6757 cells vs 4906) — less evidence, more claimed knowledge.
    #
    # TWO FIXES TRIED AND REVERTED, both worse than the disease:
    #   * carve only where the bin has a return (isfinite): correct in
    #     principle, but a sparse synthetic scene then has no free space at
    #     all and every path reads blocked.
    #   * scale bin count to the point density: buys bin population by
    #     spending angular resolution (720 bins is 0.5 deg, 50 is 7.2), which
    #     smears obstacle shadows. Broke 8 tests.
    #
    # A real fix needs to separate "sampled, no return" from "not sampled",
    # which means knowing the beam pattern — information this function is not
    # given. Until then the sensor stays at 10 Hz, where it is verified good.
    horizon = first[gbi]
    state[grng < horizon - shadow_slack] = FREE
    state[grng > half] = UNKNOWN          # corners of the square window

    # Mark the cells the returns actually landed in. Done AFTER the free sweep
    # so a hit always wins over its own bin's free region.
    if len(pts):
        i = np.clip(((pts[:, 0] + half) / res).astype(np.int64), 0, n - 1)
        j = np.clip(((pts[:, 1] + half) / res).astype(np.int64), 0, n - 1)
        inside = (np.abs(pts[:, 0]) < half) & (np.abs(pts[:, 1]) < half)
        state[i[inside], j[inside]] = OCCUPIED

    # NB no _edt here: OccupancyGrid.dist computes it on first access. The
    # callers that need clearance pay for it; the ones that only draw do not.
    return OccupancyGrid(state=state, res=res, half=half)


def _edt(occ: np.ndarray, res: float) -> np.ndarray:
    """Exact Euclidean distance (metres) to the nearest True cell.

    Felzenszwalb & Huttenlocher's two-pass transform, in numpy, rather than
    scipy's. Not a preference: scipy need not be installed in the Thor's
    runtime venv, and a fallback here looped over every obstacle
    cell — with ~2000 obstacles that is not slow, it HANGS, which took the
    facade's REP socket down mid-reply and wedged it (`Assertion failed:
    !_more`). A safety path should not carry an optional dependency whose
    absence degrades into a hang.

    Exact, O(n) per scanline. Measured 2.8-6.0 ms on the 140x140 grid this uses
    (16.9 ms on the Thor, recorded in test_occupancy.py). NOT the "~1 ms" this
    claimed for a long time — the real figure was 5-38 ms before the pass-1 fix
    below, and a latency claim an order of magnitude low is how TRIP_TICKS came
    to promise 200 ms and deliver 344.
    """
    if not occ.any():
        # No obstacles anywhere: finite, not inf — callers do arithmetic on
        # this and inf poisons the comparisons downstream.
        return np.full(occ.shape, 1e3, dtype=np.float32)
    big = float(occ.size) ** 2
    d2 = _dt2_binary_axis0(occ, big)
    d2 = _dt2_axis(d2, axis=1)
    return (np.sqrt(d2) * res).astype(np.float32)


def _dt2_binary_axis0(occ: np.ndarray, big: float) -> np.ndarray:
    """Pass 1 of the transform, exploiting the fact that its input is BINARY.

    The general lower envelope is needed for pass 2, whose input is a real
    squared-distance field. Pass 1's input is not: it is `where(occ, 0, big)`,
    two values only. And `big` is `size**2` — 3.8e8 on the 140x140 grid, against
    a largest achievable squared index distance of 139**2 = 19321 — so a `big`
    parabola can never win. The envelope therefore collapses to "index distance
    to the nearest True in this column", which two accumulates compute with no
    Python loop at all.

    WHY IT MATTERS. `_dt2_axis`'s q-loop terminates only when the WORST row is
    done, so its cost tracks the largest gap between obstacles rather than the
    obstacle count. That peaks at INTERMEDIATE sparsity — a couple of hundred
    scattered cells — and falls away at both ends; an almost-empty grid is cheap
    again because every column is uniform. Which is worth stating precisely,
    because the tempting summary ("worst when emptiest") is wrong and the table
    below says so. A few hundred scattered cells is the realistic remembered-map
    case: `to_occupancy` replicates 0.1 m map cells into 0.05 m grid cells, so
    chair and table legs land as scattered 2x2 blobs. Measured on 140x140:

        occupied |  _edt before |  _edt after |  pass 1 before |  pass 1 after
               1 |      6.85 ms |     3.33 ms |        3.63 ms |      0.146 ms
              50 |     22.71 ms |     4.26 ms |       18.28 ms |      0.144 ms
             198 |     36.43 ms |     5.30 ms |       31.02 ms |      0.141 ms
             470 |     28.96 ms |     5.93 ms |       23.21 ms |      0.140 ms

    Bit-identical to the general form, verified with np.array_equal rather than
    a tolerance, so no safety margin moves. A column with no True at all keeps
    the `big` sentinel pass 2 expects (min over k of (i-k)**2 + big is big).
    """
    n = occ.shape[0]
    idx = np.arange(n, dtype=np.int64)[:, None]
    # Sentinels far enough outside [0, n) that a real index always wins the min.
    prev = np.where(occ, idx, -(n + 1))
    np.maximum.accumulate(prev, axis=0, out=prev)      # nearest True at or above
    nxt = np.where(occ, idx, 2 * n + 1)
    nxt = np.minimum.accumulate(nxt[::-1], axis=0)[::-1]   # ... at or below
    d = np.minimum(idx - prev, nxt - idx)
    out = (d * d).astype(np.float64)
    out[:, ~occ.any(axis=0)] = big
    return out


def _dt2_axis(f: np.ndarray, axis: int) -> np.ndarray:
    """Squared 1-D distance transform along one axis (lower envelope).

    Felzenszwalb's algorithm is sequential in q, but every SCANLINE is
    independent — so the q-loop runs once with numpy operating on all rows at
    a time. A per-element Python version measured 85 ms on the 140x140 grid
    (~250 ms on the Thor's cores), against a <=20 ms budget for the whole
    check; this is bit-identical and, now that it runs only as pass 2, ~5 ms —
    which makes it the dominant remaining cost of `_edt`.

    The `while` loops stay because different rows pop a different number of
    parabolas, but they iterate a handful of times, not n.
    """
    g = np.moveaxis(f, axis, -1)
    shape = g.shape
    rows = g.reshape(-1, shape[-1]).astype(np.float64)
    r, n = rows.shape
    ar = np.arange(r)

    v = np.zeros((r, n), dtype=np.int64)          # parabola roots
    z = np.empty((r, n + 1), dtype=np.float64)    # envelope boundaries
    z[:, 0], z[:, 1] = -np.inf, np.inf
    k = np.zeros(r, dtype=np.int64)

    for q in range(1, n):
        fq = rows[:, q] + q * q
        while True:
            vk = v[ar, k]
            s = (fq - (rows[ar, vk] + vk * vk)) / (2.0 * q - 2.0 * vk)
            pop = s <= z[ar, k]
            if not pop.any():
                break
            k[pop] -= 1
        k += 1
        v[ar, k] = q
        z[ar, k] = s
        z[ar, k + 1] = np.inf

    out = np.empty_like(rows)
    k[:] = 0
    for q in range(n):
        while True:
            adv = z[ar, k + 1] < q
            if not adv.any():
                break
            k[adv] += 1
        vk = v[ar, k]
        d = q - vk
        out[:, q] = d * d + rows[ar, vk]
    return np.moveaxis(out.reshape(shape), -1, axis)


#: Clearance regained per metre of travel when annealing from a tight start —
#: see ``here_clearance_m`` on check_path. 0.4 means a robot with 0.10 m of
#: clearance is back to the full margin within ~0.7 m of walking.
CLEARANCE_RAMP = 0.4

#: Below this, the sweep says the robot is inside an obstacle — no anneal.
HERE_CLEAR_FLOOR = 0.05


def check_path(grid: OccupancyGrid, poses, *, agent_radius: float = AGENT_RADIUS_M,
               step: float | None = None, unknown_is_blocked: bool = True,
               start=None, here_clearance_m: float | None = None) -> GridVerdict:
    """Sweep the footprint along the path and report clearance per waypoint.

    Segments are walked cell by cell so a waypoint pair straddling an obstacle
    cannot jump over it — the corridor test got this for free from point-to-
    segment distance; a grid lookup has to walk.

    ``step=None`` (the default) visits the EXACT set of cells each segment
    crosses; see `segment_cell_points`. It used to sample uniformly at a fixed
    0.05, which happens to equal the grid resolution, and a line sampled at its
    own cell size skips cells: a diagonal crosses up to sqrt(2) cells per
    cell-width of arclength. Measured over 400 random 8-waypoint chunks, that
    overstated the minimum clearance by up to 0.050 m — a whole cell — and
    flipped 0.8% of verdicts, every one from "clear" to "blocked". This is the
    gate a chunk passes before it becomes motion, so those were chunks holding a
    cell where the disk does not fit, cleared for execution.

    Pass a float to force uniform sampling; nothing in the tree does. Cost on
    the 20 Hz guard path is 0.219 -> 0.265 ms, half a percent of the period.

    ``unknown_is_blocked`` defaults True and should stay that way on this rig:
    the sensor is blind above ~7 deg and behind every surface, so treating
    unseen space as passable is the fail-open the grid exists to close.

    ``here_clearance_m`` ANNEALS the requirement from where the robot stands.
    A robot parked 0.15 m from a wall demonstrably HAS 0.15 m of clearance;
    requiring the full margin in the very first centimetres ahead of it does
    not demand safety, it demands teleportation — and it is how a
    wall-adjacent robot had every plan vetoed and every walking leg
    guard-killed. The required
    clearance at arc-distance s ahead becomes

        min(agent_radius, max(here, HERE_CLEAR_FLOOR) + CLEARANCE_RAMP * s)

    (s = straight-line distance from the start) which tolerates only what the
    robot ALREADY survives, tightens with every step away from it, and is back
    to the full margin within a metre. None (the default) keeps the flat
    requirement everywhere.
    """
    pts = [(float(p.x), float(p.y)) if hasattr(p, "x") else (float(p[0]), float(p[1]))
           for p in poses]
    if start is not None:
        s = ((float(start.x), float(start.y)) if hasattr(start, "x")
             else (float(start[0]), float(start[1])))
    else:
        s = (0.0, 0.0)

    clearances: list[float] = []
    states: list[int] = []
    safe_prefix, run_open = 0, True
    first_idx: int | None = None
    first_xy: tuple[float, float] | None = None
    by_unknown = False
    min_clear = float("inf")

    prev = s
    for k, wp in enumerate(pts):
        samples = (segment_cell_points(grid, prev, wp) if step is None
                   else _densify(prev, wp, float(step)))
        # The requirement THIS segment must meet, from the segment's START —
        # the lenient end, because the anneal exists to let the robot leave a
        # tight spot. EUCLIDEAN distance from the start, not arc length: the
        # A* mask can only price cells by straight-line distance, and the two
        # sides of the contract must use the same measure or the planner
        # produces curvy escape paths the checker then refuses — the exact
        # planner-vs-executor split this anneal exists to close.
        if here_clearance_m is not None:
            d0 = math.hypot(prev[0] - s[0], prev[1] - s[1])
            # ONE CELL OF NOISE TOLERANCE on `here`. Without it the anneal
            # was a hair-trigger: "never below the robot's own clearance"
            # judged EXACTLY, per tick, against a 5 cm grid built from a
            # moving sweep — so a 1-2 cm dip three centimetres ahead (grid
            # noise, or the robot's own arm swinging through the band)
            # tripped an immediate emergency stop on a leg the planner had
            # passed as CLEAR ("guard: imminent (0.03 m, 0.15 m clear)",
            # seen live). The robot demonstrably fits where it stands;
            # a requirement within one resolution cell of that is asking the
            # map for precision it does not have. The floor and the full
            # margin are untouched — this only softens the marginal band.
            req = min(agent_radius,
                      max(float(here_clearance_m) - grid.res,
                          HERE_CLEAR_FLOOR)
                      + CLEARANCE_RAMP * d0)
        else:
            req = agent_radius
        c = grid.clearance(samples)
        st = grid.state_at(samples)
        seg_clear = float(c.min()) if len(c) else 0.0
        min_clear = min(min_clear, seg_clear)
        clearances.append(seg_clear)
        states.append(int(st.max()))          # UNKNOWN(2) > OCCUPIED(1) > FREE

        hit = seg_clear < req
        unk = bool((st == UNKNOWN).any()) and unknown_is_blocked
        if (hit or unk) and first_idx is None:
            first_idx = k
            bad = np.argmax((c < req) | (st == UNKNOWN))
            first_xy = (round(float(samples[bad][0]), 3),
                        round(float(samples[bad][1]), 3))
            by_unknown = unk and not hit
        if run_open:
            if hit or unk:
                run_open = False
            else:
                safe_prefix += 1
        prev = wp

    return GridVerdict(clearance_m=clearances, states=states,
                       safe_prefix_len=safe_prefix, first_block_index=first_idx,
                       first_block_xy=first_xy,
                       min_clearance_m=(0.0 if min_clear == float("inf")
                                        else min_clear),
                       blocked_by_unknown=by_unknown)


def _densify(a: tuple[float, float], b: tuple[float, float],
             step: float) -> np.ndarray:
    d = math.hypot(b[0] - a[0], b[1] - a[1])
    n = max(2, int(d / max(step, 1e-3)) + 1)
    t = np.linspace(0.0, 1.0, n)
    return np.stack([a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1])], axis=1)


def segment_cell_points(grid: OccupancyGrid, a: tuple[float, float],
                        b: tuple[float, float]) -> np.ndarray:
    """One interior point per grid cell the segment a->b passes through.

    EXACT, WHERE SAMPLING CANNOT BE. Every clearance check here used to walk the
    segment at a fixed 0.05 m — which is `res` on this rig — and a line sampled
    at its own cell size skips cells, because a diagonal crosses up to sqrt(2)
    cells per cell-width of arclength. Measured: a 2.554 m shortcut chord
    sampled 52 points and visited 46 distinct cells while crossing 73, and one
    of the 27 it missed held the minimum — 0.335 m against a 0.35 m radius.

    Refining the pitch does not fix it, it only moves the failure: a segment can
    clip a cell corner over an arbitrarily short arc, so for any fixed step
    there is a geometry that steps over it. Swept over 60 planner scenes, res/4
    still left three emitted paths with a sub-radius cell.

    So enumerate the cells rather than sample the line. The segment enters a new
    cell exactly where it crosses a grid line, so collecting those crossing
    parameters and taking the MIDPOINT of each consecutive pair gives one point
    strictly inside every cell traversed and nothing else. Vectorised, and the
    output length is the true crossed-cell count rather than a guess at it.
    Verified against a 400k-sample brute force over 3000 random segments
    (including axis-aligned, exact-diagonal and zero-length): zero cells missed.
    """
    ax, ay, bx, by = float(a[0]), float(a[1]), float(b[0]), float(b[1])
    # Continuous cell coordinates: cell (i, j) spans [i, i+1) x [j, j+1).
    u0, v0 = (ax + grid.half) / grid.res, (ay + grid.half) / grid.res
    u1, v1 = (bx + grid.half) / grid.res, (by + grid.half) / grid.res

    ts = [np.array([0.0, 1.0])]
    for c0, c1 in ((u0, u1), (v0, v1)):
        if c1 == c0:
            continue
        lo, hi = (c0, c1) if c0 < c1 else (c1, c0)
        k = np.arange(math.ceil(lo), math.floor(hi) + 1, dtype=float)
        if k.size:
            ts.append((k - c0) / (c1 - c0))
    t = np.unique(np.concatenate(ts))
    if t.size < 2:                       # degenerate: a and b share a cell
        return np.array([[ax, ay]], dtype=float)
    mid = 0.5 * (t[:-1] + t[1:])
    return np.stack([ax + mid * (bx - ax), ay + mid * (by - ay)], axis=1)
