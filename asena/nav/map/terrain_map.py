"""Rolling 2.5D terrain map with occlusion memory — Phase 1 of the G1 planner.

See docs/G1_PLANNER.md §3. This is the piece the planner is actually blocked on,
and on this robot it is not optional:

The Mid-360 is mounted inverted with body-frame coverage **−52° … +13°**
(measured; docs/G1_PERCEPTION_RUNBOOK.md §4). An obstacle `Δh` ABOVE the sensor
is therefore invisible inside `Δh / tan 13° ≈ 4.3·Δh` — a shelf edge 0.5 m above
the lidar vanishes within ~2 m and stays invisible for the whole approach. On a
1.3 m humanoid that is torso and head height. Without memory the planner walks
into things it saw clearly three seconds ago.

Three design choices worth stating, because each has a tempting wrong version:

**World-anchored cells, sliding window.** The grid is indexed by *world* cell,
not by offset-from-robot, and stored in a ring buffer so motion re-indexes
rather than reallocates. A remembered obstacle must stay where the world put it;
a robot-relative array smears it by exactly the motion you failed to subtract.

**Traversability is `max_z − ground_z`, per cell.** Not raw z. Raw-z thresholding
cannot distinguish a floor from a low obstacle — it is what produced "302 ground
returns in a corridor" earlier in this project. Per-cell differencing also makes
the map independent of the mount height, so a stale calibration degrades the
*height colouring*, never the obstacle test.

**Cells are forgotten only when contradicted, never merely when stale.** A cell
outside the sensor's line of sight is retained indefinitely; a cell the sensor
can currently see through, and does not see anything in, decays. Ageing cells
out on a timer instead would delete exactly the occluded memory the map exists
to keep.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from asena.nav.geometry import frames
from asena.nav.map.occupancy import FREE, OCCUPIED, UNKNOWN, OccupancyGrid

__all__ = ["LocalTerrainMap", "TerrainStats", "visible_mask",
           "band_overlaps_cone", "visible_height_band", "in_vertical_fov"]


@dataclass(frozen=True)
class TerrainStats:
    """What one update did — for the deck, and for spotting a dead sensor."""

    n_points: int
    n_self: int
    n_in_window: int
    cells_hit: int
    cells_known: int
    cells_blocked: int
    cells_decayed: int
    scrolled_cells: tuple[int, int]

    @property
    def known_frac(self) -> float:
        return self.cells_known / max(self.n_cells, 1)

    n_cells: int = 0


def visible_height_band(rho_cells: np.ndarray, res_m: float, sensor_h_m: float,
                        fov_min_deg: float, fov_max_deg: float):
    """(lo, hi) heights the sensor cone reaches at each horizontal range."""
    rho = np.asarray(rho_cells, dtype=np.float64) * res_m
    return (sensor_h_m + rho * math.tan(math.radians(fov_min_deg)),
            sensor_h_m + rho * math.tan(math.radians(fov_max_deg)))


def band_overlaps_cone(rho_cells: np.ndarray, z_lo, z_hi, res_m: float,
                       sensor_h_m: float, fov_min_deg: float,
                       fov_max_deg: float) -> np.ndarray:
    """Can the cone see ANY PART of an obstacle occupying [z_lo, z_hi]?

    Testing only the obstacle's TOP — which this did — asks the wrong question.
    A person standing 0.5 m away has their head above the +12.9 deg edge, so a
    top-only test concludes the cell is unobservable and the map NEVER decays
    it: they walk away and leave a permanent ghost. Measured on the robot as a
    dark patch that outlived the person by minutes.

    The sensor does not need to see the top. At 0.5 m the cone spans heights
    0.59-1.35 m, straight through a torso. What matters is whether the cone and
    the obstacle's height band intersect at all — if they do, an empty sweep is
    genuine evidence the obstacle has gone.

    The blind spot is preserved exactly: a 0.5 m box at 0.4 m occupies
    [0, 0.5] while the cone reaches [0.72, 1.33], so they do NOT overlap and
    the cell is correctly retained.
    """
    if fov_min_deg >= fov_max_deg:
        # A calibrated cone is the common intersection over all bearings.
        # Large tilt can leave no intersection: a tall obstacle spanning both
        # inverted bounds must not accidentally count as visible.
        return np.zeros(np.broadcast_shapes(np.shape(rho_cells), np.shape(z_lo), np.shape(z_hi)),
                        dtype=bool)
    lo, hi = visible_height_band(rho_cells, res_m, sensor_h_m,
                                 fov_min_deg, fov_max_deg)
    return (np.asarray(z_hi) >= lo) & (np.asarray(z_lo) <= hi)


def in_vertical_fov(rho_cells: np.ndarray, dz_m: np.ndarray, res_m: float,
                   fov_min_deg: float, fov_max_deg: float) -> np.ndarray:
    """Can the sensor's cone reach a cell at this horizontal range and height?

    Line of sight in the horizontal plane is only half the question. This lidar
    covers -52.4 deg .. +12.9 deg in body terms (measured, see
    docs/G1_PERCEPTION_RUNBOOK.md), so an obstacle at height `dz` above the
    sensor leaves the cone once it is nearer than `dz / tan(fov_max)`, and one
    below leaves it beyond `|dz| / tan(|fov_min|)`.

    That is not an edge case here, it is the normal case: a 0.5 m box with the
    sensor at 1.24 m is below the cone's lower edge inside ~0.6 m and above
    nothing — it simply stops being observable as the robot closes on it. A
    2-D-only visibility test calls such a cell "in clear view", finds nothing
    there, and forgets an obstacle the robot is about to walk into.
    """
    rho_m = np.asarray(rho_cells, dtype=np.float64) * res_m
    with np.errstate(divide="ignore", invalid="ignore"):
        elev = np.degrees(np.arctan2(np.asarray(dz_m, dtype=np.float64),
                                     np.maximum(rho_m, 1e-9)))
    return (elev >= fov_min_deg) & (elev <= fov_max_deg)


def visible_mask(
    blocked: np.ndarray,
    di: np.ndarray,
    dj: np.ndarray,
    *,
    n_bearings: int = 720,
    tol_cells: float = 0.75,
) -> np.ndarray:
    """Cells with line of sight from `robot_ij`, given a blocked-cell mask.

    A polar sweep rather than per-cell ray marching: bin every cell by bearing,
    and within each bin the nearest blocked cell shadows everything beyond it.
    That is O(cells) with numpy scatter-min instead of O(cells x ray length),
    which matters because this runs every update.

    `di`/`dj` are per-cell offsets from the robot in CELLS, and must be computed
    in world-cell space — not from array indices. The array is a ring buffer, so
    index 0 and index n-1 are spatially adjacent; measuring range in index space
    puts a phantom wall across the wrap seam and shadows half the map.

    `tol_cells` lets the blocking cell itself, and its immediate neighbours,
    stay visible — without it a wall shadows its own surface and the map can
    never re-confirm the obstacle it is looking straight at.
    """
    rng = np.hypot(di, dj)
    bearing = np.arctan2(dj, di)
    b = np.clip(((bearing + np.pi) / (2 * np.pi) * n_bearings).astype(np.int64),
                0, n_bearings - 1)

    # Nearest blocked range per bearing bin; +inf where the bin is clear.
    shadow = np.full(n_bearings, np.inf)
    if blocked.any():
        np.minimum.at(shadow, b[blocked], rng[blocked])
    return rng <= shadow[b] + tol_cells


class LocalTerrainMap:
    """Robot-centred rolling 2.5D grid with occlusion-aware memory.

    Input clouds are BODY frame, gravity-levelled (see geometry.floor_alignment), with z
    measured from the sensor — the map differences per cell, so no absolute
    height reference is needed. Poses are (x, y, yaw) in a consistent world or
    odometry frame; only *relative* motion matters, so drift shows up as smear
    rather than as a wrong answer.
    """

    def __init__(
        self,
        *,
        half_extent_m: float = 5.0,
        res_m: float = 0.1,
        step_height_m: float = 0.06,
        max_obstacle_m: float = 2.0,
        min_hits: int = 2,
        decay_after_s: float = 1.5,
        sensor_range_m: float = 10.0,
        ground_radius_cells: int = 2,
        self_radius_m: float = 0.5,
        assume_ground_z: float | None = None,
        sensor_height_m: float = 0.0,
        fov_min_deg: float = -52.4,
        fov_max_deg: float = 12.9,
        min_obstacle_m: float = 0.0,
        stood_radius_m: float | None = None,
        sensor_up_world: np.ndarray | None = None,
    ) -> None:
        if half_extent_m <= 0 or res_m <= 0:
            raise ValueError("half_extent_m and res_m must be positive")
        self.res = float(res_m)
        self.half = float(half_extent_m)
        self.n = int(round(2 * half_extent_m / res_m))
        if self.n < 4:
            raise ValueError(f"grid too small: {self.n} cells across")
        self.step_height = float(step_height_m)
        self.max_obstacle = float(max_obstacle_m)
        self.min_hits = int(min_hits)
        self.decay_after_s = float(decay_after_s)
        self.sensor_range = float(sensor_range_m)
        self.ground_radius = int(ground_radius_cells)
        self.self_radius = float(self_radius_m)
        # Set when the caller's z is ALREADY height above the floor — which is
        # what asena.nav.lidar_obstacles.obstacle_cloud produces, having levelled
        # and floor-referenced the sweep with the measured extrinsic. Reusing
        # that path beats re-levelling here: it is the same code the safety
        # checker runs, so the map and the checker cannot disagree about which
        # way is down. The cost is that per-cell ground estimation is bypassed,
        # so a ramp reads as an obstacle — acceptable while the floor is flat,
        # and the reason this is opt-in rather than the default.
        self.assume_ground_z = (None if assume_ground_z is None
                                else float(assume_ground_z))
        # Height of the SENSOR above whatever datum the input z uses — which
        # differs by mode, and getting it wrong silently pushes every cell
        # outside the vertical cone:
        #   assume_ground_z set  -> z is floor-referenced, pass the measured
        #                           mount height (1.2412 m on this robot)
        #   assume_ground_z None -> z is sensor-referenced, so this is 0.0
        # Hence the default of 0.0 rather than the measured value: the raw mode
        # is the one where a caller is least likely to think about it.
        self.sensor_height = float(sensor_height_m)
        self.fov_min_deg = float(fov_min_deg)
        self.fov_max_deg = float(fov_max_deg)
        # Optional raw-FLU sensor +z axis in the MAP frame. Calibrated callers
        # update it with pose yaw/body attitude before each sweep. It enables
        # the actual directional Mid360 cone rather than an all-bearing
        # intersection that discards useful returns ahead of a tilted neck.
        self.sensor_up_world = (None if sensor_up_world is None
                                else np.asarray(sensor_up_world, dtype=np.float64).copy())
        # The shortest obstacle this map can ever be ASKED about. The facade
        # band-filters its cloud at band_lo (0.30 m), so anything shorter was
        # never in this map's ontology — which matters for observability: the
        # worst-case band obstacle hugs this floor, and the cone can see it
        # from (sensor_height - min_obstacle) / tan(|fov_min|) outward. With
        # the default 0.0 the observability test stays maximally conservative.
        self.min_obstacle = float(min_obstacle_m)
        # Calibration can narrow the observable cone and expand its blind
        # disk. That does not make the robot's physical footprint larger.
        # Callers with a measured footprint set this independently; None
        # retains the legacy blind-radius policy for uncalibrated maps.
        self.stood_radius_m = None if stood_radius_m is None else float(stood_radius_m)
        if self.stood_radius_m is not None and (
            not math.isfinite(self.stood_radius_m) or self.stood_radius_m < 0.0
        ):
            raise ValueError("stood_radius_m must be finite and nonnegative")

        z = (self.n, self.n)
        self.ground_z = np.full(z, np.nan, np.float32)
        self.max_z = np.full(z, np.nan, np.float32)
        self.hits = np.zeros(z, np.uint16)
        self.last_seen = np.full(z, -np.inf, np.float64)
        # Returns at OBSTACLE height, tracked separately from returns in
        # general. Counting every return conflates "I have looked at this cell
        # a lot" with "there is something here": a single stray return in a
        # cell with 6 floor returns passes any min_hits test built on `hits`.
        self.high_hits = np.zeros(z, np.uint16)
        self.last_high = np.full(z, -np.inf, np.float64)
        # UNDERSIDE of the obstacle: the LOWEST return above step height. The
        # column top (max_z) cannot tell a ceiling from a wall — both are just
        # "something high" — so culling overheads by the top classified any
        # obstacle TALLER than max_obstacle as not-an-obstacle. See blocked_mask.
        self.low_z = np.full(z, np.inf, np.float32)
        # Cells the ROBOT'S OWN FOOTPRINT has audited. Inside the sensor's
        # geometric blind disk nothing can ever be looked at, standing or
        # walking — there the robot is the only sensor there is, and standing
        # on a spot is direct traversability evidence. Stamped every update;
        # obstacle returns always win (see state_grid).
        self.stood = np.zeros(z, bool)
        # World cell coords of array index (0, 0). The ring buffer's phase.
        self._origin = np.zeros(2, np.int64)
        self._placed = False

    # -- ring buffer -------------------------------------------------------- #
        #: Rendered grids for this sensor frame, cleared by update().
        self._occ_cache: dict = {}

    def clear(self, keep_near: tuple | None = None) -> None:
        """Forget everything. For ANCHOR-FRAME changes: cells are
        indexed by world position, and a remembered obstacle from one frame
        is a ghost in another — worse than an empty map, because it looks
        like memory.

        keep_near=(pose_xy, radius_m): the cells within radius_m of pose_xy
        KEEP their memory. For a CALIBRATION change, where the frame
        is the same and only the sensor's tilt moved: the sensor cannot look
        into the blind disk at the robot's feet, so a cleared disk is marked
        FREE by the robot standing in it (`stood`) with the obstacle it saw on
        the way in forgotten. A placed obstacle a few
        degrees of old tilt put a few centimetres off is kept rather than lost."""
        if keep_near is not None and self._placed:
            di, dj = self._offsets(np.asarray(keep_near[0], dtype=np.float64))
            drop = np.hypot(di, dj) * self.res > float(keep_near[1])
            self.ground_z[drop] = np.nan
            self.max_z[drop] = np.nan
            self.hits[drop] = 0
            self.last_seen[drop] = -np.inf
            self.high_hits[drop] = 0
            self.last_high[drop] = -np.inf
            self.low_z[drop] = np.inf
            self.stood[:] = False
            self._occ_cache.clear()
            return
        self.ground_z[:] = np.nan
        self.max_z[:] = np.nan
        self.hits[:] = 0
        self.last_seen[:] = -np.inf
        self.high_hits[:] = 0
        self.last_high[:] = -np.inf
        self.low_z[:] = np.inf
        self.stood[:] = False
        self._origin[:] = 0
        self._placed = False
        self._occ_cache.clear()

    def _wrap(self, cell: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """World cell -> array index: `cell mod n`, and NOT `(cell - origin) mod n`.

        Subtracting the origin would make every index shift when the window
        slides, which is precisely the whole-array copy the ring buffer exists
        to avoid. Because the window is exactly n cells wide, `cell mod n` is
        unique within it, so the phase can move while the data stays put.
        """
        idx = np.mod(cell, self.n)
        return idx[..., 0], idx[..., 1]

    def _unwrap(self, idx: np.ndarray) -> np.ndarray:
        """Array index -> the one world cell inside the current window."""
        return self._origin + np.mod(idx - self._origin, self.n)

    def _reset_cells(self, i_slice, j_slice) -> None:
        self.ground_z[i_slice, j_slice] = np.nan
        self.max_z[i_slice, j_slice] = np.nan
        self.hits[i_slice, j_slice] = 0
        self.last_seen[i_slice, j_slice] = -np.inf
        self.high_hits[i_slice, j_slice] = 0
        self.last_high[i_slice, j_slice] = -np.inf
        self.low_z[i_slice, j_slice] = np.inf
        self.stood[i_slice, j_slice] = False

    def _scroll_to(self, pose_xy: np.ndarray) -> tuple[int, int]:
        """Slide the window so the robot is centred; clear only what entered.

        The whole point of the ring buffer: a 1-cell step touches 2n cells, not
        n^2. Cells that leave the window are cleared as they are re-entered from
        the far side, so stale data can never masquerade as fresh.
        """
        # round, not floor: 0.3 / 0.1 is 2.9999999999999996, and a window that
        # scrolls a cell late puts the robot off-centre for no reason.
        want = np.round(pose_xy / self.res).astype(np.int64) - self.n // 2
        if not self._placed:
            self._origin = want
            self._placed = True
            return (0, 0)

        d = want - self._origin
        if not d.any():
            return (0, 0)
        if np.abs(d).max() >= self.n:  # teleport: nothing survives
            self._reset_cells(slice(None), slice(None))
            self._origin = want
            return (int(d[0]), int(d[1]))

        for axis in (0, 1):
            step = int(d[axis])
            if step == 0:
                continue
            # Rows/cols about to be reused sit at the OLD indices of the cells
            # scrolling out — which, modulo n, are where the new ones land.
            base = int(self._origin[axis])
            # World cells leaving the window; their indices are reused by the
            # cells entering on the far side, so they must be cleared now.
            if step > 0:
                out = np.mod(np.arange(base, base + step), self.n)
            else:
                out = np.mod(np.arange(base + self.n + step, base + self.n), self.n)
            sl = (out, slice(None)) if axis == 0 else (slice(None), out)
            self._reset_cells(*sl)
            self._origin[axis] = base + step
        return (int(d[0]), int(d[1]))

    # -- update ------------------------------------------------------------- #
    def update(self, cloud, pose: tuple[float, float, float], t: float) -> TerrainStats:
        """Fold one levelled BODY-frame sweep in at world pose (x, y, yaw)."""
        # Any rendered grid is now stale. Dropping the whole cache is right
        # rather than clever: the sweep can change any cell, and a grid that
        # disagrees with the map it came from is the exact failure this cache
        # exists near.
        self._occ_cache.clear()
        pts = cloud.require(frames.BODY) if hasattr(cloud, "require") else np.asarray(cloud)
        pts = np.asarray(pts, dtype=np.float64)
        if pts.ndim != 2 or pts.shape[1] < 3:
            raise ValueError(f"expected (N,3+) points, got {pts.shape}")

        x, y, yaw = float(pose[0]), float(pose[1]), float(pose[2])
        pose_xy = np.array([x, y])
        scrolled = self._scroll_to(pose_xy)

        # Cull the robot's own body BEFORE anything else. Measured on this G1:
        # a dense cluster at 0.05-0.20 m (the sensor mount) plus returns out to
        # ~0.65 m from the torso and arms. Left in, they mark the robot's own
        # cell as an obstacle, clearance at the robot reads 0.00 m, and every
        # plan is blocked from the first tick — a total stop, not a near miss.
        #
        # 0.5 m is the inherited default and is KNOWN LOW: it does not cover the
        # 0.6-0.65 m arm returns. Raise it to ~0.70 m once a clear-space capture
        # confirms where the body ends (docs/G1_PERCEPTION_RUNBOOK.md §5), and
        # raise it BEFORE agent_radius grows.
        if self.self_radius > 0:
            rho = np.hypot(pts[:, 0], pts[:, 1])
            pts = pts[rho > self.self_radius]
        n_self = 0 if self.self_radius <= 0 else int(np.count_nonzero(
            np.hypot(np.asarray(cloud.a if hasattr(cloud, "a") else cloud)[:, 0],
                     np.asarray(cloud.a if hasattr(cloud, "a") else cloud)[:, 1])
            <= self.self_radius))

        c, s = np.cos(yaw), np.sin(yaw)
        wx = c * pts[:, 0] - s * pts[:, 1] + x
        wy = s * pts[:, 0] + c * pts[:, 1] + y
        wz = pts[:, 2]

        cell = np.floor(np.stack([wx, wy], axis=-1) / self.res).astype(np.int64)
        rel = cell - self._origin
        inside = (rel >= 0).all(axis=1) & (rel < self.n).all(axis=1)
        n_in = int(inside.sum())
        if n_in:
            ci, cj = self._wrap(cell[inside])
            z = wz[inside].astype(np.float32)
            # minimum for ground, maximum for the tallest thing standing on it.
            # A mean would let one high return and one floor return average into
            # a knee-height obstacle that is neither.
            np.fmin.at(self.ground_z, (ci, cj), z)
            np.fmax.at(self.max_z, (ci, cj), z)
            np.add.at(self.hits, (ci, cj), 1)
            self.last_seen[ci, cj] = t
            # Floor level for THIS sweep, from the sweep itself rather than
            # from a stored calibration — so a slope, a ramp, or a drifting
            # mount degrades the estimate smoothly instead of stepping.
            floor_z = (self.assume_ground_z if self.assume_ground_z is not None
                       else (float(np.percentile(z, 5)) if z.size else 0.0))
            high = z > floor_z + self.step_height
            if high.any():
                np.add.at(self.high_hits, (ci[high], cj[high]), 1)
                self.last_high[ci[high], cj[high]] = t
                # Lowest obstacle return, for the ceiling-vs-wall test.
                np.fmin.at(self.low_z, (ci[high], cj[high]), z[high])

        # "I looked here" is not the same as "something was here". Without
        # this, a cell is only ever marked observed by a return LANDING in it,
        # so an input that carries obstacles but no floor (which is exactly
        # what lidar_obstacles.obstacle_cloud produces) gives the map no
        # free-space evidence at all: nothing can contradict a cell, decay can
        # never fire, and the map becomes a pure accumulator. Measured on the
        # real bag before this existed: a STATIC scene grew from 429 to 1103
        # blocked cells over 12 s and never shed one.
        #
        # Ray-casting supplies the missing half. Every cell with line of sight,
        # in range, has been looked at this tick whether or not it returned.
        di, dj = self._offsets(pose_xy)
        looked = self._observable(di, dj)
        self.last_seen[looked] = t

        # THE BLIND DISK IS THE ROBOT'S TO AUDIT. An inverted Mid-360's lower
        # cone edge reaches the top of the shortest representable obstacle
        # (min_obstacle) only beyond rho_blind, so cells inside that radius can
        # NEVER earn `looked` — not by waiting, not by turning. Treating them
        # as unknown made every path check fail at the robot's own feet the
        # moment the grid stopped inventing free space (see to_occupancy).
        # The robot standing there is the evidence. Capped: a sensor that
        # cannot see the ground at all must not claim the whole window.
        drop = math.tan(math.radians(-self.fov_min_deg)) if self.fov_min_deg < 0 else 0.0
        rho_blind = ((self.sensor_height - self.min_obstacle) / drop
                     if drop > 1e-6 else 0.0)
        rho_blind = min(max(rho_blind, 0.0), 1.5)
        stood_radius = rho_blind if self.stood_radius_m is None else self.stood_radius_m
        if stood_radius > 0.0:
            self.stood[np.hypot(di, dj) * self.res <= stood_radius] = True

        decayed = self._decay(pose_xy, t, di=di, dj=dj)
        blocked = self.blocked_mask()
        return TerrainStats(
            n_points=int(pts.shape[0]) + n_self, n_self=n_self,
            n_in_window=n_in,
            cells_hit=int(np.unique(np.ravel_multi_index(
                self._wrap(cell[inside]), (self.n, self.n))).size) if n_in else 0,
            cells_known=int(np.isfinite(self.max_z).sum()),
            cells_blocked=int(blocked.sum()), cells_decayed=decayed,
            scrolled_cells=scrolled, n_cells=self.n * self.n,
        )

    def _decay(self, pose_xy: np.ndarray, t: float, *,
               di: np.ndarray | None = None, dj: np.ndarray | None = None) -> int:
        """Forget cells the sensor can currently see through but found empty.

        Deliberately NOT a plain timeout. Occluded cells — the ones behind a
        wall or under the sensor's overhead blind spot — keep their memory
        forever, because nothing has contradicted them. Only a cell with clear
        line of sight, in range, and unconfirmed for `decay_after_s` is wrong
        often enough to drop; that is a person who walked away.
        """
        if self.decay_after_s <= 0:
            return 0
        cutoff = t - self.decay_after_s
        # The cell must be one we are CURRENTLY looking at (last_seen fresh)
        # whose obstacle evidence has gone quiet (last_high old). Testing
        # last_seen alone never fires on a departed obstacle: the floor behind
        # it keeps refreshing the cell, while np.fmax holds max_z at the height
        # of something that left. That is the bug this ordering exists to fix.
        # `high_hits > 0` is the precondition, not a detail: a cell that has
        # only ever seen floor has last_high = -inf, which reads as "obstacle
        # evidence went quiet" and wipes the entire floor on the first update.
        # Only a cell that once held an obstacle has anything to forget.
        stale = ((self.high_hits > 0) & (self.last_seen >= cutoff)
                 & (self.last_high < cutoff))
        if not stale.any():
            return 0
        if di is None or dj is None:
            di, dj = self._offsets(pose_xy)
        drop = stale & self._observable(di, dj)
        if not drop.any():
            return 0
        # Forget the OBSTACLE, not the cell. The ground estimate came from
        # returns that are still valid, and throwing it away would make the
        # cell UNKNOWN — turning "a person walked away" into a hole in the map.
        self.max_z[drop] = self.ground_z[drop]
        self.high_hits[drop] = 0
        self.last_high[drop] = -np.inf
        self.low_z[drop] = np.inf
        return int(drop.sum())

    def _observable(self, di: np.ndarray, dj: np.ndarray) -> np.ndarray:
        """Cells the sensor could actually have measured this tick.

        Three conditions, all necessary: in range, unoccluded in the horizontal
        plane, AND inside the vertical cone. Dropping the third is what forced
        the decay timer to be long enough to cover the blind spot, which in turn
        made dynamic obstacles linger for seconds. With it, "I looked and saw
        nothing" is a claim the geometry actually supports, so the timer can be
        short without forgetting anything the sensor cannot see.
        """
        rho = np.hypot(di, dj)
        in_range = rho <= self.sensor_range / self.res
        # The obstacle's height BAND, not just its top — see
        # band_overlaps_cone. Ground where nothing is known.
        ground = self.local_ground()
        base = np.where(np.isfinite(ground), ground,
                        np.float32(self.assume_ground_z or 0.0))
        # For an EMPTY cell the question is not "could I see a zero-height
        # thing at the ground" — nothing of zero height is an obstacle to this
        # map. It is "could the SHORTEST obstacle this map can represent have
        # been seen": one hugging its ontology floor, occupying
        # [base, base + min_obstacle]. With min_obstacle = 0 (the default)
        # this is exactly the old maximally-conservative test; with the
        # facade's band floor (0.30 m) the observability horizon moves from
        # 0.95 m in to 0.72 m — meeting the robot-audited `stood` disk, which
        # is derived from the same geometry, with no unknown annulus between.
        top = np.where(np.isfinite(self.max_z), self.max_z,
                       base + np.float32(self.min_obstacle))
        if self.sensor_up_world is None:
            in_cone = band_overlaps_cone(rho, base, top, self.res,
                                         self.sensor_height,
                                         self.fov_min_deg, self.fov_max_deg)
        else:
            from asena.nav.geometry.floor_alignment import floor_elevation_bounds

            lower, upper = floor_elevation_bounds(self.sensor_up_world, np.arctan2(dj, di))
            lo = self.sensor_height + rho * self.res * np.tan(np.radians(lower))
            hi = self.sensor_height + rho * self.res * np.tan(np.radians(upper))
            in_cone = np.isfinite(lo) & np.isfinite(hi) & (top >= lo) & (base <= hi)
        return in_range & in_cone & visible_mask(self.blocked_mask(), di, dj)

    def _offsets(self, pose_xy: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Per-cell offset from the robot, in cells, in WORLD-cell space.

        Computed through _unwrap so it is continuous across the ring buffer's
        wrap seam; index-space arithmetic is wrong by n cells there.
        """
        idx = np.stack(np.meshgrid(np.arange(self.n), np.arange(self.n),
                                   indexing="ij"), axis=-1)
        cells = self._unwrap(idx.reshape(-1, 2)).reshape(self.n, self.n, 2)
        robot = pose_xy / self.res
        return (cells[..., 0] - robot[0], cells[..., 1] - robot[1])

    # -- readout ------------------------------------------------------------ #
    def local_ground(self) -> np.ndarray:
        """Ground reference per cell: the lowest return in a small neighbourhood.

        NOT the cell's own minimum. A solid obstacle occludes the floor beneath
        itself, so cells in the middle of a box see only the box — their own
        min and max coincide and the height difference collapses to zero.
        Measured on a synthetic 0.5 m box: 16 of 25 cells vanished that way,
        and the ones that survived were its edges, where floor returns leaked in.

        Taking the minimum over a +/-r window borrows the floor from just
        outside the obstacle's footprint, which is where the sensor could still
        see it. This is the same idea CMU's terrain_analysis uses to propagate
        ground elevation, and the reason the radius is small: borrow from
        nearby, not from across a step.
        """
        if self.assume_ground_z is not None:
            return np.where(np.isfinite(self.max_z),
                            np.float32(self.assume_ground_z), np.nan)
        r = self.ground_radius
        if r <= 0:
            return self.ground_z
        out = self.ground_z.copy()
        for di in range(-r, r + 1):
            for dj in range(-r, r + 1):
                if di == 0 and dj == 0:
                    continue
                out = np.fmin(out, np.roll(np.roll(self.ground_z, di, 0), dj, 1))
        return out

    def height_above_ground(self) -> np.ndarray:
        """(n,n) obstacle height per cell; NaN where unknown."""
        return self.max_z - self.local_ground()

    def blocked_mask(self) -> np.ndarray:
        """Cells holding something taller than the robot can step over.

        `max_obstacle` culls what the robot walks UNDER rather than around, and
        `min_hits` keeps a single stray return from closing a doorway.

        CULL BY THE UNDERSIDE, NOT THE COLUMN TOP. This used to test
        `h < max_obstacle` on `h = max_z - ground` — the height of the TALLEST
        return in the cell. But max_z cannot tell a ceiling from a wall: both
        are just "something high". So anything TALLER than max_obstacle was
        classified as not-an-obstacle, and a floor-to-ceiling wall came back as
        free space. Measured with the class's documented defaults
        (max_obstacle_m=2.0): a wall spanning 0-2.4 m above the floor gave 0
        blocked cells in the entire map, and the grid reported FREE at the
        wall's own location. The same wall truncated to 1.5 m gave 60.

        What makes a column passable is that it is EMPTY where the robot is, so
        the test belongs on `low_z` — the lowest return above step height. A
        ceiling has its underside above max_obstacle and is culled exactly as
        before; a wall has material at knee height and is not.

        Live configuration never hit this: the facade band-filters the cloud to
        [0.30, 1.70] and passes `max_obstacle_m=op.band_hi` (1.70), so `h` could
        not exceed the threshold. That coupling was undocumented at both ends,
        and `band_mask` is inclusive at band_hi while this test was strict — one
        edit, or one return at exactly 1.70, from the failure above.
        """
        h = self.height_above_ground()
        under = self.low_z - self.local_ground()
        with np.errstate(invalid="ignore"):
            return (np.isfinite(h) & (h > self.step_height)
                    & (under < self.max_obstacle)
                    & (self.high_hits >= self.min_hits))

    def state_grid(self) -> np.ndarray:
        """(n,n) of FREE / OCCUPIED / UNKNOWN, in the existing convention.

        FREE has three evidence sources, not one:

          * returns landed in the cell and nothing there qualifies as blocked
            (the original rule — the only one that fires when the input cloud
            carries floor returns);
          * the sensor LOOKED at the cell — line of sight, in range, inside
            the vertical cone — and found nothing. `last_seen` records exactly
            that, and `_decay` already trusts it to DELETE obstacle memory; if
            looking-and-empty is enough evidence to remove an obstacle, it is
            enough to call an empty cell free. Sticky on purpose: this is the
            memory map, and "seen clear a minute ago" beats "never seen".
          * the robot STOOD there (see `stood`).

        Requiring in-cell returns alone was the live-rig failure: the facade
        feeds a band-filtered cloud with no floor returns, so hits exist only
        at obstacles and NOTHING was ever FREE — the whole window read UNKNOWN,
        check_path(unknown_is_blocked=True) failed at the first sample, and
        the guard preview reported "imminent, block at 0.03 m" on a clear lane.
        It never surfaced before 7a996d6 because build_occupancy's polar carve
        was silently inventing the free space this map failed to record.

        OCCUPIED is applied last: obstacle evidence outranks every FREE source,
        so a person stepping where the robot once stood still blocks.
        """
        st = np.full((self.n, self.n), UNKNOWN, np.uint8)
        known = np.isfinite(self.max_z) & (self.hits >= self.min_hits)
        st[known | (self.last_seen > -np.inf) | self.stood] = FREE
        st[self.blocked_mask()] = OCCUPIED
        return st

    def blocked_points(self, pose: tuple[float, float, float],
                       t: float | None = None):
        """Blocked cells as body-frame (xy, height_m, age_s).

        The map's public readout for anything that rasterises: the facade's
        wire planes, the deck, an overlay. `age_s` is how long ago the cell's
        obstacle evidence was last confirmed — 0 for something the sensor is
        looking at right now, larger for something it is only remembering.
        That distinction is the map's whole reason to exist, so it travels with
        the geometry rather than being recoverable only here.
        """
        x, y, yaw = float(pose[0]), float(pose[1]), float(pose[2])
        mask = self.blocked_mask()
        bi, bj = np.nonzero(mask)
        if len(bi) == 0:
            z3 = np.zeros((0,), np.float32)
            return np.zeros((0, 2), np.float32), z3, z3
        cell = self._unwrap(np.stack([bi, bj], axis=-1))
        world = (cell + 0.5) * self.res
        dx, dy = world[:, 0] - x, world[:, 1] - y
        c, s_ = np.cos(-yaw), np.sin(-yaw)
        body = np.stack([c * dx - s_ * dy, s_ * dx + c * dy], axis=-1)
        height = self.height_above_ground()[bi, bj]
        now = float(t) if t is not None else float(np.max(self.last_high))
        age = np.clip(now - self.last_high[bi, bj], 0.0, None)
        return (body.astype(np.float32), height.astype(np.float32),
                age.astype(np.float32))

    def to_occupancy(self, pose: tuple[float, float, float], *,
                     half: float | None = None,
                     res: float | None = None) -> OccupancyGrid:
        """Body-frame OccupancyGrid for the existing check_path / repair ladder.

        Re-derived from remembered world cells rather than from the latest
        sweep, which is the entire point: the returned grid contains obstacles
        the sensor cannot see right now.

        `pose` is the frame to render INTO, not necessarily where the robot is.
        Because cells are world-anchored, asking for the grid at the anchor pose
        yields a grid already in the anchor frame — no cloud transform, and no
        chance of the cloud and the waypoints disagreeing about which frame they
        are in. `half`/`res` override the map's own extent for callers that need
        a specific window (the checker uses 3.5 m).
        """
        half = self.half if half is None else float(half)
        res = self.res if res is None else float(res)
        x, y, yaw = float(pose[0]), float(pose[1]), float(pose[2])

        # CACHED PER SENSOR FRAME, which is the whole point of the change.
        #
        # SCAN-Planner's collision check runs at 20 Hz and is a sequence of
        # LOOKUPS against a map its mapping thread maintains; ours REBUILT the
        # grid — and the distance field check_path needs — inside every guard
        # tick. Measured on the Thor: a guarding tick cost ~76 ms against ~20 ms
        # idle, so asking the loop for 50 Hz delivered 13.2. The rate was never
        # the difference between us and them; the work per tick was.
        #
        # Nothing in the map changes between sweeps, so a grid rendered at the
        # same (pose, half, res) is byte-identical until the next update(). The
        # guard preview and the in-flight guard both render at the chunk's
        # `render_pose`, so they share an entry — and with OccupancyGrid.dist
        # lazy, they share the EDT too: one per sensor frame instead of one per
        # tick per caller.
        key = (round(x, 4), round(y, 4), round(yaw, 5), half, res)
        hit = self._occ_cache.get(key)
        if hit is not None:
            return hit

        # RESAMPLE THE MAP'S OWN VERDICT. DO NOT RE-DERIVE IT.
        #
        # This used to collect one point per blocked cell and hand them to
        # build_occupancy, which re-derives free space with a polar carve over
        # 720 bearing bins. That carve is sound for a 10 Hz sweep (~9700 points,
        # ~13 per bin), where an empty bin really does mean "the beam came back
        # with nothing". A remembered map offers tens of synthetic returns, so
        # nearly every bin is empty, and an empty bin has horizon inf — which
        # declares the whole bearing clear to the window edge.
        #
        # Measured on a 3.5 m window against a pillar at 1.5 m: 64% of the cells
        # the map calls UNKNOWN came back FREE, including the shadow directly
        # behind the pillar that the sensor cannot see. check_path's
        # `unknown_is_blocked` was therefore close to inert on the memory path —
        # the path the guard PREFERS whenever the map is fresh.
        #
        # Worse, the round trip lost obstacles. The map's cells are `self.res`
        # (0.1 m) and the render is `res` (0.05 m), so one point per blocked
        # cell filled a quarter of that cell's footprint and the carve marked
        # the rest FREE: 108 of 144 OCCUPIED cells vanished, and the pillar's
        # own centre read FREE.
        #
        # The map already holds exactly the tri-state the grid wants, at cell
        # granularity, with visibility already accounted for. Rotate and
        # resample it; do not launder it through a sensor model it cannot feed.
        n_out = max(2, int(round(2 * half / res)))
        ax = (np.arange(n_out) + 0.5) * res - half
        bx, by = np.meshgrid(ax, ax, indexing="ij")   # body metres, i=x, j=y
        c, s_ = np.cos(yaw), np.sin(yaw)
        wx = x + c * bx - s_ * by                     # body -> world
        wy = y + s_ * bx + c * by
        ci = np.floor(wx / self.res).astype(np.int64)
        cj = np.floor(wy / self.res).astype(np.int64)
        # The ring buffer holds world cells [_origin, _origin + n) per axis;
        # anything else aliases onto an occupant of that range, so it is not
        # "the map says free", it is "the map does not reach" — UNKNOWN.
        oi, oj = int(self._origin[0]), int(self._origin[1])
        di, dj = ci - oi, cj - oj
        inside = (di >= 0) & (di < self.n) & (dj >= 0) & (dj < self.n)
        state = np.full((n_out, n_out), UNKNOWN, np.uint8)
        state[inside] = self.state_grid()[np.mod(ci[inside], self.n),
                                          np.mod(cj[inside], self.n)]

        # Nearest-neighbour replicates when res <= self.res, which is the live
        # configuration (0.05 into 0.1). Guard the other direction anyway: a
        # coarser render would sample past thin obstacles, and an obstacle lost
        # to aliasing is exactly the failure this function just stopped having.
        if res > self.res:
            bi, bj = np.nonzero(self.blocked_mask())
            if len(bi):
                bc = self._unwrap(np.stack([bi, bj], axis=-1))
                bw = (bc + 0.5) * self.res
                dx, dy = bw[:, 0] - x, bw[:, 1] - y
                cb, sb = np.cos(-yaw), np.sin(-yaw)
                px = cb * dx - sb * dy
                py = sb * dx + cb * dy
                oi = ((px + half) / res).astype(np.int64)
                oj = ((py + half) / res).astype(np.int64)
                ok = (oi >= 0) & (oi < n_out) & (oj >= 0) & (oj < n_out)
                state[oi[ok], oj[ok]] = OCCUPIED

        # Match build_occupancy: the square window's corners fall outside the
        # circular range the sensor could ever have covered.
        state[np.hypot(bx, by) > half] = UNKNOWN

        return self._cache_occ(key, OccupancyGrid(state=state, res=res,
                                                  half=half))

    #: Distinct (pose, half, res) grids kept per sensor frame. Small on purpose:
    #: in practice there are two live callers — the publisher at the current
    #: pose and the guard at the chunk's render pose — and an unbounded cache
    #: keyed on a float pose would grow without limit while the robot walks.
    _OCC_CACHE_MAX = 4

    def _cache_occ(self, key, grid):
        if len(self._occ_cache) >= self._OCC_CACHE_MAX:
            self._occ_cache.clear()
        self._occ_cache[key] = grid
        return grid
