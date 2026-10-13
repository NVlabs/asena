"""The accumulated 2D global map — hits, seen, and the structure BAND.

Extracted from `ros_zmq_bridge.py` for the same reason `frame_norm` was: the
bridge imports rclpy and the Livox message package, so nothing in it can be
tested off the robot, and this class holds the arithmetic most worth testing —
what counts as an obstacle, where the floor is, and how
tall the structure in a cell is and whether it reaches down to the floor.

Pure numpy. No ROS, no ZMQ.
"""

from __future__ import annotations

import numpy as np


class GlobalMap:
    """Accumulated 2D occupancy from registered (map-frame) scans.

    Feeds run in the CANONICAL z-down map frame (FrameNorm guarantees it,
    measured): the floor sits at positive z — measured ≈ +1.2 with the robot
    standing (the inverted Mid-360 rides ~1.2 m up) — and obstacles are at
    SMALLER z than the floor. The floor level is locked once from early
    scans (modal z: the floor is the dominant plane), then points inside
    BAND_LO_M..BAND_HI_M above it count as obstacle hits and define the
    cell's structure band. Visualization-grade, deliberately: P3 owns the
    real global map.
    """

    #: The obstacle band, metres above the floor. Points outside it reach
    #: NOTHING — not hits, not the height plane, not the base plane.
    #:
    #: The top edge is the important one; at 2.5 m it failed. Measured on
    #: a live grid: a building's ceiling at ~2.4 m, so the
    #: CEILING ITSELF was inside the band. 2247 cells reported structure
    #: 2.0-2.5 m tall — the roof, recorded as though it were standing on the
    #: floor, which is what drew long parallel "walls" across open rooms.
    #: 2.0 m clears any ceiling a person can walk under while still sampling
    #: a wall over three quarters of the robot's own height, and unlike a
    #: cleverer test it cannot mistake a wall for a beam: the wall is still
    #: measured, just not all the way up.
    #:
    #: The bottom edge is unchanged. A degree of mount/SLAM tilt lifts far
    #: floor returns ~0.15 m, and 0.25 m is the margin that survives it.
    #: Low-obstacle SAFETY is the terrain map's job, not this grid's.
    BAND_LO_M = 0.25
    BAND_HI_M = 2.0

    def __init__(self, half_m: float = 40.0, res_m: float = 0.10) -> None:
        self.half, self.res = float(half_m), float(res_m)
        self.n = int(2 * half_m / res_m)
        self.hits = np.zeros((self.n, self.n), np.uint16)
        #: cells with ANY return (floor included) — "the lidar has seen this
        #: cell". Room segmentation's ground truth for where inside is: with
        #: partial scans, wall contours never close, so fill-holes fails and
        #: seen-space is the only honest interior.
        self.seen = np.zeros((self.n, self.n), np.uint16)
        #: TOP of the in-band structure per cell (z-down frame: MIN z).
        #: Measured over the OBSTACLE BAND only, not every return: fed all
        #: points it recorded the ceiling, so a cell under a 4 m roof read "4
        #: m tall" and the height plane described the building's roof rather
        #: than anything standing on its floor. Both edges are stored as
        #: METRES ABOVE THE FLOOR as the floor was known when the point was
        #: written (`top`/`bot`), not as absolute z: the tracked floor drifted
        #: 0.36 m over one 12-minute run and the publisher recomputed every
        #: height against the CURRENT floor, so a 1.7 m object recorded early
        #: read 1.4 m late and static walls slid across the wall threshold.
        #: `zmin`/`zmax` remain as read-only views for older readers/tests.
        self.top = np.full((self.n, self.n), -np.inf, np.float32)
        #: BOTTOM of the in-band structure per cell (metres above the floor,
        #: the LOWEST point). The other half of the band, and the only thing
        #: that separates a wall from a ceiling truss: a wall comes down to
        #: the floor, a beam hangs with air under it. Without this, long
        #: parallel streaks matching the roof trusses inked as architecture
        #: across open floor — and, worse, blocked the planner there, since
        #: the height plane is the blocking mask in `global_route` with no
        #: hit-count gate.
        self.bot = np.full((self.n, self.n), np.inf, np.float32)
        #: consecutive scans in which the cell showed FLOOR and nothing in the
        #: band — the evidence that whatever stood there has gone
        self._clear = np.zeros((self.n, self.n), np.uint8)
        self.floor_z: float | None = None
        self._floor_samples: list[float] = []

    @property
    def zmin(self) -> np.ndarray:
        """Absolute z of the TOP of the band (z-down: MIN z) against the
        current floor, for readers and tests."""
        fz = self.floor_z if self.floor_z is not None else 0.0
        return np.where(np.isfinite(self.top), fz - self.top, np.inf).astype(np.float32)

    @property
    def zmax(self) -> np.ndarray:
        fz = self.floor_z if self.floor_z is not None else 0.0
        return np.where(np.isfinite(self.bot), fz - self.bot, -np.inf).astype(np.float32)

    #: Returns closer than this (horizontally) to the robot's own pose are
    #: the robot: the inverted head Mid-360 sees its shoulders and arms.
    #: Same number as capra.nav.map.footprint.SELF_RADIUS_M (kept local: this
    #: module runs in the Thor's ROS venv, which does not import capra); a
    #: test pins them equal. Measured on a standing robot with no
    #: filter: a closed 360° ring of saturated 1.0-1.3 m "structure" 0.14-
    #: 0.64 m from the pose, so its own cell was never free and the frontier
    #: tool's reachable world was the ring's inside.
    SELF_RADIUS_M = 0.50

    #: The
    #: accumulator only ever added: point counts that grew with dwell, and
    #: monotone height extremes that never forgot. People following the
    #: robot and the near-field ring around it were baked in as 1.5 m walls
    #: (30 % of the robot's OWN track read as wall, 47 % as obstacle), and
    #: the return to the start was refused as "goal on a wall". Three rules:
    #:
    #: COUNT_SCANS — a cell's hit count is the number of SCANS that put a
    #: return in its band, not the number of points: a desk 0.8 m away drops
    #: forty points a scan into one cell, a chair leg two, and the consumer
    #: thresholds (walls.LOW_OBST_HITS = 5, WALL_HITS_MIN = 25) are meant as
    #: "seen for half a second / two and a half seconds", which point counts
    #: reach in a single scan. Per-scan counts are also independent of the
    #: scan's point density, so a decimated replay scores like the live map.
    COUNT_SCANS = True
    #: CLEAR_SCANS — a cell that shows FLOOR returns and nothing in the band
    #: for this many consecutive scans is being looked at and is empty: halve
    #: its hits each further scan and, at zero, forget its band. A wall never
    #: clears (its base cell has band returns in every scan that sees it); a
    #: desk's interior is never floor-visible; a person who leaves, the ring
    #: that moves on with the robot, and a tilted far floor return that was
    #: never re-observed all clear within a second or two. 0 disables.
    CLEAR_SCANS = 3
    #: FLOOR_TOL_M — a return within this of the tracked floor is "the floor".
    FLOOR_TOL_M = 0.12
    #: RANGE_GATE_M — returns farther than this from the robot reach NOTHING,
    #: neither `seen` nor the band: a registered scan carries a ~1 deg static
    #: tilt against the map plane (measured on the same bag), which lifts the
    #: floor over the 0.25 m band edge beyond ~14 m, ~4 m on the worst scans,
    #: and angular error grows with range. Gating the band alone would be
    #: worse than no gate: a far wall's floor-level returns would still mark
    #: its cell SEEN while its structure is dropped, i.e. "free floor" where a
    #: wall stands. So the map simply ends here and grows as the robot walks;
    #: frontiers sit at this radius. None disables (and an old bridge that
    #: passes no pose gets no gate).
    RANGE_GATE_M: float | None = 12.0

    def add_scan(self, xyz: np.ndarray, pose_xy=None) -> None:
        """Fold one registered scan (canonical z-down map frame) into the grid.

        ``pose_xy`` is the robot's current map position; points within
        SELF_RADIUS_M of it still count as SEEN (the robot is standing on
        that floor) but never as in-band structure, and points beyond
        RANGE_GATE_M of it are dropped before they reach any plane."""
        if xyz.size == 0:
            return
        z = xyz[:, 2]
        # The floor is the dominant PLANE — one concentrated histogram bin —
        # so take the modal z, not a percentile. A percentile only matches
        # the mode when the scan mix cooperates (p85 and the mode both read
        # +1.23 standing); the mode stays right when it doesn't
        # (crouch, clutter, reflection tails).
        hist, edges = np.histogram(z, bins=np.arange(-1.5, 1.51, 0.05))
        modal = float(edges[int(np.argmax(hist))] + 0.025)
        if self.floor_z is None:
            self._floor_samples.append(modal)
            if len(self._floor_samples) >= 10:
                self.floor_z = float(np.median(self._floor_samples))
            return
        # TRACK the floor, don't lock it: SLAM z drifts over a session while
        # the band edges stay put, so grazing floor returns at range creep
        # into the obstacle band and accumulate — measured as occupancy
        # rising 32 % (fresh grid) -> 83 % (hours later).
        # Slow follow of the modal plane; a desk-dominated scan (modal ~0.75
        # off the floor) is rejected by the 0.3 m gate, drift (mm/min) isn't.
        if abs(modal - self.floor_z) < 0.3:
            self.floor_z += 0.02 * (modal - self.floor_z)
        if pose_xy is not None and self.RANGE_GATE_M is not None:
            d2_all = ((xyz[:, 0] - float(pose_xy[0])) ** 2
                      + (xyz[:, 1] - float(pose_xy[1])) ** 2)
            keep = d2_all <= float(self.RANGE_GATE_M) ** 2
            if not keep.all():
                xyz = xyz[keep]
                z = z[keep]
                if xyz.size == 0:
                    return
        i_all = ((xyz[:, 0] + self.half) / self.res).astype(np.int32)
        j_all = ((xyz[:, 1] + self.half) / self.res).astype(np.int32)
        ok_all = (i_all >= 0) & (i_all < self.n) & (j_all >= 0) & (j_all < self.n)
        # `seen` stays over EVERY return, floor included — it is room
        # segmentation's ground truth for "the lidar has been here"
        # and narrowing it to the obstacle band would erase open floor.
        np.add.at(self.seen, (i_all[ok_all], j_all[ok_all]), 1)
        # z-DOWN: "above the floor" is SMALLER z, so the band's top edge is
        # the lower bound on z. See BAND_HI_M for why it is not 2.5 any more.
        m = ((z < self.floor_z - self.BAND_LO_M)
             & (z > self.floor_z - self.BAND_HI_M))
        if pose_xy is not None:
            d2 = ((xyz[:, 0] - float(pose_xy[0])) ** 2
                  + (xyz[:, 1] - float(pose_xy[1])) ** 2)
            m &= d2 >= self.SELF_RADIUS_M ** 2
        # The cells of this scan's in-band returns, and the cells where this
        # scan saw the floor — the two sets that decide "something stands
        # here" against "this is empty floor being looked at".
        band_flat = None
        if m.any():
            i = ((xyz[m, 0] + self.half) / self.res).astype(np.int32)
            j = ((xyz[m, 1] + self.half) / self.res).astype(np.int32)
            ok = (i >= 0) & (i < self.n) & (j >= 0) & (j < self.n)
            i, j = i[ok], j[ok]
            # height above the floor AS KNOWN NOW — written once, never
            # re-derived against a floor that has since drifted
            hb = (self.floor_z - z[m][ok]).astype(np.float32)
            if self.COUNT_SCANS:
                band_flat = np.unique(i.astype(np.int64) * self.n + j)
                self.hits.reshape(-1)[band_flat] += 1
            else:
                np.add.at(self.hits, (i, j), 1)
                band_flat = np.unique(i.astype(np.int64) * self.n + j)
            # The band, per cell. Both edges come from the SAME masked points,
            # so a cell can never report a top without a bottom.
            np.maximum.at(self.top, (i, j), hb)
            np.minimum.at(self.bot, (i, j), hb)
            self._clear.reshape(-1)[band_flat] = 0
        if self.CLEAR_SCANS:
            fl = np.abs(z - self.floor_z) < self.FLOOR_TOL_M
            if fl.any():
                fi = i_all[fl]
                fj = j_all[fl]
                okf = (fi >= 0) & (fi < self.n) & (fj >= 0) & (fj < self.n)
                floor_flat = np.unique(fi[okf].astype(np.int64) * self.n + fj[okf])
                if band_flat is not None:
                    floor_flat = floor_flat[~np.isin(floor_flat, band_flat,
                                                     assume_unique=True)]
                # only cells that HAVE a band are worth clearing
                has = self.hits.reshape(-1)[floor_flat] > 0
                floor_flat = floor_flat[has]
                if floor_flat.size:
                    c = self._clear.reshape(-1)
                    c[floor_flat] = np.minimum(c[floor_flat].astype(np.int32) + 1, 255)
                    due = floor_flat[c[floor_flat] >= self.CLEAR_SCANS]
                    if due.size:
                        h = self.hits.reshape(-1)
                        h[due] //= 2
                        gone = due[h[due] == 0]
                        if gone.size:
                            self.top.reshape(-1)[gone] = -np.inf
                            self.bot.reshape(-1)[gone] = np.inf
                            c[gone] = 0
