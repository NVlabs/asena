"""Non-privileged trajectory feasibility (T2).

Given a proposed trajectory (waypoints in the robot's current reference frame)
and an obstacle point cloud back-projected from the robot's OWN observed depth
(see the backend's ``_observe_obstacle_cloud``), classify each segment as:

  - ``clear``      — no body-height obstacle within agent_radius of the segment,
                     and the segment lies inside the observed region.
  - ``blocked``    — >= ``block_min`` observed obstacle points fall within
                     agent_radius of the segment corridor.
  - ``unverified`` — the segment leaves the observed region (beyond sensor range,
                     or in a heading the robot didn't look at), so we can neither
                     confirm nor deny it. NOT treated as safe.

This is deliberately depth-only / onboard: it never consults the sim navmesh
(that is privileged oracle info —). The pure geometry here is
unit-tested; the depth capture + back-projection that produces the cloud lives
in the backend.

Frame: reference FLU ground plane, +x fwd, +y left (matches asena.nav.trajectory).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from asena.nav.geometry.trajectory import Pose2D, wrap_angle
from asena.nav.map.footprint import AGENT_RADIUS_M

__all__ = ["SegmentVerdict", "TrajectoryVerdict", "check_trajectory"]

_CLEAR = "clear"
_BLOCKED = "blocked"
_UNVERIFIED = "unverified"


@dataclass(frozen=True)
class SegmentVerdict:
    """Feasibility of one segment (waypoint i-1 -> waypoint i; segment 0 starts
    at the robot origin)."""

    index: int
    status: str  # "clear" | "blocked" | "unverified"
    n_blocking: int = 0
    collision_xy: tuple[float, float] | None = None
    collision_dist_m: float | None = None  # along-path distance to first hit

    def to_dict(self) -> dict:
        return {
            "index": self.index,
            "status": self.status,
            "n_blocking": self.n_blocking,
            "collision_xy": (list(self.collision_xy) if self.collision_xy else None),
            "collision_dist_m": (round(self.collision_dist_m, 3)
                                 if self.collision_dist_m is not None else None),
        }


@dataclass(frozen=True)
class TrajectoryVerdict:
    """Per-segment verdicts + the longest collision-free leading prefix."""

    segments: list[SegmentVerdict] = field(default_factory=list)
    safe_prefix_len: int = 0          # # leading CLEAR segments (= reachable waypoints)
    total_len_m: float = 0.0
    first_block_index: int | None = None
    first_collision_xy: tuple[float, float] | None = None
    first_collision_dist_m: float | None = None

    @property
    def all_clear(self) -> bool:
        return all(s.status == _CLEAR for s in self.segments)

    def to_dict(self) -> dict:
        return {
            "segments": [s.to_dict() for s in self.segments],
            "safe_prefix_len": self.safe_prefix_len,
            "total_len_m": round(self.total_len_m, 3),
            "all_clear": self.all_clear,
            "first_block_index": self.first_block_index,
            "first_collision_xy": (list(self.first_collision_xy)
                                   if self.first_collision_xy else None),
            "first_collision_dist_m": (round(self.first_collision_dist_m, 3)
                                       if self.first_collision_dist_m is not None else None),
        }


def _segment_covered(a: Pose2D, b: Pose2D, covered_headings: list[float],
                     max_range: float, hfov_rad: float) -> bool:
    """A segment is 'observed' iff both endpoints are within sensor range of the
    origin AND each endpoint's bearing-from-origin falls inside some captured
    view's horizontal FOV. Endpoints beyond range / outside every cone => the
    segment region was never seen => unverified."""
    da = math.hypot(a.x, a.y)
    db = math.hypot(b.x, b.y)
    if max(da, db) > max_range:
        return False
    if not covered_headings:
        return False
    half = hfov_rad / 2.0
    for pt, dist in ((a, da), (b, db)):
        if dist < 1e-6:
            continue  # the origin itself is trivially within every view
        bearing = math.atan2(pt.y, pt.x)
        if not any(abs(wrap_angle(bearing - h)) <= half for h in covered_headings):
            return False
    return True


def check_trajectory(
    waypoints: list[Pose2D],
    obstacle_xy: np.ndarray,
    covered_headings: list[float],
    *,
    start: Pose2D | None = None,
    agent_radius: float = AGENT_RADIUS_M,
    max_range: float = 9.5,
    # Matches the ONE rig in habitat_backend.py (120 deg, 720x720). A stale
    # default here would not follow the sensor and would silently mis-aim
    # every veto -- the caller passes the live value, this is the fallback.
    hfov_rad: float = math.radians(120.0),
    block_min: int = 3,
) -> TrajectoryVerdict:
    """Classify each trajectory segment against the observed obstacle cloud.

    ``waypoints`` are the integrated poses (excluding ``start``); ``obstacle_xy``
    is an (N,2) array of body-height obstacle ground points in the reference
    frame; ``covered_headings`` are the reference-frame headings (rad) the depth
    was captured from. ``block_min`` is a small speckle tolerance: a segment is
    only ``blocked`` if at least this many points fall in its corridor (so a few
    depth-edge stragglers don't veto a clear lane).
    """
    s0 = start if start is not None else Pose2D()
    pts = [s0, *waypoints]
    cloud = (np.asarray(obstacle_xy, dtype=np.float64).reshape(-1, 2)
             if obstacle_xy is not None and len(obstacle_xy) else np.empty((0, 2)))
    ra = float(agent_radius)

    segs: list[SegmentVerdict] = []
    cum_len = 0.0
    total_len = 0.0
    first_block_index: int | None = None
    first_collision_xy: tuple[float, float] | None = None
    first_collision_dist: float | None = None
    safe_prefix_len = 0
    safe_run_open = True

    for i in range(1, len(pts)):
        a, b = pts[i - 1], pts[i]
        ax, ay, bx, by = a.x, a.y, b.x, b.y
        seg = np.array([bx - ax, by - ay])
        seg_len = float(np.hypot(*seg))
        total_len += seg_len

        covered = _segment_covered(a, b, covered_headings, max_range, hfov_rad)

        # Distance from every cloud point to this segment (clamped to the extent).
        n_block = 0
        hit_xy: tuple[float, float] | None = None
        hit_dist: float | None = None
        if len(cloud):
            ap = cloud - np.array([ax, ay])
            if seg_len < 1e-6:
                # Pure in-place rotation: block on points within ra of the point.
                d = np.hypot(ap[:, 0], ap[:, 1])
                t = np.zeros(len(cloud))
            else:
                t = np.clip((ap @ seg) / (seg_len * seg_len), 0.0, 1.0)
                foot = np.array([ax, ay]) + np.outer(t, seg)
                d = np.hypot(cloud[:, 0] - foot[:, 0], cloud[:, 1] - foot[:, 1])
            blocking = d < ra
            n_block = int(blocking.sum())
            if n_block >= block_min:
                # First hit = blocking point nearest along the path.
                along = cum_len + t * seg_len
                along_block = np.where(blocking, along, np.inf)
                j = int(np.argmin(along_block))
                hit_dist = float(along_block[j])
                fx = ax + t[j] * (bx - ax)
                fy = ay + t[j] * (by - ay)
                hit_xy = (round(fx, 3), round(fy, 3))

        if n_block >= block_min:
            status = _BLOCKED
        elif not covered:
            status = _UNVERIFIED
        else:
            status = _CLEAR

        segs.append(SegmentVerdict(index=i - 1, status=status, n_blocking=n_block,
                                   collision_xy=hit_xy, collision_dist_m=hit_dist))

        if status == _BLOCKED and first_block_index is None:
            first_block_index = i - 1
            first_collision_xy = hit_xy
            first_collision_dist = hit_dist
        if safe_run_open:
            if status == _CLEAR:
                safe_prefix_len += 1
            else:
                safe_run_open = False
        cum_len += seg_len

    return TrajectoryVerdict(
        segments=segs,
        safe_prefix_len=safe_prefix_len,
        total_len_m=total_len,
        first_block_index=first_block_index,
        first_collision_xy=first_collision_xy,
        first_collision_dist_m=first_collision_dist,
    )
